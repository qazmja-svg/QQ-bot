from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections import deque
from typing import Any

import httpx

from .config import DeepSeekConfig
from .tokens import record_usage

log = logging.getLogger("llm")


class LLMError(RuntimeError):
    pass


def parse_jsonish(text: str) -> dict[str, Any]:
    text = (text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMError(f"模型没有返回 JSON：{text[:200]}")
    blob = text[start:end + 1]
    try:
        data = json.loads(blob)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", blob)
        try:
            data = json.loads(repaired)
        except json.JSONDecodeError as exc:
            raise LLMError(f"JSON 解析失败：{exc}；原文：{blob[:200]}") from exc
    if not isinstance(data, dict):
        raise LLMError("模型返回的 JSON 不是对象")
    return data


class DeepSeekClient:
    def __init__(self, cfg: DeepSeekConfig) -> None:
        self.cfg = cfg
        self._client = httpx.AsyncClient(
            base_url=cfg.base_url.rstrip("/"),
            timeout=httpx.Timeout(cfg.timeout, connect=15.0),
        )
        self._sem = asyncio.Semaphore(cfg.max_concurrency)
        self._rate_lock = asyncio.Lock()
        self._call_times: deque[float] = deque()
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def configured(self) -> bool:
        return bool(self.cfg.api_key)

    def _headers(self) -> dict[str, str]:
        if self.cfg.api_style == "anthropic":
            return {
                "x-api-key": self.cfg.api_key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            }
        return {
            "Authorization": f"Bearer {self.cfg.api_key}",
            "Content-Type": "application/json",
        }

    def _anthropic_path(self, suffix: str) -> str:
        base = self.cfg.base_url.rstrip("/")
        return f"/{suffix}" if base.endswith("/v1") else f"/v1/{suffix}"

    @staticmethod
    def _anthropic_split(
        messages: list[dict[str, Any]],
    ) -> tuple[list[str], list[dict[str, Any]]]:
        system_parts: list[str] = []
        out: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            content = message.get("content")
            if role == "system":
                text = (
                    content
                    if isinstance(content, str)
                    else json.dumps(content, ensure_ascii=False)
                )
                if text.strip():
                    system_parts.append(text.strip())
            elif role == "assistant":
                blocks: list[dict[str, Any]] = []
                if isinstance(content, str) and content.strip():
                    blocks.append({"type": "text", "text": content})
                for call in message.get("tool_calls") or []:
                    function = call.get("function") or {}
                    try:
                        args = json.loads(function.get("arguments") or "{}")
                    except (TypeError, ValueError):
                        args = {}
                    if not isinstance(args, dict):
                        args = {}
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": str(call.get("id") or ""),
                            "name": str(function.get("name") or ""),
                            "input": args,
                        }
                    )
                if blocks:
                    out.append({"role": "assistant", "content": blocks})
            elif role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": str(message.get("tool_call_id") or ""),
                                "content": str(content or "")[:16000],
                            }
                        ],
                    }
                )
            else:
                if isinstance(content, list):
                    blocks = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            blocks.append({"type": "text", "text": str(part.get("text") or "")})
                        elif isinstance(part, dict):
                            blocks.append(part)
                    out.append({"role": "user", "content": blocks})
                else:
                    out.append({"role": "user", "content": str(content or "")})

        # Anthropic 要求 user/assistant 严格交替，连续的同类消息合并成一条。
        merged: list[dict[str, Any]] = []
        for message in out:
            if merged and merged[-1]["role"] == message["role"]:
                previous = merged[-1]["content"]
                current = message["content"]
                if isinstance(previous, str):
                    previous = [{"type": "text", "text": previous}]
                if isinstance(current, str):
                    current = [{"type": "text", "text": current}]
                merged[-1]["content"] = previous + current
            else:
                merged.append(message)
        if merged and merged[0]["role"] != "user":
            merged.insert(0, {"role": "user", "content": "（继续）"})
        return system_parts, merged

    @staticmethod
    def _anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tool in tools:
            function = tool.get("function") or {}
            out.append(
                {
                    "name": str(function.get("name") or "tool"),
                    "description": str(function.get("description") or ""),
                    "input_schema": function.get("parameters")
                    or {"type": "object", "properties": {}},
                }
            )
        return out

    async def _anthropic_call(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None,
        max_tokens: int | None,
        model: str,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        system_parts, converted = self._anthropic_split(messages)
        temp = self.cfg.temperature if temperature is None else temperature
        payload: dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "temperature": min(1.0, max(0.0, float(temp))),
            "messages": converted,
        }
        if system_parts:
            payload["system"] = "\n\n".join(system_parts)
        if tools:
            payload["tools"] = self._anthropic_tools(tools)

        last_error = ""
        for attempt in range(4):
            await self._throttle()
            async with self._sem:
                try:
                    resp = await self._client.post(
                        self._anthropic_path("messages"),
                        json=payload,
                        headers=self._headers(),
                    )
                except httpx.HTTPError as exc:
                    last_error = f"网络错误：{exc.__class__.__name__}: {exc}"
                    log.warning("模型请求失败（第 %d 次）：%s", attempt + 1, last_error)
                else:
                    if resp.status_code == 200:
                        data = resp.json()
                        self.calls += 1
                        usage = data.get("usage") or {}
                        prompt_tokens = int(usage.get("input_tokens") or 0)
                        completion_tokens = int(usage.get("output_tokens") or 0)
                        self.prompt_tokens += prompt_tokens
                        self.completion_tokens += completion_tokens
                        record_usage(prompt_tokens, completion_tokens, model)
                        return data

                    body = resp.text[:400]
                    if resp.status_code in (401, 403):
                        raise LLMError("API Key 无效或没有权限，请检查配置")
                    if resp.status_code == 402:
                        raise LLMError("账户余额不足（额度用完）")
                    if resp.status_code == 400:
                        raise LLMError(f"请求被模型服务拒绝（400）：{body}")
                    last_error = f"HTTP {resp.status_code}: {body}"
                    log.warning("模型返回异常（第 %d 次）：%s", attempt + 1, last_error)

            if attempt < 3:
                await asyncio.sleep(1.5 * (2 ** attempt))

        raise LLMError(f"模型请求连续失败：{last_error}")

    @staticmethod
    def _anthropic_message(data: dict[str, Any]) -> dict[str, Any]:
        blocks = data.get("content") or []
        text = "".join(
            str(block.get("text") or "")
            for block in blocks
            if isinstance(block, dict) and block.get("type") == "text"
        )
        calls: list[dict[str, Any]] = []
        for block in blocks:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                calls.append(
                    {
                        "id": str(block.get("id") or ""),
                        "type": "function",
                        "function": {
                            "name": str(block.get("name") or ""),
                            "arguments": json.dumps(
                                block.get("input") or {}, ensure_ascii=False
                            ),
                        },
                    }
                )
        message: dict[str, Any] = {"role": "assistant", "content": text}
        if calls:
            message["tool_calls"] = calls
        return message

    async def list_models(self) -> list[str]:
        if not self.cfg.api_key:
            raise LLMError("没有配置 API Key")
        try:
            if self.cfg.api_style == "anthropic":
                resp = await self._client.get(
                    self._anthropic_path("models"), headers=self._headers()
                )
            else:
                resp = await self._client.get("/models", headers=self._headers())
        except httpx.HTTPError as exc:
            raise LLMError(f"网络错误：{exc.__class__.__name__}: {exc}") from exc
        if resp.status_code in (401, 403):
            raise LLMError("API Key 无效或没有权限")
        if resp.status_code != 200:
            raise LLMError(f"获取模型列表失败：HTTP {resp.status_code} {resp.text[:160]}")
        data = resp.json()
        items = data.get("data") or data.get("models") or []
        out: list[str] = []
        for item in items:
            if isinstance(item, dict):
                value = item.get("id") or item.get("name")
            else:
                value = item
            if value:
                out.append(str(value))
        return sorted(set(out))

    async def _throttle(self) -> None:
        rpm = self.cfg.requests_per_minute
        async with self._rate_lock:
            while True:
                now = time.monotonic()
                while self._call_times and now - self._call_times[0] > 60:
                    self._call_times.popleft()
                if len(self._call_times) < rpm:
                    self._call_times.append(now)
                    return
                wait = 60.0 - (now - self._call_times[0]) + 0.05
                log.debug("触发本地限速，等待 %.1fs", wait)
                await asyncio.sleep(wait)

    async def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        json_mode: bool = False,
    ) -> str:
        if not self.cfg.api_key:
            raise LLMError("没有配置 API Key")
        model = model or self.cfg.model
        if self.cfg.api_style == "anthropic":
            data = await self._anthropic_call(
                list(messages), temperature, max_tokens, model
            )
            message = self._anthropic_message(data)
            content = str(message.get("content") or "").strip()
            if not content:
                raise LLMError("模型返回了空内容")
            return content
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
        }
        if json_mode and "reasoner" not in model:
            payload["response_format"] = {"type": "json_object"}

        last_error = ""
        for attempt in range(4):
            await self._throttle()
            async with self._sem:
                try:
                    resp = await self._client.post(
                        "/chat/completions", json=payload, headers=self._headers()
                    )
                except httpx.HTTPError as exc:
                    last_error = f"网络错误：{exc.__class__.__name__}: {exc}"
                    log.warning("模型请求失败（第 %d 次）：%s", attempt + 1, last_error)
                else:
                    if resp.status_code == 200:
                        data = resp.json()
                        self.calls += 1
                        usage = data.get("usage") or {}
                        prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        completion_tokens = int(usage.get("completion_tokens") or 0)
                        self.prompt_tokens += prompt_tokens
                        self.completion_tokens += completion_tokens
                        record_usage(prompt_tokens, completion_tokens, model)
                        choices = data.get("choices") or []
                        content = ""
                        if choices:
                            content = (choices[0].get("message") or {}).get("content") or ""
                        if not content.strip():
                            raise LLMError("模型返回了空内容")
                        log.debug(
                            "LLM 完成 model=%s tokens=%s/%s",
                            model,
                            usage.get("prompt_tokens"),
                            usage.get("completion_tokens"),
                        )
                        return content.strip()

                    body = resp.text[:400]
                    if resp.status_code == 429 and any(
                        key in body.lower()
                        for key in (
                            "insufficient balance", "quota", "余额", "额度",
                        )
                    ):
                        raise LLMError(f"额度不足：{body[:120]}")
                    if resp.status_code in (401, 403):
                        raise LLMError("API Key 无效或没有权限，请检查配置")
                    if resp.status_code == 402:
                        raise LLMError("账户余额不足（额度用完）")
                    if resp.status_code == 400:
                        raise LLMError(f"请求被模型服务拒绝（400）：{body}")
                    last_error = f"HTTP {resp.status_code}: {body}"
                    log.warning("模型返回异常（第 %d 次）：%s", attempt + 1, last_error)

            if attempt < 3:
                await asyncio.sleep(1.5 * (2 ** attempt))

        raise LLMError(f"模型请求连续失败：{last_error}")

    async def chat_raw(
        self,
        messages: list[dict[str, Any]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        model: str | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str = "auto",
    ) -> dict[str, Any]:
        """返回完整的 assistant message，保留 tool_calls。"""
        if not self.cfg.api_key:
            raise LLMError("没有配置 API Key")
        model = model or self.cfg.model
        if self.cfg.api_style == "anthropic":
            data = await self._anthropic_call(
                list(messages), temperature, max_tokens, model, tools=tools
            )
            return self._anthropic_message(data)
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.cfg.temperature if temperature is None else temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            "stream": False,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice

        last_error = ""
        for attempt in range(4):
            await self._throttle()
            async with self._sem:
                try:
                    resp = await self._client.post(
                        "/chat/completions", json=payload, headers=self._headers()
                    )
                except httpx.HTTPError as exc:
                    last_error = f"网络错误：{exc.__class__.__name__}: {exc}"
                    log.warning("模型请求失败（第 %d 次）：%s", attempt + 1, last_error)
                else:
                    if resp.status_code == 200:
                        data = resp.json()
                        self.calls += 1
                        usage = data.get("usage") or {}
                        prompt_tokens = int(usage.get("prompt_tokens") or 0)
                        completion_tokens = int(usage.get("completion_tokens") or 0)
                        self.prompt_tokens += prompt_tokens
                        self.completion_tokens += completion_tokens
                        record_usage(prompt_tokens, completion_tokens, model)
                        choices = data.get("choices") or []
                        if not choices:
                            raise LLMError("模型返回了空 choices")
                        message = choices[0].get("message") or {}
                        if not isinstance(message, dict):
                            raise LLMError("模型返回的 message 格式异常")
                        return message

                    body = resp.text[:400]
                    if resp.status_code == 429 and any(
                        key in body.lower()
                        for key in (
                            "insufficient balance", "quota", "余额", "额度",
                        )
                    ):
                        raise LLMError(f"额度不足：{body[:120]}")
                    if resp.status_code in (401, 403):
                        raise LLMError("API Key 无效或没有权限，请检查配置")
                    if resp.status_code == 402:
                        raise LLMError("账户余额不足（额度用完）")
                    if resp.status_code == 400:
                        raise LLMError(f"请求被模型服务拒绝（400）：{body}")
                    last_error = f"HTTP {resp.status_code}: {body}"
                    log.warning("模型返回异常（第 %d 次）：%s", attempt + 1, last_error)

            if attempt < 3:
                await asyncio.sleep(1.5 * (2 ** attempt))

        raise LLMError(f"模型请求连续失败：{last_error}")

    async def chat_json(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.3,
        max_tokens: int = 1200,
        model: str | None = None,
    ) -> dict[str, Any]:
        model = model or self.cfg.reflection_model or self.cfg.model
        # 有些 OpenAI 兼容服务（如魔搭）要求消息里出现 json 字样才允许 json_object
        if not any("json" in str(m.get("content", "")).lower() for m in messages):
            messages = list(messages) + [
                {"role": "system", "content": "只输出 JSON 对象，不要解释。"}
            ]
        last_error: Exception | None = None
        for attempt in range(2):
            text = await self.chat(
                messages,
                temperature=temperature,
                max_tokens=max_tokens,
                model=model,
                json_mode=True,
            )
            try:
                return parse_jsonish(text)
            except LLMError as exc:
                last_error = exc
                log.warning("JSON 解析失败，重试一次：%s", exc)
                messages = messages + [
                    {"role": "assistant", "content": text[:2000]},
                    {"role": "user", "content": "上面的输出不是合法 JSON。只输出一个 JSON 对象，不要任何解释、不要代码块。"},
                ]
        raise LLMError(f"无法从模型拿到合法 JSON：{last_error}")

    async def close(self) -> None:
        await self._client.aclose()
