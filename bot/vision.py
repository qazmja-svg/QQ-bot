from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from .config import Config
from .tokens import record_usage

log = logging.getLogger("vision")


def _sniff_mime(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data.startswith(b"BM"):
        return "image/bmp"
    return "image/jpeg"


def _file_uri_to_path(raw: str) -> Path:
    parsed = urlparse(raw)
    path = unquote(parsed.path)
    if path.startswith("/") and len(path) > 2 and path[2] == ":":
        path = path[1:]
    return Path(path)


TEXT_HINTS = (
    "字",
    "文字",
    "写的",
    "说的",
    "内容",
    "怎么看",
    "怎么评价",
    "什么感受",
    "截图",
    "帖子",
    "评论",
    "翻译",
    "什么意思",
)

TEXT_EMPHASIS = "\n对方现在想让你重点看图里的字：把【文字】尽量写全，逐字转写，不要省略。"


def _wants_text(hint: str) -> bool:
    return any(word in hint for word in TEXT_HINTS)


class VisionReader:
    """下载 QQ 图片，交给支持图片输入的模型描述成文字。"""

    def __init__(self, cfg: Config, feed: Any | None = None) -> None:
        v = cfg.vision
        self.cfg = v
        self.feed = feed
        inherited = not v.base_url and not v.api_key
        if inherited and cfg.deepseek.api_style == "anthropic":
            # Claude 直连用的是 Messages 接口，和这里的 OpenAI 图片格式不兼容。
            self.base_url = ""
            self.api_key = ""
            self.model = v.model or ""
            log.warning("主模型是 Claude 直连，看图模型没有单独配置，先关掉图片识别")
        else:
            self.base_url = (v.base_url or cfg.deepseek.base_url).rstrip("/")
            self.api_key = v.api_key or cfg.deepseek.api_key
            self.model = v.model or "deepseek-flash"
        self._client = httpx.AsyncClient(
            timeout=httpx.Timeout(v.timeout, connect=15.0),
            follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0"},
        )
        self._cache: dict[str, str] = {}
        self.prompt_tokens = 0
        self.completion_tokens = 0

    @property
    def ready(self) -> bool:
        return bool(self.cfg.enabled and self.api_key)

    async def describe_segments(
        self, images: list[dict[str, Any]], hint: str = ""
    ) -> list[str]:
        if not self.ready or not images:
            return []
        limit = int(self.cfg.max_image_mb * 1024 * 1024)
        focus = "text" if _wants_text(hint) else "auto"
        prompt = self.cfg.prompt + (TEXT_EMPHASIS if focus == "text" else "")
        max_chars = 1800 if focus == "text" else 1400
        max_tokens = 2000 if focus == "text" else self.cfg.max_tokens
        results: list[str] = []
        for segment in images[: self.cfg.max_images_per_message]:
            try:
                data, mime = await self._load(segment, limit)
            except Exception as exc:
                log.warning("读取图片失败：%s", exc)
                continue
            if not data:
                continue
            digest = hashlib.sha1(data).hexdigest()
            key = f"{digest}:{focus}"
            description = self._cache.get(key)
            if description is None:
                description = await self._describe(
                    data, mime, prompt, max_chars, max_tokens,
                    feed_label="收到图片",
                )
                if not description and focus == "text":
                    description = await self._describe(
                        data, mime, self.cfg.prompt, 1400, self.cfg.max_tokens,
                        feed_label="收到图片",
                    )
                self._cache[key] = description
                if len(self._cache) > 100:
                    self._cache.pop(next(iter(self._cache)))
            if description:
                results.append(description)
        return results

    async def _load(self, segment: dict[str, Any], limit: int) -> tuple[bytes, str]:
        url = str(segment.get("url") or "").strip()
        file_value = str(segment.get("file") or "").strip()

        for raw in (url, file_value):
            if not raw:
                continue
            data = b""
            if raw.startswith("base64://"):
                data = base64.b64decode(raw[9:])
            elif raw.startswith(("http://", "https://")):
                response = await self._client.get(raw)
                response.raise_for_status()
                data = response.content
            elif raw.startswith("file://"):
                path = _file_uri_to_path(raw)
                if path.is_file():
                    data = path.read_bytes()
            else:
                path = Path(raw)
                if not path.is_absolute():
                    path = Path.cwd() / path
                if path.is_file():
                    data = path.read_bytes()
            if not data:
                continue
            if len(data) > limit:
                log.warning(
                    "图片太大，跳过：%.1fMB > %.1fMB",
                    len(data) / 1024 / 1024,
                    self.cfg.max_image_mb,
                )
                return b"", ""
            return data, _sniff_mime(data)
        return b"", ""

    async def load_bytes(self, segment: dict[str, Any]) -> tuple[bytes, str]:
        """给表情包学习用：把一条图片消息下载成 bytes。"""
        return await self._load(segment, int(self.cfg.max_image_mb * 1024 * 1024))

    async def describe_file(
        self,
        path: str | Path,
        prompt: str | None = None,
        max_chars: int = 450,
        max_tokens: int | None = None,
        feed_label: str | None = None,
    ) -> str:
        data = Path(path).read_bytes()
        if not data:
            return ""
        return await self._describe(
            data,
            _sniff_mime(data),
            prompt,
            max_chars,
            max_tokens,
            feed_label=feed_label,
        )

    async def _describe(
        self,
        data: bytes,
        mime: str,
        prompt: str | None = None,
        max_chars: int = 450,
        max_tokens: int | None = None,
        feed_label: str | None = None,
    ) -> str:
        image_bytes = data
        encoded = base64.b64encode(data).decode("ascii")
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt or self.cfg.prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime};base64,{encoded}"},
                        },
                    ],
                }
            ],
            "max_tokens": max_tokens or self.cfg.max_tokens,
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        for attempt in range(2):
            try:
                response = await self._client.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                )
            except httpx.HTTPError as exc:
                log.warning("图片识别请求失败（第 %d 次）：%s", attempt + 1, exc)
                await asyncio.sleep(1.5)
                continue

            if response.status_code == 200:
                try:
                    data = response.json()
                    usage = data.get("usage") or {}
                    prompt_tokens = int(usage.get("prompt_tokens") or 0)
                    completion_tokens = int(
                        usage.get("completion_tokens") or 0
                    )
                    self.prompt_tokens += prompt_tokens
                    self.completion_tokens += completion_tokens
                    record_usage(prompt_tokens, completion_tokens, self.model)
                    choice = data["choices"][0]["message"]
                    text = (choice.get("content") or "").strip()
                except (KeyError, IndexError, ValueError):
                    text = ""
                if not text:
                    if attempt == 0:
                        payload["max_tokens"] = min(
                            3000, int(payload["max_tokens"]) * 2
                        )
                        log.warning("视觉模型没有返回描述，增加 token 重试")
                        continue
                    log.warning("视觉模型没有返回描述（重试后仍为空）")
                    return ""
                text = " ".join(text.split())
                if self.feed is not None and feed_label:
                    label = f"{feed_label}：{text[:50]}" if text else feed_label
                    try:
                        await asyncio.to_thread(
                            self.feed.record_bytes,
                            image_bytes,
                            label,
                            "vision",
                        )
                    except Exception:
                        log.debug("记录视觉画面失败", exc_info=True)
                return text[:max_chars]
            if response.status_code in (429, 500, 502, 503, 504):
                log.warning("图片识别暂时失败：HTTP %s", response.status_code)
                await asyncio.sleep(1.5 * (attempt + 1))
                continue
            log.warning(
                "图片识别失败：HTTP %s %s",
                response.status_code,
                response.text[:200],
            )
            return ""
        return ""

    async def close(self) -> None:
        await self._client.aclose()
