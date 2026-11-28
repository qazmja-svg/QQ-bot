"""主流模型厂商的接入预设。

除了 Anthropic，其余都走 OpenAI 兼容的 /chat/completions；
模型名只做输入建议，真实可用列表可以在设置里点「拉取可用模型」。
"""

from __future__ import annotations

from typing import Any

PROVIDERS: tuple[dict[str, Any], ...] = (
    {
        "id": "deepseek",
        "label": "DeepSeek",
        "base_url": "https://api.deepseek.com",
        "api_style": "openai",
        "key_hint": "sk-...",
        "models": [
            "deepseek-chat",
            "deepseek-reasoner",
            "deepseek-v4-pro",
            "deepseek-flash",
        ],
        "vision_models": ["deepseek-flash"],
        "note": "官方接口，便宜，中文稳。",
    },
    {
        "id": "moonshot",
        "label": "Kimi / 月之暗面",
        "base_url": "https://api.moonshot.cn/v1",
        "api_style": "openai",
        "key_hint": "sk-...",
        "models": ["kimi-k3.1-pro", "kimi-k3", "kimi-k2.6"],
        "vision_models": ["kimi-k2.6"],
        "note": "长上下文，说话比较自然。",
    },
    {
        "id": "zhipu",
        "label": "智谱 GLM",
        "base_url": "https://open.bigmodel.cn/api/paas/v4",
        "api_style": "openai",
        "key_hint": "id.secret",
        "models": ["glm-5.1", "glm-5", "glm-4.6", "glm-4.7-flash"],
        "vision_models": ["glm-4.6v", "glm-4.6"],
        "note": "国内直连，GLM 系列有便宜的小模型。",
    },
    {
        "id": "qwen",
        "label": "通义千问 Qwen",
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "api_style": "openai",
        "key_hint": "sk-...",
        "models": ["qwen3.8-max", "qwen3.7-plus", "qwen3.7-flash", "qwen-plus"],
        "vision_models": ["qwen-vl-max", "qwen3.5-omni-plus"],
        "note": "阿里云百炼的 OpenAI 兼容地址。",
    },
    {
        "id": "anthropic",
        "label": "Claude（Anthropic 直连）",
        "base_url": "https://api.anthropic.com",
        "api_style": "anthropic",
        "key_hint": "sk-ant-...",
        "models": ["claude-sonnet-5-5", "claude-opus-5-5", "claude-haiku-4-5"],
        "vision_models": [],
        "note": "原生 Messages 接口，浏览器工具调用也支持。",
    },
    {
        "id": "openrouter",
        "label": "OpenRouter（聚合）",
        "base_url": "https://openrouter.ai/api/v1",
        "api_style": "openai",
        "key_hint": "sk-or-...",
        "models": [
            "anthropic/claude-sonnet-5.5",
            "openai/gpt-5.6",
            "google/gemini-3.6-flash",
            "deepseek/deepseek-chat",
        ],
        "vision_models": ["google/gemini-3.6-flash", "anthropic/claude-sonnet-5.5"],
        "note": "一个 Key 调很多家，模型名带厂商前缀。",
    },
    {
        "id": "siliconflow",
        "label": "硅基流动 SiliconFlow",
        "base_url": "https://api.siliconflow.cn/v1",
        "api_style": "openai",
        "key_hint": "sk-...",
        "models": [
            "deepseek-ai/DeepSeek-V3.2",
            "Qwen/Qwen3.5-Plus",
            "zai-org/GLM-4.6",
        ],
        "vision_models": ["Qwen/Qwen3.5-VL"],
        "note": "国内聚合，模型名带组织前缀。",
    },
    {
        "id": "custom",
        "label": "自定义（OpenAI 兼容）",
        "base_url": "",
        "api_style": "openai",
        "key_hint": "sk-...",
        "models": [],
        "vision_models": [],
        "note": "填自己的 base_url，任何 OpenAI 兼容服务都能接。",
    },
)


def provider(provider_id: str) -> dict[str, Any]:
    for item in PROVIDERS:
        if item["id"] == provider_id:
            return item
    return PROVIDERS[0]


def public_list() -> list[dict[str, Any]]:
    return [
        {
            "id": item["id"],
            "label": item["label"],
            "base_url": item["base_url"],
            "api_style": item["api_style"],
            "key_hint": item["key_hint"],
            "models": list(item["models"]),
            "vision_models": list(item.get("vision_models") or []),
            "note": item["note"],
        }
        for item in PROVIDERS
    ]
