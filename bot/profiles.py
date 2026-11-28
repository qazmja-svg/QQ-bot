from __future__ import annotations

from typing import Any


def profile_text(profile: dict[str, Any] | None, default: str = "（还不熟）") -> str:
    """把画像压成一段给模型看的短文本。"""
    if not profile:
        return default
    data = profile.get("data") or {}
    bits: list[str] = []
    summary = str(profile.get("summary") or "").strip()
    if summary:
        bits.append(summary)
    for key, label in (
        ("likes", "喜欢"),
        ("dislikes", "反感"),
        ("share_topics", "会接的话题"),
    ):
        values = data.get(key)
        if isinstance(values, list) and values:
            bits.append(label + "：" + "、".join(str(item)[:20] for item in values[:6]))
    recent = str(data.get("recent") or "").strip()
    if recent:
        bits.append("最近：" + recent[:80])
    evidence = data.get("evidence")
    if isinstance(evidence, list) and evidence:
        bits.append("具体事例：" + "；".join(str(item)[:30] for item in evidence[-3:]))
    style = str(data.get("share_style") or data.get("tone") or "").strip()
    if style:
        bits.append("说话风格：" + style[:80])
    if data.get("share_ok") is False:
        bits.append("不太欢迎随手分享")
    if data.get("proactive_ok") is False:
        bits.append("不太欢迎主动找他")
    return "；".join(bits) or default
