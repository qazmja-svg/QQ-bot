"""把“记住/转发/翻聊天”这类请求解析成可执行动作。"""

from __future__ import annotations

import re
from typing import Any

REMEMBER_RE = re.compile(
    r"(?:帮我)?(?:记一下|记住|记下|别忘(?:了)?)[：:，,\s]*(.+)$", re.S
)
SEND_RE = re.compile(
    r"(?:把|将)?\s*(.*?)\s*(?:发给他|发给她|发给|转发给|转给他|转给她|"
    r"发到群里|发群里|发到群|贴给他|贴给她)",
    re.S,
)
QUOTE_SPLIT_RE = re.compile(r"[：:]\s*")
VAGUE = {"这条", "那条", "这句话", "那句话", "刚才那条", "上面那条", "这条消息"}


def extract_remember(text: str) -> str:
    match = REMEMBER_RE.search(text or "")
    if not match:
        return ""
    return match.group(1).strip("。！!？? \n")[:300]


def extract_send(text: str) -> tuple[str, str]:
    """返回 (要发的正文, 目标描述)；解析不出来就给空正文。"""
    raw = (text or "").strip()
    match = SEND_RE.search(raw)
    if not match:
        return "", ""
    head = match.group(1).strip(" 的这条句话")
    tail = raw[match.end() :].strip(" ：:，,。")
    if "：" in raw or ":" in raw:
        parts = QUOTE_SPLIT_RE.split(raw, 1)
        if len(parts) == 2 and parts[1].strip():
            tail = parts[1].strip()
    content = tail or head
    content = content.strip("“”\"' ")
    return content[:300], head[:40]


def resolve_content(store: Any, scope: str, content: str) -> str:
    """“把这条发给他”里的“这条”，换成她刚说过的那句。"""
    if content and content not in VAGUE:
        return content
    try:
        messages = store.recent_messages(scope, 6)
    except Exception:
        return ""
    for message in reversed(messages):
        if message.get("role") == "bot":
            text = str(message.get("content") or "").strip()
            if text:
                return text[:300]
    return ""
