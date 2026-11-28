"""滚动对话摘要：把「已确认事实 / 未解决 / 当前话题」分开记，避免绕旧问题。"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from .util import jaccard, tokenize

log = logging.getLogger("summary")

PROMPT = """从下面这段最近聊天里，整理一份给“下次回复”用的摘要。

要求：
- 只写聊天里明确出现、已经确认的事；不推测、不补全。
- 机器人自己说“画好了/发了/转了/做完了”不算已确认事实；只有出现图片、发送记录或对方确认时，才写成事实。
- 结合当前时间写；中午/白天不要把“晚安/准备睡/困死了”写进摘要，也不要把机器人自己说困当成现在该睡。
- facts：已经确认的事实（谁说了什么、谁发了什么、谁去没去），最多 5 条，每条 30 字内；用名字写清是谁，不要用“你/我”代替。
- open：只写最近 30 分钟里还在等回应的事，最多 3 条；旧摘要里的 open 如果在最近聊天里没再出现，就删掉；已经办完的不要写进来。
- topic：当前在聊什么，20 字内。
- 没有就返回空数组/空字符串。

只输出 JSON：
{"topic": "...", "facts": ["..."], "open": ["..."]}
"""


def _format(topic: str, facts: list[str], open_items: list[str]) -> str:
    lines: list[str] = []
    if topic:
        lines.append(f"【当前话题】{topic}")
    if facts:
        lines.append("【已确认】")
        lines.extend(f"- {item}" for item in facts[:5])
    if open_items:
        lines.append("【未解决】")
        lines.extend(f"- {item}" for item in open_items[:3])
    return "\n".join(lines)[:600]


async def refresh(
    store: Any,
    llm: Any,
    scope: str,
    force: bool = False,
) -> bool:
    """刷新某个会话的摘要；返回是否真的更新了。"""
    now = time.time()
    try:
        last = float(store.get_kv(f"chat_summary_at:{scope}", "0") or 0)
    except ValueError:
        last = 0.0
    if not force and now - last < 240:
        return False
    messages = store.recent_messages(scope, 30)
    if len(messages) < 4:
        return False
    transcript_lines = [
        f"{m.get('speaker_name') or ('小满' if m['role'] == 'bot' else '对方')}："
        f"{str(m.get('content') or '')[:140]}"
        for m in messages
    ]
    old = store.get_kv(f"chat_summary:{scope}", "")
    body = f"现在是 {time.strftime('%Y-%m-%d %H:%M')}。\n"
    if old:
        body += f"旧摘要（可能过期，只作参考）：\n{old[:400]}\n\n"
    body += "最近聊天：\n" + "\n".join(transcript_lines)
    try:
        data = await llm.chat_json(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象。"},
                {"role": "user", "content": PROMPT + "\n" + body},
            ],
            temperature=0.2,
            max_tokens=500,
        )
    except Exception:
        log.debug("刷新摘要失败：%s", scope, exc_info=True)
        return False
    topic = str(data.get("topic") or "").strip()[:40]
    facts = [
        str(item).strip()[:40]
        for item in (data.get("facts") or [])
        if str(item).strip()
    ][:5]
    open_items = [
        str(item).strip()[:40]
        for item in (data.get("open") or [])
        if str(item).strip()
    ][:3]
    closed_topics: list[str] = []
    for key in (f"closed_topic:{scope}", "closed_topic:owner"):
        try:
            raw = store.get_kv(key, "")
            data = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            data = {}
        if isinstance(data, dict) and float(data.get("until") or 0) > now:
            label = str(data.get("topic") or "").strip()
            if label:
                closed_topics.append(label)

    def _closed(text: str) -> bool:
        if not closed_topics:
            return False
        tokens = set(tokenize(text))
        for label in closed_topics:
            if label in text:
                return True
            if jaccard(tokens, set(tokenize(label))) > 0.2:
                return True
        return False

    if closed_topics:
        if topic and _closed(topic):
            topic = ""
        facts = [item for item in facts if not _closed(item)]
        open_items = [item for item in open_items if not _closed(item)]

    text = _format(topic, facts, open_items)
    if not text:
        # 该会话的内容都被收口/清空了，就把旧摘要和它名下的待办一起清掉
        try:
            raw_tasks = store.get_kv("owner_open_topics", "[]") or "[]"
            old_tasks = json.loads(raw_tasks)
        except (TypeError, ValueError):
            old_tasks = []
        if isinstance(old_tasks, list):
            store.set_kv(
                "owner_open_topics",
                json.dumps(
                    [
                        item
                        for item in old_tasks
                        if isinstance(item, dict)
                        and item.get("scope") != scope
                    ],
                    ensure_ascii=False,
                ),
            )
        store.set_kv(f"chat_summary:{scope}", "")
        store.set_kv(f"chat_summary_at:{scope}", now)
        return True

    # 把“还没解决的事”汇总到一份跨会话的待办里；私聊会看到，
    # 但群里不会看到别的群的待办，避免泄露。
    try:
        raw_tasks = store.get_kv("owner_open_topics", "[]") or "[]"
        tasks = json.loads(raw_tasks)
    except (TypeError, ValueError):
        tasks = []
    if not isinstance(tasks, list):
        tasks = []
    kept = []
    for item in tasks:
        if not isinstance(item, dict):
            continue
        if item.get("scope") == scope:
            continue
        if now - float(item.get("ts") or 0) > 21600:
            continue
        if _closed(str(item.get("text") or "")):
            continue
        kept.append(item)
    for item in open_items:
        if _closed(item):
            continue
        tokens = set(tokenize(item))
        if any(
            jaccard(tokens, set(tokenize(str(old.get("text") or "")))) > 0.6
            for old in kept
            if old.get("scope") == scope
        ):
            continue
        kept.append({"scope": scope, "text": item, "ts": now})
    store.set_kv(
        "owner_open_topics",
        json.dumps(kept[-20:], ensure_ascii=False),
    )
    store.set_kv(f"chat_summary:{scope}", text)
    store.set_kv(f"chat_summary_at:{scope}", now)
    log.info("摘要已刷新：%s", text.replace("\n", " / ")[:100])
    return True
