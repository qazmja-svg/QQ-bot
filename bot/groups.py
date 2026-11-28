"""群聊话题状态：每个群记住当前话题和还没接的事，回复前先对一眼。"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

log = logging.getLogger("groups")

PROMPT = """看下面这个群最近的消息，整理成给“插话前”用的状态。

要求：
- topic：现在主要在聊什么，20 字内；
- open：只写最近 30 分钟里还没被回应的事，最多 3 条，每条 20 字内；旧话题最近没人提就删掉；
- participants：刚才主要在说话的人，最多 4 个昵称；
- 只写消息里明确出现的，不推测。
- 已经明确答复/已经办完的事不要写进 open；机器人自己追问的事也不算 open。

只输出 JSON：{"topic": "...", "open": ["..."], "participants": ["..."]}
"""


async def refresh(store: Any, llm: Any, scope: str) -> bool:
    messages = store.recent_messages(scope, 25)
    if len(messages) < 4:
        return False
    lines = [
        f"{'你' if m['role'] == 'bot' else (m.get('speaker_name') or '群友')}："
        f"{str(m.get('content') or '')[:100]}"
        for m in messages
    ]
    try:
        data = await llm.chat_json(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象。"},
                {"role": "user", "content": PROMPT + "\n最近消息：\n" + "\n".join(lines)},
            ],
            temperature=0.2,
            max_tokens=300,
        )
    except Exception:
        log.debug("群话题刷新失败：%s", scope, exc_info=True)
        return False
    closed_topics: list[str] = []
    for key in (f"closed_topic:{scope}", "closed_topic:owner"):
        try:
            raw = store.get_kv(key, "")
            closed = json.loads(raw) if raw else {}
        except (TypeError, ValueError):
            closed = {}
        if isinstance(closed, dict) and float(closed.get("until") or 0) > time.time():
            label = str(closed.get("topic") or "").strip()
            if label:
                closed_topics.append(label)

    def _closed(text: str) -> bool:
        return any(label in text or text in label for label in closed_topics)

    topic_text = str(data.get("topic") or "").strip()[:40]
    if topic_text and _closed(topic_text):
        topic_text = ""
    open_items = [
        str(item).strip()[:40]
        for item in (data.get("open") or [])
        if str(item).strip() and not _closed(str(item))
    ][:3]
    state = {
        "topic": topic_text,
        "open": open_items,
        "participants": [
            str(item).strip()[:20]
            for item in (data.get("participants") or [])
            if str(item).strip()
        ][:4],
        "updated": time.time(),
    }
    if not state["topic"] and not state["open"]:
        return False
    store.set_kv(f"group_state:{scope}", json.dumps(state, ensure_ascii=False))
    log.info(
        "群话题已刷新：%s", state["topic"] or "（无主题）",
    )
    return True


def block(store: Any, scope: str) -> str:
    try:
        state = json.loads(store.get_kv(f"group_state:{scope}", "{}") or "{}")
    except (TypeError, ValueError):
        return ""
    if not isinstance(state, dict):
        return ""
    age = time.time() - float(state.get("updated") or 0)
    if age > 45 * 60:
        return ""
    lines: list[str] = []
    if state.get("topic"):
        lines.append(f"当前话题：{state['topic']}")
    if state.get("open"):
        lines.append("还没接的事：" + "；".join(state["open"][:3]))
    if state.get("participants"):
        lines.append("刚才主要在说话：" + "、".join(state["participants"][:4]))
    if not lines:
        return ""
    lines.append(
        "只在你确实能接上时提一句；没人再提的旧话题就丢掉，别强行联系，也别重复聊完的事。"
    )
    return "\n".join(lines)
