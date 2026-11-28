"""按语境判断主人这句话是不是在让机器人做事。"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import Any

log = logging.getLogger("intent")

INTENTS = (
    "game_start",     # 让她去玩/继续玩
    "game_stop",      # 让她别玩/停下
    "game_status",    # 问进度
    "screenshot",     # 要她截屏
    "draw",           # 要她画图
    "search",         # 要她查/搜东西
    "chat",           # 普通聊天
)

PROMPT = """你在判断主人这句话是不是在「让机器人做事」，以及要她做什么。

要结合最近几句的语境，不要只抓单个词：
- “你玩会2048吧，试试今天能不能突破3000分” → 是让她玩：game_start
- “你能玩2048吗”“你会不会玩2048” → 只是在问能力，不是让她现在玩：chat
- “别人都在玩2048”“他昨天玩2048” → 在说别人：chat
- “别玩了”“先停一下” → game_stop
- “玩到哪了”“多少分了” → game_status
- “帮我截个屏”“看看我屏幕上” → screenshot
- “给我画只猫” → draw
- “帮我查一下今天的赛程” → search

只输出 JSON：
{"intent": "game_start|game_stop|game_status|screenshot|draw|search|chat",
 "target": "bot|other|none", "why": "10字内理由"}

target 表示这句话的动作对象：让机器人做=bot，说别人=other，只是闲聊=none。
"""

CACHE_KEY = "intent_cache"
CACHE_TTL = 3600
CACHE_MAX = 200


def _cache_load(store: Any) -> dict[str, Any]:
    try:
        raw = json.loads(store.get_kv(CACHE_KEY, "{}") or "{}")
    except (TypeError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _cache_get(store: Any, key: str) -> dict[str, Any] | None:
    cache = _cache_load(store)
    item = cache.get(key)
    if not isinstance(item, dict):
        return None
    if time.time() - float(item.get("ts") or 0) > CACHE_TTL:
        return None
    return item


def _cache_put(store: Any, key: str, result: dict[str, Any]) -> None:
    cache = _cache_load(store)
    cache[key] = {**result, "ts": time.time()}
    top = sorted(
        cache.items(), key=lambda item: -float(item[1].get("ts") or 0)
    )[:CACHE_MAX]
    store.set_kv(CACHE_KEY, json.dumps(dict(top), ensure_ascii=False))


async def classify(
    store: Any,
    llm: Any,
    text: str,
    context: list[str],
) -> dict[str, Any]:
    """返回 {intent, target, why}；判断不了就返回 chat/none。"""
    text = (text or "").strip()
    if not text or llm is None:
        return {"intent": "chat", "target": "none", "why": "空"}
    key = hashlib.md5(
        (text + "|" + "|".join(context[-3:])).encode("utf-8")
    ).hexdigest()
    cached = _cache_get(store, key)
    if cached is not None:
        return cached
    body = "最近几句：\n" + ("\n".join(context[-6:]) or "（无）")
    body += f"\n\n主人这句：{text[:200]}"
    try:
        data = await llm.chat_json(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象。"},
                {"role": "user", "content": PROMPT + "\n" + body},
            ],
            temperature=0.1,
            max_tokens=120,
        )
    except Exception:
        log.debug("意图判断失败", exc_info=True)
        return {"intent": "chat", "target": "none", "why": "失败"}
    intent = str(data.get("intent") or "chat").strip()
    if intent not in INTENTS:
        intent = "chat"
    result = {
        "intent": intent,
        "target": str(data.get("target") or "none").strip(),
        "why": str(data.get("why") or "")[:20],
    }
    _cache_put(store, key, result)
    return result
