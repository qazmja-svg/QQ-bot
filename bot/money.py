from __future__ import annotations

import json
import time
from typing import Any

KV = "money"
LOG_KV = "money_log"
START = 25.0

PRICES: dict[str, float] = {
    # 吃的
    "辣条": 2,
    "包子": 3,
    "面包": 4,
    "烤肠": 4,
    "酸奶": 4,
    "饼干": 5,
    "泡面": 5,
    "便利店饭团": 6,
    "泡芙": 6,
    "薯片": 7,
    "便利店三明治": 8,
    "煎饼果子": 8,
    "薯条": 8,
    "巧克力": 8,
    "速冻饺子": 9,
    "冰淇淋": 9,
    "关东煮": 12,
    "小笼包": 12,
    "沙拉": 13,
    "蛋炒饭": 14,
    "卤味": 15,
    "麻辣烫": 18,
    "可乐鸡翅": 18,
    "汉堡": 20,
    "蛋糕": 22,
    "炸鸡": 25,
    # 喝的
    "白开水": 0,
    "豆浆": 3,
    "可乐": 3.5,
    "苏打水": 4,
    "牛奶": 5,
    "柠檬水": 6,
    "电解质水": 6,
    "果汁": 8,
    "热可可": 10,
    "咖啡": 10,
    "冰美式": 12,
    "奶茶": 15,
}

# 一样东西能顶多少饱/解多少渴（0~1）
SATIETY: dict[str, float] = {
    "辣条": 0.18, "包子": 0.3, "面包": 0.3, "烤肠": 0.22, "酸奶": 0.2,
    "饼干": 0.22, "泡面": 0.45, "便利店饭团": 0.45, "泡芙": 0.18,
    "薯片": 0.12, "便利店三明治": 0.5, "煎饼果子": 0.45, "薯条": 0.22,
    "巧克力": 0.12, "速冻饺子": 0.55, "冰淇淋": 0.12, "关东煮": 0.6,
    "小笼包": 0.5, "沙拉": 0.4, "蛋炒饭": 0.65, "卤味": 0.55,
    "麻辣烫": 0.75, "可乐鸡翅": 0.7, "汉堡": 0.8, "蛋糕": 0.25, "炸鸡": 0.8,
}
HYDRATION: dict[str, float] = {
    "白开水": 0.35, "豆浆": 0.3, "可乐": 0.28, "苏打水": 0.3,
    "牛奶": 0.35, "柠檬水": 0.3, "电解质水": 0.45, "果汁": 0.35,
    "热可可": 0.3, "咖啡": 0.3, "冰美式": 0.35, "奶茶": 0.4,
}

DRINK_NAMES = {
    "白开水", "豆浆", "可乐", "苏打水", "牛奶", "柠檬水",
    "电解质水", "果汁", "热可可", "咖啡", "冰美式", "奶茶",
}

ALLOWANCE = 20.0
ALLOWANCE_HOUR = 12

# 干什么活能挣多少：看视频、发呆、玩游戏不挣钱
ACTIVITY_EARN: dict[str, float] = {
    "browse": 3,
    "speech": 2,
    "think": 1,
    "tieba": 2,
    "rest": 0,
    "video": 0,
}


def balance(store: Any) -> float:
    try:
        return round(float(store.get_kv(KV, str(START)) or START), 1)
    except (TypeError, ValueError):
        return START


def _save(store: Any, value: float) -> float:
    value = round(max(0.0, min(9999.0, value)), 1)
    store.set_kv(KV, str(value))
    return value


def _log(store: Any, delta: float, reason: str) -> None:
    try:
        raw = store.get_kv(LOG_KV, "[]") or "[]"
        items = json.loads(raw)
    except (TypeError, ValueError):
        items = []
    if not isinstance(items, list):
        items = []
    items.append(
        {"ts": time.time(), "delta": round(delta, 1), "reason": reason[:60]}
    )
    store.set_kv(LOG_KV, json.dumps(items[-40:], ensure_ascii=False))


def earn(store: Any, amount: float, reason: str) -> float:
    if amount <= 0:
        return balance(store)
    value = _save(store, balance(store) + amount)
    _log(store, amount, reason)
    return value


def spend(store: Any, amount: float, reason: str) -> bool:
    current = balance(store)
    if amount > current + 1e-6:
        return False
    _save(store, current - amount)
    if amount > 0:
        _log(store, -amount, reason)
    return True


def is_drink(name: str) -> bool:
    return any(k in (name or "") for k in DRINK_NAMES)


def price_of(item: str) -> float | None:
    name = (item or "").strip()
    if not name:
        return None
    if name in PRICES:
        return PRICES[name]
    for key, value in PRICES.items():
        if key in name:
            return value
    return None


SHORT_NAMES: dict[str, tuple[str, ...]] = {
    "便利店三明治": ("三明治",),
    "便利店饭团": ("饭团",),
    "冰美式": ("美式",),
    "可乐鸡翅": ("鸡翅",),
    "速冻饺子": ("饺子",),
    "电解质水": ("电解质",),
}


def pick_item(text: str, allowed: list[str] | None = None) -> tuple[str, float] | None:
    """从她的话里认出她买的是哪样，按价目表取价格。"""
    text = text or ""
    names = list(allowed or []) + [k for k in PRICES if k not in (allowed or [])]
    # 长名字优先，免得“可乐”抢了“可乐鸡翅”
    for name in sorted(names, key=len, reverse=True):
        if name and name in text:
            return name, PRICES.get(name, 0.0)
    for name in sorted(names, key=len, reverse=True):
        for short in SHORT_NAMES.get(name, ()):
            if short in text:
                return name, PRICES.get(name, 0.0)
    return None


def earn_for_activity(store: Any, kind: str, title: str) -> float:
    amount = ACTIVITY_EARN.get(str(kind or ""), 0.0)
    if amount <= 0:
        return 0.0
    earn(store, amount, f"干完：{title}")
    return amount


def reward_for_task(instruction: str) -> float:
    """接的活按麻烦程度给钱：简单的 3 块，麻烦的 6~8 块。"""
    text = str(instruction or "")
    amount = 3.0
    if len(text) > 40:
        amount += 1.0
    if len(text) > 100:
        amount += 1.0
    if any(
        word in text
        for word in ("整理", "写", "翻译", "总结", "长", "代码", "文件", "查清楚")
    ):
        amount += 1.0
    if any(word in text for word in ("全部", "仔细", "认真", "一条条")):
        amount += 1.0
    return min(8.0, amount)


def maybe_allowance(store: Any, now: float | None = None) -> float:
    """每天 12 点发 20 块零花钱，一天只发一次。"""
    now = now or time.time()
    local = time.localtime(now)
    if local.tm_hour < ALLOWANCE_HOUR:
        return 0.0
    today = time.strftime("%Y-%m-%d", local)
    if store.get_kv("allowance_day", "") == today:
        return 0.0
    earn(store, ALLOWANCE, "今天的零花钱")
    store.set_kv("allowance_day", today)
    return ALLOWANCE


def log_lines(store: Any, limit: int = 8) -> list[str]:
    try:
        items = json.loads(store.get_kv(LOG_KV, "[]") or "[]")
    except (TypeError, ValueError):
        return []
    if not isinstance(items, list):
        return []
    lines = []
    for item in items[-limit:]:
        if not isinstance(item, dict):
            continue
        when = time.strftime("%m-%d %H:%M", time.localtime(float(item.get("ts") or 0)))
        delta = float(item.get("delta") or 0)
        sign = "+" if delta >= 0 else ""
        lines.append(f"- {when} {sign}{delta:g} 元 · {item.get('reason')}")
    return lines
