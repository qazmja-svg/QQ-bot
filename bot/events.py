"""日常随机事件：快递、下雨、灯泡坏了、邻居装修……

每天随机 2~3 件，落在白天醒着的时候；都会真的改她的状态（精力、疼、钱、心情），
并写进“刚才”记录，聊天时她自己会提。
"""

from __future__ import annotations

import json
import logging
import random
import time
from typing import Any

log = logging.getLogger("events")

EVENTS: list[dict[str, Any]] = [
    {
        "id": "package",
        "title": "快递到了驿站",
        "text": "驿站发短信说快递到了，晚上八点前不去拿就退回",
        "energy": -0.03,
    },
    {
        "id": "rain",
        "title": "下雨没收衣服",
        "text": "下楼倒垃圾才发现下雨了，晾在外面的衣服全湿透",
        "energy": -0.05,
        "mood": -0.04,
    },
    {
        "id": "bulb",
        "title": "灯泡坏了",
        "text": "头顶那颗灯泡闪了两下就灭了，桌上这块暗下来",
        "money": -8,
        "mood": -0.03,
    },
    {
        "id": "drill",
        "title": "楼上装修",
        "text": "楼上开始打电钻，一阵一阵，隔几秒就来一下",
        "mood": -0.06,
        "irritation": 0.08,
    },
    {
        "id": "net",
        "title": "网断了",
        "text": "网断了十几分钟，页面一直转圈，什么都干不了",
        "mood": -0.04,
        "irritation": 0.05,
    },
    {
        "id": "wrong_order",
        "title": "外卖送错",
        "text": "外卖送成别人的了，骑手说再送一趟得等半小时",
        "mood": -0.03,
    },
    {
        "id": "paper_cut",
        "title": "被纸划了",
        "text": "翻书时被纸边划了一下，食指上拉了道细口子",
        "pain": 0.22,
        "pain_site": "右手食指",
        "mood": -0.03,
    },
    {
        "id": "roach",
        "title": "看见蟑螂",
        "text": "墙角爬过去一只蟑螂，追了两步没打着，钻柜子底下了",
        "energy": -0.02,
        "mood": -0.05,
        "irritation": 0.06,
    },
    {
        "id": "water_off",
        "title": "停水",
        "text": "物业贴了通知，下午停水两小时，澡洗不成了",
        "mood": -0.04,
    },
    {
        "id": "toothpaste",
        "title": "牙膏挤完了",
        "text": "牙膏从中间挤到底，挤出来一点白色的都费劲",
        "mood": -0.02,
    },
    {
        "id": "fan",
        "title": "风扇响",
        "text": "电脑风扇开始有杂音，时有时无，听着心里发毛",
        "mood": -0.02,
        "irritation": 0.03,
    },
    {
        "id": "found_money",
        "title": "捡到钱",
        "text": "在楼道口捡到十块钱，折得很整齐，边上还沾着灰",
        "money": 10,
        "mood": 0.04,
    },
    {
        "id": "empty_fridge",
        "title": "冰箱空了",
        "text": "开冰箱才发现只剩半瓶水，鸡蛋格是空的",
        "mood": -0.03,
    },
    {
        "id": "phone_die",
        "title": "手机没电",
        "text": "手机没电，充电线找了半天，最后在沙发缝里摸到",
        "energy": -0.02,
        "irritation": 0.03,
    },
    {
        "id": "wrong_door",
        "title": "快递送错门",
        "text": "快递被放到隔壁门口，敲了半天门没人应",
        "energy": -0.03,
        "mood": -0.03,
    },
    {
        "id": "washer",
        "title": "洗衣机坏了",
        "text": "洗衣机转到一半停了，衣服泡在水里，只能捞出来手洗",
        "energy": -0.06,
        "pain": 0.08,
        "pain_site": "两只手",
        "mood": -0.04,
    },
    {
        "id": "keyboard_water",
        "title": "键盘进水",
        "text": "水杯碰倒，洒了小半杯在键盘上，几个键按下去发黏",
        "energy": -0.03,
        "mood": -0.05,
    },
    {
        "id": "mosquito",
        "title": "有蚊子",
        "text": "耳边一直有蚊子，开灯又找不着",
        "energy": -0.02,
        "mood": -0.04,
        "irritation": 0.05,
    },
    {
        "id": "sock",
        "title": "袜子只剩一只",
        "text": "收衣服时发现一只袜子不见了，翻了两遍洗衣篮也没有",
        "mood": -0.02,
    },
    {
        "id": "noodle_no_sauce",
        "title": "泡面没调料包",
        "text": "泡面拆开才发现没有调料包，只能拿开水泡面饼",
        "mood": -0.03,
    },
    {
        "id": "earphone",
        "title": "耳机一只没声",
        "text": "耳机左边突然没声了，拔下来重插还是一样",
        "mood": -0.03,
        "irritation": 0.03,
    },
    {
        "id": "floor_water",
        "title": "地板上有水",
        "text": "不知道哪来的水，地板上积了一小片，踩上去一脚凉",
        "energy": -0.01,
        "mood": -0.02,
    },
    {
        "id": "trash_bag",
        "title": "垃圾袋漏了",
        "text": "提垃圾袋的时候底漏了，汤水流了一路",
        "energy": -0.04,
        "mood": -0.04,
    },
    {
        "id": "door_lock",
        "title": "门锁卡住",
        "text": "门锁卡了一下，钥匙拧到一半拧不动，试了好几次才开",
        "energy": -0.02,
        "mood": -0.03,
    },
    {
        "id": "kettle",
        "title": "水壶烧干了",
        "text": "水壶烧干了才想起来，壶底一股糊味，得刷半天",
        "energy": -0.03,
        "mood": -0.03,
    },
    {
        "id": "upstairs_leak",
        "title": "楼上漏水",
        "text": "天花板靠窗那块洇出一小片水印，摸上去是湿的",
        "mood": -0.05,
        "irritation": 0.05,
    },
    {
        "id": "neighbor_fight",
        "title": "隔壁吵架",
        "text": "隔壁两口子吵起来了，隔着墙能听见动静",
        "mood": -0.03,
        "irritation": 0.04,
    },
    {
        "id": "missing_item",
        "title": "外卖少送",
        "text": "外卖到了才发现少了一份小菜，商家说下次补",
        "mood": -0.02,
    },
    {
        "id": "cold_floor",
        "title": "地板凉",
        "text": "光脚踩到地板上，凉得一激灵，脚趾蜷了一下",
        "mood": -0.02,
        "energy": -0.01,
    },
    {
        "id": "receipt",
        "title": "对账差钱",
        "text": "随手记的账对不上，差了十几块，怎么翻都想不起来花哪了",
        "mood": -0.03,
    },
    {
        "id": "deskmate_notes",
        "title": "林照借笔记",
        "text": "林照把笔记推过来，上面用铅笔标了两处“这里会考”",
        "mood": 0.04,
    },
    {
        "id": "teacher_call",
        "title": "被陈老师叫去办公室",
        "text": "陈老师把你的作文摊在桌上，说“你这篇写得像在赌气”",
        "mood": -0.04,
        "irritation": 0.04,
    },
    {
        "id": "zhou_egg",
        "title": "老周多给一颗蛋",
        "text": "结账时老周多塞了颗卤蛋，说“今天煮多了”",
        "mood": 0.05,
        "energy": 0.01,
    },
    {
        "id": "wu_soup",
        "title": "吴阿姨送汤",
        "text": "吴阿姨敲门，端来一碗排骨汤，顺口问“最近怎么总不见你出门”",
        "mood": 0.05,
        "energy": 0.02,
    },
    {
        "id": "club_review",
        "title": "沈知夏改稿",
        "text": "沈知夏看完你写的东西，只说了句“写得太用力”，然后把两处划掉了",
        "mood": -0.02,
    },
    {
        "id": "late_bus",
        "title": "错过末班车",
        "text": "在图书馆待过头，出来发现末班公交刚走，只能走回去",
        "energy": -0.06,
        "mood": -0.03,
    },
]

PLAN_KEY = "event_plan"
FIRED_KEY = "event_fired"


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def plan_day(now: float | None = None) -> list[dict[str, Any]]:
    """每天排 2~3 件，落在 09:00~22:00 之间。"""
    now = now or time.time()
    local = time.localtime(now)
    count = random.choice((2, 2, 3))
    plan: list[dict[str, Any]] = []
    used: set[int] = set()
    for _ in range(count):
        hour = random.randint(9, 21)
        minute = random.randint(0, 59)
        while hour * 60 + minute in used:
            minute = (minute + 17) % 60
        used.add(hour * 60 + minute)
        stamp = time.mktime(
            (
                local.tm_year,
                local.tm_mon,
                local.tm_mday,
                hour,
                minute,
                0,
                0,
                0,
                -1,
            )
        )
        plan.append({"ts": stamp, "fired": False})
    plan.sort(key=lambda item: item["ts"])
    return plan


def load_plan(store: Any) -> dict[str, Any] | None:
    try:
        raw = store.get_kv(PLAN_KEY, "") or ""
        data = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return None
    if not isinstance(data, dict) or data.get("date") != _today():
        return None
    return data


def save_plan(store: Any, plan: dict[str, Any]) -> None:
    store.set_kv(PLAN_KEY, json.dumps(plan, ensure_ascii=False))


def pick_event(store: Any) -> dict[str, Any]:
    try:
        used = json.loads(store.get_kv(FIRED_KEY, "[]") or "[]")
    except (TypeError, ValueError):
        used = []
    if not isinstance(used, list):
        used = []
    today = [str(x) for x in used if str(x).startswith(_today())]
    ids = {x.split(":", 1)[-1] for x in today}
    pool = [e for e in EVENTS if e["id"] not in ids] or EVENTS
    return random.choice(pool)


def mark_fired(store: Any, event_id: str) -> None:
    try:
        used = json.loads(store.get_kv(FIRED_KEY, "[]") or "[]")
    except (TypeError, ValueError):
        used = []
    if not isinstance(used, list):
        used = []
    used.append(f"{_today()}:{event_id}")
    store.set_kv(FIRED_KEY, json.dumps(used[-40:], ensure_ascii=False))


def apply(store: Any, body: Any, persona: Any, event: dict[str, Any]) -> str:
    """把事件落到她身上：精力、疼、钱、心情，再记一笔。"""
    now = time.time()
    energy = float(event.get("energy") or 0)
    if energy:
        body.data["energy"] = max(
            0.0, min(1.0, float(body.data["energy"]) + energy)
        )
    pain = float(event.get("pain") or 0)
    if pain:
        body.hurt(str(event.get("pain_site") or "身上"), pain, str(event.get("title") or ""), now)
    money = float(event.get("money") or 0)
    if money:
        from .money import earn, spend

        if money > 0:
            earn(store, money, f"意外之财：{event.get('title')}")
        else:
            spend(store, abs(money), f"意外开销：{event.get('title')}")
    mood = float(event.get("mood") or 0)
    irritation = float(event.get("irritation") or 0)
    if mood or irritation:
        try:
            persona.mood["valence"] = max(
                -1.0, min(1.0, float(persona.mood.get("valence", 0.0)) + mood)
            )
            persona.mood["irritation"] = max(
                0.0,
                min(1.0, float(persona.mood.get("irritation", 0.0)) + irritation),
            )
            persona.save()
        except Exception:
            log.debug("事件情绪更新失败", exc_info=True)

    text = f"刚才出了件事：{event.get('text')}"
    body.note(text, now)
    try:
        store.add_memory(
            text,
            kind="episode",
            subject="self",
            scope=None,
            importance=0.45,
            source="event",
        )
    except Exception:
        log.debug("事件记记忆失败", exc_info=True)
    return text
