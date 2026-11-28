"""示例城的世界主持人（KP）。

每隔一段时间推进一次世界：同学在干什么、街上有事、谁心情不好。
产出压成一小段，进小满的提示词；她自己决定要不要提。

只写世界，不写小满的内心，也不替她做决定。
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from .config import Config
from .world import World

log = logging.getLogger("keeper")

STATE_NAME = "world_state.json"
INTERVAL_SECONDS = 60 * 60
ACTIVE_HOURS = (7, 23)
MAX_TICKS_PER_DAY = 12

PROMPT = """你是《示例城》的世界主持人（KP）。小满是示例城高中高二（1）班的学生。
你只推进世界：同学、老师、邻居此刻在做什么，街上、学校里发生了什么。
不要写小满的内心，不要替她做决定，不要编超自然的事。

现在是 {date} {clock}（{weekday}）。
{place}

【世界设定】
{school}
{people}
{places}

【上一轮世界状态】
{state}

请把时间往前推 1 小时，给出：
- digest：一句话说现在外面最值得注意的事（不超过 40 字）
- npc：2~3 个人此刻在做什么、什么状态（只从上面的人里选）
- notes：0~2 件小满可能注意到的小事（不超过 30 字一条）

只输出 JSON：
{{"digest": "...", "npc": [{{"name": "林照", "doing": "...", "mood": "困"}}], "notes": ["..."]}}"""


def _state_path(cfg: Config) -> Path:
    return cfg.root / "data" / STATE_NAME


def load_state(cfg: Config) -> dict[str, Any]:
    try:
        data = json.loads(_state_path(cfg).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def save_state(cfg: Config, state: dict[str, Any]) -> None:
    path = _state_path(cfg)
    try:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        tmp.replace(path)
    except OSError:
        log.debug("写世界状态失败", exc_info=True)


def due(cfg: Config, now: float | None = None) -> bool:
    now = now or time.time()
    local = time.localtime(now)
    if not (ACTIVE_HOURS[0] <= local.tm_hour < ACTIVE_HOURS[1]):
        return False
    state = load_state(cfg)
    last = float(state.get("last_tick") or 0)
    if now - last < INTERVAL_SECONDS:
        return False
    day = time.strftime("%Y-%m-%d", local)
    if state.get("day") != day:
        state["day"] = day
        state["ticks"] = 0
        save_state(cfg, state)
    if int(state.get("ticks") or 0) >= MAX_TICKS_PER_DAY:
        return False
    return True


def _state_brief(state: dict[str, Any]) -> str:
    digest = str(state.get("digest") or "").strip()
    npc = state.get("npc") or {}
    lines = []
    if digest:
        lines.append("上次：" + digest)
    for name, item in list(npc.items())[:3]:
        if isinstance(item, dict):
            lines.append(
                f"{name}：{item.get('doing') or '没什么特别的'}"
                + (f"（{item.get('mood')}）" if item.get("mood") else "")
            )
    return "\n".join(lines) or "（刚开始，还没什么）"


async def tick(cfg: Config, store: Any, llm: Any, now: float | None = None) -> bool:
    """推进一小时的世界；成功返回 True。"""
    if not due(cfg, now):
        return False
    now = now or time.time()
    world = World(cfg.root / "data" / world_name(cfg))
    info = world.current(now)
    data_world = world.data
    school = json.dumps(data_world.get("school") or {}, ensure_ascii=False)
    people = "\n".join(
        f"- {p.get('name')}（{p.get('role')}）：{p.get('how') or ''}"
        for p in data_world.get("people") or []
    )
    places = "、".join(str(p.get("name")) for p in data_world.get("places") or [])
    state = load_state(cfg)
    place = ""
    if info:
        place = f"现在{info.get('weekday')}，{info.get('clock')}。"
        if info.get("period"):
            place += f"{info['period'].get('name')}，{info.get('subject')}。"
    custom = world.free_text(cfg.root)
    if custom:
        people = (people + "\n【玩家自己写的世界观】\n" + custom).strip()
    prompt = PROMPT.format(
        date=time.strftime("%Y-%m-%d", time.localtime(now)),
        clock=time.strftime("%H:%M", time.localtime(now)),
        weekday=(info or {}).get("weekday") or "",
        place=place,
        school=school,
        people=people,
        places=places,
        state=_state_brief(state),
    )
    try:
        data = await llm.chat_json(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象，不要解释。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.8,
            max_tokens=600,
        )
    except Exception:
        log.debug("世界推进失败", exc_info=True)
        return False
    if not isinstance(data, dict):
        return False
    digest = str(data.get("digest") or "").strip()[:60]
    npc_raw = data.get("npc") if isinstance(data.get("npc"), list) else []
    npc: dict[str, Any] = {}
    valid = {str(p.get("name")) for p in data_world.get("people") or []}
    for item in npc_raw[:3]:
        if not isinstance(item, dict):
            continue
        name = str(item.get("name") or "").strip()
        if name not in valid:
            continue
        npc[name] = {
            "doing": str(item.get("doing") or "").strip()[:40],
            "mood": str(item.get("mood") or "").strip()[:10],
        }
    notes = [
        str(x).strip()[:40]
        for x in (data.get("notes") or [])
        if str(x).strip()
    ][:2]
    state.update(
        {
            "last_tick": now,
            "digest": digest,
            "npc": npc,
            "notes": notes,
            "ticks": int(state.get("ticks") or 0) + 1,
            "day": time.strftime("%Y-%m-%d", time.localtime(now)),
        }
    )
    save_state(cfg, state)
    try:
        store.set_kv(
            "world_digest",
            json.dumps(
                {"ts": now, "digest": digest, "npc": npc, "notes": notes},
                ensure_ascii=False,
            ),
        )
    except Exception:
        log.debug("写世界摘要失败", exc_info=True)
    log.info(
        "世界推进：%s | %s",
        digest or "（无）",
        "；".join(
            f"{name}{item['doing']}" for name, item in npc.items()
        )[:120],
    )
    return True


def world_name(cfg: Config) -> str:
    return "world.json"


def block(cfg: Config, max_age: float = 3 * 3600) -> str:
    """给提示词用的世界动态；太旧就不提。"""
    state = load_state(cfg)
    ts = float(state.get("last_tick") or 0)
    if not ts or time.time() - ts > max_age:
        return ""
    digest = str(state.get("digest") or "").strip()
    npc = state.get("npc") or {}
    lines = []
    if digest:
        lines.append(f"- {digest}")
    for name, item in list(npc.items())[:3]:
        if not isinstance(item, dict):
            continue
        doing = str(item.get("doing") or "").strip()
        if doing:
            mood = str(item.get("mood") or "").strip()
            lines.append(f"- {name}在{doing}" + (f"，{mood}" if mood else ""))
    notes = [str(x) for x in state.get("notes") or [] if str(x).strip()]
    for note in notes[:2]:
        lines.append(f"- {note}")
    if not lines:
        return ""
    return "\n【外面的动静（你听来的，不一定全对）】\n" + "\n".join(lines) + "\n"
