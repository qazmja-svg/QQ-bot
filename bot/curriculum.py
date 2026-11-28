"""自动课程：每天用一点自主额度，挑一件失败过的技能或新目标练一练。

不抢聊天额度，也不越过日程预算；练完记一条 episode，失败会加重“没做成”的情绪。
"""

from __future__ import annotations

import asyncio
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from .persona import Persona
from .skills import SkillLibrary
from .tokens import usage_bucket

log = logging.getLogger("curriculum")

SETTINGS = {
    "enabled": True,
    "hour": 10,
    "min_remaining_tokens": 8000,
}

TEMPLATES = (
    "打开贴吧「{topic}」吧，读首页帖子标题和回复数",
    "去 B 站搜「{topic}」，读搜索结果里的视频标题和播放量",
    "用浏览器搜「{topic} 最新消息」，读搜索结果里的标题和摘要",
)


def _settings_path(root: Path) -> Path:
    return root / "data" / "skills" / "curriculum.json"


def load_settings(root: Path) -> dict[str, Any]:
    data = dict(SETTINGS)
    try:
        raw = json.loads(_settings_path(root).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return data
    if isinstance(raw, dict):
        for key in data:
            if key in raw:
                data[key] = raw[key]
    return data


def _today() -> str:
    return time.strftime("%Y-%m-%d")


def _top_topic(persona: Persona) -> str:
    if persona.interests:
        return max(persona.interests.items(), key=lambda item: item[1])[0]
    return "游戏"


def _practice_goal(persona: Persona, store: Any) -> str:
    topic = _top_topic(persona)
    try:
        index = int(store.get_kv("curriculum_template_index", "0") or 0)
    except ValueError:
        index = 0
    return TEMPLATES[index % len(TEMPLATES)]


def _pick_weak(skills: list[dict[str, Any]]) -> dict[str, Any] | None:
    candidates = [
        skill
        for skill in skills
        if skill.get("enabled", True)
        and (
            int(skill.get("consecutive_failures", 0)) > 0
            or int(skill.get("success_count", 0)) == 0
        )
    ]
    if not candidates:
        return None
    candidates.sort(
        key=lambda skill: (
            -int(skill.get("consecutive_failures", 0)),
            float(skill.get("last_used", 0)),
        )
    )
    return candidates[0]


def _spent(store: Any, day: str) -> int:
    try:
        return int(store.get_kv(f"life_tokens:{day}", "0") or 0)
    except ValueError:
        return 0


async def run_curriculum(
    cfg: Any,
    store: Any,
    persona: Persona,
    llm: Any,
    browser: Any,
    force: bool = False,
    skill_id: str | None = None,
    topic: str | None = None,
) -> dict[str, Any]:
    settings = load_settings(cfg.root)
    if not settings.get("enabled", True) and not force:
        return {"status": "disabled"}
    if browser is None:
        return {"status": "no_browser"}
    day = _today()
    if not force and store.get_kv("curriculum_last_day", "") == day:
        return {"status": "done"}
    if not force and time.localtime().tm_hour < int(settings.get("hour", 10)):
        return {"status": "waiting"}

    budget = int(getattr(cfg.life, "daily_token_budget", 0) or 0)
    reserve = int(settings.get("min_remaining_tokens", 8000))
    if budget and _spent(store, day) + reserve >= budget:
        store.set_kv("curriculum_last_day", day)
        store.set_kv("curriculum_last_result", "今天额度不够，先不练")
        return {"status": "budget"}

    library = SkillLibrary(cfg.root, store, llm, browser, persona)
    target = library.get(skill_id) if skill_id else None
    if target is None:
        target = _pick_weak(library.load_all())
    goal = (
        str(target.get("goal") or "")
        if target
        else _practice_goal(persona, store)
    )
    params = {"topic": (topic or _top_topic(persona)).strip() or "游戏"}
    result: dict[str, Any] = {}
    try:
        with usage_bucket("life"):
            result = await library.practice(
                goal,
                skill_id=str(target.get("id")) if target else None,
                params=params,
            )
    except Exception:
        log.exception("自动课程执行失败")
        result = {"ok": False, "why": "执行出错", "goal": goal}

    ok = bool(result.get("ok"))
    why = str(result.get("why") or "")[:80]
    display_goal = str(goal).replace("{topic}", str(params.get("topic") or ""))
    if not ok and result.get("learned"):
        try:
            index = int(store.get_kv("curriculum_template_index", "0") or 0)
        except ValueError:
            index = 0
        store.set_kv("curriculum_template_index", (index + 1) % len(TEMPLATES))
    store.set_kv("curriculum_last_day", day)
    store.set_kv("curriculum_last_at", time.time())
    store.set_kv(
        "curriculum_last_result",
        f"{'练成' if ok else '没练成'}：{display_goal[:50]}（{why}）",
    )
    if ok:
        persona.appraise("task_done", 0.6, note="练会一个技能")
        memory = f"今天自己练成了：{display_goal[:60]}。{why}"
    else:
        persona.appraise("task_failed", 0.6, note="技能没练成")
        memory = f"今天自己练「{display_goal[:60]}」没成：{why}"
    try:
        store.add_memory(
            memory,
            kind="episode",
            subject="self",
            scope=None,
            importance=0.5,
            source="life",
        )
        persona.record("skill", memory[:80])
        persona.save()
    except Exception:
        log.debug("记录练习结果失败", exc_info=True)
    log.info("自动课程：%s", store.get_kv("curriculum_last_result", "")[:100])
    return {"status": "ran", "ok": ok, "goal": goal, "why": why, **result}


async def curriculum_scheduler(
    cfg: Any, store: Any, persona: Persona, llm: Any, browser: Any
) -> None:
    flag = cfg.root / "data" / "skills" / "practice_now.flag"
    while True:
        force = False
        skill_id: str | None = None
        topic: str | None = None
        try:
            if flag.exists():
                try:
                    payload = json.loads(flag.read_text(encoding="utf-8") or "{}")
                except (OSError, json.JSONDecodeError):
                    payload = {}
                if isinstance(payload, dict):
                    skill_id = str(payload.get("skill_id") or "") or None
                    topic = str(payload.get("topic") or "") or None
                flag.unlink(missing_ok=True)
                force = True
            await run_curriculum(
                cfg,
                store,
                persona,
                llm,
                browser,
                force=force,
                skill_id=skill_id,
                topic=topic,
            )
        except Exception:
            log.exception("自动课程调度出错")
        await asyncio.sleep(60)
