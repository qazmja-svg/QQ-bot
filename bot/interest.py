from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .persona import Persona
from .util import clamp, detect_tone

EMOTION_WORDS = (
    "累", "烦", "难受", "睡不着", "失眠", "焦虑", "开心", "难过", "生气",
    "委屈", "疼", "加班", "熬夜", "害怕", "孤独", "压力", "想哭", "崩溃",
    "无聊", "郁闷", "心累", "烦死",
)

RELATION_WORDS = (
    "记得", "想你", "我们", "以前", "之前", "你上次", "你说", "陪我", "等你",
)

GENERIC_NOISE = ("在吗", "在么", "早安", "晚安", "吃了吗", "睡了吗", "好的", "嗯", "哦")


@dataclass
class Interest:
    score: float
    target: int
    reason: str


def _interest_items(interests: Any) -> list[tuple[str, float]]:
    if isinstance(interests, dict):
        items: list[tuple[str, float]] = []
        for key, value in interests.items():
            try:
                weight = clamp(float(value), 0.0, 1.0)
            except (TypeError, ValueError):
                continue
            if weight >= 0.12:
                items.append((str(key), weight))
        return items
    return [(str(key), 0.7) for key in (interests or []) if str(key).strip()]


def score_interest(
    text: str,
    persona: Persona,
    user: dict[str, Any] | None,
    interests: Any,
) -> Interest:
    """估一个 0~1 的“想聊程度”，并给出这一轮最多发几条。"""
    text = (text or "").strip()
    if not text:
        return Interest(0.2, 1, "空消息")
    lowered = text.lower()
    tone = detect_tone(text)
    score = 0.30
    reasons: list[str] = []
    length = len(text)

    if length >= 15:
        score += 0.05
    if length >= 40:
        score += 0.08
    if length >= 80:
        score += 0.05
    if length >= 12 and any(
        word in lowered for word in ("我", "今天", "昨天", "最近", "刚", "加班", "搬", "忙")
    ):
        score += 0.06
        reasons.append("个人近况")
    if tone.question:
        score += 0.08
    if tone.warmth > 0:
        score += min(0.08, 0.08 * tone.warmth)
        reasons.append("亲近")

    emotion_hits = [word for word in EMOTION_WORDS if word in lowered]
    if emotion_hits:
        score += 0.18
        reasons.append("情绪:" + emotion_hits[0])

    interest_hits = [
        (word, weight)
        for word, weight in _interest_items(interests)
        if word and word.lower() in lowered
    ]
    related_hits: list[tuple[str, str, float]] = []
    if not interest_hits:
        for topic, weight in _interest_items(interests):
            for keyword in persona.interest_keywords.get(topic, []):
                if keyword and keyword.lower() in lowered:
                    related_hits.append((keyword, topic, weight))
    if interest_hits:
        best = max(weight for _, weight in interest_hits)
        score += min(0.32, 0.16 + 0.16 * best + 0.02 * (len(interest_hits) - 1))
        reasons.append("兴趣:" + "/".join(word for word, _ in interest_hits[:2]))
    elif related_hits:
        best = max(weight for _, _, weight in related_hits)
        score += min(0.30, 0.12 + 0.16 * best + 0.02 * (len(related_hits) - 1))
        reasons.append(
            "相关:"
            + "/".join(f"{keyword}→{topic}" for keyword, topic, _ in related_hits[:2])
        )

    if any(word in lowered for word in RELATION_WORDS):
        score += 0.06
        reasons.append("关系")

    affinity = float((user or {}).get("affinity") or 0.0)
    score += 0.10 * max(affinity, 0.0)
    score += 0.08 * persona.traits["curiosity"]
    score += 0.05 * persona.traits["playfulness"]
    score += 0.04 * persona.traits["warmth"]
    score += 0.08 * max(float(persona.mood["valence"]), 0.0)
    score -= 0.20 * float(persona.mood["irritation"])
    if persona.mood["energy"] < 0.35:
        score -= 0.10
    if tone.rudeness > 0.5:
        score -= 0.15
    if length < 10 and not tone.question:
        score -= 0.15
    if not (emotion_hits or interest_hits or related_hits or tone.question) and not any(
        word in lowered for word in RELATION_WORDS
    ):
        score -= 0.10
    if length < 8 and (
        any(word in lowered for word in GENERIC_NOISE)
        or lowered.strip() in {"你好", "hi", "hello", "早", "在吗", "在么"}
    ):
        score -= 0.20

    score = clamp(score, 0.0, 1.0)
    if persona.mood["irritation"] >= 0.65 or persona.mood["energy"] < 0.25:
        target = 1
    elif score >= 0.72:
        target = 3
    elif score >= 0.46:
        target = 2
    else:
        target = 1
    if tone.rudeness > 0.55:
        target = min(target, 2)
    return Interest(score, target, "、".join(reasons) or "普通")


def reply_hint(target: int) -> str:
    if target <= 1:
        return "这轮按平常说，不用为了显得热络硬展开。"
    if target == 2:
        return "这轮想聊就多说一点，不想展开就短，别卡条数。"
    return "这轮挺想聊，按需要把反应、追问和细节分开说，不用卡条数。"
