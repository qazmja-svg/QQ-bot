"""把意思相近的说话习惯合并成一条，别让清单越堆越碎。"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

from .llm import DeepSeekClient, LLMError
from .persona import Persona
from .util import jaccard, tokenize

log = logging.getLogger("habits")

MERGEABLE = {"reflect", "web", "group", "audit", "legacy", "seed"}
SIM = 0.32  # 二元组 Jaccard，中短句里这个值已经算“说的是一件事”
NEAR_DUP = 0.8  # 到这个程度就是同一句换个说法，直接去掉多余的那条

PROMPT = """你在整理一份“说话习惯”清单。下面几条意思挨得很近，请合成一条。

要求：
- 只保留它们的共性，不要加进原文没有的新要求；
- 写成“怎么说”的一句话，不要写成固定台词，不要带引号；
- 不要用“不铺垫”“不解释”“不绕”“不追”这类评价词；
- 不超过 45 字；
- 如果合起来会丢掉关键信息，就返回空字符串。

只输出 JSON：{"merged": "..."}
"""


def _rank(note: dict[str, Any]) -> tuple[float, float]:
    return (float(note.get("weight", 1.0)), float(note.get("ts", 0)))


def _clusters(notes: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    tokens = [set(tokenize(note.get("text") or "")) for note in notes]
    parent = list(range(len(notes)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for left in range(len(notes)):
        for right in range(left + 1, len(notes)):
            if jaccard(tokens[left], tokens[right]) >= SIM:
                a, b = find(left), find(right)
                if a != b:
                    parent[b] = a

    groups: dict[int, list[dict[str, Any]]] = {}
    for index, note in enumerate(notes):
        groups.setdefault(find(index), []).append(note)
    return [group for group in groups.values() if len(group) > 1]


def _all_near(group: list[dict[str, Any]]) -> bool:
    texts = [set(tokenize(note.get("text") or "")) for note in group]
    for left in range(len(texts)):
        for right in range(left + 1, len(texts)):
            if jaccard(texts[left], texts[right]) < NEAR_DUP:
                return False
    return True


def _drop(persona: Persona, notes: list[dict[str, Any]]) -> int:
    before = len(persona.style_notes)
    persona.style_notes = [
        note
        for note in persona.style_notes
        if not any(note is old for old in notes)
    ]
    return before - len(persona.style_notes)


def _replace(
    persona: Persona,
    group: list[dict[str, Any]],
    merged: str,
    origin: str,
) -> bool:
    original = list(persona.style_notes)
    persona.style_notes = [
        note
        for note in original
        if not any(note is old for old in group)
    ]
    if persona.add_style_note(merged, origin=origin):
        return True
    persona.style_notes = original
    return False


async def _ask(llm: DeepSeekClient, texts: list[str]) -> str:
    body = "\n".join(f"- {text}" for text in texts)
    try:
        data = await llm.chat_json(
            [
                {
                    "role": "system",
                    "content": "你只输出一个 JSON 对象，不要解释，不要代码块。",
                },
                {"role": "user", "content": PROMPT + "\n" + body},
            ],
            temperature=0.4,
            max_tokens=300,
        )
    except LLMError as exc:
        log.warning("合并习惯时模型出错：%s", exc)
        return ""
    return str(data.get("merged") or "").strip()


AUDIT_PROMPT = """她在维护自己的“说话习惯”清单。下面每条都编号了。

请找出**真正互斥、没法同时成立**的条目，比如：
- 一条要求“先接一句再补自己的”，另一条要求“直接下判断、不接话”；
- 一条要求“句子越长越好”，另一条要求“只回两个字”；
- 一条要求“被夸就承认”，另一条要求“被夸必须否认”。

语境不同（比如群里和私聊、熟人和生人）不算矛盾。
最多找 8 组；没有就返回空数组。

只输出 JSON：{"pairs": [{"a": 0, "b": 3, "why": "一句话原因"}]}
"""

MERGE_CONFLICT_PROMPT = """下面两条说话习惯互相打架，请把它们合成一条带条件的规矩：
- 保留两条里真正有用的部分；
- 用“如果……就……；要是……就……”这类条件说法，不要写成固定台词；
- 不超过 45 字；
- 合起来会丢掉关键意思就返回空字符串。

只输出 JSON：{"merged": "..."}
"""


async def audit_habits(
    persona: Persona, llm: DeepSeekClient, max_pairs: int = 6
) -> dict[str, int]:
    """合并近似 + 处理互斥，改动前先备份人格文件。"""
    stats = {"merged": 0, "conflicts": 0, "dropped": 0}
    notes = [
        note
        for note in persona.style_notes
        if str(note.get("origin") or "") in MERGEABLE
        and str(note.get("text") or "").strip()
    ]
    if len(notes) < 6:
        return stats

    backup = persona.path.with_name(
        f"{persona.path.stem}.json.bak-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    try:
        shutil.copyfile(persona.path, backup)
    except OSError:
        backup = None

    merged_any = False
    try:
        from .embedding import get_embedder

        texts = [str(note.get("text") or "") for note in notes]
        vectors = get_embedder(persona.path.parent.parent).encode(texts)
    except Exception:
        vectors = None
    if vectors is not None and len(vectors) > 1:
        import numpy as np

        sims = vectors @ vectors.T
        parent = list(range(len(notes)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        for left in range(len(notes)):
            for right in range(left + 1, len(notes)):
                if float(sims[left][right]) >= 0.83:
                    a, b = find(left), find(right)
                    if a != b:
                        parent[b] = a
        buckets: dict[int, list[dict[str, Any]]] = {}
        for index, note in enumerate(notes):
            buckets.setdefault(find(index), []).append(note)
        groups = sorted(
            (group for group in buckets.values() if len(group) > 1),
            key=len,
            reverse=True,
        )
        for group in groups[:8]:
            texts = [str(note.get("text") or "") for note in group][:6]
            proposal = await _ask(llm, texts)
            if not proposal:
                continue
            best = max(group, key=_rank)
            if _replace(
                persona, group, proposal, str(best.get("origin") or "reflect")
            ):
                stats["merged"] += 1
                merged_any = True
                log.info(
                    "合并相近习惯：%s → %s",
                    " / ".join(text[:16] for text in texts[:3]),
                    proposal,
                )
    if not merged_any:
        merged = await merge_habits(persona, llm, max_groups=6)
        stats["merged"] += int(merged.get("merged") or 0)
        stats["dropped"] += int(merged.get("dropped") or 0)

    notes = [
        note
        for note in persona.style_notes
        if str(note.get("origin") or "") in MERGEABLE
        and str(note.get("text") or "").strip()
    ]
    body = "\n".join(
        f"{index}. {str(note.get('text') or '')}"
        for index, note in enumerate(notes)
    )
    try:
        data = await llm.chat_json(
            [
                {
                    "role": "system",
                    "content": "你只输出一个 JSON 对象，不要解释。",
                },
                {
                    "role": "user",
                    "content": AUDIT_PROMPT + "\n" + body,
                },
            ],
            temperature=0.2,
            max_tokens=600,
        )
    except LLMError as exc:
        log.warning("习惯互斥检查失败：%s", exc)
        data = {}
    pairs = data.get("pairs") if isinstance(data.get("pairs"), list) else []
    for item in pairs[:max_pairs]:
        if not isinstance(item, dict):
            continue
        try:
            left = notes[int(item.get("a"))]
            right = notes[int(item.get("b"))]
        except (TypeError, ValueError, IndexError):
            continue
        if left is right:
            continue
        prompt = (
            MERGE_CONFLICT_PROMPT
            + "\n第一条：" + str(left.get("text") or "")
            + "\n第二条：" + str(right.get("text") or "")
        )
        try:
            reply = await llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": "你只输出一个 JSON 对象，不要解释。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=260,
            )
        except LLMError:
            continue
        merged_text = str(reply.get("merged") or "").strip()
        if not merged_text:
            continue
        origin = str(
            max((left, right), key=lambda n: float(n.get("ts") or 0)).get(
                "origin"
            )
            or "reflect"
        )
        original = list(persona.style_notes)
        persona.style_notes = [
            note
            for note in original
            if note is not left and note is not right
        ]
        if persona.add_style_note(merged_text, origin=origin):
            stats["conflicts"] += 1
            log.info(
                "合并互斥习惯：%s / %s → %s",
                str(left.get("text"))[:20],
                str(right.get("text"))[:20],
                merged_text,
            )
        else:
            persona.style_notes = original
    if stats["merged"] or stats["conflicts"] or stats["dropped"]:
        persona.save()
        try:
            report = persona.path.parent / "habit_audit.json"
            report.write_text(
                json.dumps(
                    {"ts": time.time(), "backup": str(backup or ""), **stats},
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
        except OSError:
            pass
        log.info(
            "习惯审计：合并 %d，互斥处理 %d，去重 %d，现在共 %d 条",
            stats["merged"],
            stats["conflicts"],
            stats["dropped"],
            len(persona.style_notes),
        )
    return stats


async def merge_habits(
    persona: Persona,
    llm: DeepSeekClient,
    max_groups: int = 6,
) -> dict[str, int]:
    """相近的习惯合并：近似重复的直接去重，其余交给模型合成一条。"""
    notes = [
        note
        for note in persona.style_notes
        if str(note.get("origin") or "") in MERGEABLE
        and (note.get("text") or "").strip()
    ]
    stats = {"groups": 0, "merged": 0, "dropped": 0}
    if len(notes) < 2:
        return stats

    groups = _clusters(notes)
    groups.sort(key=len, reverse=True)
    touched = False
    for group in groups[:max_groups]:
        stats["groups"] += 1
        best = max(group, key=_rank)
        if _all_near(group):
            stats["dropped"] += _drop(persona, [n for n in group if n is not best])
            touched = True
            continue
        texts = [str(note.get("text") or "") for note in group][:6]
        merged = await _ask(llm, texts)
        if not merged or len(merged) > 60:
            continue
        if _replace(persona, group, merged, str(best.get("origin") or "reflect")):
            stats["merged"] += 1
            touched = True
            log.info("合并习惯：%s → %s", " / ".join(t[:20] for t in texts[:3]), merged)

    if touched:
        persona.save()
    return stats
