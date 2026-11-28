"""收尾语学习：从真实聊天里挖“对方只是应一声就结束”的短句。"""

from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("closers")

KV_KEY = "closing_learned"
MAX_PHRASES = 80
MIN_COUNT = 2
MAX_LEN = 12
QUESTION_WORDS = ("吗", "呢", "什么", "怎么", "为什么", "哪", "谁", "多少", "几")
NEGATIVE_WORDS = ("不", "没", "别", "未", "无")

SEED_PHRASES = (
    "是啊", "是", "嗯", "嗯嗯", "行", "行吧", "好", "好吧", "好嘞",
    "好滴", "可以", "可以可以", "哦", "噢", "知道了", "没事", "随便",
    "哈哈", "草", "收到", "晚安", "晚安晚安", "睡了", "睡了睡了",
    "先睡了", "我先睡了", "睡觉去了", "不聊了", "先不聊了", "算了",
    "确实", "拜拜", "下了", "我下了", "撤了", "溜了", "先这样",
    "先这样吧", "就这样", "就这样吧", "回头聊", "改天聊", "明天聊",
    "下次聊", "早点睡", "休息了", "先忙了", "不说了", "先不说了",
)
MARKER_WORDS = {"图片", "表情", "语音", "文件", "卡片", "视频", "链接"}

SEED_RE = re.compile(
    r"^\s*(?:是啊|是|嗯+|行|好+|好吧|好嘞|哦+|噢|知道了|没事|随便|"
    r"哈哈+|草+|可以|收到|晚安|睡了|算了|确实|拜拜|先这样|就这样|撤了)"
    r"[\s，。！？!?~～]*$"
)

CJK_RE = re.compile(r"[一-鿿]")
PUNCT_RE = re.compile(r"[\s，。！？!?、~～…,.!;；:：\"'“”‘’（）()【】\[\]<>]+")
_embedder: Any = None
_seed_vectors: Any = None


def normalize(text: str) -> str:
    return PUNCT_RE.sub("", (text or "").strip()).lower()


def _load(store: Any) -> dict[str, int]:
    try:
        raw = json.loads(store.get_kv(KV_KEY, "{}") or "{}")
    except (TypeError, ValueError):
        return {}
    phrases = raw.get("phrases") if isinstance(raw, dict) else None
    if not isinstance(phrases, dict):
        return {}
    out: dict[str, int] = {}
    for key, value in phrases.items():
        text = normalize(str(key))
        if not text or len(text) > MAX_LEN:
            continue
        try:
            out[text] = int(value)
        except (TypeError, ValueError):
            continue
    return out


def _save(store: Any, phrases: dict[str, int]) -> None:
    top = sorted(phrases.items(), key=lambda item: -item[1])[:MAX_PHRASES]
    store.set_kv(
        KV_KEY,
        json.dumps(
            {"updated": time.time(), "phrases": dict(top)}, ensure_ascii=False
        ),
    )


def learned_phrases(store: Any) -> list[str]:
    return sorted(_load(store).items(), key=lambda item: -item[1])


def _seed_match(text: str) -> bool:
    return bool(SEED_RE.match(text or ""))


def _embedding_match(text: str, root: Path) -> bool:
    """没见过的短句，和已知收尾语足够像也算。"""
    global _embedder, _seed_vectors
    if len(text) > 10 or any(word in text for word in QUESTION_WORDS):
        return False
    try:
        if _embedder is None:
            from .embedding import get_embedder

            _embedder = get_embedder(root)
        vectors = _embedder.encode([text, *SEED_PHRASES])
    except Exception:
        return False
    if vectors is None:
        return False
    query = vectors[0]
    seeds = vectors[1:]
    return bool((seeds @ query).max() >= 0.9)


def is_closing(text: str, store: Any = None, root: Path | None = None) -> bool:
    raw = (text or "").strip()
    if not raw or len(raw) > MAX_LEN:
        return False
    norm = normalize(raw)
    if not norm:
        return False
    if _seed_match(raw):
        return True
    if store is not None:
        phrases = _load(store)
        if norm in phrases:
            return True
    if root is not None and 2 <= len(norm) <= 8:
        return _embedding_match(norm, root)
    return False


async def learn_from_history(
    store: Any, root: Path | None = None, days: int = 14, llm: Any = None
) -> dict[str, int]:
    """扫最近聊天：短回复之后长时间没人再说话 → 记成收尾语。

    后续对方马上又接了实质内容（>12 字）的，算反例，不学。
    """
    cutoff = time.time() - days * 86400
    rows = store.conn.execute(
        "SELECT id, scope, role, content, ts FROM messages"
        " WHERE ts >= ? ORDER BY scope, id",
        (cutoff,),
    ).fetchall()
    by_scope: dict[str, list[Any]] = {}
    for row in rows:
        by_scope.setdefault(str(row["scope"]), []).append(row)

    positives: dict[str, int] = {}
    negatives: set[str] = set()
    samples: dict[str, str] = {}
    for messages in by_scope.values():
        for index, msg in enumerate(messages):
            if msg["role"] != "user":
                continue
            norm = normalize(str(msg["content"] or ""))
            if not (1 <= len(norm) <= MAX_LEN):
                continue
            if any(word in norm for word in QUESTION_WORDS):
                continue
            if any(ch in str(msg["content"] or "") for ch in ("?", "？")):
                continue
            nxt_user = None
            for later in messages[index + 1:]:
                if later["role"] == "user":
                    nxt_user = later
                    break
            if nxt_user is not None:
                gap = float(nxt_user["ts"]) - float(msg["ts"])
                longer = len(normalize(str(nxt_user["content"] or ""))) > MAX_LEN
                if gap <= 1800 and longer:
                    negatives.add(norm)
                    continue
                if gap <= 1800:
                    continue
            if nxt_user is None or float(nxt_user["ts"]) - float(msg["ts"]) >= 1200:
                positives[norm] = positives.get(norm, 0) + 1
                if norm not in samples and index > 0:
                    samples[norm] = normalize(
                        str(messages[index - 1]["content"] or "")
                    )[:20]

    candidates = [
        phrase
        for phrase, count in positives.items()
        if phrase not in negatives
        and phrase not in SEED_PHRASES
        and phrase not in MARKER_WORDS
        and CJK_RE.search(phrase)
        and 2 <= len(phrase) <= 6
        and positives.get(phrase, 0) >= MIN_COUNT
        and not any(word in phrase for word in NEGATIVE_WORDS)
    ]

    picked: list[str] = []
    if llm is not None and candidates:
        body = "\n".join(f"- {phrase}" for phrase in candidates[:40])
        prompt = (
            "下面是聊天里对方发过的短回复。只挑出属于“应一声/收尾”的："
            "说完这句，对话基本就结束了，不需要继续接话题。\n"
            "不要选：提问、评价内容、具体名词、图片/表情标记、需要对方继续解释的话。\n"
            '只输出 JSON：{"closers": ["...", "..."]}\n' + body
        )
        try:
            data = await llm.chat_json(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.2,
                max_tokens=400,
            )
        except Exception:
            data = {}
        for item in data.get("closers") or []:
            phrase = normalize(str(item))
            if (
                phrase
                and phrase in positives
                and phrase not in negatives
                and phrase not in MARKER_WORDS
                and CJK_RE.search(phrase)
                and 2 <= len(phrase) <= 6
                and not any(word in phrase for word in NEGATIVE_WORDS)
            ):
                picked.append(phrase)
    else:
        picked = [
            phrase
            for phrase in candidates
            if positives.get(phrase, 0) >= MIN_COUNT
            and (root is None or _embedding_match(phrase, root))
        ]

    learned = _load(store)
    added = 0
    for phrase in picked:
        if phrase in learned:
            continue
        learned[phrase] = max(1, positives.get(phrase, 1))
        added += 1
    _save(store, learned)
    log.info(
        "收尾语学习：候选 %d，新增 %d，现在共 %d 条",
        len(candidates),
        added,
        len(learned),
    )
    return {"candidates": len(candidates), "added": added, "total": len(learned)}
