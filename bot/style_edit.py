"""长文写作的说话方式审校：日记、观后感、随想。

和聊天回复不同，这里必须保留原文长度和事实，只改语气、句式和 AI 腔；
不能缩成一句，也不能加原文没有的细节。
"""

from __future__ import annotations

import logging
from typing import Any

from .llm import LLMError
from .util import clean_reply

log = logging.getLogger("style_edit")


async def review_writing(
    llm: Any,
    persona: Any,
    text: str,
    kind: str = "日记",
) -> str:
    text = (text or "").strip()
    if len(text) < 20:
        return text
    notes = ""
    try:
        recent = sorted(
            persona.style_notes,
            key=lambda note: (float(note.get("weight", 1.0)), float(note.get("ts", 0))),
            reverse=True,
        )[:8]
        notes = "；".join(str(n.get("text") or "") for n in recent if n.get("text"))
    except Exception:
        notes = ""
    prompt = f"""下面是{persona.name}写的{kind}，不是聊天回复。

要求：
- 保留第一人称、原来的长度和所有事实；不要缩成一句，也不要扩写。
- 只改掉 AI 腔、总结句、书面语和固定结构，让语气像她平时说话。
- 原文里没有的事实、数字、人物、对话、比赛、视频，一个都不许加；拿不准就保留原句。
- 不要用“我认/我服/说到底/本质上/不是…而是/没有…只有/总结一下/换句话说/门一直在那儿”这类总结腔。
- 不要用儿化音和市井词；不要写成推荐语、观后感模板或心理分析。
{f"她平时说话的习惯：{notes}" if notes else ""}

原文：
{text}

只输出改后的全文，不要解释。"""
    try:
        raw = await llm.chat(
            [
                {
                    "role": "system",
                    "content": "你只输出改写后的正文，不要加标题、说明或引号。",
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.7,
            max_tokens=min(1000, max(400, len(text) + 250)),
        )
    except LLMError as exc:
        log.warning("写作审校失败，保留原文：%s", exc)
        return text
    revised = clean_reply(raw or "", persona.name).strip().strip("“”\"'")
    if not revised:
        return text
    # 审校不能把 200~300 字的记录缩成一句，也不能大幅扩写
    if len(revised) < max(40, len(text) * 0.55):
        return text
    if len(revised) > len(text) * 1.8 + 80:
        return text
    return revised
