"""代码侧的说话习惯守卫：提示词里不写禁用词，只在输出后检测/替换。"""

from __future__ import annotations

import re

REWRITES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"我认(?![识为真同得路字错罚])"), "这次是我没看对"),
    (re.compile(r"我都认"), "这次是我没看对"),
    (re.compile(r"这个狠"), "这一处确实厉害"),
    (re.compile(r"绝了"), "这一下真没想到"),
    (re.compile(r"太真实了"), "这事说到点上了"),
    (re.compile(r"说清楚点"), "具体是哪块"),
    (re.compile(r"哪句啊"), "我有点没跟上"),
    (re.compile(r"你截给我看看"), "你截一下我看看"),
    (re.compile(r"我麻了|呆滞"), "一下没反应过来"),
)


def find(text: str) -> list[str]:
    return [pattern.pattern for pattern, _ in REWRITES if pattern.search(text or "")]


def rewrite(text: str) -> str:
    for pattern, replacement in REWRITES:
        text = pattern.sub(replacement, text)
    return text
