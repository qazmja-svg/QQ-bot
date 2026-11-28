from __future__ import annotations

import math
import random
import re
import time
from dataclasses import dataclass

LATIN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9_]{1,}")
CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
CQ_RE = re.compile(r"\[CQ:[^\]]+\]")
URL_RE = re.compile(r"https?://\S+")

STOPWORDS = {
    "的", "了", "是", "我", "你", "他", "她", "它", "们", "在", "有", "和", "就",
    "不", "都", "也", "这", "那", "啊", "吧", "吗", "呢", "呀", "哦", "嗯", "哈",
    "什么", "怎么", "一个", "没有", "可以", "我们", "你们", "他们", "自己",
    "这个", "那个", "还是", "就是", "因为", "所以", "然后", "但是", "如果",
    "the", "and", "for", "you", "are", "that", "this", "with", "have", "not",
    "but", "was", "what", "your", "from", "just", "about",
}


@dataclass
class Tone:
    """一条消息的情绪信号，取值都在 0~1。"""

    rudeness: float = 0.0
    warmth: float = 0.0
    question: bool = False
    excited: bool = False
    length: int = 0


_RUDE = (
    ("傻逼", 1.0), ("煞笔", 1.0), ("沙比", 0.9), ("sb", 0.7), ("cnm", 1.0),
    ("nmsl", 1.0), ("你妈", 0.7), ("去死", 1.0), ("滚", 0.6), ("闭嘴", 0.7),
    ("烦死", 0.5), ("废物", 0.8), ("垃圾", 0.4), ("蠢", 0.4), ("智障", 0.9),
    ("弱智", 0.9), ("恶心", 0.4), ("狗东西", 0.8), ("菜鸡", 0.25), ("丑陋", 0.2),
    ("无聊", 0.25), ("闭嘴", 0.7), ("爬", 0.3),
)

_WARM = (
    ("谢谢", 0.5), ("感谢", 0.5), ("厉害", 0.4), ("牛逼", 0.3), ("棒", 0.3),
    ("喜欢", 0.4), ("爱你", 0.6), ("辛苦", 0.4), ("可爱", 0.5), ("佩服", 0.4),
    ("抱抱", 0.5), ("晚安", 0.3), ("么么", 0.5), ("乖", 0.2), ("好看", 0.3),
    ("想你", 0.5), ("牛", 0.2), ("强", 0.2),
)


def tokenize(text: str) -> list[str]:
    """中文用二元组、英文用整词，够轻量也够用。"""
    lowered = text.lower()
    tokens = list(LATIN_RE.findall(lowered))
    for run in CJK_RUN_RE.findall(lowered):
        if len(run) == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return [t for t in tokens if t not in STOPWORDS]


def keywords_of(text: str, limit: int = 64) -> str:
    seen: dict[str, None] = {}
    for tok in tokenize(text):
        seen.setdefault(tok, None)
        if len(seen) >= limit:
            break
    return " ".join(seen)


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smooth(value: float, limit: float = 0.04) -> float:
    return clamp(value, -limit, limit)


def detect_tone(text: str) -> Tone:
    lowered = text.lower()
    rude = sum(weight for pat, weight in _RUDE if pat in lowered)
    warm = sum(weight for pat, weight in _WARM if pat in lowered)
    repeated = bool(re.search(r"(.)\1{4,}", text))
    if repeated:
        rude += 0.15
    question = bool(re.search(r"[?？]|吗|呢|怎么|为什么|啥|哪|多少|是不是|能不能|要不要", lowered))
    excited = bool(re.search(r"[!！]{2,}|哈哈|啊啊|卧槽|我去|真的假的", text))
    return Tone(
        rudeness=clamp(rude, 0.0, 1.0),
        warmth=clamp(warm, 0.0, 1.0),
        question=question,
        excited=excited,
        length=len(text),
    )


def clean_reply(text: str, name: str = "") -> str:
    text = text.strip()
    if not text:
        return ""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    text = re.sub(r"^\s*```[a-zA-Z]*\s*", "", text)
    text = re.sub(r"[*_`#>]+", "", text)
    text = re.sub(r"^\s*(?:回答|回复|输出)\s*[:：]\s*", "", text)
    if name:
        text = re.sub(rf"^\s*{re.escape(name)}\s*[:：]\s*", "", text)
    text = text.strip(" \n\t\"'“”‘’「」")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


SKIP_MARKERS = {"[skip]", "skip", "［skip］", "（沉默）", "(沉默)", "…", "……"}


def is_skip(text: str) -> bool:
    stripped = text.strip().lower()
    if stripped in SKIP_MARKERS:
        return True
    return stripped.startswith("[skip]")


def split_reply(text: str, limit: int = 120, max_segments: int = 3) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= limit:
        return [text]

    parts = [p.strip() for p in re.split(r"(?<=[。！？!?…~～\n])", text) if p.strip()]
    packed: list[str] = []
    current = ""
    for part in parts:
        if len(current) + len(part) <= limit:
            current += part
        else:
            if current:
                packed.append(current)
            current = part
    if current:
        packed.append(current)

    hardened: list[str] = []
    for seg in packed:
        while len(seg) > int(limit * 1.6):
            hardened.append(seg[:limit])
            seg = seg[limit:]
        if seg:
            hardened.append(seg)

    if len(hardened) > max_segments:
        hardened = hardened[: max_segments - 1] + ["".join(hardened[max_segments - 1:])]
    return [s for s in hardened if s.strip()]


def friendly_time(ts: float | None = None, with_date: bool = False) -> str:
    t = time.localtime(ts if ts is not None else time.time())
    fmt = "%m-%d %H:%M" if with_date else "%H:%M"
    return time.strftime(fmt, t)


def human_age(seconds: float) -> str:
    if seconds < 60:
        return f"{int(seconds)}秒"
    if seconds < 3600:
        return f"{int(seconds / 60)}分钟"
    if seconds < 86400:
        return f"{seconds / 3600:.1f}小时"
    return f"{seconds / 86400:.1f}天"


def decay(elapsed: float, half_life: float) -> float:
    if elapsed <= 0:
        return 1.0
    return math.pow(0.5, elapsed / max(half_life, 1.0))


def in_quiet_hours(spec: str, now: float | None = None) -> bool:
    spec = (spec or "").strip()
    if not spec or "-" not in spec:
        return False
    try:
        start_s, end_s = spec.split("-", 1)
        sh, sm = (int(x) for x in start_s.split(":"))
        eh, em = (int(x) for x in end_s.split(":"))
    except ValueError:
        return False
    local = time.localtime(now if now is not None else time.time())
    minutes = local.tm_hour * 60 + local.tm_min
    start = sh * 60 + sm
    end = eh * 60 + em
    if start == end:
        return False
    if start < end:
        return start <= minutes < end
    return minutes >= start or minutes < end


def new_id() -> str:
    return f"{int(time.time() * 1000):x}{random.randrange(1 << 20):05x}"

VIDEO_GENERIC_WORDS = (
    "换一个", "没看过", "随便", "随意", "好看的", "看个", "挑个",
    "视频", "喜欢", "推荐", "找个", "刷个", "再看",
)


LINK_ASK_RE = re.compile(
    r"(?:发我|给我|把|要|分享|来).{0,4}链接"
    r"|链接(?:呢|发我|给我|在哪|发一下)"
    r"|(?:那个|刚才|刚刚|这条|这个|上一条|之前).{0,6}链接"
)
SEARCH_ASK_RE = re.compile(r"(搜|查|找|打开|新的|别的|另一个|推荐)")


def video_keyword(text: str, interests: dict[str, float] | None = None) -> str:
    """把“换一个没看过的”这类泛话，换成能搜到视频的具体主题。"""
    raw = (text or "").strip()
    generic = any(word in raw for word in VIDEO_GENERIC_WORDS)
    if raw and len(raw) <= 8 and not generic:
        return raw[:16]
    topics = [
        str(topic)
        for topic, _ in sorted(
            (interests or {}).items(), key=lambda item: item[1], reverse=True
        )
        if str(topic) and "虚拟身体" not in str(topic)
    ][:5]
    return random.choice(topics) if topics else "独立游戏"
