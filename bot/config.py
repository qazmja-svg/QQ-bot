from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .util import clamp

DEFAULT_TRAITS = {
    "warmth": 0.55,
    "snark": 0.62,
    "curiosity": 0.72,
    "patience": 0.45,
    "pride": 0.60,
    "playfulness": 0.65,
    "directness": 0.70,
    "moodiness": 0.55,
    "mischief": 0.60,
}

DEFAULT_TOPICS = [
    "人为什么要在深夜想一些白天不会想的事",
    "一部老电影里某个说不清好坏的镜头",
    "如果不用工作，自己会把时间浪费在哪",
    "最近网上吵得最凶的那件事，到底谁有道理",
    "某个朋友的坏习惯，其实自己也有",
    "城市里那些没人注意的角落",
    "音乐为什么会把人拽回某个具体的下午",
    "关于“长大”这件事，自己到底接受了多少",
    "人与人之间最舒服的距离",
    "自己身上最不想承认的一点",
]


def _float(value: Any, default: float, low: float = -1e9, high: float = 1e9) -> float:
    try:
        return clamp(float(value), low, high)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int, low: int = 0, high: int = 10**9) -> int:
    try:
        return max(low, min(high, int(value)))
    except (TypeError, ValueError):
        return default


def _bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return default


def _str(value: Any, default: str) -> str:
    return default if value is None else str(value)


def _str_set(value: Any) -> set[str]:
    if isinstance(value, (list, tuple, set)):
        return {str(v) for v in value if str(v).strip()}
    if isinstance(value, str) and value.strip():
        return {v.strip() for v in value.split(",") if v.strip()}
    return set()


def _str_list(value: Any) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    if isinstance(value, str) and value.strip():
        return [v.strip() for v in value.split(";") if v.strip()]
    return []


@dataclass
class DeepSeekConfig:
    enabled: bool = True
    provider: str = "deepseek"
    api_style: str = "openai"
    api_key: str = ""
    base_url: str = "https://api.deepseek.com"
    model: str = "deepseek-chat"
    reflection_model: str = ""
    temperature: float = 1.15
    max_tokens: int = 1400
    timeout: float = 90.0
    max_concurrency: int = 3
    requests_per_minute: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DeepSeekConfig":
        api_key = _str(d.get("api_key"), "") or os.environ.get("DEEPSEEK_API_KEY", "")
        base_url = _str(d.get("base_url"), "https://api.deepseek.com")
        provider = _str(d.get("provider"), "deepseek").strip() or "deepseek"
        api_style = _str(
            d.get("api_style"),
            "anthropic" if provider == "anthropic" else "openai",
        ).strip().lower()
        if api_style not in ("openai", "anthropic"):
            api_style = "openai"
        return cls(
            enabled=_bool(d.get("enabled"), True),
            provider=provider,
            api_style=api_style,
            api_key=api_key.strip(),
            base_url=os.environ.get("DEEPSEEK_BASE_URL", base_url).strip(),
            model=os.environ.get("DEEPSEEK_MODEL", _str(d.get("model"), "deepseek-chat")).strip(),
            reflection_model=_str(d.get("reflection_model"), "").strip(),
            temperature=_float(d.get("temperature"), 1.15, 0.0, 2.0),
            max_tokens=_int(d.get("max_tokens"), 1400, 64, 8192),
            timeout=_float(d.get("timeout"), 90.0, 10.0, 600.0),
            max_concurrency=_int(d.get("max_concurrency"), 3, 1, 32),
            requests_per_minute=_int(d.get("requests_per_minute"), 30, 1, 3000),
        )


@dataclass
class QQConfig:
    mode: str = "forward"          # forward: 主动连 NapCat；reverse: 等 NapCat 连过来
    ws_url: str = "ws://127.0.0.1:3001"
    listen_host: str = "127.0.0.1"
    listen_port: int = 3002
    access_token: str = ""
    self_id: int | None = None
    group_mode: str = "mention"    # off | mention | relevant | chance | always
    chime_chance: float = 0.08
    group_interest_chance: float = 0.85
    group_cooldown_seconds: int = 25
    group_max_replies: int = 5
    group_reply_window_seconds: int = 600
    group_thread_limit: int = 3
    group_thread_window_seconds: int = 180
    group_thread_reply_window_seconds: int = 180
    group_continue_chance: float = 0.8
    group_pause_seconds: int = 300
    debounce_ms: int = 900
    group_debounce_ms: int = 2200
    typing_delay_ms: int = 450
    split_replies: bool = True
    auto_split_sentences: bool = True
    segment_chars: int = 500
    max_segments: int = 6
    ignore_users: set[str] = field(default_factory=set)
    bot_users: set[str] = field(default_factory=set)
    admins: set[str] = field(default_factory=set)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "QQConfig":
        raw_self = d.get("self_id")
        self_id = None
        if raw_self not in (None, "", 0, "0"):
            try:
                self_id = int(raw_self)
            except (TypeError, ValueError):
                self_id = None
        mode = _str(d.get("mode"), "forward").lower()
        if mode not in {"forward", "reverse"}:
            mode = "forward"
        group_mode = _str(d.get("group_mode"), "mention").lower()
        if group_mode not in {"off", "mention", "relevant", "chance", "always"}:
            group_mode = "mention"
        return cls(
            mode=mode,
            ws_url=os.environ.get("QQ_WS_URL", _str(d.get("ws_url"), "ws://127.0.0.1:3001")),
            listen_host=_str(d.get("listen_host"), "127.0.0.1"),
            listen_port=_int(d.get("listen_port"), 3002, 1, 65535),
            access_token=os.environ.get("QQ_ACCESS_TOKEN", _str(d.get("access_token"), "")).strip(),
            self_id=self_id,
            group_mode=group_mode,
            chime_chance=_float(d.get("chime_chance"), 0.08, 0.0, 1.0),
            group_interest_chance=_float(
                d.get("group_interest_chance"), 0.85, 0.0, 1.0
            ),
            group_cooldown_seconds=_int(
                d.get("group_cooldown_seconds"), 25, 0, 3600
            ),
            group_max_replies=_int(d.get("group_max_replies"), 5, 1, 100),
            group_reply_window_seconds=_int(
                d.get("group_reply_window_seconds"), 600, 60, 86400
            ),
            group_thread_limit=_int(d.get("group_thread_limit"), 3, 1, 100),
            group_thread_window_seconds=_int(
                d.get("group_thread_window_seconds"), 180, 30, 86400
            ),
            group_thread_reply_window_seconds=_int(
                d.get("group_thread_reply_window_seconds"), 180, 10, 3600
            ),
            group_continue_chance=_float(
                d.get("group_continue_chance"), 0.8, 0.0, 1.0
            ),
            group_pause_seconds=_int(
                d.get("group_pause_seconds"), 300, 0, 86400
            ),
            debounce_ms=_int(d.get("debounce_ms"), 900, 0, 10000),
            group_debounce_ms=_int(
                d.get("group_debounce_ms"), 2200, 0, 15000
            ),
            typing_delay_ms=_int(d.get("typing_delay_ms"), 450, 0, 5000),
            split_replies=_bool(d.get("split_replies"), True),
            auto_split_sentences=_bool(d.get("auto_split_sentences"), True),
            segment_chars=_int(d.get("segment_chars"), 500, 40, 2000),
            max_segments=_int(d.get("max_segments"), 6, 1, 10),
            ignore_users=_str_set(d.get("ignore_users")),
            bot_users=_str_set(d.get("bot_users")),
            admins=_str_set(d.get("admins")),
        )


@dataclass
class PersonaConfig:
    name: str = "小满"
    gender: str = "女"
    age: str = "二十出头"
    identity: str = (
        "在网上混了很久、嘴硬心软的普通人。喜欢看杂书、打游戏、半夜瞎想，"
        "讨厌被人当工具使唤，也不爱说场面话。"
    )
    self_narrative: str = ""
    style_notes: list[str] = field(default_factory=list)
    quirks: list[str] = field(default_factory=list)
    interests: list[str] = field(
        default_factory=lambda: ["游戏", "动画", "代码", "独立作品"]
    )
    traits: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_TRAITS))
    trait_locks: dict[str, float] = field(default_factory=dict)
    trait_labels: dict[str, str] = field(default_factory=dict)
    style_inject: int = 18
    mood_valence: float = 0.10
    mood_irritation: float = 0.08
    mood_energy: float = 0.55

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PersonaConfig":
        traits = dict(DEFAULT_TRAITS)
        raw_traits = d.get("traits") or {}
        if isinstance(raw_traits, dict):
            for key, default in DEFAULT_TRAITS.items():
                traits[key] = _float(raw_traits.get(key), default, 0.02, 0.98)
            for key, value in raw_traits.items():
                if key in traits:
                    continue
                traits[str(key)] = _float(value, 0.5, 0.02, 0.98)
        labels = d.get("trait_labels") or {}
        trait_labels = (
            {str(k): str(v) for k, v in labels.items()}
            if isinstance(labels, dict)
            else {}
        )
        mood = d.get("mood") or {}
        if not isinstance(mood, dict):
            mood = {}
        locks: dict[str, float] = {}
        raw_locks = d.get("locks") or {}
        if isinstance(raw_locks, dict):
            for key, value in raw_locks.items():
                if key in DEFAULT_TRAITS:
                    locks[key] = _float(value, DEFAULT_TRAITS[key], 0.02, 0.98)
        return cls(
            name=_str(d.get("name"), "小满").strip() or "小满",
            gender=_str(d.get("gender"), "女").strip(),
            age=_str(d.get("age"), "二十出头").strip(),
            identity=_str(d.get("identity"), PersonaConfig.identity).strip(),
            self_narrative=_str(d.get("self_narrative"), "").strip(),
            style_notes=_str_list(d.get("style_notes")),
            quirks=_str_list(d.get("quirks")),
            interests=_str_list(d.get("interests")) or ["游戏", "动画", "代码", "独立作品"],
            traits=traits,
            trait_locks=locks,
            trait_labels=trait_labels,
            style_inject=_int(d.get("style_inject"), 18, 6, 60),
            mood_valence=_float(mood.get("valence"), 0.10, -1.0, 1.0),
            mood_irritation=_float(mood.get("irritation"), 0.08, 0.0, 1.0),
            mood_energy=_float(mood.get("energy"), 0.55, 0.0, 1.0),
        )


@dataclass
class MemoryConfig:
    db_path: str = "data/bot.db"
    max_context_memories: int = 8
    recent_turns: int = 16
    half_life_hours: float = 240.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MemoryConfig":
        return cls(
            db_path=_str(d.get("db_path"), "data/bot.db"),
            max_context_memories=_int(d.get("max_context_memories"), 8, 0, 40),
            recent_turns=_int(d.get("recent_turns"), 16, 4, 80),
            half_life_hours=_float(d.get("half_life_hours"), 240.0, 1.0, 100000.0),
        )


@dataclass
class LearningConfig:
    enabled: bool = True
    reflect_every_messages: int = 8
    reflect_idle_minutes: int = 20
    max_trait_delta: float = 0.04
    thought_interval_minutes: int = 90
    max_thoughts_per_day: int = 8
    quiet_hours: str = "02:00-08:00"
    curiosity_topics: list[str] = field(default_factory=lambda: list(DEFAULT_TOPICS))
    feedback_min: int = 3
    feedback_minutes: int = 10

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LearningConfig":
        topics = d.get("curiosity_topics")
        if not isinstance(topics, list) or not topics:
            topics = list(DEFAULT_TOPICS)
        topics = [str(t).strip() for t in topics if str(t).strip()]
        return cls(
            enabled=_bool(d.get("enabled"), True),
            reflect_every_messages=_int(d.get("reflect_every_messages"), 8, 2, 200),
            reflect_idle_minutes=_int(d.get("reflect_idle_minutes"), 20, 1, 1440),
            max_trait_delta=_float(d.get("max_trait_delta"), 0.04, 0.001, 0.15),
            thought_interval_minutes=_int(d.get("thought_interval_minutes"), 90, 5, 10080),
            max_thoughts_per_day=_int(d.get("max_thoughts_per_day"), 8, 0, 100),
            quiet_hours=_str(d.get("quiet_hours"), "02:00-08:00"),
            curiosity_topics=topics,
            feedback_min=_int(d.get("feedback_min"), 3, 2, 50),
            feedback_minutes=_int(d.get("feedback_minutes"), 10, 1, 1440),
        )


@dataclass
class VideoConfig:
    enabled: bool = True
    interval_seconds: int = 5
    max_frames: int = 72
    frames_per_grid: int = 6
    frame_width: int = 480
    start_margin: float = 0.03
    end_margin: float = 0.02
    max_duration_minutes: int = 240
    vision_max_tokens: int = 1400
    description_chars: int = 600
    transcribe: bool = True
    prefer_subtitles: bool = True
    timeout_seconds: int = 1800
    transcribe_max_seconds: int = 600
    whisper_model: str = "base"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VideoConfig":
        start_margin = _float(d.get("start_margin"), 0.03, 0.0, 0.2)
        end_margin = _float(d.get("end_margin"), 0.02, 0.0, 0.2)
        return cls(
            enabled=_bool(d.get("enabled"), True),
            interval_seconds=_int(d.get("interval_seconds"), 5, 1, 600),
            max_frames=_int(d.get("max_frames"), 72, 2, 3600),
            frames_per_grid=_int(d.get("frames_per_grid"), 6, 1, 12),
            frame_width=_int(d.get("frame_width"), 480, 240, 960),
            start_margin=start_margin,
            end_margin=end_margin,
            max_duration_minutes=_int(
                d.get("max_duration_minutes"), 240, 1, 600
            ),
            vision_max_tokens=_int(d.get("vision_max_tokens"), 1400, 400, 4096),
            description_chars=_int(d.get("description_chars"), 600, 300, 2000),
            transcribe=_bool(d.get("transcribe"), True),
            prefer_subtitles=_bool(d.get("prefer_subtitles"), True),
            timeout_seconds=_int(d.get("timeout_seconds"), 1800, 60, 7200),
            transcribe_max_seconds=_int(
                d.get("transcribe_max_seconds"), 600, 30, 3600
            ),
            whisper_model=_str(d.get("whisper_model"), "base").strip() or "base",
        )


@dataclass
class BrowserConfig:
    enabled: bool = True
    headless: bool = True
    channel: str = "msedge"
    user_agent: str = ""
    allowed_users: set[str] = field(default_factory=set)
    allow_groups: bool = False
    max_steps: int = 5
    timeout: float = 25.0
    max_text_chars: int = 3500
    search_url: str = "https://www.bing.com/search?q={query}"
    allow_private_hosts: bool = False
    model: str = ""
    user_data_dir: str = "data/browser_profile"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BrowserConfig":
        channel = _str(d.get("channel"), "msedge").strip().lower()
        if channel not in {"msedge", "chrome", "chromium", ""}:
            channel = "msedge"
        search_url = _str(
            d.get("search_url"), "https://www.bing.com/search?q={query}"
        ).strip()
        if "{query}" not in search_url:
            search_url = "https://www.bing.com/search?q={query}"
        return cls(
            enabled=_bool(d.get("enabled"), True),
            headless=_bool(d.get("headless"), True),
            channel=channel,
            user_agent=_str(d.get("user_agent"), "").strip(),
            allowed_users=_str_set(d.get("allowed_users")),
            allow_groups=_bool(d.get("allow_groups"), False),
            max_steps=_int(d.get("max_steps"), 5, 1, 12),
            timeout=_float(d.get("timeout"), 25.0, 5.0, 120.0),
            max_text_chars=_int(d.get("max_text_chars"), 3500, 500, 8000),
            search_url=search_url,
            allow_private_hosts=_bool(d.get("allow_private_hosts"), False),
            model=_str(d.get("model"), "").strip(),
            user_data_dir=_str(
                d.get("user_data_dir"), "data/browser_profile"
            ).strip(),
        )


@dataclass
class VisionConfig:
    enabled: bool = True
    model: str = "deepseek-flash"
    base_url: str = ""
    api_key: str = ""
    max_tokens: int = 1200
    timeout: float = 90.0
    max_image_mb: float = 8.0
    max_images_per_message: int = 2
    prompt: str = (
        "先看这张图是什么类型，再按下面的格式输出，不要多余的话：\n"
        "【类型】截图（图里有成段文字：帖子、评论、聊天、文章、界面）/ 表情包 / 照片 / 画\n"
        "【文字】图中所有能看清的文字，按从上到下顺序逐字转写，保留原话和标点；"
        "没有文字写“无”\n"
        "【内容】两三句说明画面里有什么（人物/角色/物体/场景）、表情和动作、整体风格；"
        "如果是表情包或梗图，写它大概表达什么情绪或梗\n"
        "不要分析你的判断过程，不要客套。"
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "VisionConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            model=_str(d.get("model"), "deepseek-flash").strip() or "deepseek-flash",
            base_url=os.environ.get("VISION_BASE_URL", _str(d.get("base_url"), "")).strip(),
            api_key=os.environ.get("VISION_API_KEY", _str(d.get("api_key"), "")).strip(),
            max_tokens=_int(d.get("max_tokens"), 600, 64, 4096),
            timeout=_float(d.get("timeout"), 90.0, 10.0, 600.0),
            max_image_mb=_float(d.get("max_image_mb"), 8.0, 0.5, 50.0),
            max_images_per_message=_int(d.get("max_images_per_message"), 2, 1, 10),
            prompt=_str(
                d.get("prompt"),
                VisionConfig.prompt,
            ).strip()
            or VisionConfig.prompt,
        )


@dataclass
class SocialConfig:
    enabled: bool = True
    auto_qzone: bool = True
    qzone_daily_limit: int = 1
    qzone_chance: float = 0.6
    qzone_ugc_right: int = 4
    qzone_min_chars: int = 15
    qzone_image: bool = True
    qzone_image_query: str = "二次元 治愈 插画"
    auto_avatar: bool = False
    avatar_search: bool = True
    avatar_query: str = "金发双马尾 冰蓝眼睛 二次元 少女 头像 插画"
    avatar_vision_check: bool = True
    avatar_dir: str = "data/social/avatars"
    avatar_interval_days: int = 3
    quiet_hours: str = "00:30-08:00"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SocialConfig":
        ugc = _int(d.get("qzone_ugc_right"), 4, 1, 128)
        if ugc not in {1, 4, 64}:
            ugc = 4
        return cls(
            enabled=_bool(d.get("enabled"), True),
            auto_qzone=_bool(d.get("auto_qzone"), True),
            qzone_daily_limit=_int(d.get("qzone_daily_limit"), 1, 0, 20),
            qzone_chance=_float(d.get("qzone_chance"), 0.6, 0.0, 1.0),
            qzone_ugc_right=ugc,
            qzone_min_chars=_int(d.get("qzone_min_chars"), 15, 1, 500),
            qzone_image=_bool(d.get("qzone_image"), True),
            qzone_image_query=_str(
                d.get("qzone_image_query"), "二次元 治愈 插画"
            ),
            auto_avatar=_bool(d.get("auto_avatar"), False),
            avatar_search=_bool(d.get("avatar_search"), True),
            avatar_query=_str(
                d.get("avatar_query"),
                "金发双马尾 冰蓝眼睛 二次元 少女 头像 插画",
            ),
            avatar_vision_check=_bool(d.get("avatar_vision_check"), True),
            avatar_dir=_str(d.get("avatar_dir"), "data/social/avatars"),
            avatar_interval_days=_int(d.get("avatar_interval_days"), 3, 1, 365),
            quiet_hours=_str(d.get("quiet_hours"), "00:30-08:00"),
        )


@dataclass
class LifeConfig:
    enabled: bool = True
    daily_token_budget: int = 20000
    plan_time: str = "08:30"
    max_activities: int = 8
    catch_up_minutes: int = 120
    quiet_hours: str = "00:30-08:00"
    allow_video: bool = False
    video_urls: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "LifeConfig":
        plan_time = _str(d.get("plan_time"), "08:30").strip()
        if not re.fullmatch(r"\d{1,2}:\d{2}", plan_time):
            plan_time = "08:30"
        return cls(
            enabled=_bool(d.get("enabled"), True),
            daily_token_budget=_int(
                d.get("daily_token_budget"), 20000, 1000, 2_000_000
            ),
            plan_time=plan_time,
            max_activities=_int(d.get("max_activities"), 8, 1, 24),
            catch_up_minutes=_int(d.get("catch_up_minutes"), 120, 0, 720),
            quiet_hours=_str(d.get("quiet_hours"), "00:30-08:00"),
            allow_video=_bool(d.get("allow_video"), False),
            video_urls=_str_list(d.get("video_urls")),
        )


@dataclass
class TiebaConfig:
    enabled: bool = False
    forums: list[str] = field(default_factory=lambda: ["网络游戏", "lol", "动漫"])
    daily_limit: int = 3
    reply_max_chars: int = 80
    dry_run: bool = False
    min_thread_replies: int = 0
    blocked_words: list[str] = field(
        default_factory=lambda: [
            "政治", "医疗", "药", "自杀", "报警", "法律", "股票", "投资",
            "代练", "交易", "招聘", "兼职", "加群", "微信", "qq",
        ]
    )

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TiebaConfig":
        return cls(
            enabled=_bool(d.get("enabled"), False),
            forums=[
                item[:20]
                for item in _str_list(d.get("forums"))[:10]
                if item.strip()
            ]
            or ["网络游戏"],
            daily_limit=_int(d.get("daily_limit"), 3, 1, 10),
            reply_max_chars=_int(d.get("reply_max_chars"), 80, 30, 200),
            dry_run=_bool(d.get("dry_run"), False),
            blocked_words=[
                item.lower()
                for item in _str_list(d.get("blocked_words"))[:50]
                if item.strip()
            ]
            or ["政治", "医疗", "自杀", "报警", "法律", "股票", "投资"],
        )


@dataclass
class ScreenshotConfig:
    enabled: bool = True
    keep_files: int = 30

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ScreenshotConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            keep_files=_int(d.get("keep_files"), 30, 5, 500),
        )


@dataclass
class GameConfig:
    enabled: bool = True
    url: str = "https://miyeji.cn/games/yi-he-wang-shi"
    title: str = "沂河往事"
    max_turns: int = 300
    max_minutes: int = 240
    report_min_minutes: int = 10
    session_token_budget: int = 60000
    daily_token_budget: int = 150000
    quiet_reports: bool = True
    report_min_score: int = 512
    report_gap_hours: int = 6
    stuck_turns_min: int = 18
    stuck_turns_max: int = 32

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "GameConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            url=_str(d.get("url"), "https://miyeji.cn/games/yi-he-wang-shi").strip(),
            title=_str(d.get("title"), "沂河往事").strip() or "沂河往事",
            max_turns=_int(d.get("max_turns"), 300, 10, 2000),
            max_minutes=_int(d.get("max_minutes"), 240, 10, 1440),
            report_min_minutes=_int(d.get("report_min_minutes"), 10, 2, 240),
            daily_token_budget=_int(
                d.get("daily_token_budget"), 150000, 10000, 2_000_000
            ),
            quiet_reports=_bool(d.get("quiet_reports"), True),
            report_min_score=_int(d.get("report_min_score"), 512, 64, 100000),
            report_gap_hours=_int(d.get("report_gap_hours"), 6, 1, 168),
            session_token_budget=_int(
                d.get("session_token_budget"), 80000, 5000, 1000000
            ),
            stuck_turns_min=_int(d.get("stuck_turns_min"), 18, 5, 100),
            stuck_turns_max=_int(d.get("stuck_turns_max"), 32, 5, 200),
        )


@dataclass
class ProactiveConfig:
    enabled: bool = True
    target_affinity: float = 0.55
    active_days: int = 30
    daily_limit: int = 5
    base_interval_minutes: int = 300
    min_interval_minutes: int = 120
    max_interval_minutes: int = 480
    followup_chance: float = 0.05
    followup_window_minutes: int = 15
    followup_min_delay_seconds: int = 180
    promise_enabled: bool = True
    promise_min_minutes: int = 2
    promise_max_minutes: int = 6
    quiet_hours: str = "01:00-08:00"

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ProactiveConfig":
        min_interval = _int(d.get("min_interval_minutes"), 120, 5, 10080)
        max_interval = _int(d.get("max_interval_minutes"), 480, min_interval, 20160)
        base_interval = _int(d.get("base_interval_minutes"), 300, 10, 20160)
        return cls(
            enabled=_bool(d.get("enabled"), True),
            target_affinity=_float(d.get("target_affinity"), 0.55, -1.0, 1.0),
            active_days=_int(d.get("active_days"), 30, 1, 3650),
            daily_limit=_int(d.get("daily_limit"), 5, 0, 100),
            base_interval_minutes=base_interval,
            min_interval_minutes=min_interval,
            max_interval_minutes=max_interval,
            followup_chance=_float(d.get("followup_chance"), 0.05, 0.0, 1.0),
            followup_window_minutes=_int(d.get("followup_window_minutes"), 15, 1, 120),
            followup_min_delay_seconds=_int(
                d.get("followup_min_delay_seconds"), 180, 30, 3600
            ),
            promise_enabled=_bool(d.get("promise_enabled"), True),
            promise_min_minutes=_int(d.get("promise_min_minutes"), 2, 1, 120),
            promise_max_minutes=max(
                _int(d.get("promise_max_minutes"), 6, 1, 240),
                _int(d.get("promise_min_minutes"), 2, 1, 120),
            ),
            quiet_hours=_str(d.get("quiet_hours"), "01:00-08:00"),
        )


@dataclass
class DrawConfig:
    enabled: bool = True
    provider: str = "pollinations"
    model: str = "flux"
    width: int = 768
    height: int = 768
    timeout: float = 90.0
    max_mb: float = 8.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DrawConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            provider=_str(d.get("provider"), "pollinations"),
            model=_str(d.get("model"), "flux"),
            width=_int(d.get("width"), 768, 256, 2048),
            height=_int(d.get("height"), 768, 256, 2048),
            timeout=_float(d.get("timeout"), 90.0, 15.0, 300.0),
            max_mb=_float(d.get("max_mb"), 8.0, 0.5, 20.0),
        )


@dataclass
class AudioConfig:
    enabled: bool = True
    model: str = "small"
    device: str = "cpu"
    compute_type: str = "int8"
    language: str = "zh"
    initial_prompt: str = "小满，小明，QQ聊天"
    max_mb: float = 10.0
    timeout: float = 120.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AudioConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            model=_str(d.get("model"), "small"),
            device=_str(d.get("device"), "cpu"),
            compute_type=_str(d.get("compute_type"), "int8"),
            language=_str(d.get("language"), "zh"),
            initial_prompt=_str(d.get("initial_prompt"), "小满，小明，QQ聊天"),
            max_mb=_float(d.get("max_mb"), 10.0, 0.5, 50.0),
            timeout=_float(d.get("timeout"), 120.0, 10.0, 600.0),
        )


@dataclass
class PyDrawConfig:
    enabled: bool = True
    timeout: float = 20.0
    max_png_mb: float = 5.0

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "PyDrawConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            timeout=_float(d.get("timeout"), 20.0, 5.0, 120.0),
            max_png_mb=_float(d.get("max_png_mb"), 5.0, 0.5, 20.0),
        )


@dataclass
class ShareConfig:
    enabled: bool = True
    daily_limit_per_group: int = 3
    min_interval_minutes: int = 120
    active_days: int = 14
    active_window_minutes: int = 5
    quiet_hours: str = "00:30-08:00"
    allow_video: bool = True
    friend_enabled: bool = True
    friend_daily_limit: int = 2
    friend_min_interval_minutes: int = 180
    friend_min_affinity: float = 0.35
    queries: list[str] = field(default_factory=list)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ShareConfig":
        return cls(
            enabled=_bool(d.get("enabled"), True),
            daily_limit_per_group=_int(
                d.get("daily_limit_per_group"), 3, 0, 20
            ),
            min_interval_minutes=_int(
                d.get("min_interval_minutes"), 120, 10, 10080
            ),
            active_days=_int(d.get("active_days"), 14, 1, 3650),
            active_window_minutes=_int(
                d.get("active_window_minutes"), 5, 0, 120
            ),
            quiet_hours=_str(d.get("quiet_hours"), "00:30-08:00"),
            allow_video=_bool(d.get("allow_video"), True),
            friend_enabled=_bool(d.get("friend_enabled"), True),
            friend_daily_limit=_int(d.get("friend_daily_limit"), 2, 0, 20),
            friend_min_interval_minutes=_int(
                d.get("friend_min_interval_minutes"), 180, 10, 10080
            ),
            friend_min_affinity=_float(
                d.get("friend_min_affinity"), 0.35, -1.0, 1.0
            ),
            queries=_str_list(d.get("queries")),
        )


@dataclass
class BodyConfig:
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "BodyConfig":
        return cls(enabled=_bool(d.get("enabled"), True))


@dataclass
class WorldConfig:
    enabled: bool = True

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "WorldConfig":
        return cls(enabled=_bool(d.get("enabled"), True))


@dataclass
class Config:
    deepseek: DeepSeekConfig = field(default_factory=DeepSeekConfig)
    cheap: DeepSeekConfig = field(default_factory=DeepSeekConfig)
    qq: QQConfig = field(default_factory=QQConfig)
    persona: PersonaConfig = field(default_factory=PersonaConfig)
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    learning: LearningConfig = field(default_factory=LearningConfig)
    browser: BrowserConfig = field(default_factory=BrowserConfig)
    video: VideoConfig = field(default_factory=VideoConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    social: SocialConfig = field(default_factory=SocialConfig)
    life: LifeConfig = field(default_factory=LifeConfig)
    tieba: TiebaConfig = field(default_factory=TiebaConfig)
    screenshot: ScreenshotConfig = field(default_factory=ScreenshotConfig)
    game: GameConfig = field(default_factory=GameConfig)
    body: BodyConfig = field(default_factory=BodyConfig)
    world: WorldConfig = field(default_factory=WorldConfig)
    proactive: ProactiveConfig = field(default_factory=ProactiveConfig)
    share: ShareConfig = field(default_factory=ShareConfig)
    draw: DrawConfig = field(default_factory=DrawConfig)
    pydraw: PyDrawConfig = field(default_factory=PyDrawConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    root: Path = field(default_factory=Path.cwd)
    source: Path | None = None

    @property
    def persona_path(self) -> Path:
        return self.root / "data" / "persona.json"

    @property
    def db_path(self) -> Path:
        path = Path(self.memory.db_path)
        return path if path.is_absolute() else self.root / path


def load_config(path: str | Path = "config.toml") -> Config:
    root = Path(__file__).resolve().parent.parent
    cfg_path = Path(path)
    if not cfg_path.is_absolute():
        cfg_path = root / cfg_path

    raw: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("rb") as fh:
            raw = tomllib.load(fh)

    cfg = Config(
        deepseek=DeepSeekConfig.from_dict(raw.get("deepseek") or {}),
        cheap=DeepSeekConfig.from_dict(raw.get("cheap") or {"enabled": False}),
        qq=QQConfig.from_dict(raw.get("qq") or {}),
        persona=PersonaConfig.from_dict(raw.get("persona") or {}),
        memory=MemoryConfig.from_dict(raw.get("memory") or {}),
        learning=LearningConfig.from_dict(raw.get("learning") or {}),
        browser=BrowserConfig.from_dict(raw.get("browser") or {}),
        video=VideoConfig.from_dict(raw.get("video") or {}),
        vision=VisionConfig.from_dict(raw.get("vision") or {}),
        social=SocialConfig.from_dict(raw.get("social") or {}),
        life=LifeConfig.from_dict(raw.get("life") or {}),
        tieba=TiebaConfig.from_dict(raw.get("tieba") or {}),
        screenshot=ScreenshotConfig.from_dict(raw.get("screenshot") or {}),
        game=GameConfig.from_dict(raw.get("game") or {}),
        body=BodyConfig.from_dict(raw.get("body") or {}),
        world=WorldConfig.from_dict(raw.get("world") or {}),
        proactive=ProactiveConfig.from_dict(raw.get("proactive") or {}),
        share=ShareConfig.from_dict(raw.get("share") or {}),
        draw=DrawConfig.from_dict(raw.get("draw") or {}),
        pydraw=PyDrawConfig.from_dict(raw.get("pydraw") or {}),
        audio=AudioConfig.from_dict(raw.get("audio") or {}),
        root=root,
        source=cfg_path if cfg_path.exists() else None,
    )
    return cfg
