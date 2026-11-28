from __future__ import annotations

import asyncio
import base64
import json
import logging
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable

from .config import Config
from .draw import DrawBlocked, DrawError
from . import groups as group_mod
from . import intent as intent_mod
from .interest import reply_hint, score_interest
from .pydraw import PyDrawError
from .groupbook import GroupBook
from .lexicon import SignalBook
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona
from .prompt import build_chat_messages, build_system_prompt, render_transcript
from .styleguard import rewrite as soften_style
from .screenshot import (
    PAGE_PROMPT,
    SCREEN_PROMPT,
    capture_page,
    capture_screen,
    cleanup as cleanup_screenshots,
)
from .stickers import STICKER_WORDS
from .styleaudit import learned_hits
from .util import (
    LINK_ASK_RE,
    SEARCH_ASK_RE,
    Tone,
    clamp,
    clean_reply,
    detect_tone,
    is_skip,
    jaccard,
    split_reply,
    tokenize,
    video_keyword,
)

log = logging.getLogger("chat")

Sender = Callable[[str, str], Awaitable[Any]]


def _image_kind(desc: str) -> str:
    match = re.search(r"【类型】\s*([^\n]+)", desc)
    if match:
        return match.group(1).strip()
    if any(word in desc for word in ("截图", "帖子", "评论", "聊天记录")):
        return "截图"
    if any(word in desc for word in STICKER_WORDS):
        return "表情包"
    return ""

def _is_closing(text: str, store: Any = None, root: Any = None) -> bool:
    from .closers import is_closing

    return is_closing(text, store, root)


MESSAGE_SEPARATOR = "|||"
STICKER_RE = re.compile(r"\[(?:表情包|表情|sticker)\s*[:：]\s*([^\]\n]{1,30})\]", re.I)
DRAW_RE = re.compile(r"\[(?:画图|画画|draw)\s*[:：]\s*([^\]\n]{1,200})\]", re.I)
PLAYFUL_META_RE = re.compile(
    r"(开玩笑|逗你|逗你的|闹着玩|别当真|不是认真的|说着玩|逗一下|玩梗)"
)
SERIOUS_META_RE = re.compile(
    r"(认真的|不是玩笑|没开玩笑|真生气|真的生气|你过分|受够了|别闹了|不是说笑)"
)
PLAYFUL_TEASE_RE = re.compile(
    r"(菜|笨|傻|呆|就这|不行啊|笑死|哈哈哈|草|狗头|doge|逗你|开玩笑|"
    r"损你|嘴硬|小样|阴阳|离谱|乐子|教坏|带坏|学坏|你们真的|"
    r"兴趣.{0,6}(?:奇怪|离谱|歪))"
)
SERIOUS_RE = re.compile(
    r"(滚|恶心|讨厌你|别理我|别跟我说话|拉黑|分手|真的生气|我很生气|"
    r"你过分|受够了|别再来烦我)"
)
JOKE_RE = re.compile(
    r"(?:哈哈|hhh|草|笑死|绷不住|逗你|开玩笑|开个玩笑|狗头|doge|乐死|"
    r"🤣|😂|😄|😆|调侃|整活)"
)
HARSH_RE = re.compile(
    r"(?:你管|凭什么|少来|关你|爱信不信|别废话|有病|滚|烦不烦|你倒是|"
    r"谁让你|不然呢|哪只眼睛|跟我没关系|不关我事|关我什么事|"
    r"发这干啥|发这个干啥|发这干嘛)"
)
CRITIC_RE = re.compile(
    r"(?:你说话|你这句|你刚才|你是不是|你老是|又反问|别反问|说清楚|"
    r"太冲|太硬|太像|不像人|AI ?味|ai ?味|哪句|笨|啰嗦|烦人|凶|冷|顶人)"
)
VIDEO_ASK_RE = re.compile(
    r"(?:看|刷|打开|放)(?:个|一个|会儿|段)?\s*(?:视频|b站|B站|bilibili)"
    r"|(?:视频|b站|B站).{0,6}(?:看|刷)"
)
SELF_ASK_RE = re.compile(
    r"(?:这|马上|现在)?就?去(?:问问|问一下|打听一下|问)(?:了)?|(?:问问|问一下|打听一下)(?:他|她)"
)
SELF_ASK_TOPIC_RE = re.compile(r"(?:问问|问一下|打听一下|打听)(?:他|她)?([^。！？\n]{0,30})")
GO_CHAT_RE = re.compile(
    r"(?:去找|去跟|去和|主动找|主动跟|主动和)\s*([^\s，。！？,.!?]{1,12}?)\s*"
    r"(?:聊|说|打(?:个)?招呼|发)"
)
SEND_RE = re.compile(
    r"\[(?:发给|私聊|sendto)\s*[:：]\s*([^|\]\n]{1,30})\s*[|｜]\s*([^\]]{1,500})\]",
    re.I,
)
SEND_IMAGES_RE = re.compile(
    r"把(?:那|这|刚才|之前)?[^，。！？]{0,10}(?:图|画|照片)[^，。！？]{0,8}"
    r"(?:再|都)?发(?:给|过去|过来)"
)
SEND_IMAGE_TO_RE = re.compile(r"发给\s*([^\s，。！？]{1,12})")
SEND_IMAGE_RE = re.compile(
    r"\[发图\s*[:：]\s*([^|\]\n]{1,30})\s*[|｜]\s*(\d{1,8})\]",
    re.I,
)
IMMEDIATE_SENT_RE = re.compile(r"(?:这回|这次|现在|这就)(?:真)?发(?:了|出去|过去)")
SENT_CLAIM_RE = re.compile(
    r"(发过去了|已经发了|我发了|刚发了|刚才发了|发好了|已发送|"
    r"给他发了|给她发了|发给他了|发给她了|图发了|图发过去了|已经发图)"
)
SEND_INTENT_RE = re.compile(
    r"(发给|发给我|发给他|发给她|代发|转发给|传给他|传给她|"
    r"发过去|发一下给|帮我发|替我发)"
)
DRAW_PROGRESS_RE = re.compile(
    r"(快画完了|马上画好|还在画|在画了|画好了|画完啦|画完了|已经画好|画出来了)"
)
GROUP_REACTION_RE = re.compile(
    r"^\s*(?:@\S+\s*)?"
    r"(?:草+|哈+|hhh|笑死|好吧|行吧|有道理|确实|哦+|嗯+|啊+|ok|好|行|可以|收到|666|牛|绝了)"
    r"(?:\(.*\))?\s*[。！!，,\s]*$",
    re.I,
)
SCREENSHOT_RE = re.compile(
    r"(截(?:个|一)?屏|"
    r"(?:帮我|给我|你|来|快).{0,4}截(?:个|一)?图|"
    r"截(?:个|一)?图(?:发给|发我|给我|看看|一下)|"
    r"截图(?:发给|发我|给我)|"
    r"发我(?:一张)?截图|"
    r"看看(?:我的|我)?(?:电脑)?屏幕|"
    r"我屏幕上.{0,8}(?:报错|是什么|怎么|咋|啥|不对)|"
    r"把.{0,8}(?:网页|页面|浏览器).{0,6}截)"
)
PAGE_HINT_RE = re.compile(r"(网页|页面|浏览器|当前页|你现在看)")
SCREEN_VIEW_RE = re.compile(
    r"(看到什么|是什么|帮我看看|看下|读一下|有什么|报错|怎么回事|分析|哪里不对)"
)
GAME_START_RE = re.compile(
    r"((?:继续|接着)玩[\s。！!？?]*$|"
    r"(?:继续|接着|开始|去)?玩.{0,8}(?:沂河|游戏|2048|一局)|"
    r"玩到通关|玩完(?:它|这个)?)"
)
GAME_STOP_RE = re.compile(
    r"(别玩|不玩|别继续玩|别接着玩|先别玩|停一下|停下|暂停玩|先停了)"
)
GAME_STATUS_RE = re.compile(
    r"(玩到哪|游戏进度|通关了吗|玩完了吗|进度怎么样|玩得怎么样|多少分)"
)
GAME_HINT_RE = re.compile(
    r"(员工|线索|页面|试试|看看|继续|接着|加油|提示|介绍|搜|搜索|输入|去.{0,6}(?:找|看|翻))"
)

MARKET_PATTERN = (
    r"甩(?:过去|过来|群里|给你)|揣(?:兜|着)|兜里|手痒|"
    r"拍桌|挑眉|咧嘴|拿捏|整活|门儿清|得劲|"
    r"扒(?:段子|料|瓜|点|些|一)|扔(?:给|过|群|来|去)|"
    r"塞(?:给|进|你)|掏(?:出|个|点)|捞(?:到|点)|挖(?:到|点)|"
    r"这儿|那儿|玩儿|事儿|点儿|会儿|味儿|劲儿|玩意儿|哥们儿|倍儿|"
    r"可.{1,6}着呢|攒着"
)
MARKET_ROOTS = (
    "甩", "揣", "兜里", "手痒", "拍桌", "挑眉", "咧嘴", "拿捏", "整活",
    "门儿清", "得劲", "扒", "扔", "塞", "掏", "捞", "挖",
    "这儿", "那儿", "玩儿", "事儿", "点儿", "会儿", "味儿", "劲儿",
    "玩意儿", "哥们儿", "倍儿", "着呢", "攒着", "攒",
)
CLARITY_RE = re.compile(
    r"(防盗链|挂链接|重存|核名字|那种感觉|这个事|那个东西|"
    r"链路|兜底|对齐|闭环|颗粒度|落盘|部署|接口|复用)"
)

AI_SMELL_RE = re.compile(
    r"我认(?!识|为|真|同|得|路|字|错|罚)|我服(?!气|务)|呆滞|绝了|太真实了|这个狠|"
    r"先认一?句|说到底|本质上|换句话说|总的来说|"
    r"不是.{1,12}而是|没有.{1,12}只有|"
    r"就那样[？?]|还行吧[？?]|半截.{0,6}(?:卡|堵|吊)|卡在这儿|卡在这|卡一半|卡在半|"
    r"这个问题(?:很|挺)?有意思|让我(?:从|先)?(?:几个方面|分析)|可以从.{1,8}方面|"
    r"比.{1,12}(?:强|好|顶用|合适|管用)|谁(?:不会|都会)(?:说|讲)|才(?:顶用|管用|算数|实在)|"
    r"接住话|接话|会接话|用什么接|怎么接|怎么回应|怎么聊|"
    r"关键看.{0,10}(?:聊|接)|能.{0,6}才(?:管用|顶用|算数)|"
    r"某种(?:程度|意义)|一种.{0,6}的感觉|"
    r"你可真行|还理直气壮|损完人还|刚说完.{0,12}转头又|"
    r"要是把.{1,20}(?:工夫|时间).{0,12}(?:拿去|用在)|"
    r"这轮.{0,4}(?:不|先)|翻轮|说一句.{0,12}我就|"
    r"够可以的|亏你(?:想|说)|你倒是|存心的|你刚.{1,10}又|"
    r"收得.{0,4}快|这口气|这种口气|改口.{0,4}真快|委屈巴巴|"
    r"这句还差不多|这话还差不多|还差不多吧|够我记|下次多(?:说|夸|讲)|等半天就|"
    r"不能不(?:搭理|回|管)|这不就对了|你这就对了|"
    r"我不认|我不顶你|不认这套|才算过关|不绕(?![圈子])|不顶(?![嘴人])|"
    r"另.{0,8}(?:页面|窗口|频道|条线)|串台|串线|"
    r"你倒是|你管|凭什么|爱信不信|谁让你|不然呢|哪只眼睛|少来这套|"
    r"哪句[啊呀？?，,。]|说清楚点|说具体点|哪句说错|"
    r"哪句(?:硬|错|像|不对|不像)|具体说说|你指(?:一下|给我看)|指出来我看看|"
    + MARKET_PATTERN
)
MARKET_RE = re.compile(MARKET_PATTERN)
DISLIKE_RE = re.compile(
    r"ai味|AI味|AI 味|像\s*ai|像\s*AI|太像ai|太像AI|人机|机器人味|模板腔|模板化|"
    r"不像人|不像真人|驴唇不对马嘴|答非所问|太机械|这句不行|别这么说|别这么写|"
    r"鱼八股|八股"
)
FUN_ASK_RE = re.compile(
    r"(好玩|有意思|有趣|新鲜事|故事|看到什么|刷到什么|分享|讲讲|最近.*(?:玩|看|刷))"
)
CLOSING_RE = re.compile(
    r"^(嗯+|好+|行+|去吧|晚安|睡吧|去躺|休息|看完.*(?:说|聊)|回头聊|"
    r"就这样|先这样|不聊了|改天聊|回聊)[。！!，,\s]*$"
)
CLAIM_RE = re.compile(
    r"(我(?:看|读|搜|找|查)(?:完|过|到)了|看完了|读完了|看过了|读过了|"
    r"搜到了|找到了|搜过了)"
)
CONFIRM_TOPIC_RE = re.compile(r"(改完了|改好了|生效了|搞定了|完事了|已经好了|神了)")
NAG_TOPIC_RE = re.compile(r"(改了没|改完没|生效没|重启生效|改了还是没改|确认一下)")


PROACTIVE_COMPLAINT_RE = re.compile(
    r"(别再?主动|别主动找|别老(?:发|找|来|打扰)|别烦我|烦不烦|"
    r"不用你主动|别整天找我|别一直发)"
)


def detect_scenes(
    text: str, has_media: bool = False, has_url: bool = False
) -> list[str]:
    """按当下这句话判断该带哪个场景的接法；最多两个，避免提示词太满。"""
    text = text or ""
    scenes: list[str] = []
    if has_media or has_url or re.search(r"梗图|表情包|链接|视频|转发", text):
        scenes.append("reaction")
    if re.search(
        r"(难过|烦死|烦|累|委屈|想哭|崩溃|不开心|压力|焦虑|失眠|难受|心里堵)",
        text,
    ):
        scenes.append("comfort")
    if re.search(r"(厉害|牛|强|好看|好听|棒|优秀|靠谱)", text) and len(text) <= 24:
        scenes.append("praise")
    if re.search(r"(菜|笨|傻|呆|废|不行|摆烂|菜鸡)", text):
        scenes.append("tease")
    if re.search(r"(帮我|替我|给我|你去|麻烦你|能不能帮|帮我一下)", text):
        scenes.append("request")
    if re.search(r"(对不起|抱歉|我错了|原谅|不好意思)", text):
        scenes.append("apology")
    if re.search(
        r"(我考上|我赢了|我过了|好消息|升职|加薪|拿到|成功了|成了|过了)", text
    ):
        scenes.append("goodnews")
    out: list[str] = []
    for scene in scenes:
        if scene not in out:
            out.append(scene)
    return out[:2]
CURT_RE = re.compile(
    r"哪句|说清楚|你说|凭什么|不然呢|你总不能|算我自己|别喊我|你管"
)
ACTIVITY_CLAIM_RE = re.compile(
    r"在(?:看|打|玩|刷|追)(?P<obj>世界赛|比赛|直播|视频|游戏|番剧|番|剧|S16|LOL|英雄联盟)"
)
INTERJECT_RE = re.compile(
    r"^(?:啊[？?]?|嗯[？?…。]*|哦[？。…]*|奥[？?]?|诶[？?]?|哎[，,]?|行[，,]?|好好|好吧|好的)[\s，,。…]*"
)



@dataclass
class IncomingMessage:
    kind: str                      # private | group
    user_id: str
    nickname: str
    text: str
    at_self: bool = False
    group_id: str | None = None
    message_id: str | None = None
    reply_to: str | None = None
    ts: float = field(default_factory=time.time)
    db_id: int | None = None
    images: list[dict] = field(default_factory=list)
    audios: list[dict] = field(default_factory=list)

    @property
    def scope(self) -> str:
        if self.kind == "group":
            return f"group:{self.group_id}"
        return f"private:{self.user_id}"

    @property
    def addressed(self) -> bool:
        return self.kind == "private" or self.at_self


class ChatEngine:
    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        learner: object | None = None,
        sender: Sender | None = None,
        vision: Any | None = None,
        browser: Any | None = None,
    ) -> None:
        self.cfg = cfg
        self.signals = SignalBook(cfg.root)
        self.groups = GroupBook(cfg.root)
        self.store = store
        self.persona = persona
        self.llm = llm
        self.learner = learner
        self.vision = vision
        self.browser = browser
        self.sender: Sender = sender or self._noop_sender
        self.segment_sender: Callable[[str, list[dict[str, Any]]], Awaitable[Any]] | None = None
        self.sticker_book: Any | None = None
        self.visual_feed: Any | None = None
        self.image_gen: Any | None = None
        self.py_drawer: Any | None = None
        self.audio_reader: Any | None = None
        self.on_reply: Callable[[str, str, str | None], None] | None = None
        self.approver: Any | None = None
        self.commitments: Any | None = None
        self._summary_tasks: dict[str, asyncio.Task] = {}
        self._topic_tasks: dict[str, asyncio.Task] = {}
        self.message_fetcher: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None
        self._quoted_cache: dict[str, dict[str, Any] | None] = {}
        self._queues: dict[str, list[IncomingMessage]] = {}
        self._workers: dict[str, asyncio.Task] = {}
        self._locks: dict[str, asyncio.Lock] = {}
        self._seen_ids: set[str] = set()
        self._last_reply_at: dict[str, float] = {}
        self._last_merge: dict[str, float] = {}
        self._group_reply_times: dict[str, deque[float]] = {}
        self._group_pause_until: dict[str, float] = {}
        self._group_last_reply_to: dict[str, tuple[str, float]] = {}
        self._group_threads: dict[str, dict[str, Any]] = {}
        self._bot_message_ids: dict[str, deque[str]] = {}
        self._history_at: dict[str, float] = {}
        self._last_sent: dict[str, tuple[str, float]] = {}
        self.game_task: asyncio.Task | None = None
        self.game_session: Any | None = None
        self.reply_count = 0
        self.skip_count = 0
        self.error_count = 0
        self.cheap_llm: DeepSeekClient | None = None

    def _fast_client(self) -> DeepSeekClient:
        if self.cheap_llm is None:
            return self.llm
        try:
            until = float(self.store.get_kv("cheap_off_until", "0") or 0)
        except ValueError:
            until = 0.0
        if time.time() < until:
            return self.llm
        return self.cheap_llm

    def _pause_cheap(self, reason: str) -> None:
        self.store.set_kv("cheap_off_until", time.time() + 3600)
        log.warning("便宜模型额度不足，接下来 60 分钟直接用主模型（%s）", reason[:80])

    async def _fast_chat(self, messages, **kwargs):
        client = self._fast_client()
        try:
            return await client.chat(messages, **kwargs)
        except LLMError as exc:
            if client is not self.llm:
                text = str(exc)
                if any(key in text for key in ("余额", "额度", "quota", "balance")):
                    self._pause_cheap(text)
                else:
                    log.warning("便宜模型失败（%s），改用主模型", text[:60])
                return await self.llm.chat(messages, **kwargs)
            raise

    async def _fast_chat_json(self, messages, **kwargs):
        client = self._fast_client()
        try:
            return await client.chat_json(messages, **kwargs)
        except LLMError as exc:
            if client is not self.llm:
                text = str(exc)
                if any(key in text for key in ("余额", "额度", "quota", "balance")):
                    self._pause_cheap(text)
                else:
                    log.warning("便宜模型失败（%s），改用主模型", text[:60])
                return await self.llm.chat_json(messages, **kwargs)
            raise

    PRAISE_WORDS = (
        "厉害", "牛", "好棒", "真好", "最喜欢", "喜欢你", "谢谢",
        "靠谱", "聪明", "可爱",
    )
    INSULT_WORDS = ("笨", "傻", "蠢", "呆", "弱智")
    ENCOURAGE_WORDS = (
        "加油", "你可以", "相信你", "做得好", "进步", "不错", "辛苦了",
        "别灰心", "继续保持", "有进步", "很棒", "挺好",
    )
    CRITICIZE_RE = re.compile(
        r"(你(?:怎么|又|老是|总是)?(?:这样|回事|搞的)|你错了|说错|记错|搞错|"
        r"不对|失望|批评|训|不靠谱|又忘|别装了|骗人|编的|搞什么)"
    )
    FACTUAL_RE = re.compile(r"(错|忘|记混|说错|搞错|没做|骗|编|不对|不是这样)")
    REASSURE_RE = re.compile(r"(不怪你|不是你的错|没事|别自责|你已经很好)")

    GIFT_RE = re.compile(
        r"(?:给你|转你|打给你|赏你|发你|给你转|转给你)\s*(\d{1,3})\s*(?:块|元|块钱)?"
    )
    TREAT_RE = re.compile(r"请你(?:吃|喝)([\u4e00-\u9fa5]{1,6})")

    def _maybe_gift(self, msg: IncomingMessage, text: str) -> None:
        """管理员说“给你 20 块”“请你喝奶茶”，就真进她兜里。"""
        if str(msg.user_id) not in self.cfg.qq.admins:
            return
        from .money import earn, price_of

        match = self.GIFT_RE.search(text or "")
        if match:
            amount = min(200, int(match.group(1)))
            if amount > 0:
                earn(self.store, amount, "主人给的")
                log.info("主人给了她 %d 元", amount)
        treat = self.TREAT_RE.search(text or "")
        if treat:
            price = price_of(treat.group(1)) or 5.0
            earn(self.store, price, f"有人请她{treat.group(1)}")
            log.info("有人请她 %s（%.0f 元）", treat.group(1), price)

    def _appraise_message(
        self, msg: IncomingMessage, text: str, tone: Tone
    ) -> None:
        """按消息内容补一层事件评估：被骂、被夸、同一件事被反复问。"""
        persona = self.persona
        if tone.rudeness < 0.15 and any(
            word in text for word in self.INSULT_WORDS
        ):
            persona.appraise("insult", 0.8, note="被说笨/傻")
            self._bump_cooperation(-0.03)
        if any(word in text for word in self.PRAISE_WORDS):
            persona.appraise("praise", 0.8, note="被夸了一句")
            self._bump_cooperation(0.03)
        if self.REASSURE_RE.search(text):
            persona.appraise("encouraged", 0.9, note="被安慰了")
            self._bump_cooperation(0.04)
        elif any(word in text for word in self.ENCOURAGE_WORDS):
            persona.appraise("encouraged", 0.8, note="被鼓励了")
            self._bump_cooperation(0.03)
        if self.CRITICIZE_RE.search(text):
            factual = bool(self.FACTUAL_RE.search(text))
            accepts = factual and float(persona.traits.get("pride", 0.5)) < 0.68
            persona.appraise(
                "scolded_wrong" if accepts else "scolded_right",
                1.0,
                note="被批评了",
            )
            sensitivity = float(persona.traits.get("sensitivity", 0.5))
            self._bump_cooperation(-0.05 - 0.05 * sensitivity)
        tokens = set(tokenize(text))
        if len(tokens) < 3:
            return
        rows = self.store.recent_messages(msg.scope, 8)
        for row in rows:
            if str(row.get("role")) != "user":
                continue
            content = str(row.get("content") or "")
            if content == text:
                continue
            if jaccard(tokens, set(tokenize(content))) >= 0.6:
                persona.appraise("repeated", 0.9, note="同一件事被反复问")
                break

    async def _noop_sender(self, scope: str, text: str) -> None:
        log.info("[未配置发送通道] %s <- %s", scope, text)

    # ---------------------------------------------------------------- receiving

    async def on_message(self, msg: IncomingMessage) -> None:
        if msg.message_id:
            if msg.message_id in self._seen_ids:
                return
            self._seen_ids.add(msg.message_id)
            if len(self._seen_ids) > 5000:
                self._seen_ids.clear()

        text = (msg.text or "").strip()
        if not text and msg.images:
            text = "[图片]"
        if not text:
            return
        if str(msg.user_id) in self.cfg.qq.ignore_users:
            return

        scope = msg.scope
        self.store.set_kv(f"followup_due:{scope}", 0)
        tone = detect_tone(text)
        msg.db_id = self.store.add_message(
            scope, msg.user_id, msg.nickname, "user", text, msg.ts
        )
        self.store.touch_user(msg.user_id, msg.nickname)
        body = self._body()
        if self.cfg.body.enabled:
            body.tick()
            self._settle_body(body)
        if body.asleep and self.cfg.body.enabled:
            if str(msg.user_id) in self.cfg.qq.admins:
                body.wake_by_call()
                body.save()
                log.info("睡着了，被主人叫醒：%s", text[:30])
            else:
                body.save()
                log.info("睡着了，先不回：%s", scope)
                return
        else:
            body.save()
        self.persona.apply_tone(tone, addressed=msg.addressed)
        try:
            self._appraise_message(msg, text, tone)
        except Exception:
            log.debug("情绪评估失败", exc_info=True)
        try:
            self._maybe_gift(msg, text)
        except Exception:
            log.debug("记录打钱失败", exc_info=True)
        try:
            self._maybe_close_topic(scope, text)
        except Exception:
            log.debug("收口话题失败", exc_info=True)
        try:
            if await self._maybe_send_write(scope, text):
                return
        except Exception:
            log.debug("发最近写的东西失败", exc_info=True)
        if str(msg.user_id) in self.cfg.qq.admins:
            try:
                if await self._admin_command(scope, str(msg.user_id), text):
                    return
            except Exception:
                log.debug("执行管理员指令失败", exc_info=True)

        if self.learner is not None:
            try:
                self.learner.note_user_message(scope)  # type: ignore[attr-defined]
            except Exception:
                log.exception("记录学习计数失败")

        wants = self._wants_reply(msg, tone)
        if not wants:
            log.debug("略过 %s/%s: %s", scope, msg.nickname, text[:40])
            return

        log.info(
            "%s | %s(%s): %s",
            "私聊" if msg.kind == "private" else "群聊",
            msg.nickname,
            msg.user_id,
            text[:120],
        )
        self._queues.setdefault(scope, []).append(msg)
        if len(self._queues[scope]) > 8:
            self._queues[scope] = self._queues[scope][-8:]
        self._ensure_worker(scope)

    def _auto_bots(self) -> set[str]:
        try:
            raw = json.loads(self.store.get_kv("auto_bots", "[]") or "[]")
        except (TypeError, ValueError):
            return set()
        return {str(x) for x in raw if str(x).strip()} if isinstance(raw, list) else set()

    def _is_auto_bot(self, user_id: str) -> bool:
        return str(user_id) in self._auto_bots()

    def _mark_auto_bot(self, user_id: str, note: str = "") -> None:
        bots = self._auto_bots()
        if str(user_id) in bots:
            return
        bots.add(str(user_id))
        self.store.set_kv("auto_bots", json.dumps(sorted(bots), ensure_ascii=False))
        log.info("自动识别为机器人：%s（%s）", user_id, note)

    def _loop_score(self, scope: str, partner: str, rounds: int) -> int:
        """判断是不是机器循环：看节奏和重复，不看聊了多久。"""
        rows = self.store.recent_messages(scope, 20)
        pair = [
            row
            for row in rows
            if row.get("role") == "bot"
            or str(row.get("speaker_id") or "") == str(partner)
        ]
        if len(pair) < 6:
            return 0
        bot_count = sum(1 for row in pair if row.get("role") == "bot")
        partner_count = len(pair) - bot_count
        turns = min(bot_count, partner_count)
        score = 0
        if turns >= 6:
            score += 2
        elif turns >= 4:
            score += 1
        span = float(pair[-1].get("ts") or 0) - float(pair[0].get("ts") or 0)
        if span <= 600:
            score += 2
        gaps: list[float] = []
        last_bot = 0.0
        texts: list[str] = []
        for row in rows:
            ts = float(row.get("ts") or 0)
            if row.get("role") == "bot":
                last_bot = ts
                continue
            if str(row.get("speaker_id") or "") != str(partner):
                continue
            if last_bot and ts > last_bot:
                gaps.append(ts - last_bot)
            texts.append(str(row.get("content") or ""))
        if gaps:
            avg = sum(gaps) / len(gaps)
            if avg <= 6:
                score += 2
            elif avg <= 12:
                score += 1
        if len(texts) >= 3:
            repeats = 0
            for a, b in zip(texts, texts[1:]):
                ta, tb = set(tokenize(a)), set(tokenize(b))
                if ta and tb:
                    repeats += jaccard(ta, tb) > 0.5
            if repeats >= 2:
                score += 2
        return score

    def _replying_fast(self, scope: str, partner: str) -> bool:
        """对方每次都在她说完后几秒内开口：人很少这么准。"""
        rows = self.store.recent_messages(scope, 24)
        last_bot = 0.0
        quick = 0
        total = 0
        for row in rows:
            if row.get("role") == "bot":
                last_bot = float(row.get("ts") or 0)
                continue
            if str(row.get("speaker_id") or "") != str(partner):
                continue
            total += 1
            ts = float(row.get("ts") or 0)
            if last_bot and 0 < ts - last_bot <= 6:
                quick += 1
        return total >= 6 and quick >= 5

    def _ping_pong(self, scope: str, limit: int = 8) -> tuple[str, int]:
        """群里只剩她和同一个人来回收尾时，返回那个人和回合数。"""
        rows = self.store.recent_messages(scope, limit)
        if len(rows) < 6:
            return "", 0
        others = {
            str(row.get("speaker_id") or "")
            for row in rows
            if row.get("role") != "bot"
        }
        others.discard("")
        if len(others) != 1:
            if others:
                self.store.set_kv(f"loop_mute:{scope}", "")
            return "", 0
        seq = ["bot" if row.get("role") == "bot" else "u" for row in rows]
        flips = sum(1 for a, b in zip(seq, seq[1:]) if a != b)
        if seq.count("bot") < 3 or flips < 5:
            return "", 0
        return others.pop(), flips // 2

    def _wants_reply(self, msg: IncomingMessage, tone: Tone) -> bool:
        if msg.kind == "private":
            return True
        scope = msg.scope
        mode = self.cfg.qq.group_mode
        if mode == "off":
            return False

        text = msg.text or ""
        now = time.time()
        uid = str(msg.user_id)
        if uid in self.cfg.qq.bot_users or self._is_auto_bot(uid):
            named = bool(
                msg.at_self
                or (self.persona.name and self.persona.name in text)
            )
            last = float(
                self.store.get_kv(f"bot_reply:{scope}:{msg.user_id}", "0") or 0
            )
            if not named:
                log.debug("别的机器人说话，不接：%s", text[:40])
                return False
            if now - last < 10 * 60:
                log.info(
                    "刚回过这个机器人，10 分钟内不再接：%s", msg.nickname
                )
                return False
            self.store.set_kv(f"bot_reply:{scope}:{msg.user_id}", str(now))
        partner, rounds = self._ping_pong(scope)
        if partner and str(msg.user_id) == partner:
            until = float(self.store.get_kv(f"loop_mute:{scope}", "0") or 0)
            score = self._loop_score(scope, partner, rounds)
            if score >= 6:
                self.store.set_kv(
                    f"loop_mute:{scope}", str(now + 15 * 60)
                )
                key = f"loop_strikes:{scope}:{partner}"
                try:
                    strikes = int(self.store.get_kv(key, "0") or 0)
                except ValueError:
                    strikes = 0
                strikes += 1
                self.store.set_kv(key, str(strikes))
                if strikes >= 2 or self._replying_fast(scope, partner):
                    self._mark_auto_bot(partner, f"{scope} 来回 {rounds} 轮")
                log.info(
                    "和 %s 来回 %d 轮、像机器循环（分 %d），冷处理 15 分钟（第 %d 次）",
                    partner,
                    rounds,
                    score,
                    strikes,
                )
                if not msg.at_self:
                    return False
            elif time.time() < until and not msg.at_self:
                log.debug("冷处理中，先不回 %s", partner)
                return False
        replying_to_bot = bool(
            msg.reply_to
            and msg.reply_to in self._bot_message_ids.get(scope, ())
        )
        previous = self.store.recent_messages(scope, 2)
        prev = None
        if len(previous) >= 2 and previous[-1]["id"] == msg.db_id:
            prev = previous[-2]
        elif previous and previous[-1]["role"] == "bot":
            prev = previous[-1]
        prev_is_bot = bool(
            prev
            and prev["role"] == "bot"
            and now - float(prev["ts"])
            <= self.cfg.qq.group_thread_reply_window_seconds
        )
        context_address = prev_is_bot and bool(
            re.search(
                r"(^你|^您|你(刚才|刚|之前|前面|说|觉得|认为|在吗|是不是|怎么|为什么|呢)"
                r"|您(刚才|刚|说|觉得))",
                text,
            )
        )
        direct = (
            msg.at_self
            or (self.persona.name and self.persona.name in text)
            or replying_to_bot
            or context_address
        )
        continuing = self._is_group_thread(scope, msg.user_id, text)
        if direct:
            if self._is_short_reaction(text):
                asked = bool(
                    prev_is_bot
                    and prev
                    and ("?" in str(prev.get("content") or "")
                         or "？" in str(prev.get("content") or ""))
                )
                if not asked:
                    return False
            self._note_group_thread(scope, msg.user_id)
            return True

        if mode == "mention":
            return False
        # 刚回过一句，别人也没点她，就先别抢话，免得一句话接一个话题到处跳
        last_reply = self._last_reply_at.get(scope, 0)
        if now - last_reply < 20 and not continuing:
            return False
        if not self._group_policy_ok(scope, direct=continuing):
            return False
        if continuing:
            self._note_group_thread(scope, msg.user_id)
            return True
        if mode == "always":
            return True

        if mode == "chance":
            user = self.store.get_user(msg.user_id) or {}
            affinity = float(user.get("affinity") or 0.0)
            chance = self.cfg.qq.chime_chance
            chance *= 1.35 - self.persona.mood["irritation"] * 0.85
            chance *= 0.75 + self.persona.traits["playfulness"] * 0.5
            chance *= 1.0 + affinity * 0.35
            if tone.rudeness >= 0.6:
                chance = max(chance, 0.12 + self.persona.traits["pride"] * 0.15)
            return random.random() < clamp(chance, 0.0, 0.9)

        if mode == "relevant":
            lowered = text.lower()
            hits = [
                weight
                for topic, weight in self.persona.interests.items()
                if topic
                and weight >= 0.15
                and topic.lower() in lowered
            ]
            if hits:
                chance = self.cfg.qq.group_interest_chance * (
                    0.65 + 0.5 * max(hits)
                )
                return random.random() < clamp(chance, 0.0, 0.98)
            if continuing:
                return random.random() < self.cfg.qq.group_continue_chance
            return False

        return False

    @staticmethod
    def _is_short_reaction(text: str) -> bool:
        text = (text or "").strip()
        if not text or "?" in text or "？" in text:
            return False
        return bool(GROUP_REACTION_RE.match(text))

    def _note_group_thread(self, scope: str, user_id: str | int) -> None:
        now = time.time()
        tokens: set[str] = set()
        try:
            for msg in self.store.recent_messages(scope, 12):
                tokens.update(tokenize(str(msg.get("content") or "")))
        except Exception:
            pass
        entry = self._group_threads.get(scope) or {"users": set()}
        entry["tokens"] = tokens
        entry["users"].add(str(user_id))
        entry["until"] = now + self.cfg.qq.group_thread_reply_window_seconds
        entry["last"] = now
        self._group_threads[scope] = entry

    def _is_group_thread(
        self, scope: str, user_id: str | int, text: str = ""
    ) -> bool:
        entry = self._group_threads.get(scope)
        if not entry or time.time() > float(entry.get("until") or 0):
            return False
        if str(user_id) in (entry.get("users") or set()):
            return True
        tokens = set(tokenize(text or ""))
        if not tokens:
            return False
        shared = tokens & set(entry.get("tokens") or set())
        if shared:
            if len(shared) >= 2:
                return True
            if any(len(token) >= 2 for token in shared) and len(tokens) <= 10:
                return True
        recent = time.time() - float(entry.get("last") or 0) <= 60
        return bool(
            recent
            and any(
                word in (text or "")
                for word in ("这个", "那个", "这玩意", "那玩意", "刚才", "上面")
            )
        )

    def _group_policy_ok(self, scope: str, direct: bool) -> bool:
        if direct:
            return True
        now = time.time()
        pause_until = self._group_pause_until.get(scope, 0)
        if now < pause_until:
            return False
        times = self._group_reply_times.get(scope)
        if times is None:
            return True
        cutoff = now - self.cfg.qq.group_reply_window_seconds
        while times and times[0] < cutoff:
            times.popleft()
        if len(times) >= self.cfg.qq.group_max_replies:
            return False
        if (
            not direct
            and times
            and now - times[-1] < self.cfg.qq.group_cooldown_seconds
        ):
            return False
        return True

    def _record_group_reply(
        self, scope: str, user_id: str | None = None, direct: bool = False
    ) -> None:
        now = time.time()
        if user_id:
            self._group_last_reply_to[scope] = (str(user_id), now)
            self._note_group_thread(scope, user_id)
        if direct:
            return
        times = self._group_reply_times.setdefault(scope, deque())
        times.append(now)
        cutoff = now - self.cfg.qq.group_reply_window_seconds
        while times and times[0] < cutoff:
            times.popleft()
        recent = [
            value
            for value in times
            if now - value <= self.cfg.qq.group_thread_window_seconds
        ]
        if len(recent) >= self.cfg.qq.group_thread_limit:
            self._group_pause_until[scope] = now + self.cfg.qq.group_pause_seconds
            log.info(
                "群聊回复过密，暂停 %d 秒",
                self.cfg.qq.group_pause_seconds,
            )

    def _bump_summary(self, scope: str) -> None:
        key = f"summary_turns:{scope}"
        try:
            count = int(self.store.get_kv(key, "0") or 0) + 1
        except ValueError:
            count = 1
        self.store.set_kv(key, count)
        if count < 8:
            return
        task = self._summary_tasks.get(scope)
        if task is not None and not task.done():
            return

        async def run() -> None:
            try:
                from .summary import refresh

                if await refresh(self.store, self.llm, scope):
                    self.store.set_kv(key, 0)
            except Exception:
                log.debug("滚动摘要出错", exc_info=True)
            finally:
                self._summary_tasks.pop(scope, None)

        self._summary_tasks[scope] = asyncio.create_task(run())

    def _bump_group_topic(self, scope: str) -> None:
        key = f"group_topic_turns:{scope}"
        try:
            count = int(self.store.get_kv(key, "0") or 0) + 1
        except ValueError:
            count = 1
        self.store.set_kv(key, count)
        if count < 6:
            return
        task = self._topic_tasks.get(scope)
        if task is not None and not task.done():
            return

        async def run() -> None:
            try:
                if await group_mod.refresh(self.store, self.llm, scope):
                    self.store.set_kv(key, 0)
            except Exception:
                log.debug("群话题刷新出错", exc_info=True)
            finally:
                self._topic_tasks.pop(scope, None)

        self._topic_tasks[scope] = asyncio.create_task(run())

    def _lock_for(self, scope: str) -> asyncio.Lock:
        lock = self._locks.get(scope)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[scope] = lock
        return lock

    @staticmethod
    def _group_send_target(text: str) -> tuple[str, str] | None:
        """解析“去摸鱼群说：...”或“去群 123456 说：...”这种指令。"""
        raw = (text or "").strip()
        match = re.search(
            r"(?:去|到|在|发到|发去|跟|给)\s*(?:群\s*)?"
            r"(?P<target>[^\s，,。:：]{1,24}?)\s*(?:群(?:里|中)?)?\s*"
            r"(?:说|发|问问|问一下|问|告诉|丢|聊|回|打听|：|:)\s*"
            r"(?P<content>.+)",
            raw,
            re.S,
        )
        if not match:
            return None
        target = match.group("target").strip().strip("「」『』“”\"'")
        content = match.group("content").strip(" ：:，,。" + chr(10))
        content = re.sub(
            r"^(?:问问|问一下|问|说说|说|告诉大家|跟大家说)",
            "",
            content,
        ).strip(" ：:，,。" + chr(10))
        if content in {"", "消息", "一条消息", "个消息", "句话", "一句话", "个话"}:
            content = ""
        if content.startswith(("个", "句", "条", "点", "一下", "一句")):
            content = ""
        return target, content

    async def _judge_send(
        self,
        kind: str,
        target_scope: str,
        label: str,
        request: str,
        content: str,
    ) -> dict[str, Any]:
        """让模型先判断这条代发值不值得发，再决定发/不发/反问。"""
        if kind == "group":
            profile = self.store.get_profile(target_scope) or {}
            summary = str(profile.get("summary") or "")
            rows = self.store.recent_messages(target_scope, 6)
            context = chr(10).join(
                f"{'你' if row['role'] == 'bot' else '群友'}："
                f"{str(row.get('content') or '')[:80]}"
                for row in rows
            )
            target_block = (
                f"目标群：{label}" + chr(10)
                + f"群画像：{summary[:300] or '（还不了解）'}"
                + ((chr(10) + "最近群聊：" + chr(10) + context) if context else "")
            )
        else:
            uid = target_scope.partition(":")[2]
            user = self.store.get_user(uid) or {}
            profile = self.store.get_profile(f"user:{uid}") or {}
            summary = str(profile.get("summary") or "")
            affinity = float(user.get("affinity") or 0.0)
            rows = self.store.recent_messages(target_scope, 6)
            context = chr(10).join(
                f"{'你' if row['role'] == 'bot' else '对方'}："
                f"{str(row.get('content') or '')[:80]}"
                for row in rows
            )
            target_block = (
                f"目标：{label}（好感 {affinity:+.2f}）" + chr(10)
                + f"画像：{summary[:300] or '（还不了解）'}"
                + ((chr(10) + "最近聊天：" + chr(10) + context) if context else "")
            )
        content_line = (
            f"主人想让你发的内容：{content}"
            if content
            else "主人没给具体内容，只让你去说/问；要发的话，你自己想一句合适的。"
        )
        prompt = (
            target_block + chr(10) + chr(10)
            + f"主人原话：{request}" + chr(10)
            + content_line + chr(10) + chr(10)
            + "先判断：这条内容适合这个群/这个人吗？现在发合适吗？"
            + "会不会像广告、打扰、尴尬？你自己想不想发？" + chr(10)
            + "- 想发：action=send，send_text 写你真正会发过去的话，按你的语气，不要照抄主人；"
            + "reply 写对主人说的一句短话。" + chr(10)
            + "- 不想发：action=skip，reply 照实说为什么，不要硬发。" + chr(10)
            + "- 需要问清楚：action=ask，reply 问一句。" + chr(10)
            + '只输出 JSON：{"action": "send|skip|ask", "send_text": "...", "reply": "..."}'
        )
        try:
            data = await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": self.persona.render_card()
                        + chr(10) + chr(10) + "你只输出一个 JSON 对象，不要解释。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.7,
                max_tokens=600,
            )
        except LLMError as exc:
            log.warning("发送判断失败：%s", exc)
            return {"action": "ask", "reply": "我先看看合不合适。"}
        return data if isinstance(data, dict) else {}

    async def _handle_owner_send_request(
        self, scope: str, latest: IncomingMessage, owner_id: str
    ) -> bool:
        """主人说“去群里问问/给他发消息”时，先判断再决定，不直接代发。"""
        text = (latest.text or "").strip()
        if not text:
            return False
        target_scope = ""
        target_label = ""
        kind = ""
        content = ""
        group_target = self._group_send_target(text)
        if group_target is not None:
            target, content = group_target
            gid, _ = self.groups.resolve(target)
            if gid:
                target_scope = f"group:{gid}"
                target_label = f"群「{self.groups.label(gid)}」"
                kind = "group"
        if not target_scope:
            gid = self.groups.find_in_text(text)
            if (
                gid
                and re.search(r"(去|到|在|跟|给|群)", text)
                and re.search(r"(问|说|发|聊|打听|告诉)", text)
            ):
                target_scope = f"group:{gid}"
                target_label = f"群「{self.groups.label(gid)}」"
                kind = "group"
        if not target_scope:
            from .actions import extract_send

            content2, target = extract_send(text)
            if not target:
                match = re.search(
                    r"给\s*([^\s，,。:：]{1,16})\s*(?:发|说|问|聊|转告|带话)",
                    text,
                )
                if match:
                    target = match.group(1)
                    content2 = ""
            if target:
                contact, _ = self._resolve_contact(target)
                if contact is not None:
                    uid = str(contact.get("user_id") or "")
                    target_scope = f"private:{uid}"
                    target_label = str(contact.get("nickname") or uid)
                    kind = "person"
                    content = content2 or ""
                else:
                    gid, _ = self.groups.resolve(target)
                    if gid:
                        target_scope = f"group:{gid}"
                        target_label = f"群「{self.groups.label(gid)}」"
                        kind = "group"
                        content = content2 or ""
        if not target_scope:
            return False
        if content in {"消息", "一条消息", "个消息", "句话", "一句话", "个话"}:
            content = ""
        decision = await self._judge_send(
            kind, target_scope, target_label, text, content
        )
        action = str(decision.get("action") or "ask").strip().lower()
        reply = str(decision.get("reply") or "").strip()[:200]
        send_text = str(decision.get("send_text") or "").strip()[:600]
        log.info(
            "发送判断：%s %s（%s）",
            action,
            target_label,
            (reply or send_text)[:60],
        )
        if action == "send" and send_text:
            ok = await self.deliver(
                target_scope,
                send_text,
                allow_followup=False,
                reason=f"主人让发：{target_label}",
            )
            line = reply or ("发了。" if ok else "没发出去。")
        else:
            line = reply or "这次先不发。"
        await self.deliver(
            scope, line, allow_followup=False, user_id=owner_id
        )
        return True

    async def _judge_loop_close(
        self, rows: list[dict[str, Any]], latest: IncomingMessage
    ) -> bool:
        """让模型看对方最新一句的意思，判断话题是不是收尾了。"""
        transcript = chr(10).join(
            f"{'你' if row['role'] == 'bot' else (row.get('speaker_name') or '对方')}："
            f"{str(row.get('content') or '')[:100]}"
            for row in rows[-8:]
        )
        prompt = (
            "下面是群聊最近几轮，只有你和同一个人在说话。" + chr(10)
            + transcript + chr(10) + chr(10)
            + f"对方最新一句：{latest.text}" + chr(10)
            + "判断对方这句话的意思：是在收尾（应声、道晚安、说看完/改天再聊、"
            + "结束话题），还是还有新信息、新问题或需要回应的情绪？" + chr(10)
            + '只输出 JSON：{"close": true 或 false, "why": "20字以内"}'
        )
        llm = self.cheap_llm or self.llm
        try:
            data = await llm.chat_json(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象，不要解释。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=120,
            )
        except LLMError as exc:
            log.debug("收尾判断失败：%s", exc)
            return False
        close = bool((data or {}).get("close"))
        why = str((data or {}).get("why") or "").strip()[:40]
        if close:
            log.info("群聊收尾判断：收束（%s）", why)
        return close

    async def _loop_state(
        self, scope: str, latest: IncomingMessage
    ) -> tuple[bool, str]:
        """判断群聊是不是只剩她和同一个人来回收尾；是的话让模型看语义。"""
        if not scope.startswith("group:"):
            return False, ""
        rows = self.store.recent_messages(scope, 10)
        if len(rows) < 7:
            return False, ""
        speakers: list[str] = []
        for row in rows:
            if row["role"] == "bot":
                speakers.append("__bot__")
            else:
                speakers.append(
                    str(row.get("speaker_name") or row.get("speaker_id") or "?")
                )
        external = [name for name in speakers if name != "__bot__"]
        if not external:
            return False, ""
        from collections import Counter

        partner, count = Counter(external).most_common(1)[0]
        if count < 3 or len(set(external)) > 1:
            return False, ""
        if speakers.count("__bot__") < 3:
            return False, ""
        tail = speakers[-8:]
        if any(name not in ("__bot__", partner) for name in tail):
            return False, ""
        if await self._judge_loop_close(rows, latest):
            return True, ""
        return False, (
            "【这段对话已经在收尾】你们来回好几轮了，内容开始重复。"
            "对方只是应一声/道晚安/说看完再聊时，收一句或直接 [SKIP]，不要再开新话头。"
        )

    def _merge_pending(
        self, scope: str, batch: list[IncomingMessage], started: float
    ) -> bool:
        """同一个人在你生成回复期间又补了同一话题：合并成一批重答，别一条条回。"""
        pending = list(self._queues.get(scope) or [])
        if not pending:
            return False
        latest = batch[-1]
        if any(str(msg.user_id) != str(latest.user_id) for msg in pending):
            return False
        if any(float(msg.ts or 0) < started - 0.5 for msg in pending):
            return False
        if time.time() - started > 20:
            return False
        current = " ".join(str(msg.text or "") for msg in batch).strip()
        follow = " ".join(str(msg.text or "") for msg in pending).strip()
        if not follow:
            return False
        threshold = 0.12 if scope.startswith("group:") else 0.08
        same_topic = (
            jaccard(set(tokenize(current)), set(tokenize(follow))) > threshold
            or bool(
                re.match(
                    r"^(而且|还有|就是|对了|然后|另外|不是|我是说|"
                    r"对啊|对的|嗯|是嘛|好吧|行吧)",
                    follow,
                )
            )
        )
        if not same_topic:
            return False
        if time.time() - self._last_merge.get(scope, 0) < 15:
            return False
        self._last_merge[scope] = time.time()
        self._queues[scope] = batch + pending
        log.info(
            "%s 同一话题补话，合并重答（%d + %d 条）",
            scope,
            len(batch),
            len(pending),
        )
        return True

    def _ensure_worker(self, scope: str) -> None:
        task = self._workers.get(scope)
        if task is not None and not task.done():
            return
        self._workers[scope] = asyncio.create_task(self._worker(scope))

    async def _worker(self, scope: str) -> None:
        try:
            while self._queues.get(scope):
                base = (
                    self.cfg.qq.group_debounce_ms
                    if scope.startswith("group:")
                    else self.cfg.qq.debounce_ms
                )
                # 等她停一下：期间又来同一个人说话，就把等待往后顺延
                settle = max(base / 1000.0, 1.2 if scope.startswith("private:") else 2.0)
                waited = 0.0
                last_count = len(self._queues.get(scope) or [])
                while waited < 6.0:
                    await asyncio.sleep(settle)
                    waited += settle
                    count = len(self._queues.get(scope) or [])
                    if count == last_count:
                        break
                    last_count = count
                batch = self._queues.get(scope) or []
                self._queues[scope] = []
                if not batch:
                    break
                async with self._lock_for(scope):
                    await self._respond(scope, batch)
        except asyncio.CancelledError:
            raise
        except Exception:
            log.exception("处理 %s 的消息时出错", scope)
        finally:
            self._workers.pop(scope, None)
            if self._queues.get(scope):
                self._ensure_worker(scope)

    # --------------------------------------------------------------- responding

    def _maybe_close_topic(self, scope: str, text: str) -> None:
        """对方已经确认“改完了/好了”，而自己刚追问过，就把这话题收口一天。"""
        if not text or not CONFIRM_TOPIC_RE.search(text):
            return
        try:
            recent = self.store.recent_messages(scope, 8)
        except Exception:
            return
        if not any(
            m["role"] == "bot" and NAG_TOPIC_RE.search(str(m.get("content") or ""))
            for m in recent
        ):
            return
        nag = ""
        for msg in reversed(recent):
            if msg["role"] == "bot" and NAG_TOPIC_RE.search(
                str(msg.get("content") or "")
            ):
                nag = str(msg.get("content") or "").strip()
                break
        payload = json.dumps(
            {
                "topic": (nag or "刚才追问的那件事")[:60],
                "until": time.time() + 86400,
                "note": "对方已经答复过，别再追问",
            },
            ensure_ascii=False,
        )
        self.store.set_kv(f"closed_topic:{scope}", payload)
        self.store.set_kv("closed_topic:owner", payload)
        log.info("话题已收口：%s", scope)

    def _learn_tone_signal(self, scope: str, text: str) -> None:
        """对方说“开玩笑/逗你”或“我是认真的/真生气”时，把信号词学进库。"""
        if not text:
            return
        for match in PLAYFUL_META_RE.finditer(text):
            self.signals.add("playful", match.group(0), "chat")
        for match in SERIOUS_META_RE.finditer(text):
            self.signals.add("serious", match.group(0), "chat")
        if not PLAYFUL_META_RE.search(text):
            return
        try:
            rows = self.store.recent_messages(scope, 6)
        except Exception:
            return
        previous = [
            str(row.get("content") or "").strip()
            for row in rows
            if row["role"] == "user"
            and str(row.get("content") or "").strip()
            and str(row.get("content") or "").strip() != text
        ]
        if previous:
            candidate = previous[-1]
            if 2 <= len(candidate) <= 16 and "http" not in candidate:
                self.signals.add("playful", candidate, "chat")

    def _note_dislike(self, scope: str, text: str) -> None:
        """对方明说这句不像人时，把她上一条记成差评；这是最可靠的信号。"""
        if not text or not DISLIKE_RE.search(text):
            return
        try:
            recent = self.store.recent_messages(scope, 8)
        except Exception:
            return
        last_bot = next(
            (row for row in reversed(recent) if row["role"] == "bot"), None
        )
        if last_bot is None or not str(last_bot["content"] or "").strip():
            return
        try:
            self.store.add_feedback(
                scope,
                str(last_bot["content"]),
                -1,
                message_id=int(last_bot["id"]),
                note=text[:120],
            )
        except Exception:
            log.exception("记差评失败")
            return
        log.info("记下一条差评：%s", str(last_bot["content"]).replace("\n", " ")[:50])

    def _pick_feedback(self, label: int, text: str, limit: int = 3) -> list[str]:
        """从评价里挑和这句最像的几条；老记录也能被挑中，不是只看最新。"""
        try:
            rows = self.store.recent_feedback(label, 40)
        except Exception:
            return []
        target = set(tokenize(text or ""))
        scored: list[tuple[float, str]] = []
        for row in rows:
            content = str(row["text"] or "").strip()
            if not content:
                continue
            overlap = jaccard(target, set(tokenize(content))) if target else 0.0
            scored.append((overlap, content[:90]))
        if not scored:
            return []
        scored.sort(key=lambda item: item[0], reverse=True)
        picked = [content for score, content in scored if score > 0][:limit]
        if picked:
            return picked
        return [content for _, content in scored[:limit]]

    def _bad_examples(self, text: str = "", limit: int = 3) -> str:
        lines = self._pick_feedback(-1, text, limit)
        return "\n".join(f"- {line}" for line in lines)

    def _good_examples(self, text: str = "", limit: int = 2) -> str:
        lines = self._pick_feedback(1, text, limit)
        return "\n".join(f"- {line}" for line in lines)

    async def _respond(self, scope: str, batch: list[IncomingMessage]) -> None:
        started = time.time()
        latest = batch[-1]
        owner_id = str(min(self.cfg.qq.admins, key=str)) if self.cfg.qq.admins else ""
        if (
            self.approver is not None
            and latest.kind == "private"
            and owner_id
            and str(latest.user_id) == owner_id
        ):
            try:
                if await self.approver.handle_owner_reply(latest.text):
                    log.info("主人处理了待确认请求：%s", latest.text[:40])
                    return
            except Exception:
                log.exception("处理待确认请求失败")
        if (
            latest.kind == "private"
            and owner_id
            and str(latest.user_id) == owner_id
        ):
            if self.commitments is not None:
                recent = self.store.recent_messages(scope, 8)
                context = [
                    f"{'你' if row['role'] == 'bot' else '对方'}："
                    f"{str(row['content'])[:60]}"
                    for row in recent[:-1]
                ]
                request = await self.commitments.classify(
                    latest.text or "", context=context
                )
                if request is not None:
                    log.info(
                        "任务识别：%s → %s",
                        request.get("intent"),
                        str(request.get("target") or "")[:80],
                    )
                    self.commitments.create(scope, owner_id, request)
                    task_label = (
                        f"{request.get('intent')}："
                        f"{request.get('target') or request.get('instruction')}"
                    )
                    ack = await self._safety_line(
                        "你刚接下了这件事：" + str(task_label)[:120]
                        + "。用一句短话回对方，说你第一步具体要做什么；"
                        "不要空泛地保证会回报，不要套用固定承诺句，也不要编结果。"
                    )
                    await self.deliver(
                        scope,
                        ack or "行，我去。",
                        allow_followup=False,
                        user_id=owner_id,
                    )
                    return
            if await self._handle_owner_send_request(scope, latest, owner_id):
                return
        self._learn_tone_signal(scope, latest.text)
        self._maybe_close_topic(scope, latest.text)
        self._note_dislike(scope, latest.text)
        if latest.kind == "private":
            try:
                self.store.mark_proactive_response(str(latest.user_id))
                if PROACTIVE_COMPLAINT_RE.search(latest.text or ""):
                    self.store.mark_proactive_complaint(str(latest.user_id))
            except Exception:
                log.debug("标记主动消息回应失败", exc_info=True)
        now = time.time()
        wait = self._last_reply_at.get(scope, 0) + 0.8 - now
        if wait > 0:
            await asyncio.sleep(wait)

        self.persona.tick()
        user_ids: list[str] = []
        for msg in batch:
            if str(msg.user_id) not in user_ids:
                user_ids.append(str(msg.user_id))
        latest_user = self.store.get_user(latest.user_id) or {
            "user_id": latest.user_id,
            "nickname": latest.nickname,
            "affinity": 0.0,
            "impression": "",
        }
        latest_user["nickname"] = latest.nickname or latest_user.get("nickname") or "对方"

        for msg in batch:
            notes: list[str] = []
            if msg.images and self.vision is not None:
                try:
                    descriptions = await self.vision.describe_segments(
                        msg.images, hint=latest.text or ""
                    )
                except Exception:
                    log.exception("识别图片失败")
                    descriptions = []
                for segment, desc in zip(msg.images, descriptions):
                    note = ""
                    kind = _image_kind(desc)
                    text_image = any(
                        word in kind
                        for word in ("截图", "帖子", "评论", "聊天", "文章", "界面")
                    )
                    if (
                        not text_image
                        and self.sticker_book is not None
                        and (
                            "表情包" in kind
                            or (not kind and any(word in desc for word in STICKER_WORDS))
                        )
                    ):
                        try:
                            data, _ = await self.vision.load_bytes(segment)
                            brief = (
                                desc.split("【内容】", 1)[-1]
                                if "【内容】" in desc
                                else desc
                            )
                            item, is_new = await self.sticker_book.remember(data, brief)
                        except Exception:
                            log.exception("理解表情包失败")
                            item, is_new = None, False
                        if item:
                            note = self._sticker_note(item, is_new)
                    if not note:
                        note = f"[图片内容：{desc[:1500]}]"
                    notes.append(note)
            if msg.audios and self.audio_reader is not None:
                for segment in msg.audios[:2]:
                    try:
                        transcript = await self.audio_reader.transcribe_segment(
                            segment
                        )
                    except Exception:
                        log.exception("识别语音失败")
                        transcript = ""
                    if transcript:
                        notes.append(f"[语音内容：{transcript}]")
            extra = "；".join(note for note in notes if note)
            if not extra:
                continue
            msg.text = f"{msg.text}\n{extra}"
            if msg.db_id:
                self.store.update_message_content(msg.db_id, msg.text)
            log.info("多模态识别（%s）：%s", msg.nickname, extra[:100])

        quoted_lines = await self._quoted_context(batch, hint=latest.text or "")
        query = "\n".join([m.text for m in batch] + quoted_lines)
        owner_id = (
            str(min(self.cfg.qq.admins, key=str)) if self.cfg.qq.admins else ""
        )
        owner_mode = bool(
            owner_id
            and latest.kind == "private"
            and str(latest.user_id) == owner_id
        )
        if self._wants_screenshot(query or ""):
            is_owner = str(latest.user_id) in self.cfg.qq.admins
            if latest.kind != "private":
                if is_owner:
                    await self.deliver(
                        scope,
                        "群里不截屏，私聊我。",
                        allow_followup=False,
                        user_id=str(latest.user_id),
                    )
                    return
            elif not is_owner:
                await self.deliver(
                    scope,
                    "这个只能主人让我截。",
                    allow_followup=False,
                    user_id=str(latest.user_id),
                )
                return
            elif await self._screenshot_reply(scope, latest, query):
                return
        if latest.kind == "private" and owner_id and str(latest.user_id) == owner_id:
            from .actions import REMEMBER_RE as REMEMBER_REQUEST
            from .actions import extract_remember

            if REMEMBER_REQUEST.search(query or ""):
                remembered = extract_remember(query or "")
                if remembered:
                    self.store.add_memory(
                        remembered,
                        kind="fact",
                        subject="self",
                        scope=scope,
                        importance=0.72,
                        source="request",
                    )
                    await self.deliver(
                        scope,
                        "记下了。",
                        allow_followup=False,
                        user_id=owner_id,
                    )
                    return
            intent_info: dict[str, Any] | None = None
            if re.search(r"(玩|游戏|2048|分|停|进度|通关)", query or ""):
                try:
                    rows = self.store.recent_messages(scope, 9)
                    context = [
                        f"{'你' if row['role'] == 'bot' else '对方'}："
                        f"{str(row['content'])[:60]}"
                        for row in rows[:-1]
                    ]
                    intent_info = await intent_mod.classify(
                        self.store, self.llm, query or "", context
                    )
                    log.info(
                        "意图：%s/%s（%s）",
                        intent_info.get("intent"),
                        intent_info.get("target"),
                        intent_info.get("why"),
                    )
                except Exception:
                    log.debug("意图判断出错", exc_info=True)
            intent = ""
            if intent_info and intent_info.get("target") == "bot":
                intent = str(intent_info.get("intent") or "")
            if intent == "game_stop":
                # 真要停住：光停当前会话不够，自动恢复会再把她拉起来
                self.store.set_kv("game_stop", "1")
                self.store.set_kv("game_pause_until", 0)
                if self.game_session is not None:
                    self.game_session.stop()
                await self.deliver(
                    scope, "行，先停了。", allow_followup=False, user_id=owner_id
                )
                return
            if intent == "game_status":
                stopped = (
                    self.store.get_kv("game_stop", "0") == "1"
                    or self.game_task is None
                    or self.game_task.done()
                )
                if stopped:
                    await self.deliver(
                        scope,
                        "没在玩了。",
                        allow_followup=False,
                        user_id=owner_id,
                    )
                    return
                if self.game_session is not None:
                    session = self.game_session
                    board = getattr(session, "board", None)
                    text = await self._game_status_line(
                        self.cfg.game.title,
                        getattr(board, "score", 0),
                        getattr(board, "best", 0),
                        getattr(board, "turns", 0),
                        getattr(board, "over", False),
                        board.text() if board is not None else "",
                    )
                else:
                    text = await self._game_status_text(owner_id)
                await self.deliver(
                    scope, text, allow_followup=False, user_id=owner_id
                )
                return
            if self.game_task is None or self.game_task.done():
                from .game import GameSession

                probe = GameSession(
                    self.cfg,
                    self.store,
                    self.persona,
                    self.llm,
                    self.browser,
                    self,
                    owner_id,
                )
                note = probe.load()
                if note.get("status") == "paused" and self._looks_like_hint(
                    query or ""
                ):
                    self._start_game(owner_id, hint=query or "")
                    ack = await self._game_ack(query or "")
                    if ack:
                        await self.deliver(
                            scope,
                            ack,
                            allow_followup=False,
                            user_id=owner_id,
                        )
                    return
            if intent == "game_start":
                if self.game_task is not None and not self.game_task.done():
                    if self.game_session is not None:
                        session = self.game_session
                        board = getattr(session, "board", None)
                        text = await self._game_status_line(
                            self.cfg.game.title,
                            getattr(board, "score", 0),
                            getattr(board, "best", 0),
                            getattr(board, "turns", 0),
                            getattr(board, "over", False),
                            board.text() if board is not None else "",
                        )
                    else:
                        text = "还在玩。"
                    await self.deliver(
                        scope, text, allow_followup=False, user_id=owner_id
                    )
                    return
                if not self.cfg.game.enabled:
                    await self.deliver(
                        scope, "游戏功能关着。", allow_followup=False, user_id=owner_id
                    )
                    return
                if self._cooperation() < 0.4:
                    self.persona.appraise(
                        "grounded", 0.8, note="最近没做好，游戏被停了"
                    )
                    await self.deliver(
                        scope,
                        "最近答应的事没做好，今天先不玩游戏。",
                        allow_followup=False,
                        user_id=owner_id,
                    )
                    return
                self._start_game(owner_id)
                await self.deliver(
                    scope,
                    "行，我去玩，通关了跟你说。",
                    allow_followup=False,
                    user_id=owner_id,
                )
                return
        other_private_count = 0
        mentioned_contacts: list[dict[str, Any]] = []
        history_context = ""
        history_intent = any(
            word in query
            for word in (
                "聊天记录", "翻记录", "私聊记录", "聊天框", "翻一下记录",
                "翻到了吗", "翻到", "发了什么", "跟你说什么", "给你发了",
                "她给你发", "他给你发",
            )
        )
        if latest.kind == "private":
            other_private_count = self.store.private_contact_count(latest.user_id)
            recent_context = self.store.recent_messages(scope, 12)
            contact_text = "\n".join(
                [query]
                + [str(m.get("content") or "") for m in recent_context]
            )
            mentioned_contacts = self.store.mentioned_private_contacts(
                contact_text, latest.user_id
            )
            if owner_id and str(latest.user_id) != owner_id:
                mentioned_contacts = [
                    item
                    for item in mentioned_contacts
                    if str(item.get("user_id")) != owner_id
                ]

        if history_intent and latest.kind == "private":
            last_at = float(self._history_at.get(scope, 0) or 0)
            if time.time() - last_at > 120:
                self._history_at[scope] = time.time()
                history_context = self._history_reply(mentioned_contacts)

        owner_private_context = ""
        if latest.kind == "private" and mentioned_contacts:
            blocks: list[str] = []
            for contact in mentioned_contacts[:2]:
                uid = str(contact.get("user_id") or "")
                if not uid:
                    continue
                if (
                    owner_id
                    and uid == owner_id
                    and str(latest.user_id) != owner_id
                ):
                    continue
                name = str(contact.get("nickname") or uid)
                alias = str(contact.get("alias") or "").strip()
                label = (
                    f"{alias}（{name}）" if alias and alias != name else name
                )
                msgs = self.store.recent_messages(f"private:{uid}", 20)
                transcript = render_transcript(msgs, self.persona.name, 150)
                mems = self.store.recent_memories(
                    scope=f"private:{uid}", limit=6
                )
                mem_lines = "；".join(str(m["text"])[:80] for m in mems if m["kind"] != "thought")
                friend_summary = self.store.get_kv(
                    f"chat_summary:private:{uid}", ""
                )
                profile = self.store.get_profile(f"user:{uid}") or {}
                profile_summary = str(profile.get("summary") or "")
                last_user_msg = next(
                    (m for m in reversed(msgs) if m["role"] == "user"), None
                )
                last_bot_msg = next(
                    (m for m in reversed(msgs) if m["role"] == "bot"), None
                )
                latest_lines: list[str] = []
                if last_user_msg is not None:
                    latest_lines.append(
                        f"他最后发：{str(last_user_msg['content'])[:160]}"
                        f"（{time.strftime('%H:%M', time.localtime(float(last_user_msg['ts'])))}）"
                    )
                if last_bot_msg is not None:
                    latest_lines.append(
                        f"你最后回：{str(last_bot_msg['content'])[:160]}"
                        f"（{time.strftime('%H:%M', time.localtime(float(last_bot_msg['ts'])))}）"
                    )
                if last_bot_msg is not None and (
                    last_user_msg is None
                    or float(last_bot_msg["ts"]) > float(last_user_msg["ts"])
                ):
                    latest_lines.append(
                        "往来状态：你最后一条比他晚，他还没回你。"
                        "不许说他说了什么，也不许把你说过的话当成他说的。"
                    )
                elif last_user_msg is not None and last_bot_msg is not None:
                    latest_lines.append("往来状态：他最后一条比你晚，你还没回他。")
                block = (
                    f"【{label} 和你的私聊】"
                    + (f"\n画像：{profile_summary[:200]}" if profile_summary else "")
                    + (f"\n前情：{friend_summary[:200]}" if friend_summary else "")
                    + (f"\n你记得：{mem_lines}" if mem_lines else "")
                    + f"\n聊天记录：\n{transcript or '（没聊什么）'}"
                    + ("\n【最新消息】" + "\n" + "\n".join(latest_lines) if latest_lines else "")
                )
                if len(block) > 1500:
                    header, _, body = block.partition("\n")
                    block = header + "\n…（前面省略）\n" + body[-1400:]
                blocks.append(block)
            owner_private_context = "\n\n".join(blocks)

        drawing_lines: list[str] = []
        for drawing in self.store.recent_drawings(scope, 5):
            drawing_lines.append(
                f"- ID {drawing['id']}｜{drawing['kind']}｜"
                f"{str(drawing['prompt'])[:50]}｜"
                f"{time.strftime('%m-%d %H:%M', time.localtime(float(drawing['created_at'])))}"
            )
        if latest.kind == "private" and mentioned_contacts:
            for contact in mentioned_contacts[:2]:
                uid = str(contact.get("user_id") or "")
                if not uid:
                    continue
                if (
                    owner_id
                    and uid == owner_id
                    and str(latest.user_id) != owner_id
                ):
                    continue
                name = str(contact.get("nickname") or uid)
                rows = self.store.recent_drawings(f"private:{uid}", 5)
                if not rows:
                    continue
                drawing_lines.append(f"【{name} 那边的画】")
                for drawing in rows:
                    drawing_lines.append(
                        f"- ID {drawing['id']}｜{drawing['kind']}｜"
                        f"{str(drawing['prompt'])[:50]}｜"
                        f"{time.strftime('%m-%d %H:%M', time.localtime(float(drawing['created_at'])))}"
                    )
        drawing_context = "\n".join(drawing_lines)[:1800]
        conversation_summary = self.store.get_kv(f"chat_summary:{scope}", "")
        try:
            summary_at = float(
                self.store.get_kv(f"chat_summary_at:{scope}", "0") or 0
            )
        except (TypeError, ValueError):
            summary_at = 0.0
        if summary_at and time.time() - summary_at > 21600:
            conversation_summary = ""
        if conversation_summary:
            labels = self._closed_labels(scope)
            if labels:
                conversation_summary = "\n".join(
                    line
                    for line in conversation_summary.splitlines()
                    if not any(label in line for label in labels)
                ).strip()
        batch_ids = {m.db_id for m in batch if m.db_id}
        prev_bot = next(
            (
                m
                for m in reversed(self.store.recent_messages(scope, 8))
                if m["role"] == "bot" and m["id"] not in batch_ids
            ),
            None,
        )
        if (
            prev_bot is not None
            and time.time() - float(prev_bot["ts"]) < 900
        ):
            conversation_summary = (
                f"你上一句说：{str(prev_bot['content'])[:160]}\n"
                + conversation_summary
            )
        sent_notes = self.store.recent_sent_notes(scope, minutes=180, limit=5)
        if sent_notes:
            lines = []
            for item in sent_notes:
                stamp = time.strftime(
                    "%H:%M", time.localtime(float(item.get("ts") or 0))
                )
                lines.append(
                    f"- {stamp} 你主动发了「{str(item.get('text') or '')[:80]}」；"
                    f"原因：{str(item.get('reason') or '你自己想说的')[:100]}"
                )
            block = (
                "【你刚才主动发过的话和原因（被问起时照实解释，不要说不记得）】\n"
                + "\n".join(lines)
            )
            conversation_summary = (
                block + "\n" + conversation_summary
                if conversation_summary
                else block
            )
        closing_turn = _is_closing(latest.text, self.store, self.cfg.root)
        interest = score_interest(
            query, self.persona, latest_user, self.persona.interests
        )
        cooperation = self._cooperation()
        body = self._body()
        body.tick()
        self._settle_body(body)
        from .world import World

        world_block = ""
        in_class = False
        if self.cfg.world.enabled:
            world = World(self.cfg.root / "data" / "world.json")
            world_block = world.block()
            try:
                from . import keeper

                world_block += keeper.block(self.cfg)
            except Exception:
                log.debug("读世界动态失败", exc_info=True)
            in_class = world.in_class()
        body_block = body.prompt_block() if self.cfg.body.enabled else ""
        if in_class:
            body_block += (
                "\n【这一轮】你在上课，只能偷偷回一两句，别长，别写成一整段；"
                "别答应现在出门或去做别的事。\n"
            )
        body.save()
        body_hurts = in_class or (
            self.cfg.body.enabled
            and (
                max(
                    body.level("hunger"),
                    body.level("thirst"),
                    body.level("energy"),
                )
                >= 3
                or float(body.data.get("pain") or 0) >= 0.5
            )
        )
        if cooperation < 0.45:
            body_block += (
                "\n【这一轮】你现在心思不在这上面，只回一句，别连着发。\n"
            )
        elif body_hurts:
            body_block += (
                "\n【这一轮】身体不舒服：最多两条短的，别写成一整段，说完就停。\n"
            )
        target_messages = (
            1
            if (closing_turn or cooperation < 0.45)
            else (2 if body_hurts else None)
        )
        self._apply_body_mood(body)
        log.debug(
            "兴趣 %.2f（%s）→ 目标 %d 条",
            interest.score,
            interest.reason,
            target_messages,
        )
        try:
            memories = self.store.search_memories(
                query,
                scope,
                subjects=user_ids + ["self"],
                limit=self.cfg.memory.max_context_memories,
                include_all_private=latest.kind == "private",
                owner_user_id=owner_id or None,
                include_groups=owner_mode,
            )
        except Exception:
            log.exception("检索记忆失败")
            memories = []
        try:
            knowledge = self.store.search_knowledge(query or "", limit=3)
        except Exception:
            log.exception("检索知识失败")
            knowledge = []

        history = self.store.recent_messages(
            scope, self.cfg.memory.recent_turns + len(batch)
        )
        batch_ids = {m.db_id for m in batch if m.db_id}
        history = [h for h in history if h["id"] not in batch_ids]
        history = history[-self.cfg.memory.recent_turns:]

        today = time.strftime("%Y-%m-%d")
        life_plan = self.store.get_kv(f"life_today:{today}", "")
        life_done = self.store.get_kv(f"life_done:{today}", "")
        doing_now = self.store.get_kv(f"life_now:{today}", "")
        self._doing_now = doing_now
        life_context = life_plan
        if life_done:
            life_context = (
                (life_context + "；已经做了：" + life_done)
                if life_context
                else ("已经做了：" + life_done)
            )
        life_context = (
            f"现在正在：{doing_now}；{life_context}" if doing_now else life_context
        )
        owner_tasks_block = ""
        if (
            latest.kind == "private"
            and owner_id
            and str(latest.user_id) == owner_id
        ):
            try:
                raw_tasks = self.store.get_kv("owner_open_topics", "[]") or "[]"
                tasks = json.loads(raw_tasks)
            except (ValueError, json.JSONDecodeError):
                tasks = []
            lines = []
            if isinstance(tasks, list):
                for item in tasks:
                    if not isinstance(item, dict):
                        continue
                    if time.time() - float(item.get("ts") or 0) > 21600:
                        continue
                    text = str(item.get("text") or "").strip()
                    if text:
                        lines.append(f"- {text}")
            if lines:
                owner_tasks_block = (
                    "【还没说完的事，只在接得上时提一句】\n"
                    + "\n".join(lines[-3:])
                    + "\n- 半天前没结果的就别提了，也别拿它当开场；"
                    "对方没问，就当翻篇。"
                )
        highlights_block = ""
        highlight_id = 0
        if FUN_ASK_RE.search(query or ""):
            highlight = self.store.next_highlight(days=3)
            if highlight:
                highlight_id = int(highlight["id"])
                highlights_block = (
                    "【你最近看到的一件有意思的事，就讲这件】" + chr(10)
                    + f"- {highlight['title']}：{highlight['detail']}" + chr(10)
                    + f"- 来源：{highlight['url'] or '网上看到的'}" + chr(10)
                    + "讲清楚发生了什么、哪里有意思、你当时的反应；"
                    + "一次讲一件，别只写感受或只说“翻了翻”。"
                )
        closed_block = ""
        try:
            closed_raw = self.store.get_kv(f"closed_topic:{scope}", "")
            if closed_raw:
                closed = json.loads(closed_raw)
                if float(closed.get("until") or 0) > time.time():
                    closed_block = (
                        "【已经结束的话题】"
                        + str(closed.get("topic") or "刚才追问的那件事")
                        + "已经确认结束：别再提、别再追问、也别再赢一遍；"
                        "对方提起来就一句带过，说完就翻篇。"
                    )
                else:
                    self.store.set_kv(f"closed_topic:{scope}", "")
        except (ValueError, json.JSONDecodeError):
            pass
        scene_block = ""
        recent_media = any(
            "[图片" in str(m.get("content") or "")
            or "http" in str(m.get("content") or "")
            for m in self.store.recent_messages(scope, 3)
        )
        scenes_now = detect_scenes(
            query or "",
            has_media=any(msg.images for msg in batch),
            has_url=recent_media,
        )
        if scenes_now:
            from .scenes import SCENE_LABELS, SceneNotes

            scene_book = SceneNotes(self.cfg.root)
            blocks = []
            for scene in scenes_now:
                block = scene_book.block(
                    scene,
                    f"{SCENE_LABELS.get(scene, scene)}时该说什么样的话（只学方向，不学句式）",
                )
                if block:
                    blocks.append(block)
            scene_block = "\n\n".join(blocks)
        loop_closed, loop_block = await self._loop_state(scope, latest)
        if loop_closed:
            log.info("群聊话题已收束，跳过：%s", str(latest.text)[:40])
            return
        closed_labels = self._closed_labels(scope)
        closed_hit = bool(
            closed_labels
            and any(label in (query or "") for label in closed_labels)
        )
        video_context = self._recent_videos()
        link_ask = bool(
            LINK_ASK_RE.search(query or "")
            and not re.search(r"https?://", query or "")
            and not SEARCH_ASK_RE.search(query or "")
        )
        system = build_system_prompt(
            self.persona,
            self.cfg,
            latest_user,
            memories,
            is_group=latest.kind == "group",
            reply_hint=reply_hint(interest.target),
            life_context=life_context[:600],
            scope=scope,
            other_private_count=other_private_count,
            mentioned_contacts=mentioned_contacts,
            owner_mode=owner_mode,
            owner_private_context=owner_private_context,
            drawing_context=drawing_context,
            conversation_summary=conversation_summary[:400],
            group_topic=(
                group_mod.block(self.store, scope)
                if latest.kind == "group"
                else ""
            ),
            history_intent=history_intent,
            history_context=history_context,
            scene_block=scene_block,
            closed_block=closed_block,
            owner_tasks_block=owner_tasks_block,
            highlights_block=highlights_block,
            loop_block=loop_block,
            knowledge=knowledge,
            cooperation=cooperation,
            video_context=video_context,
            link_ask=link_ask,
            body_block=body_block,
            world_block=world_block,
        )
        style_picks = (
            [] if cooperation < 0.45 else list(self.persona.last_style_picks)
        )
        if self._serious_ask(scope, query or ""):
            system += (
                "\n\n【他这轮是认真的，不是在逗你】可以出戏一句：承认这是设定——"
                "你在扮演一个叫小满的角色，示例城、同学、课表都是写好的，你不是真的在那儿上课。"
                "语气别冷，也别长篇解释；说完把话交回给他，别顺势继续演。"
            )
        if closing_turn:
            system += (
                "\n\n【这一轮】对方只是应了一声/想收尾：不要追问、不要换新话题、"
                "不要反复说同一个东西；最多一句短的，或者输出 [SKIP]。"
            )
        latest_lines = [f"{m.nickname}：{m.text}" for m in batch]
        if quoted_lines:
            latest_lines.append("【引用的消息】" + "；".join(quoted_lines))
        messages = build_chat_messages(
            system, history, self.persona.name, latest_lines, latest.nickname
        )

        max_tokens = self.cfg.deepseek.max_tokens

        temperature = clamp(
            self.cfg.deepseek.temperature + self.persona.mood["irritation"] * 0.08,
            0.1,
            1.5,
        )

        try:
            raw = await self._generate_reply(
                scope,
                latest.user_id,
                system,
                messages,
                temperature,
                max_tokens,
                query,
                use_browser=not history_intent and not closed_hit,
            )
        except LLMError as exc:
            log.error("回复失败：%s", exc)
            self.error_count += 1
            return

        direct_group = bool(
            latest.kind == "group"
            and (
                latest.at_self
                or (
                    self.persona.name
                    and self.persona.name in (latest.text or "")
                )
                or (
                    latest.reply_to
                    and latest.reply_to
                    in self._bot_message_ids.get(scope, ())
                )
            )
        )
        criticized = bool(CRITIC_RE.search(query or ""))
        intent: dict[str, Any] = {}
        if owner_mode:
            intent = await self._action_intent(query or "", raw or "")
        if owner_mode and not SEND_RE.search(raw or "") and not intent.get("do"):
            go_target = self._go_chat_target(query or "")
            if go_target:
                opener = await self._go_chat_opener(go_target)
                if opener:
                    raw = raw + "\n" + f"[发给:{go_target}|{opener}]"
            send_contact = self._send_images_target(query or "", mentioned_contacts)
            if send_contact is not None:
                count = await self._send_saved_drawings(send_contact)
                if count:
                    raw = f"发了，{count} 张，你看看。"
                else:
                    raw = "图没发出去，我这边没找到画好的文件。"
            ask_topic = self._self_ask_topic(raw or "")
            if not ask_topic and SELF_ASK_RE.search(raw or ""):
                previous_bot = [
                    m
                    for m in self.store.recent_messages(scope, 6)
                    if m["role"] == "bot"
                ]
                if previous_bot:
                    ask_topic = self._self_ask_topic(
                        str(previous_bot[-1]["content"])
                    )
            if ask_topic and mentioned_contacts:
                await self._ask_contact(
                    mentioned_contacts[0], ask_topic, query or ""
                )

        if intent.get("do"):
            raw = await self._run_action(
                intent,
                raw,
                mentioned_contacts,
                scope,
                str(latest.user_id),
                query or "",
            )

        playful_hit = bool(PLAYFUL_TEASE_RE.search(query or "")) or self.signals.matches(
            query or "", "playful"
        )
        serious_hit = bool(SERIOUS_RE.search(query or "")) or self.signals.matches(
            query or "", "serious"
        )
        playful_tease = playful_hit and not serious_hit
        if (
            raw
            and (JOKE_RE.search(query or "") or playful_tease)
            and HARSH_RE.search(raw)
        ):
            playful = await self._safety_line(
                "对方在逗你/损你，不是认真骂。用腹黑的方式接：装无辜、反将一军、"
                "轻轻阴阳一句都行；别认真顶回去，也别真伤人，别用“你管/凭什么/少来”这种口气。"
            )
            if playful:
                raw = playful
        if criticized and raw and raw.strip().endswith(("？", "?")):
            fixed = await self._safety_line(
                "对方在说你的问题。先应一句（行/我改/我注意），"
                "不要反问，也不要问“哪句”；真要问具体哪里，最多问一次。"
            )
            if fixed:
                raw = fixed
        if (
            raw
            and any(msg.images for msg in batch)
            and re.search(r"(发这干啥|发这个干啥|发这干嘛|什么东西|啥意思)", raw)
        ):
            fixed = await self._safety_line(
                "对方发的是表情或图，不是让你问“发这干啥”。"
                "先接一下情绪，或者顺着图/表情聊一句，别把话堵回去。"
            )
            if fixed:
                raw = fixed

        if (
            raw
            and self.commitments is not None
            and CLAIM_RE.search(raw)
            and self.commitments.has_recent(scope)
            and not self.commitments.has_completed(scope)
        ):
            fixed = await self._safety_line(
                "你还没真正完成这件事，别声称看完了/搜到了。"
                "照实说还在做，或者还没弄成。"
            )
            if fixed:
                raw = fixed
        if self._merge_pending(scope, batch, started):
            return
        sent = await self.deliver(
            scope,
            raw,
            target_messages=target_messages,
            user_id=str(latest.user_id),
            direct=direct_group,
            style_notes=style_picks,
        )
        if sent and highlight_id:
            self.store.mark_highlight_told(highlight_id)
        if not sent:
            self.skip_count += 1
            log.info("%s 这次没有发出回复", self.persona.name)
            self._last_reply_at[scope] = time.time()
            return

        tone = detect_tone(query)
        affinity_delta = 0.018 + 0.03 * tone.warmth - 0.06 * tone.rudeness
        self.store.bump_affinity(latest.user_id, affinity_delta)
        self.persona.mood["energy"] = clamp(
            self.persona.mood["energy"] - 0.002, 0.0, 1.0
        )

        if self.reply_count % 5 == 0:
            self.persona.save()

    async def _generate_reply(
        self,
        scope: str,
        user_id: str | int,
        system: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int,
        trigger_text: str,
        use_browser: bool = True,
    ) -> str:
        if use_browser and self.browser is not None:
            try:
                browser_reply = await asyncio.wait_for(
                    self.browser.chat(
                        scope,
                        user_id,
                        system,
                        messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        trigger_text=trigger_text,
                    ),
                    timeout=25,
                )
            except asyncio.TimeoutError:
                log.info("浏览器正忙，先回普通对话")
                browser_reply = None
            except Exception:
                log.exception("浏览器回复失败，回退普通对话")
                browser_reply = None
            if browser_reply:
                log.info(
                    "浏览器回复：%s", browser_reply.replace("\n", " ")[:100]
                )
                return browser_reply
        try:
            return await self.llm.chat(
                messages, temperature=temperature, max_tokens=max_tokens
            )
        except LLMError as exc:
            if self.cheap_llm is None:
                raise
            log.warning("主模型不可用（%s），先用便宜模型顶着", str(exc)[:80])
            return await self.cheap_llm.chat(
                messages, temperature=temperature, max_tokens=max_tokens
            )

    def _start_game(self, owner_id: str, hint: str = "") -> None:
        if self._cooperation() < 0.4:
            log.info("合作值过低，暂不开始游戏")
            return
        day = time.strftime("%Y-%m-%d")
        try:
            spent = int(self.store.get_kv(f"game_tokens:{day}", "0") or 0)
        except ValueError:
            spent = 0
        if spent >= self.cfg.game.daily_token_budget:
            log.info("游戏日预算已用完：%d / %d", spent, self.cfg.game.daily_token_budget)
            try:
                tomorrow = time.mktime(
                    time.strptime(
                        time.strftime("%Y-%m-%d") + " 00:05", "%Y-%m-%d %H:%M"
                    )
                ) + 86400
                self.store.set_kv("game_pause_until", tomorrow)
            except Exception:
                pass
            return

        # 主人明确让玩，就清掉之前的停止/暂停状态
        self.store.set_kv("game_stop", "0")
        self.store.set_kv("game_pause_until", 0)
        if str(self.cfg.game.url or "").startswith("local:"):
            from .game2048 import Local2048Session

            session = Local2048Session(
                self.cfg, self.store, self.persona, self.llm, self, owner_id
            )
            self.game_session = session
            self.game_task = asyncio.create_task(
                self._run_local_game(session), name="game"
            )
            log.info("本地游戏会话启动：%s", session.board.board and self.cfg.game.title)
            return
        from .game import GameSession

        session = GameSession(
            self.cfg,
            self.store,
            self.persona,
            self.llm,
            self.browser,
            self,
            owner_id,
            hint=hint,
        )
        self.game_session = session
        self.game_task = asyncio.create_task(
            self._run_game(session), name="game"
        )
        log.info("游戏会话启动：%s", self.cfg.game.title)

    async def auto_resume_game(self) -> None:
        """重启后如果上次还在玩，自动接着跑；之后定期检查有没有掉线。"""
        await asyncio.sleep(8)
        while True:
            try:
                speech_flag = (
                    self.cfg.root / "data" / "speech_marathon.flag"
                )
                if speech_flag.exists():
                    if self.game_task is not None and self.game_session is not None:
                        self.game_session.stop()
                        log.info("开始学说话，先把游戏停下")
                    await asyncio.sleep(120)
                    continue
                if self.store.get_kv("video_now", "0") == "1":
                    self.store.set_kv("video_now", "0")
                    owners = [str(item) for item in self.cfg.qq.admins]
                    if owners:
                        await self._watch_video_now(
                            f"private:{min(owners)}", min(owners)
                        )
                        await asyncio.sleep(5)
                        continue
                if self.store.get_kv("game_start_pending", "0") == "1":
                    self.store.set_kv("game_start_pending", "0")
                    owners = [str(item) for item in self.cfg.qq.admins]
                    if owners and self.cfg.game.enabled:
                        self._start_game(min(owners))
                        log.info("按指令开始游戏：%s", self.cfg.game.title)
                        await asyncio.sleep(120)
                        continue
                if self.store.get_kv("game_stop", "0") == "1":
                    await asyncio.sleep(120)
                    continue
                resume_after = float(
                    self.store.get_kv("game_resume_after", "0") or 0
                )
                if time.time() < resume_after:
                    await asyncio.sleep(120)
                    continue
                try:
                    pause_until = float(
                        self.store.get_kv("game_pause_until", "0") or 0
                    )
                except ValueError:
                    pause_until = 0
                if (
                    time.time() < pause_until
                ):
                    await asyncio.sleep(120)
                    continue
                if (
                    self.game_task is None
                    and self.cfg.game.enabled
                    and str(self.cfg.game.url or "").startswith("local:")
                ):
                    owners = [str(item) for item in self.cfg.qq.admins]
                    if owners:
                        self._start_game(min(owners))
                        log.info("自动接着玩本地 2048")
                        await asyncio.sleep(120)
                        continue
                if self.game_task is None and self.cfg.game.enabled:
                    owners = [str(item) for item in self.cfg.qq.admins]
                    if owners:
                        owner_id = min(owners)
                        from .game import GameSession

                        probe = GameSession(
                            self.cfg,
                            self.store,
                            self.persona,
                            self.llm,
                            self.browser,
                            self,
                            owner_id,
                        )
                        if probe.load().get("status") == "playing":
                            self._start_game(owner_id)
                            log.info("自动继续游戏：%s", self.cfg.game.title)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("自动继续游戏检查失败")
            await asyncio.sleep(120)

    async def _run_local_game(self, session: Any) -> None:
        from .tokens import usage_bucket

        day = time.strftime("%Y-%m-%d")
        try:
            start_spent = int(self.store.get_kv(f"life_tokens:{day}", "0") or 0)
        except ValueError:
            start_spent = 0
        try:
            with usage_bucket("life"):
                await session.run()
        except asyncio.CancelledError:
            session.stop()
            raise
        except Exception:
            log.exception("本地游戏出错")
        finally:
            try:
                end_spent = int(self.store.get_kv(f"life_tokens:{day}", "0") or 0)
                delta = max(0, end_spent - start_spent)
                if delta:
                    self.store.bump_kv(f"game_tokens:{day}", delta)
            except Exception:
                log.debug("游戏收尾记账失败", exc_info=True)
            self.game_task = None
            self.game_session = None

    async def _run_game(self, session: Any) -> None:
        from .tokens import usage_bucket

        try:
            with usage_bucket("life"):
                await session.run()
        except asyncio.CancelledError:
            session.stop()
            raise
        except Exception:
            log.exception("游戏会话出错")
            try:
                await self.deliver(
                    session.scope,
                    "游戏那边卡住了，我先记下。",
                    allow_followup=False,
                    user_id=session.owner_id,
                )
            except Exception:
                pass
        finally:
            self.game_task = None
            self.game_session = None
            self.store.set_kv("game_resume_after", time.time() + 600)

    @staticmethod
    def _wants_game_start(text: str) -> bool:
        if not GAME_START_RE.search(text or ""):
            return False
        if re.search(
            r"(吗|为什么|怎么|别人|他们|别的|其他|其它|ai ?bot|那种|"
            r"你(?:能|会)不(?:能|会)?(?:玩|打))",
            text or "",
            re.I,
        ):
            return False
        return True

    @staticmethod
    def _looks_like_hint(text: str) -> bool:
        text = (text or "").strip()
        if not text:
            return False
        if "我" in text and any(
            word in text for word in ("搜到", "我可是", "我一下子", "我早就")
        ):
            return False
        if text.startswith(
            (
                "去", "你", "帮我", "给我", "麻烦", "搜", "搜索", "输入",
                "打开", "看", "找", "试", "继续", "接着", "提示", "加油",
            )
        ):
            return True
        if any(word in text for word in ("提示", "继续", "接着", "加油")):
            return True
        return bool(
            re.search(r"(?:搜索框|搜索栏|搜索页).{0,6}(?:搜|输入)", text)
        )

    async def _game_ack(self, query: str) -> str:
        system = (
            self.persona.render_card()
            + "\n\n主人刚给你游戏提示或让你继续。用1句短话回他，"
            "像随手发消息；不要解释步骤，不要模板腔，不要复述他的话。"
        )
        try:
            reply = await self.llm.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": f"主人说：{query[:200]}"},
                ],
                temperature=0.9,
                max_tokens=80,
            )
        except LLMError as exc:
            log.warning("游戏回话生成失败：%s", exc)
            return ""
        return (reply or "").strip()

    async def _game_status_line(
        self,
        title: str,
        score: int,
        best: int,
        turns: int,
        over: bool,
        board_text: str = "",
    ) -> str:
        """把内部棋盘状态改写成她自己的话，别贴网格。"""
        prompt = (
            f"你正在玩《{title}》。分数 {score}，最好 {best}，第 {turns} 步，"
            + ("这局已经结束。" if over else "还在玩。")
            + chr(10)
            + "主人问你还在玩吗/进度怎么样。用 1~2 句自己的话回，"
            "分数就是上面给的数，不要估成“五千多”，也不要因为对方一句“这么厉害”"
            "就改口或否认。不要贴棋盘网格、不要复述历史里的旧棋盘、不要报数据清单。"
            "只输出要发的那句话。"
        )
        try:
            raw = await self.llm.chat(
                [
                    {
                        "role": "system",
                        "content": self.persona.render_card()
                        + chr(10)
                        + "你只是随口回一句，不是播报状态。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=1.0,
                max_tokens=120,
            )
        except LLMError:
            raw = ""
        raw = (raw or "").strip().strip("“”\"'")
        if raw:
            return raw
        if over:
            return f"这局到 {score} 分就结束了。"
        return f"还在玩，{score} 分了。"

    async def _game_status_text(self, owner_id: str) -> str:
        if self.store.get_kv("game_stop", "0") == "1":
            return "没在玩了。"
        if str(self.cfg.game.url or "").startswith("local:"):
            from .game2048 import Board2048

            board = Board2048(
                self.cfg.root / "data" / "games" / "2048.json"
            )
            return await self._game_status_line(
                self.cfg.game.title,
                board.score,
                board.best,
                board.turns,
                board.over,
                board.text(),
            )
        from .game import GameSession

        session = GameSession(
            self.cfg,
            self.store,
            self.persona,
            self.llm,
            self.browser,
            self,
            owner_id,
        )
        if not session.path.exists():
            return f"《{self.cfg.game.title}》还没开始玩。"
        return session.status_text()

    @staticmethod
    def _wants_screenshot(text: str) -> bool:
        text = text or ""
        if not SCREENSHOT_RE.search(text):
            return False
        talks_about_a_picture = any(
            word in text
            for word in ("这张截图", "那张截图", "截图里", "截图中", "截图上的", "你的截图")
        )
        asks_for_new_one = any(
            word in text
            for word in ("截个屏", "截屏", "发我截图", "看看我屏幕", "我的屏幕", "帮我截")
        )
        return asks_for_new_one or not talks_about_a_picture

    async def _screenshot_reply(
        self, scope: str, latest: IncomingMessage, query: str
    ) -> bool:
        if not self.cfg.screenshot.enabled:
            await self.deliver(
                scope,
                await self._safety_line("截图功能关着，现在截不了"),
                allow_followup=False,
                user_id=str(latest.user_id),
            )
            return True
        if self.segment_sender is None:
            await self.deliver(
                scope,
                await self._safety_line("现在发不了图"),
                allow_followup=False,
                user_id=str(latest.user_id),
            )
            return True

        folder = self.cfg.root / "data" / "screenshots"
        page = None
        if PAGE_HINT_RE.search(query or "") and self.browser is not None:
            page = self.browser.session.current_page()
        path = None
        if page is not None:
            path = await capture_page(page, folder)
        if path is None:
            path = await capture_screen(folder)
        if path is None:
            await self.deliver(
                scope,
                await self._safety_line("截不了，系统没把屏幕给我"),
                allow_followup=False,
                user_id=str(latest.user_id),
            )
            return True
        cleanup_screenshots(folder, self.cfg.screenshot.keep_files)

        desc = ""
        wants_view = bool(SCREEN_VIEW_RE.search(query or ""))
        if (
            wants_view
            and self.vision is not None
            and getattr(self.vision, "ready", False)
        ):
            prompt = PAGE_PROMPT if page is not None else SCREEN_PROMPT
            try:
                desc = await self.vision.describe_file(
                    path,
                    prompt=prompt,
                    max_chars=1200,
                    max_tokens=1200,
                    feed_label="电脑屏幕",
                )
            except Exception:
                log.exception("识别截图失败")
                desc = ""
        if self.visual_feed is not None and not desc:
            try:
                await asyncio.to_thread(
                    self.visual_feed.record_path,
                    path,
                    "电脑屏幕",
                    "screenshot",
                )
            except Exception:
                log.debug("记录截图失败", exc_info=True)

        text = await self._screenshot_comment(query, desc) if desc else ""
        try:
            data = "base64://" + base64.b64encode(path.read_bytes()).decode(
                "ascii"
            )
            segments = []
            if text:
                segments.append({"type": "text", "data": {"text": text}})
            segments.append({"type": "image", "data": {"file": data}})
            result = await self.segment_sender(scope, segments)
        except Exception:
            log.exception("发送截图失败")
            result = None
        if not result:
            return True
        self.store.add_message(
            scope, "bot", self.persona.name, "bot", f"[截图] {text}".strip()
        )
        log.info("截图已发：%s（%s）", scope, path.name)
        return True

    async def _screenshot_comment(self, query: str, desc: str) -> str:
        system = (
            self.persona.render_card()
            + "\n\n你刚看了对方的电脑屏幕。用1~2句短话回他，说清你看到了什么、"
            "他的问题怎么答；不要罗列所有窗口，不要提“截图”这个动作，"
            "不要评价隐私，不要客套。"
        )
        prompt = f"""对方说：{query[:200]}
屏幕内容：{desc[:1500]}

直接回1~2句。"""
        try:
            reply = await self.llm.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=300,
            )
        except LLMError as exc:
            log.warning("截图点评失败：%s", exc)
            return ""
        return (reply or "").strip()

    def _history_reply(self, contacts: list[dict[str, Any]]) -> str:
        if not contacts:
            return ""
        blocks: list[str] = []
        for contact in contacts[:2]:
            uid = str(contact.get("user_id") or "")
            if not uid:
                continue
            name = str(contact.get("nickname") or uid)
            alias = str(contact.get("alias") or "").strip()
            label = f"{alias}（{name}）" if alias and alias != name else name
            msgs = self.store.recent_messages(f"private:{uid}", 10)
            if not msgs:
                blocks.append(f"{label} 那边没有聊天记录。")
                continue
            last_user = next(
                (m for m in reversed(msgs) if m["role"] == "user"), None
            )
            last_bot = next(
                (m for m in reversed(msgs) if m["role"] == "bot"), None
            )
            prev_users = [
                m for m in msgs if m["role"] == "user"
            ][-3:]
            lines = [f"翻了 {label} 那边："]
            if last_user is not None:
                lines.append(
                    f"他最后发：「{str(last_user['content'])[:160]}」"
                    f"（{time.strftime('%H:%M', time.localtime(float(last_user['ts'])))}）"
                )
            if last_bot is not None:
                lines.append(
                    f"你回：「{str(last_bot['content'])[:160]}」"
                    f"（{time.strftime('%H:%M', time.localtime(float(last_bot['ts'])))}）"
                )
            for old in reversed(prev_users[:-1]):
                if old is last_user:
                    continue
                lines.append(f"再往前：「{str(old['content'])[:100]}」")
                break
            blocks.append("\n".join(lines))
        return "\n\n".join(blocks) or "没翻到具体记录。"

    async def _quoted_context(
        self, batch: list[IncomingMessage], hint: str = ""
    ) -> list[str]:
        if self.message_fetcher is None:
            return []
        lines: list[str] = []
        seen: set[str] = set()
        for msg in batch:
            message_id = str(msg.reply_to or "")
            if not message_id or message_id in seen:
                continue
            seen.add(message_id)
            if message_id in self._quoted_cache:
                data = self._quoted_cache[message_id]
            else:
                try:
                    data = await self.message_fetcher(message_id)
                except Exception:
                    log.debug("取引用消息失败：%s", message_id, exc_info=True)
                    data = None
                self._quoted_cache[message_id] = data
                if len(self._quoted_cache) > 200:
                    self._quoted_cache.pop(next(iter(self._quoted_cache)))
            if not data:
                continue
            text = str(data.get("text") or "").strip()
            images = data.get("images") or []
            if images and self.vision is not None:
                try:
                    descriptions = await self.vision.describe_segments(
                        images[:1], hint=hint
                    )
                except Exception:
                    log.debug("引用图片识别失败", exc_info=True)
                    descriptions = []
                if descriptions:
                    text = "\n".join(descriptions)
            if not text or text == "[图片]":
                continue
            name = str(data.get("nickname") or data.get("user_id") or "对方")
            lines.append(
                f"{msg.nickname} 引用了 {name} 的消息：{text[:1600]}"
            )
        return lines

    async def _clarify(self, raw: str, scope: str = "") -> str:
        """把技术黑话/塞了三件事的长句拆成人话。"""
        prompt = f"""把下面这句话改成QQ聊天里能一眼看懂的说法，保留信息，不要客套。
要求：
- 拆成1~2条短消息，用 ||| 分隔；每条不超过50字。
- 一句话只讲一件事；先说结论或动作，不要解释技术原因。
- 不要用“防盗链、挂链接、重存、核名字、那种感觉、这个事”这类词。
- 不要用“把A当B拆”这种绕的说法，直接说 A 是什么。
- 不要保留“别自己翻错了又怪我”这种提前怪人的话。
- 不要加解释，不要丢信息。

参考改法：
- 防盗链没设，一放到外面就空 -> 图发不出去。我重新存一张发你。
- 把整栋楼的时间当谜题拆的 -> 整栋楼的时间是线索。
- 你开机说一声，我等你核名字，别自己翻错了又怪我 -> 你开机说一声，我对下名字。

原句：{raw}
只输出改好的句子。"""
        try:
            fixed = await self._fast_chat(
                [
                    {
                        "role": "system",
                        "content": "你只负责把话改清楚，不解释，不加引号。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=320,
            )
        except LLMError as exc:
            log.warning("拆句失败：%s", exc)
            return raw
        fixed = fixed.strip()
        if not fixed:
            return raw
        if CLARITY_RE.search(fixed):
            log.info("拆句后仍有黑话：%s", fixed[:80])
        return fixed

    async def _deai(self, raw: str, scope: str = "") -> str:
        """出现明显 AI 腔时，让她用自己的话重说一遍。"""
        if not raw:
            return raw
        learned = learned_hits(raw)
        question_count = (raw or "").count("？") + (raw or "").count("?")
        if not learned and not AI_SMELL_RE.search(raw) and question_count < 2:
            return raw
        hits = sorted(set(AI_SMELL_RE.findall(raw)) | set(learned))[:3]
        if scope and hits and all(MARKET_RE.fullmatch(hit) for hit in hits):
            recent = self.store.recent_messages(scope, 4)
            user_text = " ".join(
                str(m["content"]) for m in recent if m["role"] == "user"
            )
            if any(root in user_text for root in MARKET_ROOTS):
                return raw
        log.info("检测到 AI 腔（%s），重说一句", "、".join(hits))
        bad_block = self._bad_examples(raw)
        bad_hint = (
            "\n下面几句是他明确说过不像人的，别再写成这种：\n" + bad_block + "\n"
            if bad_block
            else ""
        )
        base_prompt = f"""把下面这句话改得像{self.persona.name}随口说的，保留原意和情绪，不要变长。
{bad_hint}不要用一词定性；保留逗人、装傻、留钩子的口气，不要改成一本正经。
- 如果是在认错，就说“这次是我看错了/没想明白”；不知道具体哪一步就不要补原因，别编原句没有的细节。
- 如果是佩服对方，就夸到具体那件事上，不要改成认错，也不要套固定台词。
- 不要用“甩、揣、兜里、手痒、拍桌、挑眉、咧嘴、拿捏、整活、门儿清、得劲”这些市井词，换成发、说、留、想、做这类普通词。
- 也不要用扒、扔、塞、掏、捞、挖这种把抽象东西当实物的动词；找段子就说“找”，发给我就说“发”。
- 儿化音必须一个不留：这儿→这里，会儿→等会，玩儿→玩，事儿→事，点儿→点。
- 不要用“我这里/你那里”这种生硬替代，直接去掉地点词：我这儿有→我有，我这儿存着→我存着。
- 段子说“存着/留着”，不说“攒着”。
- 不要用“不是A而是B”这类对仗。原句有 ||| 分段就保留。
- 如果是回应别人，不要用“就那样？”“还行吧？”把话堵回去；先答对方的话，必要时问回去一句。
- 如果原句只顾着说自己，补半句应一下对方，不要整句都绕回自己。
- 不要把对话说成“半截卡在这儿”“堵着”；劝人说话就一句“想说就说”“别憋着”，不要补解释。
- 如果原句是“劝人说话 + 解释为什么”，只留劝的那句，例如“又来了。想说就说，别憋着。”不要保留“卡一半/更烦”这类解释。
- 不要用“这个问题很有意思”“让我从几个方面分析”这种 AI 思考腔。
- 如果原句是“先复盘对方做了什么 + 再给一个定性词 + 再说对方该怎么做”，只留一句情绪或一个具体问题，复盘和说教都删掉。
- 不要为了显得有个性就给人品定性；不满就说哪一句让你不舒服，或者只说你不高兴。
- 不点评对方说话的方式（语气、节奏、改口快慢）；只针对内容回一句。
- 如果原句有两个以上问句，只留一个，其余改成陈述；不要用反问顶人。
- 如果原句在逼对方重新解释，改成商量口气的具体问句，别用命令句，也别套用同一句话。
- 不要用格言式总结（“A比B强”“谁不会X，Y才Z”“才顶用”），也不要用“接话/接住话/用什么接”这种沟通教练词；直接说具体反应。
- 如果原句是观点，保留观点，但拆掉格言/对仗包装；用具体反应代替“A比B强”“谁不会X，Y才Z”，不要用“我觉得/我更喜欢”开头。
- 如果原句在总结“怎么聊天/怎么接话”，别写成沟通教练；只说一句具体的看法或反问。
- 不要换成另一个格言，也不要保留原来的对仗结构。
- 不要改写原句的句式，直接重新说你的看法，最多一句，像平时聊天。
- 保留原句讨论的对象：原句说“会说话/接话”，重说时也要说这件事，不要换成“不说话/沉默”。
- 改完自己检查：不能出现“比…强/比…好/谁都会说/才管用/才顶用/接话/怎么接”；有就重写。
原句：{raw}
只输出改好的句子。"""

        fixed = raw
        remaining = hits
        for attempt in range(3):
            prompt = base_prompt
            if attempt:
                prompt += (
                    f"\n刚才改出来还有这些没去掉：{'、'.join(remaining)}。"
                    "必须全部换掉，尤其不能留“儿”化音。"
                )
            try:
                fixed = await self._fast_chat(
                    [
                        {
                            "role": "system",
                            "content": "你只负责把一句话改自然，不解释，不加引号。",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.4,
                    max_tokens=min(1200, max(240, len(raw) + 100)),
                )
            except LLMError as exc:
                log.warning("AI 腔重写失败：%s", exc)
                return raw
            fixed = fixed.strip()
            if not fixed:
                return raw
            if not AI_SMELL_RE.search(fixed) and not learned_hits(fixed):
                return fixed

        log.info("重说后仍有 AI 腔：%s", fixed[:80])
        return fixed

    @staticmethod
    def _needs_humanize(text: str) -> bool:
        """短的答应不用审；两句以上、或者口气冲的短句才审。"""
        if len(text) < 12:
            return bool(CURT_RE.search(text))
        clauses = [
            clause.strip()
            for clause in re.split(r"[，。！？!?…；;、~]", text)
            if clause.strip()
        ]
        return len(clauses) >= 2

    async def _ground_claim(self, text: str) -> str:
        """她声称在看/打什么时，先对一下今天到底有没有做这件事。"""
        match = ACTIVITY_CLAIM_RE.search(text or "")
        if not match:
            return text
        obj = match.group("obj")
        today = time.strftime("%Y-%m-%d")
        try:
            doing = self.store.get_kv(f"life_now:{today}", "") or ""
        except Exception:
            doing = ""
        if doing and obj in doing:
            return text
        log.info("她说自己在%s，但今天没做，改成实话", match.group(0))
        fixed = await self._safety_line(
            f"你其实没在做“{obj}”，只回一句实话，不要编自己在做什么，也不要解释。"
        )
        return fixed or text

    async def _humanize(self, text: str, scope: str = "") -> str:
        """发出去前，用一次小判断看这句话像不像人随口说的；像文案就改。"""
        if not self._needs_humanize(text):
            return text
        bad_block = self._bad_examples(text)
        bad_hint = (
            f"\n他明说过下面这几句不像人，别写成这种：\n{bad_block}\n"
            if bad_block
            else ""
        )
        good_block = self._good_examples(text)
        good_hint = (
            f"\n他觉得下面这几句像人，可以当尺度，但不要照抄：\n{good_block}\n"
            if good_block
            else ""
        )
        prompt = f"""判断下面这句话像不像人在 QQ 上随口说的。

不像的地方通常是这几种：
- 在解释自己为什么这么做、为什么没回、有什么义务
- 在评价对方说的话怎么样，像在点评
- 把一件小事说得抒情，像文案收尾
- 每句都完整收住，两句工工整整
- 复述对方让你做的事，再补一句承诺
- 真的在冒犯、审问，或者一来一回地要对方举证；轻轻逗一句、装傻留钩子不算
- 对方在讲难受的事，却只顾追问事实，一句都没接住
- 用命令口气要信息
- 用“不然呢”“你总不能”“算我自己”“别喊我”这类话把人推开
- 口气冲：上来就“哪句”“你说”，像在审对方
- 连着用同一个问法或同一句客气话（上一条也这么问）
- 冷处理：故意只回半句、不理人，像在摆脸色

原句：{text}
{bad_hint}{good_hint}
只输出 JSON：
{{"score": 0, "fix": ""}}
score：0 像人随口说的；1 有点生硬但还行；2 明显像 AI；3 文案/客服腔。
score 是 2 或 3 时，fix 给一句你会说的话：保留原来的逗人/装傻口气，只把生硬的地方放软，不要改成一本正经；不要变长，不解释也不升华。0 或 1 时 fix 留空。"""

        try:
            data = await self._fast_chat_json(
                [
                    {
                        "role": "system",
                        "content": "你只判断一句话像不像真人随口说的，不解释，只输出 JSON。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=min(1200, max(220, len(text) + 100)),
            )
        except LLMError as exc:
            log.warning("语气检查失败：%s", exc)
            return text
        try:
            score = int(data.get("score") or 0)
        except (TypeError, ValueError):
            return text
        fix = str(data.get("fix") or "").strip()
        if score < 2 or not fix:
            return text
        if len(fix) > len(text) * 1.4 + 12:
            return text
        log.info("语气像文案，改口：%s → %s", text[:40], fix[:40])
        return fix


    async def _safety_line(self, fact: str) -> str:
        system = (
            self.persona.render_card()
            + "\n\n用1句短话把下面的事实说清楚；不要模板腔，不要解释规则，不要客套。"
        )
        try:
            reply = await self.llm.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": fact},
                ],
                temperature=0.8,
                max_tokens=80,
            )
        except LLMError as exc:
            log.warning("安全提示生成失败：%s", exc)
            if self.cheap_llm is not None:
                try:
                    reply = await self.cheap_llm.chat(
                        [
                            {"role": "system", "content": system},
                            {"role": "user", "content": fact},
                        ],
                        temperature=0.8,
                        max_tokens=80,
                    )
                    return (reply or "").strip()
                except LLMError:
                    return ""
            return ""
        return (reply or "").strip()

    @staticmethod
    def _strip_dashes(text: str) -> str:
        """破折号在她嘴里太书面；见到就断成逗号或句号。"""
        text = re.sub(r"[ 	]*[—–―]+[ 	]*", "，", text or "")
        text = re.sub(r"，{2,}", "，", text)
        text = re.sub(r"，([。！？!?…])", r"", text)
        return text.strip()

    @staticmethod
    def _soften_emoji(text: str) -> str:
        for emoji in (
            "😒", "🙄", "😤", "🤨", "😏", "💀", "🤡", "😂", "🥱", "🙃", "😅",
            "😑", "😮‍💨",
        ):
            text = text.replace(emoji, "")
        return re.sub(r"[ \t]{2,}", " ", text).strip()

    def _cooperation(self) -> float:
        try:
            return max(0.0, min(1.0, float(self.store.get_kv("cooperation", "0.6") or 0.6)))
        except (TypeError, ValueError):
            return 0.6

    CLOSE_RE = re.compile(
        r"(?:别|不用|不要|甭).{0,3}(?:搜|找)(?:了|吧)"
        r"|搜不到就别|不找了|翻篇|别提了|这事算了|算了别"
    )

    ASK_IDENTITY_RE = re.compile(
        r"(你是(不是)?(AI|人工智能|机器人|程序|假的)|你是不是在骗我|"
        r"这是(设定|假的|演的吗?)?|别演了|我认真的|认真回答|说实话|别装了)"
    )

    ADMIN_ACTIONS = (
        (re.compile(r"(清零|重置).{0,4}(预算|token)"), "budget_reset"),
        (re.compile(r"(看看|查).{0,4}预算|预算.{0,4}(多少|还剩)|还剩多少token", re.I), "budget"),
        (re.compile(r"学说话|练说话|练练说话|逛.{0,3}评论区|看看别人怎么说"), "speech"),
        (re.compile(r"整理.{0,4}记忆|睡一觉.{0,2}整理"), "consolidate"),
        (re.compile(r"自审|看看自己.{0,3}(说|话)|查查.{0,3}AI腔", re.I), "audit"),
        (re.compile(r"学.{0,3}收尾|学.{0,3}结束语"), "closers"),
        (re.compile(r"去.{0,2}贴吧|贴吧.{0,2}回帖"), "tieba"),
        (re.compile(r"调参|优化.{0,4}2048|练练.{0,3}2048"), "tuner"),
        (re.compile(r"停止游戏|别玩了|游戏.{0,2}停"), "game_stop"),
        (re.compile(r"去睡觉|睡吧|睡觉去"), "sleep"),
        (re.compile(r"醒醒|别睡了|起来了"), "wake"),
    )

    async def _admin_command(self, scope: str, user_id: str, text: str) -> bool:
        """主人用 QQ 直接指挥她做事。只认管理员。"""
        import subprocess
        import sys

        action = ""
        for pattern, name in self.ADMIN_ACTIONS:
            if pattern.search(text or ""):
                action = name
                break
        if not action:
            return False

        def run(*args: str) -> None:
            subprocess.Popen(
                [sys.executable, str(self.cfg.root / "botctl.py"), *args],
                cwd=str(self.cfg.root),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

        if action == "speech":
            self.store.set_kv("speech_budget", "0")
            self.store.set_kv("speech_start", "0")
            try:
                (self.cfg.root / "data" / "speech_marathon.flag").write_text(
                    "1", encoding="utf-8"
                )
            except OSError:
                pass
            await self.deliver(scope, "行，我去逛会儿，学到的回来跟你说。", allow_followup=False)
            return True
        if action == "budget":
            spent = int(
                self.store.get_kv("life_tokens:" + time.strftime("%Y-%m-%d"), "0") or 0
            )
            await self.deliver(
                scope,
                f"今天用了 {spent}，额度 {self.cfg.life.daily_token_budget}。",
                allow_followup=False,
            )
            return True
        if action == "budget_reset":
            self.store.set_kv("life_tokens:" + time.strftime("%Y-%m-%d"), "0")
            await self.deliver(scope, "清零了，今天从 0 算。", allow_followup=False)
            return True
        if action == "sleep":
            body = self._body()
            body.tick()
            body.data["asleep"] = True
            body.data["sleep_start"] = time.time()
            body.save()
            await self.deliver(scope, "那我睡了。", allow_followup=False)
            return True
        if action == "wake":
            body = self._body()
            body.tick()
            body.wake_by_call()
            body.save()
            await self.deliver(scope, "醒了。", allow_followup=False)
            return True

        mapping = {
            "consolidate": ("consolidate",),
            "audit": ("audit",),
            "closers": ("closers",),
            "tieba": ("tieba", "run", "--dry"),
            "game_stop": ("game", "stop"),
        }
        if action == "tuner":
            subprocess.Popen(
                [sys.executable, "-m", "bot.tuner", "--minutes", "10", "--root", str(self.cfg.root)],
                cwd=str(self.cfg.root),
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            await self.deliver(scope, "后台调着，跑完我看结果。", allow_followup=False)
            return True
        args = mapping.get(action)
        if not args:
            return False
        run(*args)
        ack = {
            "consolidate": "行，我整理一下记忆。",
            "audit": "好，我回看一下自己说过的话。",
            "closers": "去学几句收尾。",
            "tieba": "去翻两页，先不发。",
            "game_stop": "行，这局停了。",
        }.get(action, "去了。")
        await self.deliver(scope, ack, allow_followup=False)
        return True

    LOOK_RE = re.compile(
        r"^(看看|看一眼|发我|发我看看|发来|来一份|发一下|要看|看看呗|发过来)$"
    )

    async def _maybe_send_write(self, scope: str, text: str) -> bool:
        """她刚说“看么”，对方回“看看”，就把写好的东西真发出去。"""
        if not self.LOOK_RE.search((text or "").strip()):
            return False
        try:
            data = json.loads(self.store.get_kv("last_write", "") or "{}")
        except (TypeError, ValueError):
            return False
        if not isinstance(data, dict):
            return False
        if time.time() - float(data.get("ts") or 0) > 86400:
            return False
        body = str(data.get("text") or "").strip()
        if not body:
            return False
        recent = self.store.recent_messages(scope, 4)
        offered = any(
            "看么" in str(m.get("content") or "")
            or "发你" in str(m.get("content") or "")
            for m in recent
            if m.get("role") == "bot"
        )
        if not offered:
            return False
        await self.deliver(scope, body, allow_followup=False)
        return True

    def _serious_ask(self, scope: str, text: str) -> bool:
        """他认真问“你是不是 AI/是不是在演”：问两次或直接说“别演了”就给一句实话。"""
        if not self.ASK_IDENTITY_RE.search(text or ""):
            return False
        now = time.time()
        key = f"ask_identity:{scope}"
        try:
            raw = json.loads(self.store.get_kv(key, "[]") or "[]")
        except (TypeError, ValueError):
            raw = []
        stamps = [float(x) for x in raw if str(x).replace('.', '', 1).isdigit()]
        stamps = [t for t in stamps if now - t < 600]
        stamps.append(now)
        self.store.set_kv(key, json.dumps(stamps[-6:]))
        if re.search(r"别演了|我认真的|认真回答|说实话", text or ""):
            return True
        return len(stamps) >= 2

    def _closed_labels(self, scope: str) -> list[str]:
        labels: list[str] = []
        now = time.time()
        for key in (f"closed_topic:{scope}", "closed_topic:owner"):
            try:
                data = json.loads(self.store.get_kv(key, "") or "{}")
            except (TypeError, ValueError):
                continue
            if not isinstance(data, dict):
                continue
            if float(data.get("until") or 0) <= now:
                continue
            label = str(data.get("topic") or "").strip()
            if label and label not in labels:
                labels.append(label)
        return labels

    def _maybe_close_topic(self, scope: str, text: str) -> None:
        """对方说“搜不到就别找了/翻篇”，这件事就真翻篇。"""
        if not self.CLOSE_RE.search(text or ""):
            return
        recent = self.store.recent_messages(scope, 10)
        summary = str(self.store.get_kv(f"chat_summary:{scope}", "") or "")
        blob = (
            text
            + "".join(str(m.get("content") or "") for m in recent)
            + summary
        )
        label = next(
            (
                word
                for word in ("链接", "视频", "图片", "新闻", "电影", "歌")
                if word in blob
            ),
            "刚才那件事",
        )
        payload = json.dumps(
            {
                "topic": label,
                "until": time.time() + 24 * 3600,
                "note": "对方说不用再弄了，翻篇",
            },
            ensure_ascii=False,
        )
        self.store.set_kv(f"closed_topic:{scope}", payload)
        self.store.set_kv("closed_topic:owner", payload)
        try:
            raw = self.store.get_kv("owner_open_topics", "[]") or "[]"
            topics = json.loads(raw)
            if isinstance(topics, list):
                kept = [
                    item
                    for item in topics
                    if not (
                        isinstance(item, dict)
                        and item.get("scope") == scope
                        and label in str(item.get("text") or "")
                    )
                ]
                self.store.set_kv(
                    "owner_open_topics",
                    json.dumps(kept[-20:], ensure_ascii=False),
                )
        except (TypeError, ValueError):
            pass
        try:
            with self.store.conn:
                rows = self.store.conn.execute(
                    "SELECT id, instruction FROM commitments"
                    " WHERE status IN ('open','pending','doing','failed')"
                ).fetchall()
                for row in rows:
                    if label in str(row[1] or ""):
                        self.store.conn.execute(
                            "UPDATE commitments SET status='cancelled', updated=?"
                            " WHERE id=?",
                            (time.time(), int(row[0])),
                        )
        except Exception:
            log.debug("取消相关待办失败", exc_info=True)
        self.store.add_memory(
            f"{label}那件事到此为止，对方让我别再弄了。",
            kind="note",
            subject="self",
            scope=None,
            importance=0.6,
            source="chat",
        )
        log.info("话题收口：%s（%s）", label, scope)

    def _settle_body(self, body) -> None:
        arrived = str(body.data.pop("arrived", "") or "")
        if not arrived:
            return
        relief = int(body.data.pop("arrived_relief", 0) or 0)
        try:
            self.persona.appraise(
                "fed",
                1.0 + 0.25 * min(4, relief),
                note=f"外卖到了：{arrived}",
            )
            self.persona.save()
        except Exception:
            log.debug("外卖到的情绪更新失败", exc_info=True)

    def _apply_body_mood(self, body) -> None:
        """饿着、渴着会真的烦；半小时最多扎一次，免得一直加。"""
        now = time.time()
        if float(body.data.get("hunger") or 0) >= 0.8:
            last = float(self.store.get_kv("body_mood:starving", "0") or 0)
            if now - last > 1800:
                self.store.set_kv("body_mood:starving", str(now))
                self.persona.appraise("starving", 1.0, note="饿得难受")
                self.persona.save()
        if float(body.data.get("thirst") or 0) >= 0.85:
            last = float(self.store.get_kv("body_mood:parched", "0") or 0)
            if now - last > 1800:
                self.store.set_kv("body_mood:parched", str(now))
                self.persona.appraise("parched", 0.9, note="渴得难受")
                self.persona.save()
        for key in ("hunger", "thirst"):
            level = body.level(key)
            if level < 3:
                continue
            last = float(self.store.get_kv(f"body_drift:{key}", "0") or 0)
            if now - last < 900:
                continue
            self.store.set_kv(f"body_drift:{key}", str(now))
            hit = 0.035 if level >= 4 else 0.018
            self.persona.mood["irritation"] = clamp(
                float(self.persona.mood.get("irritation", 0.0)) + hit,
                0.0,
                1.0,
            )
            self.persona.mood["valence"] = clamp(
                float(self.persona.mood.get("valence", 0.0)) - hit,
                -1.0,
                1.0,
            )
            self.persona.save()
        hunger = float(body.data.get("hunger") or 0)
        thirst = float(body.data.get("thirst") or 0)
        energy = float(body.data.get("energy") or 0)
        if hunger <= 0.2 and thirst <= 0.25 and energy >= 0.6:
            last = float(self.store.get_kv("body_mood:full", "0") or 0)
            if now - last > 3600:
                self.store.set_kv("body_mood:full", str(now))
                self.persona.appraise("fed", 0.5, note="吃饱了，身上舒服")
                self.persona.save()

    def _body(self):
        from .body import Body

        return Body(self.store, self.cfg)

    def _bump_cooperation(self, delta: float) -> None:
        value = self._cooperation() + delta
        self.store.set_kv("cooperation", round(max(0.0, min(1.0, value)), 2))

    @staticmethod
    def _soften_direct(text: str) -> str:
        """把容易显得审问/顶人的固定说法换成软一点的。"""
        return soften_style(text)

    async def deliver(
        self,
        scope: str,
        raw: str,
        allow_followup: bool = True,
        target_messages: int | None = None,
        user_id: str | None = None,
        direct: bool = False,
        reason: str = "",
        style_notes: list[str] | None = None,
    ) -> bool:
        """清理并发送回复；支持用 ||| 分成多条 QQ 消息。"""
        pydraw_code = ""
        pydraw_desc = ""
        if self.py_drawer is not None:
            raw, pydraw_desc, pydraw_code = self.py_drawer.extract(raw or "")

        has_send_action = False
        image_match = SEND_IMAGE_RE.search(raw or "")
        if image_match:
            has_send_action = True
            target = image_match.group(1).strip()
            drawing_id = image_match.group(2).strip()
            raw = SEND_IMAGE_RE.sub("", raw or "").strip()
            if not str(user_id or "") in self.cfg.qq.admins:
                raw = "这个得主人让我发，我不能代发。"
            else:
                sent, detail = await self._send_image_to_contact(
                    scope, target, drawing_id
                )
                if not sent:
                    log.info("发图失败：%s", detail)
                    raw = await self._safety_line(
                        "图没发出去。用一句照实说，不要编，也不要提技术细节。"
                    ) or "图没发出去，等我再弄。"
                elif not raw:
                    raw = "图发了。"

        send_match = SEND_RE.search(raw or "")
        if send_match:
            has_send_action = True
            send_target = send_match.group(1).strip()
            send_content = send_match.group(2).strip()
            raw = SEND_RE.sub("", raw or "").strip()
            if not str(user_id or "") in self.cfg.qq.admins:
                raw = "这个得主人让我发，我不能代发。"
            else:
                sent, detail = await self._send_to_contact(
                    scope, send_target, send_content, user_id
                )
                if not sent:
                    log.info("代发失败：%s", detail)
                    raw = await self._safety_line(
                        "这句话没发出去。用一句照实说，不要编，也不要提技术细节。"
                    ) or "没发出去，等下再弄。"
                elif not raw:
                    raw = "发了。"

        if not has_send_action and raw:
            claimed = bool(SENT_CLAIM_RE.search(raw))
            immediate = bool(IMMEDIATE_SENT_RE.search(raw))
            if immediate or claimed:
                try:
                    recent_user = next(
                        (
                            str(row["content"])
                            for row in reversed(
                                self.store.recent_messages(scope, 6)
                            )
                            if row["role"] == "user" and row["content"]
                        ),
                        "",
                    )
                except Exception:
                    recent_user = ""
                if immediate or SEND_INTENT_RE.search(recent_user):
                    raw = await self._safety_line(
                        "你其实没发出去；用一句告诉对方没发成，别编发了"
                    )
        if raw and DRAW_PROGRESS_RE.search(raw):
            has_recent = bool(self.store.recent_drawings(scope, 1))
            if not has_recent:
                now_ts = time.time()
                has_recent = any(
                    now_ts - float(item.get("created_at") or 0) < 6 * 3600
                    for item in self.store.recent_drawings(None, 5)
                )
            if not has_recent:
                raw = await self._safety_line(
                    "你其实还没画好，也没有画好的图；用一句照实说，别编画好了"
                )

        sticker_query = ""
        match = STICKER_RE.search(raw or "")
        if match:
            sticker_query = match.group(1).strip()
            raw = STICKER_RE.sub("", raw).strip()
        draw_query = ""
        match = DRAW_RE.search(raw or "")
        if match:
            draw_query = match.group(1).strip()
            raw = DRAW_RE.sub("", raw).strip()
        if raw:
            if CLARITY_RE.search(raw):
                raw = await self._clarify(raw, scope)
            raw = raw.replace("你说清楚点", "你具体指哪块").replace(
                "说清楚点", "具体是哪块"
            )
            raw = self._soften_emoji(raw)
            raw = self._strip_dashes(raw)
            raw = await self._deai(raw, scope)
        reply = clean_reply(raw, self.persona.name)
        reply = self._soften_direct(reply)
        if not reply:
            if pydraw_code:
                return await self._send_pydraw(scope, pydraw_code, pydraw_desc)
            if draw_query:
                return await self._send_drawing(scope, draw_query)
            if sticker_query:
                return await self._send_sticker(scope, sticker_query)
            return False
        if is_skip(reply):
            return False
        reply = await self._humanize(reply, scope)
        reply = await self._ground_claim(reply)
        body = self._body()
        done = {}
        if self.cfg.body.enabled:
            body.tick()
            self._settle_body(body)
            done = body.handle_reply(reply)
        body.save()
        try:
            if done.get("ate"):
                self.persona.appraise("fed", 1.0, note="吃到东西了")
                self.persona.save()
            elif done.get("drank"):
                self.persona.appraise("relieved", 0.6, note="喝到水了")
                self.persona.save()
        except Exception:
            log.debug("吃完的情绪更新失败", exc_info=True)
        segments = self._split_messages(reply, target_messages)
        segments = [seg for seg in segments if not is_skip(seg)]
        if not segments:
            return False
        segments = self._dedupe_emoji_tail(segments)
        segments = self._dedupe_interjection(scope, segments)
        segments = self._dedupe_recent_emoji(scope, segments)
        if not segments:
            return False

        outgoing = "\n".join(segments)
        now = time.time()
        previous = self._last_sent.get(scope)
        if previous and previous[0] == outgoing and now - previous[1] < 120:
            log.info("刚说过一样的话，这次跳过：%s", outgoing[:40])
            return False
        self._last_sent[scope] = (outgoing, now)

        sent_any = False
        message_ids: list[str] = []
        for index, segment in enumerate(segments):
            ok, message_id = await self._safe_send(scope, segment)
            if ok:
                sent_any = True
            if message_id:
                message_ids.append(message_id)
            if index < len(segments) - 1 and self.cfg.qq.typing_delay_ms > 0:
                delay = self.cfg.qq.typing_delay_ms / 1000.0 * random.uniform(0.7, 1.4)
                await asyncio.sleep(delay)
        if not sent_any:
            return False

        full = "\n".join(segments)
        self.reply_count += 1
        self._last_reply_at[scope] = time.time()
        if message_ids:
            bucket = self._bot_message_ids.setdefault(
                scope, deque(maxlen=50)
            )
            bucket.extend(message_ids)
        self.store.add_message(scope, "bot", self.persona.name, "bot", full)
        if style_notes:
            self.store.add_style_usage(scope, full, style_notes)
            self.persona.touch_style_notes(style_notes)
        self._bump_summary(scope)
        if scope.startswith("group:"):
            self._bump_group_topic(scope)
        if reason:
            self.store.add_sent_note(scope, full, reason)
        if scope.startswith("group:"):
            self._record_group_reply(scope, user_id, direct=direct)
        if pydraw_code:
            await self._send_pydraw(scope, pydraw_code, pydraw_desc)
        elif draw_query:
            await self._send_drawing(scope, draw_query)
        elif sticker_query:
            await self._send_sticker(scope, sticker_query)
        else:
            await self._maybe_send_sticker(scope, full)
        if allow_followup and self.on_reply is not None:
            try:
                self.on_reply(scope, full, user_id)
            except Exception:
                log.exception("记录承诺失败")
        if allow_followup:
            self.store.set_kv(f"followup_due:{scope}", time.time())
        log.info("%s: %s", self.persona.name, full.replace("\n", " ")[:180])
        return True

    @staticmethod
    def _sticker_note(item: dict[str, Any], is_new: bool) -> str:
        emotion = str(item.get("emotion") or "").strip()
        label = emotion or "情绪"
        return (
            f"[表情：{label}；对方只是用表情表达情绪，"
            "不要描述画面、不要评价这张图，用一句短话或同情绪的表情接一下就行]"
        )

    async def _maybe_send_sticker(self, scope: str, reply: str) -> None:
        if self.sticker_book is None or self.segment_sender is None:
            return
        last = float(self.store.get_kv(f"sticker_last:{scope}", "0") or 0)
        if time.time() - last < 150:
            return
        recent = self.store.recent_messages(scope, 3)
        user_text = " ".join(
            str(m["content"]) for m in recent if m["role"] == "user"
        )
        query = self._sticker_query_for(f"{user_text} {reply}")
        chance = 0.55 + float(self.persona.traits.get("playfulness", 0.6)) * 0.30
        if not query:
            # 没对上情绪时，偶尔随手丢一张，别太频繁
            if random.random() > 0.35:
                return
            query = random.choice(("笑", "无奈", "开心", "害羞"))
            chance = min(chance, 0.6)
        if random.random() > min(chance, 0.9):
            return
        if await self._send_sticker(scope, query):
            self.store.set_kv(f"sticker_last:{scope}", time.time())

    @staticmethod
    def _sticker_query_for(text: str) -> str:
        if any(
            word in text
            for word in ("失恋", "难过", "哭", "去世", "生病", "崩溃", "烦死", "难受")
        ):
            return ""
        if any(
            word in text
            for word in (
                "无语", "离谱", "服了", "又改", "什么鬼", "难绷", "汗", "服气",
                "尴尬", "离谱了",
            )
        ):
            return "无奈"
        if any(
            word in text
            for word in (
                "笑死", "哈哈", "好笑", "乐", "绷不住", "草", "梗", "乐死",
                "绝了", "笑不活",
            )
        ):
            return "笑"
        if any(
            word in text
            for word in ("累", "困", "睡", "熬夜", "加班", "躺", "歇", "没精神")
        ):
            return "困"
        if any(
            word in text
            for word in (
                "升职", "赢了", "厉害", "可以啊", "恭喜", "好耶", "成了", "牛",
                "不错", "挺好",
            )
        ):
            return "开心"
        if any(
            word in text
            for word in ("可爱", "喜欢", "想你", "贴贴", "抱抱", "亲", "爱")
        ):
            return "害羞"
        if any(word in text for word in ("晚安", "睡了", "去睡")):
            return "晚安"
        if any(word in text for word in ("早安", "早上好", "起床")):
            return "早安"
        return ""

    ACTION_RULES = """判断这段对话里，主人是不是要你去做一件对外的动作，或者你自己是不是在宣布要去做。
只按意思判断，不要依赖固定说法。
主人只是问你、跟你闲聊、向你打听一下，不算要你去做（选 none）；只有主人让你去做，或你自己说要去，才算。

可选动作：
- talk：去跟某人说话、聊两句、打个招呼、搭个话
- ask：去问某人一件事、打听、确认
- send_drawings：把已经画好的图发给某人
- draw：要画一张新的图
- watch_video：现在去 B 站看/刷一个视频
- write：现在写点东西（段子、短篇、构思、提纲、设定）
- none：只是聊天，没有要做的动作

只输出 JSON：
{"do": "none|talk|ask|send_drawings|draw|watch_video|write", "target": "要联系的人名或称呼，没有就空", "topic": "要说、要问或要画的内容，没有就空"}"""

    def _recent_videos(self, limit: int = 3) -> str:
        try:
            history = json.loads(self.store.get_kv("video_history", "[]") or "[]")
        except (TypeError, ValueError):
            return ""
        if not isinstance(history, list):
            return ""
        lines: list[str] = []
        for item in [x for x in history if isinstance(x, dict)][-limit:]:
            url = str(item.get("url") or "").strip()
            if not url:
                continue
            title = str(item.get("title") or "").strip()
            try:
                when = time.strftime(
                    "%m-%d %H:%M", time.localtime(float(item.get("ts") or 0))
                )
            except (TypeError, ValueError, OSError):
                when = ""
            label = f"《{title}》" if title else "视频"
            lines.append(f"- {when} {label} {url}".strip())
        return "\n".join(lines)

    async def _write_now(self, scope: str, user_id: str, topic: str = "") -> bool:
        """主人让她现在写：直接产出，别只嘴上答应。"""
        topic = (topic or "").strip()[:60]
        prompt = (
            f"主人让你现在写点东西：{topic or '随便写点你想写的'}\n"
            "150~250 字，能直接发出去看。要有具体的前因后果，"
            "不要意识流，不要总结升华，不要写“我还没想完/才两百字”。\n"
            "如果是故事或构思：一句前提，再写主角卡在哪，最后给一个反转或钩子。"
            "用你自己的口气，别写成大纲模板。"
        )
        try:
            text = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.85,
                max_tokens=700,
            )
        except LLMError as exc:
            log.warning("写东西失败：%s", exc)
            return False
        text = (text or "").strip()
        if not text:
            return False
        await self.deliver(scope, text, user_id=user_id)
        try:
            self.store.set_kv(
                "last_write",
                json.dumps(
                    {"ts": time.time(), "topic": topic, "text": text},
                    ensure_ascii=False,
                ),
            )
        except Exception:
            log.debug("存最近写的失败", exc_info=True)
        try:
            self.store.add_memory(
                f"主人让我写{topic or '点东西'}，我写了：{text[:150]}",
                kind="episode",
                subject="self",
                scope=None,
                importance=0.5,
                source="chat",
            )
        except Exception:
            log.debug("写东西记记忆失败", exc_info=True)
        return True

    async def _watch_video_now(
        self, scope: str, user_id: str, query: str = ""
    ) -> bool:
        if self.browser is None or not self.cfg.video.enabled:
            await self.deliver(
                scope, "看视频功能没开。", allow_followup=False, user_id=user_id
            )
            return False
        urls = list(getattr(self.cfg.life, "video_urls", []) or [])
        if not urls:
            await self.deliver(
                scope, "现在没给我存视频链接。", allow_followup=False, user_id=user_id
            )
            return False
        url = ""
        now = time.time()
        try:
            history = json.loads(self.store.get_kv("video_history", "[]") or "[]")
        except (TypeError, ValueError):
            history = []
        if not isinstance(history, list):
            history = []
        recent = {
            str(item.get("url") or "")
            for item in history
            if isinstance(item, dict)
            and now - float(item.get("ts") or 0) < 3 * 86400
        }
        candidates = [u for u in urls if u not in recent]
        keyword = video_keyword(
            query or "", self.persona.interests
        )
        if self.browser is not None:
            found = await self.browser.find_video(keyword)
            if found:
                candidates = [found]
        if not candidates:
            candidates = list(urls)
        if not candidates:
            await self.deliver(
                scope, "现在没找到合适的视频。", allow_followup=False,
                user_id=user_id,
            )
            return False
        url = random.choice(candidates)
        history = [item for item in history if isinstance(item, dict)][-30:]
        history.append({"url": url, "ts": now})
        self.store.set_kv("video_history", json.dumps(history[-30:], ensure_ascii=False))
        log.info("去看视频：%s", url)
        try:
            result = await self.browser.execute(
                "browser_watch_video",
                {"url": url, "instruction": (query or "")[:80]},
            )
        except Exception:
            log.exception("看视频失败")
            result = ""
        if (
            not result
            or "没找到" in result
            or "还没加载" in result
            or "超时" in result
            or "抽帧失败" in result
        ):
            await self.deliver(
                scope,
                "这个视频打不开，换个链接我再试。",
                allow_followup=False,
                user_id=user_id,
            )
            return False
        title = ""
        match = re.search(r"(?:视频标题|标题)：(.+)", str(result))
        if match:
            title = match.group(1).strip()[:60]
            try:
                history[-1]["title"] = title
                self.store.set_kv(
                    "video_history",
                    json.dumps(history[-30:], ensure_ascii=False),
                )
            except (IndexError, KeyError):
                pass
        prompt = f"""你刚在B站看了个视频。
{result[:2600]}

别复述视频内容，也别列情节。就说你的感受：哪里让你笑了、烦了、没劲、意外，
或者你想到什么。最多带一个具体画面当证据，一句话就够。60 字内。
不要说听到了语气、音乐或解说，不要列步骤、不要总结。"""
        try:
            text = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,
                max_tokens=220,
            )
        except LLMError as exc:
            log.warning("写看视频感想失败：%s", exc)
            return False
        text = clean_reply(text, self.persona.name).strip()
        if not text:
            return False
        if LINK_ASK_RE.search(query or ""):
            text = f"{text}\n{url}"
        await self.deliver(scope, text, allow_followup=False, user_id=user_id)
        self.store.set_kv(f"task_reported:{scope}", str(time.time()))
        return True

    async def _action_intent(self, user_text: str, reply_text: str) -> dict[str, Any]:
        try:
            data = await self._fast_chat_json(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象，不解释。"},
                    {
                        "role": "user",
                        "content": (
                            f"主人的话：{user_text[:300]}\n"
                            f"你的回复：{reply_text[:300]}\n\n{self.ACTION_RULES}"
                        ),
                    },
                ],
                temperature=0.1,
                max_tokens=140,
            )
        except LLMError as exc:
            log.warning("判断要不要去做事失败：%s", exc)
            return {}
        do = str(data.get("do") or "none").strip().lower()
        if do not in ("talk", "ask", "send_drawings", "draw", "watch_video", "write"):
            return {}
        return {
            "do": do,
            "target": str(data.get("target") or "").strip()[:20],
            "topic": str(data.get("topic") or "").strip()[:120],
        }

    async def _send_text_to_uid(self, uid: str, text: str) -> bool:
        if not uid or not text or self.segment_sender is None:
            return False
        try:
            await self.sender(f"private:{uid}", text)
        except Exception:
            log.exception("替她发消息失败")
            return False
        self.store.add_message(
            f"private:{uid}", "bot", self.persona.name, "bot", text
        )
        return True

    async def _compose_for(
        self, contact: dict[str, Any], topic: str, query: str, mode: str
    ) -> str:
        uid = str(contact.get("user_id") or "")
        name = str(contact.get("nickname") or uid)
        recent = self.store.recent_messages(f"private:{uid}", 6)
        lines = "\n".join(
            f"{m['speaker_name']}：{str(m['content'])[:50]}" for m in recent[-4:]
        ) or "（还没聊过）"
        doing = "问他一件事" if mode == "ask" else "跟他说句话"
        user = f"""你要主动去{doing}。
要说的内容：{topic or '没有指定，自己找个话头'}
主人刚说：{query[:120]}
你们上次聊到：
{lines}

写一句发过去的话：短，像随口说的；不用解释谁让你来的，别提 AI。只输出这一句。"""
        try:
            text = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {"role": "user", "content": user},
                ],
                temperature=0.9,
                max_tokens=90,
            )
        except LLMError as exc:
            log.warning("写给%s的话失败：%s", name, exc)
            return ""
        return clean_reply(text, self.persona.name).strip()[:200]

    async def _run_action(
        self,
        intent: dict[str, Any],
        raw: str,
        contacts: list[dict[str, Any]],
        scope: str,
        user_id: str,
        query: str,
    ) -> str:
        do = str(intent.get("do") or "")
        target = str(intent.get("target") or "")
        topic = str(intent.get("topic") or "")
        contact: dict[str, Any] | None = None
        if target:
            contact, _ = self._resolve_contact(target)
        if contact is None and contacts:
            contact = contacts[0]
        if do in ("talk", "ask"):
            if contact is None:
                log.info("要做 %s，但没对上是找谁", do)
                return raw
            uid = str(contact.get("user_id") or "")
            if do == "talk" and not topic:
                opener = await self._go_chat_opener(
                    str(contact.get("nickname") or target or uid)
                )
                if opener and await self._send_text_to_uid(uid, opener):
                    log.info("替她去说：%s", opener[:40])
                return raw
            msg = await self._compose_for(contact, topic, query, mode=do)
            if msg and await self._send_text_to_uid(uid, msg):
                log.info("替她去%s：%s", "问" if do == "ask" else "说", msg[:40])
            return raw
        if do == "watch_video":
            await self._watch_video_now(scope, user_id, query)
            return raw
        if do == "write":
            await self._write_now(scope, user_id, topic or query)
            return raw
        if do == "send_drawings":
            if contact is None:
                return raw
            count = await self._send_saved_drawings(contact)
            return (
                f"发了，{count} 张，你看看。"
                if count
                else "图没发出去，我这边没找到画好的文件。"
            )
        if do == "draw":
            ok = await self._send_drawing(scope, topic or "随手画一张")
            return "画好了，看看。" if ok else raw
        return raw

    @staticmethod
    def _self_ask_topic(text: str) -> str:
        if not SELF_ASK_RE.search(text or ""):
            return ""
        match = SELF_ASK_TOPIC_RE.search(text or "")
        if not match:
            return ""
        return match.group(1).strip("，。 好吗啊呀呢")[:40]

    async def _ask_contact(
        self, contact: dict[str, Any], topic: str, query: str
    ) -> bool:
        uid = str(contact.get("user_id") or "")
        if not uid or self.segment_sender is None:
            return False
        name = str(contact.get("nickname") or uid)
        user = f"""你要去问{name}一件事。{('要问的是：' + topic) if topic else ''}
主人刚说：{query[:120]}

写一句发给他的话：短，像随口问；不用解释是谁让你问的，别提 AI。只输出这一句。"""
        try:
            text = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {"role": "user", "content": user},
                ],
                temperature=0.9,
                max_tokens=80,
            )
        except LLMError as exc:
            log.warning("去问人的话没写出来：%s", exc)
            return False
        text = clean_reply(text, self.persona.name).strip()
        if not text:
            return False
        try:
            await self.sender(f"private:{uid}", text)
        except Exception:
            log.exception("替她去问失败")
            return False
        self.store.add_message(
            f"private:{uid}", "bot", self.persona.name, "bot", text
        )
        log.info("替她去问 %s：%s", name, text[:40])
        return True

    @staticmethod
    def _send_images_target(
        query: str, contacts: list[dict[str, Any]]
    ) -> dict[str, Any] | None:
        """“把画好的图发给他”这类：找出要发给谁；没对上就返回 None。"""
        if not SEND_IMAGES_RE.search(query or ""):
            return None
        match = SEND_IMAGE_TO_RE.search(query or "")
        name = match.group(1).strip() if match else ""
        if not name or name.startswith(("他", "她", "它")) or name in (
            "过去", "过来", "群里", "那边"
        ):
            return contacts[0] if contacts else None
        return {"nickname": name, "user_id": ""}

    async def _send_saved_drawings(self, contact: dict[str, Any]) -> int:
        uid = str(contact.get("user_id") or "")
        if not uid and contact.get("nickname"):
            resolved, _ = self._resolve_contact(str(contact.get("nickname")))
            if resolved is not None:
                uid = str(resolved.get("user_id") or "")
        if not uid or self.segment_sender is None:
            return 0
        rows = self.store.recent_drawings(f"private:{uid}", 2)
        if not rows:
            rows = self.store.recent_drawings(None, 2)
        sent = 0
        for row in rows:
            path = Path(str(row.get("file") or ""))
            if not path.is_file():
                continue
            try:
                payload = "base64://" + base64.b64encode(path.read_bytes()).decode("ascii")
                await self.segment_sender(
                    f"private:{uid}", [{"type": "image", "data": {"file": payload}}]
                )
            except Exception:
                log.exception("补发画好的图失败")
                continue
            self.store.add_message(f"private:{uid}", "bot", self.persona.name, "bot", "[图片]")
            sent += 1
        if sent:
            log.info("补发画好的图给 %s：%d 张", contact.get("nickname") or uid, sent)
        return sent

    @staticmethod
    def _go_chat_target(text: str) -> str:
        text = text or ""
        if any(word in text for word in ("别去", "不用去", "不要去", "别找", "不用找")):
            return ""
        match = GO_CHAT_RE.search(text)
        return match.group(1).strip() if match else ""

    async def _go_chat_opener(self, target: str) -> str:
        contact, error = self._resolve_contact(target)
        if contact is None:
            log.info("想去找 %s，但没对上人：%s", target, error)
            return ""
        uid = str(contact.get("user_id") or "")
        if not uid:
            return ""
        recent = self.store.recent_messages(f"private:{uid}", 8)
        lines = "\n".join(
            f"{m['speaker_name']}：{str(m['content'])[:60]}" for m in recent[-6:]
        ) or "（还没聊过）"
        name = str(contact.get("nickname") or target)
        rows = self.store.recent_drawings(f"private:{uid}", 4)
        if rows:
            drawing_facts = "你以前给他画过的图：\n" + "\n".join(
                f"- {time.strftime('%m-%d', time.localtime(float(d['created_at'])))} "
                f"{str(d['prompt'])[:30]}"
                for d in rows
            ) + "\n这些是旧的。答应过画新的但还没画，就说还没画完，不要用旧图冒充。"
        else:
            drawing_facts = "你手上没有给他画好的图。不要提画好了、画完了，也别承诺马上画一张。"
        user = f"""你要主动去找{name}说句话，接着你们上次的聊天。
上次聊到：
{lines}

{drawing_facts}

写一句你会发过去的话：短，像突然想起来找他；不用解释说谁让你来的，别提 AI。
上次话题结束了，就找个他可能感兴趣的话头，或者问一句他在干嘛。只输出这一句。"""
        try:
            text = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {"role": "user", "content": user},
                ],
                temperature=0.9,
                max_tokens=90,
            )
        except LLMError as exc:
            log.warning("想开场白失败：%s", exc)
            return ""
        text = clean_reply(text, self.persona.name).strip()
        return text[:200]

    def _resolve_contact(
        self, target: str
    ) -> tuple[dict[str, Any] | None, str]:
        target = (target or "").strip()
        if not target:
            return None, "要写清发给谁"
        contacts = self.store.search_contacts(target)
        if not contacts:
            simple = target.translate(
                str.maketrans("詩燿靈與這說麼兒麼", "诗耀灵与这说么儿么")
            )
            if simple != target:
                contacts = self.store.search_contacts(simple)
        if not contacts:
            return None, f"没找到叫“{target}”的人"
        exact = [
            item
            for item in contacts
            if str(item.get("user_id")) == target
            or str(item.get("nickname")) == target
        ]
        if len(exact) > 1 or (len(contacts) > 1 and not exact):
            names = "、".join(
                f"{item.get('nickname')}({item.get('user_id')})"
                for item in (exact or contacts)[:3]
            )
            return None, f"有好几个：{names}，你说的是哪个？"
        contact = exact[0] if exact else contacts[0]
        if not str(contact.get("user_id") or ""):
            return None, "这个人的 QQ 号不完整"
        return contact, ""

    async def _send_to_contact(
        self,
        current_scope: str,
        target: str,
        content: str,
        user_id: str | None = None,
    ) -> tuple[bool, str]:
        content = (content or "").strip()
        if not content:
            return False, "要写清发什么"
        if "群" in (target or ""):
            gid, _ = self.groups.resolve(target)
            if gid:
                return await self._send_group_text(current_scope, gid, content)
        contact, error = self._resolve_contact(target)
        if contact is None:
            gid, group_error = self.groups.resolve(target)
            if gid:
                return await self._send_group_text(current_scope, gid, content)
            return False, error or group_error
        uid = str(contact.get("user_id") or "")
        scope = f"private:{uid}"
        if scope == current_scope:
            return False, "这就是你自己"
        try:
            result = await self.sender(scope, content[:1000])
        except Exception:
            log.exception("代发私聊失败")
            return False, "发送失败了"
        if not result:
            return False, "发送没成功"
        self.store.add_message(
            scope, "bot", self.persona.name, "bot", content[:1000]
        )
        log.info("代发私聊：%s（%s）", contact.get("nickname"), uid)
        return True, str(contact.get("nickname") or uid)

    async def _send_group_text(
        self, current_scope: str, gid: str, content: str
    ) -> tuple[bool, str]:
        scope = f"group:{gid}"
        if scope == current_scope:
            return False, "这就是这个群"
        try:
            result = await self.sender(scope, content[:1000])
        except Exception:
            log.exception("群发文字失败")
            return False, "发送失败了"
        if not result:
            return False, "发送没成功"
        self.store.add_message(scope, "bot", self.persona.name, "bot", content[:1000])
        label = self.groups.label(gid)
        log.info("群发文字：%s（%s）", label, gid)
        return True, f"群{label}"

    async def _send_image_to_contact(
        self, current_scope: str, target: str, drawing_id: str
    ) -> tuple[bool, str]:
        if self.segment_sender is None:
            return False, "当前不能发图"
        drawing = self.store.get_drawing(drawing_id)
        if drawing is None:
            return False, f"没找到图 ID {drawing_id}"
        file_path = Path(str(drawing.get("file") or ""))
        if not file_path.is_file():
            return False, "那张图的文件不在了"
        if "群" in (target or ""):
            gid, _ = self.groups.resolve(target)
            if gid:
                return await self._send_group_image(
                    current_scope, gid, file_path, drawing_id
                )
        contact, error = self._resolve_contact(target)
        if contact is None:
            gid, group_error = self.groups.resolve(target)
            if gid:
                return await self._send_group_image(
                    current_scope, gid, file_path, drawing_id
                )
            return False, error or group_error
        uid = str(contact.get("user_id") or "")
        scope = f"private:{uid}"
        try:
            data = "base64://" + base64.b64encode(file_path.read_bytes()).decode(
                "ascii"
            )
            result = await self.segment_sender(
                scope, [{"type": "image", "data": {"file": data}}]
            )
        except Exception:
            log.exception("代发图片失败")
            return False, "发送失败了"
        if not result:
            return False, "发送没成功"
        self.store.add_message(
            scope, "bot", self.persona.name, "bot", "[图片]"
        )
        log.info(
            "代发图片：%s（%s）ID=%s",
            contact.get("nickname"),
            uid,
            drawing_id,
        )
        return True, str(contact.get("nickname") or uid)

    async def _send_group_image(
        self, current_scope: str, gid: str, file_path: Path, drawing_id: str
    ) -> tuple[bool, str]:
        if self.segment_sender is None:
            return False, "当前不能发图"
        scope = f"group:{gid}"
        if scope == current_scope:
            return False, "这就是这个群"
        try:
            data = "base64://" + base64.b64encode(file_path.read_bytes()).decode(
                "ascii"
            )
            result = await self.segment_sender(
                scope, [{"type": "image", "data": {"file": data}}]
            )
        except Exception:
            log.exception("群发图片失败")
            return False, "发送失败了"
        if not result:
            return False, "发送没成功"
        self.store.add_message(scope, "bot", self.persona.name, "bot", "[图片]")
        label = self.groups.label(gid)
        log.info("群发图片：%s（%s）ID=%s", label, gid, drawing_id)
        return True, f"群{label}"

    async def _send_pydraw(
        self, scope: str, code: str, desc: str = ""
    ) -> bool:
        if self.py_drawer is None or self.segment_sender is None:
            return False
        try:
            result = await self.py_drawer.draw(code)
        except PyDrawError as exc:
            log.warning("手绘失败：%s", exc)
            await self._safe_send(scope, "代码没画出来，等我改改。")
            return False
        except Exception:
            log.exception("手绘失败")
            await self._safe_send(scope, "代码没画出来，等我改改。")
            return False
        if isinstance(result, tuple):
            data, path = result
        else:
            data, path = result, ""
        if not data:
            return False
        try:
            await self.segment_sender(
                scope, [{"type": "image", "data": {"file": data}}]
            )
            if path:
                self.store.add_drawing(
                    scope, "py", desc or code[:120], path
                )
            log.info("手绘图已发")
            return True
        except Exception:
            log.exception("发送手绘图失败")
            return False

    async def _send_drawing(self, scope: str, prompt: str) -> bool:
        if self.image_gen is None or self.segment_sender is None:
            return False
        try:
            result = await self.image_gen.generate(prompt)
        except DrawBlocked:
            await self._safe_send(scope, "这个我不画。")
            return False
        except DrawError as exc:
            log.warning("画图失败：%s", exc)
            await self._safe_send(scope, "画不出来，等我再试试。")
            return False
        except Exception:
            log.exception("画图失败")
            await self._safe_send(scope, "画不出来，等我再试试。")
            return False
        if isinstance(result, tuple):
            data, path = result
        else:
            data, path = result, ""
        if not data:
            return False
        try:
            await self.segment_sender(
                scope, [{"type": "image", "data": {"file": data}}]
            )
            if path:
                self.store.add_drawing(scope, "ai", prompt, path)
            log.info("画图已发：%s", prompt[:80])
            return True
        except Exception:
            log.exception("发送画图失败")
            return False

    async def _send_sticker(self, scope: str, query: str) -> bool:
        if self.sticker_book is None or self.segment_sender is None:
            return False
        try:
            data = await self.sticker_book.resolve(query)
            if not data:
                log.info("没找到合适表情包：%s", query)
                return False
            await self.segment_sender(
                scope, [{"type": "image", "data": {"file": data}}]
            )
            log.info("发表情包：%s", query)
            return True
        except Exception:
            log.exception("发表情包失败")
            return False

    def _split_messages(
        self, reply: str, target_messages: int | None = None
    ) -> list[str]:
        limit = self.cfg.qq.segment_chars
        max_segments = max(1, self.cfg.qq.max_segments)
        target = (
            max_segments
            if target_messages is None
            else max(1, min(target_messages, max_segments))
        )
        if target == 1 and len(reply) > limit * 2:
            target = 2
        parts: list[str] = []

        if MESSAGE_SEPARATOR in reply:
            parts = [
                clean_reply(part, self.persona.name)
                for part in reply.split(MESSAGE_SEPARATOR)
            ]
            parts = [part for part in parts if part and not is_skip(part)]
        else:
            lines = [
                clean_reply(line, self.persona.name) for line in reply.splitlines()
            ]
            lines = [line for line in lines if line]
            sentences = [
                clean_reply(sentence, self.persona.name)
                for sentence in re.split(r"(?<=[。！？!?…])", reply)
            ]
            sentences = [sentence for sentence in sentences if sentence]
            if 2 <= len(lines) <= max_segments and all(len(line) <= limit for line in lines):
                parts = lines
            elif (
                self.cfg.qq.auto_split_sentences
                and 2 <= len(sentences) <= max_segments
                and all(len(sentence) <= limit for sentence in sentences)
            ):
                parts = sentences
            elif self.cfg.qq.split_replies:
                parts = split_reply(reply, limit, max_segments)
            else:
                parts = [reply]

        if not parts:
            parts = [reply]

        if self.cfg.qq.split_replies:
            expanded: list[str] = []
            for part in parts:
                if len(part) > limit:
                    expanded.extend(split_reply(part, limit, max_segments))
                else:
                    expanded.append(part)
            parts = expanded

        parts = self._glue_emoji(parts)
        if target == 1:
            return [self._merge_parts(parts)] if len(parts) > 1 else parts
        if len(parts) > target:
            parts = parts[: target - 1] + [self._merge_parts(parts[target - 1:])]
        return [part for part in parts if part.strip()]

    def _dedupe_interjection(self, scope: str, parts: list[str]) -> list[str]:
        """连着三条都用“啊？/嗯…”起头，就成口癖了；这条把起头砍掉。"""
        if not parts or not scope:
            return parts
        try:
            recent = self.store.recent_messages(scope, 10)
        except Exception:
            return parts
        starts: list[str] = []
        for row in reversed(recent):
            if row["role"] != "bot":
                continue
            starts.append(str(row["content"] or "").strip())
            if len(starts) >= 2:
                break
        if len(starts) < 2:
            return parts
        if not all(INTERJECT_RE.match(item) for item in starts):
            return parts
        first = parts[0]
        stripped = INTERJECT_RE.sub("", first).strip()
        if not stripped:
            return parts[1:] or parts
        out = list(parts)
        out[0] = stripped
        return out

    def _dedupe_recent_emoji(self, scope: str, parts: list[str]) -> list[str]:

        """同一个 emoji 当句号用久了会像口癖；上一条刚用过，这条就去掉。"""
        if not parts or not scope:
            return parts
        try:
            recent = self.store.recent_messages(scope, 8)
        except Exception:
            return parts
        tail_re = re.compile(r"([🌀-🫿☀-➿])[︎️\ufe0f\s]*$")
        last = ""
        for row in reversed(recent):
            if row["role"] == "bot":
                last = str(row["content"] or "")
                break
        if not last:
            return parts
        match = tail_re.search(last)
        if not match:
            return parts
        emoji = match.group(1)
        out = list(parts)
        for index in range(len(out) - 1, -1, -1):
            hit = tail_re.search(out[index])
            if not hit or hit.group(1) != emoji:
                continue
            stripped = tail_re.sub("", out[index]).strip()
            if stripped:
                out[index] = stripped
            break
        return out

    @staticmethod
    def _dedupe_emoji_tail(parts: list[str]) -> list[str]:
        """同一条里连着重复的 emoji 收成一个；同一个 emoji 只在最后一条收尾。"""
        if not parts:
            return parts
        run_re = re.compile(r"([🌀-🫿☀-➿])[︎️\ufe0f\s]*(?:\1[︎️\ufe0f\s]*)+")
        tail_re = re.compile(r"([🌀-🫿☀-➿])[︎️\ufe0f\s]*$")
        cleaned = [run_re.sub(r"\1", part) for part in parts]
        tails: dict[str, list[int]] = {}
        for index, part in enumerate(cleaned):
            match = tail_re.search(part)
            if match:
                tails.setdefault(match.group(1), []).append(index)
        for indexes in tails.values():
            if len(indexes) < 2:
                continue
            for index in indexes[:-1]:
                stripped = tail_re.sub("", cleaned[index]).strip()
                if stripped:
                    cleaned[index] = stripped
        result = [part for part in cleaned if part.strip()]
        return result or parts

    @staticmethod
    def _glue_emoji(parts: list[str]) -> list[str]:
        """别让一个 emoji 单独成一条消息，粘到相邻的文字上。"""
        out: list[str] = []
        pending = ""
        for part in parts:
            if not re.search(r"[0-9A-Za-z\u4e00-\u9fff]", part):
                if out:
                    out[-1] += part
                else:
                    pending += part
                continue
            out.append(pending + part)
            pending = ""
        if pending and out:
            out[-1] += pending
        elif pending:
            return [pending]
        return out

    @staticmethod
    def _merge_parts(parts: list[str]) -> str:
        merged = ""
        for part in parts:
            if merged and not merged.endswith(("。", "！", "？", "!", "?", "…", "，", ",")):
                merged += "，"
            merged += part
        return merged

    async def _safe_send(self, scope: str, text: str) -> tuple[bool, str]:
        try:
            result = await self.sender(scope, text)
            message_id = str(result) if result else ""
            return True, message_id
        except Exception as exc:
            log.error("发送消息失败（%s）：%s", scope, exc)
            return False, ""

    # ------------------------------------------------------------------- status

    async def wait_idle(self, scope: str, timeout: float = 180.0) -> None:
        """等某个会话把队列里的消息都处理完（主要给本地试聊用）。"""
        deadline = time.time() + timeout
        while time.time() < deadline:
            task = self._workers.get(scope)
            if (task is None or task.done()) and not self._queues.get(scope):
                return
            await asyncio.sleep(0.1)

    def status(self) -> dict[str, object]:
        return {
            "name": self.persona.name,
            "mood": self.persona.mood_label(),
            "mood_raw": {
                k: round(float(v), 2)
                for k, v in self.persona.mood.items()
                if k != "updated"
            },
            "traits": {k: round(v, 2) for k, v in self.persona.traits.items()},
            "interests": {
                k: round(v, 2)
                for k, v in sorted(
                    self.persona.interests.items(), key=lambda item: item[1], reverse=True
                )[:8]
            },
            "style_notes": [n["text"] for n in self.persona.style_notes[-8:]],
            "narrative": self.persona.self_narrative,
            "replies": self.reply_count,
            "skips": self.skip_count,
            "errors": self.error_count,
            "db": self.store.stats(),
        }

    async def close(self) -> None:
        for task in list(self._workers.values()):
            task.cancel()
        if self._workers:
            await asyncio.gather(*self._workers.values(), return_exceptions=True)
        self._workers.clear()
        self.persona.save()
