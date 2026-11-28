from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import random
import re
import time
from typing import Any
from .browser import BrowserAgent
from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .onebot import OneBotClient, OneBotError
from .persona import Persona
from .profiles import profile_text
from .scenes import SceneNotes
from .reasoning import TASK as TASK_REASONING
from .social import Social
from .util import in_quiet_hours, jaccard, tokenize

log = logging.getLogger("share")

RESULT_RE = re.compile(
    r"^\d+\.\s*(.+?)\n\s*(https?://\S+)\n\s*(.*?)$", re.MULTILINE
)
BILI_RE = re.compile(r"bilibili\.com/(?:[a-z]{2}/)?video/(BV[0-9A-Za-z]+)")
INTEREST_TEMPLATES = (
    "{topic} 搞笑",
    "{topic} 梗",
    "{topic} 名场面",
    "{topic} 有意思的事",
)


class GroupShare:
    """自己找有意思的东西，按群/好友画像和限流发出去。"""

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        client: OneBotClient,
        browser: BrowserAgent | None,
        social: Social | None,
        engine: Any = None,
    ) -> None:
        self.cfg = cfg.share
        self.store = store
        self.persona = persona
        self.llm = llm
        self.client = client
        self.browser = browser
        self.social = social
        self.engine = engine
        self.scenes = SceneNotes(cfg.root)
        self.root = cfg.root / "data" / "share"
        self.image_dir = self.root / "images"
        try:
            self.image_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # --------------------------------------------------------------- scheduler

    async def run_scheduler(self) -> None:
        if not self.cfg.enabled:
            log.info("分享已关闭")
            return
        if self.browser is None:
            log.info("分享需要浏览器，已跳过")
            return
        log.info(
            "分享调度已启动：每个群每天最多 %d 条、间隔 %d 分钟；每个好友每天最多 %d 条",
            self.cfg.daily_limit_per_group,
            self.cfg.min_interval_minutes,
            self.cfg.friend_daily_limit if self.cfg.friend_enabled else 0,
        )
        await asyncio.sleep(45)
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("分享检查出错")
            await asyncio.sleep(300)

    async def tick(self) -> None:
        if not self.cfg.enabled or self.browser is None:
            return
        if in_quiet_hours(self.cfg.quiet_hours):
            return
        if self.persona.mood["irritation"] > 0.75:
            return
        if random.random() > self._chance():
            return
        target = await self._pick_target()
        if target is None:
            return
        kind, scope, profile = target
        item = await self._make_item(scope, profile, kind)
        if not item:
            return

        try:
            sent = await self._deliver(scope, item)
        except OneBotError as exc:
            log.warning("分享发送失败（%s）：%s", scope, exc)
            return
        if sent:
            self._mark_sent(scope, item, kind)

    # ------------------------------------------------------------------ limits

    def _chance(self) -> float:
        return 0.3 + float(self.persona.traits.get("playfulness", 0.6)) * 0.3

    def _eligible_groups(self) -> list[str]:
        now = time.time()
        day = time.strftime("%Y-%m-%d")
        result: list[str] = []
        for scope in self.store.active_group_scopes(self.cfg.active_days):
            gid = scope.partition(":")[2]
            if not gid:
                continue
            try:
                count = int(self.store.get_kv(f"share_count:{gid}:{day}", "0") or 0)
                last = float(self.store.get_kv(f"share_last:{gid}", "0") or 0)
            except ValueError:
                count, last = 0, 0.0
            if count >= self.cfg.daily_limit_per_group:
                continue
            if now - last < self.cfg.min_interval_minutes * 60:
                continue
            last_msg = self.store.scope_last_ts(scope)
            if last_msg and now - last_msg < self.cfg.active_window_minutes * 60:
                continue
            profile = self.store.get_profile(scope)
            if profile and (profile.get("data") or {}).get("share_ok") is False:
                continue
            result.append(scope)
        return result

    async def _eligible_friends(
        self, friends: set[str] | None = None
    ) -> list[tuple[str, dict[str, Any]]]:
        if not self.cfg.friend_enabled:
            return []
        now = time.time()
        day = time.strftime("%Y-%m-%d")
        result: list[tuple[str, dict[str, Any]]] = []
        for user in self.store.proactive_candidates(
            self.cfg.friend_min_affinity, self.cfg.active_days
        ):
            uid = str(user.get("user_id") or "")
            if not uid:
                continue
            if friends is not None and uid not in friends:
                continue
            scope = f"private:{uid}"
            if self.store.scope_last_ts(scope) <= 0:
                continue
            profile = self.store.get_profile(f"user:{uid}")
            data = (profile or {}).get("data") or {}
            if not profile or (
                not profile.get("summary")
                and not data.get("likes")
                and not data.get("share_topics")
            ):
                continue
            if data.get("proactive_ok") is False:
                continue
            try:
                count = int(
                    self.store.get_kv(f"friend_share_count:{uid}:{day}", "0") or 0
                )
                last = float(
                    self.store.get_kv(f"friend_share_last:{uid}", "0") or 0
                )
            except ValueError:
                count, last = 0, 0.0
            if count >= self.cfg.friend_daily_limit:
                continue
            if now - last < self.cfg.friend_min_interval_minutes * 60:
                continue
            if now - self.store.scope_last_ts(scope) < self.cfg.active_window_minutes * 60:
                continue
            result.append((uid, profile))
        return result

    async def _pick_target(self) -> tuple[str, str, dict[str, Any] | None] | None:
        friends: set[str] | None = None
        if self.client is not None:
            try:
                friends = await self.client.get_friends()
            except Exception:
                friends = set()
        options: list[tuple[str, str, dict[str, Any] | None]] = [
            ("group", scope, self.store.get_profile(scope))
            for scope in self._eligible_groups()
        ]
        options.extend(
            ("friend", f"private:{uid}", profile)
            for uid, profile in await self._eligible_friends(friends)
        )
        if not options:
            return None
        return self._pick_by_profile(options)

    def _interest_text(self) -> str:
        interests = self.persona.interests or {}
        top = sorted(
            ((str(k), float(v)) for k, v in interests.items()),
            key=lambda item: -item[1],
        )[:6]
        bits = [name for name, _ in top]
        bits.append(self.persona.mood_label())
        return "、".join(bits)

    def _pick_by_profile(
        self, options: list[tuple[str, str, dict[str, Any] | None]]
    ) -> tuple[str, str, dict[str, Any] | None]:
        """挑最接得住她这份兴趣的人：画像越像，越容易被选中。"""
        try:
            rows = self.store.similar_profiles(self._interest_text(), limit=80)
        except Exception:
            rows = []
        scores = {str(row["subject"]): float(row["score"]) for row in rows}

        def score_of(kind: str, scope: str) -> float:
            if kind == "group":
                return scores.get(scope, 0.0)
            return scores.get(f"user:{scope.partition(':')[2]}", 0.0)

        ranked = sorted(
            options, key=lambda item: score_of(item[0], item[1]), reverse=True
        )
        if score_of(ranked[0][0], ranked[0][1]) < 0.35:
            return random.choice(options)
        if random.random() < 0.3:
            return random.choice(options)
        top = ranked[:4]
        weights = [max(0.01, score_of(kind, scope)) for kind, scope, _ in top]
        return random.choices(top, weights=weights, k=1)[0]

    def _mark_sent(
        self, scope: str, item: dict[str, Any], kind: str
    ) -> None:
        day = time.strftime("%Y-%m-%d")
        text = item.get("log", "")[:180]
        self.store.add_message(
            scope,
            self.client.self_id or "0",
            self.persona.name,
            "bot",
            text,
        )
        self.store.add_sent_note(
            scope,
            text,
            "好友分享/找话题" if kind == "friend" else "群分享",
        )
        if kind == "friend":
            uid = scope.partition(":")[2]
            self.store.bump_kv(f"friend_share_count:{uid}:{day}", 1)
            self.store.set_kv(f"friend_share_last:{uid}", time.time())
            user = self.store.get_user(uid) or {}
            name = str(user.get("nickname") or uid)
            self.store.add_memory(
                f"今天给{name}发了个好玩的：{text}",
                kind="episode",
                subject="self",
                scope=None,
                importance=0.6,
                source="share",
            )
            self.persona.record("share", f"好友分享：{text[:60]}")
            log.info("好友分享已发（%s）：%s", name, text)
            return

        gid = scope.partition(":")[2]
        self.store.bump_kv(f"share_count:{gid}:{day}", 1)
        self.store.set_kv(f"share_last:{gid}", time.time())
        self.store.add_memory(
            f"今天往群里丢了个好玩的：{text}",
            kind="episode",
            subject="self",
            scope=None,
            importance=0.6,
            source="share",
        )
        self.persona.record("share", f"群分享：{text[:60]}")
        log.info("群分享已发（%s）：%s", gid, text)

    # -------------------------------------------------------------- generation

    def _profile_topics(self, profile: dict[str, Any] | None) -> list[str]:
        data = (profile or {}).get("data") or {}
        topics = list(data.get("share_topics") or []) + list(data.get("likes") or [])
        topics.append(str((profile or {}).get("summary") or ""))
        return [str(item)[:40] for item in topics if str(item).strip()]

    def _browse_pool(
        self, profile: dict[str, Any] | None = None, topic: str = ""
    ) -> list[dict[str, Any]]:
        """只从她真看过/做过的东西里挑，不现搜。"""
        now = time.time()
        pool: list[dict[str, Any]] = []
        seen_raw = self.store.get_kv("shared_seen", "{}")
        try:
            import json as _json

            seen = _json.loads(seen_raw or "{}")
        except Exception:
            seen = {}
        if not isinstance(seen, dict):
            seen = {}

        def is_seen(key: str) -> bool:
            ts = float(seen.get(key) or 0)
            return now - ts < 7 * 86400

        rows = self.store.conn.execute(
            "SELECT text, source, created_at FROM memories"
            " WHERE created_at > ? AND source IN ('life','diary','draw')"
            " ORDER BY created_at DESC LIMIT 60",
            (now - 3 * 86400,),
        ).fetchall()
        for row in rows:
            text = str(row["text"] or "").strip()
            if len(text) < 12:
                continue
            if text.startswith("今天我给自己安排的") or "token" in text:
                continue
            key = hashlib.md5(text[:60].encode("utf-8")).hexdigest()
            if is_seen(key):
                continue
            url_match = re.search(r"https?://\S+", text)
            url = url_match.group(0).rstrip("，。；、）)】]") if url_match else ""
            if not url:
                # 没有链接就没有真正能转的东西，宁可这次不发
                continue
            pool.append(
                {
                    "title": text[:80],
                    "url": url,
                    "snippet": text[:200],
                    "source": str(row["source"] or ""),
                    "pool_key": key,
                    "ts": float(row["created_at"] or 0),
                }
            )

        for hl in self.store.recent_highlights(days=3, limit=10):
            if hl.get("told_at"):
                # 已经在聊天里讲过的故事，不再拿去分享
                continue
            story = str(hl.get("detail") or "").strip()
            if len(story) < 12:
                continue
            key = "hl:" + hashlib.md5(
                (str(hl.get("title") or "") + story).encode("utf-8")
            ).hexdigest()
            if is_seen(key):
                continue
            pool.append(
                {
                    "title": str(hl.get("title") or "")[:80],
                    "url": str(hl.get("url") or ""),
                    "snippet": story[:200],
                    "source": "highlight",
                    "pool_key": key,
                    "ts": float(hl.get("ts") or 0),
                }
            )

        topics = self._profile_topics(profile)
        profile_tokens = set(tokenize(" ".join(topics)))
        persona_tokens = set(tokenize(" ".join(self.persona.interests.keys())))
        hint = (topic or "").strip()
        scored: list[tuple[float, dict[str, Any]]] = []
        for item in pool:
            tokens = set(tokenize(item["title"] + " " + item["snippet"]))
            score = (
                len(tokens & profile_tokens) * 2.0
                + len(tokens & persona_tokens) * 0.6
                + min(1.0, len(item["title"]) / 60)
            )
            if hint and hint[:4] in (item["title"] + item["snippet"]):
                score += 2.0
            scored.append((score, item))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        out: list[dict[str, Any]] = []
        used: set[str] = set()
        for _, item in scored:
            key = item["pool_key"]
            if key in used:
                continue
            used.add(key)
            out.append(item)
            if len(out) >= 8:
                break
        return out

    def _mark_shared(self, item: dict[str, Any]) -> None:
        key = str(item.get("pool_key") or "")
        if not key:
            return
        try:
            import json as _json

            seen = _json.loads(self.store.get_kv("shared_seen", "{}") or "{}")
        except Exception:
            seen = {}
        if not isinstance(seen, dict):
            seen = {}
        seen[key] = time.time()
        top = sorted(seen.items(), key=lambda pair: -float(pair[1]))[:300]
        self.store.set_kv("shared_seen", _json.dumps(dict(top), ensure_ascii=False))

    async def _make_item(
        self,
        scope: str,
        profile: dict[str, Any] | None,
        kind: str,
        topic: str = "",
    ) -> dict[str, Any] | None:
        candidates = self._browse_pool(profile, topic=topic)
        if not candidates:
            return None

        picks = "\n".join(
            f"{index}. {'[故事] ' if item.get('source') == 'highlight' else ''}"
            f"{item['title'][:80]}\n   {item['url']}\n   {item['snippet'][:150]}"
            for index, item in enumerate(candidates[:8])
        )
        interests = "、".join(
            topic
            for topic, _ in sorted(
                self.persona.interests.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:8]
        ) or "游戏、动画、代码"
        if kind == "friend":
            uid = scope.partition(":")[2]
            user_row = self.store.get_user(uid) or {}
            name = str(user_row.get("nickname") or uid)
            target = f"你要发给：{name}（QQ私聊）"
            profile_block = f"【你对他的人物画像】\n{profile_text(profile)}"
            criteria = (
                "挑一个他确实会在意、你也觉得有意思的。先看画像：他喜欢什么、烦什么，"
                "完全不搭的宁可不发；"
            )
            style = (
                "像朋友随手把链接丢过去：一句“这个笑死”“你看这个”“刚刷到的”就够了。"
                "不要概括内容、不要点评、不要写观后感，也不要写“分享一个”“看到这个想起你”这种套话。"
            )
        else:
            target = "你要丢到：这个群"
            profile_block = f"【你对这个群的画像】\n{profile_text(profile)}"
            criteria = (
                "挑一个你自己真觉得有意思、也适合这个群的。先看群画像："
                "他们平时接什么话题、烦什么，不合口味的宁可不发；"
            )
            style = (
                "像随手往群里丢个链接/图：一句“这个笑死”“你看这个”就够了，不是发公告。"
                "不要概括内容、不要点评、不要写观后感，也不要写“分享一个”“给大家看看”。"
            )

        system = (
            f"你是{self.persona.name}。你在翻自己今天看到/做过的东西，"
            "挑一件真心觉得有意思的发出去。"
            + chr(10)
            + TASK_REASONING
            + chr(10)
            + "只输出一个 JSON 对象，不要解释。"
        )
        user = f"""你最近在意：{interests}
现在心情：{self.persona.mood_label()}
{target}

{profile_block}

{self.scenes.block("sharing", "别人丢梗图/链接时该说什么样的话（只学方向，不学句式）")}

【刷到的内容】
{picks}

{criteria}
- 只从【刷到的内容】里挑，不要自己另找话题；
- 优先游戏、动画、代码、梗、动物、自己今天做的事；
- 跳过广告、政治、地域黑、性别对立、荤段子、恐怖血腥、悲剧、明星八卦；
- 如果一个都不觉得有意思，pick 给 -1，不要硬找。

{style}
message 只写一句随手的话，最多 25 字；可以就是“这个笑死”“刚刷到的，你看”“你看这个”。
不要复述标题/内容，不要总结、不要点评、不要引申道理，也不用解释为什么有意思。
如果实在只想丢链接、不想说话，message 给空字符串。

输出 JSON：
{{
  "pick": 0,
  "type": "固定写 text",
  "message": "最多 25 字的随口一句；不想说就给空字符串",
  "reason": "为什么觉得有意思，20字以内"
}}"""
        try:
            data: dict[str, Any] = await self.llm.chat_json(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                temperature=0.85,
                max_tokens=700,
            )
        except LLMError as exc:
            log.warning("分享挑选失败：%s", exc)
            return None

        try:
            pick = int(data.get("pick", -1))
        except (TypeError, ValueError):
            return None
        if pick < 0 or pick >= len(candidates):
            return None

        candidate = candidates[pick]
        kind = str(data.get("type") or "text").strip().lower()
        if kind not in {"text", "image", "video"}:
            kind = "text"
        message = str(data.get("message") or "").strip()[:220]
        message = self._shorten_share(message)
        if self.engine is not None and message:
            try:
                message = await self.engine._deai(message, scope)
                message = await self.engine._humanize(message, scope)
            except Exception:
                log.debug("分享文案自检失败", exc_info=True)
        message = self._shorten_share(message)
        if kind == "video":
            # 直接发网页链接，不把网页地址塞进 video 段；QQ 会把网页当视频文件，播放器报格式错误
            kind = "text"

        if kind == "image":
            kind = "text"

        url = self._clean_url(str(candidate.get("url") or ""))
        is_story = str(candidate.get("source") or "") == "highlight"
        if not url and not is_story:
            return None
        if message and self._looks_like_review(message):
            log.info("分享文案还是像概括，丢掉这句：%s", message[:40])
            message = ""
        if is_story:
            story = str(candidate.get("snippet") or "").strip()
            if not story:
                return None
            if url:
                # 有链接就只丢短引子 + 链接，不再把整段故事复述一遍
                body = message
            else:
                body = (message + chr(10) + story).strip() if message else story
        else:
            body = message
        if not body and not url:
            return None
        segments = self._text_segments(body)
        if url and "http" not in body:
            segments.append({"type": "text", "data": {"text": url}})
            fallback = (body + chr(10) + url).strip()
        else:
            fallback = body
        return {
            "segments": segments,
            "fallback": fallback,
            "log": f"{body} {url}".strip(),
            "kind": "text",
            "pool_key": str(candidate.get("pool_key") or ""),
        }

    async def _make_image_item(
        self,
        data: dict[str, Any],
        message: str,
        candidate: dict[str, str],
        reason: str,
    ) -> dict[str, Any] | None:
        if self.social is None:
            return None
        query = str(data.get("image_query") or candidate["title"] or "").strip()[:80]
        if not query:
            return None
        image = await self.social.fetch_image_b64(query)
        if not image:
            return None
        self._save_image(image)
        segments = self._text_segments(message)
        segments.append({"type": "image", "data": {"file": image}})
        return {
            "segments": segments,
            "fallback": message,
            "log": f"[图] {message}（{reason}）",
            "kind": "image",
        }

    @staticmethod
    def _shorten_share(text: str) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        # 只留第一句，后面的“不过/我认/说到底”基本都是观后感
        first = re.split(r"(?<=[。！？!?])", text, maxsplit=1)[0]
        first = re.split(r"不过|但是|说到底|本质上|我认|这说法", first, maxsplit=1)[0]
        return first.strip(" ，,。.")[:40]

    @staticmethod
    def _looks_like_review(text: str) -> bool:
        return bool(
            re.search(
                r"(我认|说到底|本质上|这说法|门一直|而已|值得|推荐|"
                r"换句话说|总的来说|总结一下|能学到|有什么价值|"
                r"标题写|点开是|点进去是|看了个|讲的是|"
                r"刷到.{0,6}(说|讲|是)|翻到.{0,6}(说|讲|是))",
                text,
            )
        )

    def _save_image(self, encoded: str) -> None:
        raw = encoded.split("base64://", 1)[-1]
        try:
            blob = base64.b64decode(raw)
        except Exception:
            return
        name = hashlib.sha1(blob).hexdigest()[:16] + ".jpg"
        try:
            (self.image_dir / name).write_bytes(blob)
            files = sorted(
                self.image_dir.glob("*.jpg"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            for old in files[40:]:
                old.unlink(missing_ok=True)
        except OSError:
            log.debug("分享图片保存失败", exc_info=True)

    @staticmethod
    def _clean_url(url: str) -> str:
        url = (url or "").strip()
        match = BILI_RE.search(url)
        if match:
            return f"https://www.bilibili.com/video/{match.group(1)}/"
        return url

    @staticmethod
    def _text_segments(message: str) -> list[dict[str, Any]]:
        message = (message or "").strip()
        if not message:
            return []
        parts = [part.strip() for part in message.split("|||") if part.strip()]
        if not parts:
            return []
        return [
            {"type": "text", "data": {"text": part[:180]}}
            for part in parts[:2]
        ]

    async def _search_candidates(
        self, profile: dict[str, Any] | None = None, topic: str = ""
    ) -> list[dict[str, str]]:
        queries: list[str] = []
        topic = (topic or "").strip()
        if topic:
            for suffix in ("梗", "搞笑", "有意思"):
                queries.append(f"{topic[:30]} {suffix}")
        queries.extend(self.cfg.queries)
        data = (profile or {}).get("data") or {}
        topics = data.get("share_topics") or data.get("likes") or []
        for topic in topics:
            queries.append(f"{str(topic)[:20]} 搞笑")
        top = sorted(
            self.persona.interests.items(), key=lambda item: item[1], reverse=True
        )[:5]
        for topic, _ in top:
            template = random.choice(INTEREST_TEMPLATES)
            queries.append(template.format(topic=topic))
            for keyword in self.persona.interest_keywords.get(topic, [])[:2]:
                queries.append(f"{keyword} 搞笑")
        random.shuffle(queries)

        for query in (queries[:4] if topic else queries[:3]):
            try:
                text = await self.browser.execute(
                    "browser_search", {"query": query}
                )
            except Exception:
                log.debug("群分享搜索失败：%s", query, exc_info=True)
                continue
            candidates = [
                {"title": title.strip(), "url": url.strip(), "snippet": snippet.strip()}
                for title, url, snippet in RESULT_RE.findall(text or "")
                if url.startswith("http")
            ]
            if len(candidates) >= 2:
                return candidates
        return []

    async def _deliver(self, scope: str, item: dict[str, Any]) -> bool:
        try:
            message_id = await self.client.send_segments(scope, item["segments"])
            if message_id:
                self._mark_shared(item)
                return True
        except Exception:
            log.info("富消息发送失败，准备退回文字")
        fallback = str(item.get("fallback") or "").strip()
        if not fallback:
            return False
        message_id = await self.client.send_text(scope, fallback)
        if message_id:
            self._mark_shared(item)
        return bool(message_id)
