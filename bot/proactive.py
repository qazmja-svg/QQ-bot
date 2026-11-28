from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from typing import Any, Awaitable, Callable

from .chat import ChatEngine
from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona
from .prompt import render_transcript
from .reasoning import TASK as TASK_REASONING
from .util import clamp, friendly_time, in_quiet_hours, jaccard, tokenize

log = logging.getLogger("proactive")

PROMISE_RULES = """【承诺跟进规则】
- 你刚才答应对方去做一件事，现在主动回报，不要等他问。
- 直接说结果，不要复述对方的要求，也不要解释“我来跟进一下”。
- 有【刚查到的资料】就只根据资料说结果；资料里没有的不要补。
- 没有资料、或者你其实没做，就照实说没弄成/没查到，一句话就够；不要编日期、比分、名字。
- 只回报这件事，不要把之后的闲聊扯进来，也别评价对方几点睡、在干嘛；除非对方已经问过这件事。
- 别用固定的抱歉/汇报句式，按你们当时聊天的语气说。
- 对方让你翻记录/找设定时，直接贴出找到的关键原话或结论，不要只说“翻完了”。
- 如果记录里“你最后发”比“他最后回”晚，就是他还没回；照实说还没回，不要编他说了什么。
- 1~2句，像随手发的一条消息；不要用“在吗”开头。"""

REQUEST_RE = re.compile(
    r"(帮我|给我|替我|你去|查一?下|找一?下|做一?下|看看|看一下|"
    r"弄一?下|整理|搜一?下|下载|写一?个|改一?下|试一?下|"
    r"翻一?下|翻|画一?下|复制|读一?下|读|发我|发一?下|"
    r"记一?下|记住|转发|发给他|发给她|发给)"
)
PROMISE_RE = re.compile(
    r"(我去|我来|我帮|等我|稍等|稍后|马上|一会儿|等会|等会儿|回头|"
    r"我待会|我回头|这就(?:去|弄|查|看|做|画|写)|"
    r"我(?:看|找|查|翻|弄|做|画|写|试|整理|处理|搞|发|对)"
    r"(?:一下|下|一遍|个|张|完|好|给你|你)?|"
    r"(?:弄好|画好|查好|找好|对好|翻完|查完|看完|弄完|做完)"
    r"(?:了)?(?:给|发|贴)?你?|"
    r"给你(?:发|找|查|弄|画|贴)|贴给你|贴过来|发给你|"
    r"快了|这就好|马上就好|正在(?:看|找|查|翻|弄|做|画|写|对|整理|处理|搞|发))"
)
SHORT_ACK_RE = re.compile(r"\s*(好|行|可以|收到|嗯|成|好嘞|行吧)[。！!，,\s]*")
RESULT_RE = re.compile(
    r"(好了|弄完|做完|找到|查到|结果|搞定|已经|没找到|没查到|不行|失败|"
    r"没法|不是一回事|没收到|没看到|没弄成|没弄完|重发)"
)
ASK_RE = re.compile(r"(做完|弄完|好了吗|好了没|结果|怎么样|查到|找到|弄好)")
VAGUE_REQUEST_RE = re.compile(
    r"^(帮我|给我|替我|麻烦你|你)?\s*"
    r"(看看|看一下|看下|瞧瞧|发我|发一下|弄一下|弄下|试试|试一下|搞一下|来一下)"
    r"[。！？!?，,\s]*$"
)
PROMISE_MAX_LATE = 2 * 3600
PROMISE_MAX_AGE = 12 * 3600
OPEN_ENDED_RE = re.compile(
    r"((?:看到|刷到|遇到|发现).{0,10}(?:好玩的|有意思|有趣的).{0,10}"
    r"(?:给我|告诉我|发我|转述|说一声|吱一声)|"
    r"留意.{0,8}(?:好玩|有意思|有趣)|"
    r"有(?:好玩的|有意思的|有趣的).{0,8}(?:发|说|告诉))"
)
RESOLVED_RE = re.compile(
    r"(查到了|找到了|看完了|画好了|弄好了|做完了|翻到了|发给你了|发你了|"
    r"已经发了|给你发了|弄完了|看过了|对好了|整理好了)"
)
OFFER_RE = re.compile(
    r"(要么|要不要|想不想|我给你|我借你|我送你|我有(?:个|一|张)?)"
)
DEFER_RE = re.compile(
    r"(给就来|给了就|有(?:了)?账号就|等你给|你给|你装|你弄|你发|你弄好|你装好|"
    r"卡住.{0,6}喊我|喊我|叫我|吱一声|告诉我|跟我说|你搞|你去)"
)
BACKFILL_RE = re.compile(
    r"(等我|稍等|马上|这就(?:去|弄|查|看|做|画|写)|一会儿|等会儿|等会|回头|"
    r"我这就|正在(?:看|找|查|翻|弄|做|画|写)|快了|"
    r"(?:弄好|查好|画好|找好).{0,6}(?:发|贴|给)你)"
)

def _same_request(left: str, right: str) -> bool:
    left_tokens = set(tokenize(left))
    right_tokens = set(tokenize(right))
    if not left_tokens or not right_tokens:
        return left.strip() == right.strip()
    return jaccard(left_tokens, right_tokens) >= 0.7


def _is_task_request(text: str) -> bool:
    text = (text or "").strip()
    if not text:
        return False
    if OFFER_RE.search(text):
        return False
    return bool(REQUEST_RE.search(text))


class Proactive:
    """根据性格、心情和关系，决定何时主动发消息、何时补一句。"""

    POLICY_KEYS = (
        "base_interval_minutes",
        "min_interval_minutes",
        "max_interval_minutes",
        "followup_chance",
        "daily_limit",
        "target_affinity",
    )

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        engine: ChatEngine,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.persona = persona
        self.llm = llm
        self.engine = engine
        self.share: Any | None = None
        self.friend_check: Callable[[str], Awaitable[bool]] | None = None
        self._policy_path = cfg.root / "data" / "proactive_policy.json"
        self._policy_mtime = -1.0
        self._refresh_policy()
        from .approvals import Approvals

        owner_id = str(min(cfg.qq.admins, key=str)) if cfg.qq.admins else ""
        self.approvals = Approvals(
            store, engine, owner_id, on_approve=self._approve_request
        )

    def _refresh_policy(self) -> None:
        """调参器写了新参数就热加载；没文件就用 config.toml 的值。"""
        try:
            mtime = self._policy_path.stat().st_mtime
        except OSError:
            return
        if mtime == self._policy_mtime:
            return
        self._policy_mtime = mtime
        try:
            data = json.loads(self._policy_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        if not isinstance(data, dict):
            return
        p = self.cfg.proactive
        for key in self.POLICY_KEYS:
            if key not in data:
                continue
            try:
                if key in {"followup_chance", "target_affinity"}:
                    value: float | int = clamp(float(data[key]), 0.0, 1.0)
                else:
                    value = int(data[key])
            except (TypeError, ValueError):
                continue
            if key == "base_interval_minutes":
                value = max(10, min(value, 10080))
            elif key in {"min_interval_minutes", "max_interval_minutes"}:
                value = max(5, min(value, 20160))
            elif key == "daily_limit":
                value = max(0, min(value, 100))
            setattr(p, key, value)
        if p.max_interval_minutes < p.min_interval_minutes:
            p.max_interval_minutes = p.min_interval_minutes
        log.info(
            "主动消息参数：间隔 %d~%d 分钟（基础 %d），补话 %.2f，每天最多 %d",
            p.min_interval_minutes,
            p.max_interval_minutes,
            p.base_interval_minutes,
            p.followup_chance,
            p.daily_limit,
        )

    def _policy_snapshot(self) -> dict[str, Any]:
        p = self.cfg.proactive
        return {key: getattr(p, key) for key in self.POLICY_KEYS}

    async def handle_owner_reply(self, text: str) -> bool:
        return await self.approvals.handle_owner_reply(text)

    async def _approve_request(self, item: dict[str, Any]) -> bool:
        """主人点头后，把别人的请求变成一条真正的承诺。"""
        request = str(item.get("request") or "")
        reply = str(item.get("reply") or "")
        scope = str(item.get("scope") or "")
        if not request or not scope:
            return False
        commitments = getattr(self.engine, "commitments", None)
        if commitments is not None:
            combined = f"{request} {reply}".strip()
            recent_rows: list[dict[str, Any]] = []
            try:
                recent_rows = self.store.recent_messages(scope, 12)
            except Exception:
                recent_rows = []
            context = [
                f"{'你' if row.get('role') == 'bot' else '对方'}："
                f"{str(row.get('content') or '')[:60]}"
                for row in recent_rows[:-1]
            ]
            try:
                task = await commitments.classify(combined, context=context)
            except Exception:
                task = None
            # 回复里常会写清具体动作（“我去点作者信息看看”），但请求本身
            # 可能只有“你去看”；这时用最近消息里的链接把目标补具体。
            from .commitments import URL_RE

            urls: list[str] = []
            for row in recent_rows:
                urls.extend(URL_RE.findall(str(row.get("content") or "")))
            if (
                task is not None
                and task.get("intent") in ("read", "book")
                and not str(task.get("target") or "").startswith("http")
                and urls
            ):
                task["intent"] = "read"
                task["target"] = urls[0]
            if task is None and urls and re.search(
                r"(看看|看一下|点|查|翻|读)", combined
            ):
                task = {
                    "intent": "read",
                    "target": urls[0],
                    "instruction": combined[:300],
                }
            if task is not None:
                commitments.create(
                    scope, str(item.get("user_id") or ""), task
                )
                log.info("主人已同意，转成可验证任务：%s", request[:60])
                return True
        promises = self._load_promises()
        now = time.time()
        promises.append(
            {
                "scope": scope,
                "request": request[:300],
                "reply": reply[:300],
                "user_id": str(item.get("user_id") or ""),
                "created": now,
                "due": now + 5,
                "urgent": False,
                "status": "pending",
                "action": self._promise_action(request, reply),
                "updated": now,
                "attempts": 0,
                "approved": True,
            }
        )
        self._save_promises(promises)
        log.info("主人已同意，转成承诺：%s", request[:60])
        return True

    async def run_scheduler(self) -> None:
        p = self.cfg.proactive
        if not p.enabled:
            log.info("主动消息已关闭；承诺跟进仍运行")
        else:
            log.info(
                "主动消息调度已启动：目标好感度 %.2f，基础间隔 %d 分钟，每天最多 %d 条",
                p.target_affinity,
                p.base_interval_minutes,
                p.daily_limit,
            )
        await asyncio.sleep(15)  # 等 OneBot 先连上，避免启动时抢跑
        self._backfill_promises()
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("主动消息检查出错")
            await asyncio.sleep(60)

    async def promise_loop(self) -> None:
        """承诺跟进单独跑，避免被主动消息/浏览器任务拖住。"""
        log.info("承诺跟进独立调度已启动")
        await asyncio.sleep(20)
        while True:
            try:
                await self._check_promises()
                await self.approvals.notify()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("承诺跟进检查出错")
            await asyncio.sleep(30)

    async def tick(self) -> None:
        p = self.cfg.proactive
        try:
            from .body import Body

            if Body(self.store, self.cfg).asleep:
                return
        except Exception:
            pass
        await self._check_promises()
        if in_quiet_hours(p.quiet_hours):
            return
        if not p.enabled:
            return
        if self.persona.mood["irritation"] > 0.72:
            return
        candidates = self.store.proactive_candidates(
            p.target_affinity, p.active_days
        )
        candidates.sort(key=self._urge, reverse=True)
        for user in candidates[:8]:
            if str(user.get("user_id")) in self.cfg.qq.ignore_users:
                continue
            try:
                await self._consider(user)
            except LLMError as exc:
                log.warning(
                    "主动消息生成失败（%s）：%s", user.get("nickname"), exc
                )
            except Exception:
                log.exception("主动消息处理失败（%s）", user.get("user_id"))

    # --------------------------------------------------------------- promises

    def note_promise(
        self, scope: str, reply: str, user_id: str | None = None
    ) -> None:
        """她说“我去做/等我一下”时记下来，过几分钟主动回报。"""
        p = self.cfg.proactive
        if not p.promise_enabled or not scope or not reply:
            return
        if reply.strip().startswith("[SKIP]"):
            return
        recent = self.store.recent_messages(scope, 30)
        user_items = [
            (str(m["content"]).strip(), float(m.get("ts") or 0))
            for m in recent
            if m["role"] == "user" and str(m["content"]).strip()
        ]
        if not user_items:
            return
        last_user = user_items[-1][0]
        request = last_user
        # 只在“上一句像请求、这一句只是应一声”时回看一条；
        # 不能一路往回翻旧请求，否则群里随口一句也会被当成任务。
        if len(request) < 6 and len(user_items) >= 2:
            previous, previous_ts = user_items[-2]
            if (
                REQUEST_RE.search(previous)
                and time.time() - previous_ts < 180
            ):
                request = previous
        if not REQUEST_RE.search(request):
            return
        if "[图片内容" in request or "[图片]" in request:
            return
        if any(
            request.strip().startswith(prefix)
            for prefix in ("[表情]", "[语音]", "[文件]", "[卡片]")
        ):
            return
        if OPEN_ENDED_RE.search(request):
            return
        if VAGUE_REQUEST_RE.match(request.strip()):
            return
        if OFFER_RE.search(last_user) or OFFER_RE.search(request):
            return
        if DEFER_RE.search(reply):
            return
        if any(
            word in f"{request} {last_user}"
            for word in ("睡", "晚安", "吃饭", "休息")
        ):
            return
        if not PROMISE_RE.search(reply) and not SHORT_ACK_RE.fullmatch(reply):
            return
        if RESULT_RE.search(reply):
            return

        owner_id = str(min(self.cfg.qq.admins, key=str)) if self.cfg.qq.admins else ""
        if owner_id and scope != f"private:{owner_id}":
            # 别人的请求先报给主人，不直接去做
            self.approvals.queue(scope, request, reply, user_id)
            return

        promises = self._load_promises()
        existing = next(
            (
                item
                for item in promises
                if item.get("scope") == scope
                and _same_request(str(item.get("request") or ""), request)
            ),
            None,
        )
        carry = 0
        if existing is not None:
            if ASK_RE.search(last_user):
                carry = int(existing.get("attempts") or 0)
                promises.remove(existing)
                self._save_promises(promises)
            else:
                return
        if sum(1 for item in promises if item.get("scope") == scope) >= 3:
            return

        now = time.time()
        urgent = bool(
            re.search(r"(两秒|马上|立刻|这就|稍等|等我一下下)", reply)
        )
        delay = (
            random.uniform(20, 40)
            if urgent
            else random.uniform(
                max(1, p.promise_min_minutes) * 60,
                max(p.promise_min_minutes, p.promise_max_minutes) * 60,
            )
        )
        promises.append(
            {
                "scope": scope,
                "request": request[:300],
                "reply": reply[:300],
                "user_id": str(user_id or ""),
                "created": now,
                "due": now + delay,
                "urgent": urgent,
                "status": "pending",
                "action": self._promise_action(request, reply),
                "updated": now,
                "attempts": carry,
            }
        )
        self._save_promises(promises)
        log.info("记下承诺：%s", request.replace("\n", " ")[:80])

    def _promise_action(self, request: str, reply: str) -> str:
        from .actions import REMEMBER_RE as REMEMBER_REQUEST
        from .actions import SEND_RE as SEND_REQUEST

        text = f"{request} {reply}"
        if REMEMBER_REQUEST.search(request):
            return "remember"
        if SEND_REQUEST.search(request):
            return "send"
        if "画" in text and re.search(
            r"画(?:一|个|张|只|幅|下|好|完|图|头像|立绘|插画|照片|表情包)|画画",
            text,
        ):
            return "draw"
        if any(word in request for word in ("问", "打听", "确认")) and any(
            word in text for word in ("他", "她", "问一下", "问问")
        ):
            return "ask"
        if any(
            word in text
            for word in ("查", "搜", "找", "资料", "新闻", "赛程", "是谁", "翻")
        ):
            return "search"
        return "generic"

    def _record_closed(
        self, promise: dict[str, Any], status: str, result: str
    ) -> None:
        try:
            raw = json.loads(self.store.get_kv("promise_history", "[]") or "[]")
        except (TypeError, ValueError):
            raw = []
        if not isinstance(raw, list):
            raw = []
        raw.append(
            {
                "ts": time.time(),
                "scope": promise.get("scope"),
                "request": str(promise.get("request") or "")[:120],
                "status": status,
                "result": (result or "")[:200],
            }
        )
        self.store.set_kv("promise_history", json.dumps(raw[-20:], ensure_ascii=False))

    def _backfill_promises(self) -> None:
        """重启后把刚才说过“等我一下”的承诺补记回来。"""
        if not self.cfg.proactive.promise_enabled:
            return
        if self._load_promises():
            return
        for row in self.store.recent_scopes(15, 10):
            scope = str(row.get("scope") or "")
            if not scope:
                continue
            messages = self.store.recent_messages(scope, 20)
            last_bot = next(
                (
                    m
                    for m in reversed(messages)
                    if m["role"] == "bot"
                    and BACKFILL_RE.search(str(m.get("content") or ""))
                    and not RESULT_RE.search(str(m.get("content") or ""))
                    and len(str(m.get("content") or "")) <= 160
                ),
                None,
            )
            last_user = next(
                (m for m in reversed(messages) if m["role"] == "user"),
                None,
            )
            if last_bot is None or last_user is None:
                continue
            text = str(last_bot.get("content") or "")
            if (
                not BACKFILL_RE.search(text)
                or RESULT_RE.search(text)
                or text.strip().startswith("[SKIP]")
            ):
                continue
            self.note_promise(
                scope, text, user_id=str(last_user.get("speaker_id") or "")
            )
            if self._load_promises():
                log.info("启动时补记了刚才的承诺：%s", text[:60])
                return

    def _load_promises(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.store.get_kv("promises", "[]") or "[]")
        except (TypeError, json.JSONDecodeError):
            return []
        if not isinstance(raw, list):
            return []
        now = time.time()
        cutoff = now - 86400
        return [
            item
            for item in raw
            if isinstance(item, dict)
            and float(item.get("created") or 0) >= cutoff
            and now - float(item.get("created") or 0) <= PROMISE_MAX_AGE
            and now - float(item.get("due") or 0) <= PROMISE_MAX_LATE
        ]

    def _save_promises(self, promises: list[dict[str, Any]]) -> None:
        self.store.set_kv(
            "promises", json.dumps(promises[-20:], ensure_ascii=False)
        )

    async def _check_promises(self) -> None:
        p = self.cfg.proactive
        if not p.promise_enabled:
            return
        if self.persona.mood["irritation"] > 0.85:
            return
        promises = self._load_promises()
        now = time.time()
        due = [
            item
            for item in promises
            if float(item.get("due") or 0) <= now
        ]
        if not due:
            return
        quiet = in_quiet_hours(p.quiet_hours)
        eligible = []
        for item in due:
            scope = str(item.get("scope") or "")
            last = self.store.scope_last_ts(scope)
            gap = 20 if item.get("urgent") else 240
            if now - last < gap:
                continue
            if quiet and now - last > 3600:
                continue
            eligible.append(item)
        if not eligible:
            return
        promise = min(eligible, key=lambda item: float(item.get("due") or 0))
        promises.remove(promise)
        self._save_promises(promises)
        action = str(promise.get("action") or "")
        scope = str(promise.get("scope") or "")
        request = str(promise.get("request") or "")
        if action == "remember":
            from .actions import extract_remember

            text = extract_remember(request) or request
            uid = str(promise.get("user_id") or "")
            self.store.add_memory(
                f"对方让我记住：{text}",
                kind="fact",
                subject=uid or "self",
                scope=scope,
                importance=0.72,
                source="request",
            )
            sent = await self.engine.deliver(
                scope,
                "记下了。",
                allow_followup=False,
                user_id=uid or None,
                reason="按请求记住",
            )
            if sent:
                self._record_closed(promise, "done", "记下了")
                log.info("按请求记住：%s", text[:60])
            return
        if action == "send":
            from .actions import extract_send, resolve_content

            content, _ = extract_send(request)
            content = resolve_content(self.store, scope, content)
            owner_id = (
                str(min(self.cfg.qq.admins, key=str))
                if self.cfg.qq.admins
                else ""
            )
            contacts = self.store.mentioned_private_contacts(
                f"{request} {promise.get('reply') or ''}", owner_id or None
            )
            if contacts and content:
                uid = str(contacts[0].get("user_id") or "")
                name = str(contacts[0].get("nickname") or uid)
                ok = await self.engine.deliver(
                    f"private:{uid}",
                    content,
                    allow_followup=False,
                    reason="帮主人转告",
                )
                if ok:
                    line = f"发了，给{name}。"
                    sent = await self.engine.deliver(
                        scope,
                        line,
                        allow_followup=False,
                        user_id=promise.get("user_id") or None,
                        reason="转告完成",
                    )
                    if sent:
                        self._record_closed(promise, "done", line)
                        log.info("代发成功：%s", content[:40])
                    return
        if self._is_draw_promise(promise) and time.time() - float(
            promise.get("created") or 0
        ) > 7200:
            log.info("画图承诺太旧，丢掉：%s", request[:50])
            return
        if action == "draw" or self._is_draw_promise(promise):
            draw_status = await self._draw_for_promise(promise)
            if draw_status:
                self._record_closed(promise, draw_status, "画图承诺")
                return
        if self._promise_resolved(promise):
            log.info("承诺看起来已经处理过，清掉不再追")
            return
        try:
            raw = await self._promise_report(promise)
        except LLMError as exc:
            log.warning("承诺跟进生成失败：%s", exc)
            return
        except Exception:
            log.exception("承诺跟进生成出错")
            return
        attempts = int(promise.get("attempts") or 0)
        request = str(promise.get("request") or "")
        scope = str(promise.get("scope") or "")
        no_result = (not raw) or any(
            word in raw
            for word in (
                "还没", "没查", "没弄", "等我", "稍等", "没找到",
                "没法", "没收到", "没好", "还在", "稍后", "一会儿",
                "搞不定", "看不了", "弄不了", "不确定", "没看到", "忘了",
            )
        )

        if no_result and not _is_task_request(request):
            log.info("承诺不像真任务，丢掉：%s", request[:60])
            return

        if no_result and attempts < 1:
            promise["attempts"] = 1
            promise["due"] = time.time() + random.uniform(300, 600)
            promise["urgent"] = False
            promise["status"] = "waiting"
            promise["updated"] = time.time()
            promises = self._load_promises()
            promises.append(promise)
            self._save_promises(promises)
            log.info("第一次没结果，先不打扰，过几分钟再看")
            return

        if not scope:
            return
        if not raw:
            raw = await self._promise_fail_line(promise)
            if not raw:
                promise["attempts"] = attempts + 1
                promise["status"] = "waiting"
                promise["due"] = time.time() + 600
                promise["updated"] = time.time()
                promises = self._load_promises()
                promises.append(promise)
                self._save_promises(promises)
                log.info("承诺失败但没能生成一句话，稍后再试：%s", request[:60])
                return
        sent = await self.engine.deliver(
            scope,
            raw,
            allow_followup=False,
            user_id=str(promise.get("user_id") or "") or None,
            reason=f"承诺跟进：{request[:100]}",
        )
        if sent:
            self._remember_notice(scope, raw, request)
            self._record_closed(promise, "failed" if no_result else "done", raw)
            log.info(
                "承诺%s：%s",
                "没弄成" if no_result else "完成",
                raw.replace("\n", " ")[:100],
            )

    def _promise_resolved(self, promise: dict[str, Any]) -> bool:
        scope = str(promise.get("scope") or "")
        created = float(promise.get("created") or 0)
        if not scope or not created:
            return False
        try:
            messages = self.store.recent_messages(scope, 20)
        except Exception:
            return False
        for msg in messages:
            if msg["role"] != "bot":
                continue
            if float(msg.get("ts") or 0) <= created + 20:
                continue
            if RESOLVED_RE.search(str(msg.get("content") or "")):
                return True
        return False

    def _remember_notice(self, scope: str, sent: str, request: str) -> None:
        try:
            self.store.set_kv(
                f"promise_notice:{scope}",
                json.dumps(
                    {
                        "sent": sent[:150],
                        "request": request[:150],
                        "ts": time.time(),
                    },
                    ensure_ascii=False,
                ),
            )
        except Exception:
            log.debug("记录承诺上下文失败", exc_info=True)

    @staticmethod
    def _is_draw_promise(promise: dict[str, Any]) -> bool:
        text = f"{promise.get('request') or ''} {promise.get('reply') or ''}"
        if "画" not in text:
            return False
        return any(word in text for word in ("图", "头像", "立绘", "插画", "照片"))

    async def _draw_for_promise(
        self, promise: dict[str, Any]
    ) -> str | None:
        """答应了画图且到点了：真的画一张发过去；没成就照实说，不编。"""
        scope = str(promise.get("scope") or "")
        if not scope:
            return None
        request = str(promise.get("request") or "")
        reply = str(promise.get("reply") or "")
        owner_id = str(min(self.cfg.qq.admins, key=str)) if self.cfg.qq.admins else ""
        target_scope = scope
        target_name = ""
        try:
            contacts = self.store.mentioned_private_contacts(
                f"{request} {reply}", owner_id or None
            )
        except Exception:
            contacts = []
        if contacts and owner_id and scope == f"private:{owner_id}":
            uid = str(contacts[0].get("user_id") or "")
            if uid:
                target_scope = f"private:{uid}"
                target_name = str(contacts[0].get("nickname") or uid)
        messages = self.store.recent_messages(scope, 10)
        transcript = render_transcript(messages, self.persona.name, 150)
        try:
            desc = await self.engine.llm.chat(
                [
                    {"role": "system", "content": "你只输出一句画面描述，不要解释。"},
                    {
                        "role": "user",
                        "content": (
                            "从下面这段对话里，找出要画什么。只输出一句中文画面描述，"
                            "30 字以内，不要引号，不要解释。\n\n对话：\n"
                            + (transcript or request)
                        ),
                    },
                ],
                temperature=0.4,
                max_tokens=60,
            )
        except LLMError as exc:
            log.warning("提炼画图描述失败：%s", exc)
            desc = ""
        desc = (desc or "").strip().strip("“”\"'")
        if not desc:
            line = await self._promise_fail_line(promise)
            if line:
                await self.engine.deliver(scope, line, allow_followup=False)
            log.info("画图承诺没成：没能确定画什么")
            return "failed"
        ok = await self.engine._send_drawing(target_scope, desc[:120])
        if not ok:
            line = await self._promise_fail_line(promise)
            if not line:
                line = await self.engine._safety_line(
                    "画图没成功。用一句照实告诉对方，别编画好了。"
                )
            if line:
                await self.engine.deliver(scope, line, allow_followup=False)
            log.info("画图承诺没成：%s", desc[:60])
            return "failed"
        line = f"画好了，发{target_name}了。" if target_name else "画好了，看看。"
        await self.engine.deliver(scope, line, allow_followup=False)
        log.info("画图承诺完成：%s", desc[:60])
        return "done"

    async def _promise_fail_line(self, promise: dict[str, Any]) -> str:
        """没做成时按当下情景说一句，不用固定模板。"""
        from .util import clean_reply

        scope = str(promise.get("scope") or "")
        request = str(promise.get("request") or "")
        reply = str(promise.get("reply") or "")
        messages = self.store.recent_messages(scope, 10)
        transcript = render_transcript(messages, self.persona.name, 150)
        prompt = f"""现在是 {friendly_time(with_date=True)}。

你之前答应对方：{request}
你当时说：{reply}
这件事现在确实没做成/没查到，需要跟对方说一声。

最近的聊天：
{transcript or '（没有新消息）'}

要求：
- 1~2 句，像随手发的一条消息；
- 按你们平时说话的方式和当时的语气，别用固定的道歉模板；
- 只说实际情况，不编结果，不找借口；
- 不要说“我来跟进一下”“跟你同步一下”这类话。
只输出要发的那句话。"""
        try:
            raw = await self.llm.chat(
                [
                    {
                        "role": "system",
                        "content": self.persona.render_card()
                        + "\n\n你在给自己的承诺收尾，说清楚就行。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=1.1,
                max_tokens=120,
            )
        except LLMError as exc:
            log.warning("承诺失败语句生成失败：%s", exc)
            return ""
        return clean_reply(raw or "", self.persona.name)

    async def _promise_report(self, promise: dict[str, Any]) -> str:
        scope = str(promise.get("scope") or "")
        messages = self.store.recent_messages(scope, 12)
        request = str(promise.get("request") or "")
        relevant = [
            msg
            for msg in messages
            if msg["role"] == "user"
            and any(
                word in str(msg["content"])
                for word in ("帮", "查", "搜", "看", "找", "做", "弄", "结果", "完成")
            )
        ][-4:]
        transcript = render_transcript(relevant, self.persona.name, 180)

        search_block = ""
        browser = getattr(self.engine, "browser", None)
        image_task = any(
            word in request
            for word in ("图", "截图", "表情包", "图里", "字", "文字")
        )
        query = re.sub(
            r"(帮我|给我|替我|你去|麻烦你|查一下|查查|找一下|搜一下|"
            r"看看|看一下|看下|弄一下|整理|翻一下)",
            " ",
            request,
        )
        query = re.sub(r"\s+", " ", query).strip()
        if (
            browser is not None
            and not image_task
            and len(query) >= 4
            and any(
                word in request
                for word in (
                    "查", "搜", "找", "新闻", "赛程", "资料",
                    "是谁", "怎么样",
                )
            )
        ):
            try:
                result = await browser.execute(
                    "browser_search", {"query": query[:80]}
                )
                if result:
                    search_block = f"\n【刚查到的资料】\n{result[:2200]}\n"
            except Exception:
                log.debug("承诺跟进搜索失败", exc_info=True)

        owner_id = str(min(self.cfg.qq.admins, key=str)) if self.cfg.qq.admins else ""
        contact_text = "\n".join(
            [request, str(promise.get("reply") or "")]
            + [str(m.get("content") or "") for m in messages[-8:]]
        )
        contacts = self.store.mentioned_private_contacts(
            contact_text, owner_id or None
        )
        private_blocks: list[str] = []
        for contact in contacts[:2]:
            uid = str(contact.get("user_id") or "")
            if not uid:
                continue
            name = str(contact.get("nickname") or uid)
            alias = str(contact.get("alias") or "").strip()
            label = f"{alias}（{name}）" if alias and alias != name else name
            msgs = self.store.recent_messages(f"private:{uid}", 8)
            chat = render_transcript(msgs, self.persona.name, 150)
            summary = self.store.get_kv(f"chat_summary:private:{uid}", "")
            profile = self.store.get_profile(f"user:{uid}") or {}
            profile_summary = str(profile.get("summary") or "")
            private_blocks.append(
                f"【{label} 的聊天记录】\n{chat or '（没聊什么）'}"
                + (f"\n前情：{summary[:200]}" if summary else "")
                + (f"\n画像：{profile_summary[:200]}" if profile_summary else "")
            )
        private_context = "\n\n".join(private_blocks)[:1800]

        drawings = self.store.recent_drawings(scope, 3)
        if drawings:
            drawing_block = "\n【你手上画好的图】\n" + "\n".join(
                f"- {str(d.get('prompt'))[:40]}" for d in drawings
            )
        else:
            drawing_block = (
                "\n【你手上没有画好的图】\n"
                "- 这轮不要说画好了、画完了、马上发图；照实说还没画。\n"
            )
        system = self.persona.render_card() + "\n\n" + PROMISE_RULES
        user = f"""现在是 {friendly_time(with_date=True)}。

你刚才答应对方：{request}
你当时的回复：{promise.get('reply', '')}
{search_block}
{private_context}
{drawing_block}
之后的聊天：
{transcript or '（没有新消息）'}

现在主动回报。如果对方已经问过，就直接回答；没问就主动说结果。
如果上面有【...的聊天记录】，只根据记录说，不要编；记录里没有的就说没记到。
如果上面没有【刚查到的资料】或聊天记录，就不要编具体结果。"""
        return await self.llm.chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=1.0,
            max_tokens=260,
        )

    async def _consider(self, user: dict[str, Any]) -> None:
        self._refresh_policy()
        p = self.cfg.proactive
        uid = str(user["user_id"])
        scope = f"private:{uid}"
        if self.friend_check is not None:
            try:
                if not await self.friend_check(uid):
                    return
            except Exception:
                return
        profile = self.store.get_profile(f"user:{uid}")
        if profile and (profile.get("data") or {}).get("proactive_ok") is False:
            return
        now = time.time()
        messages = self.store.recent_messages(scope, 12)
        last_user_ts = max(
            (float(m["ts"]) for m in messages if m["role"] == "user"), default=0.0
        )
        last_proactive = float(self.store.get_kv(f"last_proactive:{uid}", "0") or 0)

        day = time.strftime("%Y-%m-%d")
        sent_today = int(self.store.get_kv(f"proactive_count:{uid}:{day}", "0") or 0)
        if sent_today >= p.daily_limit:
            return

        # 1) 回复后一小段时间内，可能再补一句
        due = float(self.store.get_kv(f"followup_due:{scope}", "0") or 0)
        if due:
            if now - due > p.followup_window_minutes * 60:
                self.store.set_kv(f"followup_due:{scope}", 0)
            elif now - due < p.followup_min_delay_seconds:
                return
            elif self._followup_eligible(messages):
                if random.random() < self._followup_probability(user):
                    try:
                        sent = await self._send_followup(user, messages)
                    except LLMError as exc:
                        log.warning("补一句失败（%s）：%s", user.get("nickname"), exc)
                        sent = False
                    self.store.set_kv(f"followup_due:{scope}", 0)
                    self.store.set_kv(f"next_proactive:{uid}", now + self._interval(user))
                    if sent:
                        self._mark_sent(uid, now, "followup")
                    return
                return

        # 2) 长时间没说话，主动找一次
        if last_proactive > 0 and last_proactive > last_user_ts:
            return
        if last_user_ts and now - last_user_ts < p.min_interval_minutes * 60:
            return

        next_at = float(self.store.get_kv(f"next_proactive:{uid}", "0") or 0)
        if next_at == 0:
            self.store.set_kv(f"next_proactive:{uid}", now + self._initial_delay(user))
            return
        if now < next_at:
            return

        try:
            sent = await self._send_initiative(user, messages)
        except LLMError as exc:
            log.warning("主动消息失败（%s）：%s", user.get("nickname"), exc)
            sent = False
            self.store.set_kv(f"next_proactive:{uid}", now + 15 * 60)
            return

        self.store.set_kv(f"next_proactive:{uid}", now + self._interval(user))
        if sent:
            self._mark_sent(uid, now, "initiative")

    def _mark_sent(self, uid: str, now: float, kind: str = "initiative") -> None:
        day = time.strftime("%Y-%m-%d")
        count = self.store.bump_kv(f"proactive_count:{uid}:{day}")
        self.store.set_kv(f"last_proactive:{uid}", now)
        self.store.log_proactive(
            uid, f"private:{uid}", kind, self._policy_snapshot()
        )
        nickname = (self.store.get_user(uid) or {}).get("nickname") or uid
        log.info("已主动发给 %s（今天第 %d 条）", nickname, count)

    def _followup_eligible(self, messages: list[dict[str, Any]]) -> bool:
        if not messages or messages[-1]["role"] != "bot":
            return False
        consecutive_bot = 0
        for msg in reversed(messages):
            if msg["role"] != "bot":
                break
            consecutive_bot += 1
        return consecutive_bot == 1

    def _urge(self, user: dict[str, Any]) -> float:
        traits = self.persona.traits
        mood = self.persona.mood
        affinity = float(user.get("affinity") or 0.0)
        urge = (
            0.45 * traits["warmth"]
            + 0.25 * traits["playfulness"]
            + 0.20 * traits["curiosity"]
            + 0.18 * traits.get("clinginess", 0.5)
            + 0.10 * traits["moodiness"]
            + 0.15 * affinity
            + 0.10 * max(float(mood["valence"]), 0.0)
            - 0.55 * float(mood["irritation"])
            - 0.25 * max(0.0, 0.35 - float(mood["energy"]))
        )
        return max(0.2, urge)

    def _interval(self, user: dict[str, Any]) -> float:
        p = self.cfg.proactive
        minutes = p.base_interval_minutes / max(self._urge(user), 0.2)
        minutes = clamp(minutes, p.min_interval_minutes, p.max_interval_minutes)
        minutes *= random.uniform(0.8, 1.3)
        return minutes * 60

    def _initial_delay(self, user: dict[str, Any]) -> float:
        return max(600.0, min(45 * 60.0, self._interval(user) * 0.5))

    def _followup_probability(self, user: dict[str, Any]) -> float:
        p = self.cfg.proactive
        scale = self._urge(user) / 1.2
        return clamp(p.followup_chance * scale, 0.01, 0.8) / 10.0

    async def _send_initiative(
        self, user: dict[str, Any], messages: list[dict[str, Any]]
    ) -> bool:
        uid = str(user["user_id"])
        latest = self.store.recent_messages(f"private:{uid}", 1)
        if latest and latest[-1]["role"] == "user":
            return False
        return await self._share_topic(uid)

    async def _send_followup(
        self, user: dict[str, Any], messages: list[dict[str, Any]]
    ) -> bool:
        uid = str(user["user_id"])
        last_user = next(
            (m for m in reversed(messages) if m["role"] == "user"), None
        )
        last_bot = next((m for m in reversed(messages) if m["role"] == "bot"), None)
        if last_user is None or last_bot is None:
            return False
        latest = self.store.recent_messages(f"private:{uid}", 2)
        if not latest or latest[-1]["role"] != "bot" or latest[-1]["id"] != last_bot["id"]:
            return False
        return await self._share_topic(uid)

    async def _daily_topic(
        self, uid: str, profile: dict[str, Any] | None
    ) -> bool:
        """没有可分享的链接时，说说自己今天做的事；没意思就不发。"""
        day = time.strftime("%Y-%m-%d")
        key = f"daily_topic_at:{uid}:{day}"
        if self.store.get_kv(key, ""):
            return False
        now = time.time()
        rows = self.store.conn.execute(
            "SELECT text, source, created_at FROM memories"
            " WHERE created_at > ? AND source IN ('life','diary','game')"
            " ORDER BY importance DESC, created_at DESC LIMIT 12",
            (now - 20 * 3600,),
        ).fetchall()
        if not rows:
            return False
        from .profiles import profile_text
        from .util import jaccard as _jac
        from .util import tokenize as _tok

        topics = set()
        data = (profile or {}).get("data") or {}
        for value in list(data.get("likes") or []) + list(data.get("share_topics") or []):
            topics.update(_tok(str(value)))
        best = []
        for row in rows:
            text = str(row["text"] or "").strip()
            if len(text) < 16:
                continue
            score = _jac(set(_tok(text)), topics) if topics else 0.0
            best.append((score, text))
        best.sort(key=lambda item: item[0], reverse=True)
        picked = [text for _, text in best[:3]]
        if not picked:
            return False
        user = self.store.get_user(uid) or {}
        name = str(user.get("nickname") or uid)
        prompt = (
            "你今天自己做了或看到这些：\n"
            + "\n".join(f"- {text[:120]}" for text in picked)
            + f"\n\n想跟 {name} 随口说一句。要求：\n"
            "- 1~2 句，像朋友聊天，不是汇报；\n"
            "- 不要为了接话硬提问，也不要用“分享一个”“跟你说个事”这种套话结尾；\n"
            "- 如果这些事对他没什么意思，就输出空字符串。\n"
            + "只输出要发的话。"
        )
        try:
            reply = await self.llm.chat(
                [
                    {
                        "role": "system",
                        "content": self.persona.render_card()
                        + "\n\n你只是想说一句，不勉强。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,
                max_tokens=160,
            )
        except LLMError as exc:
            log.warning("日常话题生成失败：%s", exc)
            return False
        reply = (reply or "").strip().strip("“”\"'")
        if len(reply) < 4:
            return False
        sent = await self.engine.deliver(
            f"private:{uid}",
            reply,
            allow_followup=False,
            user_id=uid,
            reason="主动说今天的事",
        )
        if not sent:
            return False
        self.store.set_kv(key, "1")
        log.info("主动说今天的事（%s）：%s", name, reply[:80])
        return True

    async def _share_topic(self, uid: str, hint: str = "") -> bool:
        """找一个具体的梗/有意思的东西再开口；找不到就不发。"""
        if (
            self.share is None
            or not self.cfg.share.enabled
            or not self.cfg.share.friend_enabled
        ):
            return False
        day = time.strftime("%Y-%m-%d")
        try:
            count = int(self.store.get_kv(f"friend_share_count:{uid}:{day}", "0") or 0)
            last = float(self.store.get_kv(f"friend_share_last:{uid}", "0") or 0)
        except ValueError:
            count, last = 0, 0.0
        if count >= self.cfg.share.friend_daily_limit:
            return False
        if time.time() - last < self.cfg.share.friend_min_interval_minutes * 60:
            return False
        scope = f"private:{uid}"
        profile = self.store.get_profile(f"user:{uid}")
        try:
            item = await self.share._make_item(
                scope, profile, "friend", topic=hint
            )
        except Exception:
            log.exception("找话题失败")
            return False
        if not item:
            return await self._daily_topic(uid, profile)
        sent = await self.share._deliver(scope, item)
        if not sent:
            return False
        self.share._mark_sent(scope, item, "friend")
        log.info(
            "找了个话题发给 %s：%s", uid, str(item.get("log") or "")[:80]
        )
        return True
