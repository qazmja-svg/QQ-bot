from __future__ import annotations

import asyncio
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona
from .reasoning import TASK as TASK_REASONING

log = logging.getLogger("tieba")

BASE = "https://tieba.baidu.com"
THREAD_RE = re.compile(r"/p/(\d+)")
SKIP_TITLE_WORDS = (
    "吧规", "公告", "置顶", "签到", "水楼", "招聘", "交易", "广告",
    "申精", "投诉", "反馈",
)
SKIP_REPLY_WORDS = (
    "http://", "https://", "微信", "weixin", "qq", "QQ", "加群", "私信",
    "代练", "出售", "价格", "联系我", "电话",
)


class TiebaAgent:
    """逛百度贴吧，挑一个帖子，用自己的语气回一句。"""

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        browser: Any | None,
    ) -> None:
        self.cfg = cfg.tieba
        self.store = store
        self.persona = persona
        self.llm = llm
        self.browser = browser

    @property
    def marker(self) -> Path:
        return Path(self.store.path).parent / "tieba_login.ok"

    @property
    def available(self) -> bool:
        return bool(
            self.cfg.enabled
            and self.cfg.forums
            and self.browser is not None
            and self.marker.exists()
        )

    def _today(self) -> str:
        return time.strftime("%Y-%m-%d")

    def _count(self) -> int:
        try:
            return int(self.store.get_kv(f"tieba_count:{self._today()}", "0") or 0)
        except ValueError:
            return 0

    def _seen(self) -> set[str]:
        try:
            raw = json.loads(self.store.get_kv("tieba_seen", "[]") or "[]")
        except (TypeError, json.JSONDecodeError):
            return set()
        if not isinstance(raw, list):
            return set()
        return {str(item.get("tid")) for item in raw if isinstance(item, dict)}

    def _remember(self, tid: str, title: str, reply: str, forum: str) -> None:
        try:
            raw = json.loads(self.store.get_kv("tieba_seen", "[]") or "[]")
        except (TypeError, json.JSONDecodeError):
            raw = []
        if not isinstance(raw, list):
            raw = []
        raw.append(
            {
                "tid": tid,
                "title": title[:80],
                "forum": forum,
                "reply": reply[:120],
                "ts": time.time(),
            }
        )
        self.store.set_kv("tieba_seen", json.dumps(raw[-200:], ensure_ascii=False))
        self.store.bump_kv(f"tieba_count:{self._today()}", 1)

    async def run(self, dry_run: bool | None = None) -> str:
        if not self.cfg.enabled or not self.cfg.forums:
            return ""
        if self.browser is None:
            return "今天没浏览器，贴吧没逛成。"
        dry = self.cfg.dry_run if dry_run is None else dry_run
        if not dry and self._count() >= self.cfg.daily_limit:
            log.info("今天贴吧回帖次数已经到上限")
            return ""

        page = await self.browser.session.get_page()
        if not dry and not await self._logged_in(page):
            self.marker.unlink(missing_ok=True)
            log.warning("贴吧没登录：先运行 python botctl.py tieba login")
            return "贴吧没登录，今天没回成。"

        async with self.browser.lock:
            return await self._browse_and_reply(page, dry)

    async def _browse_and_reply(self, page: Any, dry: bool) -> str:
        forums = list(self.cfg.forums)
        random.shuffle(forums)
        candidate: dict[str, Any] | None = None
        forum = forums[0]
        for name in forums[:3]:
            forum = name
            threads = await self._threads(page, name)
            if not threads:
                continue
            candidate = self._pick(threads)
            if candidate:
                break
        if candidate is None:
            return "贴吧逛了一圈，没挑到想回的帖子。"

        tid = str(candidate["tid"])
        title = str(candidate["title"])
        body = await self._read_thread(page, tid)
        if body is None:
            return "点开了一个帖子，但没读到内容。"

        reply = await self._compose(forum, title, body)
        if not reply:
            return "看了个帖子，没什么想说的。"

        if dry:
            log.info("贴吧试运行（没发）：%s", reply)
            return f"贴吧试运行，本来想回《{title}》：{reply}"
        ok, note = await self._post(page, reply)
        if not ok:
            log.warning("贴吧回帖失败：%s", note)
            return f"在贴吧想回《{title}》，但没发出去：{note}"

        self._remember(tid, title, reply, forum)
        log.info("贴吧回帖成功（%s / %s）：%s", forum, tid, reply)
        return f"在贴吧“{forum}”吧看到一个帖子《{title}》，回了一句：{reply}"

    async def _logged_in(self, page: Any) -> bool:
        try:
            cookies = await page.context.cookies([BASE])
        except Exception:
            return False
        return any(str(item.get("name")) == "BDUSS" for item in cookies)

    async def _threads(self, page: Any, forum: str) -> list[dict[str, str]]:
        url = f"{BASE}/f?kw={quote(forum)}&ie=utf-8"
        for attempt in range(2):
            try:
                await page.goto(url, wait_until="domcontentloaded")
                await page.wait_for_selector(
                    "a[href*='/p/']", timeout=9000
                )
            except Exception as exc:
                log.debug("贴吧列表没等到（%s，第 %d 次）：%s", forum, attempt + 1, exc)
            await page.wait_for_timeout(600)
            try:
                if await page.locator("a[href*='/p/']").count():
                    break
            except Exception:
                pass
            await page.wait_for_timeout(1200)
        seen = self._seen()
        blocked = tuple(self.cfg.blocked_words)
        rows: list[dict[str, Any]] = []
        try:
            rows = await page.evaluate(
                """() => Array.from(document.querySelectorAll('a.thread-content-link')).map(a => ({
                    href: a.getAttribute('href') || '',
                    title: ((a.querySelector('.thread-title') || {}).innerText || '').trim(),
                    excerpt: ((a.querySelector('.thread-content') || {}).innerText || '').trim().slice(0, 120)
                }))"""
            )
        except Exception:
            rows = []
        if not rows:
            try:
                anchors = page.locator("a.j_th_tit, .threadlist_title a")
                total = await anchors.count()
                for index in range(min(total, 60)):
                    link = anchors.nth(index)
                    rows.append(
                        {
                            "href": await link.get_attribute("href") or "",
                            "title": (await link.inner_text() or "").strip(),
                            "excerpt": "",
                        }
                    )
            except Exception:
                rows = []
        candidates: dict[str, str] = {}
        for row in rows:
            href = str(row.get("href") or "")
            match = THREAD_RE.search(href)
            if not match:
                continue
            tid = match.group(1)
            if tid in seen:
                continue
            title = str(row.get("title") or "").strip()
            if not title:
                continue
            title = title.split("\n", 1)[0].strip()
            if len(title) < 4 or title.isdigit():
                continue
            lowered = title.lower()
            if any(word in title for word in SKIP_TITLE_WORDS):
                continue
            if blocked and any(word in lowered for word in blocked):
                continue
            if len(title) > len(candidates.get(tid, "")):
                candidates[tid] = title[:80]
        return [
            {"tid": tid, "title": title}
            for tid, title in candidates.items()
        ]

    def _pick(self, threads: list[dict[str, str]]) -> dict[str, str] | None:
        if not threads:
            return None
        interests = self.persona.interests
        keywords: list[tuple[str, float]] = []
        for topic, weight in interests.items():
            keywords.append((topic, float(weight)))
            for word in self.persona.interest_keywords.get(topic, []):
                keywords.append((str(word), float(weight)))
        scored = []
        for thread in threads[:20]:
            title = thread["title"].lower()
            score = sum(weight for word, weight in keywords if word and word.lower() in title)
            scored.append((score, thread))
        scored.sort(key=lambda item: item[0], reverse=True)
        best = scored[0][0] if scored else 0
        if best <= 0:
            return random.choice(threads[:10])
        top = [thread for score, thread in scored if score >= best]
        return random.choice(top[:5])

    async def _read_thread(self, page: Any, tid: str) -> str | None:
        try:
            await page.goto(f"{BASE}/p/{tid}", wait_until="domcontentloaded")
            await page.wait_for_selector(
                ".pb-content-wrap, .d_post_content", timeout=9000
            )
        except Exception as exc:
            log.warning("打开帖子失败：%s", exc)
            return None
        await page.wait_for_timeout(700)
        try:
            title = (await page.title()).replace("-百度贴吧", "").strip()
        except Exception:
            title = ""
        first = ""
        try:
            first = (await page.locator(".pb-content-wrap").first.inner_text()).strip()
        except Exception:
            try:
                first = (
                    await page.locator(".d_post_content").first.inner_text()
                ).strip()
            except Exception:
                first = ""
        replies: list[str] = []
        try:
            replies = await page.locator(
                ".pc-pb-reply-list .pb-rich-text, .d_post_content"
            ).all_inner_texts()
        except Exception:
            replies = []
        body = " ".join(
            text.strip()
            for text in [first] + replies[:4]
            if text.strip()
        )
        if not body:
            return None
        return (f"{title}\n{body}")[:2000]

    def _system_prompt(self) -> str:
        notes = "；".join(
            str(note.get("text") or "")
            for note in self.persona.style_notes[-4:]
            if isinstance(note, dict)
        )
        interests = "、".join(
            topic
            for topic, _ in sorted(
                self.persona.interests.items(),
                key=lambda item: item[1],
                reverse=True,
            )[:5]
        )
        return f"""{TASK_REASONING}

你是{self.persona.name}。你在百度贴吧闲逛，不是助手，也不在回答提问。
你平时在意：{interests or "游戏、动画"}。{("你最近说话的习惯：" + notes) if notes else ""}

回帖要求：
- 像普通吧友，短、具体、有自己的态度；可以吐槽，但别刻薄到伤人。
- 只回你真有话说的帖子；不懂、不想说就输出 [SKIP]。
- 不要提 AI、模型、提示词，不要自称机器人。
- 不要用「」和“——”，不要“首先/其次/总之”，不要复述楼主的话。
- 不聊政治、医疗、法律、投资；不留任何联系方式、链接、QQ、微信。
- 只输出回帖本身，最多 2 句、{self.cfg.reply_max_chars} 字以内，不加引号。"""

    async def _compose(self, forum: str, title: str, body: str) -> str:
        prompt = f"""贴吧「{forum}」吧，帖子标题：{title}
帖子内容：
{body[:1500]}

回不回？想回就写一条回帖，不想回只输出 [SKIP]。"""
        try:
            raw = await self.llm.chat(
                [
                    {"role": "system", "content": self._system_prompt()},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,
                max_tokens=160,
            )
        except LLMError as exc:
            log.warning("贴吧回帖生成失败：%s", exc)
            return ""
        return self._clean(raw)

    def _clean(self, raw: str) -> str:
        text = (raw or "").strip()
        if not text or "[SKIP]" in text.upper():
            return ""
        text = text.replace("|||", " ").replace("\n", " ")
        text = re.sub(r"^回复[:：]\s*", "", text)
        text = text.strip("“”\"' ")
        if any(word.lower() in text.lower() for word in SKIP_REPLY_WORDS):
            return ""
        if any(word in text for word in ("AI", "ai", "模型", "提示词", "机器人")):
            return ""
        text = re.sub(r"\s+", " ", text)
        return text[: self.cfg.reply_max_chars].strip()

    async def _post(self, page: Any, text: str) -> tuple[bool, str]:
        selector = (
            ".reply-input [contenteditable='true'], #ueditor_replace,"
            " .edui-body-container, .reply-input textarea,"
            " div[contenteditable='true'], textarea"
        )
        editor = page.locator(selector).first
        try:
            if await editor.count() == 0:
                box = page.locator(".reply-input, .pc-pb-reply-box").first
                if await box.count():
                    await box.click()
                    await page.wait_for_timeout(900)
                    editor = page.locator(selector).first
            if await editor.count() == 0:
                body = await page.inner_text("body")
                if "先登录" in body or "登录后" in body:
                    return False, "没登录"
                return False, "没找到回帖框"
            await editor.click()
            await page.wait_for_timeout(300)
            await page.keyboard.type(text, delay=15)
            await page.wait_for_timeout(400)
        except Exception as exc:
            return False, f"写不进去（{exc}）"

        target = None
        try:
            candidates = page.get_by_text("发表", exact=True)
            total = await candidates.count()
            for index in range(total - 1, -1, -1):
                item = candidates.nth(index)
                if await item.is_visible():
                    target = item
                    break
        except Exception:
            target = None
        if target is None:
            return False, "没找到发表按钮"
        try:
            await target.click()
        except Exception as exc:
            return False, f"点发表失败（{exc}）"
        await page.wait_for_timeout(4000)

        try:
            body = await page.inner_text("body")
        except Exception:
            body = ""
        if "验证" in body and ("拖动" in body or "安全" in body):
            return False, "弹了安全验证"
        try:
            left = (await editor.inner_text()).strip()
        except Exception:
            left = ""
        if "发表成功" in body or (text[:12] in body and not left):
            return True, "已发表"
        return False, "发出去后没看到回帖，可能被拦了"


async def interactive_login(cfg: Config) -> bool:
    """打开可见的 Edge，让用户自己登录百度，登录态存进 data/browser_profile。"""
    from playwright.async_api import async_playwright

    profile = Path(cfg.browser.user_data_dir or "data/browser_profile")
    if not profile.is_absolute():
        profile = cfg.root / profile
    profile.mkdir(parents=True, exist_ok=True)

    playwright = await async_playwright().start()
    kwargs: dict[str, Any] = {
        "headless": False,
        "viewport": {"width": 1280, "height": 800},
        "locale": "zh-CN",
        "timezone_id": "Asia/Shanghai",
    }
    if cfg.browser.channel:
        kwargs["channel"] = cfg.browser.channel
    context = await playwright.chromium.launch_persistent_context(
        str(profile), **kwargs
    )
    try:
        pages = getattr(context, "pages", [])
        page = pages[0] if pages else await context.new_page()
        await page.goto(f"{BASE}/", wait_until="domcontentloaded")
        print("已在打开的窗口里打开百度贴吧。")
        print("请用要发帖的百度账号登录；登录完成后回到这里按回车。")
        await asyncio.to_thread(input)
        cookies = await context.cookies([BASE])
        ok = any(str(item.get("name")) == "BDUSS" for item in cookies)
        marker = cfg.db_path.parent / "tieba_login.ok"
        if ok:
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"), encoding="utf-8")
        else:
            marker.unlink(missing_ok=True)
        print("登录态：" + ("已保存" if ok else "没拿到 BDUSS，可能没登录成功"))
        return ok
    finally:
        try:
            await context.close()
        finally:
            await playwright.stop()
