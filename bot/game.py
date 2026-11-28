from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import random
import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

from .config import Config
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .persona import Persona

log = logging.getLogger("game")

DONE_RE = re.compile(
    r"(通关|恭喜|结局|全剧终|真相大白|感谢游玩|你已经完成|THE END)",
    re.I,
)
URL_RE = re.compile(r"^URL：(.+)$", re.M)


class GameSession:
    """自己玩网页解谜：读页面、做一步、记笔记，循环到通关或到上限。"""

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        llm: DeepSeekClient,
        browser: Any,
        engine: Any,
        owner_id: str,
        hint: str = "",
    ) -> None:
        self.cfg = cfg.game
        self.hint = hint
        self.app_cfg = cfg
        self.store = store
        self.persona = persona
        self.llm = llm
        self.browser = browser
        self.engine = engine
        self.owner_id = owner_id
        self.scope = f"private:{owner_id}"
        self._stop = False
        self._recent: list[str] = []
        self._last_url = ""
        self._same_url = 0
        self._url_history: list[str] = []
        self._last_links: list[str] = []
        self._hint_turns = 0
        folder = cfg.root / "data" / "games"
        folder.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha1(self.cfg.url.encode("utf-8")).hexdigest()[:8]
        self.path = folder / f"game_{digest}.json"

    # ------------------------------------------------------------- notebook

    def load(self) -> dict[str, Any]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        raw.setdefault("title", self.cfg.title)
        raw.setdefault("url", self.cfg.url)
        raw.setdefault("visited", [])
        raw.setdefault("tried", [])
        raw.setdefault("clues", [])
        raw.setdefault("failed", [])
        raw.setdefault("summary", "")
        raw.setdefault("progress", "")
        raw.setdefault("hint", "")
        raw.setdefault("question", "")
        raw.setdefault("facts", [])
        raw.setdefault("dead_ends", [])
        raw.setdefault("waiting_hint", False)
        raw.setdefault("plan", "")
        raw.setdefault("hypothesis", "")
        raw.setdefault("pages", {})
        raw.setdefault("last_report", 0.0)
        raw.setdefault("last_report_text", "")
        raw.setdefault("last_url", "")
        raw.setdefault("turns", 0)
        raw.setdefault("status", "idle")
        return raw

    def save(self, note: dict[str, Any]) -> None:
        note["updated"] = time.time()
        try:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(note, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.path)
        except OSError:
            log.debug("游戏笔记保存失败", exc_info=True)

    @staticmethod
    def _add(items: list[str], value: str, limit: int) -> None:
        value = (value or "").strip()
        if not value or value in items:
            return
        items.append(value[:200])
        if len(items) > limit:
            del items[: len(items) - limit]

    def stop(self) -> None:
        self._stop = True

    def status_text(self) -> str:
        note = self.load()
        turns = int(note.get("turns") or 0)
        clues = note.get("clues") or []
        last = str(clues[-1]) if clues else "还没记下什么"
        labels = {
            "playing": "在玩",
            "paused": "暂停",
            "done": "通关",
            "idle": "还没开始",
        }
        status = labels.get(str(note.get("status")), str(note.get("status")))
        progress = str(note.get("progress") or "").strip()
        bits = [f"《{note.get('title')}》第 {turns} 轮，状态 {status}"]
        if progress:
            bits.append(f"进度：{progress[:80]}")
        if last:
            bits.append(f"最近：{last[:80]}")
        return "；".join(bits)

    # ---------------------------------------------------------------- playing

    async def run(self) -> None:
        if not self.cfg.enabled:
            await self._narrate(self.load(), "游戏功能关着，现在玩不了", "游戏状态")
            return
        if self.browser is None:
            await self._narrate(self.load(), "现在没有浏览器，玩不了", "游戏状态")
            return
        note = self.load()
        if note.get("status") == "done":
            await self._narrate(self.load(), "这个游戏之前已经通关过了", "游戏状态")
            return

        note["status"] = "playing"
        note["started"] = note.get("started") or time.time()
        if self.hint and self._meaningful_hint(self.hint):
            note["hint"] = self.hint[:300]
            note["plan"] = "按主人提示：" + self.hint[:50]
            note["hypothesis"] = ""
            self._hint_turns = 6
        elif note.get("hint"):
            self._hint_turns = 6
        note["waiting_hint"] = False
        self.store.set_kv("game_stop", "0")
        self.save(note)
        started = time.time()
        day = time.strftime("%Y-%m-%d")
        try:
            session_start_spent = int(
                self.store.get_kv(f"life_tokens:{day}", "0") or 0
            )
        except ValueError:
            session_start_spent = 0
        last_progress_turn = int(note.get("turns") or 0)
        stuck_limit = random.randint(
            max(5, self.cfg.stuck_turns_min),
            max(self.cfg.stuck_turns_min, self.cfg.stuck_turns_max),
        )

        entry = str(note.get("last_url") or self.cfg.url)
        if entry in ("", "about:blank"):
            entry = self._safe_target(note) if note.get("visited") else self.cfg.url
        try:
            page = self.browser.session.current_page()
            current = str(getattr(page, "url", "") or "") if page else ""
        except Exception:
            current = ""
        if not note.get("last_url") and current and any(
            host in current for host in ("qiandao.com", "miyeji.cn")
        ):
            entry = current
        try:
            state = await self.browser.execute("browser_open", {"url": entry})
        except Exception as exc:
            log.warning("打开游戏失败：%s", exc)
            state = ""
        if not state:
            state = await self.browser.execute("browser_digest", {})
        initial_url = self._current_url(state)
        if initial_url:
            note["last_url"] = initial_url
            self._add(note["visited"], initial_url, 200)
            self.save(note)

        session_turn = 0
        while True:
            if self._stop or self.store.get_kv("game_stop", "0") == "1":
                await self._finish(note, "paused", "主人让你先停，笔记已经留着")
                return
            if time.time() - started > self.cfg.max_minutes * 60:
                await self._finish(note, "paused", "时间到了，今天得先停，笔记已经记下")
                return
            if session_turn >= self.cfg.max_turns:
                await self._finish(note, "paused", "这次玩得够久了，想先歇会儿")
                return
            session_turn += 1
            turn = int(note.get("turns") or 0) + 1
            note["turns"] = turn
            day = time.strftime("%Y-%m-%d")
            try:
                spent = int(self.store.get_kv(f"life_tokens:{day}", "0") or 0)
            except ValueError:
                spent = 0
            if spent >= self.app_cfg.life.daily_token_budget - 2000:
                await self._finish(note, "paused", "今天自主 token 快用完了，得先停")
                return
            if spent - session_start_spent >= self.cfg.session_token_budget:
                await self._finish(
                    note, "paused", "这次会话的 token 到上限了，想先歇会儿"
                )
                return
            if turn - last_progress_turn >= stuck_limit:
                note["waiting_hint"] = True
                url = str(note.get("last_url") or "")
                page_title = url.rstrip("/").split("/")[-1] or "这页"
                if page_title in ("index.html", "index"):
                    page_title = "这页"
                clues = note.get("clues") or []
                clue = str(clues[-1])[:40] if clues else ""
                situation = (
                    f"你在「{page_title}」反复看了 {stuck_limit} 轮，还是没新线索"
                    + (f"，最近记下的是「{clue}」也没下文" if clue else "")
                    + "。想让他给个提示，或者先停一下"
                )
                await self._finish(note, "paused", situation)
                return
            if note.get("last_url") in ("", "about:blank"):
                target = self._safe_target(note)
                log.info("游戏页面无效，重新打开：%s", target)
                state = await self.browser.execute(
                    "browser_open", {"url": target}
                )
                note["last_url"] = target
            elif note.get("last_url"):
                current = await self.browser.execute("browser_digest", {})
                cur_url = self._current_url(current)
                if cur_url and cur_url != note["last_url"]:
                    log.info("游戏页面被切走，切回：%s", note["last_url"])
                    state = await self.browser.execute(
                        "browser_open", {"url": note["last_url"]}
                    )
                else:
                    entry = self._note_page(note, current)
                    if cur_url:
                        self._url_history.append(cur_url)
                        self._url_history = self._url_history[-10:]
                    if (
                        entry
                        and int(entry.get("visits") or 0) > 1
                        and note.get("last_action") != "reread"
                    ):
                        state = self._cached_view(cur_url, entry, current)
                    else:
                        state = current

            current_url = self._current_url(state)
            if "play2048" in (current_url or ""):
                board = await self._board_2048()
                if board:
                    state = board

            is_board_game = "play2048" in (self._current_url(state) or "")
            if self._same_url >= 8 and not is_board_game:
                log.info("同一页卡太久，换个页面")
                action = {
                    "action": "open",
                    "target": self._safe_target(note),
                    "note": "同一页卡太久，先换页",
                }
            else:
                action = await self._decide(note, state, turn)
            if not action:
                await self._finish(note, "paused", "你有点卡住，没想出下一步")
                return

            if (
                self._pingpong()
                and str(action.get("action")) in ("open", "click")
                and str(action.get("target") or "") in self._url_history[-4:]
            ):
                alt = self._unvisited_target(note, state)
                if alt:
                    log.info("检测到来回切页面，改去未访问链接：%s", alt)
                    action = {
                        "action": "open",
                        "target": alt,
                        "note": "别来回切了，换一个没去过的页面",
                    }

            if action.get("done") or str(action.get("action")) == "done":
                summary = str(
                    action.get("note")
                    or action.get("progress")
                    or "看到结局了"
                )
                note["status"] = "done"
                self._add(note["clues"], summary, 100)
                self.save(note)
                await self._remember(note, summary)
                await self._narrate(note, f"你刚通关，最后看到的是：{summary}", "游戏通关")
                return

            if self._hint_turns > 0:
                action = self._hint_override(note, state, action)
                self._hint_turns -= 1

            signature = " ".join(
                str(part)
                for part in (
                    action.get("action"),
                    action.get("target"),
                    action.get("text"),
                )
                if part
            ).strip()
            if (
                signature
                and signature in self._recent[-5:]
                and signature in (note.get("failed") or [])
                and str(action.get("action")) not in (
                    "screenshot", "back", "type", "search", "read", "press"
                )
            ):
                log.info("游戏动作重复，先换页：%s", signature)
                action = {
                    "action": "open",
                    "target": self._safe_target(note),
                    "note": "同一个动作重复了，换个页面",
                }
                signature = "open"
            self._recent.append(signature)
            self._recent = self._recent[-12:]
            page_key_seen = self._page_key(str(note.get("last_url") or ""))
            log.info("游戏动作：%s", signature[:120])
            result = await self._execute(action)
            url = self._current_url(result)
            if url:
                note["last_url"] = url
                self._add(note["visited"], url, 200)
                if url == self._last_url:
                    self._same_url += 1
                else:
                    self._last_url = url
                    self._same_url = 1
            if not url or url == "about:blank":
                target = self._safe_target(note)
                log.info("游戏页面空了，切回：%s", target)
                result = await self.browser.execute(
                    "browser_open", {"url": target}
                )
                note["last_url"] = target
                self._add(note["visited"], target, 200)
                self._last_url = target
                self._same_url = 1
            if action.get("action") == "type" and action.get("text"):
                self._add(note["tried"], str(action["text"]), 200)
            old_clues = len(note.get("clues") or [])
            old_progress = str(note.get("progress") or "")
            if action.get("note"):
                self._add(note["clues"], str(action["note"]), 100)
                note["summary"] = "；".join(note["clues"][-6:])
            if action.get("progress"):
                note["progress"] = str(action["progress"])[:120]
            new_clue = ""
            if len(note.get("clues") or []) > old_clues:
                new_clue = str((note.get("clues") or [])[-1])
            noise = any(
                word in new_clue
                for word in ("404", "没有", "无", "重复", "回", "试", "卡")
            )
            if (
                (new_clue and not noise)
                or str(note.get("progress") or "") != old_progress
            ):
                last_progress_turn = turn
            if action.get("plan"):
                note["plan"] = str(action["plan"])[:160]
            if action.get("hypothesis"):
                note["hypothesis"] = str(action["hypothesis"])[:160]
            if action.get("question"):
                note["question"] = str(action["question"])[:160]
            if action.get("fact"):
                self._add(note["facts"], str(action["fact"])[:160], 40)
            if action.get("dead_end"):
                self._add(note["dead_ends"], str(action["dead_end"])[:120], 30)
            if action.get("page_note") and page_key_seen:
                pages = note.get("pages")
                if isinstance(pages, dict):
                    entry = pages.get(page_key_seen)
                    if isinstance(entry, dict):
                        entry["note"] = str(action["page_note"])[:160]
            if any(word in result for word in ("找不到", "失败", "超时", "没有可读正文")):
                self._add(note["failed"], signature, 60)
            note["last_action"] = signature
            note["last_result"] = result[-500:]
            report = str(action.get("report") or "").strip()
            send_report = ""
            if report and self._should_report(note, report):
                note["last_report"] = time.time()
                note["last_report_text"] = report[:200]
                send_report = report[:300]
            self.save(note)
            if send_report:
                await self._say(send_report)

            if DONE_RE.search(result) and not action.get("note"):
                # 让下一轮自己判断，不直接宣布通关
                log.info("游戏页面出现疑似结局字样，继续确认")

            state = result

    def _page_summary(self, state: str) -> str:
        title = ""
        body = ""
        links: list[str] = []
        comments: list[str] = []
        mode = ""
        for line in (state or "").splitlines():
            if line.startswith("标题："):
                title = line[3:].strip()
            elif line.startswith("正文："):
                body = line[3:].strip()
            elif line.startswith("评论/回复："):
                mode = "comments"
            elif line.startswith("链接："):
                mode = "links"
            elif line.startswith(("小标题：", "可操作：")):
                mode = ""
            elif mode == "links" and line.startswith("- "):
                text = line[2:].strip()
                if " -> " in text:
                    links.append(text.rsplit(" -> ", 1)[-1].strip())
                elif text.startswith("http"):
                    links.append(text)
            elif mode == "comments" and line.startswith("- "):
                comments.append(line[2:].strip())
        summary = title
        if body:
            summary += "\n" + body[:500]
        if comments:
            summary += "\n评论：" + "；".join(comments[:4])[:300]
        if links:
            summary += "\n链接：" + "；".join(links[:6])
        return summary.strip()[:700]

    @staticmethod
    def _page_key(url: str) -> str:
        parsed = urlparse(url)
        if parsed.path.rstrip("/").endswith("search") or "q=" in parsed.query:
            return f"{parsed.scheme}://{parsed.netloc}{parsed.path}"
        return url.split("#", 1)[0]

    def _note_page(self, note: dict[str, Any], state: str) -> dict[str, Any] | None:
        url = self._current_url(state)
        if not url:
            return None
        key = self._page_key(url)
        pages = note.setdefault("pages", {})
        if not isinstance(pages, dict):
            pages = {}
            note["pages"] = pages
        summary = self._page_summary(state)
        digest = hashlib.sha1(summary.encode("utf-8")).hexdigest()[:12]
        entry = pages.get(key)
        if not isinstance(entry, dict):
            entry = {
                "title": (state or "").splitlines()[0][3:].strip()
                if (state or "").startswith("标题：")
                else "",
                "summary": summary,
                "hash": digest,
                "visits": 0,
                "last": 0.0,
                "note": "",
                "url": url,
            }
            pages[key] = entry
        entry["visits"] = int(entry.get("visits") or 0) + 1
        entry["last"] = time.time()
        entry["url"] = url
        if entry.get("hash") != digest and not entry.get("note"):
            entry["summary"] = summary
            entry["hash"] = digest
        if len(pages) > 120:
            kept = sorted(
                pages.items(),
                key=lambda item: float((item[1] or {}).get("last") or 0),
                reverse=True,
            )[:100]
            note["pages"] = dict(kept)
        return entry

    @staticmethod
    def _links_from_state(state: str, limit: int = 8) -> list[str]:
        links: list[str] = []
        for line in (state or "").splitlines():
            if " -> " not in line:
                continue
            url = line.rsplit(" -> ", 1)[-1].strip()
            if url.startswith("http") and url not in links:
                links.append(url)
            if len(links) >= limit:
                break
        return links

    def _cached_view(
        self, url: str, entry: dict[str, Any], state: str = ""
    ) -> str:
        visits = int(entry.get("visits") or 0)
        note = str(entry.get("note") or entry.get("summary") or "").strip()
        links = self._links_from_state(state)
        parts = [
            f"【缓存页面】{entry.get('title') or ''}",
            f"URL：{url}",
            f"你已经看过这个页面 {visits} 次，下面是你的页面印象，不是全文：",
            note or "（还没形成印象）",
        ]
        if links:
            parts.append(
                "当前链接：" + chr(10) + chr(10).join(f"- {item}" for item in links)
            )
        parts.append("如果确实要核对原文，action=reread；否则别再回到这个页面绕。")
        return chr(10).join(parts)

    def _hint_keywords(self, hint: str) -> list[str]:
        words: list[str] = []
        for run in re.findall(r"[一-鿿]{2,}", hint or ""):
            if len(run) <= 6:
                words.append(run)
            for i in range(len(run) - 1):
                words.append(run[i:i + 2])
        stop = {
            "你去", "那里", "这个", "那个", "看看", "一下", "给我",
            "告诉", "继续", "提示", "线索", "页里", "里面",
        }
        result: list[str] = []
        for word in words:
            if word in stop or word in result:
                continue
            result.append(word)
            if len(result) >= 10:
                break
        return result

    def _meaningful_hint(self, text: str) -> bool:
        return bool(self._hint_keywords(text))

    def _hint_override(
        self, note: dict[str, Any], state: str, action: dict[str, Any]
    ) -> dict[str, Any]:
        hint = str(note.get("hint") or "").strip()
        if not hint or self._hint_turns <= 0:
            return action
        search_match = re.search(
            r"(?:搜索框|搜索|搜|输入)(?:里|中|框|一下)?(?:搜|输入)?\s*"
            r"[「“\"]?([一-鿿A-Za-z0-9]{2,20})",
            hint,
        )
        if search_match:
            term = search_match.group(1).strip()
            if term and term not in {"框", "一下", "什么"}:
                url = str(note.get("last_url") or "")
                parsed = urlparse(url)
                if parsed.scheme and parsed.netloc:
                    origin = f"{parsed.scheme}://{parsed.netloc}"
                    if "谜岛" in hint and "/midao/" not in parsed.path:
                        return {
                            "action": "open",
                            "target": origin + "/midao/",
                            "note": "先去谜岛首页的搜索框",
                        }
                    if not parsed.path.rstrip("/").endswith("/midao"):
                        parent = urljoin(url, "./")
                        if parent and parent != url:
                            return {
                                "action": "open",
                                "target": parent,
                                "note": "先去上一级页面找搜索框",
                            }
                self._hint_turns = 0
                return {
                    "action": "search",
                    "target": "搜剧本",
                    "text": term,
                    "note": "按主人提示在搜索框搜",
                }
        url_match = re.search(r"https?://\S+", hint)
        if url_match:
            self._hint_turns = 0
            return {
                "action": "open",
                "target": url_match.group(0).rstrip("，。,.）)"),
                "note": "按主人给的链接打开",
            }
        words = self._hint_keywords(hint)
        if not words:
            return action
        target = str(action.get("target") or action.get("text") or "")
        if target and any(word in target for word in words):
            self._hint_turns = 0
            return action
        for line in (state or "").splitlines():
            if " -> " not in line:
                continue
            text, _, url = line[2:].partition(" -> ") if line.startswith("- ") else line.partition(" -> ")
            url = url.strip()
            text = text.strip()
            if url.startswith("http") and any(
                word in text or word in url for word in words
            ):
                self._hint_turns = 0
                return {
                    "action": "open",
                    "target": url,
                    "note": "按主人提示去这个页面",
                }
        pages = note.get("pages")
        if isinstance(pages, dict):
            for key, entry in pages.items():
                if not isinstance(entry, dict):
                    continue
                hay = " ".join(
                    str(entry.get(item) or "")
                    for item in ("title", "note", "summary", "url")
                ) + " " + str(key)
                if any(word in hay for word in words):
                    url = str(entry.get("url") or key)
                    if url.startswith("http"):
                        self._hint_turns = 0
                        return {
                            "action": "open",
                            "target": url,
                            "note": "按主人提示回到相关页面",
                        }
        return action

    def _unvisited_target(self, note: dict[str, Any], state: str) -> str:
        recent = set(self._url_history[-6:])
        for line in (state or "").splitlines():
            if " -> " not in line:
                continue
            url = line.rsplit(" -> ", 1)[-1].strip()
            if url.startswith("http") and url not in recent:
                return url
        return ""

    def _pingpong(self) -> bool:
        recent = self._url_history[-6:]
        return len(recent) >= 4 and len(set(recent)) <= 2

    def _safe_target(self, note: dict[str, Any]) -> str:
        for url in reversed(note.get("visited") or []):
            text = str(url)
            if (
                text.startswith("http")
                and text != note.get("last_url")
                and "about:blank" not in text
            ):
                return text
        return self.cfg.url

    def _should_report(self, note: dict[str, Any], text: str) -> bool:
        text = text.strip()
        if len(text) < 8:
            return False
        if any(
            word in text
            for word in ("还在", "没找到", "没变化", "重复", "卡住", "继续翻")
        ):
            return False
        try:
            last = float(note.get("last_report") or 0)
        except (TypeError, ValueError):
            last = 0.0
        if time.time() - last < self.cfg.report_min_minutes * 60:
            return False
        return text != str(note.get("last_report_text") or "")

    async def _decide(
        self, note: dict[str, Any], state: str, turn: int
    ) -> dict[str, Any] | None:
        system = (
            f"你是{self.persona.name}，正在自己玩一个网页游戏。"
            "它可能是解谜、文字冒险、关卡/分数类或资源管理类。"
            "你在玩，不是替人操作，也不是解说。只输出一个 JSON 对象。"
        )
        visited = chr(10).join(f"- {item}" for item in (note.get("visited") or [])[-8:])
        tried = "、".join((note.get("tried") or [])[-20:]) or "（还没搜过）"
        clues = chr(10).join(f"- {item}" for item in (note.get("clues") or [])[-6:])
        failed = chr(10).join(f"- {item}" for item in (note.get("failed") or [])[-5:])
        page_lines = []
        pages = note.get("pages")
        if isinstance(pages, dict):
            for key, entry in list(pages.items())[-8:]:
                if not isinstance(entry, dict):
                    continue
                title = str(entry.get("title") or key)[:40]
                meaning = str(entry.get("note") or entry.get("summary") or "")[:60]
                page_lines.append(f"- {title}：{meaning}")
        pages_block = chr(10).join(page_lines)
        facts = chr(10).join(
            f"- {item}" for item in (note.get("facts") or [])[-8:]
        )
        dead_ends = chr(10).join(
            f"- {item}" for item in (note.get("dead_ends") or [])[-5:]
        )
        question = str(note.get("question") or "（还没定，先根据页面/评论定一个要回答的问题）")
        stuck_line = ""
        if self._same_url >= 4:
            stuck_line = (
                f"\n【警告】你在这个页面已经连续 {self._same_url} 轮没有换页。"
                "不要继续点同一个东西；先完整读一遍页面/截图，或者 back 回上一页、"
                "打开另一个已访问页面。\n"
            )
        if self._pingpong():
            stuck_line += (
                "\n【警告】你最近在同样两个页面之间来回切，信息已经看过了。"
                "不要回去；优先点当前页面上还没去过的链接，或者换一个线索。\n"
            )
        hint_block = ""
        if note.get("hint"):
            hint_block = (
                "\n【主人提示（最高优先级）】\n"
                f"{str(note['hint'])[:300]}\n"
                "先按这个提示改路线；提示提到的页面/人名/关键词优先，"
                "别回到之前的计划。提示里的词在页面上找不到入口时，"
                "就用搜索框搜它，或者去论坛/目录里找。\n"
            )
        prompt = f"""游戏：《{note.get('title')}》
第 {turn} 轮。目标：自己玩到通关/看到结局。
{hint_block}
【当前页面】
{state[:2500]}

【现在要回答的问题】
{question}

【只知道这些事实（只写页面/评论里明确看到的）】
{facts or "（还没记）"}

【死路（别再试）】
{dead_ends or "（无）"}

【你的笔记】
搜过的词：{tried}
线索：
{clues or "（还没记）"}
看过的地方：
{pages_block or "（还没形成页面印象）"}
当前进度：{note.get('progress') or "（还没记）"}
主人提示：{note.get('hint') or "（没有）"}
当前计划：{note.get('plan') or "（还没定）"}
当前假设：{note.get('hypothesis') or "（还没定）"}
失败/别重复：
{failed or "（无）"}
上一轮动作：{note.get('last_action') or "（刚开始）"}
{stuck_line}
【规则】
- 主人提示优先于你自己的计划；提示里提到的页面/人名/关键词先找，别按老路线走。
- 先定一个具体问题，再做能回答它的一步；不要无目的地逛首页或重复点开过的页面。
- 事实只写页面/评论里明确看到的；猜测放进 hypothesis，不要把猜的写成 fact。
- 评论/回复里的人名、剧本名、店名、地名，优先当搜索词；先搜，再看结果标题，别直接乱点。
- 连续两步没回答当前问题，就换假设/换搜索词，不要回首页重来。
- 不确定就 search/read/screenshot 去拿信息，不要靠猜。
- 先判断这是什么游戏：解谜就找可疑关键词/链接/搜索框/图片；关卡或分数类就按页面按钮推进；文字冒险就输入命令。
- click 的 target 要写页面上完整的一段文字/链接，不要只写一个字；点不动就换方法，别反复点同一个字。
- 页面上成串的人名、数字、编号可能本身就是线索，不一定能点开；先读排列、首字、尾字或重复规律。
- 评论/回复里出现的人名、剧本名、店名、地名，都可能是下一步搜索词；看到就记下并去搜。
- 一次只做一个动作；不要重复“失败/别重复”里的动作；不要在同一个页面反复点同一个东西。
- 不要离开这个游戏相关站点；不要登录、购买、填真实个人信息。
- 图片/版面看不懂时用 screenshot；搜索/输入用 type，target 留空或写“搜索框”。
- 页面标了【缓存页面】时不要重复读；确实要核对原文才用 reread。
- 需要站内搜索时用 search，输入关键词后点“找剧本/搜索”；不要反复点首页。
- 方向键类游戏（数字拼图、贪吃蛇、赛车）用 press，target 写 left/right/up/down；一次只按一个方向。
- 第一次看懂一个页面时写 page_note（30字内）；之后靠页面印象和新鲜链接走，不要重复读全文。重复页面 page_note 留空。
- 页面明确出现通关/结局才 done；不确定就继续。
- 先用一句“计划”和“假设”定位，再给一个动作；不要长篇推理。
- note 写这一轮新发现的线索或判断，30字内。
- progress 写当前最硬的进度：第几关、多少分、什么资源、第几章、猜了几次；没有变化就留空。
- report 不是进度条：只有你解开一个谜题、进入新阶段或拿到关键证据，想主动跟主人总结时才写1~2句；普通翻页、重复线索、还在找的时候留空。

输出 JSON：
{{"action":"open|click|type|press|search|screenshot|read|reread|back|note|done",
 "target":"链接文字或URL、要点的文字、输入框",
 "text":"type 时要输入的关键词/命令",
 "note":"30字内",
 "question":"现在要回答的具体问题，30字内",
 "fact":"这一轮明确看到的一条事实，30字内；没有就留空",
 "dead_end":"确认走不通的路，20字内；没有就留空",
 "page_note":"第一次看懂这个页面时写一句它是什么/有什么用；重复页面留空",
 "plan":"为了回答问题，下一步最多两步，30字内",
 "hypothesis":"当前最可能的答案/方向，30字内",
 "progress":"当前进度，没有变化留空",
 "report":"想主动汇报的阶段总结，1~2句；没有就留空",
 "reason":"20字内",
 "done":false}}"""
        try:
            data = await self.llm.chat_json(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=500,
            )
        except LLMError as exc:
            log.warning("游戏决策失败：%s", exc)
            return None
        if not isinstance(data, dict):
            return None
        action = str(data.get("action") or "").strip().lower()
        if action not in {
            "open", "click", "type", "press", "search", "screenshot", "read",
            "reread", "back", "note", "done",
        }:
            return None
        return data

    async def _board_2048(self) -> str:
        """2048 的棋盘和提示气泡都靠 JS 画，直接读 DOM，顺便把挡棋盘的关掉。"""
        try:
            page = await self.browser.session.get_page()
            await page.bring_to_front()
            has_intro = await page.evaluate(
                "() => document.body.innerText.includes('WELCOME TO 2048')"
            )
            if has_intro:
                # 在 DOM 里找到气泡，点它右上角的 ×；点不到就把这块浮层删掉
                closed = await page.evaluate(
                    """() => {
                        const leaf = [...document.querySelectorAll('*')].find(
                            n => n.children.length === 0
                                && (n.textContent || '').includes('WELCOME TO 2048')
                        );
                        if (!leaf) return false;
                        let box = leaf;
                        for (let i = 0; i < 4 && box.parentElement; i++) {
                            box = box.parentElement;
                            const r = box.getBoundingClientRect();
                            if (r.width > 120 && r.height > 60) break;
                        }
                        const close = [...box.querySelectorAll('button, div, span')]
                            .find(e => /^[×x✕✖]$/.test((e.textContent || '').trim()));
                        if (close) { close.click(); return true; }
                        box.style.display = 'none';
                        return true;
                    }"""
                )
                log.info("2048 引导气泡处理：%s", closed)
                if not closed:
                    await page.mouse.click(836, 22)
                await page.wait_for_timeout(250)
            try:
                grid = await page.query_selector('.grid-container')
                if grid is not None:
                    await grid.click(position={"x": 12, "y": 12})
                    await page.wait_for_timeout(80)
            except Exception:
                pass
            data = await page.evaluate(
                r"""() => {
                    const out = {};
                    document.querySelectorAll('.tile').forEach(t => {
                        const m = (t.className || '').match(/tile-position-(\d)-(\d)/);
                        const v = (t.innerText || '').trim();
                        if (m && v) out[m[1] + '-' + m[2]] = v;
                    });
                    const scoreEl = document.querySelector('.score-container, .score');
                    return {tiles: out, score: scoreEl ? scoreEl.innerText.trim() : ''};
                }"""
            )
        except Exception:
            log.debug("读 2048 棋盘失败", exc_info=True)
            return ""
        tiles = (data or {}).get("tiles") or {}
        if not tiles:
            return ""
        rows = []
        for row in range(1, 5):
            cells = []
            for col in range(1, 5):
                value = str(tiles.get(f"{col}-{row}") or "0")
                cells.append(f"{value:>4}")
            rows.append(" ".join(cells))
        score = str((data or {}).get("score") or "")
        head = "2048 棋盘（4×4，0 是空格）" + (f"，分数 {score}" if score else "") + "："
        return head + "\n" + "\n".join(rows)

    async def _execute(self, action: dict[str, Any]) -> str:
        name = str(action.get("action") or "").lower()
        target = str(action.get("target") or "").strip()
        text = str(action.get("text") or "").strip()
        try:
            if name == "open" and target:
                return await self.browser.execute(
                    "browser_open", {"url": target}
                )
            if name == "click" and target:
                return await self.browser.execute(
                    "browser_click", {"target": target}
                )
            if name == "type":
                return await self.browser.execute(
                    "browser_type",
                    {"target": target, "text": text, "submit": True},
                )
            if name == "press":
                key_map = {
                    "left": "ArrowLeft",
                    "right": "ArrowRight",
                    "up": "ArrowUp",
                    "down": "ArrowDown",
                    "左": "ArrowLeft",
                    "右": "ArrowRight",
                    "上": "ArrowUp",
                    "下": "ArrowDown",
                }
                key = key_map.get(target.lower(), target or "Enter")
                return await self.browser.execute("browser_press", {"key": key})
            if name == "search":
                try:
                    page = await self.browser.session.get_page()
                    current_url = str(getattr(page, "url", "") or "")
                except Exception:
                    current_url = ""
                parsed = urlparse(current_url)
                if parsed.scheme and parsed.netloc:
                    path = parsed.path.rstrip("/")
                    if "midao" in path and not path.endswith("/midao"):
                        return await self.browser.execute(
                            "browser_open",
                            {"url": f"{parsed.scheme}://{parsed.netloc}/midao/"},
                        )
                await self.browser.execute(
                    "browser_type",
                    {"target": target or "搜索框", "text": text, "submit": False},
                )
                result = await self.browser.execute(
                    "browser_click", {"target": "找剧本"}
                )
                if "找不到" in result:
                    result = await self.browser.execute(
                        "browser_click", {"target": "搜索"}
                    )
                return result
            if name == "screenshot":
                return await self.browser.execute("browser_screenshot", {})
            if name == "back":
                return await self.browser.execute("browser_back", {})
            if name in ("read", "reread"):
                return await self.browser.execute("browser_digest", {})
            if name == "note":
                return "（只记了笔记，没有操作页面）"
        except Exception as exc:
            log.warning("游戏动作失败（%s）：%s", name, exc)
            return f"动作失败：{exc}"
        return "（没有可执行的动作）"

    @staticmethod
    def _current_url(state: str) -> str:
        match = URL_RE.search(state or "")
        return match.group(1).strip() if match else ""

    async def _narrate(
        self, note: dict[str, Any], situation: str, reason: str = "游戏进度"
    ) -> None:
        if getattr(self.cfg, "quiet_reports", True):
            log.info("游戏静默模式，不汇报：%s", situation[:60])
            return
        url = str(note.get("last_url") or "")
        clues = note.get("clues") or []
        clue = str(clues[-1])[:80] if clues else ""
        system = (
            self.persona.render_card()
            + "\n\n你在自己玩网页游戏，正跟主人说现在的情况。"
            "用1~2句短话，像真人随手发消息；不要模板腔，不要播报轮数，"
            "不要解释规则，不要列步骤，不要客套。"
        )
        prompt = (
            f"游戏：《{note.get('title') or self.cfg.title}》\n"
            f"当前页面：{url or '（没记录）'}\n"
            + (f"最近线索：{clue}\n" if clue else "")
            + f"现在的情况：{situation}\n\n直接说1~2句。"
        )
        try:
            reply = await self.llm.chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.9,
                max_tokens=140,
            )
        except LLMError as exc:
            log.warning("游戏状态生成失败：%s", exc)
            return
        text = (reply or "").strip()
        if text:
            await self._say(text, reason=reason)

    async def _say(self, text: str, reason: str = "游戏进度汇报") -> None:
        if reason != "游戏通关":
            try:
                recent = self.store.recent_messages(self.scope, 4)
                last_user = max(
                    (
                        float(msg.get("ts") or 0)
                        for msg in recent
                        if msg.get("role") == "user"
                    ),
                    default=0.0,
                )
                if time.time() - last_user < 180:
                    log.info("主人在聊天，游戏状态先不发")
                    return
            except Exception:
                pass
        try:
            await self.engine.deliver(
                self.scope,
                text,
                allow_followup=False,
                target_messages=1,
                user_id=self.owner_id,
                reason=reason,
            )
        except Exception:
            log.debug("游戏进度发送失败", exc_info=True)

    async def _finish(
        self, note: dict[str, Any], status: str, message: str
    ) -> None:
        note["status"] = status
        self.save(note)
        if status == "paused":
            await self._remember(note, message)
        await self._narrate(
            note,
            message,
            "玩游戏卡住/暂停" if status == "paused" else "游戏进度",
        )

    async def _remember(self, note: dict[str, Any], summary: str) -> None:
        try:
            self.store.add_memory(
                f"玩《{note.get('title')}》：{summary[:200]}",
                kind="episode",
                subject="self",
                scope=None,
                importance=0.55,
                source="game",
            )
            self.persona.record("game", f"玩{note.get('title')}：{summary[:70]}")
            self.persona.save()
        except Exception:
            log.debug("记录游戏进度失败", exc_info=True)
