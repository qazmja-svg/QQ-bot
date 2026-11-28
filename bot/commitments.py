"""可验证的任务：搜索、读文章/书、看视频、写东西。

接下请求后后台真的执行并留下证据；没证据不算完成，聊天里也不许编“看完了”。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

from .llm import LLMError
from .util import clean_reply, tokenize

log = logging.getLogger("commitments")

URL_RE = re.compile(r"https?://[^\s，。；）)】\]\"']+")


def _clean(text: str) -> str:
    return text.strip().strip("：:，,。.!！?？ \n\t")


def detect(text: str) -> dict[str, str] | None:
    """快速规则：只认很明确的“去搜/看视频/读链接/写东西”。"""
    raw = (text or "").strip()
    if not raw:
        return None
    urls = URL_RE.findall(raw)
    if re.search(r"(看|读|打开|看看).{0,8}(视频|b站|B站|bilibili|youtube)", raw):
        return {"intent": "video", "target": urls[0] if urls else "", "instruction": raw}
    book = re.search(r"(?:看|读|翻)(?:看|读|一下|一读)?\s*《([^》]{1,30})》", raw)
    if book:
        return {"intent": "book", "target": book.group(1).strip(), "instruction": raw}
    if urls and re.search(r"(看|读|打开|看看)", raw):
        return {"intent": "read", "target": urls[0], "instruction": raw}
    if re.search(r"(写一篇|写个|写一段|帮我写|写点|总结一下|整理一下)", raw):
        return {"intent": "write", "target": "", "instruction": raw}
    if re.search(r"(搜一下|搜搜|查一下|查查|找一下|帮我搜|帮我查|去搜|去查)", raw):
        target = _after_verb(raw)
        if target:
            return {"intent": "search", "target": target, "instruction": raw}
    return None


def _after_verb(text: str) -> str:
    text = re.sub(
        r"^(?:帮我|给我|替我去|去|你|麻烦你|请)\s*",
        "",
        (text or "").strip(),
    )
    text = re.sub(
        r"^(?:搜一下|搜搜|查一下|查查|找一下|搜|查|找|看看|看一下|看|读一下|读读|读|打开)"
        r"\s*(?:一下|下)?\s*(?:这本书|这篇文章|这个|这篇|这本)?\s*",
        "",
        text,
    )
    return _clean(text).strip("《》「」『』“”\"'")[:300]


VIDEO_HOST_RE = re.compile(
    r"(bilibili\.com/video|youtube\.com/watch|youtu\.be/|"
    r"v\.qq\.com|douyin\.com/video|ixigua\.com)"
)


def _clean_target(target: str) -> str:
    target = (target or "").strip()
    if target.startswith(("http://", "https://")):
        return target
    target = re.sub(
        r"^(?:去|帮我|给我|替我|麻烦你?|你)?\s*"
        r"(?:看看|看一下|去看|看|读一下|读读|读|打开|听听|搜一下|查一下)\s*",
        "",
        target,
    )
    return target.strip(" 	《》「」『』“”\"'。！？，,吧啊呢呀")[:200]


def _parse_chapters(opened: str) -> list[tuple[str, str]]:
    chapters: list[tuple[str, str]] = []
    for line in (opened or "").splitlines():
        line = line.strip()
        if not line.startswith("- ") or ": " not in line:
            continue
        text, url = line[2:].rsplit(": ", 1)
        text = text.strip()
        url = url.strip()
        if url.startswith("http") and re.match(
            r"第[一二三四五六七八九十百零\d]+回", text
        ):
            chapters.append((text, url))
    return chapters


def _parse_results(text: str) -> list[dict[str, str]]:
    lines = (text or "").splitlines()
    out: list[dict[str, str]] = []
    index = 0
    while index < len(lines) - 1:
        match = re.match(r"^\s*\d+\.\s*(.+)$", lines[index])
        url = lines[index + 1].strip()
        if match and url.startswith("http"):
            snippet = lines[index + 2].strip() if index + 2 < len(lines) else ""
            out.append(
                {
                    "title": match.group(1).strip(),
                    "url": url,
                    "snippet": snippet,
                }
            )
            index += 2
            continue
        index += 1
    return out


def _rank_results(
    results: list[dict[str, str]], target: str, video: bool = False
) -> list[dict[str, str]]:
    tokens = set(tokenize(target))
    scored: list[tuple[float, dict[str, str]]] = []
    for item in results:
        if video and not VIDEO_HOST_RE.search(item["url"]):
            continue
        title_tokens = set(tokenize(item["title"] + " " + item["snippet"]))
        overlap = len(tokens & title_tokens) / max(1, len(tokens))
        scored.append((overlap, item))
    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored]


class Commitments:
    def __init__(
        self,
        cfg: Any,
        store: Any,
        persona: Any,
        llm: Any,
        engine: Any,
        browser: Any,
    ) -> None:
        self.cfg = cfg
        self.store = store
        self.persona = persona
        self.llm = llm
        self.engine = engine
        self.browser = browser
        try:
            with store.conn:
                store.conn.execute(
                    "UPDATE commitments SET status = 'pending'"
                    " WHERE status = 'running'"
                )
        except Exception:
            pass

    def detect(self, text: str) -> dict[str, str] | None:
        return detect(text)

    def create(self, scope: str, user_id: str, item: dict[str, str]) -> int:
        return self.store.add_commitment(
            scope,
            user_id,
            item.get("intent") or "search",
            item.get("target") or "",
            item.get("instruction") or "",
            due=time.time() + 8,
        )

    def has_recent(self, scope: str, hours: float = 4.0) -> bool:
        return bool(self.store.recent_commitments(scope, hours))

    def has_completed(self, scope: str, hours: float = 4.0) -> bool:
        return any(
            str(item.get("status") or "") == "done"
            for item in self.store.recent_commitments(scope, hours)
        )

    def recent(self, scope: str, hours: float = 24.0) -> list[dict[str, Any]]:
        return self.store.recent_commitments(scope, hours)

    async def run_loop(self) -> None:
        while True:
            try:
                items = self.store.pending_commitments(1)
                if items:
                    item = items[0]
                    self.store.update_commitment(int(item["id"]), "running")
                    await self._run_item(item)
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("执行任务出错")
            await asyncio.sleep(8)

    async def _run_item(self, item: dict[str, Any]) -> None:
        attempts = int(item.get("attempts") or 0) + 1
        intent = str(item.get("intent") or "")
        try:
            ok, evidence, error = await self._execute(item)
        except Exception as exc:
            ok, evidence, error = False, {}, f"{type(exc).__name__}: {exc}"
        if ok:
            self.store.update_commitment(
                int(item["id"]), "done", evidence, attempts=attempts
            )
            if not (
                evidence.get("partial")
                and self._auto_read(str(item.get("instruction") or ""))
            ):
                try:
                    self.persona.appraise(
                        "task_done",
                        1.0,
                        note=f"完成了{item.get('target') or item.get('intent')}",
                    )
                    coop = float(
                        self.store.get_kv("cooperation", "0.6") or 0.6
                    )
                    duty = float(self.persona.traits.get("duty", 0.5))
                    self.store.set_kv(
                        "cooperation",
                        round(min(1.0, coop + 0.02 + 0.04 * duty), 2),
                    )
                    try:
                        from .money import earn, reward_for_task

                        pay = reward_for_task(
                            str(item.get("instruction") or "")
                        )
                        earn(
                            self.store,
                            pay,
                            f"把答应的事做到了：{item.get('target') or item.get('intent')}",
                        )
                    except Exception:
                        log.debug("结算工钱失败", exc_info=True)
                except Exception:
                    log.debug("任务完成情绪更新失败", exc_info=True)
            if evidence.get("partial") and self._auto_read(
                str(item.get("instruction") or "")
            ):
                self.store.add_commitment(
                    str(item.get("scope") or ""),
                    str(item.get("user_id") or ""),
                    str(item.get("intent") or ""),
                    str(item.get("target") or ""),
                    str(item.get("instruction") or ""),
                    due=time.time() + 15,
                )
                log.info(
                    "自动读书继续：%s（%s）",
                    item.get("target"),
                    evidence.get("progress"),
                )
                return
            self._remember(item, evidence)
            await self._report(item, evidence, "")
            return
        if attempts < 2:
            self.store.update_commitment(
                int(item["id"]),
                "pending",
                evidence,
                attempts=attempts,
                due=time.time() + 60,
            )
            log.info("任务第一次没成，过一分钟再试：%s", intent)
            return
        self.store.update_commitment(
            int(item["id"]), "failed", evidence, attempts=attempts
        )
        try:
            self.persona.appraise(
                "task_failed",
                1.0,
                note=f"没做成{item.get('target') or item.get('intent')}",
            )
            coop = float(self.store.get_kv("cooperation", "0.6") or 0.6)
            self.store.set_kv(
                "cooperation", round(max(0.0, coop - 0.08), 2)
            )
        except Exception:
            log.debug("任务失败情绪更新失败", exc_info=True)
        await self._report(item, evidence, error or "没做成")

    async def classify(
        self, text: str, context: list[str] | None = None
    ) -> dict[str, str] | None:
        """规则没认出来时，让模型判断“这是不是让我去做一件可验证的事”。"""
        quick = detect(text)
        if quick:
            quick["target"] = _clean_target(quick.get("target") or "")
            if quick["intent"] in ("search", "read", "book", "video") and not quick[
                "target"
            ]:
                quick = None
            else:
                return quick
        raw = (text or "").strip()
        if len(raw) < 4:
            return None
        if not re.search(
            r"(看|读|查|搜|写|整理|总结|打开|找|听|翻|帮|去|给我|替我)",
            raw,
        ):
            return None
        if (
            re.search(r"[？?]\s*$", raw)
            and not re.search(r"(帮我|给我|替我|能不能|可以帮|麻烦)", raw)
            and not URL_RE.search(raw)
        ):
            return None
        prompt = """判断主人这句话是不是在让我去做一件可以验证的事：搜索、读文章/书、看视频、写东西、打开链接查东西。

不是在聊天、提问、抱怨、开玩笑，就不要接。
有明确对象才接：链接、书名/文章名、视频名、搜索词；只有“你去看”没有对象就不接。
target 只写要搜的对象/标题/链接，不要把“去看一下”“帮我找”这些动词和语气词写进去。
如果主人说“这个/那个/刚才的”，从最近几句里找具体标题或链接；找不到就不接。
只输出 JSON：
{"is_task": true 或 false, "intent": "search|read|book|video|write", "target": "具体对象", "instruction": "主人的原话"}"""
        try:
            body = raw[:300]
            if context:
                body = "最近几句：" + chr(10) + chr(10).join(context[-6:]) + chr(10) + chr(10) + "主人这句：" + body
            data = await self.llm.chat_json(
                [
                    {"role": "system", "content": prompt},
                    {"role": "user", "content": body},
                ],
                temperature=0.1,
                max_tokens=300,
            )
        except LLMError:
            return None
        if not data.get("is_task"):
            return None
        intent = str(data.get("intent") or "").strip().lower()
        if intent not in ("search", "read", "book", "video", "write"):
            return None
        target = _clean_target(str(data.get("target") or ""))
        if intent in ("search", "read", "book", "video") and not target:
            return None
        return {
            "intent": intent,
            "target": target,
            "instruction": str(data.get("instruction") or raw)[:300],
        }

    def _archive_text(self, target: str, chapter: str, body: str) -> str:
        try:
            name = f"{target}_{chapter}".strip("_")
            name = re.sub(r'[\/:*?"<>|\s]+', "_", name)[:80]
            path = self.cfg.root / "data" / "library" / f"{name}.txt"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
            return str(path.relative_to(self.cfg.root))
        except OSError:
            return ""

    @staticmethod
    def _auto_read(instruction: str) -> bool:
        return bool(
            re.search(r"(完整|全部|整本|看完|读完|不用每|别每|看完再|看完了再)", instruction or "")
        )

    async def _summarize_chapter(
        self, target: str, chapter: str, body: str
    ) -> tuple[str, str]:
        text = body.split("正文：", 1)[-1].strip()
        text = re.sub(r"https?://\S+", "", text)
        text = re.sub(r"(古文岛|古诗文网|百度首页|登录|注册|APP|推荐|诗文|名句|古籍|作者|字词)", "", text)
        text = re.sub(r"\s+", " ", text)[:2500]
        llm = self.llm
        prompt = (
            f"这是《{target}》的{chapter}正文节选。用你自己的话写："
            + '{"summary":"这一回发生了什么，2句，具体到人和事，不抄原文",'
            + '"takeaway":"你读完这一回的一点看法，1句，不要说教"}'
            + chr(10)
            + "不要提网站、网址、章节标题，不要复制原文句子。只输出 JSON。"
            + chr(10) + text
        )
        try:
            data = await llm.chat_json(
                [
                    {"role": "system", "content": f"你是{self.persona.name}。只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.5,
                max_tokens=220,
            )
        except Exception:
            data = {}
        if not data and llm is not self.llm:
            try:
                data = await self.llm.chat_json(
                    [
                        {"role": "system", "content": f"你是{self.persona.name}。只输出 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.5,
                    max_tokens=220,
                )
            except Exception:
                data = {}
        summary = str(data.get("summary") or "").strip()[:400]
        takeaway = str(data.get("takeaway") or "").strip()[:250]
        if not summary:
            summary = text[:220]
        return summary, takeaway

    async def _reflect_on_book(
        self, target: str, chapters: list[str], archives: list[str]
    ) -> dict[str, Any]:
        """读完一本书，生成摘要/感悟/性格与说话方式的小变化。"""
        sample = ""
        try:
            folder = self.cfg.root / "data" / "library"
            files = sorted(
                folder.glob("*.txt"), key=lambda p: p.stat().st_mtime, reverse=True
            )[:3]
            parts = []
            for path in files:
                text = path.read_text(encoding="utf-8", errors="ignore")[:1500]
                if text:
                    parts.append(text)
            sample = (chr(10) + "……" + chr(10)).join(parts)[:5000]
        except OSError:
            sample = ""
        prompt = (
            f"你刚读完了《{target}》。章节："
            + "；".join(chapters[-12:])[:600]
            + chr(10) + chr(10)
            + "片段：" + (sample or "（没有正文片段，只按章节名和你的印象）") + chr(10) + chr(10)
            + "以你自己的视角输出 JSON："
            + '{"summary":"这本书讲了什么，120字内",'
            + '"takeaways":["3到5条具体感悟或看法"],'
            + '"trait_delta":{"warmth":0.0,"snark":0.0,"curiosity":0.0,"patience":0.0,"pride":0.0,"playfulness":0.0,"directness":0.0,"moodiness":0.0,"mischief":0.0},'
            + '"style_notes":["1到2条说话方式的变化，30字内"],'
            + '"self_narrative":"可选，50到150字；不确定就空",'
            + '"interest_changes":{"话题":0.05}}'
            + chr(10)
            + "要求：trait_delta 每项 -0.02~0.02；style_notes 只写说话方向，不写台词、不写条件句；"
            + "只写你从这本书里真的能推出来的，不要编情节。"
        )
        try:
            data = await self.llm.chat_json(
                [
                    {"role": "system", "content": f"你是{self.persona.name}。只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.4,
                max_tokens=900,
            )
        except LLMError:
            return {}
        summary = str(data.get("summary") or "").strip()[:500]
        takeaways = [
            str(item).strip()[:100]
            for item in (data.get("takeaways") or [])
            if str(item).strip()
        ][:5]
        if not summary and not takeaways:
            return {}
        changes = self.persona.apply_reflection(
            data, max_delta=0.02, style_origin="reading"
        )
        if not data.get("style_notes"):
            self.persona.add_style_note(
                "讲看过的书时，先提一个具体情节或人物，再说自己的判断",
                origin="reading",
            )
        self.persona.save()
        if summary:
            self.store.set_kv(f"book_summary:{target}", summary)
            self.store.add_knowledge(
                "book",
                target,
                summary=summary,
                points=takeaways,
            )
            self.store.add_memory(
                f"我读完了《{target}》：{summary}",
                kind="fact",
                subject="self",
                scope=None,
                importance=0.9,
                source="reading",
                visibility="global",
            )
        return {
            "summary": summary,
            "takeaways": takeaways,
            "reflection": changes[:6],
        }

    def _remember(self, item: dict[str, Any], evidence: dict[str, Any]) -> None:
        intent = str(item.get("intent") or "")
        target = str(item.get("target") or "").strip()
        label = {"read": "读", "book": "读", "video": "看", "search": "查"}.get(
            intent, "做"
        )
        summary = str(
            evidence.get("summary")
            or evidence.get("excerpt")
            or evidence.get("result")
            or ""
        ).strip()
        if not summary:
            return
        points = [
            str(item).strip()[:100]
            for item in (evidence.get("takeaways") or [])
            if str(item).strip()
        ][:5]
        kind = {"book": "book", "read": "article", "video": "video", "search": "topic"}.get(
            intent, "note"
        )
        title = str(evidence.get("title") or target or "").strip()
        if not points:
            points = [
                part.strip()[:100]
                for part in re.split(r"[。！？]", summary.replace(chr(10), "。"))
                if len(part.strip()) >= 8
            ][:3]
        try:
            self.store.add_knowledge(
                kind,
                title,
                source=str(evidence.get("url") or target or "")[:500],
                summary=summary[:1200],
                points=points,
            )
        except Exception:
            log.debug("写知识卡失败", exc_info=True)
        text = f"我{label}了「{target[:80]}」：{summary[:500]}"
        try:
            self.store.add_memory(
                text,
                kind="episodic",
                subject="self",
                scope=None,
                importance=0.8,
                source="commitment",
                visibility="global",
            )
        except Exception:
            log.debug("写阅读记忆失败", exc_info=True)

    async def _execute(
        self, item: dict[str, Any]
    ) -> tuple[bool, dict[str, Any], str]:
        if self.browser is None:
            return False, {}, "没有浏览器"
        intent = str(item.get("intent") or "")
        target = str(item.get("target") or "").strip()
        if intent == "search":
            return await self._search(target)
        if intent in {"read", "book"}:
            return await self._read(
                target,
                book=intent == "book",
                auto=self._auto_read(str(item.get("instruction") or "")),
            )
        if intent == "video":
            return await self._video(target)
        if intent == "write":
            return await self._write(str(item.get("instruction") or ""))
        return False, {}, f"不认识的任务：{intent}"

    async def _search(self, query: str) -> tuple[bool, dict[str, Any], str]:
        if not query:
            return False, {}, "没给搜索词"
        result = await self.browser.execute("browser_search", {"query": query})
        result = str(result or "")
        urls = URL_RE.findall(result)
        evidence = {
            "query": query,
            "urls": urls[:5],
            "excerpt": result[:1500],
        }
        if len(result) < 100 or not urls:
            return False, evidence, "搜索结果没读到内容"
        return True, evidence, ""

    async def _read(
        self, target: str, book: bool = False, auto: bool = False
    ) -> tuple[bool, dict[str, Any], str]:
        target = _clean_target(target)
        if not target:
            return False, {}, "没给文章/书名或链接"
        if target.startswith(("http://", "https://")):
            candidates = [target]
            query = ""
            results: list[dict[str, str]] = []
        else:
            source = (
                str(self.store.get_kv(f"book_source:{target}", "") or "")
                if book
                else ""
            )
            if source.startswith("http"):
                candidates = [source]
                query = ""
                results: list[dict[str, str]] = []
            else:
                query = f"{target} 全文 在线阅读" if book else target
                raw = str(
                    await self.browser.execute("browser_search", {"query": query}) or ""
                )
                results = _parse_results(raw)
                ranked = _rank_results(results, target)
                urls = [item["url"] for item in ranked]
                if book:
                    urls = [url for url in urls if not VIDEO_HOST_RE.search(url)]
                if not urls and not book:
                    urls = [
                        url for url in URL_RE.findall(raw)
                        if not VIDEO_HOST_RE.search(url)
                    ]
                candidates = urls[:4]
                if not candidates:
                    return False, {"query": query}, (
                        f"没搜到《{target}》的目录" if book else "没搜到可读的正文"
                    )
        tried: list[dict[str, Any]] = []
        for url in candidates:
            opened = await self.browser.execute(
                "browser_open",
                {"url": url, "scroll": True, "max_chars": 30000, "max_links": 300},
            )
            text = await self.browser.execute(
                "browser_read", {"max_chars": 30000, "max_links": 300}
            )
            body = ((str(opened or "") + chr(10) + str(text or "")).strip())[:60000]
            chapter_links = _parse_chapters(str(opened or ""))
            if book and len(chapter_links) >= 10:
                self.store.set_kv(f"book_source:{target}", url)
                self.store.set_kv(f"book_total:{target}", len(chapter_links))
            if book and auto and len(chapter_links) < 3:
                return False, {"url": url, "why": "只找到片段，没有完整目录"}, (
                    f"只找到《{target}》的片段，没找到完整目录"
                )
            if book and len(
                re.findall(r"第[一二三四五六七八九十百零\d]+回", body)
            ) >= 3:
                chapters = chapter_links
                if not chapters:
                    return False, {"url": url, "why": "只有目录没有章节链接"}, (
                        f"只找到《{target}》的目录，没找到章节链接"
                    )
                try:
                    pos = int(self.store.get_kv(f"book_pos:{target}", "0") or 0)
                except ValueError:
                    pos = 0
                pos = max(0, min(pos, len(chapters) - 1))
                limit = 20 if auto else 1
                start = pos
                read_titles: list[str] = []
                archives: list[str] = []
                last_url = ""
                total_chars = 0
                while pos < len(chapters) and pos - start < limit:
                    chapter_title, chapter_url = chapters[pos]
                    copen = await self.browser.execute(
                        "browser_open",
                        {"url": chapter_url, "scroll": True, "max_chars": 30000, "max_links": 300},
                    )
                    ctext = await self.browser.execute(
                        "browser_read", {"max_chars": 30000, "max_links": 300}
                    )
                    cbody = ((str(copen or "") + chr(10) + str(ctext or "")).strip())[
                        :60000
                    ]
                    if len(cbody) < 500:
                        tried.append(
                            {"url": chapter_url, "chars": len(cbody), "why": "章节正文太短"}
                        )
                        break
                    archive = self._archive_text(target, chapter_title, cbody)
                    if archive:
                        archives.append(archive)
                    try:
                        note, takeaway = await self._summarize_chapter(
                            target, chapter_title, cbody
                        )
                        self.store.add_knowledge(
                            "book",
                            f"{target}·{chapter_title}",
                            source=chapter_url,
                            summary=note,
                            points=[takeaway] if takeaway else [],
                            takeaway=takeaway,
                        )
                    except Exception:
                        log.debug("写章节笔记失败", exc_info=True)
                    read_titles.append(chapter_title)
                    last_url = chapter_url
                    total_chars += len(cbody)
                    pos += 1
                    self.store.set_kv(f"book_pos:{target}", pos)
                if not read_titles:
                    continue
                all_done = pos >= len(chapters)
                if all_done:
                    self.store.set_kv(f"book_pos:{target}", 0)
                evidence = {
                    "url": last_url,
                    "book": True,
                    "title": target,
                    "chapter": read_titles[-1],
                    "chapters": read_titles[-12:],
                    "progress": f"{pos}/{len(chapters)}",
                    "partial": not all_done,
                    "chars": total_chars,
                    "archive": archives[-1] if archives else "",
                    "archives": len(archives),
                    "excerpt": (read_titles[0] + chr(10) + "；".join(read_titles[-12:]))[
                        :2000
                    ],
                }
                if all_done:
                    reflection = await self._reflect_on_book(
                        target, read_titles, archives
                    )
                    evidence.update(reflection)
                return True, evidence, ""
            if len(body) < 200:
                tried.append({"url": url, "chars": len(body), "why": "正文太短"})
                continue
            if not query and target not in body and len(body) < 500:
                tried.append({"url": url, "chars": len(body), "why": "和目标对不上"})
                continue
            if book and target not in body:
                tried.append({"url": url, "chars": len(body), "why": "不像这本书"})
                continue
            evidence = {
                "url": url,
                "book": book,
                "title": next(
                    (item["title"] for item in results if item["url"] == url), ""
                ) or target,
                "chars": len(body),
                "archive": self._archive_text(target, "", body),
                "excerpt": body[:2000],
            }
            return True, evidence, ""
        return False, {
            "query": query,
            "tried": tried[:3],
        }, (f"没找到《{target}》能读的正文" if book else "没找到能读的正文")

    async def _video(self, target: str) -> tuple[bool, dict[str, Any], str]:
        target = _clean_target(target)
        if not target:
            return False, {}, "没给视频链接或视频名"
        if target.startswith(("http://", "https://")):
            url = target
            results: list[dict[str, str]] = []
        else:
            query = f"{target} 视频"
            raw = str(
                await self.browser.execute("browser_search", {"query": query}) or ""
            )
            results = _parse_results(raw)
            ranked = _rank_results(results, target, video=True)
            if not ranked:
                return False, {"query": query}, "没搜到视频"
            url = ranked[0]["url"]
        result = await self.browser.execute(
            "browser_watch_video", {"url": url, "instruction": ""}
        )
        result = str(result or "")
        evidence = {
            "url": url,
            "title": next(
                (item["title"] for item in results if item["url"] == url), ""
            ),
            "result": result[:2000],
            "chars": len(result),
        }
        if len(result) < 50 or "抽帧失败" in result or "超时" in result:
            return False, evidence, "视频没看成/抽帧失败"
        return True, evidence, ""

    async def _write(
        self, instruction: str
    ) -> tuple[bool, dict[str, Any], str]:
        try:
            text = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {
                        "role": "user",
                        "content": (
                            f"对方让你写：{instruction}" + chr(10)
                            + "用你自己的语气写出来，直接给正文，不要解释；"
                            + "不要写成客服、总结或 Markdown 报告。"
                        ),
                    },
                ],
                temperature=0.85,
                max_tokens=1200,
            )
        except LLMError as exc:
            return False, {}, f"写作失败：{exc}"
        text = clean_reply(text or "", self.persona.name).strip()
        if len(text) < 50:
            return False, {"text": text}, "写出来的内容太短"
        path = self.cfg.root / "data" / "commitments"
        path.mkdir(parents=True, exist_ok=True)
        file = path / f"commit_{int(time.time())}.md"
        try:
            file.write_text(text, encoding="utf-8")
        except OSError:
            file = Path()
        return True, {"text": text[:4000], "file": str(file)}, ""

    async def _report(
        self, item: dict[str, Any], evidence: dict[str, Any], error: str
    ) -> None:
        scope = str(item.get("scope") or "")
        user_id = str(item.get("user_id") or "")
        intent = str(item.get("intent") or "")
        instruction = str(item.get("instruction") or "")
        if not scope:
            return
        if intent == "write" and not error:
            text = str(evidence.get("text") or "").strip()
            if text:
                await self.engine.deliver(
                    scope,
                    text,
                    allow_followup=False,
                    user_id=user_id or None,
                    reason="写完了",
                )
                return
        evidence_text = json.dumps(evidence, ensure_ascii=False)[:2000]
        prompt = (
            f"对方让你：{instruction}" + chr(10)
            + f"你实际执行的结果（成功/失败）："
            + ("成功" if not error else "失败：" + error) + chr(10)
            + f"证据：{evidence_text}" + chr(10) + chr(10)
            + "用你的语气告诉对方结果：成功就说你具体看到了/读到了什么，"
            + "失败就只说具体卡在哪：没找到正文、页面打不开、没有这本书的文本。"
            + "不要用困、眼睛酸、看不下去、心情不好当理由，也不要编证据里没有的内容。"
            + "证据里有 progress 就照它说读到第几回；没写全部读完，就不要说全书都看完了。2~3 句。"
        )
        try:
            line = await self.llm.chat(
                [
                    {"role": "system", "content": self.persona.render_card()},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.8,
                max_tokens=220,
            )
        except LLMError:
            line = ""
        line = clean_reply(line or "", self.persona.name).strip()
        if not line:
            line = "没弄成。" if error else "弄好了。"
        if not error and intent in {"read", "book", "video"}:
            try:
                self.store.set_knowledge_takeaway(item.get("target") or "", line)
            except Exception:
                log.debug("写知识看法失败", exc_info=True)
        try:
            reported = float(
                self.store.get_kv(f"task_reported:{scope}", "0") or 0
            )
        except ValueError:
            reported = 0.0
        if time.time() - reported < 300:
            log.info("刚汇报过，不重复报：%s", intent)
            return
        await self.engine.deliver(
            scope,
            line,
            allow_followup=False,
            user_id=user_id or None,
            reason="任务回报",
        )
        self.store.set_kv(f"task_reported:{scope}", str(time.time()))
        log.info("任务回报：%s %s", intent, line[:80])
