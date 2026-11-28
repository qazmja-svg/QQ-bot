from __future__ import annotations

import html
import json
import logging
import random
import re
import time
from typing import Any
from urllib.parse import quote

import httpx

from .browser import BrowserAgent
from .crawl import (
    bili_ranking,
    hupu_list,
    hupu_thread,
    xhs_note,
    xhs_note_ids,
)
from .llm import DeepSeekClient, LLMError
from .memory import MemoryStore
from .lexicon import SignalBook
from .persona import Persona
from .scenes import SCENES, SceneNotes
from .util import jaccard, tokenize

log = logging.getLogger("speech")

# 只逛能直接抓的站：贴吧（后台渲染）/ 虎扑（HTTP）/ B站（接口）
SPEECH_SITES = ("贴吧", "虎扑", "B站", "小红书")

SEEN_HOURS = 72
SEEN_MAX = 600

# 学说话的材料先过滤掉这类句子，不让她把擦边/黄腔当语气样本
XHS_SKIP_WORDS = ("招聘", "薪资", "简历", "内推", "求职", "offer", "岗位", "月薪")

LEARN_BLOCK_WORDS = (
    "做爱", "性交", "口交", "肛交", "约炮", "自慰", "裸照", "黄片",
    "色情", "嫖", "处女", "床上表现",
)

FOCUSES = (
    "这轮只看别人怎么开口接话",
    "这轮只看短句怎么收住",
    "这轮只看语气词和过渡怎么说",
    "这轮只看怎么吐槽但不伤人",
    "这轮只看怎么拒绝、怎么说不",
    "这轮只看怎么把一件事讲清楚但不说教",
    "这轮只看别人转发梗图、链接时怎么起头：直接丢、配一句短的，还是带评价",
    "这轮只看别人收到梗图、链接时怎么接：先笑、先吐槽、问出处，还是只发表情",
)
BV_RE = re.compile(r"/video/(BV[0-9A-Za-z]+)")

# 贴吧不靠搜索引擎：直接开吧内页抓帖子链接
TIEBA_FORUMS = ("网络游戏", "lol", "游戏", "steam", "单机游戏")
TIEBA_THREAD_RE = r"^https?://tieba\.baidu\.com/p/\d+"
TIEBA_SKIP_TITLE = (
    "吧规", "公告", "置顶", "签到", "水楼", "招聘", "交易", "广告",
    "申精", "投诉", "反馈", "交友", "群号", "开黑群",
)

# 虎扑列表页能直接开，帖子正文得走移动版
HUPU_LISTS = ("bxj", "nba")

def _thread_score(body: str) -> int:
    score = body.count("亮了(") * 2 + body.count("发布于") + body.count("回复")
    short_lines = sum(1 for line in body.splitlines() if 4 <= len(line) <= 80)
    return score + short_lines // 8


async def _bilibili_samples(url: str) -> str:
    """B站视频：抓公开的弹幕和评论，不需要登录。"""
    match = BV_RE.search(url)
    if not match:
        return ""
    bvid = match.group(1)
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": "https://www.bilibili.com/",
    }
    async with httpx.AsyncClient(
        timeout=20, headers=headers, follow_redirects=True
    ) as client:
        try:
            view = await client.get(
                "https://api.bilibili.com/x/web-interface/view",
                params={"bvid": bvid},
            )
            data = view.json()
        except Exception:
            return ""
        if data.get("code") != 0:
            return ""
        info = data.get("data") or {}
        cid = info.get("cid")
        aid = info.get("aid")
        title = str(info.get("title") or "")[:60]

        lines: list[str] = []
        if cid:
            try:
                xml = await client.get(f"https://comment.bilibili.com/{cid}.xml")
                for raw in re.findall(r"<d[^>]*>(.*?)</d>", xml.text):
                    lines.append(html.unescape(raw))
            except Exception:
                pass
        if aid:
            for page in (1, 2):
                try:
                    reply = await client.get(
                        "https://api.bilibili.com/x/v2/reply",
                        params={"type": 1, "oid": aid, "pn": page, "sort": 2},
                    )
                    payload = reply.json()
                except Exception:
                    break
                if payload.get("code") != 0:
                    break
                replies = ((payload.get("data") or {}).get("replies") or [])
                for item in replies:
                    message = str((item.get("content") or {}).get("message") or "")
                    if message:
                        lines.append(message)
                    for sub in item.get("replies") or []:
                        sub_message = str(
                            (sub.get("content") or {}).get("message") or ""
                        )
                        if sub_message:
                            lines.append(sub_message)

    cleaned: list[str] = []
    seen: set[str] = set()
    for line in lines:
        text = re.sub(r"\s+", " ", html.unescape(line)).strip()
        if not (2 <= len(text) <= 80) or text in seen:
            continue
        seen.add(text)
        cleaned.append(text)
    if not cleaned:
        return ""
    return f"B站《{title}》弹幕/评论：\n" + "\n".join(cleaned[:40])


async def _tieba_threads(browser: BrowserAgent) -> list[str]:
    """开一个吧的帖子列表，按标题链接捞几个帖子。"""
    forum = random.choice(TIEBA_FORUMS)
    url = f"https://tieba.baidu.com/f?kw={quote(forum)}&ie=utf-8"
    try:
        rows = await browser.thread_links(
            url, "a[href*='/p/']", TIEBA_THREAD_RE, limit=30
        )
    except Exception:
        log.exception("贴吧吧内页抓链接失败：%s", forum)
        return []
    seen: set[str] = set()
    links: list[str] = []
    for row in rows:
        href = row.get("url") or ""
        title = row.get("title") or ""
        match = re.search(r"/p/(\d+)", href)
        key = match.group(1) if match else href
        if key in seen:
            continue
        if any(word in title for word in TIEBA_SKIP_TITLE):
            continue
        seen.add(key)
        links.append(href)
    if links:
        log.info("贴吧「%s」吧捞到 %d 个帖子", forum, len(links))
    return links


def _thread_key(url: str) -> str:
    match = (
        re.search(r"/p/(\d+)", url)
        or re.search(r"/(\d{6,})(?:-\d+)?\.html", url)
        or re.search(r"BV([0-9A-Za-z]+)", url)
        or re.search(r"/explore/([0-9a-f]{24})", url)
    )
    return match.group(1) if match else url


def _seen_bucket(store: MemoryStore | None, site: str) -> dict[str, float]:
    if store is None:
        return {}
    try:
        raw = json.loads(store.get_kv("speech_seen", "{}") or "{}")
    except (TypeError, ValueError):
        return {}
    bucket = raw.get(site) if isinstance(raw, dict) else None
    return bucket if isinstance(bucket, dict) else {}


def _seen_ids(store: MemoryStore | None, site: str) -> set[str]:
    now = time.time()
    return {
        key
        for key, ts in _seen_bucket(store, site).items()
        if now - float(ts or 0) < SEEN_HOURS * 3600
    }


def _mark_seen(store: MemoryStore | None, site: str, urls: list[str]) -> None:
    if store is None or not urls:
        return
    try:
        raw = json.loads(store.get_kv("speech_seen", "{}") or "{}")
    except (TypeError, ValueError):
        raw = {}
    if not isinstance(raw, dict):
        raw = {}
    bucket = raw.get(site) if isinstance(raw.get(site), dict) else {}
    now = time.time()
    for url in urls:
        bucket[_thread_key(url)] = now
    raw[site] = dict(
        sorted(bucket.items(), key=lambda item: -float(item[1]))[:SEEN_MAX]
    )
    store.set_kv("speech_seen", json.dumps(raw, ensure_ascii=False))


async def _collect_tieba(
    browser: BrowserAgent,
    pages: list[tuple[int, int, str, str]],
    store: MemoryStore | None = None,
) -> int:
    """贴吧：列表页和帖子都在后台隐藏页里渲染，不开图。"""
    links = await _tieba_threads(browser)
    seen = _seen_ids(store, "贴吧")
    fresh = [url for url in links if _thread_key(url) not in seen]
    if fresh:
        links = fresh
    random.shuffle(links)
    got = 0
    for url in links[:5]:
        body = await browser.thread_text(url, ".pb-text-wrapper", scroll=True)
        if len(body) < 120:
            continue
        # 长贴第一页只渲染十来条回帖，再翻一页
        if body.count("\n") >= 8:
            more = await browser.thread_text(
                re.sub(r"[?&]pn=\d+", "", url)
                + ("&" if "?" in url else "?")
                + "pn=2",
                ".pb-text-wrapper",
                scroll=True,
            )
            if more:
                body = (body + "\n" + more)[:3000]
        pages.append((_thread_score(body), len(body), body, url))
        _mark_seen(store, "贴吧", [url])
        got += 1
        if got >= 2:
            break
    return got


async def _collect_hupu(
    pages: list[tuple[int, int, str, str]],
    store: MemoryStore | None = None,
) -> int:
    """虎扑：列表和帖子都走 HTTP，正文在 __NEXT_DATA__ 里。"""
    seen = _seen_ids(store, "虎扑")
    rows: list[dict[str, str]] = []
    section = ""
    for name in random.sample(HUPU_LISTS, len(HUPU_LISTS)):
        candidates = await hupu_list(name)
        fresh = [row for row in candidates if _thread_key(row["tid"]) not in seen]
        if len(fresh) >= 2:
            rows, section = fresh, name
            break
        if not rows:
            rows, section = candidates, name
    if not rows:
        return 0
    log.info("虎扑「%s」版可用 %d 个帖子", section, len(rows))
    random.shuffle(rows)
    got = 0
    fallback: tuple[int, int, str, str] | None = None
    for row in rows[:12]:
        tid = row["tid"]
        body = await hupu_thread(tid)
        url = f"https://m.hupu.com/bbs/{tid}.html"
        if len(body) < 150:
            if body and (fallback is None or len(body) > fallback[1]):
                fallback = (_thread_score(body), len(body), body, url)
            continue
        pages.append((_thread_score(body), len(body), body, url))
        _mark_seen(store, "虎扑", [url])
        got += 1
        if got >= 2:
            break
    if got == 0 and fallback is not None and fallback[1] >= 60:
        pages.append(fallback)
        _mark_seen(store, "虎扑", [fallback[3]])
        got = 1
    return got


async def _collect_xhs(
    browser: BrowserAgent,
    pages: list[tuple[int, int, str, str]],
    store: MemoryStore | None = None,
) -> int:
    """小红书：首页拿笔记 id，笔记正文纯 HTTP 抓。"""
    cookies = await browser.cookies(["https://www.xiaohongshu.com"])
    if not cookies:
        log.info("小红书没有登录态")
        return 0
    ids = await xhs_note_ids(cookies)
    if not ids:
        return 0
    seen = _seen_ids(store, "小红书")
    fresh = [path for path in ids if _thread_key(path) not in seen]
    if fresh:
        ids = fresh
    log.info("小红书拿到 %d 篇笔记", len(ids))
    random.shuffle(ids)
    texts: list[str] = []
    urls: list[str] = []
    for path in ids[:5]:
        body = await xhs_note(path, cookies)
        if len(body) < 40:
            continue
        if any(word in body for word in XHS_SKIP_WORDS):
            continue
        texts.append(body)
        urls.append(
            "https://www.xiaohongshu.com" + path.replace("&xsec_source=pc_feed", "")
        )
    merged = "\n".join(texts)
    if len(merged) < 150:
        return 0
    pages.append(
        (_thread_score(merged), len(merged), merged[:3000], urls[0] if urls else "")
    )
    _mark_seen(store, "小红书", urls)
    return 1


async def _collect_bili(
    pages: list[tuple[int, int, str, str]],
    store: MemoryStore | None = None,
) -> int:
    """B站：官方榜单直接拿热门视频，再抓弹幕和评论。"""
    urls = await bili_ranking()
    if not urls:
        return 0
    seen = _seen_ids(store, "B站")
    fresh = [url for url in urls if _thread_key(url) not in seen]
    if fresh:
        urls = fresh
    random.shuffle(urls)
    got = 0
    for url in urls[:4]:
        body = await _bilibili_samples(url)
        if len(body) < 150:
            continue
        pages.append((60, len(body), body, url))
        _mark_seen(store, "B站", [url])
        got += 1
        if got >= 2:
            break
    return got


async def _gather(
    browser: BrowserAgent, store: MemoryStore | None = None
) -> tuple[str, list[str], list[str]]:
    """按站轮着抓：不用搜索引擎，直接开列表页。一轮两个站。"""
    total = len(SPEECH_SITES)
    cursor = 0
    if store is not None:
        try:
            cursor = int(store.get_kv("speech_site_cursor", "0") or 0)
        except ValueError:
            cursor = 0
    order = [(cursor + step) % total for step in range(total)]

    pages: list[tuple[int, int, str, str]] = []
    visited: list[str] = []
    for index in order:
        if len(pages) >= 2:
            break
        name = SPEECH_SITES[index]
        try:
            if name == "贴吧":
                got = await _collect_tieba(browser, pages, store)
            elif name == "虎扑":
                got = await _collect_hupu(pages, store)
            elif name == "小红书":
                got = await _collect_xhs(browser, pages, store)
            else:
                got = await _collect_bili(pages, store)
        except Exception:
            log.exception("%s 这轮抓取出错", name)
            got = 0
        if got:
            visited.append(name)
            log.info("%s：抓到 %d 段材料", name, got)

    if store is not None:
        store.set_kv("speech_site_cursor", (cursor + 1) % total)

    pages.sort(key=lambda item: (item[0], item[1]), reverse=True)
    picked = [item for item in pages if item[0] >= 6][:2] or pages[:2]
    texts: list[str] = []
    for item in picked:
        body = "\n".join(
            line
            for line in item[2].splitlines()
            if line and not any(word in line for word in LEARN_BLOCK_WORDS)
        )
        if body:
            texts.append(body[:3000])
    return (
        "\n\n---\n\n".join(texts),
        [item[3] for item in picked],
        visited,
    )


def _prompt(persona: Persona, corpus: str, focus: str = "") -> str:
    recent = "；".join(note["text"] for note in persona.style_notes[-8:]) or "（还没有）"
    return f"""你是{persona.name}。下面是从论坛、评论区、B站弹幕里摘下来的真人发言，很杂，可能有脏话、吵架、广告、复读。

你要学的是“人怎么说话”，不是学他们说什么，也不是变成他们。

这一轮重点看：{focus}
最近已经写过的说法别再写一遍，换个角度；宁可这轮空着。

挑的时候：
- 只挑语气自然、日常、有节奏的说法；
- 跳过骂人、地域黑、性别对立、政治、荤段子、广告、纯复读梗；
- 不要照抄整句，也不要把网友的俏皮话、梗、一次性段子收进习惯；
- style_notes 只写说话方式：用词、句长、语气词、接话顺序；用肯定句写“她会怎么做”，不要写“不铺垫”“不解释”这种评价词；不要写“遇到X就回Y”的固定应对，也不要写人生建议、沟通技巧、价值观；
- 不要写任何先后步骤：先/再/然后/接着/第一步都不要；只写“该说什么样的话、往哪个方向说”。好例子：“夸到具体的事上，不空夸”“接住对方的情绪，别急着分析”；坏例子：“先笑一下，再问出处”“先应一声，再说自己的看法”；
- sharing_notes 只写别人转发梗图/链接时该说什么样的话：是只丢链接、配一句反应，还是带一句自己的判断；写方向，不写先后步骤；最多 2 条，30 字内；不要写台词或引号；
- reaction_notes 只写别人收到梗图/链接时该往哪个方向接：接情绪、问出处、吐槽，还是只发表情；回几个字、是否点评画面；不要写先后步骤、不要写台词或引号；
- sharing_notes / reaction_notes 都不要写“遇到X就Y”或“每次/当…就…”；没有就空数组；
- scene_notes 写日常场景里该说什么样的话，键只能用 comfort（对方难过）、praise（被夸）、tease（被调侃）、request（求助）、apology（道歉）、goodnews（好消息）；每个场景最多 1 条、30 字内；只写方向，不写先后步骤、不写台词；没有就空对象；
- playful_markers：能看出对方在逗/开玩笑的短信号，2~8 字，最多 2 个；不要收普通骂人词，不要收整句；
- serious_markers：能看出对方是认真/生气的短信号，2~8 字，最多 2 个；不要收普通情绪词；
- 好例子：“夸到具体的事上，不空夸”“接住对方的情绪，别急着分析”；坏例子：“先笑一下，再问出处”“说没事，再问接下来怎么办”；
- 不要写带引号的具体句子，除非是“行吧”“那就先这样”这类常用口头语；
- 保持你自己的分寸：偏温柔、直接，偶尔嘴硬但不扎人；
- 如果只有梗、吵架、饭圈黑话，没学到能复用的说法，style_notes 就空着，宁缺毋滥；
- heard 逐字摘 6~10 条你真正看上的原话，短句就行，只为记录你看了什么。

你最近的习惯：{recent}

【网上看到的】
{corpus[:5000]}

只输出 JSON：
{{
  "heard": ["原话1", "原话2"],
  "style_notes": ["适合你的反应方式或节奏，30字以内，可以为空"],
  "sharing_notes": ["别人转发梗图/链接时的起头方式，30字以内，可以为空"],
  "reaction_notes": ["别人收到梗图/链接时的接法，30字以内，可以为空"],
  "scene_notes": {{"comfort": ["对方难过时怎么接，30字以内"]}},
  "playful_markers": ["逗你", "闹着玩"],
  "serious_markers": ["认真的", "真生气"],
  "takeaway": "一句今天学到的东西，像日记，40字以内"
}}"""


async def learn_speech(
    browser: BrowserAgent | None,
    llm: DeepSeekClient,
    persona: Persona,
    store: MemoryStore,
) -> str:
    """去看一会儿网友怎么说话，把适合的部分变成她自己的习惯。"""
    if browser is None:
        return ""
    corpus, urls, sites = await _gather(browser, store)
    if len(corpus) < 250:
        log.info("网上学说话：没读到足够的真人发言")
        return ""

    try:
        focus_index = int(store.get_kv("speech_focus_cursor", "0") or 0)
    except ValueError:
        focus_index = 0
    focus = FOCUSES[focus_index % len(FOCUSES)]
    store.set_kv("speech_focus_cursor", (focus_index + 1) % len(FOCUSES))

    try:
        data: dict[str, Any] = await llm.chat_json(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象，不要解释，不要代码块。"},
                {"role": "user", "content": _prompt(persona, corpus, focus)},
            ],
            temperature=0.6,
            max_tokens=900,
        )
    except LLMError as exc:
        log.warning("网上学说话失败：%s", exc)
        return ""

    heard = [str(item).strip()[:60] for item in (data.get("heard") or []) if str(item).strip()][:12]
    notes = [str(item).strip()[:120] for item in (data.get("style_notes") or []) if str(item).strip()][:2]
    sharing_notes = [str(item).strip()[:80] for item in (data.get("sharing_notes") or []) if str(item).strip()][:2]
    reaction_notes = [str(item).strip()[:80] for item in (data.get("reaction_notes") or []) if str(item).strip()][:2]
    scene_notes = data.get("scene_notes") if isinstance(data.get("scene_notes"), dict) else {}
    playful_markers = [str(item).strip()[:12] for item in (data.get("playful_markers") or []) if str(item).strip()][:2]
    serious_markers = [str(item).strip()[:12] for item in (data.get("serious_markers") or []) if str(item).strip()][:2]
    takeaway = str(data.get("takeaway") or "").strip()[:80]

    recent_notes = [
        str(n.get("text") or "")
        for n in persona.style_notes
        if n.get("origin") == "web"
    ] + [str(n.get("text") or "") for n in persona.style_notes[-5:]]
    added = []
    for note in notes:
        tokens = set(tokenize(note))
        if any(
            jaccard(tokens, set(tokenize(old))) > 0.4
            for old in recent_notes
            if old
        ):
            log.info("这条和已有的太像，不再重复记：%s", note[:40])
            continue
        if persona.add_style_note(note, origin="web"):
            added.append(note)
    if added:
        persona.save()

    scenes = SceneNotes(browser.root)
    pruned = scenes.prune()
    if pruned:
        log.info("清掉 %d 条流程式场景笔记", pruned)
    sharing_added = [n for n in sharing_notes if scenes.add("sharing", n)]
    reaction_added = [n for n in reaction_notes if scenes.add("reaction", n)]
    signal_book = SignalBook(browser.root)
    playful_added = [w for w in playful_markers if signal_book.add("playful", w, "web")]
    serious_added = [w for w in serious_markers if signal_book.add("serious", w, "web")]
    scene_added: list[str] = []
    for scene, items in scene_notes.items():
        if scene not in SCENES or not isinstance(items, list):
            continue
        for item in items[:1]:
            text = str(item).strip()
            if text and scenes.add(scene, text):
                scene_added.append(f"{scene}:{text}")

    if heard or added or sharing_added or reaction_added:
        try:
            root = browser.root / "data" / "speech"
            root.mkdir(parents=True, exist_ok=True)
            with (root / "observations.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(
                    json.dumps(
                        {
                            "ts": time.time(),
                            "urls": urls,
                            "sites": sites,
                            "heard": heard,
                            "style_notes": added,
                            "sharing_notes": sharing_added,
                            "reaction_notes": reaction_added,
                            "scene_notes": scene_added,
                            "playful_markers": playful_added,
                            "serious_markers": serious_added,
                            "takeaway": takeaway,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        except OSError:
            log.debug("说话样本写入失败", exc_info=True)

        signal_detail = "；".join(playful_added + serious_added)
        scene_detail = "；".join(
            sharing_added + reaction_added + scene_added
        )
        if signal_detail:
            scene_detail += f"；语气信号：{signal_detail}"
        detail = "；".join(added) if added else "看了一圈，没挑到合适的"
        if scene_detail:
            detail += f"；转发/接梗：{scene_detail}"
        store.add_memory(
            f"今天在网上看别人聊天，学到：{detail}",
            kind="episode",
            subject="self",
            scope=None,
            importance=0.45,
            source="speech",
        )
        persona.record("speech", f"网上学说话：{detail[:60]}")
        log.info(
            "网上学说话（%s）：%s（样本 %d 条，新增习惯 %d 条，场景 %d 条）",
            "、".join(sites) or "没逛到",
            detail[:80],
            len(heard),
            len(added),
            len(sharing_added) + len(reaction_added) + len(scene_added),
        )

    if takeaway:
        return takeaway
    if added:
        return "看了会儿网上的评论，学了点说话的方式：" + "；".join(added)
    return ""
