"""不走搜索引擎，直接抓社区内容。

贴吧的页面是 JS 壳子，得靠浏览器渲染；虎扑和 B 站有现成的
HTTP 入口，直接请求就行，比开浏览器快得多。
"""

from __future__ import annotations

import html
import json
import logging
import re

import httpx

log = logging.getLogger("crawl")

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0"
)
TAG_RE = re.compile(r"<[^>]+>")
NOISE_RE = re.compile(
    r"(?:x-oss-process|ignore-error|https?://\S+|\?quality=|/>|<\w+)"
)
HUPU_LIST_RE = re.compile(
    r'<a[^>]+href="/(\d{6,})(?:-\d+)?\.html"[^>]*>(.*?)</a>', re.S
)
NEXT_RE = re.compile(
    r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', re.S
)
BILI_RANK = "https://api.bilibili.com/x/web-interface/ranking/v2"
XHS_EXPLORE = "https://www.xiaohongshu.com/explore"
XHS_ID_RE = re.compile(r"/explore/([0-9a-f]{24})")
XHS_LINK_RE = re.compile(r"/explore/([0-9a-f]{24})\?xsec_token=([A-Za-z0-9%_=+-]+)")
XHS_HOME = "https://www.xiaohongshu.com"
XHS_DESC_RE = re.compile(r'"desc":"((?:[^"\\]|\\.)*)"')
XHS_TITLE_RE = re.compile(r'"title":"((?:[^"\\]|\\.)*)"')


def _text(raw: str) -> str:
    text = re.sub(r"\s+", " ", html.unescape(TAG_RE.sub(" ", raw or ""))).strip()
    # 图片/外链残留拼出来的假句子，学进去只会更怪
    if NOISE_RE.search(text):
        return ""
    return text


async def hupu_list(section: str, limit: int = 40) -> list[dict[str, str]]:
    """虎扑版块列表：直接从 HTML 里捞帖子 id 和标题。"""
    url = f"https://bbs.hupu.com/{section}"
    try:
        async with httpx.AsyncClient(
            timeout=20, headers={"User-Agent": UA}, follow_redirects=True
        ) as client:
            resp = await client.get(url)
    except Exception:
        log.debug("虎扑列表抓取失败：%s", section, exc_info=True)
        return []
    if resp.status_code != 200:
        log.info("虎扑列表 %s 返回 %s", section, resp.status_code)
        return []
    best: dict[str, str] = {}
    for tid, inner in HUPU_LIST_RE.findall(resp.text):
        title = _text(inner)
        if len(title) < 4 or title.isdigit():
            continue
        if len(title) > len(best.get(tid, "")):
            best[tid] = title[:80]
    return [{"tid": tid, "title": title} for tid, title in best.items()][:limit]


async def hupu_thread(tid: str) -> str:
    """虎扑帖子：正文和回帖都在页面内嵌的 __NEXT_DATA__ 里。"""
    url = f"https://m.hupu.com/bbs/{tid}.html"
    try:
        async with httpx.AsyncClient(
            timeout=20, headers={"User-Agent": UA}, follow_redirects=True
        ) as client:
            resp = await client.get(url)
    except Exception:
        log.debug("虎扑帖子抓取失败：%s", tid, exc_info=True)
        return ""
    match = NEXT_RE.search(resp.text or "")
    if not match:
        return ""
    try:
        page = json.loads(match.group(1)).get("props", {}).get("pageProps", {})
    except (ValueError, AttributeError):
        return ""
    lines: list[str] = []
    desc = ((page.get("threadInfo") or {}).get("t_desc") or {})
    title = _text(desc.get("title") or "")
    body = _text(desc.get("desc") or "")
    if title:
        lines.append(title)
    # 帖子正文可能是小编写的战报，太长就不当说话样本
    if 20 < len(body) <= 200:
        lines.append(body)
    replies = page.get("initialRepliesData") or {}
    for item in replies.get("initialReplies") or []:
        text = _text(item.get("content") or "")
        if text:
            lines.append(text[:400])
    for item in replies.get("lightReplies") or []:
        text = _text(item.get("content") or "")
        if text and text not in lines:
            lines.append(text[:400])
    return "\n".join(lines)


async def bili_ranking(rid: int = 4, limit: int = 60) -> list[str]:
    """B站排行榜：不用搜索，直接拿当期热门视频的 BV 号。"""
    params = {"rid": rid, "type": "all"}
    try:
        async with httpx.AsyncClient(
            timeout=20,
            headers={"User-Agent": "Mozilla/5.0", "Referer": "https://www.bilibili.com/"},
        ) as client:
            resp = await client.get(BILI_RANK, params=params)
            data = resp.json()
    except Exception:
        log.debug("B站榜单抓取失败", exc_info=True)
        return []
    if data.get("code") != 0:
        log.info("B站榜单返回 %s：%s", data.get("code"), data.get("message"))
        return []
    out: list[str] = []
    for item in (data.get("data") or {}).get("list") or []:
        bvid = str(item.get("bvid") or "")
        if not bvid:
            continue
        out.append(f"https://www.bilibili.com/video/{bvid}")
        if len(out) >= limit:
            break
    return out


def _unescape(raw: str) -> str:
    try:
        return json.loads('"' + raw + '"')
    except ValueError:
        return raw


async def xhs_note_ids(
    cookies: dict[str, str], limit: int = 20
) -> list[str]:
    """小红书首页推荐的笔记 id，不用搜索。"""
    try:
        async with httpx.AsyncClient(
            timeout=20,
            headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"},
            cookies=cookies,
            follow_redirects=True,
        ) as client:
            resp = await client.get(XHS_EXPLORE)
    except Exception:
        log.debug("小红书首页抓取失败", exc_info=True)
        return []
    paths: list[str] = []
    seen: set[str] = set()
    for nid, token in XHS_LINK_RE.findall(resp.text or ""):
        if nid in seen:
            continue
        seen.add(nid)
        # 首页给的笔记必须带着 xsec_token 才能打开
        paths.append(f"/explore/{nid}?xsec_token={token}&xsec_source=pc_feed")
        if len(paths) >= limit:
            break
    if not paths:
        for nid in XHS_ID_RE.findall(resp.text or ""):
            if nid not in seen:
                seen.add(nid)
                paths.append(f"/explore/{nid}")
            if len(paths) >= limit:
                break
    return paths


async def xhs_note(path: str, cookies: dict[str, str]) -> str:
    """小红书笔记：正文在页面的 noteDetailMap 里，评论要登录交互，拿不到。"""
    url = path if path.startswith("http") else XHS_HOME + path
    try:
        async with httpx.AsyncClient(
            timeout=20,
            headers={"User-Agent": UA, "Accept-Language": "zh-CN,zh;q=0.9"},
            cookies=cookies,
            follow_redirects=True,
        ) as client:
            resp = await client.get(url)
    except Exception:
        log.debug("小红书笔记抓取失败：%s", path, exc_info=True)
        return ""
    text = resp.text or ""
    start = text.find('"noteDetailMap"')
    chunk = text[start : start + 60000] if start >= 0 else text
    desc_match = XHS_DESC_RE.search(chunk)
    desc = _unescape(desc_match.group(1)) if desc_match else ""
    title_match = XHS_TITLE_RE.search(chunk)
    title = _unescape(title_match.group(1)) if title_match else ""
    if not desc:
        meta = re.search(r'<meta name="description" content="([^"]*)"', text)
        desc = html.unescape(meta.group(1)) if meta else ""
    # 笔记正文后面常拖一串话题标签，学说话用不上
    desc = re.sub(r"#[^#\n]{1,40}\[话题\]#", " ", desc)
    desc = re.sub(r"(?<!\S)#[^\s#]{1,20}", " ", desc)
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in (title + "\n" + desc).splitlines()
        if line.strip()
    ]
    cleaned = [line for line in lines if not NOISE_RE.search(line)]
    return "\n".join(cleaned)[:3000]
