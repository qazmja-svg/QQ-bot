from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import random
import time
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse

import httpx
from PIL import Image, ImageOps

from .browser import DEFAULT_USER_AGENT, BrowserAgent, _is_private_host
from .config import Config
from .memory import MemoryStore
from .onebot import OneBotClient
from .persona import Persona
from .util import in_quiet_hours

log = logging.getLogger("social")

AVATAR_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}
IMAGE_BAD_WORDS = (
    "porn", "nsfw", "sex", "hentai", "r18", "裸", "色情", "血腥", "gore",
    "昵图", "素材", "水印", "设计图", "图库", "摄图", "千图", "包图",
    "stock", "shutterstock", "dreamstime", "istockphoto", "gettyimages",
)
IMAGE_BAD_HOSTS = (
    "nipic.com", "nximg.cn", "58pic.com", "699pic.com", "veer.com",
    "shutterstock.com", "dreamstime.com", "istockphoto.com",
    "gettyimages.com", "tukuppt.com", "51miz.com", "zcool.com.cn",
)
AVATAR_PROMPT = """这张图适合做二次元少女头像吗？
第一行只回答 适合 或 不适合，第二行用一句话描述画面。
真人、男性、多人、明显文字/水印、色情或血腥的内容都不适合。"""


class Social:
    """自己发 QQ 空间、定期从候选目录换头像。"""

    def __init__(
        self,
        cfg: Config,
        store: MemoryStore,
        persona: Persona,
        client: OneBotClient,
        browser: BrowserAgent | None = None,
    ) -> None:
        self.cfg = cfg.social
        self.store = store
        self.persona = persona
        self.client = client
        self.browser = browser
        self.vision = getattr(browser, "vision", None) if browser else None
        self.allow_private = cfg.browser.allow_private_hosts
        self.root = cfg.root / "data" / "social"
        avatar_dir = Path(cfg.social.avatar_dir)
        if not avatar_dir.is_absolute():
            avatar_dir = cfg.root / avatar_dir
        self.avatar_dir = avatar_dir
        try:
            self.avatar_dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    # ------------------------------------------------------------------ qzone

    async def maybe_post(
        self,
        text: str,
        kind: str = "life",
        title: str = "",
        query: str = "",
    ) -> bool:
        if not self.cfg.enabled or not self.cfg.auto_qzone:
            return False
        text = (text or "").strip()
        if len(text) < self.cfg.qzone_min_chars:
            return False
        if in_quiet_hours(self.cfg.quiet_hours):
            return False
        if self.cfg.qzone_daily_limit <= 0:
            return False

        day = time.strftime("%Y-%m-%d")
        try:
            posted = int(self.store.get_kv(f"qzone_count:{day}", "0") or 0)
        except ValueError:
            posted = 0
        if posted >= self.cfg.qzone_daily_limit:
            return False

        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        if self.store.get_kv(f"qzone_hash:{digest}", "") == "1":
            return False
        if random.random() > self.cfg.qzone_chance:
            return False

        image = ""
        if self.cfg.qzone_image and self.browser is not None:
            try:
                image = await self._find_qzone_image(title, query)
            except Exception:
                log.exception("空间配图搜索失败，改发纯文字")
        images = [image] if image else []

        try:
            tid = await self.client.send_qzone(
                text,
                images=images,
                ugc_right=self.cfg.qzone_ugc_right,
                target_uins=[],
            )
        except Exception as exc:
            log.warning("发QQ空间失败：%s", exc)
            return False

        self.store.bump_kv(f"qzone_count:{day}")
        self.store.set_kv(f"last_qzone:{day}", time.time())
        self.store.set_kv(f"qzone_hash:{digest}", "1")
        self.store.add_memory(
            f"我在QQ空间发了：{text[:400]}",
            kind="episode",
            subject="self",
            scope=None,
            importance=0.6,
            source="social",
        )
        self.persona.record("social", f"发QQ空间：{text[:80]}")
        log.info(
            "已发QQ空间（%s，权限 %d，%s）：%s",
            tid or "无tid",
            self.cfg.qzone_ugc_right,
            "带图" if image else "纯文字",
            text[:80],
        )
        return True

    async def fetch_image_b64(self, query: str, min_side: int = 300) -> str:
        """按关键词找一张图，返回 OneBot 可直接发送的 base64 字符串。"""
        query = (query or "").strip()
        if not query or self.browser is None:
            return ""
        try:
            candidates = await self.browser.search_images(query, limit=10)
        except Exception:
            log.exception("图片搜索失败")
            return ""
        for candidate in candidates[:6]:
            image = await self._download_image(
                candidate.get("url", ""),
                min_side=min_side,
                title=candidate.get("title", ""),
            )
            if image is None:
                continue
            try:
                image.thumbnail((1600, 1600))
                buffer = BytesIO()
                image.save(buffer, "JPEG", quality=88)
                encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
                log.info(
                    "图片素材：%s（%s）",
                    query,
                    candidate.get("title", "")[:60],
                )
                return "base64://" + encoded
            except Exception:
                continue
        return ""

    async def _find_qzone_image(self, title: str, query: str) -> str:
        image_query = query.strip() or self.cfg.qzone_image_query.strip()
        return await self.fetch_image_b64(image_query)

    # ----------------------------------------------------------------- avatar

    async def maybe_change_avatar(self) -> bool:
        if not self.cfg.enabled or not self.cfg.auto_avatar:
            return False
        if in_quiet_hours(self.cfg.quiet_hours):
            return False
        try:
            files = [
                path
                for path in self.avatar_dir.iterdir()
                if path.is_file() and path.suffix.lower() in AVATAR_SUFFIXES
            ]
        except OSError:
            files = []

        now = time.time()
        last = 0.0
        try:
            last = float(self.store.get_kv("social_avatar_last", "0") or 0)
        except ValueError:
            pass
        if files:
            if now - last < self.cfg.avatar_interval_days * 86400:
                return False
        else:
            if not self.cfg.avatar_search or self.browser is None:
                return False
            try:
                next_at = float(self.store.get_kv("social_avatar_next", "0") or 0)
            except ValueError:
                next_at = 0.0
            if next_at and now < next_at:
                return False

        chosen: Path | None = None
        if files:
            previous = self.store.get_kv("social_avatar_file", "")
            candidates = [path for path in files if path.name != previous] or files
            chosen = random.choice(candidates)
        else:
            chosen = await self._find_web_avatar()
            if chosen is None:
                self.store.set_kv("social_avatar_next", time.time() + 6 * 3600)
                return False
        if chosen is None:
            return False

        try:
            data = chosen.read_bytes()
        except OSError as exc:
            log.warning("读取头像失败：%s", exc)
            return False
        if not data or len(data) > 8 * 1024 * 1024:
            log.warning("头像文件为空或超过 8MB：%s", chosen.name)
            return False

        encoded = base64.b64encode(data).decode("ascii")
        try:
            await self.client.set_avatar(f"base64://{encoded}")
        except Exception as exc:
            log.warning("换头像失败：%s", exc)
            return False

        self.store.set_kv("social_avatar_last", time.time())
        self.store.set_kv("social_avatar_file", chosen.name)
        self.store.set_kv(
            "social_avatar_next",
            time.time() + self.cfg.avatar_interval_days * 86400,
        )
        self.store.add_memory(
            f"我换了QQ头像：{chosen.name}",
            kind="episode",
            subject="self",
            scope=None,
            importance=0.5,
            source="social",
        )
        self.persona.record("social", f"换头像：{chosen.name}")
        log.info("已更换QQ头像：%s", chosen.name)
        return True

    async def _find_web_avatar(self) -> Path | None:
        if self.browser is None:
            return None
        query = self.cfg.avatar_query.strip()
        if not query:
            return None
        try:
            candidates = await self.browser.search_images(
                query, limit=12, face_portrait=False
            )
        except Exception:
            log.exception("头像图片搜索失败")
            return None

        for candidate in candidates[:4]:
            image = await self._download_image(
                candidate.get("url", ""),
                min_side=256,
                title=candidate.get("title", ""),
            )
            if image is None:
                continue
            width, height = image.size
            if height > 64:
                image = image.crop((0, 0, width, int(height * 0.9)))
            square = ImageOps.fit(image, (512, 512))
            stamp = int(time.time() * 1000)
            check_path = self.avatar_dir / f"_check-{stamp}.jpg"
            try:
                square.save(check_path, "JPEG", quality=90)
            except Exception:
                continue

            if self.cfg.avatar_vision_check and self.vision is not None:
                try:
                    description = await self.vision.describe_file(
                        check_path,
                        AVATAR_PROMPT,
                        max_chars=240,
                        max_tokens=700,
                    )
                except Exception:
                    log.warning("头像视觉检查失败，跳过这张")
                    check_path.unlink(missing_ok=True)
                    continue
                lowered = description.lower()
                rejected = (
                    not description
                    or "不适合" in description
                    or "男性" in description
                    or "真人" in description
                    or "色情" in description
                    or "血腥" in description
                    or "水印" in description
                )
                log.info(
                    "头像候选（%s）：%s | %s",
                    "跳过" if rejected else "接受",
                    candidate.get("title", "")[:60],
                    description[:100],
                )
                if rejected:
                    check_path.unlink(missing_ok=True)
                    continue

            out = self.avatar_dir / f"web-{stamp}.jpg"
            try:
                check_path.replace(out)
            except OSError:
                check_path.unlink(missing_ok=True)
                continue
            log.info(
                "找到网页头像：%s（%s）",
                out.name,
                candidate.get("title", "")[:60],
            )
            return out
        return None

    async def _download_image(
        self, url: str, min_side: int = 300, title: str = ""
    ) -> Image.Image | None:
        url = (url or "").strip()
        if not url:
            return None
        marker = f"{url} {title}".lower()
        if any(word in marker for word in IMAGE_BAD_WORDS):
            return None
        host = (urlparse(url).hostname or "").lower()
        if any(bad in host for bad in IMAGE_BAD_HOSTS):
            return None
        if not self._safe_image_url(url):
            return None

        data = b""
        try:
            async with httpx.AsyncClient(
                timeout=25,
                follow_redirects=False,
                headers={
                    "User-Agent": DEFAULT_USER_AGENT,
                    "Referer": "https://www.bing.com/",
                },
            ) as client:
                current = url
                for _ in range(3):
                    if not self._safe_image_url(current):
                        return None
                    response = await client.get(current)
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            return None
                        current = urljoin(current, location)
                        continue
                    if response.status_code != 200:
                        return None
                    data = response.content
                    break
        except httpx.HTTPError:
            return None

        if not data or len(data) > 8 * 1024 * 1024:
            return None
        try:
            image = Image.open(BytesIO(data))
            image.load()
        except Exception:
            return None
        if image.width < min_side or image.height < min_side:
            return None
        if getattr(image, "is_animated", False):
            image.seek(0)
        return image.convert("RGB")

    def _safe_image_url(self, url: str) -> bool:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"}:
            return False
        if not parsed.hostname:
            return False
        if not self.allow_private and _is_private_host(parsed.hostname):
            return False
        return True

    # --------------------------------------------------------------- scheduler

    async def run_scheduler(self) -> None:
        if not self.cfg.enabled:
            log.info("QQ空间/头像功能已关闭")
            return
        log.info(
            "社交调度已启动：发空间 %s，每天最多 %d 条；头像 %s，每 %d 天",
            "开" if self.cfg.auto_qzone else "关",
            self.cfg.qzone_daily_limit,
            "开" if self.cfg.auto_avatar else "关",
            self.cfg.avatar_interval_days,
        )
        while True:
            try:
                await self.maybe_change_avatar()
            except asyncio.CancelledError:
                raise
            except Exception:
                log.exception("社交调度出错")
            await asyncio.sleep(3600)

    async def close(self) -> None:
        return None
