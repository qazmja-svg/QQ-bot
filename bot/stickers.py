from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Awaitable, Callable

from .llm import DeepSeekClient, LLMError
from .util import jaccard, tokenize

log = logging.getLogger("stickers")

MAX_STICKERS = 200
SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")
STICKER_WORDS = ("表情包", "梗图", "配字", "meme", "贴纸")


def _suffix(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"GIF8"):
        return ".gif"
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    return ".jpg"


class StickerBook:
    """本地表情包库：记住画面、情绪和意思，同一张图不重复认。"""

    def __init__(
        self,
        root: Path,
        fetch_image: Callable[[str], Awaitable[str]] | None = None,
        llm: DeepSeekClient | None = None,
    ) -> None:
        self.dir = root / "data" / "stickers"
        self.index_path = self.dir / "index.json"
        self.fetch_image = fetch_image
        self.llm = llm
        self._lock = asyncio.Lock()
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self._items = self._load()

    # ------------------------------------------------------------ persistence

    def _load(self) -> list[dict[str, Any]]:
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            raw = []
        if not isinstance(raw, list):
            raw = []
        items = []
        known: set[str] = set()
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = str(item.get("file") or "")
            if name and (self.dir / name).is_file():
                items.append(self._normalize(item))
                known.add(name)
        try:
            for path in self.dir.iterdir():
                if (
                    path.is_file()
                    and path.suffix.lower() in SUFFIXES
                    and path.name not in known
                ):
                    items.append(self._normalize({"file": path.name, "caption": path.stem}))
        except OSError:
            pass
        return items[:MAX_STICKERS]

    @staticmethod
    def _normalize(item: dict[str, Any]) -> dict[str, Any]:
        item = dict(item)
        item.setdefault("caption", "")
        item.setdefault("content", "")
        item.setdefault("emotion", "")
        item.setdefault("meaning", "")
        item.setdefault("tags", [])
        item.setdefault("seen", 0)
        item.setdefault("last_seen", 0.0)
        item.setdefault("added_at", time.time())
        item.setdefault("source", "")
        name = str(item.get("file") or "")
        if not item.get("hash") and name:
            item["hash"] = name.split(".", 1)[0]
        return item

    def _save(self) -> None:
        try:
            tmp = self.index_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps(self._items, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            tmp.replace(self.index_path)
        except OSError:
            log.debug("表情包索引写入失败", exc_info=True)

    def _read_b64(self, name: str) -> str:
        try:
            data = (self.dir / name).read_bytes()
        except OSError:
            return ""
        return "base64://" + base64.b64encode(data).decode("ascii")

    # ---------------------------------------------------------------- lookup

    def find(self, query: str) -> str:
        query = (query or "").strip()
        if not query:
            return ""
        tokens = set(tokenize(query))
        best: dict[str, Any] | None = None
        best_score = 0.0
        for item in self._items:
            text = " ".join(
                str(item.get(key) or "")
                for key in ("caption", "content", "emotion", "meaning")
            ) + " " + " ".join(str(tag) for tag in item.get("tags", []))
            score = jaccard(tokens, set(tokenize(text)))
            if query in text:
                score += 0.3
            if score > best_score:
                best, best_score = item, score
        if best is None or best_score < 0.15:
            return ""
        return self._read_b64(str(best["file"]))

    def random(self) -> str:
        if not self._items:
            return ""
        return self._read_b64(str(self._items[int(time.time()) % len(self._items)]["file"]))

    def stats(self) -> tuple[int, int]:
        return len(self._items), sum(int(item.get("seen") or 0) for item in self._items)

    # ---------------------------------------------------------------- writing

    def add_base64(
        self,
        encoded: str,
        caption: str,
        tags: list[str] | None = None,
        *,
        content: str = "",
        emotion: str = "",
        meaning: str = "",
        source: str = "",
    ) -> bool:
        raw = encoded.split("base64://", 1)[-1]
        try:
            data = base64.b64decode(raw)
        except Exception:
            return False
        return self.add_bytes(
            data,
            caption,
            tags,
            content=content,
            emotion=emotion,
            meaning=meaning,
            source=source,
        )

    def add_bytes(
        self,
        data: bytes,
        caption: str,
        tags: list[str] | None = None,
        *,
        content: str = "",
        emotion: str = "",
        meaning: str = "",
        source: str = "",
    ) -> bool:
        if not data or len(data) > 4 * 1024 * 1024:
            return False
        digest = hashlib.sha1(data).hexdigest()[:16]
        suffix = _suffix(data)
        name = digest + suffix
        path = self.dir / name
        if not path.is_file():
            try:
                path.write_bytes(data)
            except OSError:
                return False
        caption = (caption or "").strip()[:60]
        tags = [str(tag).strip()[:20] for tag in (tags or []) if str(tag).strip()][:8]
        for item in self._items:
            if item.get("file") == name:
                if caption:
                    item["caption"] = caption
                if content:
                    item["content"] = content[:120]
                if emotion:
                    item["emotion"] = emotion[:20]
                if meaning:
                    item["meaning"] = meaning[:60]
                if tags:
                    item["tags"] = tags
                self._save()
                return False
        self._items.append(
            {
                "file": name,
                "hash": digest,
                "caption": caption,
                "content": content[:120],
                "emotion": emotion[:20],
                "meaning": meaning[:60],
                "tags": tags,
                "seen": 0,
                "last_seen": 0.0,
                "added_at": time.time(),
                "source": source,
            }
        )
        if len(self._items) > MAX_STICKERS:
            removed = self._items[:-MAX_STICKERS]
            self._items = self._items[-MAX_STICKERS:]
            for item in removed:
                try:
                    (self.dir / str(item["file"])).unlink(missing_ok=True)
                except OSError:
                    pass
        self._save()
        return True

    async def remember(
        self, data: bytes, description: str
    ) -> tuple[dict[str, Any] | None, bool]:
        """认一张表情包：见过就计数，没见过就先理解再记下来。"""
        if not data:
            return None, False
        digest = hashlib.sha1(data).hexdigest()[:16]
        async with self._lock:
            for item in self._items:
                if item.get("hash") == digest or str(item.get("file", "")).startswith(digest):
                    item["seen"] = int(item.get("seen") or 0) + 1
                    item["last_seen"] = time.time()
                    self._save()
                    return item, False

            meta = await self._understand(description)
            caption = str(meta.get("caption") or description or "表情包")[:40]
            self.add_bytes(
                data,
                caption,
                meta.get("tags") if isinstance(meta.get("tags"), list) else [],
                content=str(meta.get("content") or ""),
                emotion=str(meta.get("emotion") or ""),
                meaning=str(meta.get("meaning") or ""),
                source="inbound",
            )
            for item in self._items:
                if item.get("hash") == digest:
                    item["seen"] = 1
                    item["last_seen"] = time.time()
                    self._save()
                    return item, True
            return None, False

    async def _understand(self, description: str) -> dict[str, Any]:
        if self.llm is None or not description.strip():
            return {}
        prompt = f"""你在给一张表情包做笔记。根据画面描述，提炼它是什么、什么情绪、发出来通常想表达什么。

画面描述：{description[:500]}

只输出 JSON：
{{
  "caption": "你给这张图起的短名，10字以内",
  "content": "画面里是什么，20字以内",
  "emotion": "情绪，比如 无语/好笑/得意/累/害羞/生气/疑惑/摆烂/安慰，10字以内",
  "meaning": "发这张图通常想表达什么，20字以内",
  "tags": ["3~5个搜索关键词"]
}}"""
        try:
            data = await self.llm.chat_json(
                [
                    {
                        "role": "system",
                        "content": "你只输出一个 JSON 对象，不要解释，不要代码块。",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=300,
            )
        except LLMError as exc:
            log.warning("理解表情包失败：%s", exc)
            return {}
        return data if isinstance(data, dict) else {}

    async def resolve(self, query: str) -> str:
        """先找本地，找不到再按关键词上网搜一张。"""
        query = (query or "").strip()[:30]
        if not query:
            return ""
        async with self._lock:
            local = self.find(query)
            if local:
                return local
            if self.fetch_image is None:
                return ""
            try:
                fetched = await self.fetch_image(f"{query} 表情包")
            except Exception:
                log.debug("表情包搜图失败", exc_info=True)
                return ""
            if not fetched:
                return ""
            self.add_base64(
                fetched,
                query,
                [query],
                emotion=query,
                meaning=query,
                source="web",
            )
            return fetched
