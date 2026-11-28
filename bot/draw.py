from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import random
import time
from io import BytesIO
from pathlib import Path
from urllib.parse import quote

import httpx
from PIL import Image

from .config import Config
from .llm import DeepSeekClient, LLMError

log = logging.getLogger("draw")

BLOCKED_WORDS = (
    "porn", "nsfw", "nude", "naked", "sex", "hentai", "r18",
    "裸", "色情", "做爱", "性行为", "血腥", "gore", "分尸", "虐杀",
)


class DrawBlocked(RuntimeError):
    pass


class DrawError(RuntimeError):
    pass


class ImageGen:
    """用免费图源出图；出完裁掉右下角水印，再转成 OneBot 图片。"""

    def __init__(self, cfg: Config, llm: DeepSeekClient | None = None) -> None:
        self.cfg = cfg.draw
        self.llm = llm
        self.dir = cfg.root / "data" / "draw"
        try:
            self.dir.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    @property
    def ready(self) -> bool:
        return bool(self.cfg.enabled)

    async def _to_english(self, prompt: str) -> str:
        if self.llm is None:
            return prompt
        try:
            text = await self.llm.chat(
                [
                    {
                        "role": "system",
                        "content": (
                            "Translate the Chinese image request into a concise English "
                            "image-generation prompt. Keep character details, pose, setting, "
                            "style and colors. Output only the English prompt, no quotes, "
                            "no explanation, at most 60 words."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.3,
                max_tokens=180,
            )
        except LLMError:
            return prompt
        text = " ".join((text or "").split()).strip().strip("\"'")
        return text[:500] or prompt

    async def generate(self, prompt: str) -> tuple[str, str]:
        prompt = " ".join((prompt or "").split()).strip()[:500]
        if not prompt:
            raise DrawError("画面描述是空的")
        lowered = prompt.lower()
        if any(word in lowered for word in BLOCKED_WORDS):
            raise DrawBlocked("这个不画")

        english = await self._to_english(prompt)
        full_prompt = (
            english
            + ", high quality illustration, clean composition, "
            "safe for work, no text, no watermark"
        )
        url = (
            "https://image.pollinations.ai/prompt/"
            + quote(full_prompt)
            + f"?width={self.cfg.width}&height={self.cfg.height}"
            + f"&model={quote(self.cfg.model)}&nologo=true"
            + f"&seed={random.randint(1, 10**9)}"
            + "&negative_prompt="
            + quote("nsfw, nude, gore, text, watermark, logo")
        )
        response = None
        try:
            async with httpx.AsyncClient(
                timeout=self.cfg.timeout,
                follow_redirects=True,
                headers={"User-Agent": "Mozilla/5.0"},
            ) as client:
                for attempt in range(3):
                    response = await client.get(url)
                    if response.status_code not in (402, 429, 500, 502, 503, 504):
                        break
                    log.warning(
                        "出图暂时失败 HTTP %s，%.1fs 后重试",
                        response.status_code,
                        2.0 * (attempt + 1),
                    )
                    await asyncio.sleep(2.0 * (attempt + 1))
        except httpx.HTTPError as exc:
            raise DrawError(f"出图请求失败：{exc}") from exc
        if response is None:
            raise DrawError("出图没有返回")
        if response.status_code != 200:
            raise DrawError(f"出图失败：HTTP {response.status_code}")
        content = response.content
        if not content or len(content) > int(self.cfg.max_mb * 1024 * 1024):
            raise DrawError("出图文件为空或太大")
        if not (response.headers.get("content-type") or "").startswith("image/"):
            raise DrawError("图源没有返回图片")

        try:
            image = Image.open(BytesIO(content))
            image.load()
            image = image.convert("RGB")
        except Exception as exc:
            raise DrawError(f"图片解析失败：{exc}") from exc

        width, height = image.size
        crop_height = max(1, height - max(16, int(height * 0.05)))
        image = image.crop((0, 0, width, crop_height))
        buffer = BytesIO()
        image.save(buffer, "JPEG", quality=90)
        data = buffer.getvalue()
        digest = hashlib.sha1(data).hexdigest()[:16]
        path = self.dir / f"{digest}.jpg"
        try:
            path.write_bytes(data)
        except OSError:
            log.debug("绘图保存失败", exc_info=True)
        if not path.is_file():
            raise DrawError("图片保存失败")
        log.info("画好了：%s（%dKB）", prompt[:60], len(data) // 1024)
        return "base64://" + base64.b64encode(data).decode("ascii"), str(path)
