from __future__ import annotations

import asyncio
import base64
import importlib.util
import logging
import os
import re
import subprocess
import tempfile
import time
from io import BytesIO
from pathlib import Path
from typing import Any, Awaitable, Callable
from urllib.parse import unquote, urlparse

import httpx

from .config import Config

log = logging.getLogger("audio")


class AudioReader:
    """把 QQ 语音转成文字：下载 -> ffmpeg 转 wav -> faster-whisper。"""

    def __init__(
        self,
        cfg: Config,
        record_fetcher: Callable[[str], Awaitable[dict[str, Any] | None]] | None = None,
        name: str = "",
    ) -> None:
        self.cfg = cfg.audio
        self.record_fetcher = record_fetcher
        self.name = name
        self.root = cfg.root / "data" / "audio"
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
        self._model: Any = None
        self._model_lock: asyncio.Lock | None = None

    @property
    def ready(self) -> bool:
        return bool(
            self.cfg.enabled
            and importlib.util.find_spec("faster_whisper") is not None
        )

    async def transcribe_segment(self, segment: dict[str, Any]) -> str:
        if not self.ready:
            return ""
        data = await self._load_audio(segment)
        if not data:
            return ""
        try:
            return await asyncio.wait_for(
                self.transcribe_bytes(data), timeout=self.cfg.timeout
            )
        except asyncio.TimeoutError:
            log.warning("语音识别超时")
            return ""

    async def transcribe_bytes(self, data: bytes) -> str:
        wav = await asyncio.to_thread(self._to_wav, data)
        if not wav:
            return ""
        text = await asyncio.to_thread(self._transcribe, wav)
        return text.strip()[:500]

    # ------------------------------------------------------------------ input

    async def _load_audio(self, segment: dict[str, Any]) -> bytes:
        limit = int(self.cfg.max_mb * 1024 * 1024)
        candidates: list[str] = []
        for key in ("url", "file", "path", "base64"):
            value = str(segment.get(key) or "").strip()
            if value:
                if key == "base64" and not value.startswith("base64://"):
                    value = "base64://" + value
                candidates.append(value)

        for raw in candidates:
            data = await self._read_source(raw, limit)
            if data:
                return data
            if self.record_fetcher is not None and not raw.startswith(
                ("http://", "https://", "base64://")
            ):
                fetched = await self.record_fetcher(raw)
                if isinstance(fetched, dict):
                    for key in ("base64", "url", "file", "path"):
                        value = str(fetched.get(key) or "").strip()
                        if value and key == "base64" and not value.startswith("base64://"):
                            value = "base64://" + value
                        if value and value != raw:
                            data = await self._read_source(value, limit)
                            if data:
                                return data
        log.info("没拿到语音文件：%s", segment)
        return b""

    async def _read_source(self, raw: str, limit: int) -> bytes:
        try:
            if raw.startswith("base64://"):
                data = base64.b64decode(raw[9:])
            elif raw.startswith(("http://", "https://")):
                async with httpx.AsyncClient(
                    timeout=25, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}
                ) as client:
                    response = await client.get(raw)
                    response.raise_for_status()
                    data = response.content
            elif raw.startswith("file://"):
                raw_path = unquote(urlparse(raw).path)
                if (
                    raw_path.startswith("/")
                    and len(raw_path) > 2
                    and raw_path[2] == ":"
                ):
                    raw_path = raw_path[1:]
                path = Path(raw_path)
                data = path.read_bytes()
            else:
                path = Path(raw)
                if not path.is_absolute():
                    path = Path.cwd() / path
                data = path.read_bytes() if path.is_file() else b""
        except Exception:
            return b""
        if not data or len(data) > limit:
            return b""
        return data

    # ------------------------------------------------------------------ audio

    def _to_wav(self, data: bytes) -> bytes:
        if data.startswith(b"RIFF"):
            return data
        try:
            import imageio_ffmpeg
        except ImportError:
            log.warning("没有 imageio-ffmpeg，无法转 wav")
            return b""
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.TemporaryDirectory(dir=str(self.root)) as tmp:
            src = Path(tmp) / "in.bin"
            dst = Path(tmp) / "out.wav"
            src.write_bytes(data)
            try:
                subprocess.run(
                    [
                        exe,
                        "-y",
                        "-i",
                        str(src),
                        "-ar",
                        "16000",
                        "-ac",
                        "1",
                        "-f",
                        "wav",
                        str(dst),
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=60,
                )
                return dst.read_bytes()
            except Exception:
                log.warning("语音转 wav 失败", exc_info=True)
                return b""

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        download_root = self.root / "models"
        try:
            self._model = WhisperModel(
                self.cfg.model,
                device=self.cfg.device,
                compute_type=self.cfg.compute_type,
                download_root=str(download_root),
            )
        except Exception as exc:
            log.warning("语音模型加载失败（%s），改 CPU int8：%s", self.cfg.device, exc)
            self._model = WhisperModel(
                self.cfg.model,
                device="cpu",
                compute_type="int8",
                download_root=str(download_root),
            )
        log.info("语音模型已加载：%s（%s）", self.cfg.model, self.cfg.device)
        return self._model

    def _transcribe(self, wav: bytes) -> str:
        model = self._get_model()
        started = time.time()
        segments, info = model.transcribe(
            BytesIO(wav),
            language=self.cfg.language or None,
            initial_prompt=self.cfg.initial_prompt or None,
            vad_filter=True,
            beam_size=1,
            condition_on_previous_text=False,
        )
        parts = []
        for segment in segments:
            text = str(segment.text or "").strip()
            if text:
                parts.append(text)
        text = "".join(parts).strip()
        text = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", text)
        text = re.sub(r"[,，]{2,}", "，", text)
        text = re.sub(r"[!！]{2,}", "！", text)
        try:
            from zhconv import convert

            text = convert(text, "zh-cn")
        except ImportError:
            pass
        if self.name:
            for wrong in ("珠珠", "中珠", "猪猪"):
                text = text.replace(wrong, self.name)
        log.info(
            "语音识别完成：%.1fs 音频，用时 %.1fs",
            float(getattr(info, "duration", 0.0) or 0.0),
            time.time() - started,
        )
        return text.strip()
