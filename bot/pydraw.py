from __future__ import annotations

import ast
import asyncio
import base64
import hashlib
import logging
import os
import re
import shutil
import sys
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image

from .config import Config

log = logging.getLogger("pydraw")

PYDRAW_RE = re.compile(
    r"\[(?:手绘|代码画|pydraw|py画)\s*[:：]\s*([^\]\n]{1,80})\]", re.I
)
CODE_RE = re.compile(r"```(?:python|py)?\s*\n?(.*?)```", re.S | re.I)

ALLOWED_IMPORTS = {
    "PIL", "PIL.Image", "PIL.ImageDraw", "PIL.ImageFilter",
    "PIL.ImageOps", "PIL.ImageFont", "math", "random", "colorsys",
}
BANNED_NAMES = {
    "open", "exec", "eval", "compile", "__import__", "input", "globals",
    "locals", "vars", "getattr", "setattr", "delattr", "dir", "type",
    "object", "super", "memoryview", "breakpoint", "help", "exit", "quit",
}
BANNED_ATTRS = {
    "open", "truetype", "system", "popen", "run", "call", "check_output",
    "read_text", "read_bytes", "write_text", "write_bytes", "unlink",
    "remove", "rmdir", "rename", "eval", "exec", "__getattribute__",
}


class PyDrawError(RuntimeError):
    pass


class PyDrawer:
    """在受限子进程里执行她写的 PIL 代码，产出 out.png。"""

    def __init__(self, cfg: Config) -> None:
        self.cfg = cfg.pydraw
        self.root = cfg.root / "data" / "pydraw"
        try:
            self.root.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass

    @property
    def ready(self) -> bool:
        return bool(self.cfg.enabled)

    def extract(self, raw: str) -> tuple[str, str, str]:
        raw = raw or ""
        tag = PYDRAW_RE.search(raw)
        if not tag:
            return raw, "", ""
        code_match = CODE_RE.search(raw, tag.end()) or CODE_RE.search(raw)
        if not code_match:
            text = (raw[: tag.start()] + raw[tag.end():]).strip()
            return text, tag.group(1).strip(), ""
        text = (
            raw[: tag.start()]
            + raw[tag.end(): code_match.start()]
            + raw[code_match.end():]
        ).strip()
        return text, tag.group(1).strip(), code_match.group(1).strip()

    def _validate(self, code: str) -> None:
        if not code or len(code) > 6000:
            raise PyDrawError("代码为空或太长")
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            raise PyDrawError(f"代码语法错误：{exc}") from exc
        if sum(1 for _ in ast.walk(tree)) > 900:
            raise PyDrawError("代码太复杂")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if alias.name not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                        raise PyDrawError(f"不允许 import {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                root = module.split(".", 1)[0]
                if module not in ALLOWED_IMPORTS and root not in ALLOWED_IMPORTS:
                    raise PyDrawError(f"不允许 import {module}")
            elif isinstance(node, ast.Name):
                if node.id in BANNED_NAMES:
                    raise PyDrawError(f"不允许使用 {node.id}")
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("__") or node.attr in BANNED_ATTRS:
                    raise PyDrawError(f"不允许访问 {node.attr}")
            elif isinstance(node, ast.Call):
                func = node.func
                if isinstance(func, ast.Name) and func.id in BANNED_NAMES:
                    raise PyDrawError(f"不允许调用 {func.id}")
                if isinstance(func, ast.Attribute) and func.attr == "save":
                    if not node.args or not isinstance(node.args[0], ast.Constant):
                        raise PyDrawError("save 必须写简单的文件名")
                    name = str(node.args[0].value)
                    if name != "out.png" or any(ch in name for ch in ("/", "\\", ":", "..")):
                        raise PyDrawError("只允许保存到 out.png")

    @staticmethod
    def _python_exe() -> str:
        exe = sys.executable
        if exe.lower().endswith("pythonw.exe"):
            candidate = exe[: -len("pythonw.exe")] + "python.exe"
            if Path(candidate).is_file():
                return candidate
        return exe

    async def draw(self, code: str) -> tuple[str, str]:
        if not self.cfg.enabled:
            raise PyDrawError("手绘功能没开")
        self._validate(code)
        run_dir = self.root / "runs" / uuid.uuid4().hex[:12]
        run_dir.mkdir(parents=True, exist_ok=True)
        script = run_dir / "draw.py"
        try:
            script.write_text(code, encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONIOENCODING"] = "utf-8"
            env["MPLBACKEND"] = "Agg"
            proc = await asyncio.create_subprocess_exec(
                self._python_exe(),
                "-I",
                "draw.py",
                cwd=str(run_dir),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout, stderr = await asyncio.wait_for(
                    proc.communicate(), timeout=self.cfg.timeout
                )
            except asyncio.TimeoutError as exc:
                proc.kill()
                await proc.wait()
                raise PyDrawError("画图超时") from exc
            out_path = run_dir / "out.png"
            if not out_path.is_file():
                detail = (stderr or stdout or b"").decode("utf-8", "replace")[:300]
                raise PyDrawError(f"没有生成 out.png：{detail}")
            data = out_path.read_bytes()
            if not data or len(data) > int(self.cfg.max_png_mb * 1024 * 1024):
                raise PyDrawError("图片为空或太大")
            try:
                image = Image.open(BytesIO(data))
                image.verify()
            except Exception as exc:
                raise PyDrawError(f"out.png 不是有效图片：{exc}") from exc
            digest = hashlib.sha1(data).hexdigest()[:16]
            target = self.root / f"{digest}.png"
            target.write_bytes(data)
            self._prune()
            log.info("手绘完成：%s（%dKB）", digest, len(data) // 1024)
            return "base64://" + base64.b64encode(data).decode("ascii"), str(target)
        finally:
            shutil.rmtree(run_dir, ignore_errors=True)

    def _prune(self) -> None:
        try:
            files = sorted(
                self.root.glob("*.png"),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            for old in files[50:]:
                old.unlink(missing_ok=True)
        except OSError:
            pass
