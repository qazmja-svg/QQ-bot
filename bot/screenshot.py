from __future__ import annotations

import asyncio
import ctypes
import logging
import time
from pathlib import Path

log = logging.getLogger("screenshot")

SCREEN_PROMPT = """这是电脑屏幕截图。先用几句话说明整体在做什么（开了哪些窗口、当前焦点在哪），
再把画面里能看清的关键文字逐字转写出来，尤其是报错、提示、网页标题和正文。
看到密码、验证码、密钥、身份证号、私聊内容这类隐私，不要转写，只说“有隐私内容，我不念”。
不要评价，不要客套，不要分析你的判断过程。"""

PAGE_PROMPT = """这是网页截图。说明页面的整体布局、主要内容和关键文字；
如果有图表、按钮、弹窗或报错，指出大概位置和上面写了什么。不要评价，不要客套。"""


def _dpi_aware() -> None:
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _grab_screen(path: Path) -> Path | None:
    _dpi_aware()
    try:
        from PIL import ImageGrab
    except ImportError:
        log.warning("没有安装 Pillow，截不了屏")
        return None
    try:
        image = ImageGrab.grab(all_screens=True)
    except TypeError:
        image = ImageGrab.grab()
    except Exception as exc:
        log.warning("截屏失败：%s", exc)
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    if image.mode not in ("RGB", "L"):
        image = image.convert("RGB")
    if image.width > 1920:
        ratio = 1920 / float(image.width)
        image = image.resize((1920, max(1, int(image.height * ratio))))
    image.save(path, "JPEG", quality=85)
    return path


async def capture_screen(folder: Path) -> Path | None:
    path = folder / f"screen_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    return await asyncio.to_thread(_grab_screen, path)


async def capture_page(
    page: object, folder: Path, full_page: bool = False
) -> Path | None:
    path = folder / f"page_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        await page.screenshot(
            path=str(path),
            full_page=full_page,
            type="jpeg",
            quality=85,
        )
    except Exception as exc:
        log.warning("网页截图失败：%s", exc)
        return None
    return path


def cleanup(folder: Path, keep: int = 30) -> None:
    try:
        files = sorted(
            folder.glob("*.jpg"),
            key=lambda item: item.stat().st_mtime,
            reverse=True,
        )
        for old in files[max(1, keep):]:
            old.unlink(missing_ok=True)
    except OSError:
        pass
