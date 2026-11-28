"""把机器人 QQ 的头像做成窗口图标。"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

log = logging.getLogger("icon")

SIZES = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]


def ensure_avatar_icon(root: Path, uin: str, force: bool = False) -> Path | None:
    """下载 QQ 头像并转成 data/bot.ico；失败就返回 None。"""
    uin = str(uin or "").strip()
    if not uin.isdigit():
        return None
    target = root / "data" / "bot.ico"
    if target.exists() and not force:
        return target
    try:
        resp = httpx.get(
            f"https://q1.qlogo.cn/g?b=qq&nk={uin}&s=640",
            follow_redirects=True,
            timeout=20,
        )
        resp.raise_for_status()
        image = Image.open(BytesIO(resp.content)).convert("RGBA")
    except Exception:
        log.debug("下载 QQ 头像失败：%s", uin, exc_info=True)
        return None
    width, height = image.size
    side = min(width, height)
    image = image.crop(
        ((width - side) // 2, (height - side) // 2,
         (width - side) // 2 + side, (height - side) // 2 + side)
    )
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        image.save(target, format="ICO", sizes=SIZES)
    except Exception:
        log.debug("写窗口图标失败", exc_info=True)
        return None
    return target


def icon_path(root: Path) -> Path | None:
    for name in ("bot.ico", "zhu.ico"):
        path = root / "data" / name
        if path.exists():
            return path
    return None
