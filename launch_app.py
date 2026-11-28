"""打开小满的应用窗口（后台自动拉起 NapCat / Bot / 看板）。"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import dashboard  # noqa: E402
from launch_bg import ensure_background  # noqa: E402

def _first_run_shortcut() -> None:
    """第一次启动时在桌面放一个 AI BOT 图标，之后不再动它。"""
    from bot.setup import create_shortcuts

    flag = ROOT / "data" / "shortcut_created.flag"
    if flag.exists():
        return
    try:
        create_shortcuts(ROOT, desktop_only=True)
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("1", encoding="utf-8")
    except Exception:
        pass


if __name__ == "__main__":
    _first_run_shortcut()
    ensure_background()
    raise SystemExit(dashboard.main(["--window"]))
