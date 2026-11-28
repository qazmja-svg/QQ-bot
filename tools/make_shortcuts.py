"""在桌面和开机启动各创建一个 AI BOT 快捷方式。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.setup import create_shortcuts  # noqa: E402

if __name__ == "__main__":
    result = create_shortcuts(ROOT)
    raise SystemExit(0 if result.get("ok") else 1)
