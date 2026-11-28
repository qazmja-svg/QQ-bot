"""用快速登录拉起 NapCat（不弹控制台窗口）。"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.napcat_watch import launch  # noqa: E402

if __name__ == "__main__":
    ok = launch(ROOT)
    raise SystemExit(0 if ok else 1)
