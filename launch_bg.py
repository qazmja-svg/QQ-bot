"""后台拉起 NapCat / Bot / 看板服务，不弹任何窗口。"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _spawn(args: list[str]) -> None:
    subprocess.Popen(
        [sys.executable, *args],
        cwd=str(ROOT),
        creationflags=NO_WINDOW,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def ensure_background() -> None:
    from bot.napcat_watch import _port_open, launch as launch_napcat

    if not (_port_open(6099) or _port_open(3001)):
        launch_napcat(ROOT)
    if not _port_open(8848):
        _spawn(["dashboard.py"])
    if os.environ.get("AI_BOT_NO_AUTOSTART") != "1":
        _spawn(["botctl.py", "start"])

    for _ in range(40):
        if _port_open(8848) and _port_open(3001):
            return
        time.sleep(0.5)


if __name__ == "__main__":
    ensure_background()
