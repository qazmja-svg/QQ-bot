"""把 QQ 头像做成窗口图标：python tools/make_icon.py 你的QQ号"""

from __future__ import annotations

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from bot.icon import ensure_avatar_icon  # noqa: E402


def main() -> int:
    uin = sys.argv[1] if len(sys.argv) > 1 else ""
    path = ensure_avatar_icon(ROOT, uin, force=True)
    if path is None:
        print("生成失败：检查 QQ 号，或者网络能不能访问 qlogo。")
        return 1
    print(f"窗口图标已生成：{path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
