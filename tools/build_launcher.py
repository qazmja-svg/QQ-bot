"""编译 AI BOT.exe 启动器（用 Windows 自带的 C# 编译器，不需要额外依赖）。"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CSC_CANDIDATES = (
    r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    r"C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe",
)


def main() -> int:
    csc = next((path for path in CSC_CANDIDATES if pathlib.Path(path).exists()), None)
    if csc is None:
        print("找不到 csc.exe，无法编译启动器。")
        return 1
    icon = ROOT / "data" / "bot.ico"
    if not icon.exists():
        icon = ROOT / "data" / "zhu.ico"
    out = ROOT / "AI BOT.exe"
    args = [
        csc,
        "-nologo",
        "-target:winexe",
        f"-out:{out}",
        f"-win32icon:{icon}",
        "-r:System.Windows.Forms.dll",
        str(ROOT / "tools" / "launcher.cs"),
    ]
    result = subprocess.run(args, capture_output=True, text=True)
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
        return result.returncode
    print(f"已生成 {out}（{out.stat().st_size} 字节）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
