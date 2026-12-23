"""Create or update a Windows Desktop shortcut (.lnk) with the custom PRTS app icon."""
from __future__ import annotations

import base64
import ctypes
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent
ICON_PATH = ROOT / "src" / "arknights_voice" / "ui" / "assets" / "app_icon.ico"
RUN_APP = ROOT / "run_app.py"
PYTHONW = ROOT / ".venv-main" / "Scripts" / "pythonw.exe"
PYTHON = ROOT / ".venv-main" / "Scripts" / "python.exe"


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def create_shortcut(desktop_dir: Path | None = None, shortcut_name: str = "PRTS 语音伴随引擎.lnk") -> Path:
    if sys.platform != "win32":
        raise RuntimeError("Windows shortcut creation is only supported on Windows.")
    target = PYTHONW if PYTHONW.is_file() else PYTHON
    if not target.is_file():
        raise FileNotFoundError(f"未找到虚拟环境启动器：{PYTHONW}")
    if not ICON_PATH.is_file():
        raise FileNotFoundError(f"未找到图标文件：{ICON_PATH}")

    if desktop_dir is not None:
        desktop_expr = _ps_quote(str(desktop_dir))
    else:
        desktop_expr = "[Environment]::GetFolderPath('Desktop')"

    ps_script = f"""
$ErrorActionPreference = 'Stop'
$desktop = {desktop_expr}
if (-not (Test-Path -LiteralPath $desktop)) {{
    New-Item -ItemType Directory -Force -Path $desktop | Out-Null
}}
$lnkPath = Join-Path $desktop {_ps_quote(shortcut_name)}
$shell = New-Object -ComObject WScript.Shell
$sc = $shell.CreateShortcut($lnkPath)
$sc.TargetPath = {_ps_quote(str(target))}
$sc.Arguments = {_ps_quote(f'"{RUN_APP}"')}
$sc.WorkingDirectory = {_ps_quote(str(ROOT))}
$sc.IconLocation = {_ps_quote(f'{ICON_PATH},0')}
$sc.Description = {_ps_quote('PRTS 语音伴随引擎 · 离线 AI 剧情伴随配音')}
$sc.Save()
Write-Output $lnkPath
""".strip()

    encoded = base64.b64encode(ps_script.encode("utf-16le")).decode("ascii")
    res = subprocess.run(
        ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        check=True,
    )
    out = res.stdout.strip().splitlines()
    return Path(out[-1]) if out else (Path(desktop_dir or ".") / shortcut_name)


def _msgbox(title: str, text: str, flags: int = 0x40) -> None:
    if sys.platform == "win32":
        try:
            fn = ctypes.windll.user32.MessageBoxW
            fn.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_wchar_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            fn(None, text, title, flags)
        except Exception:
            pass


def main() -> int:
    try:
        lnk = create_shortcut()
        print(f"Created shortcut: {lnk}")
        if "--silent" not in sys.argv:
            _msgbox(
                "桌面快捷方式已创建",
                f"已在桌面创建带自定义图标的快捷方式：\n{lnk}\n\n双击即可无黑框启动 PRTS 语音伴随引擎。",
                0x40,
            )
        return 0
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        if "--silent" not in sys.argv:
            _msgbox("创建桌面快捷方式失败", str(exc), 0x10)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
