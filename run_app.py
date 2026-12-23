"""Main entry point for PRTS Voice Companion.

Safe to double-click directly in Windows Explorer: if launched with system Python
instead of .venv-main, automatically re-launches inside .venv-main and reports
any startup error via both data/startup_error.log and a native Windows dialog.
"""
from __future__ import annotations

import ctypes
import faulthandler
import os
from pathlib import Path
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parent
_CRASH_LOG_FH = None


def _show_error_box(title: str, message: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:
            pass


def _env_has_pkg(venv_dir: Path, pkg: str) -> bool:
    if sys.platform == "win32":
        sp = venv_dir / "Lib" / "site-packages"
        return (sp / pkg).is_dir() or (sp / f"{pkg}.py").is_file()
    return any((p / pkg).is_dir() or (p / f"{pkg}.py").is_file() for p in venv_dir.glob("lib/python*/site-packages"))


def _venv_bin(venv_dir: Path, name: str) -> Path:
    return venv_dir / ("Scripts" if sys.platform == "win32" else "bin") / name


def _environments_ready() -> bool:
    main_venv = ROOT / ".venv-main"
    tts_venv = ROOT / ".venv-tts"
    main_py = _venv_bin(main_venv, "python.exe" if sys.platform == "win32" else "python")
    tts_py = _venv_bin(tts_venv, "python.exe" if sys.platform == "win32" else "python")
    base_ok = (
        main_py.is_file()
        and _env_has_pkg(main_venv, "PySide6")
        and _env_has_pkg(main_venv, "paddleocr")
        and tts_py.is_file()
        and _env_has_pkg(tts_venv, "kokoro")
        and _env_has_pkg(tts_venv, "torch")
    )
    if not base_ok:
        return False
    if (ROOT / "models" / "InternVL2.5-1B" / "config.json").is_file():
        return (
            _env_has_pkg(tts_venv, "transformers")
            and _env_has_pkg(tts_venv, "torchvision")
            and _env_has_pkg(tts_venv, "PIL")
        )
    return True


def _ensure_main_venv() -> None:
    venv_dir = ROOT / ".venv-main"
    venv_pyw = venv_dir / "Scripts" / "pythonw.exe"
    venv_py = _venv_bin(venv_dir, "python.exe" if sys.platform == "win32" else "python")

    try:
        cur_exe = Path(sys.executable).resolve()
        in_venv = venv_py.is_file() and cur_exe.parent.resolve() == venv_py.parent.resolve()
    except Exception:
        in_venv = False

    if (
        not in_venv
        and os.environ.get("PRTS_SKIP_AUTO_SETUP", "") != "1"
        and not _environments_ready()
        and (3, 10) <= sys.version_info < (3, 13)
    ):
        setup_script = ROOT / "scripts" / "setup_envs.py"
        if setup_script.is_file():
            try:
                subprocess.run([sys.executable, str(setup_script), "--auto"], cwd=str(ROOT), check=True)
            except Exception as exc:
                _show_error_box(
                    "PRTS 语音伴随引擎自动部署失败",
                    f"首次启动自动部署运行环境失败：\n{exc}\n\n请尝试双击「安装运行环境.bat」手动部署。",
                )
                raise SystemExit(1)

    if not venv_py.is_file():
        return
    if not in_venv:
        target = venv_pyw if venv_pyw.is_file() else venv_py
        subprocess.Popen([str(target), str(Path(__file__).resolve()), *sys.argv[1:]], cwd=str(ROOT))
        raise SystemExit(0)


_ensure_main_venv()

SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))


def _enable_native_crash_log() -> None:
    global _CRASH_LOG_FH
    try:
        crash_log = ROOT / "data" / "logs" / "native_crash.log"
        crash_log.parent.mkdir(parents=True, exist_ok=True)
        _CRASH_LOG_FH = crash_log.open("a", encoding="utf-8", errors="replace")
        faulthandler.enable(file=_CRASH_LOG_FH, all_threads=True)
    except Exception:
        pass


def _run() -> int:
    _enable_native_crash_log()
    try:
        from arknights_voice.ui.main_app import main

        return main()
    except Exception:
        err_text = traceback.format_exc()
        log_path = ROOT / "data" / "startup_error.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(err_text, encoding="utf-8")
        _show_error_box(
            "PRTS 语音伴随引擎启动失败",
            f"启动发生异常，详细日志已写入：\n{log_path}\n\n{err_text[-800:]}",
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(_run())
