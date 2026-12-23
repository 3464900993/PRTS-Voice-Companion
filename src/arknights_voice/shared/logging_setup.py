"""Structured rotating diagnostic logging for main app & TTS backend troubleshooting."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import platform
import sys
import threading
from typing import Callable


LOG_FORMAT = "%(asctime)s.%(msecs)03d [%(levelname)-5s] [%(name)s] %(message)s"
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S"


class MemoryLogHandler(logging.Handler):
    """Thread-safe ring-buffer log handler pushing formatted lines to optional UI subscribers."""

    def __init__(self, maxlen: int = 2500) -> None:
        super().__init__()
        self._lock = threading.Lock()
        self._records: deque[tuple[int, str]] = deque(maxlen=maxlen)
        self._listeners: list[Callable[[int, str], None]] = []

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            lvl = int(record.levelno)
            with self._lock:
                self._records.append((lvl, msg))
                listeners = list(self._listeners)
            for cb in listeners:
                try:
                    cb(lvl, msg)
                except Exception:
                    pass
        except Exception:
            self.handleError(record)

    def add_listener(self, callback: Callable[[int, str], None]) -> None:
        with self._lock:
            if callback not in self._listeners:
                self._listeners.append(callback)

    def remove_listener(self, callback: Callable[[int, str], None]) -> None:
        with self._lock:
            if callback in self._listeners:
                self._listeners.remove(callback)

    def get_records(self, min_level: int = logging.DEBUG) -> list[str]:
        with self._lock:
            return [msg for lvl, msg in self._records if lvl >= min_level]

    def clear(self) -> None:
        with self._lock:
            self._records.clear()


class DiagnosticLogManager:
    """Centralizes rotating file logs (app.log / tts_backend.log), crash hooks, and report export."""

    def __init__(self, log_dir: Path) -> None:
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.app_log_path = self.log_dir / "app.log"
        self.backend_log_path = self.log_dir / "tts_backend.log"
        self.memory_handler = MemoryLogHandler(maxlen=2500)
        self._file_handler: RotatingFileHandler | None = None
        self._installed = False

    def install(self, level: int = logging.DEBUG) -> logging.Logger:
        """Attach rotating UTF-8 file handler + in-memory handler to the 'arknights_voice' logger."""
        logger = logging.getLogger("arknights_voice")
        logger.setLevel(level)
        logger.propagate = False

        if not self._installed:
            formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=LOG_DATEFMT)

            # Remove any stale handlers from earlier instances in the same interpreter (e.g. pytest)
            for h in list(logger.handlers):
                logger.removeHandler(h)
                try:
                    h.close()
                except Exception:
                    pass

            file_handler = RotatingFileHandler(
                str(self.app_log_path),
                maxBytes=5 * 1024 * 1024,
                backupCount=5,
                encoding="utf-8",
            )
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(formatter)

            self.memory_handler.setLevel(logging.DEBUG)
            self.memory_handler.setFormatter(formatter)

            logger.addHandler(file_handler)
            logger.addHandler(self.memory_handler)
            self._file_handler = file_handler
            self._installed = True

            self._install_exception_hooks(logger)

        return logger

    @staticmethod
    def _install_exception_hooks(logger: logging.Logger) -> None:
        prev_sys_hook = sys.excepthook

        def _sys_hook(exc_type, exc_value, exc_tb) -> None:
            if not issubclass(exc_type, KeyboardInterrupt):
                logger.critical("未捕获的主线程异常", exc_info=(exc_type, exc_value, exc_tb))
            prev_sys_hook(exc_type, exc_value, exc_tb)

        sys.excepthook = _sys_hook

        if hasattr(threading, "excepthook"):
            prev_thread_hook = threading.excepthook

            def _thread_hook(args: threading.ExceptHookArgs) -> None:
                if args.exc_type is not SystemExit:
                    logger.critical(
                        "未捕获的后台线程异常 (thread=%s)",
                        getattr(args.thread, "name", "unknown"),
                        exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
                    )
                prev_thread_hook(args)

            threading.excepthook = _thread_hook

    def flush(self) -> None:
        if self._file_handler is not None:
            try:
                self._file_handler.flush()
            except Exception:
                pass

    def close(self) -> None:
        logger = logging.getLogger("arknights_voice")
        if self._file_handler is not None:
            try:
                logger.removeHandler(self._file_handler)
                self._file_handler.flush()
                self._file_handler.close()
            except Exception:
                pass
            self._file_handler = None
        try:
            logger.removeHandler(self.memory_handler)
        except Exception:
            pass
        self._installed = False

    @staticmethod
    def _read_tail_lines(path: Path, max_lines: int) -> list[str]:
        if not path.is_file():
            return []
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            return lines[-max_lines:] if len(lines) > max_lines else lines
        except Exception as exc:
            return [f"<读取日志失败: {exc}>"]

    def read_app_log_tail(self, max_lines: int = 500) -> str:
        self.flush()
        lines = self._read_tail_lines(self.app_log_path, max_lines)
        return "\n".join(lines)

    def read_backend_log_tail(self, max_lines: int = 300) -> str:
        lines = self._read_tail_lines(self.backend_log_path, max_lines)
        return "\n".join(lines)

    def build_diagnostic_report(
        self,
        hardware_summary: str = "",
        backend_status: str = "",
        ocr_device: str = "",
        config_summary: dict[str, object] | None = None,
        max_app_lines: int = 600,
        max_backend_lines: int = 200,
    ) -> str:
        """Assemble a self-contained UTF-8 troubleshooting bundle (zero plaintext secrets)."""
        self.flush()
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        sections: list[str] = [
            "================================================================",
            "  PRTS 语音伴随引擎 · 诊断日志报告",
            f"  导出时间: {now}",
            f"  系统环境: {platform.platform()} | Python {sys.version.split()[0]}",
            f"  硬件探针: {hardware_summary or '未知'}",
            f"  OCR 设备: {ocr_device or '未初始化'}",
            f"  TTS 后端: {backend_status or '未知'}",
            f"  日志目录: {self.log_dir}",
            "================================================================",
        ]
        if config_summary:
            sections.append("\n[当前配置摘要（密钥已脱敏）]")
            for k, v in config_summary.items():
                sections.append(f"  {k}: {v}")

        app_tail = self._read_tail_lines(self.app_log_path, max_app_lines)
        sections.append(f"\n[主程序日志 app.log（最近 {len(app_tail)} 行）]")
        sections.extend(app_tail or ["<暂无记录>"])

        be_tail = self._read_tail_lines(self.backend_log_path, max_backend_lines)
        sections.append(f"\n[TTS 后端日志 tts_backend.log（最近 {len(be_tail)} 行）]")
        sections.extend(be_tail or ["<暂无记录>"])

        startup_err = self.log_dir.parent / "startup_error.log"
        if startup_err.is_file():
            err_tail = self._read_tail_lines(startup_err, 120)
            sections.append(f"\n[启动错误日志 startup_error.log（最近 {len(err_tail)} 行）]")
            sections.extend(err_tail)

        native_crash = self.log_dir / "native_crash.log"
        if native_crash.is_file() and native_crash.stat().st_size > 0:
            crash_tail = self._read_tail_lines(native_crash, 120)
            sections.append(f"\n[原生崩溃栈 native_crash.log（最近 {len(crash_tail)} 行）]")
            sections.extend(crash_tail)

        return "\n".join(sections) + "\n"

    def export_diagnostic_report(
        self,
        target_path: Path | str,
        **kwargs,
    ) -> Path:
        out = Path(target_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(self.build_diagnostic_report(**kwargs), encoding="utf-8")
        return out


def get_logger(module_suffix: str) -> logging.Logger:
    """Return a child logger under the unified 'arknights_voice' hierarchy."""
    clean = module_suffix.strip(".")
    if clean.startswith("arknights_voice."):
        return logging.getLogger(clean)
    return logging.getLogger(f"arknights_voice.{clean}")
