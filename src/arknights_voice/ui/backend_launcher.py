"""Process supervisor for independent L1 TTS compute backend (.venv-tts) (Spec §2)."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import urlparse

import httpx

from arknights_voice.shared.logging_setup import get_logger

logger = get_logger("tts_supervisor")


class LocalTtsBackendSupervisor:
    """Starts/stops the isolated TTS backend process without coupling PyTorch into main."""

    def __init__(
        self,
        workbench_dir: Path,
        model_dir: Path,
        endpoint: str = "http://127.0.0.1:18765",
        device_mode: str = "auto",
        log_file: Path | None = None,
    ) -> None:
        self.workbench_dir = Path(workbench_dir)
        self.model_dir = Path(model_dir)
        self.endpoint = endpoint.rstrip("/")
        self.device_mode = (device_mode or "auto").strip().lower()
        self.log_file = Path(log_file) if log_file is not None else (self.workbench_dir / "data" / "logs" / "tts_backend.log")
        self._proc: subprocess.Popen | None = None
        self._log_fh = None

    @property
    def tts_python(self) -> Path:
        cand = self.workbench_dir / ".venv-tts" / "Scripts" / "python.exe"
        if cand.is_file():
            return cand
        return Path(sys.executable)

    def is_healthy(self, timeout_s: float = 1.5) -> bool:
        try:
            with httpx.Client(trust_env=False, timeout=timeout_s) as c:
                r = c.get(f"{self.endpoint}/health")
                return r.status_code == 200
        except Exception:
            return False

    def is_running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def is_model_ready(self) -> bool:
        """Return True if local Kokoro-82M weights, config, and voices directory exist."""
        return (
            (self.model_dir / "kokoro-v1_1-zh.pth").is_file()
            and (self.model_dir / "config.json").is_file()
            and (self.model_dir / "voices").is_dir()
        )

    def start(self, wait_ready_s: float = 0.0) -> bool:
        """Spawn tts_backend.server in an isolated subprocess if local endpoint is not already up."""
        if self.is_healthy(timeout_s=1.0):
            return True
        if self.is_running():
            return True
        if not self.is_model_ready():
            logger.warning(
                "未检测到本地 Kokoro-82M 模型文件，跳过启动 L1 后端: model_dir=%s",
                self.model_dir,
            )
            return False

        parsed = urlparse(self.endpoint)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 18765

        env = dict(**__import__("os").environ)
        src_dir = str(self.workbench_dir / "src")
        env["PYTHONPATH"] = f"{src_dir};{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else src_dir

        cmd = [
            str(self.tts_python),
            "-m",
            "tts_backend.server",
            "--host",
            host,
            "--port",
            str(port),
            "--model-dir",
            str(self.model_dir),
            "--device",
            self.device_mode,
        ]
        creationflags = 0
        if sys.platform == "win32":
            creationflags = subprocess.CREATE_NO_WINDOW

        self.log_file.parent.mkdir(parents=True, exist_ok=True)
        # Rotate backend log if it exceeds 5MB so disk stays bounded
        if self.log_file.is_file() and self.log_file.stat().st_size > 5 * 1024 * 1024:
            bak = self.log_file.with_suffix(".log.1")
            try:
                bak.unlink(missing_ok=True)
                self.log_file.replace(bak)
            except Exception:
                pass
        if self._log_fh is not None:
            try:
                self._log_fh.close()
            except Exception:
                pass
        self._log_fh = self.log_file.open("a", encoding="utf-8", errors="replace")
        self._log_fh.write(
            f"\n==== TTS Backend Start @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
            f"(endpoint={self.endpoint}, device={self.device_mode}) ====\n"
        )
        self._log_fh.flush()
        logger.info("启动本地 TTS 后端子进程: endpoint=%s device=%s log=%s", self.endpoint, self.device_mode, self.log_file)

        self._proc = subprocess.Popen(
            cmd,
            cwd=str(self.workbench_dir),
            env=env,
            stdout=self._log_fh,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

        if wait_ready_s > 0:
            deadline = time.perf_counter() + wait_ready_s
            while time.perf_counter() < deadline:
                if self.is_healthy(timeout_s=0.8):
                    return True
                if self._proc.poll() is not None:
                    return False
                time.sleep(0.3)
        return self.is_running()

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.terminate()
            self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None
            if self._log_fh is not None:
                try:
                    self._log_fh.flush()
                    self._log_fh.close()
                except Exception:
                    pass
                self._log_fh = None
            logger.info("本地 TTS 后端子进程已停止")
