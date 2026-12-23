"""L3 unknown-NPC visual portrait gender analyzer backed by on-demand InternVL2.5-1B subprocess (Spec §3.3)."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np

from arknights_voice.shared.logging_setup import get_logger

logger = get_logger("vlm")


@dataclass(slots=True)
class VlmSpriteAttributes:
    gender: str  # "female" | "male" | "unknown"
    age_group: str = "adult"
    masked_or_silhouette: bool = False


def crop_highlighted_speaker_portrait(frame_16_9_bgr: np.ndarray) -> tuple[np.ndarray, str, dict[str, float]]:
    """Locate and crop the single highlighted (actively speaking) portrait in normal story mode.

    In Arknights normal story mode, the speaking character is brightly lit (V >= 185 on skin/hair/clothes)
    while non-speaking characters are dimmed (~0.55x brightness). Cropping the single bright slot prevents
    the 1B VLM from confusing a dimmed bystander with the active speaker.
    """
    h, w = frame_16_9_bgr.shape[:2]
    v = frame_16_9_bgr.max(axis=2)
    # 3 standard Arknights character slots (excluding far-left/right background edges & bottom dialog)
    slots = {
        "left": (0.20, 0.48),
        "center": (0.34, 0.66),
        "right": (0.50, 0.80),
    }
    y1, y2 = int(0.10 * h), int(0.72 * h)
    scores = {
        k: float((v[y1:y2, int(a * w) : int(b * w)] >= 185).mean())
        for k, (a, b) in slots.items()
    }
    best = max(("left", "right"), key=lambda k: scores[k])
    if scores["center"] > scores[best] * 1.15 and scores["center"] > 0.05:
        best = "center"

    a, b = slots[best]
    ca = max(0.0, a - 0.05)
    cb = min(1.0, b + 0.05)
    crop = frame_16_9_bgr[int(0.05 * h) : int(0.84 * h), int(ca * w) : int(cb * w)]
    return crop, best, scores


class VlmAnalyzerStub:
    """No-op fallback stub when InternVL2.5-1B weights or .venv-tts are unavailable."""

    enabled: bool = False

    def analyze_sprite(
        self,
        image_bgr: Any,
        display_name: str = "",
        pre_cropped: bool = False,
    ) -> VlmSpriteAttributes | None:
        return None


class InternVlSubprocessAnalyzer(VlmAnalyzerStub):
    """On-demand isolated subprocess wrapper around local InternVL2.5-1B (fp16 GPU / CPU fallback)."""

    def __init__(
        self,
        workbench_dir: Path | str,
        model_dir: Path | str,
        device_mode: str = "auto",
        timeout_s: float = 60.0,
    ) -> None:
        self.workbench_dir = Path(workbench_dir)
        self.model_dir = Path(model_dir)
        self.device_mode = device_mode
        self.timeout_s = timeout_s
        self.tts_python = self.workbench_dir / ".venv-tts" / "Scripts" / "python.exe"
        self.enabled = (
            self.tts_python.is_file()
            and (self.model_dir / "model.safetensors").is_file()
        )
        # Serialize VLM subprocesses to prevent concurrent ~1.8GB VRAM spikes on 6GB GPUs
        self._subprocess_lock = threading.Lock()

    def analyze_sprite(
        self,
        image_bgr: Any,
        display_name: str = "",
        pre_cropped: bool = False,
    ) -> VlmSpriteAttributes | None:
        if not self.enabled or image_bgr is None:
            return None
        try:
            if pre_cropped:
                crop = image_bgr
            else:
                crop, _, _ = crop_highlighted_speaker_portrait(image_bgr)
            if crop is None or crop.size == 0:
                return None
            # Skip pitch-black or empty transitions (e.g. off-screen voice on black screen) in 0ms
            if float(np.percentile(crop.max(axis=2), 95)) < 30.0:
                logger.info("跳过纯黑/无立绘帧的 L3 VLM 性别判定 (speaker=%s)", display_name)
                return None

            with self._subprocess_lock:
                with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                    tmp_path = Path(tf.name)
                try:
                    ok, buf = cv2.imencode(".png", crop)
                    if not ok:
                        return None
                    tmp_path.write_bytes(buf.tobytes())

                    env = dict(os.environ)
                    src_dir = str(self.workbench_dir / "src")
                    env["PYTHONPATH"] = f"{src_dir};{env.get('PYTHONPATH', '')}" if env.get("PYTHONPATH") else src_dir
                    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0

                    t0 = time.perf_counter()
                    proc = subprocess.run(
                        [
                            str(self.tts_python),
                            "-m",
                            "tts_backend.vlm_worker",
                            "--image",
                            str(tmp_path),
                            "--model-dir",
                            str(self.model_dir),
                            "--device",
                            self.device_mode,
                        ],
                        cwd=str(self.workbench_dir),
                        env=env,
                        capture_output=True,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        timeout=self.timeout_s,
                        creationflags=creationflags,
                    )
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    for line in reversed(proc.stdout.splitlines()):
                        if "__VLM_JSON__" in line:
                            payload = json.loads(line.split("__VLM_JSON__", 1)[1])
                            attrs = VlmSpriteAttributes(
                                gender=str(payload.get("gender", "unknown")),
                                masked_or_silhouette=bool(payload.get("masked_or_silhouette", False)),
                            )
                            logger.info(
                                "L3 VLM 性别判定完成: speaker=%s -> gender=%s masked=%s (%.0fms)",
                                display_name,
                                attrs.gender,
                                attrs.masked_or_silhouette,
                                elapsed_ms,
                            )
                            return attrs
                    logger.warning(
                        "L3 VLM 子进程未返回有效结果 (speaker=%s rc=%s %.0fms stderr=%s)",
                        display_name,
                        proc.returncode,
                        elapsed_ms,
                        (proc.stderr or "").strip()[-240:],
                    )
                finally:
                    tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("L3 VLM 性别判定异常 (speaker=%s): %s", display_name, exc)
            return None
        return None
