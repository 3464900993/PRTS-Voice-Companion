"""Local PaddleOCR PP-OCRv6 CPU recognizer with Windows ASCII hardlink staging (Appendix B.4)."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from typing import Protocol

import cv2
import numpy as np

from arknights_voice.shared.logging_setup import get_logger

logger = get_logger("ocr")


_NVIDIA_DLL_HANDLES: list[object] = []


def _register_nvidia_pip_dll_dirs() -> None:
    """Register pip-installed nvidia/*/bin directories on Windows so Paddle GPU finds CUDA/cuDNN DLLs."""
    if sys.platform != "win32" or _NVIDIA_DLL_HANDLES:
        return
    try:
        site_pkgs = Path(sys.prefix) / "Lib" / "site-packages" / "nvidia"
        if not site_pkgs.is_dir():
            return
        extra_paths: list[str] = []
        for sub in site_pkgs.iterdir():
            bin_dir = sub / "bin"
            if bin_dir.is_dir():
                try:
                    _NVIDIA_DLL_HANDLES.append(os.add_dll_directory(str(bin_dir)))
                except Exception:
                    pass
                extra_paths.append(str(bin_dir))
        if extra_paths:
            cur_path = os.environ.get("PATH", "")
            os.environ["PATH"] = ";".join(extra_paths) + (";" + cur_path if cur_path else "")
    except Exception:
        pass


class OcrBackend(Protocol):
    def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]: ...
    def recognize_region_from_mask(self, roi_bgr: np.ndarray, fg_mask: np.ndarray) -> tuple[str, float]: ...


def ensure_ascii_model_dir(src_dir: Path | str, tag: str) -> Path:
    """Mirror non-ASCII Windows paths into pure-ASCII temp dir via zero-copy NTFS hardlinks.

    Works around Paddle Inference C++ ANSI path encoding failure on Chinese Windows paths.
    """
    src = Path(src_dir)
    if str(src).isascii():
        return src
    dst = Path(tempfile.gettempdir()) / "arknights_voice_ocr_models" / tag
    dst.mkdir(parents=True, exist_ok=True)
    for item in src.iterdir():
        if not item.is_file():
            continue
        target = dst / item.name
        if target.exists() and target.stat().st_size == item.stat().st_size:
            continue
        if target.exists():
            target.unlink()
        try:
            os.link(item, target)
        except OSError:
            shutil.copy2(item, target)
    return dst


def slice_lines_by_projection(
    fg_mask: np.ndarray,
    min_row_px: int = 3,
    min_line_height: int = 8,
    gap_merge_px: int = 3,
) -> list[tuple[int, int, int, int]]:
    """Split a binary foreground mask into tight text line boxes [(x1, y1, x2, y2)]."""
    h, w = fg_mask.shape[:2]
    if h == 0 or w == 0:
        return []
    row_counts = (fg_mask > 0).sum(axis=1)
    active = row_counts >= min_row_px

    # Find contiguous y bands
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y, flag in enumerate(active):
        if flag and not in_band:
            start = y
            in_band = True
        elif not flag and in_band:
            bands.append((start, y))
            in_band = False
    if in_band:
        bands.append((start, h))

    # Merge tiny vertical gaps inside accented characters / punctuation
    merged: list[tuple[int, int]] = []
    for y1, y2 in bands:
        if merged and (y1 - merged[-1][1]) <= gap_merge_px:
            merged[-1] = (merged[-1][0], y2)
        else:
            merged.append((y1, y2))

    boxes: list[tuple[int, int, int, int]] = []
    for y1, y2 in merged:
        if (y2 - y1) < min_line_height:
            continue
        sub = fg_mask[y1:y2, :]
        col_counts = (sub > 0).sum(axis=0)
        xs = np.where(col_counts >= 1)[0]
        if len(xs) == 0:
            continue
        x1 = int(xs[0])
        x2 = int(xs[-1]) + 1
        if (x2 - x1) < 4:
            continue
        boxes.append((x1, y1, x2, y2))
    return boxes


class PaddleOcrEngine:
    """Fast rec-only PP-OCRv6_medium_rec engine with automatic GPU acceleration and CPU fallback."""

    def __init__(
        self,
        rec_model_dir: Path | str,
        det_model_dir: Path | str | None = None,
        device_mode: str = "auto",
        cpu_threads: int = 8,
    ) -> None:
        self.rec_model_dir = Path(rec_model_dir)
        self.det_model_dir = Path(det_model_dir) if det_model_dir else None
        self.device_mode = (device_mode or "auto").strip().lower()
        self.cpu_threads = cpu_threads
        self.active_device = "cpu"
        self.fallback_reason = ""
        self._lock = threading.Lock()
        self._rec = None

    def _should_try_gpu(self) -> bool:
        if self.device_mode == "cpu":
            return False
        _register_nvidia_pip_dll_dirs()
        try:
            import paddle

            if not paddle.device.is_compiled_with_cuda():
                return False
            if paddle.device.cuda.device_count() <= 0:
                return False
            return True
        except Exception:
            return False

    def _create_cpu_rec(self, ascii_rec: Path):
        from paddleocr import TextRecognition

        self.active_device = "cpu"
        return TextRecognition(
            model_name="PP-OCRv6_medium_rec",
            model_dir=str(ascii_rec),
            device="cpu",
            enable_mkldnn=False,
            cpu_threads=self.cpu_threads,
        )

    def _ensure_loaded(self) -> None:
        if self._rec is not None:
            return
        os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
        from paddleocr import TextRecognition

        ascii_rec = ensure_ascii_model_dir(self.rec_model_dir, "ppocrv6_rec")

        if self._should_try_gpu():
            try:
                rec = TextRecognition(
                    model_name="PP-OCRv6_medium_rec",
                    model_dir=str(ascii_rec),
                    device="gpu:0",
                )
                # Run a tiny dummy inference to confirm CUDA/cuDNN DLLs are intact (Spec §10.3)
                dummy = np.zeros((48, 128, 3), dtype=np.uint8)
                _ = list(rec.predict(dummy))
                self._rec = rec
                self.active_device = "gpu:0"
                self.fallback_reason = ""
                logger.info("PaddleOCR PP-OCRv6_medium_rec GPU 模式初始化成功 (device=gpu:0)")
                return
            except Exception as exc:
                self.fallback_reason = f"OCR GPU 初始化失败，已平滑降级 CPU: {exc}"
                logger.warning("%s", self.fallback_reason)

        self._rec = self._create_cpu_rec(ascii_rec)
        logger.info("PaddleOCR PP-OCRv6_medium_rec CPU 模式初始化完成 (threads=%d)", self.cpu_threads)

    def warmup(self) -> str:
        """Pre-load OCR model onto auto-detected GPU/CPU and return active_device."""
        with self._lock:
            self._ensure_loaded()
            return self.active_device

    def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        """Recognize text in a single tight-cropped line image with runtime GPU->CPU fallback."""
        if crop_bgr is None or crop_bgr.size == 0 or crop_bgr.shape[0] < 6 or crop_bgr.shape[1] < 6:
            return "", 0.0
        with self._lock:
            self._ensure_loaded()
            try:
                res = list(self._rec.predict(crop_bgr))
            except Exception as exc:
                if self.active_device != "cpu":
                    self.fallback_reason = f"OCR GPU 推理异常，已自动降级 CPU: {exc}"
                    logger.warning("%s", self.fallback_reason)
                    ascii_rec = ensure_ascii_model_dir(self.rec_model_dir, "ppocrv6_rec")
                    self._rec = self._create_cpu_rec(ascii_rec)
                    res = list(self._rec.predict(crop_bgr))
                else:
                    raise
        if not res:
            return "", 0.0
        item = res[0]
        text = item.get("rec_text", "") if isinstance(item, dict) else getattr(item, "rec_text", "")
        score = float(item.get("rec_score", 0.0) if isinstance(item, dict) else getattr(item, "rec_score", 0.0))
        return str(text).strip(), score

    def recognize_region_from_mask(
        self,
        roi_bgr: np.ndarray,
        fg_mask: np.ndarray,
        pad_x: int = 8,
        pad_y: int = 5,
    ) -> tuple[str, float]:
        """Slice lines via foreground projection and recognize each tight strip directly with rec."""
        boxes = slice_lines_by_projection(fg_mask)
        if not boxes:
            return "", 0.0
        h, w = roi_bgr.shape[:2]
        texts: list[str] = []
        scores: list[float] = []
        for x1, y1, x2, y2 in boxes:
            cx1 = max(0, x1 - pad_x)
            cy1 = max(0, y1 - pad_y)
            cx2 = min(w, x2 + pad_x)
            cy2 = min(h, y2 + pad_y)
            txt, sc = self.recognize_crop(roi_bgr[cy1:cy2, cx1:cx2])
            if txt:
                texts.append(txt)
                scores.append(sc)
        if not texts:
            return "", 0.0
        return "".join(texts), float(sum(scores) / len(scores))
