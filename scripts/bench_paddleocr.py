"""Phase 0 benchmark for local PaddleOCR PP-OCRv6 (CPU) on real Arknights screenshots.

Verifies:
1. Offline loading of PP-OCRv6_medium_det_infer and PP-OCRv6_medium_rec_infer on pure CPU
2. Per-crop inference latency on normal dialog ROI and Log text lines
3. Character accuracy on the PC normal-mode screenshots (target >= 98%)
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from pathlib import Path

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
from paddleocr import TextDetection, TextRecognition


def ensure_ascii_model_dir(src_dir: Path, tag: str) -> Path:
    """Mirror non-ASCII Windows paths into pure-ASCII temp dir via hardlinks (zero extra disk).

    Fixes Paddle Inference C++ std::ifstream ANSI path encoding failure on Chinese Windows paths.
    """
    if str(src_dir).isascii():
        return src_dir
    dst_dir = Path(tempfile.gettempdir()) / "arknights_voice_ocr_models" / tag
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in src_dir.iterdir():
        if not item.is_file():
            continue
        target = dst_dir / item.name
        if target.exists() and target.stat().st_size == item.stat().st_size:
            continue
        if target.exists():
            target.unlink()
        try:
            os.link(item, target)
        except OSError:
            shutil.copy2(item, target)
    return dst_dir


import sys
SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from arknights_voice.shared.config import DEFAULT_WORKBENCH, AppConfig

_CFG = AppConfig()
DET_DIR = _CFG.paddle_det_dir
REC_DIR = _CFG.paddle_rec_dir
MEDIA_ROOT = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))

# Ground truth for the 3 PC normal-mode screenshots we visually inspected
PC_NORMAL_GT = {
    "pc版/Screenshot_20261210134327.png": ("戈尔丁", "这就是你声称的“为自己选择的责任”吗？"),
    "pc版/Screenshot_20261210134415.png": ("莱托中校", "……戈尔丁。你难道不是批驳了我吗？"),
    "pc版/Screenshot_20261210134425.png": ("莱托中校", "是的，我们正在滑向那个深渊，战争开始了，战争曾经撕毁过高卢，我们的故乡。"),
}


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Cannot decode {path}")
    return img


def run_det_rec(det: TextDetection, rec: TextRecognition, crop: np.ndarray) -> tuple[str, float]:
    t0 = time.perf_counter()
    det_res = list(det.predict(crop, batch_size=1))
    polys = []
    if det_res:
        res0 = det_res[0]
        raw_polys = res0.get("dt_polys") if isinstance(res0, dict) else getattr(res0, "dt_polys", None)
        if raw_polys is None and hasattr(res0, "json"):
            raw_polys = res0.json.get("res", {}).get("dt_polys", [])
        if raw_polys is not None:
            polys = list(raw_polys)

    if not polys:
        return "", (time.perf_counter() - t0) * 1000.0

    # Sort top-to-bottom, left-to-right
    boxes = []
    h, w = crop.shape[:2]
    for poly in polys:
        pts = np.asarray(poly, dtype=np.int32)
        x1 = max(0, int(pts[:, 0].min()) - 2)
        y1 = max(0, int(pts[:, 1].min()) - 2)
        x2 = min(w, int(pts[:, 0].max()) + 2)
        y2 = min(h, int(pts[:, 1].max()) + 2)
        if x2 > x1 and y2 > y1:
            boxes.append((y1, x1, x2, y2))
    boxes.sort(key=lambda b: (b[0] // 20, b[1]))

    sub_crops = [crop[y1:y2, x1:x2] for (y1, x1, x2, y2) in boxes]
    rec_res = list(rec.predict(sub_crops, batch_size=len(sub_crops)))
    texts = []
    for item in rec_res:
        txt = item.get("rec_text") if isinstance(item, dict) else getattr(item, "rec_text", "")
        if not txt and hasattr(item, "json"):
            txt = item.json.get("res", {}).get("rec_text", "")
        if txt:
            texts.append(txt)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return "".join(texts), elapsed_ms


def main() -> None:
    t0 = time.perf_counter()
    det_path = ensure_ascii_model_dir(DET_DIR, "ppocrv6_det")
    rec_path = ensure_ascii_model_dir(REC_DIR, "ppocrv6_rec")
    det = TextDetection(
        model_name="PP-OCRv6_medium_det",
        model_dir=str(det_path),
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=8,
    )
    rec = TextRecognition(
        model_name="PP-OCRv6_medium_rec",
        model_dir=str(rec_path),
        device="cpu",
        enable_mkldnn=False,
        cpu_threads=8,
    )
    load_s = time.perf_counter() - t0
    print(f"PaddleOCR PP-OCRv6 CPU load time: {load_s:.3f}s")

    total_chars = 0
    total_edits = 0
    rows = []

    for rel, (gt_speaker, gt_text) in PC_NORMAL_GT.items():
        img = imread_unicode(MEDIA_ROOT / rel)
        h, w = img.shape[:2]
        name_crop = img[int(0.84 * h) : int(0.95 * h), int(0.08 * w) : int(0.275 * w)]
        body_crop = img[int(0.84 * h) : int(0.985 * h), int(0.28 * w) : int(0.92 * w)]

        pred_speaker, t_name = run_det_rec(det, rec, name_crop)
        pred_text, t_body = run_det_rec(det, rec, body_crop)

        # Normalize quotes/ellipsis lightly only for reporting raw vs normalized
        gt_full = gt_speaker + gt_text
        pred_full = pred_speaker + pred_text
        edits = Levenshtein.distance(gt_full, pred_full)
        total_chars += len(gt_full)
        total_edits += edits

        row = {
            "file": rel,
            "gt_speaker": gt_speaker,
            "pred_speaker": pred_speaker,
            "gt_text": gt_text,
            "pred_text": pred_text,
            "name_ms": round(t_name, 1),
            "body_ms": round(t_body, 1),
            "total_ms": round(t_name + t_body, 1),
            "edit_distance": edits,
            "char_accuracy": round(1.0 - edits / max(1, len(gt_full)), 4),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))

    overall_acc = round(1.0 - total_edits / max(1, total_chars), 4)
    summary = {
        "load_s": round(load_s, 3),
        "overall_char_accuracy": overall_acc,
        "total_chars": total_chars,
        "total_edits": total_edits,
        "samples": rows,
    }
    print(f"\nOverall char accuracy: {overall_acc * 100:.2f}% ({total_edits} edits / {total_chars} chars)")
    out_path = Path(__file__).parent / "bench_paddleocr_report.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
