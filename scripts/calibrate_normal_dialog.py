"""Phase 0 calibration script for normal story dialogue box ROI and binarization thresholds.

Analyzes PC & mobile screenshots plus PC screen recording in 实机剧情截图\
to produce empirical parameters for Appendix B of 项目规格书.md.
"""
from __future__ import annotations

import json
from pathlib import Path
import cv2
import numpy as np


import os
import sys
SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from arknights_voice.shared.config import DEFAULT_WORKBENCH

MEDIA_ROOT = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))


def imread_unicode(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError(f"Failed to decode image: {path}")
    return img


def detect_content_16_9(frame: np.ndarray, black_thresh: int = 8) -> tuple[int, int, int, int]:
    """Extract 16:9 content box (x0, y0, w, h) without clipping dark dialogue gradients.

    - If aspect ratio is already ~16:9 (e.g. PC 1920x1080 or 1918x1078), keep full frame.
    - If wider than 16:9 (e.g. mobile 3200x1440 / 20:9), crop left/right pillarbox to centered 16:9.
    - If taller than 16:9 (e.g. 16:10 / 4:3), crop top/bottom letterbox to centered 16:9.
    """
    h, w = frame.shape[:2]
    aspect = w / max(1, h)
    target_aspect = 16.0 / 9.0
    if abs(aspect - target_aspect) <= 0.025:
        return 0, 0, w, h
    if aspect > target_aspect:
        cw = int(round(h * target_aspect))
        x0 = (w - cw) // 2
        return x0, 0, cw, h
    ch = int(round(w / target_aspect))
    y0 = (h - ch) // 2
    return 0, y0, w, ch


def analyze_screenshot(path: Path) -> dict:
    img = imread_unicode(path)
    orig_h, orig_w = img.shape[:2]
    x0, y0, w, h = detect_content_16_9(img)
    crop = img[y0 : y0 + h, x0 : x0 + w]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mean_v = float(gray.mean())

    # Bottom strip y in [0.845H, 0.99H] (avoids upper sprite clothing at y=0.78-0.84)
    by0 = int(0.845 * h)
    by1 = int(0.99 * h)
    bottom = crop[by0:by1, :]
    b_gray = gray[by0:by1, :]
    b_hsv = hsv[by0:by1, :]

    # White dialogue text candidate: high V (>= 210), low saturation (<= 35)
    white_mask = (b_hsv[:, :, 2] >= 210) & (b_hsv[:, :, 1] <= 35)
    # Check x >= 0.27W (dialogue body region)
    x_split = int(0.27 * w)
    body_mask = np.zeros_like(white_mask)
    body_mask[:, x_split:] = white_mask[:, x_split:]

    ys_b, xs_b = np.where(body_mask)
    body_bbox = None
    body_stats = {}
    if len(xs_b) > 20:
        body_bbox = {
            "x1": round(float(xs_b.min()) / w, 4),
            "y1": round(float(by0 + ys_b.min()) / h, 4),
            "x2": round(float(xs_b.max()) / w, 4),
            "y2": round(float(by0 + ys_b.max()) / h, 4),
            "pixel_count": int(len(xs_b)),
        }
        vals = b_gray[ys_b, xs_b]
        body_stats = {
            "p10": float(np.percentile(vals, 10)),
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 90)),
            "max": float(vals.max()),
        }

    # Speaker name candidate: left side x in [0.05W, 0.27W], gray low-saturation V in [105, 220]
    lx0, lx1 = int(0.05 * w), int(0.27 * w)
    left_hsv = b_hsv[:, lx0:lx1]
    left_gray = b_gray[:, lx0:lx1]
    name_mask = (left_hsv[:, :, 2] >= 105) & (left_hsv[:, :, 2] <= 230) & (left_hsv[:, :, 1] <= 35)
    ys_n, xs_n = np.where(name_mask)
    name_bbox = None
    name_stats = {}
    if len(xs_n) > 20:
        name_bbox = {
            "x1": round(float(lx0 + xs_n.min()) / w, 4),
            "y1": round(float(by0 + ys_n.min()) / h, 4),
            "x2": round(float(lx0 + xs_n.max()) / w, 4),
            "y2": round(float(by0 + ys_n.max()) / h, 4),
            "pixel_count": int(len(xs_n)),
        }
        vals = left_gray[ys_n, xs_n]
        name_stats = {
            "p10": float(np.percentile(vals, 10)),
            "p50": float(np.percentile(vals, 50)),
            "p90": float(np.percentile(vals, 90)),
            "max": float(vals.max()),
        }

    # Yellow play marker in Log mode check
    yx0, yx1 = int(0.195 * w), int(0.215 * w)
    y_band = hsv[:, yx0:yx1]
    yellow_mask = (
        (y_band[:, :, 0] >= 18)
        & (y_band[:, :, 0] <= 35)
        & (y_band[:, :, 1] > 120)
        & (y_band[:, :, 2] > 150)
    )
    yellow_px = int(yellow_mask.sum())

    return {
        "file": str(path.relative_to(MEDIA_ROOT)),
        "orig_size": [orig_w, orig_h],
        "content_box": [x0, y0, w, h],
        "mean_gray": round(mean_v, 2),
        "yellow_marker_px": yellow_px,
        "body_bbox": body_bbox,
        "body_gray_stats": body_stats,
        "name_bbox": name_bbox,
        "name_gray_stats": name_stats,
    }


def analyze_pc_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return {"error": f"Cannot open video {path}"}
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Inspect frames 0..27.5s (normal dialogue segment before log at 28.3s)
    prev_gray_roi = None
    prev_bin_roi = None
    prev_full_bottom = None

    # Accumulate per-pixel motion map during stationary normal dialogue frames
    # to pinpoint any blinking continue indicator!
    by0 = int(0.78 * h)
    motion_acc = np.zeros((h - by0, w), dtype=np.float64)
    stationary_pairs = 0

    timeline = []
    frame_idx = 0
    # Candidate dialogue text ROI (x: 0.28..0.90W, y: 0.83..0.98H)
    rx0, rx1 = int(0.28 * w), int(0.90 * w)
    ry0, ry1 = int(0.83 * h), int(0.98 * h)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        t = frame_idx / fps
        if t > 28.5:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        mean_v = float(gray.mean())

        roi_gray = gray[ry0:ry1, rx0:rx1]
        roi_hsv = hsv[ry0:ry1, rx0:rx1]
        # White text binary mask: V >= 200 and S <= 40
        roi_bin = ((roi_hsv[:, :, 2] >= 200) & (roi_hsv[:, :, 1] <= 40)).astype(np.uint8) * 255
        full_bottom = gray[by0:h, :]

        if prev_gray_roi is not None:
            raw_diff = float(np.abs(roi_gray.astype(np.float32) - prev_gray_roi.astype(np.float32)).mean())
            bin_diff = float(np.abs(roi_bin.astype(np.float32) - prev_bin_roi.astype(np.float32)).mean())
            bin_changed_px = int((roi_bin != prev_bin_roi).sum())

            # Sample every 3rd frame (~10fps) or whenever change happens for compact timeline
            if frame_idx % 3 == 0 or bin_changed_px > 50:
                timeline.append({
                    "t": round(t, 2),
                    "mean_v": round(mean_v, 1),
                    "raw_diff": round(raw_diff, 3),
                    "bin_diff": round(bin_diff, 3),
                    "bin_changed_px": bin_changed_px,
                    "white_px": int((roi_bin > 0).sum()),
                })

            # Stationary text frame (has dialogue white pixels, text binary mask almost unchanged)
            if int((roi_bin > 0).sum()) > 300 and bin_changed_px < 30 and mean_v > 25:
                bot_diff = np.abs(full_bottom.astype(np.float32) - prev_full_bottom.astype(np.float32))
                motion_acc += (bot_diff > 15).astype(np.float64)
                stationary_pairs += 1

        prev_gray_roi = roi_gray
        prev_bin_roi = roi_bin
        prev_full_bottom = full_bottom
        frame_idx += 1

    cap.release()

    # Find hotspots in bottom strip that blink repeatedly during stationary dialogue
    blinking_boxes = []
    if stationary_pairs > 10:
        freq = motion_acc / stationary_pairs
        blink_mask = (freq > 0.15).astype(np.uint8) * 255
        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(blink_mask)
        for i in range(1, num_labels):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area >= 8:
                bx = int(stats[i, cv2.CC_STAT_LEFT])
                by = int(stats[i, cv2.CC_STAT_TOP]) + by0
                bw = int(stats[i, cv2.CC_STAT_WIDTH])
                bh = int(stats[i, cv2.CC_STAT_HEIGHT])
                blinking_boxes.append({
                    "x1": round(bx / w, 4),
                    "y1": round(by / h, 4),
                    "x2": round((bx + bw) / w, 4),
                    "y2": round((by + bh) / h, 4),
                    "area_px": area,
                    "max_freq": round(float(freq[labels == i].max()), 3),
                })

    # Summarize stationary vs transition diff percentiles
    stat_raw = [x["raw_diff"] for x in timeline if x["white_px"] > 300 and x["bin_changed_px"] < 30]
    stat_bin = [x["bin_diff"] for x in timeline if x["white_px"] > 300 and x["bin_changed_px"] < 30]
    chg_bin = [x["bin_diff"] for x in timeline if x["bin_changed_px"] >= 50]

    return {
        "video": str(path.relative_to(MEDIA_ROOT)),
        "size": [w, h],
        "fps": round(fps, 2),
        "total_frames": total_frames,
        "analyzed_frames": frame_idx,
        "stationary_pairs": stationary_pairs,
        "blinking_hotspots_in_bottom": blinking_boxes,
        "stationary_raw_diff_max": round(max(stat_raw), 3) if stat_raw else None,
        "stationary_bin_diff_max": round(max(stat_bin), 3) if stat_bin else None,
        "change_bin_diff_min_median": (
            [round(min(chg_bin), 3), round(float(np.median(chg_bin)), 3)] if chg_bin else None
        ),
        "sample_events": [x for x in timeline if x["bin_changed_px"] >= 50][:40],
    }


def main() -> None:
    report = {"screenshots": [], "pc_video": None}
    for sub in ["pc版", "手机版"]:
        folder = MEDIA_ROOT / sub
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                report["screenshots"].append(analyze_screenshot(p))

    pc_mp4 = MEDIA_ROOT / "pc版" / "屏幕录制 2026-12-10 142106.mp4"
    if pc_mp4.exists():
        report["pc_video"] = analyze_pc_video(pc_mp4)

    out_path = Path(__file__).parent / "calibration_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\nSaved report to: {out_path}")


if __name__ == "__main__":
    main()
