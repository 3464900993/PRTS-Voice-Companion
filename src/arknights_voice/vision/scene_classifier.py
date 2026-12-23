"""Scene classifier separating NORMAL_DIALOG, LOG_SCREEN, and BLACK_TRANSITION (Appendices A & B)."""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from arknights_voice.shared.models import SceneKind
from arknights_voice.vision.ocr_engine import slice_lines_by_projection


# Calibrated normalized ROIs (Appendix B.2, B.5 & Appendix A.3/A.4)
NORMAL_NAME_ROI = (0.050, 0.858, 0.268, 0.918)
NORMAL_BODY_ROI = (0.290, 0.870, 0.885, 0.985)  # excludes x > 0.885W blinking icon & y < 0.87H sprite/floor glare
FLOATING_SUBTITLE_ROI = (0.060, 0.140, 0.940, 0.840)  # full story canvas between top HUD & bottom dialog
CENTER_SUBTITLE_ROI = FLOATING_SUBTITLE_ROI  # backward-compatible alias
LOG_YELLOW_BAND_X = (0.195, 0.215)
LOG_TOP_CARET_ROI = (0.470, 0.015, 0.530, 0.068)

# Empirically calibrated Arknights Story HUD signature slots (PC & Mobile identical to 0.001):
# Top-left 3 story icons (⚙ gear, LOG, 👁 eye) and Top-right 2 controls (自动, 跳过 ▶)
_STORY_TL_SLOTS = (
    (0.025, 0.035, 0.058, 0.105),
    (0.086, 0.035, 0.120, 0.105),
    (0.148, 0.035, 0.183, 0.105),
)
_STORY_TL_GAPS = (
    (0.060, 0.035, 0.084, 0.105),
    (0.122, 0.035, 0.146, 0.105),
)
_STORY_TR_SLOTS = (
    (0.798, 0.035, 0.876, 0.105),
    (0.895, 0.035, 0.956, 0.105),
)
_STORY_TR_GAP = (0.878, 0.035, 0.893, 0.105)


@dataclass(slots=True)
class SceneAnalysis:
    kind: SceneKind
    mean_gray: float
    dialog_body_white_px: int
    yellow_marker_px: int
    yellow_marker_y_norm: float | None
    top_caret_max_v: float
    has_story_hud: bool = False
    hud_score: int = 0
    decision_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    center_subtitle_px: int = 0
    floating_line_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    floating_diff_mask: np.ndarray | None = None


def detect_decision_boxes(hsv_16_9: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Detect Doctor [Decision] horizontal bordered option bars (x in [0.205, 0.795W], h ~ 0.085H).

    Empirically verified on real screenshots: each option bar has crisp horizontal white top & bottom
    borders spanning >65% of [0.21W, 0.79W] enclosing a dark translucent interior (median V <= 95).
    """
    h, w = hsv_16_9.shape[:2]
    y_min, y_max = int(0.18 * h), int(0.82 * h)
    x1, x2 = int(0.21 * w), int(0.79 * w)
    mid = hsv_16_9[y_min:y_max, x1:x2]
    if mid.size == 0:
        return []

    row_bright = ((mid[:, :, 2] >= 165) & (mid[:, :, 1] <= 45)).mean(axis=1)
    hit_ys = np.where(row_bright >= 0.65)[0]
    if len(hit_ys) < 2:
        return []

    # Merge adjacent border pixels (1-3px thick line) into single border line y-centers
    merge_gap = max(3, int(0.009 * h))
    lines_y: list[float] = []
    group_start = int(hit_ys[0])
    group_prev = int(hit_ys[0])
    for y in hit_ys[1:]:
        yi = int(y)
        if yi - group_prev <= merge_gap:
            group_prev = yi
        else:
            lines_y.append((y_min + (group_start + group_prev) / 2.0) / float(h))
            group_start = yi
            group_prev = yi
    lines_y.append((y_min + (group_start + group_prev) / 2.0) / float(h))

    # Pair consecutive borders forming valid option bars (height ~ 0.060H..0.125H, dark interior)
    boxes: list[tuple[float, float, float, float]] = []
    i = 0
    while i + 1 < len(lines_y):
        yt, yb = lines_y[i], lines_y[i + 1]
        bh = yb - yt
        if 0.060 <= bh <= 0.125:
            # Verify dark translucent interior
            iy1 = int((yt + 0.012) * h)
            iy2 = int((yb - 0.012) * h)
            ix1 = int(0.23 * w)
            ix2 = int(0.77 * w)
            interior = hsv_16_9[iy1:iy2, ix1:ix2, 2]
            if interior.size > 0 and float(np.median(interior)) <= 100.0:
                boxes.append((0.205, yt, 0.795, yb))
                i += 2
                continue
        i += 1
    return boxes


def extract_floating_subtitle_lines(
    roi_bgr: np.ndarray,
    full_h: int,
    full_w: int,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], int]:
    """Extract white floating [Subtitle]/[Sticker]/timestamp text anywhere in FLOATING_SUBTITLE_ROI.

    Automatically works at a normalized ~960px-wide canvas (<8ms/frame on 1080p/4K), strips Arknights
    white pointer blobs, clusters characters horizontally so off-axis objects never merge with text,
    rejects tiny skyscraper lights and bright glare, and maps winning boxes back to native roi_bgr px.
    Returns (compact_work_mask, sorted_native_line_boxes_in_roi_px, work_fg_pixels).
    """
    orig_rh, orig_rw = roi_bgr.shape[:2]
    scale = (960.0 / float(full_w)) if full_w > 1100 else 1.0
    if scale < 1.0:
        work_bgr = cv2.resize(
            roi_bgr,
            (max(1, int(round(orig_rw * scale))), max(1, int(round(orig_rh * scale)))),
            interpolation=cv2.INTER_AREA,
        )
        wh = max(1, int(round(full_h * scale)))
        ww = max(1, int(round(full_w * scale)))
    else:
        work_bgr = roi_bgr
        wh, ww = full_h, full_w

    hsv = cv2.cvtColor(work_bgr, cv2.COLOR_BGR2HSV)
    raw_mask = ((hsv[:, :, 2] >= 205) & (hsv[:, :, 1] <= 40)).astype(np.uint8) * 255
    if int((raw_mask > 0).sum()) < 40:
        return np.zeros_like(raw_mask), [], 0

    # 1. Remove oversized connected components (Arknights white pointer & large bright background blobs)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)
    max_char_h = max(14, int(0.044 * wh))
    max_char_w = max(16, int(0.044 * ww))
    max_char_area = max(90, int(0.0010 * ww * wh))

    clean = np.zeros_like(raw_mask)
    for idx in range(1, num_labels):
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if ch > max_char_h or cw > max_char_w or area > max_char_area or area < 3:
            continue
        clean[labels == idx] = 255

    if int((clean > 0).sum()) < 40:
        return np.zeros_like(raw_mask), [], 0

    # 2. Horizontal clustering to link characters on the same line without merging distant cursor/noise
    kx = max(12, int(0.026 * ww))
    dilated = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (kx, 3)), iterations=1)
    n2, _, stats2, _ = cv2.connectedComponentsWithStats(dilated)

    rh, rw = clean.shape[:2]
    min_line_h = max(8, int(0.018 * wh))
    max_line_h = max(20, int(0.052 * wh))
    min_line_w = max(20, int(0.030 * ww))
    min_char_h = max(6, int(0.013 * wh))
    min_char_area = 6 if scale < 1.0 else 10

    final_mask = np.zeros_like(clean)
    kept_boxes: list[tuple[int, int, int, int]] = []
    inv_scale = 1.0 / scale

    for idx in range(1, n2):
        bx = int(stats2[idx, cv2.CC_STAT_LEFT])
        by = int(stats2[idx, cv2.CC_STAT_TOP])
        bw = int(stats2[idx, cv2.CC_STAT_WIDTH])
        bh = int(stats2[idx, cv2.CC_STAT_HEIGHT])
        sub = clean[by : by + bh, bx : bx + bw]
        ys, xs = np.where(sub > 0)
        if xs.size == 0:
            continue
        tx1, tx2 = bx + int(xs.min()), bx + int(xs.max()) + 1
        ty1, ty2 = by + int(ys.min()), by + int(ys.max()) + 1
        tw, th = tx2 - tx1, ty2 - ty1
        if th < min_line_h or th > max_line_h or tw < min_line_w:
            continue

        # Require >= 2 character-sized strokes (rejects tiny 5-7px skyscraper window speckles)
        ln, _, lstats, _ = cv2.connectedComponentsWithStats(clean[ty1:ty2, tx1:tx2])
        tall_chars = sum(
            1
            for k in range(1, ln)
            if int(lstats[k, cv2.CC_STAT_HEIGHT]) >= min_char_h
            and int(lstats[k, cv2.CC_STAT_AREA]) >= min_char_area
        )
        if tall_chars < 2:
            continue

        # Verify local surrounding background is dark/dimmed (rejects bright clouds & neon signs)
        pad_y = max(4, int(0.010 * wh))
        pad_x = max(6, int(0.010 * ww))
        by1, by2 = max(0, ty1 - pad_y), min(rh, ty2 + pad_y)
        bx1, bx2 = max(0, tx1 - pad_x), min(rw, tx2 + pad_x)
        bg_patch_v = hsv[by1:by2, bx1:bx2, 2]
        bg_non_text = bg_patch_v[clean[by1:by2, bx1:bx2] == 0]
        if bg_non_text.size == 0:
            continue
        if float(np.median(bg_non_text)) > 115.0 or float(np.percentile(bg_non_text, 90)) > 155.0:
            continue

        fill_ratio = float((clean[ty1:ty2, tx1:tx2] > 0).mean())
        if 0.08 <= fill_ratio <= 0.58:
            final_mask[ty1:ty2, tx1:tx2] = clean[ty1:ty2, tx1:tx2]
            nx1 = max(0, int(round(tx1 * inv_scale)))
            ny1 = max(0, int(round(ty1 * inv_scale)))
            nx2 = min(orig_rw, int(round(tx2 * inv_scale)))
            ny2 = min(orig_rh, int(round(ty2 * inv_scale)))
            kept_boxes.append((nx1, ny1, nx2, ny2))

    # Sort reading order: top-to-bottom, then left-to-right
    kept_boxes.sort(key=lambda b: (b[1], b[0]))
    return final_mask, kept_boxes, int((final_mask > 0).sum())


def build_center_subtitle_mask(center_bgr: np.ndarray, full_h: int, full_w: int) -> tuple[np.ndarray, int]:
    """Extract white floating [Subtitle]/[Sticker] text pixels (native roi_bgr shape) stripping cursors."""
    work_mask, _, _ = extract_floating_subtitle_lines(center_bgr, full_h, full_w)
    rh, rw = center_bgr.shape[:2]
    if work_mask.shape != (rh, rw):
        work_mask = cv2.resize(work_mask, (rw, rh), interpolation=cv2.INTER_NEAREST)
    return work_mask, int((work_mask > 0).sum())


def build_decision_option_mask(opt_bgr: np.ndarray, full_h: int, full_w: int) -> np.ndarray:
    """Extract crisp white text inside a Doctor [Decision] bar while stripping any overlapping mouse cursor."""
    hsv = cv2.cvtColor(opt_bgr, cv2.COLOR_BGR2HSV)
    raw_mask = ((hsv[:, :, 2] >= 195) & (hsv[:, :, 1] <= 40)).astype(np.uint8) * 255
    if int((raw_mask > 0).sum()) == 0:
        return raw_mask

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_mask)
    max_char_h = max(16, int(0.044 * full_h))
    max_char_w = max(18, int(0.044 * full_w))
    max_char_area = max(120, int(0.0010 * full_w * full_h))

    clean = np.zeros_like(raw_mask)
    for idx in range(1, num_labels):
        cw = int(stats[idx, cv2.CC_STAT_WIDTH])
        ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if ch > max_char_h or cw > max_char_w or area > max_char_area:
            continue
        clean[labels == idx] = 255
    return clean


def detect_story_hud(hsv_16_9: np.ndarray) -> tuple[bool, int]:
    """Verify Arknights story-mode top HUD (⚙ / LOG / 👁 on top-left + 自动 / 跳过 ▶ on top-right).

    Rejects desktop windows, browsers, and non-story game screens (lobby, combat, base, gacha).
    Returns (is_story_hud, matched_slot_count_out_of_5).
    """
    matched = 0
    # 1. Check top-left 3 icons + their separating gaps
    tl_densities: list[float] = []
    for roi in _STORY_TL_SLOTS:
        patch = crop_norm(hsv_16_9, roi)
        if patch.size == 0:
            tl_densities.append(0.0)
            continue
        dens = float(((patch[:, :, 2] >= 135) & (patch[:, :, 1] <= 45)).mean())
        tl_densities.append(dens)
        if 0.04 <= dens <= 0.65:
            matched += 1

    # Reject solid bright top-left areas where gaps between icons are equally flooded with white
    tl_gap_dens = [
        float(((crop_norm(hsv_16_9, g)[:, :, 2] >= 135) & (crop_norm(hsv_16_9, g)[:, :, 1] <= 45)).mean())
        for g in _STORY_TL_GAPS
    ]
    tl_gaps_clean = sum(1 for gd in tl_gap_dens if gd < 0.25) >= 1

    # 2. Check top-right 2 controls (自动 + 跳过 ▶) + separating gap
    tr_matched = 0
    for roi in _STORY_TR_SLOTS:
        patch = crop_norm(hsv_16_9, roi)
        if patch.size == 0:
            continue
        dens = float(((patch[:, :, 2] >= 165) & (patch[:, :, 1] <= 45)).mean())
        if 0.04 <= dens <= 0.60:
            matched += 1
            tr_matched += 1

    tr_gap_patch = crop_norm(hsv_16_9, _STORY_TR_GAP)
    tr_gap_dens = (
        float(((tr_gap_patch[:, :, 2] >= 165) & (tr_gap_patch[:, :, 1] <= 45)).mean())
        if tr_gap_patch.size > 0
        else 1.0
    )
    tr_gap_clean = tr_gap_dens < 0.20

    # Require >= 4/5 story HUD slots AND at least 1 top-right control AND clean icon gaps
    is_story = (matched >= 4) and (tr_matched >= 1) and tl_gaps_clean and tr_gap_clean
    return is_story, matched


def crop_norm(img: np.ndarray, roi: tuple[float, float, float, float]) -> np.ndarray:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = roi
    return img[int(round(y1 * h)) : int(round(y2 * h)), int(round(x1 * w)) : int(round(x2 * w))]


def build_body_white_mask(body_bgr: np.ndarray) -> np.ndarray:
    """High-brightness low-saturation foreground binarization for normal dialogue white text (Appendix B.2)."""
    hsv = cv2.cvtColor(body_bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] >= 210) & (hsv[:, :, 1] <= 35)).astype(np.uint8) * 255


def build_speaker_gray_mask(name_bgr: np.ndarray) -> np.ndarray:
    """Medium-gray low-saturation foreground binarization for normal dialogue speaker name (Appendix B.2)."""
    hsv = cv2.cvtColor(name_bgr, cv2.COLOR_BGR2HSV)
    return ((hsv[:, :, 2] >= 110) & (hsv[:, :, 2] <= 175) & (hsv[:, :, 1] <= 25)).astype(np.uint8) * 255


def detect_yellow_marker(hsv_16_9: np.ndarray) -> tuple[int, float | None]:
    """Scan Log yellow ▶ band (x in [0.195, 0.215W], HSV H 18-35, S>120, V>150) (Appendix A.4)."""
    h, w = hsv_16_9.shape[:2]
    x1, x2 = int(LOG_YELLOW_BAND_X[0] * w), int(LOG_YELLOW_BAND_X[1] * w)
    band = hsv_16_9[:, x1:x2]
    mask = (
        (band[:, :, 0] >= 18)
        & (band[:, :, 0] <= 35)
        & (band[:, :, 1] > 120)
        & (band[:, :, 2] > 150)
    )
    px = int(mask.sum())
    if px < 40:
        return px, None
    ys = np.where(mask)[0]
    y_center = float(ys.mean()) / max(1, h)
    return px, y_center


def classify_scene(content_16_9_bgr: np.ndarray) -> SceneAnalysis:
    """Classify a 16:9 normalized game frame into NORMAL_DIALOG, LOG_SCREEN, BLACK_TRANSITION, or UNKNOWN."""
    gray = cv2.cvtColor(content_16_9_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(content_16_9_bgr, cv2.COLOR_BGR2HSV)
    mean_gray = float(gray.mean())

    # 1. Story HUD gate (top-left 3 icons + top-right 自动/跳过)
    has_story_hud, hud_score = detect_story_hud(hsv)

    # 2. Bottom dialogue white text pixels & dark bottom backdrop check (exclude white text itself!)
    body_bgr = crop_norm(content_16_9_bgr, NORMAL_BODY_ROI)
    body_mask = build_body_white_mask(body_bgr)
    body_white_px = int((body_mask > 0).sum())
    body_white_ratio = float((body_mask > 0).mean()) if body_mask.size > 0 else 0.0
    dlg_strip_v = crop_norm(hsv, (0.05, 0.87, 0.95, 0.98))[:, :, 2]
    dlg_non_white = dlg_strip_v[dlg_strip_v < 200]
    if dlg_non_white.size > 0:
        dlg_bg_median = float(np.median(dlg_non_white))
        dlg_bg_p90 = float(np.percentile(dlg_non_white, 90))
    else:
        dlg_bg_median = 255.0
        dlg_bg_p90 = 255.0

    # 3. Yellow ▶ marker in Log x-band
    yellow_px, yellow_y = detect_yellow_marker(hsv)

    # 4. Top central ⌃ button max V (Appendix A.4: > 100 means Log list is scrolled up)
    caret_hsv = crop_norm(hsv, LOG_TOP_CARET_ROI)
    top_caret_max_v = float(caret_hsv[:, :, 2].max()) if caret_hsv.size > 0 else 0.0

    # 5. Log body region bright text pixels (for black-transition sanity check)
    log_band_hsv = crop_norm(hsv, (0.224, 0.14, 0.86, 0.78))
    log_white_px = int(((log_band_hsv[:, :, 2] >= 170) & (log_band_hsv[:, :, 1] <= 40)).sum())

    # 6. Normal bottom dialogue gate (now supports pitch-black backdrops while rejecting bright rooftop glare)
    is_normal_dialog = (
        has_story_hud
        and body_white_px >= 120
        and body_white_ratio <= 0.30
        and dlg_bg_median <= 95.0
        and dlg_bg_p90 <= 110.0
        and yellow_px < 60
    )

    # 7. Decision option bars & full-canvas floating subtitle detection
    decision_boxes: list[tuple[float, float, float, float]] = []
    center_sub_px = 0
    floating_line_boxes: list[tuple[int, int, int, int]] = []
    floating_diff_mask: np.ndarray | None = None
    is_log_screen = (
        has_story_hud
        and not is_normal_dialog
        and mean_gray <= 30.0
        and (yellow_px >= 60 or top_caret_max_v > 100.0)
    )
    if has_story_hud and not is_normal_dialog and not is_log_screen and yellow_px < 60:
        decision_boxes = detect_decision_boxes(hsv)
        if not decision_boxes and mean_gray <= 110.0:
            h_full, w_full = content_16_9_bgr.shape[:2]
            float_bgr = crop_norm(content_16_9_bgr, FLOATING_SUBTITLE_ROI)
            floating_diff_mask, floating_line_boxes, center_sub_px = extract_floating_subtitle_lines(
                float_bgr, h_full, w_full
            )

    # Classification logic (Appendices A & B + Decision options + Full-canvas floating subtitles)
    if is_log_screen:
        kind = SceneKind.LOG_SCREEN
    elif has_story_hud and decision_boxes and not is_normal_dialog and yellow_px < 60:
        kind = SceneKind.DECISION_OPTIONS
    elif is_normal_dialog:
        kind = SceneKind.NORMAL_DIALOG
    elif (
        has_story_hud
        and not is_normal_dialog
        and not decision_boxes
        and yellow_px < 60
        and center_sub_px >= 60
    ):
        kind = SceneKind.CENTER_SUBTITLE
    elif mean_gray < 12.0 and body_white_px < 80 and yellow_px < 60 and log_white_px < 300:
        kind = SceneKind.BLACK_TRANSITION
    else:
        kind = SceneKind.UNKNOWN

    return SceneAnalysis(
        kind=kind,
        mean_gray=mean_gray,
        dialog_body_white_px=body_white_px,
        yellow_marker_px=yellow_px,
        yellow_marker_y_norm=yellow_y,
        top_caret_max_v=top_caret_max_v,
        has_story_hud=has_story_hud,
        hud_score=hud_score,
        decision_boxes=decision_boxes,
        center_subtitle_px=center_sub_px,
        floating_line_boxes=floating_line_boxes,
        floating_diff_mask=floating_diff_mask,
    )
