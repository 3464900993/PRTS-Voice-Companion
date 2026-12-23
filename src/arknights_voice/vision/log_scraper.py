"""Log (text history) screen visual scraper calibrated to Spec §7.2 & Appendix A."""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import re
from typing import Literal

import cv2
import numpy as np
from rapidfuzz import fuzz

from arknights_voice.shared.models import SceneKind
from arknights_voice.shared.normalize import normalize_speaker, normalize_text
from arknights_voice.vision.capture import extract_content_16_9
from arknights_voice.vision.ocr_engine import OcrBackend, slice_lines_by_projection
from arknights_voice.vision.scene_classifier import classify_scene, crop_norm

_LOG_SPEAKABLE_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")
_DOCTOR_BRACKET_RE = re.compile(r"【([^】]+)】")


LogState = Literal["not_log", "scrolling", "at_bottom", "scrolled_up"]


@dataclass(slots=True)
class ScrapedLogLine:
    speaker: str
    text: str
    is_current: bool
    y_norm: float
    dedup_hash: str


@dataclass(slots=True)
class LogFrameResult:
    state: LogState
    timestamp_s: float
    motion_diff: float
    yellow_y_norm: float | None
    top_caret_max_v: float
    ocr_triggered: bool = False
    new_lines: list[ScrapedLogLine] = field(default_factory=list)
    current_line: ScrapedLogLine | None = None


class LogVisualScraper:
    """Implements Appendix A state machine, motion gate, projection slicing, and option filtering.

    Key Appendix A parameters:
    - Yellow ▶: HSV H 18-35, S>120, V>150, x in [0.195, 0.215W]; at-bottom y ≈ 0.497H
    - Blue ▶ / blue option text: HSV H 95-125, S>100, V>100 -> rejected as player choice
    - Top ⌃ button: max V > 100 <=> list is not at bottom
    - Motion gate: text-region frame diff > 2.0 => scrolling (skip OCR); stable >= 100ms before OCR
    - Name column: x < 0.190W; Dialogue column: x >= 0.224W; empty name => narration
    - Fade filtering: skip top 1 fading row (y < 0.12H) and bottom fading region (y > 0.82H)
    """

    TEXT_REGION_ROI = (0.04, 0.10, 0.96, 0.84)
    NAME_X_RANGE = (0.04, 0.190)
    MARKER_X_RANGE = (0.192, 0.220)
    BODY_X_RANGE = (0.224, 0.960)
    SAFE_Y_RANGE = (0.115, 0.815)  # skips top fading line & bottom 1-2 fading lines
    PEEK_Y_RANGE = (0.070, 0.875)  # slightly wider band so wrapped lines crossing SAFE_Y_RANGE stay grouped
    # Empirically calibrated from real Log screenshots:
    # Wrapped continuation gap = ~0.016H; standalone narration / new entry gap = ~0.047-0.054H.
    MAX_WRAP_GAP_NORM = 0.032

    def __init__(
        self,
        ocr: OcrBackend | None = None,
        motion_diff_thresh: float = 2.0,
        stable_ms: float = 60.0,
        doctor_nickname: str = "",
    ) -> None:
        self.ocr = ocr
        self.motion_diff_thresh = motion_diff_thresh
        self.stable_s = stable_ms / 1000.0
        self.doctor_nickname = doctor_nickname

        self._prev_text_gray: np.ndarray | None = None
        self._stable_since_s: float | None = None
        self._ocr_done_for_settled_frame: bool = False
        self._seen_hashes: set[str] = set()
        self._seen_texts_by_speaker: dict[str, list[str]] = {}
        self._seen_texts_all: list[str] = []

    def reset_session(self) -> None:
        self._prev_text_gray = None
        self._stable_since_s = None
        self._ocr_done_for_settled_frame = False
        self._seen_hashes.clear()
        self._seen_texts_by_speaker.clear()
        self._seen_texts_all.clear()

    @staticmethod
    def _strip_cursor_blobs(mask: np.ndarray, full_h: int, full_w: int) -> np.ndarray:
        """Remove oversized solid white mouse-cursor components so pointer never merges or fakes Log rows."""
        if int((mask > 0).sum()) == 0:
            return mask
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        max_ch = max(16, int(0.044 * full_h))
        max_cw = max(18, int(0.044 * full_w))
        max_area = max(120, int(0.0010 * full_w * full_h))
        clean = np.zeros_like(mask)
        for idx in range(1, n):
            cw = int(stats[idx, cv2.CC_STAT_WIDTH])
            ch = int(stats[idx, cv2.CC_STAT_HEIGHT])
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if ch > max_ch or cw > max_cw or area > max_area:
                continue
            clean[labels == idx] = 255
        return clean

    @staticmethod
    def _is_blue_option_row(row_hsv: np.ndarray, marker_hsv: np.ndarray) -> bool:
        """Detect player option rows by blue ▶ OR blue text color (Appendix A.5 #2)."""
        # Blue ▶ in marker band
        blue_marker = (
            (marker_hsv[:, :, 0] >= 95)
            & (marker_hsv[:, :, 0] <= 125)
            & (marker_hsv[:, :, 1] > 120)
            & (marker_hsv[:, :, 2] > 120)
        )
        if int(blue_marker.sum()) >= 15:
            return True

        # Blue option text in dialogue band (even when blue ▶ has disappeared)
        blue_text = (
            (row_hsv[:, :, 0] >= 95)
            & (row_hsv[:, :, 0] <= 125)
            & (row_hsv[:, :, 1] > 80)
            & (row_hsv[:, :, 2] > 100)
        )
        white_text = (row_hsv[:, :, 2] >= 165) & (row_hsv[:, :, 1] <= 45)
        b_cnt = int(blue_text.sum())
        w_cnt = int(white_text.sum())
        return b_cnt >= 40 and b_cnt > w_cnt * 0.4

    @staticmethod
    def _extract_row_bands_and_mask(content_bgr: np.ndarray) -> tuple[list[tuple[int, int]], np.ndarray, int]:
        """Slice Log lines via horizontal projection over peek vertical zone (no fixed line pitch).

        Uses PEEK_Y_RANGE so wrapped continuation lines crossing SAFE_Y_RANGE boundaries remain
        attached to their parent entry instead of leaking as orphaned narration or half-sentences.
        Returns (bands, clean_white_mask_for_body, y_top) where clean_white_mask has already been
        cursor-stripped across full height and right width.
        """
        h, w = content_bgr.shape[:2]
        y_top = int(LogVisualScraper.PEEK_Y_RANGE[0] * h)
        y_bot = int(LogVisualScraper.PEEK_Y_RANGE[1] * h)
        bx1 = int(LogVisualScraper.BODY_X_RANGE[0] * w)
        bx2 = int(LogVisualScraper.BODY_X_RANGE[1] * w)

        # Include the full right side up to w when stripping cursor blobs so an edge-straddling
        # mouse pointer near 0.96W is removed whole instead of leaving a sliced tip inside BODY_X_RANGE!
        body_ext_hsv = cv2.cvtColor(content_bgr[y_top:y_bot, bx1:w], cv2.COLOR_BGR2HSV)
        body_w = bx2 - bx1
        # Include both bright white dialogue text and blue option text so option blocks are sliced cleanly & filtered;
        # use a gentler threshold in the top/bottom fading peek margins only to catch fading parent/tail lines.
        white_ext = ((body_ext_hsv[:, :, 2] >= 145) & (body_ext_hsv[:, :, 1] <= 50)).astype(np.uint8) * 255
        safe_y1_rel = max(0, int(LogVisualScraper.SAFE_Y_RANGE[0] * h) - y_top)
        safe_y2_rel = min(body_ext_hsv.shape[0], int(LogVisualScraper.SAFE_Y_RANGE[1] * h) - y_top)
        faded_ext = ((body_ext_hsv[:, :, 2] >= 95) & (body_ext_hsv[:, :, 1] <= 45)).astype(np.uint8) * 255
        if safe_y1_rel > 0:
            white_ext[:safe_y1_rel, :] = np.maximum(white_ext[:safe_y1_rel, :], faded_ext[:safe_y1_rel, :])
            # Exclude top-center ⌃ caret icon & top-right HUD (自动/跳过) from peek margin
            caret_x1 = max(0, int(0.45 * w) - bx1)
            caret_x2 = max(0, int(0.55 * w) - bx1)
            hud_x1 = max(0, int(0.76 * w) - bx1)
            white_ext[:safe_y1_rel, caret_x1:caret_x2] = 0
            white_ext[:safe_y1_rel, hud_x1:] = 0
        if safe_y2_rel < body_ext_hsv.shape[0]:
            white_ext[safe_y2_rel:, :] = np.maximum(white_ext[safe_y2_rel:, :], faded_ext[safe_y2_rel:, :])

        white_ext = LogVisualScraper._strip_cursor_blobs(white_ext, h, w)
        white_mask = white_ext[:, :body_w]
        body_hsv = body_ext_hsv[:, :body_w]
        blue_mask = (
            (body_hsv[:, :, 0] >= 95)
            & (body_hsv[:, :, 0] <= 125)
            & (body_hsv[:, :, 1] > 80)
            & (body_hsv[:, :, 2] > 100)
        ).astype(np.uint8) * 255
        text_mask = cv2.bitwise_or(white_mask, blue_mask)

        boxes = slice_lines_by_projection(
            text_mask,
            min_row_px=6,
            min_line_height=max(10, int(0.014 * h)),
            gap_merge_px=max(4, int(0.006 * h)),
        )
        # Filter out tiny noise (< 0.8% of W, keeping 1-2 char wrapped tails like "了。") or abnormally tall bands
        min_w = max(8, int(0.008 * w))
        max_h = max(24, int(0.055 * h))
        bands: list[tuple[int, int]] = []
        for x1, ry1, x2, ry2 in boxes:
            if (x2 - x1) < min_w or (ry2 - ry1) > max_h:
                continue
            bands.append((y_top + ry1, y_top + ry2))
        return bands, white_mask, y_top

    @staticmethod
    def _extract_row_bands(content_bgr: np.ndarray) -> list[tuple[int, int]]:
        bands, _, _ = LogVisualScraper._extract_row_bands_and_mask(content_bgr)
        return bands

    def _is_already_seen(self, speaker_norm: str, text_norm: str, dedup_hash: str) -> bool:
        if dedup_hash in self._seen_hashes:
            return True
        prev_list = self._seen_texts_by_speaker.get(speaker_norm, [])
        if any(fuzz.ratio(text_norm, prev) >= 92.0 for prev in prev_list):
            return True
        # Guard against speaker column fading at top/bottom edge or 1-char speaker OCR jitter
        if not speaker_norm and len(text_norm) >= 4:
            if any(fuzz.ratio(text_norm, prev) >= 92.0 for prev in self._seen_texts_all):
                return True
        elif len(text_norm) >= 8:
            if any(fuzz.ratio(text_norm, prev) >= 95.0 for prev in self._seen_texts_all):
                return True
        return False

    def _mark_seen(self, speaker_norm: str, text_norm: str, dedup_hash: str) -> None:
        self._seen_hashes.add(dedup_hash)
        bucket = self._seen_texts_by_speaker.setdefault(speaker_norm, [])
        bucket.append(text_norm)
        if len(bucket) > 200:
            del bucket[:100]
        self._seen_texts_all.append(text_norm)
        if len(self._seen_texts_all) > 400:
            del self._seen_texts_all[:200]

    def process_frame(self, frame_bgr: np.ndarray, timestamp_s: float, run_ocr: bool = True) -> LogFrameResult:
        """Process one captured frame through Appendix A state machine and optionally OCR settled rows."""
        content, _ = extract_content_16_9(frame_bgr)
        scene = classify_scene(content)
        if scene.kind != SceneKind.LOG_SCREEN:
            self._prev_text_gray = None
            self._stable_since_s = None
            self._ocr_done_for_settled_frame = False
            return LogFrameResult(
                state="not_log",
                timestamp_s=timestamp_s,
                motion_diff=0.0,
                yellow_y_norm=scene.yellow_marker_y_norm,
                top_caret_max_v=scene.top_caret_max_v,
            )

        text_gray = cv2.cvtColor(crop_norm(content, self.TEXT_REGION_ROI), cv2.COLOR_BGR2GRAY)
        motion_diff = 0.0
        if self._prev_text_gray is not None and self._prev_text_gray.shape == text_gray.shape:
            motion_diff = float(np.abs(text_gray.astype(np.float32) - self._prev_text_gray.astype(np.float32)).mean())
        self._prev_text_gray = text_gray

        # Motion gate (Appendix A.4): diff > 2.0 => scrolling, skip OCR
        if motion_diff > self.motion_diff_thresh:
            self._stable_since_s = None
            self._ocr_done_for_settled_frame = False
            return LogFrameResult(
                state="scrolling",
                timestamp_s=timestamp_s,
                motion_diff=motion_diff,
                yellow_y_norm=scene.yellow_marker_y_norm,
                top_caret_max_v=scene.top_caret_max_v,
            )

        # Determine settled sub-state: at_bottom vs scrolled_up (Appendix A.2)
        at_bottom = (
            scene.yellow_marker_y_norm is not None
            and abs(scene.yellow_marker_y_norm - 0.497) <= 0.035
            and scene.top_caret_max_v <= 100.0
        )
        state: LogState = "at_bottom" if at_bottom else "scrolled_up"

        if self._stable_since_s is None:
            self._stable_since_s = timestamp_s

        # Must remain stable >= 100ms before triggering OCR
        if (timestamp_s - self._stable_since_s) < self.stable_s:
            return LogFrameResult(
                state=state,
                timestamp_s=timestamp_s,
                motion_diff=motion_diff,
                yellow_y_norm=scene.yellow_marker_y_norm,
                top_caret_max_v=scene.top_caret_max_v,
            )

        if self._ocr_done_for_settled_frame or not run_ocr or self.ocr is None:
            return LogFrameResult(
                state=state,
                timestamp_s=timestamp_s,
                motion_diff=motion_diff,
                yellow_y_norm=scene.yellow_marker_y_norm,
                top_caret_max_v=scene.top_caret_max_v,
                ocr_triggered=False,
            )

        # Perform single settled OCR pass over sliced rows
        self._ocr_done_for_settled_frame = True
        h, w = content.shape[:2]
        hsv_full = cv2.cvtColor(content, cv2.COLOR_BGR2HSV)
        nx1, nx2 = int(self.NAME_X_RANGE[0] * w), int(self.NAME_X_RANGE[1] * w)
        mx1, mx2 = int(self.MARKER_X_RANGE[0] * w), int(self.MARKER_X_RANGE[1] * w)
        bx1, bx2 = int(self.BODY_X_RANGE[0] * w), int(self.BODY_X_RANGE[1] * w)

        bands, clean_white_mask, mask_y_top = self._extract_row_bands_and_mask(content)
        mask_y_bot = mask_y_top + clean_white_mask.shape[0]
        pad = max(4, int(0.005 * h))

        # 1. Group tightly spaced continuation lines (gap <= 0.032H, no speaker) into the previous Log entry,
        #    while preserving standalone narration rows (full paragraph gap ~0.054H, no speaker)!
        entries: list[dict] = []
        for y1, y2 in bands:
            cy1 = max(0, y1 - pad)
            cy2 = min(h, y2 + pad)
            row_body_hsv = hsv_full[cy1:cy2, bx1:bx2]
            row_marker_hsv = hsv_full[cy1:cy2, mx1:mx2]

            # Filter player choice / option rows (blue ▶ or blue text)
            if self._is_blue_option_row(row_body_hsv, row_marker_hsv):
                continue

            row_name_hsv = hsv_full[cy1:cy2, nx1:nx2]
            name_fg = ((row_name_hsv[:, :, 2] >= 85) & (row_name_hsv[:, :, 1] <= 40)).astype(np.uint8) * 255
            has_speaker = int((name_fg > 0).sum()) >= 30

            if not has_speaker and entries:
                prev_last_y2 = entries[-1]["bands"][-1][1]
                gap_norm = (y1 - prev_last_y2) / max(1.0, float(h))
                if gap_norm <= self.MAX_WRAP_GAP_NORM:
                    entries[-1]["bands"].append((y1, y2))
                    continue

            entries.append(
                {
                    "bands": [(y1, y2)],
                    "has_speaker": has_speaker,
                    "first_name_fg": name_fg if has_speaker else None,
                    "first_cy": (cy1, cy2),
                }
            )

        # 2. Keep only complete entries fully inside SAFE_Y_RANGE (prevents fading/clipped partials & orphan tails),
        #    then OCR each grouped logical entry cleanly.
        safe_y_min = int(self.SAFE_Y_RANGE[0] * h)
        safe_y_max = int(self.SAFE_Y_RANGE[1] * h)
        new_lines: list[ScrapedLogLine] = []
        current_line: ScrapedLogLine | None = None

        for entry in entries:
            first_y1, first_y2 = entry["bands"][0]
            last_y2 = entry["bands"][-1][1]
            if first_y1 < safe_y_min or last_y2 > safe_y_max:
                continue

            body_parts: list[str] = []
            for y1, y2 in entry["bands"]:
                cy1 = max(mask_y_top, y1 - pad)
                cy2 = min(mask_y_bot, y2 + pad)
                if cy2 <= cy1:
                    continue
                body_fg = clean_white_mask[cy1 - mask_y_top : cy2 - mask_y_top, :]
                part_text, _ = self.ocr.recognize_region_from_mask(content[cy1:cy2, bx1:bx2], body_fg)
                if part_text:
                    body_parts.append(part_text)

            body_text = "".join(body_parts).strip()
            if not body_text or not _LOG_SPEAKABLE_RE.search(body_text):
                continue

            speaker_text = ""
            if entry["has_speaker"] and entry["first_name_fg"] is not None:
                fcy1, fcy2 = entry["first_cy"]
                speaker_text, _ = self.ocr.recognize_region_from_mask(
                    content[fcy1:fcy2, nx1:nx2],
                    entry["first_name_fg"],
                )

            speaker_norm = normalize_speaker(speaker_text)
            y_center = ((first_y1 + first_y2) / 2.0) / max(1, h)
            is_current = (
                state == "at_bottom"
                and scene.yellow_marker_y_norm is not None
                and abs(y_center - scene.yellow_marker_y_norm) <= 0.035
            )

            # In Log view, Doctor's selected choices appear with no speaker column and wrapped in 【...】
            # (and stacked options may share tight spacing -> split each 【...】 and route to "博士").
            if not speaker_norm and body_text.startswith("【") and "】" in body_text:
                bracket_opts = [opt.strip() for opt in _DOCTOR_BRACKET_RE.findall(body_text)]
                emitted_pairs = [
                    ("博士", opt)
                    for opt in bracket_opts
                    if opt and _LOG_SPEAKABLE_RE.search(opt)
                ]
            else:
                emitted_pairs = [(speaker_norm, body_text)]

            for spk_out, txt_out in emitted_pairs:
                text_norm = normalize_text(txt_out, doctor_nickname=self.doctor_nickname)
                if not text_norm:
                    continue
                dedup_hash = hashlib.sha256(f"{spk_out}|{text_norm}".encode("utf-8")).hexdigest()[:24]
                scraped = ScrapedLogLine(
                    speaker=spk_out,
                    text=txt_out,
                    is_current=is_current,
                    y_norm=y_center,
                    dedup_hash=dedup_hash,
                )
                if is_current:
                    current_line = scraped
                if not self._is_already_seen(spk_out, text_norm, dedup_hash):
                    self._mark_seen(spk_out, text_norm, dedup_hash)
                    new_lines.append(scraped)

        return LogFrameResult(
            state=state,
            timestamp_s=timestamp_s,
            motion_diff=motion_diff,
            yellow_y_norm=scene.yellow_marker_y_norm,
            top_caret_max_v=scene.top_caret_max_v,
            ocr_triggered=True,
            new_lines=new_lines,
            current_line=current_line,
        )
