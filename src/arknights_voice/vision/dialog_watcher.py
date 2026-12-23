"""Foreground-binarized dialogue, center-subtitle & Doctor-option watcher (Spec §5.2, Appendix B)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from arknights_voice.shared.models import SceneKind
from arknights_voice.vision.capture import extract_content_16_9
from arknights_voice.vision.scene_classifier import (
    FLOATING_SUBTITLE_ROI,
    NORMAL_BODY_ROI,
    NORMAL_NAME_ROI,
    build_body_white_mask,
    build_decision_option_mask,
    build_speaker_gray_mask,
    classify_scene,
    crop_norm,
    extract_floating_subtitle_lines,
)


DialogEventKind = Literal["none", "changed", "settled", "decision_ready", "decision_selected"]


@dataclass(slots=True)
class DialogWatchEvent:
    kind: DialogEventKind
    timestamp_s: float
    scene_kind: SceneKind
    body_bin_diff: float = 0.0
    body_changed_px: int = 0
    name_changed_px: int = 0
    is_page_replacement: bool = False
    content_box: tuple[int, int, int, int] = (0, 0, 0, 0)
    decision_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    floating_line_boxes: list[tuple[int, int, int, int]] = field(default_factory=list)
    content_bgr: np.ndarray | None = None
    body_bgr: np.ndarray | None = None
    body_mask: np.ndarray | None = None
    name_bgr: np.ndarray | None = None
    name_mask: np.ndarray | None = None


class NormalDialogWatcher:
    """Monitors story dialogue, centered [Subtitle]/[Sticker], and Doctor [Decision] options.

    - Normal dialogue excludes bottom-right corner (x > 0.885W) & upper sprites (y < 0.858H).
    - Binarizes foreground text before frame differencing so rain/snow/particles are ignored.
    - Center subtitles strip oversized mouse-cursor components before stability checks.
    - Doctor option bars emit 'decision_ready' once stable and 'decision_selected' when dismissed.
    - Immediately emits kind="changed" on mutation (triggers <=80ms audio stop()).
    - Emits kind="settled" once continuously stable for >= 150ms (solving rapid Skip & typewriter).
    """

    def __init__(
        self,
        debounce_ms: float = 150.0,
        body_diff_thresh: float = 0.05,
        body_px_thresh: int = 40,
        name_px_thresh: int = 45,
        min_body_white_px: int = 120,
        min_center_subtitle_px: int = 60,
        floating_core_px_thresh: int = 65,
    ) -> None:
        self.debounce_s = debounce_ms / 1000.0
        self.body_diff_thresh = body_diff_thresh
        self.body_px_thresh = body_px_thresh
        self.name_px_thresh = name_px_thresh
        self.min_body_white_px = min_body_white_px
        self.min_center_subtitle_px = min_center_subtitle_px
        self.floating_core_px_thresh = floating_core_px_thresh
        self._kernel5 = np.ones((5, 5), dtype=np.uint8)

        self._prev_body_mask: np.ndarray | None = None
        self._prev_name_mask: np.ndarray | None = None
        self._stable_since_s: float | None = None
        self._emitted_for_current: bool = False
        self._had_active_dialog: bool = False
        self._active_scene_kind: SceneKind = SceneKind.UNKNOWN

        self._in_decision_options: bool = False
        self._decision_stable_since_s: float | None = None
        self._decision_emitted: bool = False
        self._prev_decision_boxes: list[tuple[float, float, float, float]] = []
        self._prev_decision_mask: np.ndarray | None = None

    def reset(self) -> None:
        self._prev_body_mask = None
        self._prev_name_mask = None
        self._stable_since_s = None
        self._emitted_for_current = False
        self._had_active_dialog = False
        self._active_scene_kind = SceneKind.UNKNOWN
        self._in_decision_options = False
        self._decision_stable_since_s = None
        self._decision_emitted = False
        self._prev_decision_boxes = []
        self._prev_decision_mask = None

    def _clear_dialog_state(self) -> bool:
        was_active = self._had_active_dialog
        self._prev_body_mask = None
        self._prev_name_mask = None
        self._stable_since_s = None
        self._emitted_for_current = False
        self._had_active_dialog = False
        self._active_scene_kind = SceneKind.UNKNOWN
        return was_active

    def _clear_decision_state(self) -> None:
        self._in_decision_options = False
        self._decision_stable_since_s = None
        self._decision_emitted = False
        self._prev_decision_boxes = []
        self._prev_decision_mask = None

    @staticmethod
    def _build_decision_text_mask(
        content: np.ndarray,
        boxes: list[tuple[float, float, float, float]],
    ) -> np.ndarray | None:
        """Build a compact cursor-stripped text mask across all option bars to detect consecutive options."""
        if not boxes:
            return None
        h_full, w_full = content.shape[:2]
        strips: list[np.ndarray] = []
        for box in boxes:
            inner = (
                min(0.99, box[0] + 0.020),
                min(0.99, box[1] + 0.015),
                max(0.01, box[2] - 0.020),
                max(0.01, box[3] - 0.015),
            )
            opt_bgr = crop_norm(content, inner)
            if opt_bgr.size == 0:
                strips.append(np.zeros((40, 320), dtype=np.uint8))
                continue
            raw_m = build_decision_option_mask(opt_bgr, h_full, w_full)
            resized = cv2.resize(raw_m, (320, 40), interpolation=cv2.INTER_NEAREST)
            strips.append(resized)
        return np.vstack(strips) if strips else None

    def _decision_text_mutated(self, curr_mask: np.ndarray | None) -> bool:
        if curr_mask is None or self._prev_decision_mask is None:
            return curr_mask is not self._prev_decision_mask
        if curr_mask.shape != self._prev_decision_mask.shape:
            return True
        k3 = np.ones((3, 3), dtype=np.uint8)
        prev_w = self._prev_decision_mask > 0
        curr_w = curr_mask > 0
        added = int((curr_w & (cv2.dilate(self._prev_decision_mask, k3) == 0)).sum())
        removed = int((prev_w & (cv2.dilate(curr_mask, k3) == 0)).sum())
        return (added + removed) >= 28

    @staticmethod
    def _decision_boxes_similar(
        prev_boxes: list[tuple[float, float, float, float]],
        curr_boxes: list[tuple[float, float, float, float]],
    ) -> bool:
        if len(prev_boxes) != len(curr_boxes):
            return False
        for a, b in zip(prev_boxes, curr_boxes):
            if abs(a[1] - b[1]) > 0.02 or abs(a[3] - b[3]) > 0.02:
                return False
        return True

    def _seed_post_decision_dialog(self, content: np.ndarray, scene_kind: SceneKind, timestamp_s: float) -> None:
        """If the frame immediately after dismissing options already has dialogue/subtitle, seed debounce."""
        if scene_kind == SceneKind.NORMAL_DIALOG:
            body_bgr = crop_norm(content, NORMAL_BODY_ROI)
            name_bgr = crop_norm(content, NORMAL_NAME_ROI)
            body_mask = build_body_white_mask(body_bgr)
            name_mask = build_speaker_gray_mask(name_bgr)
            if int((body_mask > 0).sum()) >= self.min_body_white_px:
                self._prev_body_mask = body_mask
                self._prev_name_mask = name_mask
                self._stable_since_s = timestamp_s
                self._emitted_for_current = False
                self._had_active_dialog = True
                self._active_scene_kind = SceneKind.NORMAL_DIALOG
        elif scene_kind == SceneKind.CENTER_SUBTITLE:
            center_bgr = crop_norm(content, FLOATING_SUBTITLE_ROI)
            center_mask, _, center_px = extract_floating_subtitle_lines(center_bgr, content.shape[0], content.shape[1])
            if center_px >= self.min_center_subtitle_px:
                self._prev_body_mask = center_mask
                self._prev_name_mask = None
                self._stable_since_s = timestamp_s
                self._emitted_for_current = False
                self._had_active_dialog = True
                self._active_scene_kind = SceneKind.CENTER_SUBTITLE

    def update(self, frame_bgr: np.ndarray, timestamp_s: float) -> DialogWatchEvent:
        """Process a captured frame at timestamp_s (20-30fps) and return state event."""
        content, content_box = extract_content_16_9(frame_bgr)
        scene = classify_scene(content)

        # 1. Handle Doctor [Decision] options state machine (including back-to-back consecutive options!)
        if scene.kind == SceneKind.DECISION_OPTIONS:
            was_active_dialog = self._clear_dialog_state()
            boxes = list(scene.decision_boxes)
            curr_dec_mask = self._build_decision_text_mask(content, boxes)
            boxes_same = self._decision_boxes_similar(self._prev_decision_boxes, boxes)
            text_changed = self._decision_text_mutated(curr_dec_mask)

            if not self._in_decision_options or not boxes_same or text_changed:
                was_prev_ready = self._in_decision_options and self._decision_emitted
                self._in_decision_options = True
                self._decision_stable_since_s = timestamp_s
                self._decision_emitted = False
                self._prev_decision_boxes = boxes
                self._prev_decision_mask = curr_dec_mask
                if was_prev_ready:
                    # Direct transition from Option Screen A -> Option Screen B without blank frame!
                    return DialogWatchEvent(
                        kind="decision_selected",
                        timestamp_s=timestamp_s,
                        scene_kind=scene.kind,
                        content_box=content_box,
                        decision_boxes=boxes,
                        content_bgr=content,
                    )
                return DialogWatchEvent(
                    kind="changed" if was_active_dialog else "none",
                    timestamp_s=timestamp_s,
                    scene_kind=scene.kind,
                    is_page_replacement=was_active_dialog,
                    content_box=content_box,
                    decision_boxes=boxes,
                )

            self._prev_decision_mask = curr_dec_mask
            if self._decision_stable_since_s is None:
                self._decision_stable_since_s = timestamp_s

            if not self._decision_emitted and (timestamp_s - self._decision_stable_since_s) >= self.debounce_s:
                self._decision_emitted = True
                return DialogWatchEvent(
                    kind="decision_ready",
                    timestamp_s=timestamp_s,
                    scene_kind=scene.kind,
                    content_box=content_box,
                    decision_boxes=boxes,
                    content_bgr=content,
                )

            return DialogWatchEvent(
                kind="none",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                content_box=content_box,
                decision_boxes=boxes,
            )

        # 2. Transition OUT of DECISION_OPTIONS (player clicked an option or HUD button!)
        if self._in_decision_options:
            was_ready = self._decision_emitted
            self._clear_decision_state()
            if scene.kind == SceneKind.LOG_SCREEN:
                # Opening LOG from options screen is NOT choosing a dialogue option
                return DialogWatchEvent(
                    kind="none",
                    timestamp_s=timestamp_s,
                    scene_kind=scene.kind,
                    content_box=content_box,
                )
            self._seed_post_decision_dialog(content, scene.kind, timestamp_s)
            return DialogWatchEvent(
                kind="decision_selected" if was_ready else "none",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                content_box=content_box,
                content_bgr=content,
            )

        # 3. Non-dialogue & non-subtitle scenes -> stop any active audio
        if scene.kind not in (SceneKind.NORMAL_DIALOG, SceneKind.CENTER_SUBTITLE):
            was_active = self._clear_dialog_state()
            return DialogWatchEvent(
                kind="changed" if was_active else "none",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                is_page_replacement=was_active,
                content_box=content_box,
            )

        # 4. Extract text foreground mask for NORMAL_DIALOG or CENTER_SUBTITLE (reuse classify_scene mask!)
        floating_boxes: list[tuple[int, int, int, int]] = []
        if scene.kind == SceneKind.NORMAL_DIALOG:
            body_bgr = crop_norm(content, NORMAL_BODY_ROI)
            name_bgr: np.ndarray | None = crop_norm(content, NORMAL_NAME_ROI)
            body_mask = build_body_white_mask(body_bgr)
            name_mask: np.ndarray | None = build_speaker_gray_mask(name_bgr)
            body_white_px = int((body_mask > 0).sum())
            min_px = self.min_body_white_px
        else:
            body_bgr = crop_norm(content, FLOATING_SUBTITLE_ROI)
            name_bgr = None
            if scene.floating_diff_mask is not None:
                body_mask = scene.floating_diff_mask
                floating_boxes = list(scene.floating_line_boxes)
                body_white_px = scene.center_subtitle_px
            else:
                body_mask, floating_boxes, body_white_px = extract_floating_subtitle_lines(
                    body_bgr,
                    content.shape[0],
                    content.shape[1],
                )
            name_mask = None
            min_px = self.min_center_subtitle_px

        if body_white_px < min_px:
            was_active = self._clear_dialog_state()
            return DialogWatchEvent(
                kind="changed" if was_active else "none",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                is_page_replacement=was_active,
                content_box=content_box,
            )

        prev_scene = self._active_scene_kind
        was_active = self._had_active_dialog
        self._had_active_dialog = True
        self._active_scene_kind = scene.kind

        # First active frame or switched directly between NORMAL_DIALOG <-> CENTER_SUBTITLE
        if (
            self._prev_body_mask is None
            or self._prev_body_mask.shape != body_mask.shape
            or prev_scene != scene.kind
        ):
            self._prev_body_mask = body_mask
            self._prev_name_mask = name_mask
            self._stable_since_s = timestamp_s
            self._emitted_for_current = False
            return DialogWatchEvent(
                kind="changed",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                is_page_replacement=(was_active and prev_scene != scene.kind),
                content_box=content_box,
            )

        prev_white = self._prev_body_mask > 0
        curr_white = body_mask > 0
        prev_white_px = int(prev_white.sum())

        if scene.kind == SceneKind.CENTER_SUBTITLE:
            # Boundary-tolerant morphological diff (5x5 hull): 1-2px cloud/scanline/glow jitter -> 0px,
            # while any newly typed character or line replacement adds 300-1200px outside the hull!
            prev_dil = cv2.dilate(self._prev_body_mask, self._kernel5) > 0
            curr_dil = cv2.dilate(body_mask, self._kernel5) > 0
            added_core_px = int((curr_white & ~prev_dil).sum())
            removed_px = int((prev_white & ~curr_dil).sum())
            body_changed_px = added_core_px + removed_px
            body_bin_diff = float(body_changed_px) / max(1, body_mask.size) * 255.0
            mutated = body_changed_px >= self.floating_core_px_thresh
            name_changed_px = 0
        else:
            body_xor = curr_white != prev_white
            body_changed_px = int(body_xor.sum())
            removed_px = int((prev_white & ~curr_white).sum())
            body_bin_diff = float(
                np.abs(body_mask.astype(np.float32) - self._prev_body_mask.astype(np.float32)).mean()
            )
            name_changed_px = 0
            if (
                name_mask is not None
                and self._prev_name_mask is not None
                and self._prev_name_mask.shape == name_mask.shape
            ):
                name_changed_px = int((name_mask != self._prev_name_mask).sum())
            mutated = (
                body_bin_diff > self.body_diff_thresh
                or body_changed_px >= self.body_px_thresh
                or name_changed_px >= self.name_px_thresh
            )

        self._prev_body_mask = body_mask
        self._prev_name_mask = name_mask

        if mutated:
            self._stable_since_s = timestamp_s
            self._emitted_for_current = False
            # Typewriter only appends white pixels; skipping/replacing a page wipes >= 35% of prior text pixels
            is_replacement = (prev_white_px >= 60) and (removed_px >= max(35, int(0.35 * prev_white_px)))
            return DialogWatchEvent(
                kind="changed",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                body_bin_diff=body_bin_diff,
                body_changed_px=body_changed_px,
                name_changed_px=name_changed_px,
                is_page_replacement=is_replacement,
                content_box=content_box,
            )

        if self._stable_since_s is None:
            self._stable_since_s = timestamp_s

        if not self._emitted_for_current and (timestamp_s - self._stable_since_s) >= self.debounce_s:
            self._emitted_for_current = True
            return DialogWatchEvent(
                kind="settled",
                timestamp_s=timestamp_s,
                scene_kind=scene.kind,
                body_bin_diff=body_bin_diff,
                body_changed_px=body_changed_px,
                name_changed_px=name_changed_px,
                content_box=content_box,
                floating_line_boxes=floating_boxes,
                content_bgr=content,
                body_bgr=body_bgr,
                body_mask=body_mask,
                name_bgr=name_bgr,
                name_mask=name_mask,
            )

        return DialogWatchEvent(
            kind="none",
            timestamp_s=timestamp_s,
            scene_kind=scene.kind,
            body_bin_diff=body_bin_diff,
            body_changed_px=body_changed_px,
            name_changed_px=name_changed_px,
            content_box=content_box,
        )
