"""Real-time companion playback engine connecting watcher -> OCR -> cursor matcher -> player (Spec §5)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import threading
import time
from typing import Callable

import numpy as np
from rapidfuzz import fuzz

from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.playback.cursor_matcher import CursorCacheMatcher
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.shared.logging_setup import get_logger
from arknights_voice.shared.models import (
    MatchResult,
    ReviewItem,
    SceneKind,
    SynthesisRequest,
)
from arknights_voice.shared.normalize import (
    compute_content_hash,
    normalize_speaker,
    normalize_text,
    render_text_for_tts,
)
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.tts_client.client import TtsHttpClient
from arknights_voice.vision.capture import (
    ScreenCapturer,
    get_cursor_pos_screen,
    map_screen_point_to_content_norm,
)
from arknights_voice.vision.dialog_watcher import DialogWatchEvent, NormalDialogWatcher
from arknights_voice.vision.ocr_engine import OcrBackend
from arknights_voice.vision.scene_classifier import build_decision_option_mask, crop_norm


_SPEAKABLE_RE = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7afA-Za-z0-9]")
_NON_STORY_UI_TERMS = (
    "终端",
    "基建",
    "档案",
    "干员",
    "首页",
    "公开招募",
    "干员寻访",
    "采购",
    "任务",
    "编队",
    "仓库",
)
logger = get_logger("companion")


def _has_speakable_text(text: str) -> bool:
    """Return True if text has at least one CJK or alphanumeric char (skips pure '……' / '？？？')."""
    return bool(text and _SPEAKABLE_RE.search(text))


def _speakable_char_count(text: str) -> int:
    return len(_SPEAKABLE_RE.findall(text or ""))


def _is_non_story_nav_ui(lines: list[str]) -> bool:
    joined = " ".join(lines)
    hits = sum(1 for term in _NON_STORY_UI_TERMS if term in joined)
    return hits >= 2


@dataclass(slots=True)
class CompanionTurnMetrics:
    event_kind: str
    stop_ms: float = 0.0
    ocr_ms: float = 0.0
    match_ms: float = 0.0
    play_start_ms: float = 0.0
    total_settled_to_play_ms: float = 0.0
    cache_hit: bool = False
    speaker: str = ""
    text: str = ""
    stage_id: str = ""
    discarded_stale: bool = False
    decision_options: list[str] = field(default_factory=list)
    queued_after_doctor: bool = False


class CompanionEngine:
    """Orchestrates real-time normal-dialogue companion voice playback.

    - Zero input hooks: purely driven by NormalDialogWatcher foreground-binarized diff.
    - Immediately calls player.stop() on any visual text mutation (<= 80ms).
    - Uses generation tokens to discard stale OCR / fallback TTS if user flips pages mid-flight.
    - On cache miss, falls back to high-priority live TTS synthesis (degrades cleanly if backend down).
    """

    def __init__(
        self,
        watcher: NormalDialogWatcher,
        ocr: OcrBackend,
        matcher: CursorCacheMatcher,
        cache_store: CacheStore,
        router: VoiceRouter,
        player: SingleChannelAudioPlayer,
        tts_client: TtsHttpClient | None = None,
        doctor_nickname: str = "",
        enable_live_fallback_tts: bool = True,
        fps: float = 25.0,
    ) -> None:
        self.watcher = watcher
        self.ocr = ocr
        self.matcher = matcher
        self.cache_store = cache_store
        self.router = router
        self.player = player
        self.tts_client = tts_client
        self.doctor_nickname = doctor_nickname
        self.enable_live_fallback_tts = enable_live_fallback_tts
        self.fps = max(5.0, fps)

        self._gen_lock = threading.Lock()
        self._generation = 0
        self._handoff_lock = threading.RLock()
        self._doctor_playing: bool = False
        self._doctor_gen: int = 0
        self._doctor_started_at_s: float = 0.0
        self._doctor_post_settled: bool = False
        self._queued_after_doctor: tuple[int, Path, bool] | None = None  # (gen, path, keep_as_doctor)
        self._pending_options: list[tuple[tuple[float, float, float, float], str]] = []
        self._last_hovered_option: tuple[int, float] | None = None
        self._single_option_already_spoken: bool = False
        self._last_floating_lines: list[str] = []
        self._last_logged_scene: SceneKind | None = None
        self.review_history: deque[ReviewItem] = deque(maxlen=200)

        self.on_review_item: Callable[[ReviewItem], None] | None = None
        self.on_stage_changed: Callable[[str | None], None] | None = None
        self.on_status: Callable[[str], None] | None = None

    def set_doctor_nickname(self, nickname: str) -> None:
        self.doctor_nickname = nickname or ""
        self.matcher.set_doctor_nickname(self.doctor_nickname)

    def set_manual_stage(self, stage_id: str | None) -> None:
        self.matcher.set_manual_stage(stage_id)
        if self.on_stage_changed:
            self.on_stage_changed(self.matcher.state.locked_stage_id)

    def _clear_doctor_handoff(self) -> None:
        with self._handoff_lock:
            self._doctor_playing = False
            self._doctor_gen = 0
            self._doctor_started_at_s = 0.0
            self._doctor_post_settled = False
            self._queued_after_doctor = None

    def _on_doctor_audio_finished(self, doc_gen: int) -> None:
        queued_item: tuple[int, Path, bool] | None = None
        with self._handoff_lock:
            if self._doctor_gen != doc_gen:
                return
            self._doctor_playing = False
            if self._queued_after_doctor is not None:
                q_gen, q_path, keep_as_doctor = self._queued_after_doctor
                self._queued_after_doctor = None
                if self._is_current_generation(q_gen) and q_path.is_file():
                    queued_item = (q_gen, q_path, keep_as_doctor)
                    if keep_as_doctor:
                        self._doctor_playing = True
                        self._doctor_gen = q_gen
                        self._doctor_started_at_s = time.perf_counter()
                        self._doctor_post_settled = False
        if queued_item is not None:
            q_gen, q_path, keep_as_doctor = queued_item
            logger.info(
                "博士语音播报完毕 -> 自动无缝接播排队下句: %s (chain_doctor=%s)",
                q_path.name,
                keep_as_doctor,
            )
            if keep_as_doctor:
                self.player.play_file(
                    q_path,
                    on_finished=lambda g=q_gen: self._on_doctor_audio_finished(g),
                )
            else:
                self.player.play_file(q_path)

    def _play_or_queue_after_doctor(
        self,
        abs_path: Path,
        gen: int,
        t_settled: float,
        metrics: CompanionTurnMetrics,
        keep_as_doctor: bool = False,
    ) -> None:
        with self._handoff_lock:
            if not self._is_current_generation(gen):
                metrics.discarded_stale = True
                return
            if self._doctor_playing:
                self._doctor_post_settled = not keep_as_doctor
                self._queued_after_doctor = (gen, abs_path, keep_as_doctor)
                metrics.queued_after_doctor = True
                metrics.total_settled_to_play_ms = (time.perf_counter() - t_settled) * 1000.0
                logger.info(
                    "博士仍在播报，下句已排队等待衔接: speaker=%s text=%r file=%s",
                    metrics.speaker or "旁白",
                    metrics.text,
                    abs_path.name,
                )
                return
        t_p0 = time.perf_counter()
        self.player.play_file(abs_path)
        metrics.play_start_ms = (time.perf_counter() - t_p0) * 1000.0
        metrics.total_settled_to_play_ms = (time.perf_counter() - t_settled) * 1000.0

    @staticmethod
    def _match_option_index(
        cursor_norm: tuple[float, float] | None,
        boxes: list[tuple[float, float, float, float]],
    ) -> int | None:
        if cursor_norm is None or not boxes:
            return None
        cx, cy = cursor_norm
        pad_x, pad_y = 0.015, 0.012
        best_idx: int | None = None
        best_dist = 999.0
        for idx, (x1, y1, x2, y2) in enumerate(boxes):
            if (x1 - pad_x) <= cx <= (x2 + pad_x) and (y1 - pad_y) <= cy <= (y2 + pad_y):
                dist = abs(cy - (y1 + y2) * 0.5)
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx
        return best_idx

    def _resolve_chosen_option(
        self,
        cursor_norm: tuple[float, float] | None,
        timestamp_s: float,
    ) -> str:
        if not self._pending_options:
            return ""
        # Clicking the top Story HUD (跳过 / 自动 / LOG / ⚙ / 👁) is NOT picking a dialogue option
        if cursor_norm is not None and cursor_norm[1] <= 0.14:
            return ""
        boxes = [b for b, _ in self._pending_options]
        idx = self._match_option_index(cursor_norm, boxes)
        if idx is not None:
            return self._pending_options[idx][1]
        if self._last_hovered_option is not None:
            h_idx, h_ts = self._last_hovered_option
            if 0 <= h_idx < len(self._pending_options) and (timestamp_s - h_ts) <= 0.6:
                return self._pending_options[h_idx][1]
        if len(self._pending_options) == 1:
            return self._pending_options[0][1]
        return ""

    def replay_item(self, item: ReviewItem) -> bool:
        """One-click replay from floating review drawer without touching the game."""
        if not item.audio_path:
            return False
        abs_path = self.cache_store.resolve_audio_path(item.audio_path)
        if not abs_path.is_file():
            return False
        self._clear_doctor_handoff()
        self.player.play_file(abs_path)
        return True

    def _bump_generation(self) -> int:
        with self._gen_lock:
            self._generation += 1
            return self._generation

    def _is_current_generation(self, gen: int) -> bool:
        with self._gen_lock:
            return self._generation == gen

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_s: float,
        cursor_norm: tuple[float, float] | None = None,
        screen_cursor_xy: tuple[int, int] | None = None,
        window_region: dict[str, int] | None = None,
    ) -> CompanionTurnMetrics:
        """Process one captured frame synchronously (ideal for deterministic testing and worker loop)."""
        ev: DialogWatchEvent = self.watcher.update(frame_bgr, timestamp_s=timestamp_s)

        prev_scene = self._last_logged_scene
        if ev.scene_kind != prev_scene:
            prev_name = prev_scene.value if prev_scene is not None else "init"
            logger.debug(
                "场景切换: %s -> %s (ev=%s, boxes=%d)",
                prev_name,
                ev.scene_kind.value,
                ev.kind,
                len(ev.decision_boxes),
            )
            self._last_logged_scene = ev.scene_kind

        if ev.scene_kind != SceneKind.CENTER_SUBTITLE and self._last_floating_lines:
            self._last_floating_lines.clear()

        if cursor_norm is None and screen_cursor_xy is not None and window_region is not None:
            cursor_norm = map_screen_point_to_content_norm(screen_cursor_xy, window_region, ev.content_box)

        # Passively remember which option box the cursor is hovering over while choices are displayed
        if (
            ev.kind != "decision_selected"
            and ev.scene_kind == SceneKind.DECISION_OPTIONS
            and ev.decision_boxes
            and cursor_norm is not None
        ):
            hovered = self._match_option_index(cursor_norm, ev.decision_boxes)
            if hovered is not None:
                self._last_hovered_option = (hovered, timestamp_s)

        if ev.kind == "decision_ready":
            return self._handle_decision_ready(ev, cursor_norm, timestamp_s)

        if ev.kind == "decision_selected":
            already_spoken = self._single_option_already_spoken
            self._single_option_already_spoken = False
            if already_spoken:
                self._pending_options.clear()
                self._last_hovered_option = None
                if cursor_norm is not None and cursor_norm[1] <= 0.14:
                    logger.info("单选项播报期间点击顶部 HUD (%s) -> 立即打断博士播报", cursor_norm)
                    self._clear_doctor_handoff()
                    self._bump_generation()
                    stop_ms = self.player.stop()
                    return CompanionTurnMetrics(event_kind="changed", stop_ms=stop_ms)
                logger.debug("单选项已自动朗读过，点击消失不再重复播报 (next_scene=%s)", ev.scene_kind.value)
                return CompanionTurnMetrics(event_kind="none")

            chosen_text = self._resolve_chosen_option(cursor_norm, timestamp_s)
            logger.info(
                "博士选项已点选: cursor=%s hovered=%s -> chosen=%r (next_scene=%s)",
                tuple(round(v, 3) for v in cursor_norm) if cursor_norm else None,
                self._last_hovered_option[0] if self._last_hovered_option else None,
                chosen_text,
                ev.scene_kind.value,
            )
            self._pending_options.clear()
            self._last_hovered_option = None
            if chosen_text:
                return self._handle_doctor_option(chosen_text, ev.content_bgr)
            return CompanionTurnMetrics(event_kind="none")

        if ev.kind == "changed":
            # Floating subtitles sit over animated clouds/scanlines/glowing cards: do NOT stop active
            # narration on minor intra-subtitle jitter; wait until subtitle leaves screen or new text settles!
            if (
                ev.scene_kind == SceneKind.CENTER_SUBTITLE
                and prev_scene == SceneKind.CENTER_SUBTITLE
                and not ev.is_page_replacement
            ):
                return CompanionTurnMetrics(event_kind="none")
            with self._handoff_lock:
                if self._doctor_playing:
                    in_fade_grace = (time.perf_counter() - self._doctor_started_at_s) < 0.65
                    should_interrupt = (
                        ev.scene_kind == SceneKind.LOG_SCREEN
                        or self._doctor_post_settled
                        or (ev.is_page_replacement and not in_fade_grace)
                    )
                    if not should_interrupt:
                        # Automatic 1st NPC reply fading/typing in after clicking option: let Doctor finish!
                        return CompanionTurnMetrics(event_kind="none")
                    logger.info(
                        "博士播报期间发生二次手动翻页/跳帧 (scene=%s post_settled=%s replacement=%s) -> 立即打断",
                        ev.scene_kind.value,
                        self._doctor_post_settled,
                        ev.is_page_replacement,
                    )
                    self._clear_doctor_handoff()
            self._bump_generation()
            stop_ms = self.player.stop()
            if stop_ms > 0.0:
                logger.debug("视觉文本变化触发 stop() (scene=%s, stop=%.1fms)", ev.scene_kind.value, stop_ms)
            return CompanionTurnMetrics(event_kind="changed", stop_ms=stop_ms)

        if ev.kind != "settled" or ev.body_bgr is None or ev.body_mask is None:
            return CompanionTurnMetrics(event_kind="none")

        gen = self._bump_generation()
        return self._handle_settled(ev, gen)

    def _handle_decision_ready(
        self,
        ev: DialogWatchEvent,
        cursor_norm: tuple[float, float] | None,
        timestamp_s: float,
    ) -> CompanionTurnMetrics:
        t0 = time.perf_counter()
        self._pending_options.clear()
        self._last_hovered_option = None
        self._single_option_already_spoken = False
        if ev.content_bgr is not None and ev.decision_boxes:
            h_full, w_full = ev.content_bgr.shape[:2]
            for box in ev.decision_boxes:
                inner_roi = (
                    min(0.99, box[0] + 0.020),
                    min(0.99, box[1] + 0.015),
                    max(0.01, box[2] - 0.020),
                    max(0.01, box[3] - 0.015),
                )
                opt_bgr = crop_norm(ev.content_bgr, inner_roi)
                opt_mask = build_decision_option_mask(opt_bgr, h_full, w_full)
                text, _ = self.ocr.recognize_region_from_mask(opt_bgr, opt_mask)
                # Always keep 1-to-1 box index alignment even if an option is silent ('……')
                clean_text = text if _has_speakable_text(text) else ""
                self._pending_options.append((box, clean_text))

        ocr_ms = (time.perf_counter() - t0) * 1000.0
        opt_texts = [t for _, t in self._pending_options]
        logger.info("检测到博士选项 (%d 项, ocr=%.1fms): %s", len(opt_texts), ocr_ms, opt_texts)

        # Single-option shortcut: speak immediately without waiting for the player to click!
        if len(self._pending_options) == 1:
            self._single_option_already_spoken = True
            single_text = self._pending_options[0][1]
            if single_text:
                if self.on_status is not None:
                    self.on_status("检测到博士单选项 · 立即播报")
                doc_m = self._handle_doctor_option(
                    single_text,
                    ev.content_bgr,
                    queue_if_doctor_playing=True,
                )
                return CompanionTurnMetrics(
                    event_kind="decision_ready",
                    ocr_ms=ocr_ms,
                    play_start_ms=doc_m.play_start_ms,
                    total_settled_to_play_ms=ocr_ms + doc_m.total_settled_to_play_ms,
                    cache_hit=doc_m.cache_hit,
                    speaker="博士",
                    text=single_text,
                    stage_id=doc_m.stage_id,
                    decision_options=opt_texts,
                    queued_after_doctor=doc_m.queued_after_doctor,
                )
            logger.info("单选项为沉默标点，保持静音")
            return CompanionTurnMetrics(
                event_kind="decision_ready",
                ocr_ms=ocr_ms,
                decision_options=opt_texts,
            )

        if cursor_norm is not None and self._pending_options:
            hovered = self._match_option_index(cursor_norm, [b for b, _ in self._pending_options])
            if hovered is not None:
                self._last_hovered_option = (hovered, timestamp_s)

        if self._pending_options and self.on_status is not None:
            self.on_status(f"检测到博士选项（{len(self._pending_options)} 项）· 点选后自动配音")

        return CompanionTurnMetrics(
            event_kind="decision_ready",
            ocr_ms=ocr_ms,
            decision_options=opt_texts,
        )

    def _handle_doctor_option(
        self,
        chosen_text: str,
        frame_bgr: np.ndarray | None,
        queue_if_doctor_playing: bool = False,
    ) -> CompanionTurnMetrics:
        t0 = time.perf_counter()
        stage_id = self.matcher.state.locked_stage_id or ""
        metrics = CompanionTurnMetrics(
            event_kind="decision_selected",
            speaker="博士",
            text=chosen_text,
            stage_id=stage_id,
        )
        doc_gen = self._bump_generation()
        if not queue_if_doctor_playing:
            self._clear_doctor_handoff()

        decision = self.router.route(
            display_name="博士",
            sprite_id="",
            scene_kind=SceneKind.NORMAL_DIALOG,
            frame_bgr=frame_bgr,
        )
        text_norm = normalize_text(chosen_text, doctor_nickname=self.doctor_nickname)
        tts_text = render_text_for_tts(chosen_text, doctor_nickname=self.doctor_nickname)
        content_hash = compute_content_hash(
            text=tts_text,
            base_voice_id=decision.voice_params.base_voice_id,
            pitch_offset=decision.voice_params.pitch_offset,
            speed_ratio=decision.voice_params.speed_ratio,
            ref_audio_path=decision.voice_params.ref_audio_path,
        )
        line_uuid = "live_" + hashlib.sha256(f"博士|{text_norm}".encode("utf-8")).hexdigest()[:20]

        audio_rel_path = ""
        abs_path: Path | None = None

        cached = self.cache_store.is_valid_cached(line_uuid, content_hash)
        if cached is not None:
            cand = self.cache_store.resolve_audio_path(cached.audio_path)
            if cand.is_file():
                abs_path = cand
                audio_rel_path = cached.audio_path
                metrics.cache_hit = True

        if abs_path is None and self.enable_live_fallback_tts and self.tts_client is not None:
            req = SynthesisRequest(
                task_id=f"live_{line_uuid}",
                text=tts_text,
                speaker_meta=decision.speaker_meta,
                voice_params=decision.voice_params,
                output_format="ogg",
            )
            try:
                res = self.tts_client.synthesize(req, priority=True)
                saved = self.cache_store.save_synthesized_audio(
                    line_uuid=line_uuid,
                    stage_id=stage_id or "live_fallback",
                    chapter_id="live_fallback",
                    line_index=0,
                    speaker_norm="博士",
                    text_norm=text_norm,
                    content_hash=content_hash,
                    audio_bytes=res.audio_bytes,
                )
                audio_rel_path = saved.audio_path
                abs_path = self.cache_store.resolve_audio_path(saved.audio_path)
            except Exception as exc:
                logger.error("博士选项语音合成失败: text=%r err=%s", chosen_text, exc)
                if self.on_status is not None:
                    self.on_status(f"博士选项语音合成失败（已降级静音）: {exc}")

        if abs_path is not None and abs_path.is_file() and self._is_current_generation(doc_gen):
            should_queue = False
            with self._handoff_lock:
                if queue_if_doctor_playing and self._doctor_playing:
                    should_queue = True
            if should_queue:
                self._play_or_queue_after_doctor(
                    abs_path,
                    doc_gen,
                    t0,
                    metrics,
                    keep_as_doctor=True,
                )
            else:
                with self._handoff_lock:
                    self._doctor_playing = True
                    self._doctor_gen = doc_gen
                    self._doctor_started_at_s = time.perf_counter()
                    self._doctor_post_settled = False
                    self._queued_after_doctor = None
                t_p0 = time.perf_counter()
                self.player.play_file(
                    abs_path,
                    on_finished=lambda g=doc_gen: self._on_doctor_audio_finished(g),
                )
                metrics.play_start_ms = (time.perf_counter() - t_p0) * 1000.0
                metrics.total_settled_to_play_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "播报博士选项: voice=%s cache_hit=%s queued=%s total=%.1fms text=%r",
                decision.voice_params.base_voice_id,
                metrics.cache_hit,
                metrics.queued_after_doctor,
                metrics.total_settled_to_play_ms,
                chosen_text,
            )

        review = ReviewItem(
            line_uuid=line_uuid,
            stage_id=stage_id,
            speaker="博士",
            text=chosen_text,
            audio_path=audio_rel_path,
            timestamp=time.time(),
        )
        self.review_history.append(review)
        if self.on_review_item is not None:
            self.on_review_item(review)
        return metrics

    def _ocr_floating_subtitle_delta(self, ev: DialogWatchEvent) -> str:
        """OCR floating subtitle lines top-to-bottom and return ONLY newly appeared lines.

        Handles progressive multi-line [Sticker] blocks (where Line 1 stays while Lines 2, 3 append)
        without re-speaking already voiced lines, and skips pure punctuation ('？？？', '……').
        """
        assert ev.body_bgr is not None and ev.body_mask is not None
        rh, rw = ev.body_bgr.shape[:2]
        recognized_lines: list[str] = []
        any_crop_output = False

        if ev.floating_line_boxes:
            pad = 6
            for x1, y1, x2, y2 in ev.floating_line_boxes:
                crop = ev.body_bgr[max(0, y1 - pad) : min(rh, y2 + pad), max(0, x1 - pad) : min(rw, x2 + pad)]
                txt, conf = self.ocr.recognize_crop(crop)
                if txt:
                    any_crop_output = True
                    # Require >= 2 speakable chars to prevent stray '1'/'X' building/UI artifacts
                    if conf >= 0.85 and _speakable_char_count(txt) >= 2:
                        recognized_lines.append(txt)

        # Fallback for custom/stub OCR backends that only implement recognize_region_from_mask
        if not any_crop_output:
            txt, conf = self.ocr.recognize_region_from_mask(ev.body_bgr, ev.body_mask)
            if txt and conf >= 0.85 and _speakable_char_count(txt) >= 2:
                recognized_lines.append(txt)

        if not recognized_lines:
            return ""

        # Reject non-story Arknights quick-navigation drawer (终端/基建/档案/干员/首页/公开招募...)
        if _is_non_story_nav_ui(recognized_lines):
            logger.debug("拦截非剧情导航菜单界面文字: %s", recognized_lines)
            return ""

        prev_norms = list(self._last_floating_lines)
        curr_norms: list[str] = []
        new_lines: list[str] = []
        for line in recognized_lines:
            ln = normalize_text(line, doctor_nickname=self.doctor_nickname)
            curr_norms.append(ln)
            already_spoken = any(
                ln == prev or fuzz.ratio(ln, prev) >= 85.0
                for prev in prev_norms
            )
            if not already_spoken:
                new_lines.append(line)

        self._last_floating_lines = curr_norms
        delta = "".join(new_lines)
        logger.debug(
            "悬浮字幕 OCR: 识别=%s -> 增量=%r",
            recognized_lines,
            delta,
        )
        return delta

    def _handle_settled(self, ev: DialogWatchEvent, gen: int) -> CompanionTurnMetrics:
        t_settled = time.perf_counter()
        metrics = CompanionTurnMetrics(event_kind="settled")

        # 1. OCR body first; for CENTER_SUBTITLE use per-line delta OCR and neutral narration (speaker="")
        t_ocr0 = time.perf_counter()
        is_center_subtitle = ev.scene_kind == SceneKind.CENTER_SUBTITLE
        body_conf = 1.0
        if is_center_subtitle:
            body_text = self._ocr_floating_subtitle_delta(ev)
        else:
            body_text, body_conf = self.ocr.recognize_region_from_mask(ev.body_bgr, ev.body_mask)
        speaker_text = ""
        if not body_text:
            metrics.ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0
            return metrics

        prev_stage = self.matcher.state.locked_stage_id
        match_res: MatchResult | None = None

        if is_center_subtitle:
            t_m0 = time.perf_counter()
            match_res = self.matcher.match(speaker="", text=body_text)
            metrics.match_ms = (time.perf_counter() - t_m0) * 1000.0
            speaker_text = ""
        else:
            # Recognize speaker name if stage is unlocked or name mask has clear text
            need_speaker = (
                ev.name_bgr is not None
                and ev.name_mask is not None
                and int((ev.name_mask > 0).sum()) >= 35
            )
            # Fast path: when locked, try matching with empty speaker first; only OCR speaker on miss/fallback
            if prev_stage is not None:
                t_m0 = time.perf_counter()
                match_res = self.matcher.match(speaker="", text=body_text)
                metrics.match_ms = (time.perf_counter() - t_m0) * 1000.0
                if match_res is not None:
                    speaker_text = match_res.record.speaker_norm
            if match_res is None:
                if need_speaker and ev.name_bgr is not None and ev.name_mask is not None:
                    speaker_text, _ = self.ocr.recognize_region_from_mask(ev.name_bgr, ev.name_mask)
                t_m0 = time.perf_counter()
                match_res = self.matcher.match(speaker=speaker_text, text=body_text)
                metrics.match_ms += (time.perf_counter() - t_m0) * 1000.0

        metrics.ocr_ms = (time.perf_counter() - t_ocr0) * 1000.0 - metrics.match_ms
        metrics.speaker = "" if is_center_subtitle else normalize_speaker(speaker_text)
        metrics.text = body_text

        # Reject stray 1-char visual artifacts (e.g. 'X', 'M', '一') when no speaker & no Track-1 cache hit
        if (
            not is_center_subtitle
            and match_res is None
            and not metrics.speaker
            and (
                not _has_speakable_text(body_text)
                or (_speakable_char_count(body_text) <= 1 and (body_text.isascii() or body_conf < 0.95))
            )
        ):
            logger.debug("过滤无说话人单字符视觉噪声: text=%r conf=%.3f", body_text, body_conf)
            return metrics

        # Stale guard: discard if user already flipped page during OCR
        if not self._is_current_generation(gen):
            metrics.discarded_stale = True
            return metrics

        new_stage = self.matcher.state.locked_stage_id
        if new_stage != prev_stage and self.on_stage_changed is not None:
            self.on_stage_changed(new_stage)
        metrics.stage_id = new_stage or ""

        # 2. Cache hit -> play directly (or queue seamlessly behind active Doctor option voice!)
        audio_rel_path = ""
        line_uuid = ""
        if match_res is not None:
            rec = match_res.record
            abs_path = self.cache_store.resolve_audio_path(rec.audio_path)
            if abs_path.is_file() and abs_path.stat().st_size >= 64:
                metrics.cache_hit = True
                audio_rel_path = rec.audio_path
                line_uuid = rec.line_uuid
                self._play_or_queue_after_doctor(abs_path, gen, t_settled, metrics)
                logger.info(
                    "缓存命中 [%s] stage=%s speaker=%s ocr=%.1fms total=%.1fms queued=%s text=%r",
                    ev.scene_kind.value,
                    metrics.stage_id or "-",
                    metrics.speaker or "旁白",
                    metrics.ocr_ms,
                    metrics.total_settled_to_play_ms,
                    metrics.queued_after_doctor,
                    body_text,
                )

        # 3. Cache miss -> optional high-priority live TTS synthesis fallback
        if not metrics.cache_hit and self.enable_live_fallback_tts and self.tts_client is not None:
            audio_rel_path, line_uuid = self._live_fallback_synthesize(
                speaker=metrics.speaker,
                text=body_text,
                stage_id=metrics.stage_id or "live_fallback",
                gen=gen,
                t_settled=t_settled,
                metrics=metrics,
                frame_bgr=ev.content_bgr,
                scene_kind=ev.scene_kind,
            )

        # Mark post-decision line as settled even if muted/no-audio so a subsequent click still interrupts Doctor
        if not audio_rel_path:
            with self._handoff_lock:
                if self._doctor_playing:
                    self._doctor_post_settled = True

        # 4. Append to floating review drawer history
        review = ReviewItem(
            line_uuid=line_uuid or f"live_{int(time.time() * 1000)}",
            stage_id=metrics.stage_id,
            speaker=metrics.speaker or "旁白",
            text=body_text,
            audio_path=audio_rel_path,
            timestamp=time.time(),
        )
        self.review_history.append(review)
        if self.on_review_item is not None:
            self.on_review_item(review)

        return metrics

    def _live_fallback_synthesize(
        self,
        speaker: str,
        text: str,
        stage_id: str,
        gen: int,
        t_settled: float,
        metrics: CompanionTurnMetrics,
        frame_bgr: np.ndarray | None = None,
        scene_kind: SceneKind = SceneKind.NORMAL_DIALOG,
    ) -> tuple[str, str]:
        decision = self.router.route(
            display_name=speaker,
            sprite_id="",
            scene_kind=scene_kind,
            frame_bgr=frame_bgr,
            allow_blocking_vlm=False,
            on_async_voice_refined=self.cache_store.invalidate_speaker_lines,
        )
        text_norm = normalize_text(text, doctor_nickname=self.doctor_nickname)
        tts_text = render_text_for_tts(text, doctor_nickname=self.doctor_nickname)
        content_hash = compute_content_hash(
            text=tts_text,
            base_voice_id=decision.voice_params.base_voice_id,
            pitch_offset=decision.voice_params.pitch_offset,
            speed_ratio=decision.voice_params.speed_ratio,
            ref_audio_path=decision.voice_params.ref_audio_path,
        )
        line_uuid = "live_" + hashlib.sha256(f"{speaker}|{text_norm}".encode("utf-8")).hexdigest()[:20]

        # Check if already synthesized in a previous live turn
        cached = self.cache_store.is_valid_cached(line_uuid, content_hash)
        if cached is not None:
            if not self._is_current_generation(gen):
                metrics.discarded_stale = True
                return cached.audio_path, cached.line_uuid
            metrics.cache_hit = True
            self._play_or_queue_after_doctor(
                self.cache_store.resolve_audio_path(cached.audio_path),
                gen,
                t_settled,
                metrics,
            )
            return cached.audio_path, cached.line_uuid

        req = SynthesisRequest(
            task_id=f"live_{line_uuid}",
            text=tts_text,
            speaker_meta=decision.speaker_meta,
            voice_params=decision.voice_params,
            output_format="ogg",
        )
        try:
            t_tts0 = time.perf_counter()
            res = self.tts_client.synthesize(req, priority=True)
            tts_ms = (time.perf_counter() - t_tts0) * 1000.0
            saved = self.cache_store.save_synthesized_audio(
                line_uuid=line_uuid,
                stage_id=stage_id,
                chapter_id="live_fallback",
                line_index=0,
                speaker_norm=speaker,
                text_norm=text_norm,
                content_hash=content_hash,
                audio_bytes=res.audio_bytes,
            )
            if not self._is_current_generation(gen):
                metrics.discarded_stale = True
                logger.debug("实时合成完成但画面已翻页，丢弃过期音频: speaker=%s text=%r", speaker or "旁白", text)
                return saved.audio_path, saved.line_uuid
            self._play_or_queue_after_doctor(
                self.cache_store.resolve_audio_path(saved.audio_path),
                gen,
                t_settled,
                metrics,
            )
            logger.info(
                "实时兜底播放 [%s] speaker=%s voice=%s(tier=%s) ocr=%.1fms tts=%.1fms total=%.1fms queued=%s text=%r",
                scene_kind.value,
                speaker or "旁白",
                decision.voice_params.base_voice_id,
                decision.tier,
                metrics.ocr_ms,
                tts_ms,
                metrics.total_settled_to_play_ms,
                metrics.queued_after_doctor,
                text,
            )
            return saved.audio_path, saved.line_uuid
        except Exception as exc:
            # Fault isolation: degrade gracefully to text-only review item
            logger.error(
                "实时兜底合成失败 [%s] speaker=%s voice=%s text=%r err=%s",
                scene_kind.value,
                speaker or "旁白",
                decision.voice_params.base_voice_id,
                text,
                exc,
            )
            if self.on_status is not None:
                self.on_status(f"实时兜底合成失败（已降级静音）: {exc}")
            return "", line_uuid

    def handle_game_unavailable(self) -> float:
        """Immediately stop audio and cancel in-flight OCR/TTS when game exits or loses focus."""
        self._clear_doctor_handoff()
        self._pending_options.clear()
        self._last_hovered_option = None
        self._single_option_already_spoken = False
        self._last_floating_lines.clear()
        self._last_logged_scene = None
        self._bump_generation()
        self.watcher.reset()
        return self.player.stop()

    def run_live(self, capturer: ScreenCapturer, stop_event: threading.Event) -> None:
        logger.info("实时伴随线程启动 (fps=%.1f)", self.fps)
        if hasattr(self.ocr, "warmup"):
            if self.on_status is not None:
                self.on_status("正在预热 OCR 引擎（自动匹配显卡）…")
            try:
                dev = self.ocr.warmup()
                logger.info("OCR 预热完成: active_device=%s", dev)
                if self.on_status is not None:
                    self.on_status(f"OCR 就绪 ({dev}) · 等待《明日方舟》剧情界面…")
            except Exception as exc:
                logger.exception("OCR 预热异常: %s", exc)

        interval = 1.0 / self.fps
        t0 = time.perf_counter()
        was_game_active = True
        while not stop_event.is_set():
            loop_start = time.perf_counter()
            region: dict[str, int] | None = None
            if hasattr(capturer, "grab_with_region"):
                pair = capturer.grab_with_region()
                frame = pair[0] if pair is not None else None
                region = pair[1] if pair is not None else None
            else:
                frame = capturer.grab()
            if frame is None:
                if was_game_active:
                    was_game_active = False
                    logger.info("未检测到《明日方舟》前台窗口，暂停伴随配音并停止播放")
                    self.handle_game_unavailable()
                    if self.on_status is not None:
                        self.on_status("未检测到《明日方舟》前台窗口，已暂停配音")
                stop_event.wait(timeout=0.25)
                continue

            if not was_game_active:
                was_game_active = True
                logger.info(
                    "已重新锁定《明日方舟》前台窗口: region=%s frame=%sx%s",
                    region,
                    frame.shape[1],
                    frame.shape[0],
                )
                if self.on_status is not None:
                    self.on_status("已锁定《明日方舟》窗口 · 仅在剧情界面触发配音")

            self.process_frame(
                frame,
                timestamp_s=loop_start - t0,
                screen_cursor_xy=get_cursor_pos_screen(),
                window_region=region,
            )
            sleep_s = interval - (time.perf_counter() - loop_start)
            if sleep_s > 0:
                stop_event.wait(timeout=sleep_s)
        self._clear_doctor_handoff()
        self.player.stop()
        logger.info("实时伴随线程已停止")
