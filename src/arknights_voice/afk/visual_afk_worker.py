"""Track 2: Log visual AFK worker ingesting scraped Log rows into SQLite cache (Spec §7.2)."""
from __future__ import annotations

from dataclasses import dataclass, replace
import queue
import threading
import time
from typing import Callable

from arknights_voice.routing.router import VoiceRouter
from arknights_voice.shared.logging_setup import get_logger
from arknights_voice.shared.models import CacheStatus, SceneKind, SynthesisRequest
from arknights_voice.shared.normalize import compute_content_hash, normalize_text, render_text_for_tts
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.tts_client.client import TtsHttpClient
from arknights_voice.vision.capture import ScreenCapturer
from arknights_voice.vision.log_scraper import LogFrameResult, LogVisualScraper, ScrapedLogLine

logger = get_logger("visual_afk")


@dataclass(slots=True)
class VisualAfkStats:
    captured_lines: int = 0
    synthesized: int = 0
    skipped: int = 0
    failed: int = 0
    queued: int = 0
    last_state: str = "not_log"
    last_message: str = ""


class VisualAfkWorker:
    """Drives Track 2 Log visual scraping and caches each unique row under log_fallback routing."""

    def __init__(
        self,
        scraper: LogVisualScraper,
        router: VoiceRouter,
        cache_store: CacheStore,
        tts_client: TtsHttpClient,
        stage_id: str = "log_capture",
        chapter_id: str = "log_visual",
        doctor_nickname: str = "",
        fps: float = 15.0,
    ) -> None:
        self.scraper = scraper
        self.router = router
        self.cache_store = cache_store
        self.tts_client = tts_client
        self.stage_id = stage_id
        self.chapter_id = chapter_id
        self.doctor_nickname = doctor_nickname
        self.fps = max(1.0, fps)
        next_idx_fn = getattr(cache_store, "get_next_line_index", None)
        self._line_counter = int(next_idx_fn(self.stage_id)) if callable(next_idx_fn) else 0

    def _synthesize_line(
        self,
        line: ScrapedLogLine,
        stats: VisualAfkStats,
        lock: threading.Lock | None = None,
        count_capture: bool = True,
        decrement_queued: bool = False,
    ) -> VisualAfkStats:
        if count_capture:
            if lock is not None:
                with lock:
                    stats.captured_lines += 1
            else:
                stats.captured_lines += 1

        decision = self.router.route(
            display_name=line.speaker,
            sprite_id="",  # Log view has dimmed sprites -> "" placeholder (source="log_fallback")
            scene_kind=SceneKind.LOG_SCREEN,
        )
        text_norm = normalize_text(line.text, doctor_nickname=self.doctor_nickname)
        tts_text = render_text_for_tts(line.text, doctor_nickname=self.doctor_nickname)
        content_hash = compute_content_hash(
            text=tts_text,
            base_voice_id=decision.voice_params.base_voice_id,
            pitch_offset=decision.voice_params.pitch_offset,
            speed_ratio=decision.voice_params.speed_ratio,
            ref_audio_path=decision.voice_params.ref_audio_path,
        )
        line_uuid = f"log_{line.dedup_hash}"

        if self.cache_store.is_valid_cached(line_uuid, content_hash) is not None or self.cache_store.has_valid_cached_text(
            line.speaker, text_norm
        ):
            msg = f"[Log跳过] {line.speaker or '旁白'}: {line.text[:24]}"
            logger.info("Log 跳过已缓存: speaker=%s text=%r", line.speaker or "旁白", line.text)
            if lock is not None:
                with lock:
                    stats.skipped += 1
                    if decrement_queued and stats.queued > 0:
                        stats.queued -= 1
                    snap = replace(stats, last_message=msg)
                return snap
            stats.skipped += 1
            if decrement_queued and stats.queued > 0:
                stats.queued -= 1
            stats.last_message = msg
            return stats

        idx = self._line_counter
        self._line_counter += 1
        req = SynthesisRequest(
            task_id=f"vis_{line_uuid}",
            text=tts_text,
            speaker_meta=decision.speaker_meta,
            voice_params=decision.voice_params,
            output_format="ogg",
        )
        try:
            res = self.tts_client.synthesize(req, priority=False)
            self.cache_store.save_synthesized_audio(
                line_uuid=line_uuid,
                stage_id=self.stage_id,
                chapter_id=self.chapter_id,
                line_index=idx,
                speaker_norm=line.speaker,
                text_norm=text_norm,
                content_hash=content_hash,
                audio_bytes=res.audio_bytes,
            )
            msg = f"[Log缓存] {line.speaker or '旁白'}: {line.text[:24]}"
            logger.info(
                "Log 缓存成功: speaker=%s voice=%s text=%r",
                line.speaker or "旁白",
                decision.voice_params.base_voice_id,
                line.text,
            )
            if lock is not None:
                with lock:
                    stats.synthesized += 1
                    if decrement_queued and stats.queued > 0:
                        stats.queued -= 1
                    snap = replace(stats, last_message=msg)
                return snap
            stats.synthesized += 1
            if decrement_queued and stats.queued > 0:
                stats.queued -= 1
            stats.last_message = msg
            return stats
        except Exception as exc:
            self.cache_store.mark_status(
                line_uuid=line_uuid,
                stage_id=self.stage_id,
                chapter_id=self.chapter_id,
                line_index=idx,
                speaker_norm=line.speaker,
                text_norm=text_norm,
                content_hash=content_hash,
                status=CacheStatus.FAILED,
            )
            msg = f"[Log失败] {line.speaker or '旁白'}: {exc}"
            logger.warning("Log 缓存失败: speaker=%s text=%r err=%s", line.speaker or "旁白", line.text, exc)
            if lock is not None:
                with lock:
                    stats.failed += 1
                    if decrement_queued and stats.queued > 0:
                        stats.queued -= 1
                    snap = replace(stats, last_message=msg)
                return snap
            stats.failed += 1
            if decrement_queued and stats.queued > 0:
                stats.queued -= 1
            stats.last_message = msg
            return stats

    def ingest_line(self, line: ScrapedLogLine, stats: VisualAfkStats) -> None:
        self._synthesize_line(line, stats, lock=None, count_capture=True, decrement_queued=False)

    def process_frame(
        self,
        frame_bgr,
        timestamp_s: float,
        stats: VisualAfkStats,
        on_update: Callable[[VisualAfkStats], None] | None = None,
    ) -> LogFrameResult:
        prev_state = stats.last_state
        result = self.scraper.process_frame(frame_bgr, timestamp_s=timestamp_s, run_ocr=True)
        stats.last_state = result.state
        if result.new_lines:
            for line in result.new_lines:
                stats.last_message = ""
                self.ingest_line(line, stats)
                if on_update is not None:
                    on_update(stats)
            stats.last_message = ""
        elif result.state != prev_state and on_update is not None:
            stats.last_message = ""
            on_update(stats)
        return result

    def run_live(
        self,
        capturer: ScreenCapturer,
        stop_event: threading.Event,
        on_update: Callable[[VisualAfkStats], None] | None = None,
    ) -> VisualAfkStats:
        """Async producer-consumer live loop: 15fps capture+OCR never blocks on TTS synthesis."""
        stats = VisualAfkStats()
        stats_lock = threading.Lock()
        work_q: queue.Queue[ScrapedLogLine | None] = queue.Queue()

        def _synth_consumer() -> None:
            while True:
                line = work_q.get()
                if line is None:
                    work_q.task_done()
                    break
                try:
                    if stop_event.is_set():
                        with stats_lock:
                            if stats.queued > 0:
                                stats.queued -= 1
                        continue
                    snap = self._synthesize_line(
                        line,
                        stats,
                        lock=stats_lock,
                        count_capture=False,
                        decrement_queued=True,
                    )
                    if on_update is not None:
                        on_update(snap)
                finally:
                    work_q.task_done()

        consumer_thread = threading.Thread(target=_synth_consumer, name="visual-afk-tts", daemon=True)
        consumer_thread.start()

        interval = 1.0 / self.fps
        t0 = time.perf_counter()
        try:
            while not stop_event.is_set():
                loop_start = time.perf_counter()
                frame = capturer.grab()
                if frame is None:
                    emit_snap: VisualAfkStats | None = None
                    with stats_lock:
                        if stats.last_state != "waiting_game":
                            stats.last_state = "waiting_game"
                            emit_snap = replace(
                                stats,
                                last_message="未检测到《明日方舟》前台窗口，等待返回游戏…（后台队列继续合成）"
                                if stats.queued > 0
                                else "未检测到《明日方舟》前台窗口，等待返回游戏…",
                            )
                    if emit_snap is not None and on_update is not None:
                        on_update(emit_snap)
                    stop_event.wait(timeout=0.3)
                    continue

                result = self.scraper.process_frame(frame, timestamp_s=loop_start - t0, run_ocr=True)
                emit_snap = None
                with stats_lock:
                    prev_state = stats.last_state
                    stats.last_state = result.state
                    if result.new_lines:
                        for line in result.new_lines:
                            stats.captured_lines += 1
                            stats.queued += 1
                            work_q.put(line)
                        emit_snap = replace(stats, last_message="")
                    elif result.state != prev_state:
                        emit_snap = replace(stats, last_message="")
                if emit_snap is not None and on_update is not None:
                    on_update(emit_snap)

                sleep_s = interval - (time.perf_counter() - loop_start)
                if sleep_s > 0:
                    stop_event.wait(timeout=sleep_s)
        finally:
            work_q.put(None)
            consumer_thread.join(timeout=8.0)

        with stats_lock:
            return replace(stats, last_message="")
