"""Track 1: Background offline script batch renderer with resume and fault isolation."""
from __future__ import annotations

import concurrent.futures
from dataclasses import dataclass
import threading
from typing import Callable

from arknights_voice.routing.router import VoiceRouter
from arknights_voice.shared.models import CacheStatus, SceneKind, StoryLine, SynthesisRequest
from arknights_voice.shared.normalize import (
    compute_content_hash,
    normalize_speaker,
    normalize_text,
    render_text_for_tts,
)
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.tts_client.client import TtsHttpClient


@dataclass(slots=True)
class BatchProgress:
    total: int
    generated: int = 0
    skipped: int = 0
    failed: int = 0
    last_message: str = ""
    stage_id: str = ""
    event_kind: str = ""

    @property
    def completed(self) -> int:
        return self.generated + self.skipped + self.failed


ProgressCallback = Callable[[BatchProgress], None]


class BatchAfkWorker:
    """Renders StoryLines into the offline .ogg cache pool with concurrency=2 and 0% duplicate resume."""

    def __init__(
        self,
        db: DatabaseManager,
        cache_store: CacheStore,
        router: VoiceRouter,
        tts_client: TtsHttpClient,
        doctor_nickname: str = "",
        concurrency: int = 2,
    ) -> None:
        self.db = db
        self.cache_store = cache_store
        self.router = router
        self.tts_client = tts_client
        self.doctor_nickname = doctor_nickname
        self.concurrency = max(1, int(concurrency))

    def run(
        self,
        lines: list[StoryLine],
        stop_event: threading.Event | None = None,
        on_progress: ProgressCallback | None = None,
        on_stage_active: Callable[[str], None] | None = None,
    ) -> BatchProgress:
        stop_ev = stop_event or threading.Event()
        progress = BatchProgress(total=len(lines))
        prog_lock = threading.Lock()
        active_stages: set[str] = set()

        def _notify(msg: str, kind: str, stage_id: str = "") -> None:
            with prog_lock:
                if kind == "generated":
                    progress.generated += 1
                elif kind == "skipped":
                    progress.skipped += 1
                elif kind == "failed":
                    progress.failed += 1
                progress.last_message = msg
                progress.stage_id = stage_id
                progress.event_kind = kind
                snap = BatchProgress(
                    total=progress.total,
                    generated=progress.generated,
                    skipped=progress.skipped,
                    failed=progress.failed,
                    last_message=progress.last_message,
                    stage_id=stage_id,
                    event_kind=kind,
                )
            if on_progress is not None:
                on_progress(snap)

        def _mark_stage_active(stage_id: str) -> None:
            if not stage_id or on_stage_active is None:
                return
            first_time = False
            with prog_lock:
                if stage_id not in active_stages:
                    active_stages.add(stage_id)
                    first_time = True
            if first_time:
                on_stage_active(stage_id)

        def _process_one(line: StoryLine) -> None:
            if stop_ev.is_set():
                return

            decision = self.router.route(
                display_name=line.speaker,
                sprite_id=line.sprite_id,
                scene_kind=SceneKind.NORMAL_DIALOG,
            )
            speaker_norm = normalize_speaker(line.speaker)
            text_norm = normalize_text(line.text, doctor_nickname=self.doctor_nickname)
            tts_text = render_text_for_tts(line.text, doctor_nickname=self.doctor_nickname)
            content_hash = compute_content_hash(
                text=tts_text,
                base_voice_id=decision.voice_params.base_voice_id,
                pitch_offset=decision.voice_params.pitch_offset,
                speed_ratio=decision.voice_params.speed_ratio,
                ref_audio_path=decision.voice_params.ref_audio_path,
            )

            # Resume check (Spec §7.3): skip if DONE + MD5 match + file exists on disk
            if self.cache_store.is_valid_cached(line.line_uuid, content_hash) is not None:
                _notify(f"[跳过] {line.line_uuid} 已缓存", "skipped", line.stage_id)
                return

            _mark_stage_active(line.stage_id)

            self.cache_store.mark_status(
                line_uuid=line.line_uuid,
                stage_id=line.stage_id,
                chapter_id=line.chapter_id,
                line_index=line.line_index,
                speaker_norm=speaker_norm,
                text_norm=text_norm,
                content_hash=content_hash,
                status=CacheStatus.QUEUED,
            )

            if stop_ev.is_set():
                return

            req = SynthesisRequest(
                task_id=f"batch_{line.line_uuid}",
                text=tts_text,
                speaker_meta=decision.speaker_meta,
                voice_params=decision.voice_params,
                output_format="ogg",
            )
            try:
                result = self.tts_client.synthesize(req, priority=False, stop_event=stop_ev)
                self.cache_store.save_synthesized_audio(
                    line_uuid=line.line_uuid,
                    stage_id=line.stage_id,
                    chapter_id=line.chapter_id,
                    line_index=line.line_index,
                    speaker_norm=speaker_norm,
                    text_norm=text_norm,
                    content_hash=content_hash,
                    audio_bytes=result.audio_bytes,
                )
                _notify(
                    f"[完成] {line.line_uuid} ({speaker_norm or '旁白'}) -> {decision.voice_params.base_voice_id} ({result.duration_ms}ms)",
                    "generated",
                    line.stage_id,
                )
            except Exception as exc:
                # Fault isolation (Spec §2): backend failure MUST NOT crash main program
                self.cache_store.mark_status(
                    line_uuid=line.line_uuid,
                    stage_id=line.stage_id,
                    chapter_id=line.chapter_id,
                    line_index=line.line_index,
                    speaker_norm=speaker_norm,
                    text_norm=text_norm,
                    content_hash=content_hash,
                    status=CacheStatus.FAILED,
                )
                _notify(f"[失败] {line.line_uuid}: {exc}", "failed", line.stage_id)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            futures: list[concurrent.futures.Future] = []
            for line in lines:
                if stop_ev.is_set():
                    break
                futures.append(pool.submit(_process_one, line))
            for fut in concurrent.futures.as_completed(futures):
                fut.result()

        # Online backup after batch finishes (Feasibility Report §1.3.3)
        try:
            self.db.backup()
        except Exception:
            pass
        return progress
