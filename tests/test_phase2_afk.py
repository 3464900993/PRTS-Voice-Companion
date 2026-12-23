"""Phase 2 Main-process tests (run in .venv-main): TTS client retries, priority lane, 1000-line resume."""
from __future__ import annotations

import io
import json
from pathlib import Path
import threading

import httpx
import numpy as np
import soundfile as sf

from arknights_voice.afk.batch_worker import BatchAfkWorker
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.shared.models import CacheStatus, SpeakerMeta, StoryLine, SynthesisRequest, VoiceParams
from arknights_voice.storage.cache_store import CacheStore, read_ogg_watermark
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.tts_client.client import TtsClientError, TtsHttpClient


def _make_ogg_bytes(duration_s: float = 0.2, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    audio = 0.1 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(buf, audio, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


class _MockBackend:
    def __init__(self, fail_first_n: int = 0, always_fail: bool = False) -> None:
        self.ogg = _make_ogg_bytes()
        self.calls: list[dict] = []
        self._lock = threading.Lock()
        self.fail_first_n = fail_first_n
        self.always_fail = always_fail

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/health":
            return httpx.Response(200, json={"status": "ok", "engine": "mock", "device": "cpu", "vram_mb": 0})
        if path == "/api/v1/voices":
            return httpx.Response(200, json={"voices": [{"id": "zf_001", "gender": "female", "lang": "zh"}]})
        if path == "/api/v1/unload":
            return httpx.Response(200, json={"status": "ok"})
        if path == "/api/v1/synthesize":
            body = json.loads(request.content.decode("utf-8"))
            with self._lock:
                self.calls.append(body)
                n = len(self.calls)
            if self.always_fail:
                return httpx.Response(500, json={"code": "OOM", "message": "boom", "task_id": body["task_id"]})
            if n <= self.fail_first_n:
                return httpx.Response(503, json={"code": "BUSY", "message": "retry", "task_id": body["task_id"]})
            if body["voice_params"]["base_voice_id"] == "nonexistent_voice":
                return httpx.Response(400, json={"code": "INVALID_VOICE", "message": "bad", "task_id": body["task_id"]})
            return httpx.Response(
                200,
                content=self.ogg,
                headers={
                    "Content-Type": "audio/ogg",
                    "X-Task-Id": body["task_id"],
                    "X-Audio-Duration-Ms": "200",
                    "X-Sample-Rate": "24000",
                },
            )
        return httpx.Response(404)


def _make_client(backend: _MockBackend) -> TtsHttpClient:
    client = TtsHttpClient(
        base_url="http://127.0.0.1:18765",
        timeout_s=5.0,
        transport=httpx.MockTransport(backend.handler),
    )
    client.RETRY_BACKOFFS = (0.005, 0.01)
    return client


def test_tts_client_contract_and_retry_policy() -> None:
    backend = _MockBackend(fail_first_n=2)
    client = _make_client(backend)

    assert client.health_check()["status"] == "ok"
    assert len(client.list_voices()) == 1
    assert client.unload() is True

    # 5xx retried twice -> succeeds on 3rd attempt
    res = client.synthesize(
        SynthesisRequest(
            task_id="req_1",
            text="博士，早上好。",
            speaker_meta=SpeakerMeta("阿米娅", "avg_char_002_amiya", "calm"),
            voice_params=VoiceParams("zf_001", 0.0, 1.0),
        ),
        priority=True,
    )
    assert res.task_id == "req_1" and res.duration_ms == 200 and res.sample_rate == 24000
    assert len(backend.calls) == 3

    # 4xx MUST NOT be retried
    before = len(backend.calls)
    try:
        client.synthesize(
            SynthesisRequest(
                task_id="req_4xx",
                text="测试",
                speaker_meta=SpeakerMeta("阿米娅"),
                voice_params=VoiceParams("nonexistent_voice"),
            ),
            priority=True,
        )
        assert False, "Expected 400 TtsClientError"
    except TtsClientError as exc:
        assert exc.status_code == 400
    assert len(backend.calls) == before + 1
    client.close()


def test_batch_worker_1000_lines_interrupt_resume_zero_duplicate(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "batch.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    backend = _MockBackend()
    client = _make_client(backend)
    worker = BatchAfkWorker(db, store, router, client, concurrency=2)

    lines = [
        StoryLine(
            line_uuid=f"main_01__{i:05d}",
            stage_id="main_01",
            chapter_id="ch_01",
            line_index=i,
            speaker="阿米娅" if i % 2 == 0 else f"整合运动成员{chr(65 + (i % 3))}",
            sprite_id="avg_char_002_amiya" if i % 2 == 0 else "avg_npc_001",
            text=f"第{i}句剧情对话测试内容。",
        )
        for i in range(1000)
    ]

    stop_ev = threading.Event()

    def _on_prog(p) -> None:
        if p.generated >= 250:
            stop_ev.set()

    p1 = worker.run(lines, stop_event=stop_ev, on_progress=_on_prog)
    assert 250 <= p1.generated < 1000 and p1.failed == 0

    p2 = worker.run(lines)
    assert p2.skipped == p1.generated
    assert p2.generated == 1000 - p1.generated
    assert p2.failed == 0
    assert len(backend.calls) == 1000  # 0% duplicate generation across interrupt + resume!

    p3 = worker.run(lines)
    assert p3.skipped == 1000 and p3.generated == 0
    assert len(backend.calls) == 1000

    rec = store.get_by_uuid("main_01__00000")
    assert rec is not None and rec.status == CacheStatus.DONE
    wm = read_ogg_watermark(store.resolve_audio_path(rec.audio_path))
    assert wm.get("copyright") == "AI Generated"
    client.close()
    db.close()


def test_batch_worker_fault_isolation_on_backend_crash(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "fault.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    backend = _MockBackend(always_fail=True)
    client = _make_client(backend)
    worker = BatchAfkWorker(db, store, router, client, concurrency=2)

    lines = [
        StoryLine(line_uuid=f"err__{i}", stage_id="err_st", chapter_id="ch_err", line_index=i, speaker="阿米娅", text=f"测试{i}")
        for i in range(5)
    ]
    prog = worker.run(lines)
    assert prog.failed == 5 and prog.generated == 0
    rec = store.get_by_uuid("err__0")
    assert rec is not None and rec.status == CacheStatus.FAILED
    client.close()
    db.close()


def test_visual_afk_no_duplicate_callbacks_on_static_log_and_cross_cache_skip(tmp_path: Path) -> None:
    """Track 2 VisualAfkWorker MUST emit each newly captured line once (no 15fps log spam)
    and skip already-cached lines across scroll jitter or restarted sessions."""
    import os
    import pytest
    from arknights_voice.afk.visual_afk_worker import VisualAfkStats, VisualAfkWorker
    from arknights_voice.shared.config import DEFAULT_WORKBENCH
    from arknights_voice.vision.capture import imread_unicode
    from arknights_voice.vision.log_scraper import LogVisualScraper

    media_root = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))
    log_png = media_root / "pc版" / "Screenshot_20261210134438.png"
    if not log_png.is_file():
        pytest.skip(f"Local test media not present: {log_png}")
    frame = imread_unicode(log_png)

    class _StableStubOcr:
        def __init__(self) -> None:
            self.rows = [
                ("阿米娅", "第一句日志测试台词。"),
                ("推进之王", "第二句日志测试台词。"),
            ]
            self.idx = 0

        def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
            return "stub", 0.99

        def recognize_region_from_mask(self, roi_bgr: np.ndarray, fg_mask: np.ndarray) -> tuple[str, float]:
            # Name crops are narrow (< 25% of frame width)
            if roi_bgr.shape[1] < int(0.25 * frame.shape[1]):
                spk = self.rows[(self.idx - 1) % len(self.rows)][0]
                return spk, 0.99
            txt = self.rows[self.idx % len(self.rows)][1]
            self.idx += 1
            return txt, 0.99

    db = DatabaseManager(tmp_path / "vis.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    backend = _MockBackend()
    client = _make_client(backend)

    scraper = LogVisualScraper(ocr=_StableStubOcr(), motion_diff_thresh=2.0, stable_ms=100.0)
    worker = VisualAfkWorker(scraper=scraper, router=router, cache_store=store, tts_client=client)
    stats = VisualAfkStats()
    emitted_msgs: list[str] = []

    def _on_upd(st: VisualAfkStats) -> None:
        if st.last_message:
            emitted_msgs.append(st.last_message)

    # Feed 30 static frames @ 15fps (2 full seconds)
    for k in range(30):
        worker.process_frame(frame, timestamp_s=k / 15.0, stats=stats, on_update=_on_upd)

    assert stats.synthesized == 2
    assert stats.captured_lines == 2
    assert len(emitted_msgs) == 2  # Exactly 1 message per unique line, ZERO 15fps spam!
    assert len(backend.calls) == 2

    # Simulate a transient frame flicker / mouse scroll jitter (> motion_diff) then settle back on same Log lines
    jitter = np.clip(frame.astype(np.int16) + 20, 0, 255).astype(np.uint8)
    worker.process_frame(jitter, timestamp_s=2.10, stats=stats, on_update=_on_upd)
    worker.process_frame(frame, timestamp_s=2.20, stats=stats, on_update=_on_upd)
    worker.process_frame(frame, timestamp_s=2.35, stats=stats, on_update=_on_upd)
    assert stats.captured_lines == 2  # Deduplicated by scraper!
    assert len(emitted_msgs) == 2
    assert len(backend.calls) == 2

    # Start a brand-new Track 2 worker session against the SAME CacheStore -> must skip cached lines!
    scraper2 = LogVisualScraper(ocr=_StableStubOcr(), motion_diff_thresh=2.0, stable_ms=100.0)
    worker2 = VisualAfkWorker(scraper=scraper2, router=router, cache_store=store, tts_client=client)
    stats2 = VisualAfkStats()
    msgs2: list[str] = []
    for k in range(10):
        worker2.process_frame(frame, timestamp_s=k / 15.0, stats=stats2, on_update=lambda s: msgs2.append(s.last_message) if s.last_message else None)
    assert stats2.synthesized == 0
    assert stats2.skipped == 2
    assert len(msgs2) == 2
    assert all("[Log跳过]" in m for m in msgs2)
    assert len(backend.calls) == 2  # Zero duplicate TTS synthesis!

    client.close()
    db.close()


def test_visual_afk_run_live_async_queue_does_not_block_capture(tmp_path: Path) -> None:
    """VisualAfkWorker.run_live() MUST decouple capture+OCR from slow TTS synthesis via a background queue."""
    import os
    import time as _time
    import pytest
    from arknights_voice.afk.visual_afk_worker import VisualAfkStats, VisualAfkWorker
    from arknights_voice.shared.config import DEFAULT_WORKBENCH
    from arknights_voice.vision.capture import imread_unicode
    from arknights_voice.vision.log_scraper import LogVisualScraper

    media_root = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))
    log_png = media_root / "pc版" / "Screenshot_20261210134438.png"
    if not log_png.is_file():
        pytest.skip(f"Local test media not present: {log_png}")
    frame_a = imread_unicode(log_png)
    # Create a distinct second settled Log screen (slight brightness shift in text zone -> triggers scroll & new settle)
    frame_scroll = np.clip(frame_a.astype(np.int16) + 25, 0, 255).astype(np.uint8)

    class _SlowBackend(_MockBackend):
        def handler(self, request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/v1/synthesize":
                _time.sleep(0.18)
            return super().handler(request)

    class _TwoPageStubOcr:
        def __init__(self) -> None:
            self.call_idx = 0

        def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
            return "stub", 0.99

        def recognize_region_from_mask(self, roi_bgr: np.ndarray, fg_mask: np.ndarray) -> tuple[str, float]:
            if roi_bgr.shape[1] < int(0.25 * frame_a.shape[1]):
                return "阿米娅", 0.99
            self.call_idx += 1
            return f"异步队列测试台词第{self.call_idx}句。", 0.99

    class _FakeCapturer:
        def __init__(self) -> None:
            # Page 1 steady (4 frames) -> Scroll flash (1 frame) -> Page 2 steady (4 frames) -> idle (game closed)
            self.seq = [frame_a, frame_a, frame_a, frame_a, frame_scroll, frame_a, frame_a, frame_a, frame_a]
            self.i = 0

        def grab(self):
            if self.i < len(self.seq):
                fr = self.seq[self.i]
                self.i += 1
                return fr
            return None

    db = DatabaseManager(tmp_path / "async_vis.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    backend = _SlowBackend()
    client = _make_client(backend)

    scraper = LogVisualScraper(ocr=_TwoPageStubOcr(), motion_diff_thresh=2.0, stable_ms=60.0)
    worker = VisualAfkWorker(scraper=scraper, router=router, cache_store=store, tts_client=client, fps=20.0)
    stop_ev = threading.Event()
    max_queued_seen = 0
    finished_event = threading.Event()

    def _on_upd(st: VisualAfkStats) -> None:
        nonlocal max_queued_seen
        max_queued_seen = max(max_queued_seen, st.queued)
        if st.captured_lines >= 4 and st.synthesized >= st.captured_lines and st.queued == 0:
            finished_event.set()
            stop_ev.set()

    def _timeout_guard() -> None:
        if not finished_event.wait(timeout=6.0):
            stop_ev.set()

    threading.Thread(target=_timeout_guard, daemon=True).start()
    cap = _FakeCapturer()
    final_stats = worker.run_live(cap, stop_ev, on_update=_on_upd)

    assert final_stats.captured_lines >= 4
    assert final_stats.synthesized == final_stats.captured_lines
    assert final_stats.queued == 0
    assert max_queued_seen >= 2  # Proves lines queued asynchronously ahead of slow TTS!

    client.close()
    db.close()
