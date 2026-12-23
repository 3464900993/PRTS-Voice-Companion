r"""Full cross-process End-to-End integration verification (Main .venv-main <-> TTS .venv-tts).

Exercises:
1. Spawning isolated L1 Kokoro-82M FastAPI backend subprocess (.venv-tts)
2. Track 1 BatchAfkWorker rendering sample_scripts/victoria_demo/level_victoria_demo.txt -> watermarked .ogg
3. Resume verification (2nd run skips 100%, 0 duplicate syntheses)
4. Real PaddleOCR PP-OCRv6 + NormalDialogWatcher + CursorCacheMatcher + SingleChannelAudioPlayer
   against the 3 real PC normal-mode screenshots in 实机剧情截图\pc版\
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import time

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arknights_voice.afk.batch_worker import BatchAfkWorker
from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.playback.companion_engine import CompanionEngine
from arknights_voice.playback.cursor_matcher import CursorCacheMatcher
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.script_parser.avg_txt_parser import parse_avg_txt_file
from arknights_voice.storage.cache_store import CacheStore, read_ogg_watermark
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.tts_client.client import TtsHttpClient
from arknights_voice.ui.backend_launcher import LocalTtsBackendSupervisor
from arknights_voice.vision.capture import imread_unicode
from arknights_voice.vision.dialog_watcher import NormalDialogWatcher
from arknights_voice.vision.ocr_engine import PaddleOcrEngine


import os
from arknights_voice.shared.config import DEFAULT_WORKBENCH, AppConfig

_CFG = AppConfig()
WORKBENCH = DEFAULT_WORKBENCH
MODELS = Path(_CFG.models_root)
MEDIA_PC = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图"))) / "pc版"


def main() -> None:
    endpoint = "http://127.0.0.1:18769"
    supervisor = LocalTtsBackendSupervisor(
        workbench_dir=WORKBENCH,
        model_dir=MODELS / "语音模型" / "Kokoro-82M",
        endpoint=endpoint,
    )
    print("[1/4] Starting isolated .venv-tts Kokoro-82M backend...")
    ok = supervisor.start(wait_ready_s=45.0)
    if not ok:
        raise RuntimeError("Failed to start isolated TTS backend subprocess")

    client = TtsHttpClient(base_url=endpoint, timeout_s=30.0)
    try:
        health = client.health_check()
        print("      Health:", json.dumps(health, ensure_ascii=False))
        voices = client.list_voices()
        assert len(voices) == 103, f"Expected 103 Kokoro voices, got {len(voices)}"
        assert client.unload() is True

        with tempfile.TemporaryDirectory(prefix="arknights_e2e_") as td:
            root = Path(td)
            db = DatabaseManager(root / "e2e.db")
            try:
                store = CacheStore(db, root / "cache")
                repo = VoiceRegistryRepository(db)
                router = VoiceRouter(repo, voices_dir=MODELS / "语音模型" / "Kokoro-82M" / "voices")

                # Parse demo script matching the 3 real PC screenshots
                script_path = WORKBENCH / "sample_scripts" / "victoria_demo" / "level_victoria_demo.txt"
                lines = parse_avg_txt_file(script_path, stage_id="level_victoria_demo", chapter_id="victoria_demo")
                print(f"[2/4] Running Track 1 BatchAfkWorker on {len(lines)} real lines via HTTP -> Kokoro-82M...")
                t0 = time.perf_counter()
                worker = BatchAfkWorker(db, store, router, client, concurrency=2)
                p1 = worker.run(lines, on_progress=lambda p: print("     ", p.last_message))
                t1 = time.perf_counter()
                print(f"      Run 1: generated={p1.generated}, skipped={p1.skipped}, failed={p1.failed} ({t1 - t0:.2f}s)")
                assert p1.generated == len(lines) and p1.failed == 0

                # Verify watermark on every generated .ogg
                for ln in lines:
                    rec = store.get_by_uuid(ln.line_uuid)
                    assert rec is not None
                    wm = read_ogg_watermark(store.resolve_audio_path(rec.audio_path))
                    assert wm.get("copyright") == "AI Generated"

                # Resume verification -> 0 duplicates
                p2 = worker.run(lines)
                print(f"      Run 2 (resume): generated={p2.generated}, skipped={p2.skipped}, failed={p2.failed}")
                assert p2.generated == 0 and p2.skipped == len(lines)

                # [3/4] Real PaddleOCR + CompanionEngine on the 3 actual PC screenshots
                print("[3/4] Running CompanionEngine with real PaddleOCR PP-OCRv6 on 3 PC screenshots...")
                ocr = PaddleOcrEngine(
                    rec_model_dir=MODELS / "视觉模型" / "PaddleOCR" / "文本识别模块" / "PP-OCRv6_medium_rec" / "推理模型" / "PP-OCRv6_medium_rec_infer",
                )
                matcher = CursorCacheMatcher(store)
                watcher = NormalDialogWatcher(debounce_ms=150.0)
                player = SingleChannelAudioPlayer(headless=True)
                engine = CompanionEngine(
                    watcher=watcher,
                    ocr=ocr,
                    matcher=matcher,
                    cache_store=store,
                    router=router,
                    player=player,
                    tts_client=client,
                )

                shots = [
                    MEDIA_PC / "Screenshot_20261210134327.png",
                    MEDIA_PC / "Screenshot_20261210134415.png",
                    MEDIA_PC / "Screenshot_20261210134425.png",
                ]
                t_sim = 0.0
                for idx, shot in enumerate(shots):
                    img = imread_unicode(shot)
                    m_chg = engine.process_frame(img, t_sim)
                    assert m_chg.event_kind == "changed"
                    if idx > 0:
                        assert m_chg.stop_ms <= 80.0
                    t_sim += 0.16
                    m_set = engine.process_frame(img, t_sim)
                    assert m_set.event_kind == "settled"
                    assert m_set.cache_hit is True, f"Missed cache on {shot.name}: OCR=({m_set.speaker}, {m_set.text})"
                    row = {
                        "shot": shot.name,
                        "speaker": m_set.speaker,
                        "text": m_set.text,
                        "stage_id": m_set.stage_id,
                        "stop_ms": round(m_chg.stop_ms, 2),
                        "ocr_ms": round(m_set.ocr_ms, 1),
                        "match_ms": round(m_set.match_ms, 2),
                        "play_start_ms": round(m_set.play_start_ms, 2),
                        "total_settled_to_play_ms": round(m_set.total_settled_to_play_ms, 1),
                        "cache_hit": m_set.cache_hit,
                    }
                    print("     ", json.dumps(row, ensure_ascii=False))
                    t_sim += 0.50

                assert matcher.state.locked_stage_id == "level_victoria_demo"
                assert len(engine.review_history) == 3
                assert engine.replay_item(engine.review_history[0]) is True
                player.stop()
            finally:
                db.close()

        print("[4/4] ALL END-TO-END CHECKS PASSED!")
    finally:
        client.close()
        supervisor.stop()


if __name__ == "__main__":
    main()
