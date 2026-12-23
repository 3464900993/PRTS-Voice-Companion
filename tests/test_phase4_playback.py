"""Phase 4 tests: cursor matcher narrowing/auto-unlock, fuzzy OCR recovery, <=80ms stop, <=200ms cache hit."""
from __future__ import annotations

import io
import os
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.playback.companion_engine import CompanionEngine
from arknights_voice.playback.cursor_matcher import CursorCacheMatcher
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.shared.config import DEFAULT_WORKBENCH
from arknights_voice.shared.normalize import compute_content_hash, normalize_speaker, normalize_text
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.vision.capture import imread_unicode
from arknights_voice.vision.dialog_watcher import NormalDialogWatcher


MEDIA_ROOT = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))


def _dummy_ogg() -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(4800, dtype=np.float32), 24000, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def _seed_stage(store: CacheStore, stage_id: str, lines: list[tuple[str, str]], nickname: str = "") -> None:
    ogg = _dummy_ogg()
    for idx, (sp, txt) in enumerate(lines):
        sn = normalize_speaker(sp)
        tn = normalize_text(txt, doctor_nickname=nickname)
        h = compute_content_hash(txt, "zf_001", 0.0, 1.0)
        store.save_synthesized_audio(
            line_uuid=f"{stage_id}__{idx:05d}",
            stage_id=stage_id,
            chapter_id="ch_test",
            line_index=idx,
            speaker_norm=sn,
            text_norm=tn,
            content_hash=h,
            audio_bytes=ogg,
        )


def test_cursor_matcher_narrowing_fuzzy_and_3_miss_unlock(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "matcher.db")
    store = CacheStore(db, tmp_path / "cache")

    # Two stages share identical opening line "……" (disambiguation test!)
    _seed_stage(
        store,
        "stage_A",
        [
            ("阿米娅", "……"),
            ("阿米娅", "博士{@nickname}，切尔诺伯格的行动开始了。"),
            ("凯尔希", "不要放松警惕。"),
            ("阿米娅", "明白，我会守好防线。"),
        ],
        nickname="罗德",
    )
    _seed_stage(
        store,
        "stage_B",
        [
            ("阿米娅", "……"),
            ("戈尔丁", "这就是你声称的“为自己选择的责任”吗？"),
            ("莱托中校", "……戈尔丁。你难道不是批驳了我吗？"),
            ("莱托中校", "是的，我们正在滑向那个深渊，战争开始了，战争曾经撕毁过高卢，我们的故乡。"),
        ],
        nickname="罗德",
    )

    matcher = CursorCacheMatcher(store, doctor_nickname="罗德")

    # Line 1: "……" hits BOTH stage_A and stage_B -> stays unlocked with 2 candidates
    r1 = matcher.match("阿米娅", "...")
    assert r1 is not None and r1.match_kind == "cross_stage_candidate"
    assert matcher.state.locked_stage_id is None
    assert set(matcher.state.candidate_stages.keys()) == {"stage_A", "stage_B"}

    # Line 2: OCR reads player's nickname "罗德" + 1 OCR typo ("行功" instead of "行动") -> narrows & locks stage_A!
    r2 = matcher.match("阿米娅", "博士罗德，切尔诺伯格的行功开始了。")
    assert r2 is not None and r2.record.stage_id == "stage_A"
    assert matcher.state.locked_stage_id == "stage_A"
    assert matcher.state.last_line_index == 1

    # Line 3: Next line in cursor window [+1, +15]
    r3 = matcher.match("凯尔希", "不要放松警惕。")
    assert r3 is not None and r3.match_kind == "cursor_exact" and r3.record.line_index == 2

    # Player jumps directly into stage_B! After 3 consecutive cursor-window misses on stage_A -> auto-unlocks & locks stage_B!
    m1 = matcher.match("戈尔丁", "这就是你声称的“为自己选择的责任”吗？")
    assert m1 is None and matcher.state.consecutive_cursor_misses == 1
    m2 = matcher.match("莱托中校", "……戈尔丁。你难道不是批驳了我吗？")
    assert m2 is None and matcher.state.consecutive_cursor_misses == 2
    m3 = matcher.match("莱托中校", "是的，我们正在滑向那个深渊，战争开始了，战争曾经撕毁过高卢，我们的故乡。")
    assert m3 is not None and m3.record.stage_id == "stage_B"
    assert matcher.state.locked_stage_id == "stage_B"
    db.close()


def test_companion_engine_latency_interrupt_and_replay(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "comp.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    _seed_stage(
        store,
        "victoria_demo",
        [
            ("戈尔丁", "这就是你声称的“为自己选择的责任”吗？"),
            ("莱托中校", "……戈尔丁。你难道不是批驳了我吗？"),
            ("莱托中校", "是的，我们正在滑向那个深渊，战争开始了，战争曾经撕毁过高卢，我们的故乡。"),
        ],
    )

    # Fast stub OCR simulating known PC screenshot texts to test pure engine + cache + player latency
    seq_outputs = iter([
        ("这就是你声称的“为自己选择的责任”吗？", "戈尔丁"),
        ("……戈尔丁。你难道不是批驳了我吗?", "莱托中校"),
        ("是的，我们正在滑向那个深渊，战争开始了，战争曾经撕毁过高卢，我们的故乡。", "莱托中校"),
    ])

    class _FastOcr:
        def __init__(self) -> None:
            self.cur_pair = ("", "")

        def recognize_crop(self, crop_bgr):
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            # Body ROI is much wider than speaker ROI
            if roi_bgr.shape[1] > 600:
                self.cur_pair = next(seq_outputs)
                return self.cur_pair[0], 0.99
            return self.cur_pair[1], 0.99

    player = SingleChannelAudioPlayer(headless=True)
    watcher = NormalDialogWatcher(debounce_ms=150.0)
    matcher = CursorCacheMatcher(store)
    engine = CompanionEngine(
        watcher=watcher,
        ocr=_FastOcr(),
        matcher=matcher,
        cache_store=store,
        router=router,
        player=player,
        tts_client=None,
    )

    p1 = MEDIA_ROOT / "pc版/Screenshot_20261210134327.png"
    p2 = MEDIA_ROOT / "pc版/Screenshot_20261210134415.png"
    p3 = MEDIA_ROOT / "pc版/Screenshot_20261210134425.png"
    if not (p1.is_file() and p2.is_file() and p3.is_file()):
        pytest.skip(f"Local test media not present under {MEDIA_ROOT}")
    img1 = imread_unicode(p1)
    img2 = imread_unicode(p2)
    img3 = imread_unicode(p3)

    # Frame 1 arrives -> changed; stable 160ms -> settled -> cache hit & play!
    m_chg = engine.process_frame(img1, 0.00)
    assert m_chg.event_kind == "changed"
    m_hit1 = engine.process_frame(img1, 0.16)
    assert m_hit1.event_kind == "settled" and m_hit1.cache_hit is True
    assert m_hit1.total_settled_to_play_ms <= 200.0  # Spec §15.1 <= 200ms
    assert player.is_playing is True
    assert matcher.state.locked_stage_id == "victoria_demo"

    # Page flip to img2 -> immediate stop() <= 80ms!
    m_stop = engine.process_frame(img2, 0.20)
    assert m_stop.event_kind == "changed"
    assert m_stop.stop_ms <= 80.0  # Spec §15.1 <= 80ms
    assert player.is_playing is False

    # Settle on img2 -> cursor hit (even with half-width '?')
    m_hit2 = engine.process_frame(img2, 0.36)
    assert m_hit2.cache_hit is True and m_hit2.total_settled_to_play_ms <= 200.0

    # Settle on img3
    engine.process_frame(img3, 0.40)
    m_hit3 = engine.process_frame(img3, 0.56)
    assert m_hit3.cache_hit is True
    assert len(engine.review_history) == 3

    # One-click replay from review drawer works offline
    assert engine.replay_item(engine.review_history[0]) is True

    # Game exit / focus loss -> immediately stops active audio and clears watcher state
    engine.handle_game_unavailable()
    assert player.is_playing is False
    db.close()
