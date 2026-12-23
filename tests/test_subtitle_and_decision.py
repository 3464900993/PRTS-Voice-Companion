"""Real-screenshot verification for centered [Subtitle]/[Sticker] & Doctor [Decision] options."""
from __future__ import annotations

import io
from pathlib import Path
import time

import cv2
import numpy as np
import soundfile as sf

from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.playback.companion_engine import CompanionEngine
from arknights_voice.playback.cursor_matcher import CursorCacheMatcher
from arknights_voice.routing.operator_presets import NARRATION_VOICE, OPERATOR_PRESETS
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.shared.config import AppConfig
from arknights_voice.shared.models import SceneKind, SynthesisRequest, SynthesisResult
from arknights_voice.shared.normalize import compute_content_hash, normalize_speaker, normalize_text
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.vision.capture import (
    extract_content_16_9,
    imread_unicode,
    map_screen_point_to_content_norm,
)
from arknights_voice.vision.dialog_watcher import NormalDialogWatcher
from arknights_voice.vision.ocr_engine import PaddleOcrEngine
from arknights_voice.vision.scene_classifier import (
    CENTER_SUBTITLE_ROI,
    build_center_subtitle_mask,
    build_decision_option_mask,
    classify_scene,
    crop_norm,
)


import os
from arknights_voice.shared.config import DEFAULT_WORKBENCH

MEDIA_ROOT = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))
_EXTRA_DIR = Path(os.environ.get("PRTS_TEST_EXTRA_MEDIA_DIR", str(MEDIA_ROOT / "extra")))
SUBTITLE_SHOT = _EXTRA_DIR / "subtitle_shot.jpg"
DECISION_SHOT = _EXTRA_DIR / "decision_2opt_shot.jpg"
DECISION_1OPT_SHOT = _EXTRA_DIR / "decision_1opt_shot.jpg"
DECISION_3OPT_SHOT = _EXTRA_DIR / "decision_3opt_shot.jpg"


def _ogg_with_duration(duration_s: float = 0.25) -> bytes:
    sr = 24000
    samples = np.zeros(max(1200, int(sr * duration_s)), dtype=np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


class _RecordingTtsClient:
    """In-memory fake TTS client recording every synthesis request (speaker, voice, text)."""

    def __init__(self, duration_s: float = 0.25) -> None:
        self.duration_s = duration_s
        self.requests: list[SynthesisRequest] = []

    def synthesize(self, req: SynthesisRequest, priority: bool = False) -> SynthesisResult:
        self.requests.append(req)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=_ogg_with_duration(self.duration_s),
            duration_ms=self.duration_s * 1000.0,
            sample_rate=24000,
        )


def test_real_screenshots_ocr_center_subtitle_and_decision_options() -> None:
    """Verify real GPU PaddleOCR accuracy on user's center-subtitle and Doctor-option screenshots."""
    cfg = AppConfig()
    ocr = PaddleOcrEngine(rec_model_dir=cfg.paddle_rec_dir)

    # 1. Center subtitle with white mouse cursor right below the text
    sub_img = imread_unicode(SUBTITLE_SHOT)
    sub_c, _ = extract_content_16_9(sub_img)
    sub_scene = classify_scene(sub_c)
    assert sub_scene.kind == SceneKind.CENTER_SUBTITLE
    sub_roi = crop_norm(sub_c, CENTER_SUBTITLE_ROI)
    sub_mask, sub_px = build_center_subtitle_mask(sub_roi, sub_c.shape[0], sub_c.shape[1])
    assert sub_px >= 500
    sub_text, sub_conf = ocr.recognize_region_from_mask(sub_roi, sub_mask)
    assert "快速通过这里" in sub_text and "屋顶上有埋伏" in sub_text, f"Got: {sub_text!r}"
    assert sub_conf >= 0.95

    # 2. Doctor [Decision] two option bars (cursor sitting on right edge of option 2!)
    dec_img = imread_unicode(DECISION_SHOT)
    dec_c, _ = extract_content_16_9(dec_img)
    dec_scene = classify_scene(dec_c)
    assert dec_scene.kind == SceneKind.DECISION_OPTIONS
    assert len(dec_scene.decision_boxes) == 2

    opt_texts: list[str] = []
    for box in dec_scene.decision_boxes:
        inner = (box[0] + 0.02, box[1] + 0.015, box[2] - 0.02, box[3] - 0.015)
        opt_bgr = crop_norm(dec_c, inner)
        opt_mask = build_decision_option_mask(opt_bgr, dec_c.shape[0], dec_c.shape[1])
        txt, conf = ocr.recognize_region_from_mask(opt_bgr, opt_mask)
        assert conf >= 0.95
        opt_texts.append(txt)
    assert opt_texts == ["听那个声音的。", "我们只能赌一把。"]

    # 3. Doctor 1-option & 3-option screenshots (dynamic vertical positioning + cursor right over '们' in opt 3!)
    dec1_c, _ = extract_content_16_9(imread_unicode(DECISION_1OPT_SHOT))
    dec1_scene = classify_scene(dec1_c)
    assert dec1_scene.kind == SceneKind.DECISION_OPTIONS
    assert len(dec1_scene.decision_boxes) == 1
    b = dec1_scene.decision_boxes[0]
    opt1_bgr = crop_norm(dec1_c, (b[0] + 0.02, b[1] + 0.015, b[2] - 0.02, b[3] - 0.015))
    t1, c1 = ocr.recognize_region_from_mask(opt1_bgr, build_decision_option_mask(opt1_bgr, dec1_c.shape[0], dec1_c.shape[1]))
    assert t1 == "这么说，你是某位大公爵的人。" and c1 >= 0.95

    dec3_c, _ = extract_content_16_9(imread_unicode(DECISION_3OPT_SHOT))
    dec3_scene = classify_scene(dec3_c)
    assert dec3_scene.kind == SceneKind.DECISION_OPTIONS
    assert len(dec3_scene.decision_boxes) == 3
    opt3_texts: list[str] = []
    for box in dec3_scene.decision_boxes:
        ob = crop_norm(dec3_c, (box[0] + 0.02, box[1] + 0.015, box[2] - 0.02, box[3] - 0.015))
        txt, _ = ocr.recognize_region_from_mask(ob, build_decision_option_mask(ob, dec3_c.shape[0], dec3_c.shape[1]))
        opt3_texts.append(txt)
    assert opt3_texts[0] == "你很了解罗德岛。"
    assert opt3_texts[2] == "看来，维多利亚的大人物们对我们并不是一无所知。"


def test_center_subtitle_routes_to_narration_and_ignores_cursor_motion(tmp_path: Path) -> None:
    """Moving the white cursor below a center subtitle must NOT re-trigger; audio routes to narration."""
    db = DatabaseManager(tmp_path / "sub.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    tts = _RecordingTtsClient(duration_s=0.15)
    player = SingleChannelAudioPlayer(headless=True)

    class _SubStubOcr:
        def recognize_crop(self, crop_bgr):
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            return "“快速通过这里，屋顶上有埋伏。”", 0.999

    engine = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_SubStubOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )

    base = imread_unicode(SUBTITLE_SHOT)
    h, w = base.shape[:2]

    # Settle on center subtitle -> routes to narration voice zm_010 (speaker="")
    ev0 = engine.process_frame(base, 0.00)
    assert ev0.event_kind == "changed"
    ev1 = engine.process_frame(base, 0.18)
    assert ev1.event_kind == "settled"
    assert ev1.speaker == ""
    assert "快速通过这里" in ev1.text
    assert len(tts.requests) == 1
    assert tts.requests[0].voice_params.base_voice_id == NARRATION_VOICE.base_voice_id
    assert engine.review_history[-1].speaker == "旁白"

    # Simulate player moving a solid white cursor blob around below the subtitle -> ZERO false triggers!
    for idx, cx in enumerate([0.30, 0.45, 0.62, 0.72]):
        moved = base.copy()
        # Draw a solid white cursor-sized polygon at (cx, 0.65H)
        px, py = int(cx * w), int(0.65 * h)
        pts = np.array([[px, py], [px + 12, py + 45], [px + 34, py + 32]], dtype=np.int32)
        cv2.fillPoly(moved, [pts], (255, 255, 255))
        m = engine.process_frame(moved, 0.25 + idx * 0.05)
        assert m.event_kind == "none", f"Cursor movement at cx={cx} caused false mutation: {m}"

    db.close()


def test_doctor_decision_select_handoff_and_interrupt(tmp_path: Path) -> None:
    """Clicking Option 2 speaks in Doctor's voice, queues NPC reply until finish, and yields to 2nd click."""
    db = DatabaseManager(tmp_path / "dec.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    tts = _RecordingTtsClient(duration_s=0.35)  # 350ms Doctor audio so handoff & interrupt are deterministic
    player = SingleChannelAudioPlayer(headless=True)

    # Seed Track 1 pre-cached NPC lines that follow the decision
    npc1_text = "这就是你声称的“为自己选择的责任”吗？"
    npc2_text = "……戈尔丁。你难道不是批驳了我吗？"
    for idx, (sp, txt) in enumerate([("戈尔丁", npc1_text), ("莱托中校", npc2_text)]):
        store.save_synthesized_audio(
            line_uuid=f"st_dec__{idx:05d}",
            stage_id="st_dec",
            chapter_id="ch_dec",
            line_index=idx,
            speaker_norm=normalize_speaker(sp),
            text_norm=normalize_text(txt),
            content_hash=compute_content_hash(txt, "zf_001", 0.0, 1.0),
            audio_bytes=_ogg_with_duration(0.30),
        )

    class _DecisionFlowOcr:
        def __init__(self) -> None:
            self.opt_idx = 0
            self.dlg_idx = 0

        def recognize_crop(self, crop_bgr):
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            h, w = roi_bgr.shape[:2]
            # Option bar inner crop is ~560x35 on 1024x576; normal body ROI on 1920x1080 is ~1142x133
            if h < 60:
                opts = ["听那个声音的。", "我们只能赌一把。"]
                out = opts[self.opt_idx % 2]
                self.opt_idx += 1
                return out, 0.999
            if w > 600:
                lines = [(npc1_text, "戈尔丁"), (npc2_text, "莱托中校")]
                self._cur = lines[self.dlg_idx % len(lines)]
                self.dlg_idx += 1
                return self._cur[0], 0.999
            return self._cur[1], 0.999

    dec_img = imread_unicode(DECISION_SHOT)
    npc1_img = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134327.png")
    npc2_img = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134415.png")

    # ---- Scenario A: Click Option 2 -> Doctor plays -> NPC 1 queues & auto-plays after Doctor finishes ----
    engine = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_DecisionFlowOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )

    assert engine.process_frame(dec_img, 0.00, cursor_norm=(0.50, 0.56)).event_kind == "none"
    m_ready = engine.process_frame(dec_img, 0.16, cursor_norm=(0.50, 0.56))
    assert m_ready.event_kind == "decision_ready"
    assert m_ready.decision_options == ["听那个声音的。", "我们只能赌一把。"]

    # Player clicks Option 2 (y=0.56 in bar 2) -> game transitions directly to NPC 1!
    m_sel = engine.process_frame(npc1_img, 0.50, cursor_norm=(0.50, 0.56))
    assert m_sel.event_kind == "decision_selected"
    assert m_sel.speaker == "博士"
    assert m_sel.text == "我们只能赌一把。"
    assert len(tts.requests) == 1
    assert tts.requests[0].voice_params.base_voice_id == OPERATOR_PRESETS["博士"].base_voice_id
    doc_source = player.current_source
    assert player.is_playing is True and "live_" in doc_source

    # 160ms later, NPC 1 settles WHILE Doctor is still speaking -> MUST queue, NOT cut off Doctor!
    m_npc1 = engine.process_frame(npc1_img, 0.66, cursor_norm=(0.50, 0.56))
    assert m_npc1.event_kind == "settled"
    assert m_npc1.cache_hit is True
    assert m_npc1.queued_after_doctor is True
    assert player.current_source == doc_source  # Doctor was NOT interrupted!

    # Wait for Doctor's 350ms voice to finish naturally -> queued NPC 1 automatically starts playing!
    deadline = time.perf_counter() + 1.2
    while time.perf_counter() < deadline and player.current_source == doc_source:
        time.sleep(0.02)
    assert "st_dec__00000" in player.current_source
    assert player.is_playing is True
    player.stop()

    # ---- Scenario B: Click Option 1 -> NPC 1 queues -> 2nd click to NPC 2 IMMEDIATELY interrupts Doctor! ----
    ocr_b = _DecisionFlowOcr()
    engine_b = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=ocr_b,
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    engine_b.process_frame(dec_img, 0.00, cursor_norm=(0.50, 0.42))
    engine_b.process_frame(dec_img, 0.16, cursor_norm=(0.50, 0.42))  # ready
    # Click Option 1 (y=0.42 in bar 1)
    m_sel_b = engine_b.process_frame(npc1_img, 0.30, cursor_norm=(0.50, 0.42))
    assert m_sel_b.event_kind == "decision_selected" and m_sel_b.text == "听那个声音的。"
    # NPC 1 settles and queues behind Doctor
    m_q = engine_b.process_frame(npc1_img, 0.46, cursor_norm=(0.50, 0.42))
    assert m_q.queued_after_doctor is True
    assert player.is_playing is True

    # User manually clicks again (advances to NPC 2) BEFORE Doctor finishes -> immediate stop()!
    m_int = engine_b.process_frame(npc2_img, 0.52, cursor_norm=(0.50, 0.50))
    assert m_int.event_kind == "changed"
    assert m_int.stop_ms <= 80.0
    assert player.is_playing is False

    # ---- Scenario C: Clicking top HUD (跳过 ▶ at y=0.07) must NOT trigger Doctor voice ----
    engine_c = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_DecisionFlowOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    engine_c.process_frame(dec_img, 0.00, cursor_norm=(0.50, 0.42))
    engine_c.process_frame(dec_img, 0.16, cursor_norm=(0.50, 0.42))
    # User moves up and clicks Skip button at top-right (0.92, 0.07)
    m_skip = engine_c.process_frame(npc1_img, 0.40, cursor_norm=(0.92, 0.07))
    assert m_skip.event_kind == "none"
    assert player.is_playing is False

    # ---- Coordinate mapping helper sanity check ----
    norm_pt = map_screen_point_to_content_norm(
        screen_xy=(100 + 320 + 1280, 50 + 720),
        window_region={"left": 100, "top": 50, "width": 3200, "height": 1440},
        content_box=(320, 0, 2560, 1440),
    )
    assert norm_pt == (0.5, 0.5)
    db.close()


def test_bright_scene_without_subtitle_not_misclassified() -> None:
    """A bright daytime story screen with HUD but no dialog/subtitle must classify as UNKNOWN."""
    # Take real decision screenshot, copy only top HUD band onto a bright sky/street scene without borders
    dec = imread_unicode(DECISION_SHOT)
    bright = np.full_like(dec, (205, 210, 215))
    bright[: int(0.12 * dec.shape[0]), :] = dec[: int(0.12 * dec.shape[0]), :]
    # Put some white patches in the middle (like bright clouds/buildings)
    cv2.rectangle(bright, (350, 220), (650, 320), (245, 245, 245), -1)
    res = classify_scene(bright)
    assert res.kind == SceneKind.UNKNOWN


def test_3opt_silent_middle_option_preserves_index_alignment(tmp_path: Path) -> None:
    """When 3-option bar #2 is silent '……', clicking bar #3 must still map cleanly to index 2."""
    db = DatabaseManager(tmp_path / "opt3.db")
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(VoiceRegistryRepository(db))
    tts = _RecordingTtsClient(duration_s=0.15)
    player = SingleChannelAudioPlayer(headless=True)

    class _ThreeOptOcr:
        def __init__(self) -> None:
            self.idx = 0

        def recognize_crop(self, crop_bgr):
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            vals = ["你很了解罗德岛。", "……", "看来，维多利亚的大人物们对我们并不是一无所知。"]
            out = vals[self.idx % 3]
            self.idx += 1
            return out, 0.999

    engine = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_ThreeOptOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    dec3_img = imread_unicode(DECISION_3OPT_SHOT)
    npc_img = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134327.png")

    # Ready on 3-option screen -> middle '……' stored as "" placeholder keeping len == 3
    engine.process_frame(dec3_img, 0.00, cursor_norm=(0.50, 0.63))
    m_ready = engine.process_frame(dec3_img, 0.16, cursor_norm=(0.50, 0.63))
    assert m_ready.event_kind == "decision_ready"
    assert m_ready.decision_options == [
        "你很了解罗德岛。",
        "",
        "看来，维多利亚的大人物们对我们并不是一无所知。",
    ]

    # Click Bar 3 (y=0.63 inside [0.590, 0.675]) -> MUST speak Option 3!
    m_sel = engine.process_frame(npc_img, 0.40, cursor_norm=(0.50, 0.63))
    assert m_sel.event_kind == "decision_selected"
    assert m_sel.speaker == "博士"
    assert m_sel.text == "看来，维多利亚的大人物们对我们并不是一无所知。"
    assert len(tts.requests) == 1

    # Clicking silent Bar 2 (y=0.49 inside [0.452, 0.536]) stays politely silent (no TTS call!)
    engine2 = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_ThreeOptOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    engine2.process_frame(dec3_img, 0.00, cursor_norm=(0.50, 0.49))
    engine2.process_frame(dec3_img, 0.16, cursor_norm=(0.50, 0.49))
    m_silent = engine2.process_frame(npc_img, 0.40, cursor_norm=(0.50, 0.49))
    assert m_silent.event_kind == "none"
    assert len(tts.requests) == 1
    db.close()


def test_progressive_multiline_sticker_delta_and_pitch_black_dialog(tmp_path: Path) -> None:
    """Progressive [Sticker] only speaks newly appended lines; pitch-black bottom dialog classifies as NORMAL_DIALOG."""
    # 1. Pitch-black background with Story HUD + bottom white dialogue -> MUST classify as NORMAL_DIALOG
    real_dlg = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134327.png")
    black_dlg = np.zeros_like(real_dlg)
    h, w = black_dlg.shape[:2]
    black_dlg[: int(0.12 * h), :] = real_dlg[: int(0.12 * h), :]
    black_dlg[int(0.85 * h) :, :] = real_dlg[int(0.85 * h) :, :]
    res_black = classify_scene(black_dlg)
    assert res_black.mean_gray < 10.0
    assert res_black.kind == SceneKind.NORMAL_DIALOG

    # 2. Progressive 2-line [Sticker]: Line 1 settles -> Line 2 appends below -> speaks ONLY Line 2!
    db = DatabaseManager(tmp_path / "prog.db")
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(VoiceRegistryRepository(db))
    tts = _RecordingTtsClient(duration_s=0.10)
    player = SingleChannelAudioPlayer(headless=True)

    # Synthesize dark scene with Story HUD + crisp white character-like bars on Line 1 and Line 2
    base = np.full((576, 1024, 3), 35, dtype=np.uint8)
    hud_src = imread_unicode(SUBTITLE_SHOT)
    base[: int(0.12 * 576), :] = hud_src[: int(0.12 * 576), :]

    def _draw_fake_line(canvas: np.ndarray, y: int) -> None:
        # 12 character-sized white glyphs (14x16px, spacing 6px) with hollow strokes -> fill ~0.35
        for k in range(12):
            x = 260 + k * 20
            cv2.rectangle(canvas, (x, y), (x + 14, y + 16), (245, 245, 245), 2)

    frame_l1 = base.copy()
    _draw_fake_line(frame_l1, 210)
    frame_l12 = frame_l1.copy()
    _draw_fake_line(frame_l12, 265)

    class _ProgressiveCropOcr:
        def recognize_crop(self, crop_bgr):
            # Distinguish line 1 vs line 2 by simple call order per settled turn
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            return "", 0.0

    # Use real crop positions: return L1 for y near top, L2 for y lower
    class _PosAwareOcr:
        def __init__(self) -> None:
            self.call_idx = 0

        def recognize_crop(self, crop_bgr):
            # Line 1 is first box, Line 2 is second box
            if self.call_idx == 0:
                self.call_idx += 1
                return "域外方士有言，北境有大山，名璟。", 0.999
            if self.call_idx == 1:
                self.call_idx += 1
                return "域外方士有言，北境有大山，名璟。", 0.999
            self.call_idx += 1
            return "其方见千丈，高见千丈。", 0.999

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            return "", 0.0

    engine = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_PosAwareOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )

    assert classify_scene(frame_l1).kind == SceneKind.CENTER_SUBTITLE
    assert len(classify_scene(frame_l12).floating_line_boxes) == 2

    engine.process_frame(frame_l1, 0.00)
    m1 = engine.process_frame(frame_l1, 0.18)
    assert m1.event_kind == "settled" and m1.text == "域外方士有言，北境有大山，名璟。"

    engine.process_frame(frame_l12, 0.50)
    m2 = engine.process_frame(frame_l12, 0.68)
    assert m2.event_kind == "settled" and m2.text == "其方见千丈，高见千丈。"
    assert [r.text for r in tts.requests] == [
        "域外方士有言，北境有大山，名璟。",
        "其方见千丈，高见千丈。",
    ]
    db.close()


def test_single_option_doctor_speaks_immediately_without_click_and_hands_off(tmp_path: Path) -> None:
    """When Doctor has only 1 option, speak it immediately on appearance without waiting for click."""
    db = DatabaseManager(tmp_path / "opt1.db")
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(VoiceRegistryRepository(db))
    tts = _RecordingTtsClient(duration_s=0.35)
    player = SingleChannelAudioPlayer(headless=True)

    npc1_text = "这就是你声称的“为自己选择的责任”吗？"
    store.save_synthesized_audio(
        line_uuid="st_opt1__00000",
        stage_id="st_opt1",
        chapter_id="ch_opt1",
        line_index=0,
        speaker_norm=normalize_speaker("戈尔丁"),
        text_norm=normalize_text(npc1_text),
        content_hash=compute_content_hash(npc1_text, "zf_001", 0.0, 1.0),
        audio_bytes=_ogg_with_duration(0.25),
    )

    class _SingleOptOcr:
        def __init__(self, opt_text: str) -> None:
            self.opt_text = opt_text

        def recognize_crop(self, crop_bgr):
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            h, w = roi_bgr.shape[:2]
            if h < 60:
                return self.opt_text, 0.999
            if w > 600:
                return npc1_text, 0.999
            return "戈尔丁", 0.999

    dec1_img = imread_unicode(DECISION_1OPT_SHOT)
    npc1_img = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134327.png")

    # 1. Single option appears -> speaks IMMEDIATELY on decision_ready (NO click required!)
    engine = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_SingleOptOcr("这么说，你是某位大公爵的人。"),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    assert engine.process_frame(dec1_img, 0.00).event_kind == "none"
    m_ready = engine.process_frame(dec1_img, 0.16)
    assert m_ready.event_kind == "decision_ready"
    assert m_ready.speaker == "博士"
    assert m_ready.text == "这么说，你是某位大公爵的人。"
    assert len(tts.requests) == 1
    assert tts.requests[0].voice_params.base_voice_id == OPERATOR_PRESETS["博士"].base_voice_id
    doc_source = player.current_source
    assert player.is_playing is True

    # 2. Player clicks the single option while Doctor is still speaking -> NO duplicate TTS, seamless handoff!
    m_click = engine.process_frame(npc1_img, 0.22, cursor_norm=(0.50, 0.49))
    assert m_click.event_kind == "none"
    assert len(tts.requests) == 1  # Zero duplicate playback!
    assert player.current_source == doc_source

    # 3. Following NPC line settles while Doctor is still speaking -> queues and auto-plays after Doctor finishes!
    m_npc = engine.process_frame(npc1_img, 0.38, cursor_norm=(0.50, 0.49))
    assert m_npc.event_kind == "settled"
    assert m_npc.queued_after_doctor is True
    deadline = time.perf_counter() + 1.2
    while time.perf_counter() < deadline and player.current_source == doc_source:
        time.sleep(0.02)
    assert "st_opt1__00000" in player.current_source
    assert player.is_playing is True
    player.stop()

    # 4. Clicking top HUD (跳过 at y=0.07) while single-option Doctor is playing immediately stops audio!
    engine_skip = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_SingleOptOcr("这么说，你是某位大公爵的人。"),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    engine_skip.process_frame(dec1_img, 0.00)
    engine_skip.process_frame(dec1_img, 0.16)  # plays from disk cache immediately
    assert player.is_playing is True
    m_skip = engine_skip.process_frame(npc1_img, 0.22, cursor_norm=(0.92, 0.07))
    assert m_skip.event_kind == "changed"
    assert player.is_playing is False

    # 5. Silent single option ('……') stays politely silent
    before_calls = len(tts.requests)
    engine_silent = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_SingleOptOcr("……"),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    engine_silent.process_frame(dec1_img, 0.00)
    m_sil = engine_silent.process_frame(dec1_img, 0.16)
    assert m_sil.event_kind == "decision_ready" and m_sil.text == ""
    assert len(tts.requests) == before_calls
    assert player.is_playing is False
    db.close()


def test_long_multiline_dialog_p90_clean_nav_filter_and_async_vlm(tmp_path: Path) -> None:
    """Verify: (1) dense 3-line white dialogue is NOT dropped by dlg_bg_p90, (2) lobby nav bar &
    stray single-char artifacts are rejected, and (3) async VLM refines gender without blocking live TTS."""
    # 1. Long 3-line dialogue with ~18% pure white pixels in bottom strip -> raw p90=255, p90_clean~25!
    base_dlg = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134425.png").copy()
    h, w = base_dlg.shape[:2]
    # Clear old text area and draw 3 dense rows of realistic 2px character strokes (raw p90=255, ratio~0.18)
    base_dlg[int(0.87 * h) :, int(0.29 * w) : int(0.88 * w)] = (5, 5, 5)
    for row_y in (int(0.880 * h), int(0.920 * h), int(0.958 * h)):
        for cx in range(int(0.30 * w), int(0.86 * w), int(0.020 * w)):
            cv2.rectangle(base_dlg, (cx, row_y), (cx + int(0.014 * w), row_y + int(0.022 * h)), (255, 255, 255), 2)
    assert classify_scene(base_dlg).kind == SceneKind.NORMAL_DIALOG

    # 2. Non-story Arknights quick-navigation drawer ('终端/基建/档案/干员/首页') & stray '1' / 'X' rejected
    db = DatabaseManager(tmp_path / "filt.db")
    store = CacheStore(db, tmp_path / "cache")
    repo = VoiceRegistryRepository(db)

    class _SlowFemaleVlm:
        enabled = True
        calls = 0

        def analyze_sprite(self, image_bgr, display_name: str = ""):
            from arknights_voice.routing.vlm_stub import VlmSpriteAttributes

            self.calls += 1
            time.sleep(0.05)
            return VlmSpriteAttributes(gender="female", masked_or_silhouette=False)

    vlm = _SlowFemaleVlm()
    router = VoiceRouter(repo, vlm_analyzer=vlm)
    tts = _RecordingTtsClient(duration_s=0.10)
    player = SingleChannelAudioPlayer(headless=True)

    # First check non-story nav UI rejection & stray '1' rejection on floating subtitle
    sub_img = imread_unicode(SUBTITLE_SHOT)

    class _NavNoiseOcr:
        def __init__(self, mode: str) -> None:
            self.mode = mode

        def recognize_crop(self, crop_bgr):
            if self.mode == "nav":
                return "终端 基建 档案 干员 首页", 0.99
            if self.mode == "one":
                return "1", 0.99
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            if self.mode == "stray_x":
                return ("X", 0.99) if roi_bgr.shape[1] > 600 else ("", 0.0)
            return "", 0.0

    for noise_mode in ("nav", "one"):
        eng = CompanionEngine(
            watcher=NormalDialogWatcher(debounce_ms=150.0),
            ocr=_NavNoiseOcr(noise_mode),
            matcher=CursorCacheMatcher(store),
            cache_store=store,
            router=router,
            player=player,
            tts_client=tts,
        )
        eng.process_frame(sub_img, 0.00)
        eng.process_frame(sub_img, 0.18)
    assert len(tts.requests) == 0

    # Stray 'X' on normal_dialog without speaker rejected
    eng_x = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_NavNoiseOcr("stray_x"),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )
    eng_x.process_frame(base_dlg, 0.00)
    eng_x.process_frame(base_dlg, 0.18)
    assert len(tts.requests) == 0

    # 3. Async VLM refinement on unknown live NPC returns immediately (<50ms) and corrects gender in background
    # Force an unknown-gender name that hashes initially to male (if it happens to hash female, verify still non-blocking)
    t0 = time.perf_counter()
    dec = router.route(
        display_name="陌生测试角色甲",
        sprite_id="",
        scene_kind=SceneKind.NORMAL_DIALOG,
        frame_bgr=base_dlg,
        allow_blocking_vlm=False,
        on_async_voice_refined=store.invalidate_speaker_lines,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 40.0  # Returned immediately without waiting for 50ms VLM!
    deadline = time.perf_counter() + 1.0
    while time.perf_counter() < deadline and vlm.calls == 0:
        time.sleep(0.01)
    time.sleep(0.08)
    assert vlm.calls == 1
    updated_entry = repo.get("陌生测试角色甲", "")
    assert updated_entry is not None and updated_entry.base_voice_id.startswith("zf_")
    db.close()


def test_consecutive_doctor_options_same_layout_and_chained_handoff(tmp_path: Path) -> None:
    """Back-to-back Doctor options (same box position, zero blank frame) must BOTH be spoken."""
    db = DatabaseManager(tmp_path / "consec.db")
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(VoiceRegistryRepository(db))
    tts = _RecordingTtsClient(duration_s=0.25)
    player = SingleChannelAudioPlayer(headless=True)

    # Create two distinct 1-option frames sharing the EXACT SAME option bar position [0.451, 0.536]
    opt_a = imread_unicode(DECISION_1OPT_SHOT).copy()
    opt_b = opt_a.copy()
    h, w = opt_b.shape[:2]
    # Replace text pixels inside the bar of opt_b with a different white glyph pattern (same dark bar interior!)
    opt_b[int(0.470 * h) : int(0.518 * h), int(0.28 * w) : int(0.72 * w)] = (38, 38, 38)
    for cx in range(int(0.32 * w), int(0.68 * w), int(0.025 * w)):
        cv2.rectangle(opt_b, (cx, int(0.480 * h)), (cx + int(0.015 * w), int(0.506 * h)), (245, 245, 245), 2)

    class _ConsecOcr:
        def __init__(self) -> None:
            self.calls = 0

        def recognize_crop(self, crop_bgr):
            return "", 0.0

        def recognize_region_from_mask(self, roi_bgr, fg_mask):
            texts = ["这么说，你是某位大公爵的人。", "那我们接下来该怎么办？"]
            out = texts[min(self.calls, len(texts) - 1)]
            self.calls += 1
            return out, 0.999

    engine = CompanionEngine(
        watcher=NormalDialogWatcher(debounce_ms=150.0),
        ocr=_ConsecOcr(),
        matcher=CursorCacheMatcher(store),
        cache_store=store,
        router=router,
        player=player,
        tts_client=tts,
    )

    # 1. Option A appears & settles -> Doctor immediately reads Option A!
    engine.process_frame(opt_a, 0.00)
    m_a = engine.process_frame(opt_a, 0.16)
    assert m_a.event_kind == "decision_ready" and m_a.text == "这么说，你是某位大公爵的人。"
    assert len(tts.requests) == 1
    src_a = player.current_source
    assert player.is_playing is True

    # 2. Direct jump to Option B (same box Y, zero blank frames!) while Option A is STILL playing:
    #    - Frame at 0.22s detects text mutation -> consumes Option A without duplicating
    #    - Frame at 0.38s settles Option B -> queues Option B seamlessly behind Option A!
    m_sw = engine.process_frame(opt_b, 0.22, cursor_norm=(0.50, 0.49))
    assert m_sw.event_kind == "none"
    assert len(tts.requests) == 1  # No duplicate of A!

    m_b = engine.process_frame(opt_b, 0.38, cursor_norm=(0.50, 0.49))
    assert m_b.event_kind == "decision_ready" and m_b.text == "那我们接下来该怎么办？"
    assert len(tts.requests) == 2
    assert m_b.queued_after_doctor is True

    # Wait for Option A (250ms) to finish -> Option B MUST automatically start playing!
    deadline = time.perf_counter() + 1.2
    while time.perf_counter() < deadline and player.current_source == src_a:
        time.sleep(0.02)
    assert player.current_source != src_a and "live_" in player.current_source
    assert player.is_playing is True
    player.stop()
    db.close()
