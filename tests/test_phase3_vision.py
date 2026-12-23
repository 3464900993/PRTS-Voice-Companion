"""Phase 3 vision tests: 12 real screenshots, PC & mobile MP4 replay, anti-VFX debounce, blue option filter."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pytest

from arknights_voice.shared.config import DEFAULT_WORKBENCH
from arknights_voice.shared.models import SceneKind
from arknights_voice.vision.capture import VideoFrameSource, extract_content_16_9, imread_unicode
from arknights_voice.vision.dialog_watcher import NormalDialogWatcher
from arknights_voice.vision.log_scraper import LogVisualScraper
from arknights_voice.vision.scene_classifier import classify_scene


MEDIA_ROOT = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图")))
EXTRA_MEDIA_DIR = Path(os.environ.get("PRTS_TEST_EXTRA_MEDIA_DIR", "")) if os.environ.get("PRTS_TEST_EXTRA_MEDIA_DIR") else None


class _StubOcr:
    def __init__(self) -> None:
        self.calls = 0

    def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
        self.calls += 1
        return f"文本_{self.calls}", 0.99

    def recognize_region_from_mask(self, roi_bgr: np.ndarray, fg_mask: np.ndarray) -> tuple[str, float]:
        self.calls += 1
        return f"行_{self.calls}", 0.99


def test_scene_classifier_12_real_screenshots() -> None:
    expected = {
        "pc版/Screenshot_20261210134327.png": SceneKind.NORMAL_DIALOG,
        "pc版/Screenshot_20261210134415.png": SceneKind.NORMAL_DIALOG,
        "pc版/Screenshot_20261210134425.png": SceneKind.NORMAL_DIALOG,
        "pc版/Screenshot_20261210134438.png": SceneKind.LOG_SCREEN,
        "pc版/Screenshot_20261210134448.png": SceneKind.LOG_SCREEN,
        "pc版/Screenshot_20261210134456.png": SceneKind.LOG_SCREEN,
        "手机版/Screenshot_2026-12-10-13-56-57-295_com.hypergryph.arknights.jpg": SceneKind.NORMAL_DIALOG,
        "手机版/Screenshot_2026-12-10-13-57-00-005_com.hypergryph.arknights.jpg": SceneKind.NORMAL_DIALOG,
        "手机版/Screenshot_2026-12-10-13-57-02-111_com.hypergryph.arknights.jpg": SceneKind.NORMAL_DIALOG,
        "手机版/Screenshot_2026-12-10-13-57-05-811_com.hypergryph.arknights.jpg": SceneKind.LOG_SCREEN,
        "手机版/Screenshot_2026-12-10-13-57-08-264_com.hypergryph.arknights.jpg": SceneKind.LOG_SCREEN,
        "手机版/Screenshot_2026-12-10-13-57-11-451_com.hypergryph.arknights.jpg": SceneKind.LOG_SCREEN,
    }
    for rel, want in expected.items():
        img = imread_unicode(MEDIA_ROOT / rel)
        content, box = extract_content_16_9(img)
        if rel.startswith("手机版"):
            assert box == (320, 0, 2560, 1440)
        else:
            assert box == (0, 0, 1920, 1080)
        res = classify_scene(content)
        assert res.kind == want, f"{rel}: got {res.kind} ({res}), want {want}"


def test_dialog_watcher_anti_vfx_and_rapid_skip() -> None:
    img1 = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134327.png")
    img2 = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134415.png")
    img3 = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134425.png")

    watcher = NormalDialogWatcher(debounce_ms=150.0)

    # 1. Inject simulated rain/snow particles (bright semi-translucent streaks V<=180, colored or moving)
    #    BEHIND the foreground white text + blinking bright white box in bottom-right corner (x > 0.90W)!
    settled_count = 0
    rng = np.random.default_rng(42)
    orig_hsv = cv2.cvtColor(img1, cv2.COLOR_BGR2HSV)
    orig_white_text = (orig_hsv[:, :, 2] >= 200) & (orig_hsv[:, :, 1] <= 40)
    for step in range(12):  # 12 frames @ 30fps = 400ms
        t = step / 30.0
        frame = img1.copy()
        h, w = frame.shape[:2]
        # Draw colored/medium-brightness rain/snow VFX behind dialog box (V <= 180 or S >= 60)
        vfx = frame.copy()
        for _ in range(40):
            rx = int(rng.integers(int(0.28 * w), int(0.88 * w)))
            ry = int(rng.integers(int(0.85 * h), int(0.98 * h)))
            cv2.line(vfx, (rx, ry), (rx + 4, ry + 10), (180, 140, 80), 2)
        # Composite foreground white text on top of background VFX (exact game render order)
        frame = np.where(orig_white_text[:, :, None], img1, vfx)
        # Blinking bright white continue triangle in bottom-right excluded zone (x > 0.90W)
        if step % 2 == 0:
            cv2.rectangle(frame, (int(0.91 * w), int(0.91 * h)), (int(0.95 * w), int(0.95 * h)), (255, 255, 255), -1)

        ev = watcher.update(frame, timestamp_s=t)
        if step >= 1:
            assert ev.kind != "changed", f"VFX or blinking corner caused false mutation at step {step}"
        if ev.kind == "settled":
            settled_count += 1
    assert settled_count == 1  # Emitted exactly once after 150ms despite rain + blinking corner!

    # 2. Rapid Skip (< 150ms between page flips): MUST fire 'changed' and ZERO 'settled'!
    skip_settled = 0
    skip_changed = 0
    seq = [img1, img2, img3, img1, img2, img3]
    for i, fr in enumerate(seq):
        ev = watcher.update(fr, timestamp_s=1.0 + i * 0.08)  # 80ms interval (< 150ms)
        if ev.kind == "changed":
            skip_changed += 1
        elif ev.kind == "settled":
            skip_settled += 1
    assert skip_changed >= 5
    assert skip_settled == 0  # Zero voice triggers during rapid skip!

    # 3. Stop skipping on img3 -> settles cleanly once 150ms passes
    ev_settle = watcher.update(img3, timestamp_s=1.0 + 5 * 0.08 + 0.16)
    assert ev_settle.kind == "settled"


def test_log_scraper_pc_video_state_machine_and_blue_filter() -> None:
    pc_mp4 = MEDIA_ROOT / "pc版" / "屏幕录制 2026-12-10 142106.mp4"
    stub_ocr = _StubOcr()
    scraper = LogVisualScraper(ocr=stub_ocr, motion_diff_thresh=2.0, stable_ms=100.0)
    src = VideoFrameSource(pc_mp4)

    states_by_window: dict[str, set[str]] = {
        "at_bottom_1": set(),   # 28.5 - 29.8s
        "scrolled_up_1": set(), # 31.3 - 34.5s
        "at_bottom_2": set(),   # 35.6 - 40.3s
        "scrolled_up_2": set(), # 42.0 - 44.5s
    }
    scrolling_ocr_triggers = 0
    saw_scrolling = False

    for t, frame in src.iter_frames(start_s=28.0, end_s=44.8, stride=1):
        res = scraper.process_frame(frame, timestamp_s=t, run_ocr=True)
        if res.state == "scrolling":
            saw_scrolling = True
            if res.ocr_triggered:
                scrolling_ocr_triggers += 1
        if 28.5 <= t <= 29.8:
            states_by_window["at_bottom_1"].add(res.state)
        elif 31.3 <= t <= 34.5:
            states_by_window["scrolled_up_1"].add(res.state)
        elif 35.6 <= t <= 40.3:
            states_by_window["at_bottom_2"].add(res.state)
        elif 42.0 <= t <= 44.5:
            states_by_window["scrolled_up_2"].add(res.state)

    assert saw_scrolling, "Expected scrolling state during 30.4s / 41.1s drag"
    assert scrolling_ocr_triggers == 0, "OCR must NEVER fire during scrolling"
    assert "at_bottom" in states_by_window["at_bottom_1"]
    assert "scrolled_up" in states_by_window["scrolled_up_1"]
    assert "at_bottom" in states_by_window["at_bottom_2"]
    assert "scrolled_up" in states_by_window["scrolled_up_2"]


def test_log_scraper_mobile_video_state_machine() -> None:
    mob_mp4 = MEDIA_ROOT / "手机版" / "1.mp4"
    scraper = LogVisualScraper(ocr=_StubOcr(), motion_diff_thresh=2.0, stable_ms=100.0)
    src = VideoFrameSource(mob_mp4)

    saw_at_bottom_before = False
    saw_scrolling = False
    saw_scrolled_up = False
    saw_at_bottom_after = False

    # Mobile is 90fps -> stride=3 gives ~30fps
    for t, frame in src.iter_frames(start_s=0.0, end_s=13.0, stride=3):
        res = scraper.process_frame(frame, timestamp_s=t, run_ocr=False)
        if t <= 5.5 and res.state == "at_bottom":
            saw_at_bottom_before = True
        if 5.8 <= t <= 6.5 and res.state == "scrolling":
            saw_scrolling = True
        if 6.5 <= t <= 8.2 and res.state == "scrolled_up":
            saw_scrolled_up = True
        if t >= 9.0 and res.state == "at_bottom":
            saw_at_bottom_after = True

    assert saw_at_bottom_before
    assert saw_scrolling
    assert saw_scrolled_up
    assert saw_at_bottom_after


def test_blue_option_row_filter_synthetic() -> None:
    # Build synthetic HSV patches matching Appendix A.4 blue option row (H=108, S=180, V=200)
    row_hsv = np.zeros((40, 400, 3), dtype=np.uint8)
    row_hsv[10:30, 20:160] = (108, 180, 200)  # Blue option text (no blue ▶!)
    marker_hsv = np.zeros((40, 40, 3), dtype=np.uint8)
    assert LogVisualScraper._is_blue_option_row(row_hsv, marker_hsv) is True

    # Normal white dialogue text MUST NOT be rejected
    white_hsv = np.zeros((40, 400, 3), dtype=np.uint8)
    white_hsv[10:30, 20:260] = (0, 5, 240)
    assert LogVisualScraper._is_blue_option_row(white_hsv, marker_hsv) is False


def test_non_story_desktop_and_lobby_screens_rejected() -> None:
    # 1. Bright desktop / white browser window
    browser = np.full((1080, 1920, 3), 245, dtype=np.uint8)
    cv2.putText(browser, "Hello desktop", (600, 960), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 20, 20), 2)
    assert classify_scene(browser).kind == SceneKind.UNKNOWN

    # 2. Dark-mode IDE / terminal / chat window with white text at the bottom (no Arknights Story HUD!)
    dark_ide = np.full((1080, 1920, 3), 30, dtype=np.uint8)
    # Put bright white text strokes in the exact bottom dialogue ROI
    for x in range(600, 1400, 20):
        cv2.rectangle(dark_ide, (x, 950), (x + 10, 980), (255, 255, 255), -1)
    res_ide = classify_scene(dark_ide)
    assert res_ide.has_story_hud is False
    assert res_ide.kind == SceneKind.UNKNOWN

    # 3. Colorful Arknights lobby / combat screen (bright bottom menu bar, no top-left 3 story icons)
    lobby = np.full((1080, 1920, 3), (90, 80, 70), dtype=np.uint8)
    lobby[900:1080, :] = (160, 155, 150)
    for x in range(600, 1300, 30):
        cv2.rectangle(lobby, (x, 945), (x + 12, 975), (255, 255, 255), -1)
    assert classify_scene(lobby).kind == SceneKind.UNKNOWN


def test_log_scraper_wrapped_lines_vs_standalone_narration_and_cursor_stripping() -> None:
    """Wrapped continuation lines (gap ~0.016H) MUST merge into the previous speaker;
    standalone narration rows (gap ~0.054H) MUST remain speaker=''; cursor blobs MUST be stripped;
    static Log frames MUST trigger OCR at most once.
    """
    from arknights_voice.shared.config import AppConfig
    from arknights_voice.vision.ocr_engine import PaddleOcrEngine

    # 1. Self-contained synthetic Log frame with 1 wrapped 2-line entry + 1 standalone narration + white cursor blob
    base_log = imread_unicode(MEDIA_ROOT / "pc版/Screenshot_20261210134438.png")
    h, w = base_log.shape[:2]
    synth = base_log.copy()
    # Wipe name & body columns in safe+peek zone while preserving Story HUD and yellow ▶ marker column [0.19..0.22W]
    synth[int(0.08 * h) : int(0.86 * h), int(0.03 * w) : int(0.19 * w)] = (12, 12, 12)
    synth[int(0.08 * h) : int(0.86 * h), int(0.222 * w) : int(0.96 * w)] = (12, 12, 12)

    def _draw_glyph_row(y1_n: float, y2_n: float, x1_n: float, x2_n: float, color: tuple[int, int, int]) -> None:
        y1, y2 = int(y1_n * h), int(y2_n * h)
        gw = max(8, int(0.014 * w))
        step = max(12, int(0.020 * w))
        for x in range(int(x1_n * w), int(x2_n * w), step):
            cv2.rectangle(synth, (x, y1), (min(x + gw, int(x2_n * w)), y2), color, -1)

    # Entry 1: speaker + 2 tightly wrapped lines (gap = 0.016H)
    _draw_glyph_row(0.240, 0.265, 0.09, 0.17, (170, 170, 170))
    _draw_glyph_row(0.240, 0.265, 0.24, 0.92, (240, 240, 240))
    _draw_glyph_row(0.281, 0.306, 0.24, 0.38, (240, 240, 240))
    # Entry 2: standalone narration (no speaker, paragraph gap = 0.054H)
    _draw_glyph_row(0.360, 0.385, 0.24, 0.62, (240, 240, 240))
    # Entry 3: stacked Doctor 【...】 options (no speaker, paragraph gap = 0.054H)
    _draw_glyph_row(0.440, 0.465, 0.24, 0.56, (240, 240, 240))
    # Large solid white cursor blob (0.060H tall) at bottom right -> MUST be stripped
    cv2.rectangle(synth, (int(0.74 * w), int(0.62 * h)), (int(0.79 * w), int(0.68 * h)), (255, 255, 255), -1)

    class _ZoneStubOcr:
        def __init__(self) -> None:
            self.body_texts = ["第一行前半句", "第二行续句。", "独立旁白内容。", "【……】【我们只能赌一把。】"]
            self.bi = 0

        def recognize_crop(self, crop_bgr: np.ndarray) -> tuple[str, float]:
            return "stub", 0.99

        def recognize_region_from_mask(self, roi_bgr: np.ndarray, fg_mask: np.ndarray) -> tuple[str, float]:
            if roi_bgr.shape[1] < int(0.25 * w):
                return "莱托中校", 0.99
            txt = self.body_texts[min(self.bi, len(self.body_texts) - 1)]
            self.bi += 1
            return txt, 0.99

    sc = LogVisualScraper(ocr=_ZoneStubOcr(), motion_diff_thresh=2.0, stable_ms=60.0)
    sc.process_frame(synth, timestamp_s=0.0, run_ocr=True)
    res = sc.process_frame(synth, timestamp_s=0.10, run_ocr=True)
    assert res.ocr_triggered is True
    assert len(res.new_lines) == 3
    assert res.new_lines[0].speaker == "莱托中校"
    assert res.new_lines[0].text == "第一行前半句第二行续句。"
    assert res.new_lines[1].speaker == ""
    assert res.new_lines[1].text == "独立旁白内容。"
    assert res.new_lines[2].speaker == "博士"
    assert res.new_lines[2].text == "我们只能赌一把。"

    # 20 more static frames -> zero extra OCR / zero duplicate lines
    for i in range(1, 21):
        rk = sc.process_frame(synth, timestamp_s=0.15 + i / 15.0, run_ocr=True)
        assert rk.ocr_triggered is False
        assert rk.new_lines == []

    # 2. Optional real GPU OCR check on extra Log screenshots when provided via PRTS_TEST_EXTRA_MEDIA_DIR
    p_wrap = (EXTRA_MEDIA_DIR / "log_wrap.jpg") if EXTRA_MEDIA_DIR else Path("__missing__")
    p_narr = (EXTRA_MEDIA_DIR / "log_narr.jpg") if EXTRA_MEDIA_DIR else Path("__missing__")
    cfg = AppConfig()
    if p_wrap.is_file() and p_narr.is_file() and cfg.paddle_det_dir.is_dir():
        ocr = PaddleOcrEngine(det_model_dir=cfg.paddle_det_dir, rec_model_dir=cfg.paddle_rec_dir, device_mode="auto")

        img_wrap = imread_unicode(p_wrap)
        sc_w = LogVisualScraper(ocr=ocr, motion_diff_thresh=2.0, stable_ms=100.0)
        sc_w.process_frame(img_wrap, timestamp_s=0.0, run_ocr=True)
        rw = sc_w.process_frame(img_wrap, timestamp_s=0.15, run_ocr=True)
        assert rw.state == "at_bottom"
        assert len(rw.new_lines) == 4
        assert all(ln.speaker == "莱托中校" for ln in rw.new_lines)
        assert "如此辉煌的奇迹" in rw.new_lines[1].text
        assert "它们的结局何其相似" in rw.new_lines[2].text
        assert rw.new_lines[3].is_current is True

        img_narr = imread_unicode(p_narr)
        sc_n = LogVisualScraper(ocr=ocr, motion_diff_thresh=2.0, stable_ms=100.0)
        sc_n.process_frame(img_narr, timestamp_s=0.0, run_ocr=True)
        rn = sc_n.process_frame(img_narr, timestamp_s=0.15, run_ocr=True)
        assert rn.state == "scrolled_up"
        narration_texts = [ln.text for ln in rn.new_lines if ln.speaker == ""]
        assert any("前进三百米" in t for t in narration_texts)
        assert any("快速通过这里" in t for t in narration_texts)
        assert any(ln.speaker == "推进之王" and "是谁" in ln.text for ln in rn.new_lines)
