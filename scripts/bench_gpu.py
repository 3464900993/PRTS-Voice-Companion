"""GPU benchmark script for both Kokoro-82M (.venv-tts) and PaddleOCR (.venv-main)."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from arknights_voice.shared.config import DEFAULT_WORKBENCH, AppConfig


def bench_tts() -> None:
    from tts_backend.kokoro_adapter import KokoroAdapter

    t0 = time.perf_counter()
    adapter = KokoroAdapter(str(AppConfig().kokoro_dir), device_mode="auto")
    adapter.warmup()
    load_s = time.perf_counter() - t0
    print("TTS Health:", json.dumps(adapter.get_health_info(), ensure_ascii=False))
    print(f"TTS Warmup+Load: {load_s:.2f}s")

    samples = [
        ("20字女声", "博士，这就是你声称的为自己选择的责任吗？", "zf_001", 1.0),
        ("20字混音+加速", "整合运动已经突破外围防线，所有干员立刻就位！", "zf_001:0.70+zf_002:0.30", 1.08),
        ("35字长句", "罗德岛的使命从来不是毁灭任何一方，而是在这片大地上寻找能够活下去的可能。", "zm_010", 0.98),
    ]
    for label, text, vid, spd in samples:
        ts = time.perf_counter()
        ogg, dur_ms, sr = adapter.synthesize_ogg(text, vid, spd)
        elapsed_ms = (time.perf_counter() - ts) * 1000.0
        rtf = (elapsed_ms / 1000.0) / max(0.01, dur_ms / 1000.0)
        print(
            json.dumps(
                {
                    "label": label,
                    "device": adapter.device,
                    "elapsed_ms": round(elapsed_ms, 1),
                    "audio_dur_ms": dur_ms,
                    "rtf": round(rtf, 3),
                    "ogg_kb": round(len(ogg) / 1024, 1),
                    "vram_mb": adapter.get_vram_mb(),
                },
                ensure_ascii=False,
            )
        )

    # Verify /api/v1/unload releases VRAM and next call reloads cleanly
    vram_before = adapter.get_vram_mb()
    adapter.unload()
    vram_after = adapter.get_vram_mb()
    ogg2, _, _ = adapter.synthesize_ogg("重新唤醒测试。", "zf_001", 1.0)
    print(f"VRAM unload check: before={vram_before}MB -> after={vram_after}MB -> reload OK ({len(ogg2)} bytes)")


def bench_ocr() -> None:
    from arknights_voice.vision.capture import extract_content_16_9, imread_unicode
    from arknights_voice.vision.ocr_engine import PaddleOcrEngine
    from arknights_voice.vision.scene_classifier import (
        NORMAL_BODY_ROI,
        NORMAL_NAME_ROI,
        build_body_white_mask,
        build_speaker_gray_mask,
        crop_norm,
    )

    cfg = AppConfig()
    media_pc = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图"))) / "pc版"
    ocr = PaddleOcrEngine(
        rec_model_dir=cfg.paddle_rec_dir,
        device_mode="auto",
    )
    shots = [
        media_pc / "Screenshot_20261210134327.png",
        media_pc / "Screenshot_20261210134415.png",
        media_pc / "Screenshot_20261210134425.png",
    ]
    # Warmup
    img0, _ = extract_content_16_9(imread_unicode(shots[0]))
    body0 = crop_norm(img0, NORMAL_BODY_ROI)
    _ = ocr.recognize_region_from_mask(body0, build_body_white_mask(body0))
    print(f"OCR active_device={ocr.active_device}, fallback_reason={ocr.fallback_reason!r}")

    for p in shots:
        img, _ = extract_content_16_9(imread_unicode(p))
        body = crop_norm(img, NORMAL_BODY_ROI)
        name = crop_norm(img, NORMAL_NAME_ROI)
        t0 = time.perf_counter()
        sp, _ = ocr.recognize_region_from_mask(name, build_speaker_gray_mask(name))
        t1 = time.perf_counter()
        txt, _ = ocr.recognize_region_from_mask(body, build_body_white_mask(body))
        t2 = time.perf_counter()
        print(
            json.dumps(
                {
                    "shot": p.name,
                    "device": ocr.active_device,
                    "speaker": sp,
                    "text": txt,
                    "name_ms": round((t1 - t0) * 1000.0, 1),
                    "body_ms": round((t2 - t1) * 1000.0, 1),
                    "total_ms": round((t2 - t0) * 1000.0, 1),
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "tts"
    if mode == "tts":
        bench_tts()
    else:
        bench_ocr()
