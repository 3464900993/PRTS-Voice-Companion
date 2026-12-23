"""Phase 0 benchmark for Kokoro-82M v1.1-zh on local CPU.

Verifies:
1. Offline loading of local weights (kokoro-v1_1-zh.pth + config.json + voices/*.pt)
2. 20-char Chinese sentence CPU synthesis latency (target <= 1.5s)
3. Voice Blending (weighted linear combination of two .pt voice tensors) + native speed
4. OGG Vorbis encoding latency and size via soundfile
"""
from __future__ import annotations

import io
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from kokoro import KModel, KPipeline


import sys
SRC = Path(__file__).resolve().parent.parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
from arknights_voice.shared.config import AppConfig

MODEL_DIR = AppConfig().kokoro_dir
VOICES_DIR = MODEL_DIR / "voices"
SAMPLE_RATE = 24000


def main() -> None:
    t0 = time.perf_counter()
    print(f"PyTorch: {torch.__version__}, CPU threads: {torch.get_num_threads()}")

    # Offline local load (no HuggingFace network requests)
    model = KModel(
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        config=str(MODEL_DIR / "config.json"),
        model=str(MODEL_DIR / "kokoro-v1_1-zh.pth"),
    ).to("cpu").eval()
    pipeline = KPipeline(
        lang_code="z",
        repo_id="hexgrad/Kokoro-82M-v1.1-zh",
        model=model,
    )
    load_s = time.perf_counter() - t0
    print(f"Model load time: {load_s:.3f}s")

    # Verify voice inventory
    voice_files = sorted(VOICES_DIR.glob("*.pt"))
    zf = [v.stem for v in voice_files if v.stem.startswith("zf_")]
    zm = [v.stem for v in voice_files if v.stem.startswith("zm_")]
    print(f"Voices found: total={len(voice_files)}, zf={len(zf)}, zm={len(zm)}")

    # Pre-load two voices and construct a blended voice tensor
    v_f1 = torch.load(VOICES_DIR / "zf_001.pt", weights_only=True)
    v_f2 = torch.load(VOICES_DIR / "zf_002.pt", weights_only=True)
    v_m1 = torch.load(VOICES_DIR / "zm_010.pt", weights_only=True)
    v_blend = 0.7 * v_f1 + 0.3 * v_f2

    # Warmup (initializes jieba/pypinyin G2P & JIT/CPU caches)
    tw0 = time.perf_counter()
    _ = [r.audio for r in pipeline("测试预热句子。", voice=v_f1, speed=1.0)]
    print(f"Warmup time: {time.perf_counter() - tw0:.3f}s")

    test_cases = [
        ("20字女声基准", "博士，这就是你声称的为自己选择的责任吗？", v_f1, 1.0),
        ("20字男声基准", "是的，我们正在滑向那个深渊，战争已经开始了。", v_m1, 1.0),
        ("20字混音+加速", "整合运动已经突破外围防线，所有干员立刻就位！", v_blend, 1.08),
        ("长句35字", "罗德岛的使命从来不是毁灭任何一方，而是在这片大地上寻找能够活下去的可能。", v_f1, 0.96),
    ]

    results = []
    for label, text, voice_tensor, speed in test_cases:
        ts = time.perf_counter()
        chunks = []
        for res in pipeline(text, voice=voice_tensor, speed=speed):
            if res.audio is not None:
                chunks.append(res.audio.cpu().numpy() if isinstance(res.audio, torch.Tensor) else np.asarray(res.audio))
        audio = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        synth_s = time.perf_counter() - ts

        te = time.perf_counter()
        buf = io.BytesIO()
        sf.write(buf, audio, SAMPLE_RATE, format="OGG", subtype="VORBIS")
        ogg_bytes = buf.getvalue()
        enc_s = time.perf_counter() - te

        dur_s = len(audio) / SAMPLE_RATE
        rtf = synth_s / dur_s if dur_s > 0 else 0.0
        row = {
            "label": label,
            "chars": len(text),
            "synth_ms": round(synth_s * 1000, 1),
            "ogg_encode_ms": round(enc_s * 1000, 1),
            "total_ms": round((synth_s + enc_s) * 1000, 1),
            "audio_dur_s": round(dur_s, 2),
            "rtf": round(rtf, 3),
            "ogg_kb": round(len(ogg_bytes) / 1024, 1),
        }
        results.append(row)
        print(json.dumps(row, ensure_ascii=False))

    out_path = Path(__file__).parent / "bench_kokoro_report.json"
    out_path.write_text(json.dumps({"load_s": round(load_s, 3), "results": results}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved report to: {out_path}")


if __name__ == "__main__":
    main()
