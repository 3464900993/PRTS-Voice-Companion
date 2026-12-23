"""TTS Backend tests (run in .venv-tts): FastAPI contract + real Kokoro voice blending."""
from __future__ import annotations

import asyncio
import io
from pathlib import Path

import httpx
import numpy as np
import soundfile as sf

from tts_backend.kokoro_adapter import KokoroAdapter
from tts_backend.server import create_app


def _make_ogg_bytes(duration_s: float = 0.2, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    audio = 0.1 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(buf, audio, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


class FakeAdapter:
    def __init__(self) -> None:
        self.engine_name = "fake-kokoro"
        self.device = "cpu"
        self._ogg = _make_ogg_bytes()

    def list_voices(self) -> list[dict[str, str]]:
        return [{"id": "zf_001", "gender": "female", "lang": "zh"}]

    def synthesize_ogg(self, text: str, base_voice_id: str, speed_ratio: float = 1.0) -> tuple[bytes, int, int]:
        if base_voice_id == "bad_voice":
            raise ValueError("Unknown voice id: bad_voice")
        if text == "__CRASH__":
            raise RuntimeError("Simulated backend crash")
        return self._ogg, 200, 24000

    def unload(self) -> None:
        return None


def test_fastapi_endpoints_and_error_contract() -> None:
    app = create_app(adapter=FakeAdapter())

    async def _run() -> None:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            r_health = await client.get("/health")
            assert r_health.status_code == 200
            assert r_health.json()["status"] == "ok"
            assert r_health.json()["vram_mb"] == 0

            r_voices = await client.get("/api/v1/voices")
            assert r_voices.status_code == 200
            assert r_voices.json()["voices"][0]["id"] == "zf_001"

            r_unload = await client.post("/api/v1/unload")
            assert r_unload.status_code == 200

            r_ok = await client.post(
                "/api/v1/synthesize",
                json={
                    "task_id": "t_001",
                    "text": "博士，早上好。",
                    "speaker_meta": {"display_name": "阿米娅", "sprite_id": "avg_char_002_amiya", "emotion_tag": "calm"},
                    "voice_params": {"base_voice_id": "zf_001", "pitch_offset": 0, "speed_ratio": 1.0},
                    "output_format": "ogg",
                },
            )
            assert r_ok.status_code == 200
            assert r_ok.headers["content-type"].startswith("audio/ogg")
            assert r_ok.headers["x-task-id"] == "t_001"
            assert r_ok.headers["x-audio-duration-ms"] == "200"
            assert r_ok.headers["x-sample-rate"] == "24000"
            assert len(r_ok.content) > 100

            # 400 on empty text
            r_empty = await client.post(
                "/api/v1/synthesize",
                json={"task_id": "t_empty", "text": "   ", "voice_params": {"base_voice_id": "zf_001"}, "output_format": "ogg"},
            )
            assert r_empty.status_code == 400
            assert r_empty.json()["code"] == "EMPTY_TEXT"

            # 400 on invalid voice
            r_badv = await client.post(
                "/api/v1/synthesize",
                json={"task_id": "t_badv", "text": "你好", "voice_params": {"base_voice_id": "bad_voice"}, "output_format": "ogg"},
            )
            assert r_badv.status_code == 400
            assert r_badv.json()["code"] == "INVALID_REQUEST"

            # 500 on runtime error
            r_500 = await client.post(
                "/api/v1/synthesize",
                json={"task_id": "t_500", "text": "__CRASH__", "voice_params": {"base_voice_id": "zf_001"}, "output_format": "ogg"},
            )
            assert r_500.status_code == 500
            assert r_500.json()["code"] == "SYNTHESIS_ERROR"

    asyncio.run(_run())


def test_real_kokoro_voice_catalog_and_blend() -> None:
    import pytest
    from arknights_voice.shared.config import AppConfig

    model_dir = AppConfig().kokoro_dir
    if not (model_dir / "voices").is_dir():
        pytest.skip(f"Kokoro-82M voices not found under {model_dir}")
    adapter = KokoroAdapter(model_dir=model_dir)
    voices = adapter.list_voices()
    assert len(voices) == 103
    zf = [v for v in voices if v["id"].startswith("zf_")]
    zm = [v for v in voices if v["id"].startswith("zm_")]
    assert len(zf) == 55 and len(zm) == 45

    t1 = adapter._load_voice_tensor("zf_001")
    t_blend = adapter._load_voice_tensor("zf_001:0.70+zf_002:0.30")
    assert t_blend.shape == t1.shape
