"""FastAPI REST server for independent TTS compute backend (Spec §9)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from tts_backend.kokoro_adapter import KokoroAdapter, TtsAdapter


def _resolve_default_kokoro_dir() -> Path:
    """Resolve local Kokoro-82M weights path portably without machine-local hardcoding."""
    workbench = Path(__file__).resolve().parents[2]
    env_root = os.environ.get("PRTS_MODELS_ROOT", "").strip()
    roots: list[Path] = []
    if env_root:
        roots.append(Path(env_root))
    roots.extend([workbench / "models", workbench / "模型", workbench.parent / "模型", workbench.parent / "models"])
    rel_candidates = (
        Path("Kokoro-82M"),
        Path("语音模型") / "Kokoro-82M",
        Path("tts") / "Kokoro-82M",
        Path("kokoro-82m"),
    )
    for root in roots:
        for rel in rel_candidates:
            cand = root / rel
            if cand.exists():
                return cand
    return (Path(env_root) if env_root else workbench / "models") / "Kokoro-82M"


class SpeakerMetaModel(BaseModel):
    display_name: str = ""
    sprite_id: str = ""
    emotion_tag: str = "neutral"


class VoiceParamsModel(BaseModel):
    base_voice_id: str = Field(..., min_length=1)
    pitch_offset: float = 0.0
    speed_ratio: float = 1.0


class SynthesizeRequestModel(BaseModel):
    task_id: str = Field(..., min_length=1)
    text: str
    speaker_meta: SpeakerMetaModel = Field(default_factory=SpeakerMetaModel)
    voice_params: VoiceParamsModel
    output_format: str = "ogg"


def _error_json(status_code: int, code: str, message: str, task_id: str = "") -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"code": code, "message": message, "task_id": task_id},
    )


def create_app(adapter: TtsAdapter | None = None, model_dir: Path | str | None = None) -> FastAPI:
    app = FastAPI(title="Arknights Voice TTS Backend", version="0.1.0")
    tts_adapter: TtsAdapter = adapter or KokoroAdapter(
        model_dir=model_dir or _resolve_default_kokoro_dir()
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        if hasattr(tts_adapter, "get_health_info"):
            return tts_adapter.get_health_info()
        return {
            "status": "ok",
            "engine": tts_adapter.engine_name,
            "tier": "L1",
            "device": tts_adapter.device,
            "vram_mb": 0,
            "voices_count": len(tts_adapter.list_voices()),
        }

    @app.get("/api/v1/voices")
    def voices() -> dict[str, Any]:
        return {"voices": tts_adapter.list_voices()}

    @app.post("/api/v1/unload")
    def unload() -> dict[str, Any]:
        tts_adapter.unload()
        return {"status": "ok", "device": tts_adapter.device, "message": "VRAM released"}

    @app.post("/api/v1/synthesize")
    def synthesize(req: SynthesizeRequestModel) -> Response:
        if req.output_format.lower() != "ogg":
            return _error_json(400, "UNSUPPORTED_FORMAT", f"Unsupported output_format: {req.output_format}", req.task_id)
        if not req.text or not req.text.strip():
            return _error_json(400, "EMPTY_TEXT", "Synthesis text must not be empty", req.task_id)

        try:
            ogg_bytes, duration_ms, sample_rate = tts_adapter.synthesize_ogg(
                text=req.text,
                base_voice_id=req.voice_params.base_voice_id,
                speed_ratio=req.voice_params.speed_ratio,
            )
        except ValueError as exc:
            return _error_json(400, "INVALID_REQUEST", str(exc), req.task_id)
        except Exception as exc:
            return _error_json(500, "SYNTHESIS_ERROR", str(exc), req.task_id)

        return Response(
            content=ogg_bytes,
            status_code=200,
            media_type="audio/ogg",
            headers={
                "X-Task-Id": req.task_id,
                "X-Audio-Duration-Ms": str(duration_ms),
                "X-Sample-Rate": str(sample_rate),
            },
        )

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(description="Run Arknights Voice L1 Kokoro TTS backend")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--model-dir", default=str(_resolve_default_kokoro_dir()))
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--cpu-threads", type=int, default=None)
    args = parser.parse_args()

    adapter = KokoroAdapter(
        model_dir=args.model_dir,
        device_mode=args.device,
        cpu_threads=args.cpu_threads,
    )
    adapter.warmup()
    app = create_app(adapter=adapter)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
