"""Application configuration persistence and Windows DPAPI secret protection."""
from __future__ import annotations

import base64
import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import sys


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def dpapi_encrypt(plaintext: str) -> str:
    """Encrypt secret string using Windows DPAPI (CurrentUser scope) -> base64."""
    if not plaintext:
        return ""
    if sys.platform != "win32":
        return base64.b64encode(plaintext.encode("utf-8")).decode("ascii")

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    raw = plaintext.encode("utf-8")
    in_buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()

    if not crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "ArknightsVoiceApiKey",
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    ):
        raise OSError("Windows DPAPI CryptProtectData failed")

    try:
        encrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return base64.b64encode(encrypted).decode("ascii")
    finally:
        kernel32.LocalFree(ctypes.cast(out_blob.pbData, wintypes.HLOCAL))


def dpapi_decrypt(cipher_b64: str) -> str:
    """Decrypt base64 DPAPI blob back to plaintext string."""
    if not cipher_b64:
        return ""
    raw = base64.b64decode(cipher_b64.encode("ascii"))
    if sys.platform != "win32":
        return raw.decode("utf-8")

    crypt32 = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.LocalFree.argtypes = [wintypes.HLOCAL]
    kernel32.LocalFree.restype = wintypes.HLOCAL
    in_buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), ctypes.cast(in_buf, ctypes.POINTER(ctypes.c_char)))
    out_blob = _DATA_BLOB()

    if not crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        0,
        ctypes.byref(out_blob),
    ):
        raise OSError("Windows DPAPI CryptUnprotectData failed")

    try:
        decrypted = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return decrypted.decode("utf-8")
    finally:
        kernel32.LocalFree(ctypes.cast(out_blob.pbData, wintypes.HLOCAL))


def mask_api_key(key: str) -> str:
    """Mask API key for UI display (Spec §12: e.g. sk-......3a9F)."""
    if not key:
        return ""
    if len(key) <= 7:
        return "*" * len(key)
    return f"{key[:3]}......{key[-4:]}"


DEFAULT_WORKBENCH = Path(__file__).resolve().parents[3]


def resolve_default_models_root(workbench: Path | None = None) -> Path:
    """Resolve models root portably without hardcoding machine-local paths.

    Search order:
    1. Environment variable ``PRTS_MODELS_ROOT`` (if set)
    2. ``<workbench>/models`` or ``<workbench>/模型``
    3. ``<workbench.parent>/模型`` or ``<workbench.parent>/models`` (dev sibling layout)
    4. Fallback to ``<workbench>/models``
    """
    env_val = os.environ.get("PRTS_MODELS_ROOT", "").strip()
    if env_val:
        return Path(env_val)
    wb = Path(workbench) if workbench is not None else DEFAULT_WORKBENCH
    for cand in (wb / "models", wb / "模型", wb.parent / "模型", wb.parent / "models"):
        if cand.is_dir():
            return cand
    return wb / "models"


DEFAULT_MODELS_ROOT = resolve_default_models_root(DEFAULT_WORKBENCH)


def _first_existing(candidates: tuple[Path, ...]) -> Path:
    for cand in candidates:
        if cand.exists():
            return cand
    return candidates[0]


@dataclass
class AppConfig:
    """Persisted user configuration. API keys are only stored DPAPI-encrypted."""

    data_dir: str = str(DEFAULT_WORKBENCH / "data")
    models_root: str = str(DEFAULT_MODELS_ROOT)
    script_source_dir: str = ""
    tts_endpoint: str = "http://127.0.0.1:18765"
    tts_tier: str = "L1"
    tts_protocol: str = "prts"  # prts | gpt_sovits_v2 | minimax | qwen_dashscope | siliconflow | volcengine_doubao | fish_audio | elevenlabs | openai
    tts_model: str = ""
    tts_app_id: str = ""  # Optional AppID (required by Volcengine Doubao; ignored by other protocols)
    story_mirror_url: str = ""
    compute_device: str = "auto"  # auto | cuda | cpu
    l1_warning_acknowledged: bool = False
    doctor_nickname: str = ""
    theme: str = "originium_blueprint"  # art themes: originium_blueprint|yan_ink_wash|lone_trail_cosmos|kjerag_frost
    overlay_opacity: float = 0.85
    batch_concurrency: int = 2
    api_key_dpapi_b64: str = ""
    capture_monitor_index: int = 1
    auto_start_local_tts: bool = True
    prts_npc_vlm_enabled: bool = True
    local_voice_library_dir: str = ""
    custom_ref_audio_source_url: str = ""

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)

    @property
    def cache_dir(self) -> Path:
        return self.data_path / "cache"

    @property
    def ref_audio_dir(self) -> Path:
        return self.data_path / "ref_audio"

    @property
    def db_path(self) -> Path:
        return self.data_path / "arknights_voice.db"

    @property
    def kokoro_dir(self) -> Path:
        root = Path(self.models_root)
        return _first_existing((
            root / "Kokoro-82M",
            root / "语音模型" / "Kokoro-82M",
            root / "tts" / "Kokoro-82M",
            root / "kokoro-82m",
        ))

    @property
    def paddle_det_dir(self) -> Path:
        root = Path(self.models_root)
        return _first_existing((
            root / "paddleocr" / "det",
            root / "PaddleOCR" / "det",
            root / "视觉模型" / "PaddleOCR" / "文本检查模块" / "PP-OCRv6_medium_det" / "推理模型" / "PP-OCRv6_medium_det_infer",
        ))

    @property
    def paddle_rec_dir(self) -> Path:
        root = Path(self.models_root)
        return _first_existing((
            root / "paddleocr" / "rec",
            root / "PaddleOCR" / "rec",
            root / "视觉模型" / "PaddleOCR" / "文本识别模块" / "PP-OCRv6_medium_rec" / "推理模型" / "PP-OCRv6_medium_rec_infer",
        ))

    @property
    def vlm_dir(self) -> Path:
        root = Path(self.models_root)
        return _first_existing((
            root / "InternVL2.5-1B",
            root / "vlm" / "InternVL2.5-1B",
            root / "视觉模型" / "InternVL2.5 1B",
            root / "InternVL2.5 1B",
        ))

    def set_api_key(self, plaintext_key: str) -> None:
        self.api_key_dpapi_b64 = dpapi_encrypt(plaintext_key) if plaintext_key else ""

    def get_api_key(self) -> str:
        if not self.api_key_dpapi_b64:
            return ""
        return dpapi_decrypt(self.api_key_dpapi_b64)

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "AppConfig":
        if not path.exists():
            return cls()
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
        cfg = cls(**valid)
        legacy_map = {
            "rhodes_yellow": "originium_blueprint",
            "babel_red": "lone_trail_cosmos",
            "midnight_black": "lone_trail_cosmos",
            "daylight_white": "kjerag_frost",
        }
        if cfg.theme in legacy_map:
            cfg.theme = legacy_map[cfg.theme]
        return cfg
