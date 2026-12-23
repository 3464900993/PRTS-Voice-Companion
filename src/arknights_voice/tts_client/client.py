"""REST client for local PRTS & multi-provider cloud TTS backends."""
from __future__ import annotations

import base64
from contextlib import contextmanager
from datetime import datetime
import hashlib
import io
from pathlib import Path
import re
import threading
import time
from typing import Iterator
from urllib.parse import urlparse
import uuid

import httpx
import numpy as np
import soundfile as sf

from arknights_voice.shared.audio_lock import SNDFILE_LOCK
from arknights_voice.shared.logging_setup import get_logger
from arknights_voice.shared.models import (
    SpeakerMeta,
    SynthesisRequest,
    SynthesisResult,
    VoiceParams,
)


logger = get_logger("tts_client")


# Single source of truth for supported protocols, presets, default models, and preset voice pools
TTS_PROTOCOL_SPECS: dict[str, dict] = {
    "prts": {
        "label": "PRTS 标准协议（本地 L1 Kokoro / L2 兼容服务）",
        "default_endpoint": "http://127.0.0.1:18765",
        "default_model": "",
        "models": [],
        "female_voices": [],
        "male_voices": [],
    },
    "gpt_sovits_v2": {
        "label": "GPT-SoVITS v2 本地零样本克隆（api_v2.py · 自动透传参考音频）",
        "default_endpoint": "http://127.0.0.1:9880",
        "default_model": "",
        "models": [],
        "female_voices": [],
        "male_voices": [],
    },
    "minimax": {
        "label": "MiniMax 官方 T2A v2（国内 / 国际，支持复刻 voice_id）",
        "default_endpoint": "https://api.minimaxi.com/v1/t2a_v2",
        "default_model": "speech-2.8-hd",
        "models": [
            "speech-2.8-hd",
            "speech-2.8-turbo",
            "speech-2.6-hd",
            "speech-2.6-turbo",
            "speech-02-hd",
            "speech-02-turbo",
            "speech-01-hd",
            "speech-01-turbo",
        ],
        "female_voices": [
            "female-shaonv",
            "female-yujie",
            "female-tianmei",
            "female-chengshu",
            "Calm_Woman",
            "Lively_Girl",
        ],
        "male_voices": [
            "male-qn-qingse",
            "male-qn-jingying",
            "male-qn-badao",
            "male-qn-daxuesheng",
            "Deep_Voice_Man",
            "Gentle_Man",
        ],
    },
    "qwen_dashscope": {
        "label": "阿里云百炼 Qwen-TTS（DashScope，支持复刻 voice_id）",
        "default_endpoint": "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
        "default_model": "qwen3-tts-flash",
        "models": [
            "qwen3-tts-flash",
            "qwen3-tts-vc",
            "qwen3-tts-vc-realtime",
            "qwen3-tts-instruct-flash",
            "qwen-tts",
            "qwen-tts-latest",
        ],
        "female_voices": [
            "Cherry",
            "Serena",
            "Chelsie",
            "Vivian",
        ],
        "male_voices": [
            "Ethan",
            "Dylan",
            "Ryan",
        ],
    },
    "siliconflow": {
        "label": "硅基流动 SiliconFlow（CosyVoice2 / IndexTTS，支持复刻）",
        "default_endpoint": "https://api.siliconflow.cn/v1/audio/speech",
        "default_model": "FunAudioLLM/CosyVoice2-0.5B",
        "models": [
            "FunAudioLLM/CosyVoice2-0.5B",
            "IndexTeam/IndexTTS-2",
            "fnlp/MOSS-TTSD-v0.5",
        ],
        "female_voices": [
            "FunAudioLLM/CosyVoice2-0.5B:anna",
            "FunAudioLLM/CosyVoice2-0.5B:bella",
            "FunAudioLLM/CosyVoice2-0.5B:claire",
            "FunAudioLLM/CosyVoice2-0.5B:diana",
        ],
        "male_voices": [
            "FunAudioLLM/CosyVoice2-0.5B:alex",
            "FunAudioLLM/CosyVoice2-0.5B:benjamin",
            "FunAudioLLM/CosyVoice2-0.5B:charles",
            "FunAudioLLM/CosyVoice2-0.5B:david",
        ],
    },
    "volcengine_doubao": {
        "label": "火山引擎豆包（MegaTTS / 声音复刻 ICL，支持 S_ 复刻音色）",
        "default_endpoint": "https://openspeech.bytedance.com/api/v1/tts",
        "default_model": "volcano_icl",
        "models": [
            "volcano_icl",
            "volcano_tts",
        ],
        "female_voices": [
            "zh_female_cancan_mars_bigtts",
            "zh_female_shuangkuaisisi_moon_bigtts",
            "zh_female_linjianvhai_moon_bigtts",
            "zh_female_wanwanxiaohe_moon_bigtts",
        ],
        "male_voices": [
            "zh_male_M392_conversation_wvae_bigtts",
            "zh_male_wennuanahu_moon_bigtts",
            "zh_male_shaonianzixin_moon_bigtts",
            "zh_male_beijingxiaoye_moon_bigtts",
        ],
    },
    "fish_audio": {
        "label": "Fish Audio（s1 / speech-1.6，支持极速复刻）",
        "default_endpoint": "https://api.fish.audio/v1/tts",
        "default_model": "s1",
        "models": [
            "s1",
            "speech-1.6",
            "speech-1.5",
        ],
        "female_voices": [
            "7f92f8afb8ec43bf81429cc1c9199cb1",
        ],
        "male_voices": [
            "802e3bc2b27e49c2995d23ef70e6ac89",
        ],
    },
    "elevenlabs": {
        "label": "ElevenLabs（Multilingual v2 / Flash v2.5，支持即时复刻）",
        "default_endpoint": "https://api.elevenlabs.io/v1/text-to-speech",
        "default_model": "eleven_multilingual_v2",
        "models": [
            "eleven_multilingual_v2",
            "eleven_flash_v2_5",
            "eleven_turbo_v2_5",
        ],
        "female_voices": [
            "21m00Tcm4TlvDq8ikWAM",
            "EXAVITQu4vr4xnSDxMaL",
            "MF3mGyEYCl7XYWbV9V6O",
        ],
        "male_voices": [
            "pNInz6obpgDQGcFmaJgB",
            "TxGEqnHWrfWFTfGW9XjX",
            "ErXwobaYiN019PkySvjV",
        ],
    },
    "openai": {
        "label": "OpenAI TTS 兼容（OpenAI / 硅基流动 / One-API / 自建网关）",
        "default_endpoint": "https://api.openai.com/v1/audio/speech",
        "default_model": "tts-1",
        "models": [
            "tts-1",
            "tts-1-hd",
            "gpt-4o-mini-tts",
            "FunAudioLLM/CosyVoice2-0.5B",
        ],
        "female_voices": [
            "nova",
            "shimmer",
            "alloy",
            "coral",
            "sage",
        ],
        "male_voices": [
            "onyx",
            "echo",
            "ash",
            "fable",
        ],
    },
}

_KOKORO_VOICE_RE = re.compile(r"^(z[fm])_\d+(?::[0-9.]+)?(?:\+z[fm]_\d+(?::[0-9.]+)?)*$", re.IGNORECASE)
_MINIMAX_RETRYABLE_CODES = {1000, 1002, 1039, 2049}
_MINIMAX_VOICE_ID_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_-]{6,254}[A-Za-z0-9]$")
_MINIMAX_ERROR_HINTS: dict[int, str] = {
    1002: "请求过于频繁（限流），请稍后重试",
    1004: "鉴权失败，请检查 MiniMax API Key 是否正确",
    1008: "账号余额不足，请先在 MiniMax 开放平台充值",
    1026: "音频内容触发官方安全审核，请更换其他音频片段",
    1043: "参考文本与音频内容相似度校验未通过",
    2013: "参数不合规（请检查音频时长是否满 10 秒且 voice_id 符合规范）",
    2038: "账号无音色复刻权限，请先在 MiniMax 开放平台完成实名认证",
    2049: "无效的 API Key，请检查设置中的密钥",
}
_MINIMAX_CLONE_AUDIO_EXTS = {".wav", ".mp3", ".m4a", ".ogg", ".flac"}
_MINIMAX_DIRECT_EXTS = {".wav", ".mp3", ".m4a"}
_MINIMAX_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_ASCII_SLUG_RE = re.compile(r"[^A-Za-z0-9]+")
_CHAR_ID_DIR_RE = re.compile(r"char_\d+_[a-z0-9]+", re.IGNORECASE)
_FLAT_PREFIX_RE = re.compile(r"^([^_\-\s]+)[_\-\s]+")


def resolve_minimax_api_origin(base_url: str) -> str:
    """Extract MiniMax scheme://host origin from a full synthesis endpoint or bare host."""
    raw = (base_url or "").strip()
    if not raw:
        raw = TTS_PROTOCOL_SPECS["minimax"]["default_endpoint"]
    parsed = urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    return "https://api.minimaxi.com"


def validate_minimax_voice_id(voice_id: str) -> tuple[bool, str]:
    """Validate MiniMax custom voice_id naming rules (8~256 chars, letter start, no trailing _/-)."""
    vid = (voice_id or "").strip()
    if len(vid) < 8 or len(vid) > 256:
        return False, "voice_id 长度必须在 8~256 个字符之间"
    if not vid[0].isascii() or not vid[0].isalpha():
        return False, "voice_id 必须以英文字母开头"
    if vid[-1] in ("-", "_"):
        return False, "voice_id 不能以 '-' 或 '_' 结尾"
    if not _MINIMAX_VOICE_ID_RE.match(vid):
        return False, "voice_id 仅允许英文字母、数字、'-' 和 '_'"
    return True, ""


def generate_minimax_voice_id(display_name: str, seed_hint: str = "") -> str:
    """Generate a deterministic-prefix, collision-resistant MiniMax compliant voice_id."""
    ascii_part = _ASCII_SLUG_RE.sub("", (display_name or "")).lower()[:16]
    if not ascii_part or not ascii_part[0].isalpha():
        digest = hashlib.blake2b(f"{display_name}|{seed_hint}".encode("utf-8"), digest_size=3).hexdigest()
        ascii_part = f"op{digest}"
    ts_part = datetime.now().strftime("%m%d%H%M%S")
    cand = f"prts_{ascii_part}_{ts_part}"
    if len(cand) < 8:
        cand = f"{cand}_01"
    return cand[:64]


def _probe_audio_duration_s(path: Path) -> float:
    try:
        with SNDFILE_LOCK:
            return float(sf.info(str(path)).duration or 0.0)
    except Exception:
        return 0.0


def gather_sibling_clips_for_minimax(
    primary_audio: Path,
    min_duration_s: float = 11.0,
    target_duration_s: float = 22.0,
) -> list[Path]:
    """When a bound primary clip is < 10s, safely gather sibling clips of the SAME character for concatenation.

    - In a character-dedicated folder (e.g. `char_002_amiya/` or `阿米娅/`), gathers siblings in the same folder.
    - In a flat mixed folder (e.g. `阿米娅_01.wav`, `凯尔希_01.wav`), ONLY gathers siblings sharing the exact prefix.
    """
    primary = Path(primary_audio)
    if not primary.is_file():
        return []
    primary_dur = _probe_audio_duration_s(primary)
    if primary_dur >= 10.0:
        return [primary]

    parent = primary.parent
    if not parent.is_dir():
        return [primary]

    parent_name = parent.name.strip()
    grandparent_name = parent.parent.name.strip().lower() if parent.parent else ""
    m_pref = _FLAT_PREFIX_RE.match(primary.stem.strip())
    is_char_folder = (
        grandparent_name == "ref_audio"
        or bool(_CHAR_ID_DIR_RE.search(parent_name))
        or (
            m_pref is None
            and bool(parent_name)
            and parent_name.lower() not in ("voice", "voices", "voice_cn", "cn", "audio", "music", "downloads", "desktop")
        )
    )
    required_prefix = "" if is_char_folder else (m_pref.group(1) if m_pref else "")

    siblings: list[tuple[float, Path]] = []
    for p in sorted(parent.iterdir()):
        if p == primary or not p.is_file() or p.suffix.lower() not in _MINIMAX_CLONE_AUDIO_EXTS:
            continue
        if required_prefix:
            pm = _FLAT_PREFIX_RE.match(p.stem.strip())
            if not pm or pm.group(1) != required_prefix:
                continue
        elif not is_char_folder:
            continue
        dur = _probe_audio_duration_s(p)
        if dur >= 1.5:
            siblings.append((dur, p))

    selected: list[Path] = [primary]
    total_dur = primary_dur
    for dur, p in siblings:
        if total_dur >= min_duration_s and (total_dur + dur) > target_duration_s:
            break
        selected.append(p)
        total_dur += dur + 0.25
        if total_dur >= target_duration_s:
            break
    return selected


def _resample_mono_linear(samples: np.ndarray, src_sr: int, dst_sr: int) -> np.ndarray:
    if src_sr == dst_sr or len(samples) == 0:
        return samples.astype(np.float32, copy=False)
    dst_len = max(1, int(round(len(samples) * float(dst_sr) / float(src_sr))))
    x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
    x_new = np.linspace(0.0, 1.0, dst_len, endpoint=False)
    return np.interp(x_new, x_old, samples).astype(np.float32)


def parse_volcengine_credentials(app_id: str = "", api_key: str = "") -> tuple[str, str]:
    """Resolve Volcengine Doubao (app_id, access_token) from explicit fields or combined 'appid:token'."""
    aid = (app_id or "").strip()
    tok = (api_key or "").strip()
    if not aid and ":" in tok:
        left, right = tok.split(":", 1)
        if left.strip() and right.strip():
            return left.strip(), right.strip()
    return aid, tok


def prepare_clone_wav_bytes(
    audio_paths: list[Path],
    *,
    min_duration_s: float = 3.0,
    max_duration_s: float = 295.0,
    max_bytes: int = _MINIMAX_MAX_UPLOAD_BYTES,
    target_sr: int = 32000,
    provider_label: str = "音色复刻",
    direct_exts: set[str] | frozenset[str] = _MINIMAX_DIRECT_EXTS,
    force_wav: bool = False,
) -> tuple[bytes, str, str, float]:
    """Prepare compliant audio bytes in RAM for any cloud voice-cloning provider (zero disk writes).

    Returns ``(raw_bytes, filename, content_type, duration_s)``.
    """
    valid_paths = [Path(p) for p in audio_paths if Path(p).is_file()]
    if not valid_paths:
        raise TtsClientError("未找到有效的本地音频文件", status_code=400, code="NO_AUDIO_FILE")

    if not force_wav and len(valid_paths) == 1:
        p0 = valid_paths[0]
        ext = p0.suffix.lower()
        size0 = p0.stat().st_size
        dur0 = _probe_audio_duration_s(p0)
        if ext in direct_exts and min_duration_s <= dur0 <= max_duration_s and size0 <= max_bytes:
            mime_map = {
                ".wav": "audio/wav",
                ".mp3": "audio/mpeg",
                ".m4a": "audio/mp4",
                ".ogg": "audio/ogg",
                ".flac": "audio/flac",
            }
            return p0.read_bytes(), f"clone_sample{ext}", mime_map.get(ext, "audio/wav"), dur0

    gap = np.zeros(int(target_sr * 0.25), dtype=np.float32)
    segments: list[np.ndarray] = []
    total_samples = 0
    max_samples = int(max_duration_s * target_sr)

    for p in valid_paths:
        try:
            data, sr = _decode_audio_bytes_float32(p.read_bytes())
        except Exception as exc:
            raise TtsClientError(f"无法解码本地音频 {p.name}: {exc}", status_code=400, code="DECODE_FAILED") from exc
        if data.ndim > 1:
            data = data.mean(axis=1)
        mono = _resample_mono_linear(np.asarray(data, dtype=np.float32).reshape(-1), int(sr), target_sr)
        if len(mono) == 0:
            continue
        if segments:
            if total_samples + len(gap) >= max_samples:
                break
            segments.append(gap)
            total_samples += len(gap)
        remaining = max_samples - total_samples
        if remaining <= 0:
            break
        if len(mono) > remaining:
            mono = mono[:remaining]
        segments.append(mono)
        total_samples += len(mono)

    if not segments:
        raise TtsClientError("所选音频文件解码结果为空", status_code=400, code="EMPTY_AUDIO")

    merged = np.concatenate(segments, axis=0)
    duration_s = float(len(merged)) / float(target_sr)
    if duration_s < min_duration_s:
        raise TtsClientError(
            f"音频总时长仅 {duration_s:.1f} 秒，低于 {provider_label} 要求的 {min_duration_s:.0f} 秒下限；请多选几条该角色语音合并上传。",
            status_code=400,
            code="AUDIO_TOO_SHORT",
        )

    peak = float(np.max(np.abs(merged))) if len(merged) else 0.0
    if peak > 0.98:
        merged = merged * (0.95 / peak)

    buf = io.BytesIO()
    with SNDFILE_LOCK:
        sf.write(buf, merged, target_sr, format="WAV", subtype="PCM_16")
    wav_bytes = buf.getvalue()
    if len(wav_bytes) > max_bytes:
        raise TtsClientError(
            f"合并后 WAV 体积为 {len(wav_bytes) / (1024 * 1024):.1f} MB，超过 {provider_label} {max_bytes / (1024 * 1024):.0f} MB 上限，请减少片段数。",
            status_code=400,
            code="AUDIO_TOO_LARGE",
        )
    return wav_bytes, "clone_sample.wav", "audio/wav", duration_s


def prepare_minimax_clone_wav_bytes(
    audio_paths: list[Path],
    min_duration_s: float = 10.0,
    max_duration_s: float = 295.0,
) -> tuple[bytes, str, str, float]:
    """Prepare compliant audio bytes for MiniMax `/v1/files/upload` (`purpose=voice_clone`)."""
    return prepare_clone_wav_bytes(
        audio_paths,
        min_duration_s=min_duration_s,
        max_duration_s=max_duration_s,
        max_bytes=_MINIMAX_MAX_UPLOAD_BYTES,
        target_sr=32000,
        provider_label="MiniMax",
        direct_exts=_MINIMAX_DIRECT_EXTS,
        force_wav=False,
    )


def normalize_protocol(protocol: str | None) -> str:
    p = (protocol or "prts").strip().lower()
    return p if p in TTS_PROTOCOL_SPECS else "prts"


def is_cloud_protocol(protocol: str | None) -> bool:
    return normalize_protocol(protocol) not in ("prts", "gpt_sovits_v2")


def resolve_endpoint_url(base_url: str, protocol: str) -> str:
    """Normalize a user-entered base URL or full path into the exact synthesis endpoint."""
    proto = normalize_protocol(protocol)
    raw = (base_url or "").strip().rstrip("/")
    if not raw:
        raw = TTS_PROTOCOL_SPECS[proto]["default_endpoint"]

    if proto == "prts":
        return raw if raw.endswith("/api/v1/synthesize") else f"{raw}/api/v1/synthesize"
    if proto == "gpt_sovits_v2":
        return raw if raw.endswith("/tts") else f"{raw}/tts"
    if proto == "minimax":
        if raw.endswith("/t2a_v2"):
            return raw
        if raw.endswith("/v1"):
            return f"{raw}/t2a_v2"
        return f"{raw}/v1/t2a_v2"
    if proto == "qwen_dashscope":
        if raw.endswith("/generation"):
            return raw
        if raw.endswith("/api/v1"):
            return f"{raw}/services/aigc/multimodal-generation/generation"
        return f"{raw}/api/v1/services/aigc/multimodal-generation/generation"
    if proto in ("openai", "siliconflow"):
        if raw.endswith("/audio/speech"):
            return raw
        if raw.endswith("/v1"):
            return f"{raw}/audio/speech"
        return f"{raw}/v1/audio/speech"
    if proto == "volcengine_doubao":
        if raw.endswith("/tts"):
            return raw
        if raw.endswith("/api/v1"):
            return f"{raw}/tts"
        return f"{raw}/api/v1/tts"
    if proto == "fish_audio":
        if raw.endswith("/v1/tts"):
            return raw
        if raw.endswith("/v1"):
            return f"{raw}/tts"
        return f"{raw}/v1/tts"
    if proto == "elevenlabs":
        if "/text-to-speech" in raw:
            return raw
        if raw.endswith("/v1"):
            return f"{raw}/text-to-speech"
        return f"{raw}/v1/text-to-speech"
    return raw


def resolve_cloud_voice_id(base_voice_id: str, protocol: str, speaker_name: str = "") -> str:
    """Map internal Kokoro voice IDs (zf_*/zm_*) deterministically to cloud preset pools.

    Any custom or cloned vendor voice_id entered by the user (not matching zf_*/zm_*) is
    passed through verbatim so voice cloning works seamlessly on the same endpoint.
    """
    proto = normalize_protocol(protocol)
    vid = (base_voice_id or "").strip()
    if proto in ("prts", "gpt_sovits_v2"):
        return vid or "zf_001"

    spec = TTS_PROTOCOL_SPECS[proto]
    f_pool: list[str] = list(spec.get("female_voices") or [])
    m_pool: list[str] = list(spec.get("male_voices") or [])

    # Pass custom / vendor-native / cloned voice IDs through untouched!
    if vid and not _KOKORO_VOICE_RE.match(vid):
        return vid

    is_male = vid.lower().startswith("zm_")
    pool = m_pool if is_male else f_pool
    if not pool:
        pool = f_pool or m_pool or ["alloy"]
    seed = f"{vid}|{speaker_name}".encode("utf-8")
    idx = int.from_bytes(hashlib.blake2b(seed, digest_size=4).digest(), "big") % len(pool)
    return pool[idx]


def _decode_audio_bytes_float32(raw_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/FLAC/MP3/OGG bytes into float32 samples, safely handling streaming unknown-length headers."""
    with SNDFILE_LOCK:
        with sf.SoundFile(io.BytesIO(raw_bytes)) as f:
            sr = int(f.samplerate or 24000)
            channels = max(1, int(f.channels or 1))
            frames_hdr = int(f.frames)
            # Streaming FLAC / WAV streams may report frames == 0 or SF_COUNT_MAX (2^63-1), which crashes sf.read()
            if 0 < frames_hdr < 100_000_000:
                try:
                    data = f.read(dtype="float32", always_2d=False)
                    return np.asarray(data, dtype=np.float32), sr
                except (ValueError, MemoryError):
                    pass
            # Fall back to direct sequential libsndfile C read without seek
            block = 8192
            buf = np.empty((block, channels), dtype=np.float32)
            ptr = sf._ffi.cast("float *", buf.ctypes.data)
            chunks: list[np.ndarray] = []
            while True:
                n = int(sf._snd.sf_readf_float(f._file, ptr, block))
                if n <= 0:
                    break
                chunks.append(buf[:n].copy())
            if not chunks:
                raise TtsClientError("解码后的音频采样为空")
            merged = np.concatenate(chunks, axis=0)
            if channels == 1:
                merged = merged.reshape(-1)
            return merged, sr


def transcode_to_ogg_vorbis(raw_bytes: bytes) -> tuple[bytes, int, int]:
    """Ensure audio bytes are standard OGG Vorbis; return (ogg_bytes, duration_ms, sample_rate)."""
    if not raw_bytes:
        raise TtsClientError("TTS 返回的音频数据为空")

    # Already OGG container: read metadata cleanly without re-encoding
    if raw_bytes[:4] == b"OggS":
        try:
            with SNDFILE_LOCK:
                with sf.SoundFile(io.BytesIO(raw_bytes)) as f:
                    sr = int(f.samplerate or 24000)
                    dur_ms = int(round(len(f) / max(1, sr) * 1000.0)) if 0 < f.frames < 100_000_000 else 0
                    return raw_bytes, dur_ms, sr
        except Exception:
            return raw_bytes, 0, 24000

    try:
        data, sr = _decode_audio_bytes_float32(raw_bytes)
    except TtsClientError:
        raise
    except Exception as exc:
        raise TtsClientError(f"无法解码云端 TTS 返回的音频流 ({len(raw_bytes)} bytes): {exc}") from exc

    frames = int(data.shape[0]) if hasattr(data, "shape") else len(data)
    dur_ms = int(round(frames / max(1, int(sr)) * 1000.0))
    buf = io.BytesIO()
    with SNDFILE_LOCK:
        sf.write(buf, data, int(sr), format="OGG", subtype="VORBIS")
    return buf.getvalue(), dur_ms, int(sr)


class TtsClientError(RuntimeError):
    def __init__(self, message: str, status_code: int | None = None, code: str = "") -> None:
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class PriorityGate:
    """Allows live-playback TTS requests to preempt Track-1 batch workers."""

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._live_waiting = 0

    @contextmanager
    def live_priority(self) -> Iterator[None]:
        with self._cond:
            self._live_waiting += 1
        try:
            yield
        finally:
            with self._cond:
                self._live_waiting -= 1
                if self._live_waiting <= 0:
                    self._live_waiting = 0
                    self._cond.notify_all()

    def wait_if_live_active(self, stop_event: threading.Event | None = None) -> None:
        with self._cond:
            while self._live_waiting > 0:
                if stop_event is not None and stop_event.is_set():
                    return
                self._cond.wait(timeout=0.1)


class TtsHttpClient:
    """HTTP client communicating with local PRTS or cloud TTS APIs (PRTS / MiniMax / Qwen / OpenAI)."""

    RETRY_BACKOFFS = (0.5, 1.5)

    def __init__(
        self,
        base_url: str = "",
        timeout_s: float = 15.0,
        api_key: str = "",
        transport: httpx.BaseTransport | None = None,
        priority_gate: PriorityGate | None = None,
        protocol: str = "prts",
        model: str = "",
        app_id: str = "",
    ) -> None:
        self.protocol = normalize_protocol(protocol)
        self.model = (model or "").strip() or TTS_PROTOCOL_SPECS[self.protocol]["default_model"]
        self.base_url = (base_url or TTS_PROTOCOL_SPECS[self.protocol]["default_endpoint"]).strip().rstrip("/")
        self.timeout_s = timeout_s
        self.api_key = api_key
        self.app_id = (app_id or "").strip()
        self.priority_gate = priority_gate or PriorityGate()
        self._transport = transport

        headers: dict[str, str] = {}
        if self.protocol == "elevenlabs":
            if api_key:
                headers["xi-api-key"] = api_key
        elif self.protocol == "volcengine_doubao":
            _, token = parse_volcengine_credentials(self.app_id, api_key)
            if token:
                headers["Authorization"] = f"Bearer;{token}"
        elif api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        host = (urlparse(self.base_url).hostname or "").lower()
        is_local = host in ("127.0.0.1", "localhost", "::1")
        self._is_local = is_local
        self._client = httpx.Client(
            base_url=self.base_url if self.protocol == "prts" else "",
            timeout=httpx.Timeout(timeout_s),
            headers=headers,
            transport=transport,
            trust_env=not is_local,
        )

    def close(self) -> None:
        self._client.close()

    def health_check(self, timeout_s: float = 3.0) -> dict:
        if self.protocol == "gpt_sovits_v2":
            url = resolve_endpoint_url(self.base_url, "gpt_sovits_v2")
            resp = self._client.get(url, timeout=timeout_s)
            if resp.status_code >= 500:
                resp.raise_for_status()
            return {
                "status": "ok",
                "engine": "gpt_sovits_v2",
                "model": self.model or "api_v2",
                "device": "local",
            }
        if self.protocol != "prts":
            return {
                "status": "ok" if self.api_key else "unconfigured",
                "engine": self.protocol,
                "model": self.model,
                "device": "cloud",
            }
        resp = self._client.get("/health", timeout=timeout_s)
        resp.raise_for_status()
        return resp.json()

    def list_voices(self, timeout_s: float = 5.0) -> list[dict]:
        if self.protocol != "prts":
            spec = TTS_PROTOCOL_SPECS[self.protocol]
            voices: list[dict] = []
            for vid in spec.get("female_voices", []):
                voices.append({"id": vid, "gender": "female", "provider": self.protocol})
            for vid in spec.get("male_voices", []):
                voices.append({"id": vid, "gender": "male", "provider": self.protocol})
            return voices
        resp = self._client.get("/api/v1/voices", timeout=timeout_s)
        resp.raise_for_status()
        return resp.json().get("voices", [])

    def unload(self, timeout_s: float = 5.0) -> bool:
        if self.protocol != "prts":
            return True
        resp = self._client.post("/api/v1/unload", timeout=timeout_s)
        return resp.status_code == 200

    def test_connection(self, is_cloud: bool = False) -> tuple[bool, str]:
        """Connectivity & roundtrip probe for Settings UI (Spec §12)."""
        try:
            if self.protocol == "gpt_sovits_v2":
                self.health_check(timeout_s=3.0)
                return True, "连接成功 (GPT-SoVITS v2 服务在线；请在「音色路由」批量绑定参考音频)"

            if self.protocol != "prts":
                if not self.api_key and not self._is_local:
                    return False, "连接失败：请先填写对应云端服务的 API Key"
                res = self.synthesize(
                    SynthesisRequest(
                        task_id="probe_cloud_connection",
                        text="测试",
                        speaker_meta=SpeakerMeta(display_name="测试"),
                        voice_params=VoiceParams(base_voice_id="zf_001", speed_ratio=1.0),
                    ),
                    priority=True,
                )
                return True, f"连接成功 ({self.protocol} / {self.model} · {len(res.audio_bytes) // 1024 or 1}KB OGG)"

            if is_cloud:
                voices = self.list_voices(timeout_s=5.0)
                return True, f"连接成功，可用音色 {len(voices)} 个"

            info = self.health_check(timeout_s=3.0)
            voices = self.list_voices(timeout_s=3.0)
            probe_voice = voices[0]["id"] if voices else "zf_001"
            self.synthesize(
                SynthesisRequest(
                    task_id="probe_test_connection",
                    text="测试",
                    speaker_meta=SpeakerMeta(display_name="测试"),
                    voice_params=VoiceParams(base_voice_id=probe_voice, speed_ratio=1.0),
                ),
                priority=True,
            )
            return True, f"连接成功 ({info.get('engine', 'TTS')} / {info.get('device', 'cpu')})"
        except Exception as exc:
            return False, f"连接失败: {exc}"

    def synthesize(
        self,
        req: SynthesisRequest,
        priority: bool = False,
        stop_event: threading.Event | None = None,
    ) -> SynthesisResult:
        """Send TTS request with Spec §9.3 retry policy (15s timeout, 2x 5xx/net retries, no 4xx retry)."""
        if priority:
            with self.priority_gate.live_priority():
                return self._do_synthesize(req)
        self.priority_gate.wait_if_live_active(stop_event=stop_event)
        return self._do_synthesize(req)

    def _post_with_retry(
        self,
        url: str,
        payload: dict,
        task_id: str,
        *,
        extra_headers: dict[str, str] | None = None,
        params: dict[str, str] | None = None,
    ) -> httpx.Response:
        last_err: Exception | None = None
        max_attempts = 1 + len(self.RETRY_BACKOFFS)

        for attempt in range(max_attempts):
            try:
                resp = self._client.post(url, json=payload, headers=extra_headers, params=params)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                if attempt < len(self.RETRY_BACKOFFS):
                    logger.warning(
                        "TTS 请求网络/超时异常，准备重试 (%d/%d): task=%s err=%s",
                        attempt + 1,
                        len(self.RETRY_BACKOFFS),
                        task_id,
                        exc,
                    )
                    time.sleep(self.RETRY_BACKOFFS[attempt])
                    continue
                logger.error("TTS 请求连续失败 (%d 次): task=%s err=%s", max_attempts, task_id, exc)
                raise TtsClientError(f"TTS network/timeout error after {max_attempts} attempts: {exc}") from exc

            if resp.status_code == 200:
                return resp

            err_code, err_msg = self._extract_http_error(resp)
            # Spec §9.3: 4xx client errors MUST NOT be retried (except 429 rate-limit)
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                logger.error("TTS 4xx 错误 (%d %s): task=%s msg=%s", resp.status_code, err_code, task_id, err_msg)
                raise TtsClientError(
                    f"TTS client error ({resp.status_code} {err_code}): {err_msg}",
                    status_code=resp.status_code,
                    code=err_code,
                )

            last_err = TtsClientError(
                f"TTS server error ({resp.status_code} {err_code}): {err_msg}",
                status_code=resp.status_code,
                code=err_code,
            )
            if attempt < len(self.RETRY_BACKOFFS):
                logger.warning("TTS %d 错误 (%s)，准备重试: task=%s", resp.status_code, err_code, task_id)
                time.sleep(self.RETRY_BACKOFFS[attempt])
                continue
            logger.error("TTS 连续失败 (%d %s): task=%s msg=%s", resp.status_code, err_code, task_id, err_msg)
            raise last_err

        raise TtsClientError(f"TTS synthesis failed: {last_err}")

    @staticmethod
    def _extract_http_error(resp: httpx.Response) -> tuple[str, str]:
        err_code = ""
        err_msg = resp.text[:300]
        try:
            body = resp.json()
            if isinstance(body, dict):
                if isinstance(body.get("error"), dict):
                    err_code = str(body["error"].get("code") or body["error"].get("type") or "")
                    err_msg = str(body["error"].get("message") or err_msg)
                elif isinstance(body.get("base_resp"), dict):
                    err_code = str(body["base_resp"].get("status_code") or "")
                    err_msg = str(body["base_resp"].get("status_msg") or err_msg)
                else:
                    err_code = str(body.get("code") or "")
                    err_msg = str(body.get("message") or err_msg)
        except Exception:
            pass
        return err_code, err_msg

    def _download_clean_url(self, audio_url: str) -> bytes:
        """Download temporary signed audio URL (e.g. DashScope OSS) without leaking API Authorization header."""
        with httpx.Client(
            timeout=httpx.Timeout(self.timeout_s),
            follow_redirects=True,
            transport=self._transport,
            trust_env=not self._is_local,
        ) as dl_client:
            resp = dl_client.get(audio_url)
            if resp.status_code != 200 or not resp.content:
                raise TtsClientError(
                    f"下载云端生成音频失败 (HTTP {resp.status_code})",
                    status_code=resp.status_code,
                )
            return resp.content

    def _do_synthesize(self, req: SynthesisRequest) -> SynthesisResult:
        if self.protocol == "prts":
            return self._synthesize_prts(req)
        if self.protocol == "gpt_sovits_v2":
            return self._synthesize_gpt_sovits_v2(req)
        if self.protocol == "minimax":
            return self._synthesize_minimax(req)
        if self.protocol == "qwen_dashscope":
            return self._synthesize_qwen_dashscope(req)
        if self.protocol in ("openai", "siliconflow"):
            return self._synthesize_openai(req)
        if self.protocol == "volcengine_doubao":
            return self._synthesize_volcengine_doubao(req)
        if self.protocol == "fish_audio":
            return self._synthesize_fish_audio(req)
        if self.protocol == "elevenlabs":
            return self._synthesize_elevenlabs(req)
        raise TtsClientError(f"Unsupported TTS protocol: {self.protocol}")

    def _synthesize_gpt_sovits_v2(self, req: SynthesisRequest) -> SynthesisResult:
        """Synthesize using GPT-SoVITS api_v2.py (`POST /tts`) with bound character reference audio."""
        ref_audio = (req.voice_params.ref_audio_path or "").strip()
        if not ref_audio:
            raise TtsClientError(
                f"角色「{req.speaker_meta.display_name or '旁白'}」尚未绑定本地参考音频，"
                "请先在「音色路由 → 批量扫描本地语音目录」为其绑定 .wav/.ogg 参考音频。",
                status_code=400,
                code="MISSING_REF_AUDIO",
            )
        url = resolve_endpoint_url(self.base_url, "gpt_sovits_v2")
        speed = max(0.5, min(2.0, float(req.voice_params.speed_ratio)))
        payload = {
            "text": req.text,
            "text_lang": "zh",
            "ref_audio_path": ref_audio,
            "prompt_text": (req.voice_params.ref_text or "").strip(),
            "prompt_lang": "zh",
            "speed_factor": round(speed, 2),
            "media_type": "wav",
            "streaming_mode": False,
        }
        resp = self._post_with_retry(url, payload, req.task_id)
        ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(resp.content)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=ogg_bytes,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    def _synthesize_prts(self, req: SynthesisRequest) -> SynthesisResult:
        resp = self._post_with_retry("/api/v1/synthesize", req.to_payload(), req.task_id)
        task_id = resp.headers.get("X-Task-Id", req.task_id)
        dur_ms = int(resp.headers.get("X-Audio-Duration-Ms", "0") or "0")
        sr = int(resp.headers.get("X-Sample-Rate", "24000") or "24000")
        return SynthesisResult(
            task_id=task_id,
            audio_bytes=resp.content,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    def _synthesize_minimax(self, req: SynthesisRequest) -> SynthesisResult:
        url = resolve_endpoint_url(self.base_url, "minimax")
        voice_id = resolve_cloud_voice_id(req.voice_params.base_voice_id, "minimax", req.speaker_meta.display_name)
        speed = max(0.5, min(2.0, float(req.voice_params.speed_ratio)))
        payload = {
            "model": self.model or "speech-2.8-hd",
            "text": req.text,
            "stream": False,
            "output_format": "hex",
            "voice_setting": {
                "voice_id": voice_id,
                "speed": round(speed, 2),
                "vol": 1.0,
                "pitch": 0,
            },
            "audio_setting": {
                "sample_rate": 32000,
                "bitrate": 128000,
                "format": "mp3",
                "channel": 1,
            },
        }
        max_attempts = 1 + len(self.RETRY_BACKOFFS)
        last_err: Exception | None = None
        for attempt in range(max_attempts):
            resp = self._post_with_retry(url, payload, req.task_id)
            try:
                body = resp.json()
            except Exception as exc:
                raise TtsClientError(f"MiniMax 返回非 JSON 响应: {resp.text[:200]}") from exc

            base_resp = body.get("base_resp") or {}
            status_code = int(base_resp.get("status_code") or 0)
            if status_code != 0:
                status_msg = str(base_resp.get("status_msg") or "MiniMax API error")
                err = TtsClientError(
                    f"MiniMax 错误 ({status_code}): {status_msg}",
                    status_code=200,
                    code=str(status_code),
                )
                if status_code in _MINIMAX_RETRYABLE_CODES and attempt < len(self.RETRY_BACKOFFS):
                    last_err = err
                    time.sleep(self.RETRY_BACKOFFS[attempt])
                    continue
                raise err

            data = body.get("data") or {}
            audio_field = str(data.get("audio") or "").strip()
            if not audio_field:
                raise TtsClientError("MiniMax 响应缺少 data.audio 字段")
            if audio_field.startswith("http://") or audio_field.startswith("https://"):
                raw_audio = self._download_clean_url(audio_field)
            else:
                try:
                    raw_audio = bytes.fromhex(audio_field)
                except ValueError as exc:
                    raise TtsClientError(f"MiniMax data.audio 十六进制解析失败: {exc}") from exc

            ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(raw_audio)
            extra = body.get("extra_info") or {}
            if not dur_ms and extra.get("audio_length"):
                dur_ms = int(extra["audio_length"])
            return SynthesisResult(
                task_id=req.task_id,
                audio_bytes=ogg_bytes,
                duration_ms=dur_ms,
                sample_rate=sr,
            )

        raise TtsClientError(f"MiniMax 合成失败: {last_err}")

    def _synthesize_qwen_dashscope(self, req: SynthesisRequest) -> SynthesisResult:
        url = resolve_endpoint_url(self.base_url, "qwen_dashscope")
        voice_id = resolve_cloud_voice_id(
            req.voice_params.base_voice_id, "qwen_dashscope", req.speaker_meta.display_name
        )
        payload = {
            "model": self.model or "qwen3-tts-flash",
            "input": {
                "text": req.text,
                "voice": voice_id,
                "language_type": "Auto",
            },
        }
        resp = self._post_with_retry(url, payload, req.task_id)
        try:
            body = resp.json()
        except Exception as exc:
            raise TtsClientError(f"阿里云百炼 Qwen-TTS 返回非 JSON 响应: {resp.text[:200]}") from exc

        if body.get("code"):
            raise TtsClientError(
                f"Qwen-TTS 错误 ({body.get('code')}): {body.get('message', '')}",
                status_code=200,
                code=str(body.get("code")),
            )

        audio_obj = (body.get("output") or {}).get("audio") or {}
        audio_url = str(audio_obj.get("url") or "").strip()
        audio_b64 = str(audio_obj.get("data") or "").strip()
        if audio_url:
            raw_audio = self._download_clean_url(audio_url)
        elif audio_b64:
            raw_audio = base64.b64decode(audio_b64)
        else:
            raise TtsClientError("Qwen-TTS 响应缺少 output.audio.url 或 output.audio.data")

        ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(raw_audio)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=ogg_bytes,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    def _synthesize_openai(self, req: SynthesisRequest) -> SynthesisResult:
        proto = self.protocol if self.protocol in ("openai", "siliconflow") else "openai"
        url = resolve_endpoint_url(self.base_url, proto)
        voice_id = resolve_cloud_voice_id(req.voice_params.base_voice_id, proto, req.speaker_meta.display_name)
        speed = max(0.25, min(4.0, float(req.voice_params.speed_ratio)))
        default_model = TTS_PROTOCOL_SPECS[proto]["default_model"]
        payload = {
            "model": self.model or default_model,
            "input": req.text,
            "voice": voice_id,
            "speed": round(speed, 2),
            "response_format": "wav",
        }
        resp = self._post_with_retry(url, payload, req.task_id)
        ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(resp.content)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=ogg_bytes,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    def _synthesize_volcengine_doubao(self, req: SynthesisRequest) -> SynthesisResult:
        """Synthesize via Volcengine Doubao HTTP TTS (`openspeech.bytedance.com/api/v1/tts`)."""
        appid, token = parse_volcengine_credentials(self.app_id, self.api_key)
        if not appid or not token:
            raise TtsClientError(
                "火山引擎豆包需要同时配置 AppID 与 Access Token（可在「引擎与环境设置」填写 AppID 与 API Key，或在 API Key 中填 AppID:Token）。",
                status_code=401,
                code="NO_VOLC_CREDS",
            )
        url = resolve_endpoint_url(self.base_url, "volcengine_doubao")
        voice_id = resolve_cloud_voice_id(
            req.voice_params.base_voice_id, "volcengine_doubao", req.speaker_meta.display_name
        )
        # S_* cloned voices run on volcano_icl; preset bigtts voices default to volcano_tts unless overridden
        if voice_id.startswith("S_"):
            cluster = "volcano_icl"
        elif self.model and self.model != "volcano_icl":
            cluster = self.model
        else:
            cluster = "volcano_tts"
        speed = max(0.2, min(3.0, float(req.voice_params.speed_ratio)))
        payload = {
            "app": {
                "appid": appid,
                "token": token,
                "cluster": cluster,
            },
            "user": {"uid": "prts_voice_companion"},
            "audio": {
                "voice_type": voice_id,
                "encoding": "wav",
                "speed_ratio": round(speed, 2),
                "volume_ratio": 1.0,
                "pitch_ratio": 1.0,
            },
            "request": {
                "reqid": str(uuid.uuid4()),
                "text": req.text,
                "text_type": "plain",
                "operation": "query",
            },
        }
        resp = self._post_with_retry(
            url,
            payload,
            req.task_id,
            extra_headers={"Authorization": f"Bearer;{token}"},
        )
        try:
            body = resp.json()
        except Exception as exc:
            raise TtsClientError(f"火山引擎豆包返回非 JSON 响应: {resp.text[:200]}") from exc
        code = int(body.get("code") or 0)
        if code not in (0, 3000):
            raise TtsClientError(
                f"火山引擎豆包错误 ({code}): {body.get('message') or '合成失败'}",
                status_code=200,
                code=str(code),
            )
        audio_b64 = str(body.get("data") or "").strip()
        if not audio_b64:
            raise TtsClientError("火山引擎豆包响应缺少 data 音频字段")
        raw_audio = base64.b64decode(audio_b64)
        ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(raw_audio)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=ogg_bytes,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    def _synthesize_fish_audio(self, req: SynthesisRequest) -> SynthesisResult:
        """Synthesize via Fish Audio REST API (`POST /v1/tts`)."""
        url = resolve_endpoint_url(self.base_url, "fish_audio")
        voice_id = resolve_cloud_voice_id(
            req.voice_params.base_voice_id, "fish_audio", req.speaker_meta.display_name
        )
        speed = max(0.5, min(2.0, float(req.voice_params.speed_ratio)))
        payload = {
            "text": req.text,
            "reference_id": voice_id,
            "format": "wav",
            "prosody": {"speed": round(speed, 2)},
        }
        resp = self._post_with_retry(
            url,
            payload,
            req.task_id,
            extra_headers={"model": self.model or "s1"},
        )
        ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(resp.content)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=ogg_bytes,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    def _synthesize_elevenlabs(self, req: SynthesisRequest) -> SynthesisResult:
        """Synthesize via ElevenLabs REST API (`POST /v1/text-to-speech/{voice_id}`)."""
        base = resolve_endpoint_url(self.base_url, "elevenlabs").rstrip("/")
        voice_id = resolve_cloud_voice_id(
            req.voice_params.base_voice_id, "elevenlabs", req.speaker_meta.display_name
        )
        url = f"{base}/{voice_id}" if base.endswith("/text-to-speech") else base
        speed = max(0.7, min(1.2, float(req.voice_params.speed_ratio)))
        payload = {
            "text": req.text,
            "model_id": self.model or "eleven_multilingual_v2",
            "voice_settings": {
                "stability": 0.5,
                "similarity_boost": 0.75,
                "speed": round(speed, 2),
            },
        }
        resp = self._post_with_retry(
            url,
            payload,
            req.task_id,
            params={"output_format": "mp3_44100_128"},
        )
        ogg_bytes, dur_ms, sr = transcode_to_ogg_vorbis(resp.content)
        return SynthesisResult(
            task_id=req.task_id,
            audio_bytes=ogg_bytes,
            duration_ms=dur_ms,
            sample_rate=sr,
        )

    @staticmethod
    def _format_minimax_error(status_code: int, status_msg: str) -> str:
        hint = _MINIMAX_ERROR_HINTS.get(status_code, "")
        if hint:
            return f"MiniMax 错误 ({status_code}): {hint}（原始信息：{status_msg}）"
        return f"MiniMax 错误 ({status_code}): {status_msg}"

    def upload_minimax_audio(
        self,
        audio_bytes: bytes,
        filename: str = "clone_sample.wav",
        purpose: str = "voice_clone",
        content_type: str = "audio/wav",
    ) -> int:
        """Upload local audio bytes to MiniMax `POST /v1/files/upload` and return `file_id`."""
        if not self.api_key:
            raise TtsClientError("请先在「引擎与环境设置」配置 MiniMax API Key", status_code=401, code="NO_API_KEY")
        origin = resolve_minimax_api_origin(self.base_url)
        url = f"{origin}/v1/files/upload"
        resp = self._client.post(
            url,
            data={"purpose": purpose},
            files={"file": (filename, audio_bytes, content_type)},
            timeout=max(30.0, float(self.timeout_s)),
        )
        if resp.status_code != 200:
            code, msg = self._extract_http_error(resp)
            raise TtsClientError(f"MiniMax 上传音频失败 (HTTP {resp.status_code} {code}): {msg}", status_code=resp.status_code, code=code)
        try:
            body = resp.json()
        except Exception as exc:
            raise TtsClientError(f"MiniMax 上传返回非 JSON 响应: {resp.text[:200]}") from exc

        base_resp = body.get("base_resp") or {}
        st_code = int(base_resp.get("status_code") or 0)
        if st_code != 0:
            raise TtsClientError(
                self._format_minimax_error(st_code, str(base_resp.get("status_msg") or "")),
                status_code=200,
                code=str(st_code),
            )
        file_id = (body.get("file") or {}).get("file_id")
        if not file_id:
            raise TtsClientError("MiniMax 上传响应缺少 file.file_id 字段")
        return int(file_id)

    def clone_minimax_voice(
        self,
        file_id: int,
        voice_id: str,
        *,
        prompt_file_id: int | None = None,
        prompt_text: str = "",
        preview_text: str = "",
        model: str = "",
        language_boost: str = "Chinese",
        need_noise_reduction: bool = True,
        need_volume_normalization: bool = True,
    ) -> dict:
        """Call MiniMax `POST /v1/voice_clone` to register a cloned voice_id."""
        if not self.api_key:
            raise TtsClientError("请先在「引擎与环境设置」配置 MiniMax API Key", status_code=401, code="NO_API_KEY")
        ok_vid, vid_err = validate_minimax_voice_id(voice_id)
        if not ok_vid:
            raise TtsClientError(vid_err, status_code=400, code="INVALID_VOICE_ID")

        origin = resolve_minimax_api_origin(self.base_url)
        url = f"{origin}/v1/voice_clone"
        payload: dict = {
            "file_id": int(file_id),
            "voice_id": voice_id.strip(),
            "need_noise_reduction": bool(need_noise_reduction),
            "need_volume_normalization": bool(need_volume_normalization),
        }
        if language_boost:
            payload["language_boost"] = language_boost
        if prompt_file_id is not None and (prompt_text or "").strip():
            pt = prompt_text.strip()
            if pt[-1] not in "。！？.!?…":
                pt += "。"
            payload["clone_prompt"] = {
                "prompt_audio": int(prompt_file_id),
                "prompt_text": pt,
            }
        if (preview_text or "").strip():
            payload["text"] = preview_text.strip()[:1000]
            payload["model"] = (model or self.model or "speech-2.8-hd").strip()

        resp = self._post_with_retry(url, payload, task_id=f"clone_{voice_id}")
        try:
            body = resp.json()
        except Exception as exc:
            raise TtsClientError(f"MiniMax 复刻返回非 JSON 响应: {resp.text[:200]}") from exc

        base_resp = body.get("base_resp") or {}
        st_code = int(base_resp.get("status_code") or 0)
        if st_code != 0:
            raise TtsClientError(
                self._format_minimax_error(st_code, str(base_resp.get("status_msg") or "")),
                status_code=200,
                code=str(st_code),
            )
        return {
            "voice_id": voice_id.strip(),
            "file_id": int(file_id),
            "demo_audio": str(body.get("demo_audio") or "").strip(),
            "extra_info": body.get("extra_info") or {},
            "input_sensitive": body.get("input_sensitive", False),
        }

    def clone_minimax_from_local_files(
        self,
        audio_paths: list[Path],
        voice_id: str,
        *,
        prompt_audio_path: Path | None = None,
        prompt_text: str = "",
        preview_text: str = "",
        model: str = "",
        language_boost: str = "Chinese",
        need_noise_reduction: bool = True,
        need_volume_normalization: bool = True,
    ) -> dict:
        """End-to-end MiniMax clone: prepare WAV (>=10s) -> upload -> voice_clone."""
        ok_vid, vid_err = validate_minimax_voice_id(voice_id)
        if not ok_vid:
            raise TtsClientError(vid_err, status_code=400, code="INVALID_VOICE_ID")

        raw_bytes, fname, ctype, dur_s = prepare_minimax_clone_wav_bytes(audio_paths)
        file_id = self.upload_minimax_audio(raw_bytes, filename=fname, purpose="voice_clone", content_type=ctype)

        prompt_file_id: int | None = None
        if prompt_audio_path is not None and prompt_audio_path.is_file() and (prompt_text or "").strip():
            p_dur = _probe_audio_duration_s(prompt_audio_path)
            if 1.0 <= p_dur < 8.0 and prompt_audio_path.stat().st_size <= _MINIMAX_MAX_UPLOAD_BYTES:
                try:
                    p_ext = prompt_audio_path.suffix.lower()
                    if p_ext in _MINIMAX_DIRECT_EXTS:
                        mime_map = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4"}
                        p_bytes, p_name, p_mime = prompt_audio_path.read_bytes(), f"prompt{p_ext}", mime_map[p_ext]
                    else:
                        data, sr = _decode_audio_bytes_float32(prompt_audio_path.read_bytes())
                        if data.ndim > 1:
                            data = data.mean(axis=1)
                        buf = io.BytesIO()
                        with SNDFILE_LOCK:
                            sf.write(buf, data, int(sr), format="WAV", subtype="PCM_16")
                        p_bytes, p_name, p_mime = buf.getvalue(), "prompt.wav", "audio/wav"
                    prompt_file_id = self.upload_minimax_audio(
                        p_bytes,
                        filename=p_name,
                        purpose="prompt_audio",
                        content_type=p_mime,
                    )
                except Exception as exc:
                    logger.warning("可选示例音频上传失败，将仅使用主音频复刻: %s", exc)
                    prompt_file_id = None

        res = self.clone_minimax_voice(
            file_id=file_id,
            voice_id=voice_id,
            prompt_file_id=prompt_file_id,
            prompt_text=prompt_text,
            preview_text=preview_text,
            model=model,
            language_boost=language_boost,
            need_noise_reduction=need_noise_reduction,
            need_volume_normalization=need_volume_normalization,
        )
        res["duration_s"] = round(dur_s, 2)
        return res
