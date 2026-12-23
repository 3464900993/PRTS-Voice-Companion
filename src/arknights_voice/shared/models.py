"""Shared data models and constants for Arknights Voice Companion."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Literal


class CacheStatus(IntEnum):
    PENDING = 0
    QUEUED = 1
    DONE = 2
    FAILED = 3


class SceneKind(str, Enum):
    NORMAL_DIALOG = "normal_dialog"
    CENTER_SUBTITLE = "center_subtitle"
    DECISION_OPTIONS = "decision_options"
    LOG_SCREEN = "log_screen"
    BLACK_TRANSITION = "black_transition"
    UNKNOWN = "unknown"


RegistrySource = Literal["log_fallback", "script_exact", "user_locked"]


@dataclass(slots=True)
class StoryLine:
    """Unified internal representation of a single dialogue or narration line."""

    line_uuid: str
    stage_id: str
    line_index: int
    speaker: str
    sprite_id: str = ""
    text: str = ""
    chapter_id: str = ""
    is_narration: bool = False
    raw_text: str = ""


@dataclass(slots=True)
class VoiceParams:
    """TTS synthesis voice parameters."""

    base_voice_id: str
    pitch_offset: float = 0.0
    speed_ratio: float = 1.0
    ref_audio_path: str = ""
    ref_text: str = ""


@dataclass(slots=True)
class VoiceRegistryEntry:
    """Persistent speaker-to-voice mapping stored in SQLite voice_registry."""

    display_name: str
    sprite_id: str  # Empty string "" when missing; NEVER None
    base_voice_id: str
    speed_ratio: float = 1.0
    pitch_offset: float = 0.0
    source: RegistrySource = "script_exact"
    ref_audio_path: str = ""
    ref_text: str = ""


@dataclass(slots=True)
class CacheLineRecord:
    """Row representation of SQLite cache_lines table."""

    line_uuid: str
    stage_id: str
    line_index: int
    speaker_norm: str
    text_norm: str
    audio_path: str
    content_hash: str
    status: CacheStatus = CacheStatus.PENDING


@dataclass(slots=True)
class SpeakerMeta:
    """Speaker metadata transmitted to TTS backend."""

    display_name: str
    sprite_id: str = ""
    emotion_tag: str = "neutral"


@dataclass(slots=True)
class SynthesisRequest:
    """Payload for POST /api/v1/synthesize (Spec §9.2)."""

    task_id: str
    text: str
    speaker_meta: SpeakerMeta
    voice_params: VoiceParams
    output_format: str = "ogg"

    def to_payload(self) -> dict:
        vp: dict = {
            "base_voice_id": self.voice_params.base_voice_id,
            "pitch_offset": self.voice_params.pitch_offset,
            "speed_ratio": self.voice_params.speed_ratio,
        }
        if self.voice_params.ref_audio_path:
            vp["ref_audio_path"] = self.voice_params.ref_audio_path
        if self.voice_params.ref_text:
            vp["ref_text"] = self.voice_params.ref_text
        return {
            "task_id": self.task_id,
            "text": self.text,
            "speaker_meta": {
                "display_name": self.speaker_meta.display_name,
                "sprite_id": self.speaker_meta.sprite_id,
                "emotion_tag": self.speaker_meta.emotion_tag,
            },
            "voice_params": vp,
            "output_format": self.output_format,
        }


@dataclass(slots=True)
class SynthesisResult:
    """Result from POST /api/v1/synthesize."""

    task_id: str
    audio_bytes: bytes
    duration_ms: int
    sample_rate: int


@dataclass(slots=True)
class MatchResult:
    """Result of matching an OCR dialogue line against cached SQLite lines."""

    record: CacheLineRecord
    score: float
    match_kind: str


@dataclass(slots=True)
class ReviewItem:
    """Item displayed in the floating review drawer for one-click replay."""

    line_uuid: str
    stage_id: str
    speaker: str
    text: str
    audio_path: str
    timestamp: float = 0.0
    extra: dict = field(default_factory=dict)
