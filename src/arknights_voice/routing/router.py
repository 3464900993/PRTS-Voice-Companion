"""Four-tier short-circuit voice routing engine (Spec §4.1)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import threading
from typing import Any, Callable

from arknights_voice.routing.local_voice_scanner import LocalVoiceLibraryIndex
from arknights_voice.routing.operator_presets import (
    MYSTERY_VOICE,
    NARRATION_VOICE,
    OPERATOR_ALIASES,
    OPERATOR_PRESETS,
)
from arknights_voice.routing.prts_metadata import PrtsMetadataClient, PrtsMetadataStore
from arknights_voice.routing.vlm_stub import VlmAnalyzerStub
from arknights_voice.shared.logging_setup import get_logger
from arknights_voice.routing.voice_assigner import (
    VoiceAssigner,
    detect_gender_from_name,
    extract_emotion_and_speed_delta,
)
from arknights_voice.shared.models import RegistrySource, SceneKind, SpeakerMeta, VoiceParams
from arknights_voice.shared.normalize import canonicalize_sprite_id, is_generic_crowd_name, normalize_speaker
from arknights_voice.storage.registry_repo import VoiceRegistryRepository


logger = get_logger("router")


@dataclass(slots=True)
class RoutingDecision:
    tier: str  # "L1" | "L2" | "L3" | "L4"
    speaker_meta: SpeakerMeta
    voice_params: VoiceParams
    source: RegistrySource | str


class VoiceRouter:
    """Short-circuit L1 -> L2 -> L3(Stub) -> L4 voice router backed by SQLite voice_registry."""

    def __init__(
        self,
        registry: VoiceRegistryRepository,
        voices_dir: Path | str | None = None,
        vlm_analyzer: VlmAnalyzerStub | None = None,
        prts_metadata: PrtsMetadataStore | None = None,
        prts_client: PrtsMetadataClient | None = None,
        prts_npc_vlm_enabled: bool = True,
        voice_library: LocalVoiceLibraryIndex | None = None,
    ) -> None:
        self.registry = registry
        self.assigner = VoiceAssigner(voices_dir=voices_dir)
        self.vlm = vlm_analyzer or VlmAnalyzerStub()
        self.prts_metadata = prts_metadata
        self.prts_client = prts_client
        self.prts_npc_vlm_enabled = bool(prts_npc_vlm_enabled)
        self.voice_library = voice_library
        self._vlm_lock = threading.Lock()
        self._vlm_inflight: set[tuple[str, str]] = set()
        self._prts_sprite_lock = threading.Lock()
        self._prts_sprite_locks: dict[str, threading.Lock] = {}
        self._prts_sprite_failed_keys: set[str] = set()

    def detect_known_gender(self, norm_name: str, sprite_id: str = "") -> str:
        """Zero-cost L2 gender lookup: local presets/keywords -> synced PRTS operators -> cached VLM sprite tag."""
        g = detect_gender_from_name(norm_name, sprite_id)
        if g in ("female", "male"):
            return g
        if self.prts_metadata is not None:
            pg = self.prts_metadata.lookup_operator_gender(norm_name, sprite_id)
            if pg in ("female", "male"):
                return pg
            if sprite_id:
                vg = self.prts_metadata.get_vlm_sprite_gender(sprite_id)
                if vg in ("female", "male", "masked"):
                    return vg
        return "unknown"

    def _resolve_prts_sprite_vlm_gender(self, norm_name: str, sid: str) -> str | None:
        """On-demand RAM-only PRTS sprite lookup + local VLM classification (never persists images)."""
        if (
            not sid
            or not self.prts_npc_vlm_enabled
            or not self.vlm.enabled
            or self.prts_metadata is None
            or self.prts_client is None
        ):
            return None

        resolved = self.prts_metadata.lookup_sprite_url(sid)
        if resolved is None:
            return None
        matched_key, url = resolved

        # Deduplicate concurrent worker threads asking for the exact same unknown sprite
        with self._prts_sprite_lock:
            key_lock = self._prts_sprite_locks.setdefault(matched_key, threading.Lock())

        with key_lock:
            cached = self.prts_metadata.get_vlm_sprite_gender(matched_key)
            if cached in ("female", "male", "masked"):
                return cached
            if matched_key in self._prts_sprite_failed_keys:
                return None

            img_bgr = self.prts_client.fetch_sprite_image_bgr(url)
            if img_bgr is None:
                self._prts_sprite_failed_keys.add(matched_key)
                return None

            attrs = self.vlm.analyze_sprite(img_bgr, display_name=norm_name, pre_cropped=True)
            if attrs is None:
                self._prts_sprite_failed_keys.add(matched_key)
                return None

            if attrs.masked_or_silhouette:
                self.prts_metadata.set_vlm_sprite_gender(matched_key, "masked")
                logger.info(
                    "L3 PRTS 按需立绘 VLM 判定完成: speaker=%s sprite=%s -> masked (不保存图片)",
                    norm_name,
                    matched_key,
                )
                return "masked"
            if attrs.gender in ("female", "male"):
                self.prts_metadata.set_vlm_sprite_gender(matched_key, attrs.gender)
                logger.info(
                    "L3 PRTS 按需立绘 VLM 判定完成: speaker=%s sprite=%s -> gender=%s (不保存图片)",
                    norm_name,
                    matched_key,
                    attrs.gender,
                )
                return attrs.gender
            self._prts_sprite_failed_keys.add(matched_key)
            return None

    def apply_prts_operator_genders_to_unlocked_registry(self) -> int:
        """Align unlocked registry rows whose current voice conflicts with newly synced PRTS operator gender."""
        if self.prts_metadata is None:
            return 0
        updated_count = 0
        for entry in self.registry.list_all():
            if entry.source == "user_locked":
                continue
            gender = self.prts_metadata.lookup_operator_gender(entry.display_name, entry.sprite_id)
            if gender not in ("female", "male"):
                continue
            vid_low = (entry.base_voice_id or "").lower()
            is_f = "zf_" in vid_low and "zm_" not in vid_low
            is_m = "zm_" in vid_low and "zf_" not in vid_low
            # Only auto-correct unlocked L1 Kokoro voices that clearly mismatch gender (never touch custom/cloud IDs)
            if gender == "female" and is_m:
                new_params, _ = self.assigner.allocate_voice(entry.display_name, entry.sprite_id, gender_hint="female")
            elif gender == "male" and is_f:
                new_params, _ = self.assigner.allocate_voice(entry.display_name, entry.sprite_id, gender_hint="male")
            else:
                continue
            if self.registry.update_unlocked_voice(
                entry.display_name,
                entry.sprite_id,
                new_params.base_voice_id,
                speed_ratio=new_params.speed_ratio,
                pitch_offset=new_params.pitch_offset,
            ):
                updated_count += 1
        return updated_count

    def import_voiced_operators(
        self,
        voiced_records: list[dict[str, str]],
    ) -> dict[str, int]:
        """Import voiced operators paired with PRTS gender index without altering any existing registry rows.

        Each item in ``voiced_records`` is ``{"display_name": str, "char_id": str, "gender": str}``.
        New operators receive gender-matched L1 voices (preferring ``OPERATOR_PRESETS``, falling back to
        ``VoiceAssigner`` with gender hint) and optional reference audio auto-claimed from the remembered
        local voice library. Existing characters in ``voice_registry`` are skipped untouched.
        """
        existing_names = {e.display_name for e in self.registry.list_all()}
        seen_names: set[str] = set()
        batch_rows: list[tuple[str, str, str, float, float, str, str]] = []
        n_female = 0
        n_male = 0
        n_unknown = 0

        for rec in voiced_records or []:
            raw_name = str(rec.get("display_name") or "").strip()
            if not raw_name:
                continue
            display_name = OPERATOR_ALIASES.get(raw_name, raw_name)
            if display_name in seen_names:
                continue
            seen_names.add(display_name)

            raw_cid = str(rec.get("char_id") or "").strip()
            sid = canonicalize_sprite_id(raw_cid)

            gender = str(rec.get("gender") or "").strip().lower()
            if gender not in ("female", "male"):
                gender = self.detect_known_gender(display_name, sid)

            if display_name in OPERATOR_PRESETS:
                preset = OPERATOR_PRESETS[display_name]
                params = VoiceParams(
                    base_voice_id=preset.base_voice_id,
                    pitch_offset=preset.pitch_offset,
                    speed_ratio=preset.speed_ratio,
                )
                if gender not in ("female", "male"):
                    if preset.base_voice_id.startswith("zf_"):
                        gender = "female"
                    elif preset.base_voice_id.startswith("zm_"):
                        gender = "male"
            else:
                gender_hint = gender if gender in ("female", "male") else None
                params, _ = self.assigner.allocate_voice(display_name, sid, gender_hint=gender_hint)

            if gender == "female":
                n_female += 1
            elif gender == "male":
                n_male += 1
            else:
                n_unknown += 1

            ref_p = ""
            ref_t = ""
            if display_name not in existing_names and self.voice_library is not None:
                hit = self.voice_library.lookup(display_name, sprite_id=sid)
                if hit is not None:
                    ref_p, ref_t = hit

            batch_rows.append(
                (
                    display_name,
                    sid,
                    params.base_voice_id,
                    params.speed_ratio,
                    params.pitch_offset,
                    ref_p,
                    ref_t,
                )
            )

        added, skipped_existing, auto_bound_ref = self.registry.import_operators_preserve_existing(batch_rows)
        return {
            "total": len(batch_rows),
            "added": added,
            "skipped_existing": skipped_existing,
            "female": n_female,
            "male": n_male,
            "unknown": n_unknown,
            "auto_bound_ref": auto_bound_ref,
        }

    def _schedule_async_vlm_refinement(
        self,
        norm_name: str,
        sid: str,
        frame_bgr: Any,
        current_voice_id: str,
        on_refined: Callable[[str], None] | None,
    ) -> None:
        key = (norm_name, sid)
        with self._vlm_lock:
            if key in self._vlm_inflight:
                return
            self._vlm_inflight.add(key)
        frame_copy = frame_bgr.copy() if hasattr(frame_bgr, "copy") else frame_bgr

        def _worker() -> None:
            try:
                attrs = self.vlm.analyze_sprite(frame_copy, display_name=norm_name)
                if attrs is None:
                    return
                if attrs.masked_or_silhouette:
                    new_params = VoiceParams(
                        base_voice_id=MYSTERY_VOICE.base_voice_id,
                        pitch_offset=MYSTERY_VOICE.pitch_offset,
                        speed_ratio=MYSTERY_VOICE.speed_ratio,
                    )
                    need_update = current_voice_id != new_params.base_voice_id
                elif attrs.gender in ("female", "male"):
                    want_prefix = "zf_" if attrs.gender == "female" else "zm_"
                    need_update = not current_voice_id.startswith(want_prefix)
                    new_params, _ = self.assigner.allocate_voice(norm_name, sid, gender_hint=attrs.gender)
                else:
                    return

                if need_update:
                    updated = self.registry.update_unlocked_voice(
                        norm_name,
                        sid,
                        new_params.base_voice_id,
                        speed_ratio=new_params.speed_ratio,
                        pitch_offset=new_params.pitch_offset,
                    )
                    if updated:
                        logger.info(
                            "L3 VLM 后台校正未知角色音色: speaker=%s %s -> %s (gender=%s masked=%s)",
                            norm_name,
                            current_voice_id,
                            new_params.base_voice_id,
                            attrs.gender,
                            attrs.masked_or_silhouette,
                        )
                        if on_refined is not None:
                            try:
                                on_refined(norm_name)
                            except Exception:
                                pass
            finally:
                with self._vlm_lock:
                    self._vlm_inflight.discard(key)

        threading.Thread(target=_worker, name=f"vlm-{norm_name}", daemon=True).start()

    def _auto_claim_library_ref(self, entry, raw_sid: str = "") -> tuple[str, str]:
        """Auto-claim reference audio from remembered local voice library when entry has no ref yet."""
        if entry.ref_audio_path or self.voice_library is None:
            return entry.ref_audio_path, entry.ref_text
        hit = self.voice_library.lookup(entry.display_name, sprite_id=entry.sprite_id or raw_sid)
        if hit is None:
            return entry.ref_audio_path, entry.ref_text
        ref_p, ref_t = hit
        self.registry.bind_reference_audio(entry.display_name, entry.sprite_id, ref_p, ref_t)
        logger.info("按需从本地语音库自动认领参考音频: speaker=%s -> %s", entry.display_name, ref_p)
        return ref_p, ref_t

    def is_unique_character_name(self, display_name: str) -> bool:
        """Return True if display_name refers to a single named individual/operator (not a generic crowd role)."""
        norm_name = normalize_speaker(display_name)
        if not norm_name or norm_name == "???":
            return False
        canonical = OPERATOR_ALIASES.get(norm_name, norm_name)
        if canonical in OPERATOR_PRESETS:
            return True
        if self.prts_metadata is not None:
            if canonical in self.prts_metadata.operator_genders or norm_name in self.prts_metadata.operator_genders:
                return True
            if self.prts_metadata.resolve_operator_cn_name(canonical):
                return True
        return not is_generic_crowd_name(norm_name)

    def route(
        self,
        display_name: str | None,
        sprite_id: str = "",
        scene_kind: SceneKind = SceneKind.NORMAL_DIALOG,
        frame_bgr: Any = None,
        allow_blocking_vlm: bool = True,
        on_async_voice_refined: Callable[[str], None] | None = None,
    ) -> RoutingDecision:
        """Resolve a speaker into deterministic VoiceParams and SpeakerMeta."""
        norm_name = normalize_speaker(display_name)
        raw_sid = (sprite_id or "").strip()
        reg_sid = canonicalize_sprite_id(raw_sid)

        # L4: Pure narration (empty speaker) or mystery ("???")
        if not norm_name:
            return RoutingDecision(
                tier="L4",
                speaker_meta=SpeakerMeta(display_name="", sprite_id="", emotion_tag="neutral"),
                voice_params=VoiceParams(
                    base_voice_id=NARRATION_VOICE.base_voice_id,
                    pitch_offset=NARRATION_VOICE.pitch_offset,
                    speed_ratio=NARRATION_VOICE.speed_ratio,
                ),
                source="narration",
            )

        if norm_name == "???":
            return RoutingDecision(
                tier="L4",
                speaker_meta=SpeakerMeta(display_name="???", sprite_id=reg_sid, emotion_tag="mystery"),
                voice_params=VoiceParams(
                    base_voice_id=MYSTERY_VOICE.base_voice_id,
                    pitch_offset=MYSTERY_VOICE.pitch_offset,
                    speed_ratio=MYSTERY_VOICE.speed_ratio,
                ),
                source="mystery",
            )

        # L1: Known operator preset intercept (0 compute) — always shares a single registry row per operator
        canonical_name = OPERATOR_ALIASES.get(norm_name, norm_name)
        if canonical_name in OPERATOR_PRESETS:
            preset = OPERATOR_PRESETS[canonical_name]
            # Still consult registry so user_locked overrides always win (Spec §4.3)
            entry = self.registry.resolve_or_register(
                display_name=canonical_name,
                sprite_id=reg_sid,
                allocator=lambda: VoiceParams(
                    base_voice_id=preset.base_voice_id,
                    pitch_offset=preset.pitch_offset,
                    speed_ratio=preset.speed_ratio,
                ),
                source="script_exact" if reg_sid else "log_fallback",
                share_by_name=True,
            )
            ref_p, ref_t = self._auto_claim_library_ref(entry, raw_sid)
            return RoutingDecision(
                tier="L1",
                speaker_meta=SpeakerMeta(display_name=canonical_name, sprite_id=entry.sprite_id, emotion_tag="neutral"),
                voice_params=VoiceParams(
                    base_voice_id=entry.base_voice_id,
                    pitch_offset=entry.pitch_offset,
                    speed_ratio=entry.speed_ratio,
                    ref_audio_path=ref_p,
                    ref_text=ref_t,
                ),
                source=entry.source,
            )

        # L2 / L3(VLM): Named NPCs & crowd differentiation persisted in SQLite voice_registry
        share_by_name = self.is_unique_character_name(norm_name)
        emotion_tag, _ = extract_emotion_and_speed_delta(norm_name)
        allocated_fresh = False
        need_async_vlm = False

        # Resolve slow off-DB L3 PRTS on-demand sprite VLM OUTSIDE SQLite write lock so batch concurrency never stalls
        pre_resolved_gender = self.detect_known_gender(norm_name, raw_sid)
        already_registered = (
            self.registry.get(norm_name, reg_sid) is not None
            or self.registry.get(norm_name, "") is not None
            or (share_by_name and self.registry.get_preferred_by_name(norm_name) is not None)
        )
        if (
            pre_resolved_gender == "unknown"
            and frame_bgr is None
            and raw_sid
            and scene_kind == SceneKind.NORMAL_DIALOG
            and self.prts_npc_vlm_enabled
            and self.vlm.enabled
            and self.prts_metadata is not None
            and self.prts_client is not None
            and not already_registered
        ):
            prts_vlm_res = self._resolve_prts_sprite_vlm_gender(norm_name, raw_sid)
            if prts_vlm_res in ("female", "male", "masked"):
                pre_resolved_gender = prts_vlm_res

        def _allocate_npc() -> VoiceParams:
            nonlocal allocated_fresh, need_async_vlm
            allocated_fresh = True
            if pre_resolved_gender == "masked":
                return VoiceParams(
                    base_voice_id=MYSTERY_VOICE.base_voice_id,
                    pitch_offset=MYSTERY_VOICE.pitch_offset,
                    speed_ratio=MYSTERY_VOICE.speed_ratio,
                )
            gender_hint: str | None = pre_resolved_gender if pre_resolved_gender in ("female", "male") else None
            # Only invoke live-frame L3 VLM when L2/PRTS gender is genuinely unknown AND in NORMAL_DIALOG
            if (
                gender_hint is None
                and scene_kind == SceneKind.NORMAL_DIALOG
                and frame_bgr is not None
                and self.vlm.enabled
            ):
                if allow_blocking_vlm:
                    attrs = self.vlm.analyze_sprite(frame_bgr, display_name=norm_name)
                    if attrs is not None:
                        if attrs.masked_or_silhouette:
                            return VoiceParams(
                                base_voice_id=MYSTERY_VOICE.base_voice_id,
                                pitch_offset=MYSTERY_VOICE.pitch_offset,
                                speed_ratio=MYSTERY_VOICE.speed_ratio,
                            )
                        if attrs.gender in ("female", "male"):
                            gender_hint = attrs.gender
                else:
                    need_async_vlm = True
            params, _ = self.assigner.allocate_voice(norm_name, reg_sid, gender_hint=gender_hint)
            logger.info(
                "分配新 NPC 音色: speaker=%s sprite=%s gender_hint=%s -> voice=%s speed=%.2f",
                norm_name,
                reg_sid or "-",
                gender_hint or "auto",
                params.base_voice_id,
                params.speed_ratio,
            )
            return params

        reg_source: RegistrySource = "log_fallback" if (scene_kind == SceneKind.LOG_SCREEN or not reg_sid) else "script_exact"
        entry = self.registry.resolve_or_register(
            display_name=norm_name,
            sprite_id=reg_sid,
            allocator=_allocate_npc,
            source=reg_source,
            share_by_name=share_by_name,
        )
        if allocated_fresh and need_async_vlm and frame_bgr is not None:
            self._schedule_async_vlm_refinement(
                norm_name=norm_name,
                sid=entry.sprite_id,
                frame_bgr=frame_bgr,
                current_voice_id=entry.base_voice_id,
                on_refined=on_async_voice_refined,
            )
        ref_p, ref_t = self._auto_claim_library_ref(entry, raw_sid)
        return RoutingDecision(
            tier="L2",
            speaker_meta=SpeakerMeta(display_name=norm_name, sprite_id=entry.sprite_id, emotion_tag=emotion_tag),
            voice_params=VoiceParams(
                base_voice_id=entry.base_voice_id,
                pitch_offset=entry.pitch_offset,
                speed_ratio=entry.speed_ratio,
                ref_audio_path=ref_p,
                ref_text=ref_t,
            ),
            source=entry.source,
        )
