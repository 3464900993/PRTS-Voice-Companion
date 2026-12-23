"""Story script & audio cache integrity / consistency verifier and self-healing helper."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from mutagen.oggvorbis import OggVorbis

from arknights_voice.routing.operator_presets import OPERATOR_ALIASES
from arknights_voice.script_parser.loader import StageScriptInfo, load_stage_lines
from arknights_voice.shared.logging_setup import get_logger
from arknights_voice.shared.models import CacheStatus, StoryLine
from arknights_voice.shared.normalize import (
    canonicalize_sprite_id,
    compute_content_hash,
    is_generic_crowd_name,
    normalize_speaker,
    normalize_text,
    render_text_for_tts,
)
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.storage.registry_repo import VoiceRegistryRepository

logger = get_logger("integrity")


def is_valid_ogg_file(path: Path) -> bool:
    """Fast structural integrity check: exists, non-empty, OggS magic header, valid Vorbis duration."""
    try:
        if not path.is_file():
            return False
        if path.stat().st_size < 64:
            return False
        with path.open("rb") as fh:
            if fh.read(4) != b"OggS":
                return False
        ogg = OggVorbis(str(path))
        return ogg.info is not None and float(getattr(ogg.info, "length", 0.0)) > 0.0
    except Exception:
        return False


@dataclass(slots=True)
class StageIntegrityReport:
    chapter_id: str
    stage_id: str
    display_name: str
    script_path: Path
    remote_story_txt: str = ""
    script_missing: bool = False
    script_parse_error: str = ""
    total_script_lines: int = 0
    valid_lines: int = 0
    missing_lines: int = 0
    corrupt_audio_lines: int = 0
    stale_hash_lines: int = 0
    orphan_db_lines: int = 0
    repair_lines: list[StoryLine] = field(default_factory=list)

    @property
    def is_complete(self) -> bool:
        return (
            not self.script_missing
            and not self.script_parse_error
            and self.missing_lines == 0
            and self.corrupt_audio_lines == 0
            and self.stale_hash_lines == 0
        )


@dataclass(slots=True)
class IntegrityAuditReport:
    scope_label: str
    checked_stages: int = 0
    complete_stages: int = 0
    incomplete_stages: int = 0
    script_missing_stages: int = 0
    script_error_stages: int = 0
    total_lines: int = 0
    valid_lines: int = 0
    missing_lines: int = 0
    corrupt_audio_lines: int = 0
    stale_hash_lines: int = 0
    orphan_db_lines: int = 0
    db_only_checked: int = 0
    db_only_corrupt: int = 0
    repaired_db_markers: int = 0
    stage_reports: list[StageIntegrityReport] = field(default_factory=list)
    stages_needing_script_download: list[StageScriptInfo] = field(default_factory=list)
    lines_needing_repair: list[StoryLine] = field(default_factory=list)

    @property
    def has_issues(self) -> bool:
        return (
            self.incomplete_stages > 0
            or self.script_missing_stages > 0
            or self.script_error_stages > 0
            or self.db_only_corrupt > 0
            or self.orphan_db_lines > 0
        )

    @property
    def has_repairable_work(self) -> bool:
        return bool(self.stages_needing_script_download or self.lines_needing_repair)

    def format_summary(self) -> str:
        lines: list[str] = [f"校验范围：{self.scope_label}"]
        if self.checked_stages > 0:
            lines.append(
                f"关卡检查：共 {self.checked_stages} 关（✅ 完整 {self.complete_stages} 关 / ⚠️ 待修复 {self.incomplete_stages} 关）"
            )
            lines.append(
                f"台词统计：总计 {self.total_lines} 句 · ✅ 完好 {self.valid_lines} · "
                f"⚪ 缺失 {self.missing_lines} · 💥 文件丢失/损坏 {self.corrupt_audio_lines} · "
                f"🔄 文本/音色变更过期 {self.stale_hash_lines}"
            )
            if self.script_missing_stages > 0:
                lines.append(f"☁️ 尚未下载剧本：{self.script_missing_stages} 关")
            if self.script_error_stages > 0:
                lines.append(f"❌ 剧本解析异常：{self.script_error_stages} 关")
            if self.orphan_db_lines > 0:
                lines.append(f"🧹 已清理过期冗余索引：{self.orphan_db_lines} 条")
        if self.db_only_checked > 0:
            lines.append(
                f"全库磁盘校验：共核对 {self.db_only_checked} 条已缓存音频，发现丢失/损坏 {self.db_only_corrupt} 条"
            )
        if self.repaired_db_markers > 0:
            lines.append(f"已自动重置 {self.repaired_db_markers} 条异常索引状态并刷新章节树徽章。")
        if not self.has_issues:
            lines.append("✅ 所有检查项均完好一致，无需修复！")
        return "\n".join(lines)


def _lookup_registered_voice(
    registry_repo: VoiceRegistryRepository,
    speaker_norm: str,
    sprite_id: str,
):
    """Read-only registry lookup (never mutates/allocates during an integrity check)."""
    canonical_name = OPERATOR_ALIASES.get(speaker_norm, speaker_norm)
    canon_sid = canonicalize_sprite_id(sprite_id)
    for name in (canonical_name, speaker_norm) if canonical_name != speaker_norm else (speaker_norm,):
        if sprite_id:
            exact = registry_repo.get(name, sprite_id)
            if exact is not None:
                return exact
        if canon_sid and canon_sid != sprite_id:
            canon = registry_repo.get(name, canon_sid)
            if canon is not None:
                return canon
        if not is_generic_crowd_name(name):
            pref = registry_repo.get_preferred_by_name(name)
            if pref is not None:
                return pref
        fb = registry_repo.get(name, "")
        if fb is not None:
            return fb
    # Narration may be registered under ("旁白", "")
    if not speaker_norm:
        return registry_repo.get("旁白", "")
    return None


def audit_stages_integrity(
    stages: list[StageScriptInfo],
    cache_store: CacheStore,
    registry_repo: VoiceRegistryRepository,
    doctor_nickname: str = "",
    fix_db_status: bool = True,
    audit_db_files_when_empty: bool = True,
    scope_label: str = "",
    on_progress: Callable[[int, int, str], None] | None = None,
) -> IntegrityAuditReport:
    """Verify script integrity, SQLite <-> disk .ogg consistency, and text/voice hash alignment.

    - Never creates new voice_registry entries.
    - When fix_db_status=True, resets corrupt/stale DONE records to PENDING and removes obsolete
      orphan rows so chapter tree badges immediately reflect ground truth.
    """
    report = IntegrityAuditReport(scope_label=scope_label or (f"已选 {len(stages)} 个关卡" if stages else "全库已缓存音频"))

    # Mode 1: No specific stages passed -> verify every DONE .ogg file in SQLite against disk!
    if not stages and audit_db_files_when_empty:
        done_recs = cache_store.list_done_records()
        total_recs = len(done_recs)
        bad_uuids: list[str] = []
        for idx, rec in enumerate(done_recs, start=1):
            abs_path = cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
            if not rec.audio_path or not is_valid_ogg_file(abs_path):
                bad_uuids.append(rec.line_uuid)
            if on_progress is not None and (idx == total_recs or idx % 50 == 0):
                on_progress(idx, max(1, total_recs), f"核对磁盘音频 {idx}/{total_recs}…")
        report.db_only_checked = total_recs
        report.db_only_corrupt = len(bad_uuids)
        if fix_db_status and bad_uuids:
            report.repaired_db_markers += cache_store.reset_lines_to_pending(bad_uuids)
        logger.info(
            "全库磁盘音频完整性校验完成: checked=%d corrupt=%d reset=%d",
            report.db_only_checked,
            report.db_only_corrupt,
            report.repaired_db_markers,
        )
        return report

    # Mode 2: Verify every requested StageScriptInfo line-by-line
    total_stages = len(stages)
    for idx, st in enumerate(stages, start=1):
        label = st.display_name or st.stage_id
        srep = StageIntegrityReport(
            chapter_id=st.chapter_id,
            stage_id=st.stage_id,
            display_name=label,
            script_path=st.path,
            remote_story_txt=st.remote_story_txt,
        )

        # 1. Script file presence & parseability
        if not st.path.is_file() or st.path.stat().st_size == 0:
            srep.script_missing = True
            report.script_missing_stages += 1
            report.incomplete_stages += 1
            if st.remote_story_txt:
                report.stages_needing_script_download.append(st)
            report.stage_reports.append(srep)
            report.checked_stages += 1
            if on_progress is not None:
                on_progress(idx, total_stages, f"[校验 {idx}/{total_stages}] ☁️ {label}: 本地剧本缺失")
            continue

        try:
            script_lines = load_stage_lines(st)
        except Exception as exc:
            srep.script_parse_error = str(exc)
            report.script_error_stages += 1
            report.incomplete_stages += 1
            report.stage_reports.append(srep)
            report.checked_stages += 1
            if on_progress is not None:
                on_progress(idx, total_stages, f"[校验 {idx}/{total_stages}] ❌ {label}: 解析异常 ({exc})")
            continue

        if not script_lines:
            srep.script_parse_error = "剧本未解析出任何台词"
            report.script_error_stages += 1
            report.incomplete_stages += 1
            report.stage_reports.append(srep)
            report.checked_stages += 1
            if on_progress is not None:
                on_progress(idx, total_stages, f"[校验 {idx}/{total_stages}] ⚠️ {label}: 未解析出有效台词")
            continue

        srep.total_script_lines = len(script_lines)
        db_records = cache_store.get_stage_lines(st.stage_id, only_done=False)
        rec_by_uuid = {r.line_uuid: r for r in db_records}
        valid_uuids = {ln.line_uuid for ln in script_lines}

        reset_uuids: list[str] = []
        for ln in script_lines:
            rec = rec_by_uuid.get(ln.line_uuid)
            if rec is None or rec.status != CacheStatus.DONE:
                srep.missing_lines += 1
                srep.repair_lines.append(ln)
                continue

            # 2. Verify physical .ogg file on disk
            abs_path = cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
            if not rec.audio_path or not is_valid_ogg_file(abs_path):
                srep.corrupt_audio_lines += 1
                srep.repair_lines.append(ln)
                reset_uuids.append(ln.line_uuid)
                continue

            # 3. Verify text / speaker & voice_registry content_hash consistency
            spk_norm = normalize_speaker(ln.speaker)
            txt_norm = normalize_text(ln.text, doctor_nickname=doctor_nickname)
            if rec.text_norm != txt_norm or rec.speaker_norm != spk_norm:
                srep.stale_hash_lines += 1
                srep.repair_lines.append(ln)
                reset_uuids.append(ln.line_uuid)
                continue

            reg = _lookup_registered_voice(registry_repo, spk_norm, ln.sprite_id)
            if reg is not None:
                tts_txt = render_text_for_tts(ln.text, doctor_nickname=doctor_nickname)
                expected_hash = compute_content_hash(
                    text=tts_txt,
                    base_voice_id=reg.base_voice_id,
                    pitch_offset=reg.pitch_offset,
                    speed_ratio=reg.speed_ratio,
                    ref_audio_path=reg.ref_audio_path,
                )
                if rec.content_hash != expected_hash:
                    srep.stale_hash_lines += 1
                    srep.repair_lines.append(ln)
                    reset_uuids.append(ln.line_uuid)
                    continue

            srep.valid_lines += 1

        # 4. Detect obsolete orphan DB rows whose line_uuid disappeared after a hotfix
        orphan_uuids = [r.line_uuid for r in db_records if r.line_uuid not in valid_uuids]
        srep.orphan_db_lines = len(orphan_uuids)

        if fix_db_status:
            if reset_uuids:
                report.repaired_db_markers += cache_store.reset_lines_to_pending(reset_uuids)
            if orphan_uuids:
                report.repaired_db_markers += cache_store.delete_lines_by_uuid(orphan_uuids)

        report.checked_stages += 1
        report.total_lines += srep.total_script_lines
        report.valid_lines += srep.valid_lines
        report.missing_lines += srep.missing_lines
        report.corrupt_audio_lines += srep.corrupt_audio_lines
        report.stale_hash_lines += srep.stale_hash_lines
        report.orphan_db_lines += srep.orphan_db_lines
        if srep.is_complete:
            report.complete_stages += 1
            status_txt = f"✅ 完好 ({srep.valid_lines}/{srep.total_script_lines})"
        else:
            report.incomplete_stages += 1
            report.lines_needing_repair.extend(srep.repair_lines)
            status_txt = (
                f"⚠️ 缺 {srep.missing_lines} / 坏 {srep.corrupt_audio_lines} / "
                f"过期 {srep.stale_hash_lines}（完好 {srep.valid_lines}/{srep.total_script_lines}）"
            )

        report.stage_reports.append(srep)
        if on_progress is not None:
            on_progress(idx, total_stages, f"[校验 {idx}/{total_stages}] {label}: {status_txt}")

    logger.info(
        "剧情完整性校验完成: stages=%d complete=%d incomplete=%d missing=%d corrupt=%d stale=%d orphan=%d",
        report.checked_stages,
        report.complete_stages,
        report.incomplete_stages,
        report.missing_lines,
        report.corrupt_audio_lines,
        report.stale_hash_lines,
        report.orphan_db_lines,
    )
    return report
