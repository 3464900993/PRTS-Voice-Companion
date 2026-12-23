"""Offline .ogg audio cache store with Vorbis Comment AI watermark and SQLite indexing."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import re
import threading
import time
import uuid

from mutagen.oggvorbis import OggVorbis

from arknights_voice.shared.models import CacheLineRecord, CacheStatus
from arknights_voice.storage.database import DatabaseManager


_SAFE_SEGMENT_RE = re.compile(r"[^0-9A-Za-z_\-\u4e00-\u9fff]+")

AI_WATERMARK_COPYRIGHT = "AI Generated"
AI_WATERMARK_COMMENT = "离线 AI 合成语音，非官方配音"

LOG_CAPTURE_DEFAULT_STAGE_ID = "log_capture"
LOG_CAPTURE_STAGE_PREFIX = "log_cap_"
LOG_FOLDER_ID_PREFIX = "fld_"
LIVE_FALLBACK_STAGE_ID = "live_fallback"


@dataclass(slots=True)
class LogFolderRecord:
    """User-created folder/drawer inside Voice Tree's Log/live capture section (max depth 2)."""

    folder_id: str
    name: str
    parent_folder_id: str = ""
    sort_order: int = 0

_BUILTIN_STAGE_LABELS: dict[str, str] = {
    LOG_CAPTURE_DEFAULT_STAGE_ID: "Log 视觉捕获（默认）",
    LIVE_FALLBACK_STAGE_ID: "实时伴随兜底语音",
    "level_rhodes_demo": "示例剧本 · 罗德岛演示",
    "level_victoria_demo": "示例剧本 · 维多利亚演示",
}
_LOG_CAP_TS_RE = re.compile(r"^log_cap_(\d{4})(\d{2})(\d{2})_(\d{2})(\d{2})(\d{2})(?:_(\d+))?$")


def is_log_capture_stage_id(stage_id: str) -> bool:
    """Return True if stage_id lives in the isolated Log visual capture namespace."""
    sid = (stage_id or "").strip()
    return sid == LOG_CAPTURE_DEFAULT_STAGE_ID or sid.startswith(LOG_CAPTURE_STAGE_PREFIX)


def default_stage_display_name(stage_id: str) -> str:
    """Return a human-friendly Chinese default display label for built-in/captured stage IDs."""
    sid = (stage_id or "").strip()
    if not sid:
        return ""
    if sid in _BUILTIN_STAGE_LABELS:
        return _BUILTIN_STAGE_LABELS[sid]
    m = _LOG_CAP_TS_RE.match(sid)
    if m:
        base = f"Log 视觉捕获 · {m.group(2)}-{m.group(3)} {m.group(4)}:{m.group(5)}"
        return f"{base} ({m.group(7)})" if m.group(7) else base
    return sid


def generate_log_capture_stage_id(
    existing_ids: set[str] | None = None,
    now: datetime | None = None,
) -> str:
    """Generate a collision-free internal stage_id in the reserved log_cap_* namespace."""
    dt = now or datetime.now()
    base = f"{LOG_CAPTURE_STAGE_PREFIX}{dt.strftime('%Y%m%d_%H%M%S')}"
    used = existing_ids or set()
    if base not in used:
        return base
    suffix = 2
    while f"{base}_{suffix}" in used:
        suffix += 1
    return f"{base}_{suffix}"


def generate_log_folder_id(
    existing_ids: set[str] | None = None,
    now: datetime | None = None,
) -> str:
    """Generate a collision-free internal folder_id in the reserved fld_* namespace."""
    dt = now or datetime.now()
    base = f"{LOG_FOLDER_ID_PREFIX}{dt.strftime('%Y%m%d_%H%M%S')}"
    used = existing_ids or set()
    if base not in used:
        return base
    suffix = 2
    while f"{base}_{suffix}" in used:
        suffix += 1
    return f"{base}_{suffix}"


def _safe_name(value: str, fallback: str = "unknown") -> str:
    cleaned = _SAFE_SEGMENT_RE.sub("_", (value or "").strip()).strip("_")
    return cleaned or fallback


_MKDIR_LOCK = threading.Lock()


def write_ogg_with_watermark(target_path: Path, audio_bytes: bytes) -> Path:
    """Atomically write .ogg bytes to disk and inject Vorbis Comment AI watermark (Spec §13.3)."""
    with _MKDIR_LOCK:
        target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.{threading.get_ident()}.tmp")
    tmp_path.write_bytes(audio_bytes)
    try:
        ogg = OggVorbis(str(tmp_path))
        ogg["copyright"] = AI_WATERMARK_COPYRIGHT
        ogg["comment"] = AI_WATERMARK_COMMENT
        ogg.save()
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return target_path


def read_ogg_watermark(ogg_path: Path) -> dict[str, str]:
    """Read Vorbis Comment watermark fields from an .ogg file."""
    ogg = OggVorbis(str(ogg_path))
    result: dict[str, str] = {}
    for key in ("copyright", "comment"):
        val = ogg.get(key)
        if val:
            result[key] = str(val[0])
    return result


class CacheStore:
    """Manages offline .ogg cache files and SQLite cache_lines index."""

    def __init__(self, db: DatabaseManager, cache_root: Path | str) -> None:
        self.db = db
        self.cache_root = Path(cache_root)
        self.cache_root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _row_to_record(row) -> CacheLineRecord:
        return CacheLineRecord(
            line_uuid=row["line_uuid"],
            stage_id=row["stage_id"],
            line_index=int(row["line_index"]),
            speaker_norm=row["speaker_norm"],
            text_norm=row["text_norm"],
            audio_path=row["audio_path"],
            content_hash=row["content_hash"],
            status=CacheStatus(int(row["status"])),
        )

    def build_relative_audio_path(self, chapter_id: str, stage_id: str, line_uuid: str) -> str:
        ch = _safe_name(chapter_id, "misc")
        st = _safe_name(stage_id, "unknown_stage")
        lu = _safe_name(line_uuid, "line")
        return f"{ch}/{st}/{lu}.ogg"

    def resolve_audio_path(self, rel_path: str) -> Path:
        return self.cache_root / rel_path

    def get_by_uuid(self, line_uuid: str) -> CacheLineRecord | None:
        row = self.db.get_conn().execute(
            "SELECT line_uuid, stage_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status "
            "FROM cache_lines WHERE line_uuid = ?",
            (line_uuid,),
        ).fetchone()
        return self._row_to_record(row) if row else None

    def is_valid_cached(self, line_uuid: str, expected_content_hash: str) -> CacheLineRecord | None:
        """Check whether a line is already DONE, hash-matching, and physically present on disk."""
        rec = self.get_by_uuid(line_uuid)
        if rec is None or rec.status != CacheStatus.DONE:
            return None
        if rec.content_hash != expected_content_hash:
            return None
        if not rec.audio_path or not self.resolve_audio_path(rec.audio_path).is_file():
            return None
        return rec

    def mark_status(
        self,
        line_uuid: str,
        stage_id: str,
        chapter_id: str,
        line_index: int,
        speaker_norm: str,
        text_norm: str,
        content_hash: str,
        status: CacheStatus,
        audio_path: str = "",
    ) -> None:
        now = time.time()
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO cache_lines "
                "(line_uuid, stage_id, chapter_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(line_uuid) DO UPDATE SET "
                "stage_id = excluded.stage_id, "
                "chapter_id = excluded.chapter_id, "
                "line_index = excluded.line_index, "
                "speaker_norm = excluded.speaker_norm, "
                "text_norm = excluded.text_norm, "
                "audio_path = CASE WHEN excluded.audio_path != '' THEN excluded.audio_path ELSE cache_lines.audio_path END, "
                "content_hash = excluded.content_hash, "
                "status = excluded.status, "
                "updated_at = excluded.updated_at",
                (
                    line_uuid,
                    stage_id,
                    chapter_id,
                    int(line_index),
                    speaker_norm,
                    text_norm,
                    audio_path,
                    content_hash,
                    int(status),
                    now,
                ),
            )

    def save_synthesized_audio(
        self,
        line_uuid: str,
        stage_id: str,
        chapter_id: str,
        line_index: int,
        speaker_norm: str,
        text_norm: str,
        content_hash: str,
        audio_bytes: bytes,
    ) -> CacheLineRecord:
        """Write watermarked .ogg to cache directory tree and commit status=DONE in SQLite."""
        rel_path = self.build_relative_audio_path(chapter_id, stage_id, line_uuid)
        abs_path = self.resolve_audio_path(rel_path)
        write_ogg_with_watermark(abs_path, audio_bytes)
        self.mark_status(
            line_uuid=line_uuid,
            stage_id=stage_id,
            chapter_id=chapter_id,
            line_index=line_index,
            speaker_norm=speaker_norm,
            text_norm=text_norm,
            content_hash=content_hash,
            status=CacheStatus.DONE,
            audio_path=rel_path,
        )
        return CacheLineRecord(
            line_uuid=line_uuid,
            stage_id=stage_id,
            line_index=line_index,
            speaker_norm=speaker_norm,
            text_norm=text_norm,
            audio_path=rel_path,
            content_hash=content_hash,
            status=CacheStatus.DONE,
        )

    def get_stage_lines(self, stage_id: str, only_done: bool = True) -> list[CacheLineRecord]:
        sql = (
            "SELECT line_uuid, stage_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status "
            "FROM cache_lines WHERE stage_id = ?"
        )
        params: list = [stage_id]
        if only_done:
            sql += " AND status = ?"
            params.append(int(CacheStatus.DONE))
        sql += " ORDER BY line_index ASC"
        rows = self.db.get_conn().execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def get_stage_window(
        self, stage_id: str, start_idx: int, end_idx: int, only_done: bool = True
    ) -> list[CacheLineRecord]:
        sql = (
            "SELECT line_uuid, stage_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status "
            "FROM cache_lines WHERE stage_id = ? AND line_index BETWEEN ? AND ?"
        )
        params: list = [stage_id, int(start_idx), int(end_idx)]
        if only_done:
            sql += " AND status = ?"
            params.append(int(CacheStatus.DONE))
        sql += " ORDER BY line_index ASC"
        rows = self.db.get_conn().execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def find_exact_across_stages(
        self, text_norm: str, speaker_norm: str | None = None, only_done: bool = True
    ) -> list[CacheLineRecord]:
        sql = (
            "SELECT line_uuid, stage_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status "
            "FROM cache_lines WHERE text_norm = ?"
        )
        params: list = [text_norm]
        if speaker_norm is not None:
            sql += " AND speaker_norm = ?"
            params.append(speaker_norm)
        if only_done:
            sql += " AND status = ?"
            params.append(int(CacheStatus.DONE))
        sql += " ORDER BY stage_id ASC, line_index ASC"
        rows = self.db.get_conn().execute(sql, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def has_valid_cached_text(self, speaker_norm: str, text_norm: str) -> bool:
        """Check whether an identical (speaker, text) is already DONE and physically present on disk."""
        rows = self.find_exact_across_stages(text_norm=text_norm, speaker_norm=speaker_norm, only_done=True)
        return any(bool(rec.audio_path) and self.resolve_audio_path(rec.audio_path).is_file() for rec in rows)

    def list_done_records(self) -> list[CacheLineRecord]:
        rows = self.db.get_conn().execute(
            "SELECT line_uuid, stage_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status "
            "FROM cache_lines WHERE status = ? ORDER BY stage_id ASC, line_index ASC",
            (int(CacheStatus.DONE),),
        ).fetchall()
        return [self._row_to_record(r) for r in rows]

    def list_stages_summary(self) -> list[dict]:
        rows = self.db.get_conn().execute(
            "SELECT chapter_id, stage_id, "
            "COUNT(*) AS total, "
            "SUM(CASE WHEN status = 2 THEN 1 ELSE 0 END) AS done, "
            "SUM(CASE WHEN status = 3 THEN 1 ELSE 0 END) AS failed "
            "FROM cache_lines GROUP BY chapter_id, stage_id ORDER BY chapter_id, stage_id"
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stage_summary(self, stage_id: str) -> dict | None:
        """Fast single-stage aggregate count using idx_stage_line_index for live UI updates."""
        row = self.db.get_conn().execute(
            "SELECT MAX(chapter_id) AS chapter_id, stage_id, "
            "COUNT(*) AS total, "
            "SUM(CASE WHEN status = 2 THEN 1 ELSE 0 END) AS done, "
            "SUM(CASE WHEN status = 3 THEN 1 ELSE 0 END) AS failed "
            "FROM cache_lines WHERE stage_id = ? GROUP BY stage_id",
            (stage_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def invalidate_line(self, line_uuid: str) -> None:
        """Mark stale line as FAILED/invalidated when hotfix MD5 mismatch occurs."""
        with self.db.transaction() as conn:
            conn.execute(
                "UPDATE cache_lines SET status = ?, updated_at = ? WHERE line_uuid = ?",
                (int(CacheStatus.FAILED), time.time(), line_uuid),
            )

    def reset_lines_to_pending(self, line_uuids: list[str]) -> int:
        """Reset corrupt/stale/missing-file DONE rows back to PENDING so tree status & resume stay honest."""
        if not line_uuids:
            return 0
        now = time.time()
        updated = 0
        with self.db.transaction() as conn:
            for uid in line_uuids:
                cur = conn.execute(
                    "UPDATE cache_lines SET status = ?, updated_at = ? WHERE line_uuid = ? AND status != ?",
                    (int(CacheStatus.PENDING), now, uid, int(CacheStatus.PENDING)),
                )
                updated += int(cur.rowcount)
        return updated

    def delete_lines_by_uuid(self, line_uuids: list[str]) -> int:
        """Remove obsolete orphan DB rows (e.g. removed lines after an official script hotfix)."""
        if not line_uuids:
            return 0
        deleted = 0
        with self.db.transaction() as conn:
            for uid in line_uuids:
                cur = conn.execute("DELETE FROM cache_lines WHERE line_uuid = ?", (uid,))
                deleted += int(cur.rowcount)
        return deleted

    def _remove_audio_file_and_prune(self, rel_path: str) -> bool:
        """Delete a cached .ogg file under cache_root and prune empty parent dirs safely."""
        if not rel_path:
            return False
        try:
            root_resolved = self.cache_root.resolve()
            abs_path = (self.cache_root / rel_path).resolve()
            abs_path.relative_to(root_resolved)
        except Exception:
            return False
        removed = False
        if abs_path.is_file():
            try:
                abs_path.unlink(missing_ok=True)
                removed = True
            except OSError:
                return False
        # Prune empty parent directories up to (but never including) cache_root
        parent = abs_path.parent
        while parent != root_resolved:
            try:
                parent.rmdir()
            except OSError:
                break
            parent = parent.parent
        return removed

    def delete_lines_with_audio(
        self,
        line_uuids: list[str],
        reindex_stages: bool = True,
    ) -> tuple[int, int]:
        """Delete specified cache_lines rows and their unreferenced .ogg files on disk."""
        uids = [u for u in dict.fromkeys(line_uuids) if u]
        if not uids:
            return 0, 0
        affected_stages: set[str] = set()
        candidate_paths: set[str] = set()
        deleted_rows = 0
        with self.db.transaction() as conn:
            for uid in uids:
                row = conn.execute(
                    "SELECT stage_id, audio_path FROM cache_lines WHERE line_uuid = ?",
                    (uid,),
                ).fetchone()
                if row is None:
                    continue
                if row["stage_id"]:
                    affected_stages.add(str(row["stage_id"]))
                if row["audio_path"]:
                    candidate_paths.add(str(row["audio_path"]))
                cur = conn.execute("DELETE FROM cache_lines WHERE line_uuid = ?", (uid,))
                deleted_rows += int(cur.rowcount)

            if reindex_stages:
                for sid in affected_stages:
                    rem = conn.execute(
                        "SELECT line_uuid FROM cache_lines WHERE stage_id = ? "
                        "ORDER BY line_index ASC, rowid ASC",
                        (sid,),
                    ).fetchall()
                    for new_idx, r in enumerate(rem):
                        conn.execute(
                            "UPDATE cache_lines SET line_index = ? WHERE line_uuid = ?",
                            (new_idx, str(r["line_uuid"])),
                        )

            still_used: set[str] = set()
            for rel in candidate_paths:
                ref = conn.execute(
                    "SELECT 1 FROM cache_lines WHERE audio_path = ? LIMIT 1",
                    (rel,),
                ).fetchone()
                if ref is not None:
                    still_used.add(rel)

        deleted_files = 0
        for rel in candidate_paths - still_used:
            if self._remove_audio_file_and_prune(rel):
                deleted_files += 1
        return deleted_rows, deleted_files

    def delete_stages_cache(
        self,
        stage_ids: list[str],
        cleanup_log_meta_for: set[str] | None = None,
    ) -> tuple[int, int]:
        """Delete all cached voice rows and .ogg files for given stage_ids.

        If stage_id is in cleanup_log_meta_for (non-script Log/live stages), also remove
        its stage_aliases and log_stage_layout entries.
        """
        sids = [s for s in dict.fromkeys(stage_ids) if s]
        if not sids:
            return 0, 0
        cleanup_set = cleanup_log_meta_for or set()
        candidate_paths: set[str] = set()
        deleted_rows = 0
        with self.db.transaction() as conn:
            for sid in sids:
                rows = conn.execute(
                    "SELECT audio_path FROM cache_lines WHERE stage_id = ?",
                    (sid,),
                ).fetchall()
                for r in rows:
                    if r["audio_path"]:
                        candidate_paths.add(str(r["audio_path"]))
                cur = conn.execute("DELETE FROM cache_lines WHERE stage_id = ?", (sid,))
                deleted_rows += int(cur.rowcount)
                if sid in cleanup_set:
                    conn.execute("DELETE FROM stage_aliases WHERE stage_id = ?", (sid,))
                    conn.execute("DELETE FROM log_stage_layout WHERE stage_id = ?", (sid,))

            still_used: set[str] = set()
            for rel in candidate_paths:
                ref = conn.execute(
                    "SELECT 1 FROM cache_lines WHERE audio_path = ? LIMIT 1",
                    (rel,),
                ).fetchone()
                if ref is not None:
                    still_used.add(rel)

        deleted_files = 0
        for rel in candidate_paths - still_used:
            if self._remove_audio_file_and_prune(rel):
                deleted_files += 1
        return deleted_rows, deleted_files

    def add_manual_log_line(
        self,
        stage_id: str,
        speaker_norm: str,
        text_norm: str,
        insert_after_index: int | None = None,
        insert_position_1based: int | None = None,
        chapter_id: str = "log_visual",
    ) -> CacheLineRecord:
        """Insert a user-authored dialogue line at an exact position and reindex 0..N contiguously."""
        sid = (stage_id or "").strip()
        if not sid:
            raise ValueError("stage_id 不能为空")
        if not (text_norm or "").strip():
            raise ValueError("台词正文不能为空")
        now = time.time()
        line_uuid = f"manual_{uuid.uuid4().hex[:16]}"
        with self.db.transaction() as conn:
            ch_row = conn.execute(
                "SELECT chapter_id FROM cache_lines WHERE stage_id = ? LIMIT 1",
                (sid,),
            ).fetchone()
            eff_chapter = str(ch_row["chapter_id"]) if (ch_row is not None and ch_row["chapter_id"]) else chapter_id

            existing_rows = conn.execute(
                "SELECT line_uuid, line_index FROM cache_lines WHERE stage_id = ? "
                "ORDER BY line_index ASC, rowid ASC",
                (sid,),
            ).fetchall()
            ordered_uuids = [str(r["line_uuid"]) for r in existing_rows]

            if insert_position_1based is not None:
                new_idx = max(0, min(int(insert_position_1based) - 1, len(ordered_uuids)))
            elif insert_after_index is not None:
                new_idx = max(0, min(int(insert_after_index) + 1, len(ordered_uuids)))
            else:
                new_idx = len(ordered_uuids)

            conn.execute(
                "INSERT INTO cache_lines "
                "(line_uuid, stage_id, chapter_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, '', '', ?, ?)",
                (
                    line_uuid,
                    sid,
                    eff_chapter,
                    new_idx,
                    speaker_norm,
                    text_norm,
                    int(CacheStatus.PENDING),
                    now,
                ),
            )
            ordered_uuids.insert(new_idx, line_uuid)
            for idx, uid in enumerate(ordered_uuids):
                conn.execute(
                    "UPDATE cache_lines SET line_index = ? WHERE line_uuid = ?",
                    (idx, uid),
                )
        return CacheLineRecord(
            line_uuid=line_uuid,
            stage_id=sid,
            line_index=new_idx,
            speaker_norm=speaker_norm,
            text_norm=text_norm,
            audio_path="",
            content_hash="",
            status=CacheStatus.PENDING,
        )

    def move_log_line_to_position(
        self,
        stage_id: str,
        line_uuid: str,
        target_position_1based: int,
    ) -> int:
        """Atomically move line_uuid to 1-based target_position, shifting neighbors so indices stay 0..N-1.

        Does NOT modify audio files or trigger TTS re-synthesis. Returns final 1-based position.
        """
        sid = (stage_id or "").strip()
        if not sid or not line_uuid:
            raise ValueError("stage_id 与 line_uuid 不能为空")
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT line_uuid FROM cache_lines WHERE stage_id = ? "
                "ORDER BY line_index ASC, rowid ASC",
                (sid,),
            ).fetchall()
            ordered_uuids = [str(r["line_uuid"]) for r in rows]
            if line_uuid not in ordered_uuids:
                raise ValueError(f"找不到台词记录: {line_uuid}")
            old_idx = ordered_uuids.index(line_uuid)
            target_idx = max(0, min(int(target_position_1based) - 1, len(ordered_uuids) - 1))
            ordered_uuids.pop(old_idx)
            ordered_uuids.insert(target_idx, line_uuid)
            for idx, uid in enumerate(ordered_uuids):
                conn.execute(
                    "UPDATE cache_lines SET line_index = ? WHERE line_uuid = ?",
                    (idx, uid),
                )
        return target_idx + 1

    def update_manual_log_line(
        self,
        line_uuid: str,
        speaker_norm: str,
        text_norm: str,
    ) -> tuple[CacheLineRecord, bool]:
        """Update speaker/text of a Log/live capture line; clears stale audio when content changes."""
        if not (text_norm or "").strip():
            raise ValueError("台词正文不能为空")
        now = time.time()
        stale_audio_path = ""
        changed = False
        with self.db.transaction() as conn:
            row = conn.execute(
                "SELECT line_uuid, stage_id, line_index, speaker_norm, text_norm, audio_path, content_hash, status "
                "FROM cache_lines WHERE line_uuid = ?",
                (line_uuid,),
            ).fetchone()
            if row is None:
                raise ValueError(f"找不到台词记录: {line_uuid}")
            rec = self._row_to_record(row)
            if rec.speaker_norm == speaker_norm and rec.text_norm == text_norm:
                return rec, False
            changed = True
            if rec.audio_path:
                stale_audio_path = rec.audio_path
            conn.execute(
                "UPDATE cache_lines "
                "SET speaker_norm = ?, text_norm = ?, audio_path = '', content_hash = '', status = ?, updated_at = ? "
                "WHERE line_uuid = ?",
                (speaker_norm, text_norm, int(CacheStatus.PENDING), now, line_uuid),
            )
            still_used = False
            if stale_audio_path:
                ref = conn.execute(
                    "SELECT 1 FROM cache_lines WHERE audio_path = ? LIMIT 1",
                    (stale_audio_path,),
                ).fetchone()
                still_used = ref is not None
            updated = CacheLineRecord(
                line_uuid=rec.line_uuid,
                stage_id=rec.stage_id,
                line_index=rec.line_index,
                speaker_norm=speaker_norm,
                text_norm=text_norm,
                audio_path="",
                content_hash="",
                status=CacheStatus.PENDING,
            )

        if stale_audio_path and not still_used:
            self._remove_audio_file_and_prune(stale_audio_path)
        return updated, changed

    def get_stage_chapter_id(self, stage_id: str, default: str = "log_visual") -> str:
        row = self.db.get_conn().execute(
            "SELECT chapter_id FROM cache_lines WHERE stage_id = ? AND chapter_id != '' LIMIT 1",
            (stage_id,),
        ).fetchone()
        return str(row["chapter_id"]) if row is not None else default

    def invalidate_speaker_lines(self, speaker_norm: str) -> int:
        """Invalidate all cached lines for a speaker (e.g. after fixing gender/voice in registry)."""
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE cache_lines SET status = ?, updated_at = ? WHERE speaker_norm = ? AND status = ?",
                (int(CacheStatus.PENDING), time.time(), speaker_norm, int(CacheStatus.DONE)),
            )
            return int(cur.rowcount)

    # ---------------- Stage display aliases & isolated Log buckets ----------------

    def get_next_line_index(self, stage_id: str) -> int:
        """Return next sequential line_index for appending new captured lines to a stage."""
        row = self.db.get_conn().execute(
            "SELECT MAX(line_index) AS max_idx FROM cache_lines WHERE stage_id = ?",
            (stage_id,),
        ).fetchone()
        if row is None or row["max_idx"] is None:
            return 0
        return int(row["max_idx"]) + 1

    def get_stage_alias(self, stage_id: str) -> str | None:
        row = self.db.get_conn().execute(
            "SELECT display_name FROM stage_aliases WHERE stage_id = ?",
            (stage_id,),
        ).fetchone()
        return str(row["display_name"]) if row is not None else None

    def list_stage_aliases(self) -> dict[str, str]:
        rows = self.db.get_conn().execute(
            "SELECT stage_id, display_name FROM stage_aliases ORDER BY stage_id ASC"
        ).fetchall()
        return {str(r["stage_id"]): str(r["display_name"]) for r in rows}

    def set_stage_alias(self, stage_id: str, display_name: str) -> str:
        """Upsert a user display alias without mutating internal stage_id or disk paths."""
        sid = (stage_id or "").strip()
        if not sid:
            raise ValueError("stage_id must not be empty")
        cleaned = (display_name or "").strip()
        if not cleaned:
            self.delete_stage_alias(sid)
            return ""
        now = time.time()
        with self.db.transaction() as conn:
            conn.execute(
                "INSERT INTO stage_aliases (stage_id, display_name, updated_at) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(stage_id) DO UPDATE SET "
                "display_name = excluded.display_name, "
                "updated_at = excluded.updated_at",
                (sid, cleaned, now),
            )
        return cleaned

    def delete_stage_alias(self, stage_id: str) -> bool:
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM stage_aliases WHERE stage_id = ?", (stage_id,))
            return int(cur.rowcount) > 0

    def resolve_stage_display_name(
        self,
        stage_id: str,
        aliases: dict[str, str] | None = None,
        catalog_labels: dict[str, str] | None = None,
    ) -> str:
        """Resolve display name: official catalog > user alias > built-in Chinese default > raw ID."""
        sid = (stage_id or "").strip()
        if not sid:
            return ""
        if catalog_labels and sid in catalog_labels and catalog_labels[sid]:
            return catalog_labels[sid]
        if aliases is not None:
            alias = aliases.get(sid)
        else:
            alias = self.get_stage_alias(sid)
        if alias:
            return alias
        return default_stage_display_name(sid)

    def find_log_stage_by_alias(self, display_name: str) -> str | None:
        """Find an existing isolated Log capture stage_id matching the given display name."""
        cleaned = (display_name or "").strip()
        if not cleaned:
            return None
        rows = self.db.get_conn().execute(
            "SELECT stage_id FROM stage_aliases WHERE display_name = ? ORDER BY updated_at DESC",
            (cleaned,),
        ).fetchall()
        for r in rows:
            sid = str(r["stage_id"])
            if is_log_capture_stage_id(sid):
                return sid
        if cleaned == _BUILTIN_STAGE_LABELS.get(LOG_CAPTURE_DEFAULT_STAGE_ID):
            return LOG_CAPTURE_DEFAULT_STAGE_ID
        return None

    def get_or_create_log_capture_stage(self, custom_name: str = "") -> tuple[str, str]:
        """Resolve (isolated_stage_id, display_label) for a Track 2 Log visual AFK session.

        - Blank custom_name reuses the default 'log_capture' bucket.
        - Non-empty custom_name reuses an existing log_* bucket with that alias, or creates a new
          'log_cap_<timestamp>' bucket so it can NEVER collide with ArknightsGameData stage IDs.
        """
        cleaned = (custom_name or "").strip()
        if not cleaned:
            return (
                LOG_CAPTURE_DEFAULT_STAGE_ID,
                self.resolve_stage_display_name(LOG_CAPTURE_DEFAULT_STAGE_ID),
            )

        existing = self.find_log_stage_by_alias(cleaned)
        if existing is not None:
            self.set_stage_alias(existing, cleaned)
            return existing, cleaned

        conn = self.db.get_conn()
        used_ids = {
            str(r[0])
            for r in conn.execute(
                "SELECT DISTINCT stage_id FROM cache_lines "
                "UNION SELECT stage_id FROM stage_aliases"
            ).fetchall()
        }
        new_sid = generate_log_capture_stage_id(existing_ids=used_ids)
        self.set_stage_alias(new_sid, cleaned)
        return new_sid, cleaned

    # ---------------- Dual-level Log folders & drag-and-drop ordering ----------------

    def list_log_folders(self) -> list[LogFolderRecord]:
        rows = self.db.get_conn().execute(
            "SELECT folder_id, name, parent_folder_id, sort_order "
            "FROM log_folders ORDER BY parent_folder_id ASC, sort_order ASC, folder_id ASC"
        ).fetchall()
        return [
            LogFolderRecord(
                folder_id=str(r["folder_id"]),
                name=str(r["name"]),
                parent_folder_id=str(r["parent_folder_id"] or ""),
                sort_order=int(r["sort_order"]),
            )
            for r in rows
        ]

    def get_log_folder(self, folder_id: str) -> LogFolderRecord | None:
        if not folder_id:
            return None
        row = self.db.get_conn().execute(
            "SELECT folder_id, name, parent_folder_id, sort_order "
            "FROM log_folders WHERE folder_id = ?",
            (folder_id,),
        ).fetchone()
        if row is None:
            return None
        return LogFolderRecord(
            folder_id=str(row["folder_id"]),
            name=str(row["name"]),
            parent_folder_id=str(row["parent_folder_id"] or ""),
            sort_order=int(row["sort_order"]),
        )

    def get_log_folder_depth(self, folder_id: str) -> int:
        """Return 0 for root (''), 1 for top-level folder, 2 for subfolder, -1 if missing."""
        if not folder_id:
            return 0
        rec = self.get_log_folder(folder_id)
        if rec is None:
            return -1
        return 1 if not rec.parent_folder_id else 2

    def has_child_log_folders(self, folder_id: str) -> bool:
        if not folder_id:
            return False
        row = self.db.get_conn().execute(
            "SELECT 1 FROM log_folders WHERE parent_folder_id = ? LIMIT 1",
            (folder_id,),
        ).fetchone()
        return row is not None

    def list_log_stage_layouts(self) -> dict[str, tuple[str, int]]:
        rows = self.db.get_conn().execute(
            "SELECT stage_id, folder_id, sort_order FROM log_stage_layout"
        ).fetchall()
        return {
            str(r["stage_id"]): (str(r["folder_id"] or ""), int(r["sort_order"]))
            for r in rows
        }

    def _next_container_sort_order(self, conn, container_id: str) -> int:
        row_f = conn.execute(
            "SELECT MAX(sort_order) FROM log_folders WHERE parent_folder_id = ?",
            (container_id,),
        ).fetchone()
        row_s = conn.execute(
            "SELECT MAX(sort_order) FROM log_stage_layout WHERE folder_id = ?",
            (container_id,),
        ).fetchone()
        max_f = int(row_f[0]) if row_f is not None and row_f[0] is not None else -1
        max_s = int(row_s[0]) if row_s is not None and row_s[0] is not None else -1
        return max(max_f, max_s) + 1

    def create_log_folder(self, name: str, parent_folder_id: str = "") -> LogFolderRecord:
        """Create a Log drawer/folder (max depth 2: root -> L1 folder -> L2 subfolder)."""
        cleaned = (name or "").strip()
        if not cleaned:
            raise ValueError("文件夹名称不能为空")
        parent_id = (parent_folder_id or "").strip()
        now = time.time()
        with self.db.transaction() as conn:
            if parent_id:
                prow = conn.execute(
                    "SELECT parent_folder_id FROM log_folders WHERE folder_id = ?",
                    (parent_id,),
                ).fetchone()
                if prow is None:
                    raise ValueError(f"父级文件夹不存在: {parent_id}")
                if str(prow["parent_folder_id"] or ""):
                    raise ValueError("子文件夹内不能再创建子文件夹（最多支持两层文件夹）")
            existing = {
                str(r[0]) for r in conn.execute("SELECT folder_id FROM log_folders").fetchall()
            }
            fid = generate_log_folder_id(existing_ids=existing)
            sort_order = self._next_container_sort_order(conn, parent_id)
            conn.execute(
                "INSERT INTO log_folders (folder_id, name, parent_folder_id, sort_order, updated_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (fid, cleaned, parent_id, sort_order, now),
            )
        return LogFolderRecord(
            folder_id=fid,
            name=cleaned,
            parent_folder_id=parent_id,
            sort_order=sort_order,
        )

    def rename_log_folder(self, folder_id: str, new_name: str) -> str:
        cleaned = (new_name or "").strip()
        if not cleaned:
            raise ValueError("文件夹名称不能为空")
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE log_folders SET name = ?, updated_at = ? WHERE folder_id = ?",
                (cleaned, time.time(), folder_id),
            )
            if int(cur.rowcount) == 0:
                raise ValueError(f"文件夹不存在: {folder_id}")
        return cleaned

    def delete_log_folder(self, folder_id: str) -> tuple[int, int]:
        """Delete a folder without deleting any audio: move direct stages to parent & promote subfolders to root."""
        now = time.time()
        with self.db.transaction() as conn:
            frow = conn.execute(
                "SELECT parent_folder_id FROM log_folders WHERE folder_id = ?",
                (folder_id,),
            ).fetchone()
            if frow is None:
                return 0, 0
            parent_id = str(frow["parent_folder_id"] or "")

            # 1. Promote any child subfolders to root ('') while preserving their internal stages
            child_folders = [
                str(r["folder_id"])
                for r in conn.execute(
                    "SELECT folder_id FROM log_folders WHERE parent_folder_id = ? ORDER BY sort_order ASC, folder_id ASC",
                    (folder_id,),
                ).fetchall()
            ]
            next_root_order = self._next_container_sort_order(conn, "")
            for cfid in child_folders:
                conn.execute(
                    "UPDATE log_folders SET parent_folder_id = '', sort_order = ?, updated_at = ? WHERE folder_id = ?",
                    (next_root_order, now, cfid),
                )
                next_root_order += 1

            # 2. Relocate direct stages to parent_id (L1 parent if deleting L2, or root '' if deleting L1)
            child_stages = [
                str(r["stage_id"])
                for r in conn.execute(
                    "SELECT stage_id FROM log_stage_layout WHERE folder_id = ? ORDER BY sort_order ASC, stage_id ASC",
                    (folder_id,),
                ).fetchall()
            ]
            next_stage_order = self._next_container_sort_order(conn, parent_id)
            for sid in child_stages:
                conn.execute(
                    "UPDATE log_stage_layout SET folder_id = ?, sort_order = ?, updated_at = ? WHERE stage_id = ?",
                    (parent_id, next_stage_order, now, sid),
                )
                next_stage_order += 1

            # 3. Remove the folder row itself
            conn.execute("DELETE FROM log_folders WHERE folder_id = ?", (folder_id,))
            return len(child_stages), len(child_folders)

    def get_log_container_entries(
        self,
        container_id: str,
        extra_stage_ids: list[str] | set[str],
        folders: list[LogFolderRecord] | None = None,
        stage_layouts: dict[str, tuple[str, int]] | None = None,
    ) -> list[tuple[str, str]]:
        """Return ordered [('folder'|'stage', id), ...] inside container_id (''=root or folder_id)."""
        all_folders = folders if folders is not None else self.list_log_folders()
        valid_folder_ids = {f.folder_id for f in all_folders}
        layouts = stage_layouts if stage_layouts is not None else self.list_log_stage_layouts()

        placed: list[tuple[int, int, str, str]] = []
        unplaced_stages: list[str] = []

        for f in all_folders:
            effective_parent = f.parent_folder_id if f.parent_folder_id in valid_folder_ids else ""
            if effective_parent == container_id:
                placed.append((f.sort_order, 0, f.folder_id, "folder"))

        for sid in sorted(set(extra_stage_ids)):
            if sid in layouts:
                f_id, order = layouts[sid]
                effective_folder = f_id if f_id in valid_folder_ids else ""
                if effective_folder == container_id:
                    placed.append((order, 1, sid, "stage"))
            elif container_id == "":
                unplaced_stages.append(sid)

        placed.sort(key=lambda item: (item[0], item[1], item[2]))
        result = [(kind, item_id) for _, _, item_id, kind in placed]
        for sid in unplaced_stages:
            result.append(("stage", sid))
        return result

    def can_drop_log_item(
        self,
        item_kind: str,
        item_id: str,
        target_container_id: str,
    ) -> bool:
        """Check whether moving (item_kind, item_id) into target_container_id respects max-depth-2 rules."""
        if item_kind not in ("folder", "stage") or not item_id:
            return False
        target_cid = (target_container_id or "").strip()
        target_depth = self.get_log_folder_depth(target_cid)
        if target_depth < 0:
            return False
        if item_kind == "stage":
            return target_depth in (0, 1, 2)

        # item_kind == "folder"
        src = self.get_log_folder(item_id)
        if src is None:
            return False
        if target_cid == item_id:
            return False
        if target_depth == 0:
            return True
        if target_depth == 1:
            # Folder can become an L2 subfolder ONLY if it has no child subfolders of its own
            return not self.has_child_log_folders(item_id)
        # target_depth >= 2: subfolders cannot contain folders
        return False

    def move_log_tree_item(
        self,
        item_kind: str,
        item_id: str,
        target_container_id: str,
        insert_index: int | None,
        visible_stage_ids: list[str] | set[str],
    ) -> bool:
        """Atomically move/reorder a Log folder or stage across root/L1/L2 containers."""
        target_cid = (target_container_id or "").strip()
        if not self.can_drop_log_item(item_kind, item_id, target_cid):
            return False

        now = time.time()
        with self.db.transaction() as conn:
            all_folders = [
                LogFolderRecord(
                    folder_id=str(r["folder_id"]),
                    name=str(r["name"]),
                    parent_folder_id=str(r["parent_folder_id"] or ""),
                    sort_order=int(r["sort_order"]),
                )
                for r in conn.execute(
                    "SELECT folder_id, name, parent_folder_id, sort_order FROM log_folders"
                ).fetchall()
            ]
            folder_map = {f.folder_id: f for f in all_folders}
            valid_folder_ids = set(folder_map.keys())
            layouts = {
                str(r["stage_id"]): (str(r["folder_id"] or ""), int(r["sort_order"]))
                for r in conn.execute("SELECT stage_id, folder_id, sort_order FROM log_stage_layout").fetchall()
            }
            visible_set = set(visible_stage_ids)
            if item_kind == "stage":
                visible_set.add(item_id)
            all_stage_ids = visible_set | set(layouts.keys())

            if item_kind == "folder":
                raw_parent = folder_map[item_id].parent_folder_id
                src_cid = raw_parent if raw_parent in valid_folder_ids else ""
            else:
                raw_folder = layouts[item_id][0] if item_id in layouts else ""
                src_cid = raw_folder if raw_folder in valid_folder_ids else ""

            def _split_vis(entries: list[tuple[str, str]]) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
                vis = [e for e in entries if e[0] == "folder" or e[1] in visible_set]
                hid = [e for e in entries if e[0] == "stage" and e[1] not in visible_set]
                return vis, hid

            src_vis, src_hid = _split_vis(
                self.get_log_container_entries(src_cid, all_stage_ids, folders=all_folders, stage_layouts=layouts)
            )
            if src_cid == target_cid:
                tgt_vis, tgt_hid = src_vis, src_hid
            else:
                tgt_vis, tgt_hid = _split_vis(
                    self.get_log_container_entries(target_cid, all_stage_ids, folders=all_folders, stage_layouts=layouts)
                )

            token = (item_kind, item_id)
            old_idx = src_vis.index(token) if token in src_vis else -1
            if old_idx >= 0:
                src_vis.pop(old_idx)

            if src_cid == target_cid:
                tgt_vis = src_vis
                if insert_index is None:
                    adj_idx = len(tgt_vis)
                else:
                    adj_idx = insert_index - 1 if (old_idx >= 0 and old_idx < insert_index) else insert_index
            else:
                if token in tgt_vis:
                    tgt_vis.remove(token)
                adj_idx = len(tgt_vis) if insert_index is None else insert_index

            adj_idx = max(0, min(adj_idx, len(tgt_vis)))
            tgt_vis.insert(adj_idx, token)

            src_entries = src_vis + src_hid
            tgt_entries = tgt_vis + tgt_hid

            def _persist_container(cid: str, entries: list[tuple[str, str]]) -> None:
                for order_idx, (k, eid) in enumerate(entries):
                    if k == "folder":
                        conn.execute(
                            "UPDATE log_folders SET parent_folder_id = ?, sort_order = ?, updated_at = ? "
                            "WHERE folder_id = ?",
                            (cid, order_idx, now, eid),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO log_stage_layout (stage_id, folder_id, sort_order, updated_at) "
                            "VALUES (?, ?, ?, ?) "
                            "ON CONFLICT(stage_id) DO UPDATE SET "
                            "folder_id = excluded.folder_id, "
                            "sort_order = excluded.sort_order, "
                            "updated_at = excluded.updated_at",
                            (eid, cid, order_idx, now),
                        )

            if src_cid != target_cid:
                _persist_container(src_cid, src_entries)
            _persist_container(target_cid, tgt_entries)

        return True

    def organize_log_tree(
        self,
        visible_stage_ids: list[str] | set[str],
        container_id: str | None = None,
    ) -> int:
        """Stably group folders before files inside Log capture containers without losing relative order.

        - container_id is None: organize root ('') and every existing Log folder.
        - container_id == '' or a folder_id: organize only that specific container.
        Returns the number of containers organized.
        """
        now = time.time()
        with self.db.transaction() as conn:
            all_folders = [
                LogFolderRecord(
                    folder_id=str(r["folder_id"]),
                    name=str(r["name"]),
                    parent_folder_id=str(r["parent_folder_id"] or ""),
                    sort_order=int(r["sort_order"]),
                )
                for r in conn.execute(
                    "SELECT folder_id, name, parent_folder_id, sort_order FROM log_folders"
                ).fetchall()
            ]
            valid_folder_ids = {f.folder_id for f in all_folders}
            layouts = {
                str(r["stage_id"]): (str(r["folder_id"] or ""), int(r["sort_order"]))
                for r in conn.execute("SELECT stage_id, folder_id, sort_order FROM log_stage_layout").fetchall()
            }
            visible_set = set(visible_stage_ids)
            all_stage_ids = visible_set | set(layouts.keys())

            if container_id is None:
                target_containers = [""] + [f.folder_id for f in all_folders]
            else:
                cid_clean = container_id.strip()
                if cid_clean and cid_clean not in valid_folder_ids:
                    return 0
                target_containers = [cid_clean]

            for cid in target_containers:
                entries = self.get_log_container_entries(
                    cid, all_stage_ids, folders=all_folders, stage_layouts=layouts
                )
                folder_entries = [e for e in entries if e[0] == "folder"]
                stage_vis_entries = [e for e in entries if e[0] == "stage" and e[1] in visible_set]
                stage_hid_entries = [e for e in entries if e[0] == "stage" and e[1] not in visible_set]
                reordered = folder_entries + stage_vis_entries + stage_hid_entries
                for order_idx, (k, eid) in enumerate(reordered):
                    if k == "folder":
                        conn.execute(
                            "UPDATE log_folders SET parent_folder_id = ?, sort_order = ?, updated_at = ? "
                            "WHERE folder_id = ?",
                            (cid, order_idx, now, eid),
                        )
                    else:
                        conn.execute(
                            "INSERT INTO log_stage_layout (stage_id, folder_id, sort_order, updated_at) "
                            "VALUES (?, ?, ?, ?) "
                            "ON CONFLICT(stage_id) DO UPDATE SET "
                            "folder_id = excluded.folder_id, "
                            "sort_order = excluded.sort_order, "
                            "updated_at = excluded.updated_at",
                            (eid, cid, order_idx, now),
                        )

            return len(target_containers)
