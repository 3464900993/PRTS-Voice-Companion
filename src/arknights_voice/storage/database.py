"""SQLite WAL database initialization, integrity check, backup, and thread-local connections."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import shutil
import sqlite3
import threading
from typing import Iterator


_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS cache_lines (
    line_uuid TEXT PRIMARY KEY,
    stage_id TEXT NOT NULL,
    chapter_id TEXT NOT NULL DEFAULT '',
    line_index INTEGER NOT NULL,
    speaker_norm TEXT NOT NULL DEFAULT '',
    text_norm TEXT NOT NULL DEFAULT '',
    audio_path TEXT NOT NULL DEFAULT '',
    content_hash TEXT NOT NULL DEFAULT '',
    status INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_stage_speaker_text
    ON cache_lines(stage_id, speaker_norm, text_norm);

CREATE INDEX IF NOT EXISTS idx_stage_line_index
    ON cache_lines(stage_id, line_index);

CREATE INDEX IF NOT EXISTS idx_text_norm
    ON cache_lines(text_norm);

CREATE INDEX IF NOT EXISTS idx_content_hash
    ON cache_lines(content_hash);

CREATE TABLE IF NOT EXISTS voice_registry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    display_name TEXT NOT NULL,
    sprite_id TEXT NOT NULL DEFAULT '',
    base_voice_id TEXT NOT NULL,
    speed_ratio REAL NOT NULL DEFAULT 1.0,
    pitch_offset REAL NOT NULL DEFAULT 0.0,
    source TEXT NOT NULL DEFAULT 'script_exact'
        CHECK(source IN ('log_fallback', 'script_exact', 'user_locked')),
    ref_audio_path TEXT NOT NULL DEFAULT '',
    ref_text TEXT NOT NULL DEFAULT '',
    UNIQUE(display_name, sprite_id)
);

CREATE TABLE IF NOT EXISTS stage_aliases (
    stage_id TEXT PRIMARY KEY,
    display_name TEXT NOT NULL,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS log_folders (
    folder_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    parent_folder_id TEXT NOT NULL DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_log_folders_parent_order
    ON log_folders(parent_folder_id, sort_order);

CREATE TABLE IF NOT EXISTS log_stage_layout (
    stage_id TEXT PRIMARY KEY,
    folder_id TEXT NOT NULL DEFAULT '',
    sort_order INTEGER NOT NULL DEFAULT 0,
    updated_at REAL NOT NULL DEFAULT 0
);

CREATE INDEX IF NOT EXISTS idx_log_stage_layout_folder_order
    ON log_stage_layout(folder_id, sort_order);
"""


class DatabaseManager:
    """Thread-safe SQLite WAL manager for cache_lines and voice_registry."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.backup_path = Path(f"{self.db_path}.bak")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._all_conns_lock = threading.Lock()
        self._all_conns: list[sqlite3.Connection] = []
        self._write_lock = threading.RLock()
        self._ensure_healthy_and_init()

    def _open_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=10.0,
            isolation_level=None,  # explicit transaction control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self._open_conn()
            self._local.conn = conn
            with self._all_conns_lock:
                self._all_conns.append(conn)
        return conn

    def _ensure_healthy_and_init(self) -> None:
        if self.db_path.exists():
            healthy = False
            try:
                conn = self._open_conn()
                try:
                    row = conn.execute("PRAGMA integrity_check;").fetchone()
                    healthy = row is not None and str(row[0]).lower() == "ok"
                finally:
                    conn.close()
            except sqlite3.DatabaseError:
                healthy = False

            if not healthy and self.backup_path.exists():
                shutil.copy2(self.backup_path, self.db_path)

        with self._write_lock:
            conn = self.get_conn()
            conn.executescript(_SCHEMA_SQL)
            # Non-destructive schema migration for pre-existing databases lacking ref_audio columns
            existing_cols = {
                str(r["name"]) for r in conn.execute("PRAGMA table_info(voice_registry)").fetchall()
            }
            if "ref_audio_path" not in existing_cols:
                conn.execute("ALTER TABLE voice_registry ADD COLUMN ref_audio_path TEXT NOT NULL DEFAULT ''")
            if "ref_text" not in existing_cols:
                conn.execute("ALTER TABLE voice_registry ADD COLUMN ref_text TEXT NOT NULL DEFAULT ''")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize write transactions safely across threads in WAL mode."""
        with self._write_lock:
            conn = self.get_conn()
            conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
                if conn.in_transaction:
                    conn.execute("COMMIT;")
            except Exception:
                if conn.in_transaction:
                    conn.execute("ROLLBACK;")
                raise

    def backup(self) -> Path:
        """Create a consistent backup file using SQLite online backup API."""
        with self._write_lock:
            src = self.get_conn()
            tmp_bak = Path(f"{self.backup_path}.tmp")
            dst = sqlite3.connect(str(tmp_bak))
            try:
                src.backup(dst)
            finally:
                dst.close()
            tmp_bak.replace(self.backup_path)
            return self.backup_path

    def close(self) -> None:
        with self._all_conns_lock:
            for conn in self._all_conns:
                try:
                    conn.close()
                except Exception:
                    pass
            self._all_conns.clear()
        self._local = threading.local()
