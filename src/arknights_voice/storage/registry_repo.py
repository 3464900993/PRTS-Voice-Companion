"""Repository for SQLite voice_registry with empty-string sprite_id and log_fallback upgrade."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from arknights_voice.shared.models import RegistrySource, VoiceParams, VoiceRegistryEntry
from arknights_voice.shared.normalize import canonicalize_sprite_id, is_generic_crowd_name
from arknights_voice.storage.database import DatabaseManager


class VoiceRegistryRepository:
    """Manages persistent NPC/operator voice mappings inside SQLite WAL."""

    def __init__(self, db: DatabaseManager) -> None:
        self.db = db

    @staticmethod
    def _clean_sprite_id(sprite_id: str | None) -> str:
        # Spec §8.4: missing sprite_id MUST use empty string "", NEVER NULL
        return (sprite_id or "").strip()

    @staticmethod
    def _row_to_entry(row) -> VoiceRegistryEntry:
        keys = set(row.keys())
        return VoiceRegistryEntry(
            display_name=row["display_name"],
            sprite_id=row["sprite_id"],
            base_voice_id=row["base_voice_id"],
            speed_ratio=float(row["speed_ratio"]),
            pitch_offset=float(row["pitch_offset"]),
            source=row["source"],
            ref_audio_path=str(row["ref_audio_path"]) if "ref_audio_path" in keys else "",
            ref_text=str(row["ref_text"]) if "ref_text" in keys else "",
        )

    def get(self, display_name: str, sprite_id: str = "") -> VoiceRegistryEntry | None:
        sid = self._clean_sprite_id(sprite_id)
        row = self.db.get_conn().execute(
            "SELECT display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
            "FROM voice_registry WHERE display_name = ? AND sprite_id = ?",
            (display_name, sid),
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def get_preferred_by_name(self, display_name: str) -> VoiceRegistryEntry | None:
        """Return the highest-priority existing entry for display_name (user_locked > ref_audio > non-empty sprite)."""
        row = self.db.get_conn().execute(
            "SELECT display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
            "FROM voice_registry WHERE display_name = ? "
            "ORDER BY (source = 'user_locked') DESC, (ref_audio_path != '') DESC, (sprite_id != '') DESC, id ASC LIMIT 1",
            (display_name,),
        ).fetchone()
        return self._row_to_entry(row) if row else None

    def list_all(self) -> list[VoiceRegistryEntry]:
        rows = self.db.get_conn().execute(
            "SELECT display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
            "FROM voice_registry ORDER BY display_name ASC, sprite_id ASC"
        ).fetchall()
        return [self._row_to_entry(r) for r in rows]

    def resolve_or_register(
        self,
        display_name: str,
        sprite_id: str,
        allocator: Callable[[], VoiceParams],
        source: RegistrySource = "script_exact",
        share_by_name: bool = False,
    ) -> VoiceRegistryEntry:
        """Look up or atomically register/upgrade a voice mapping.

        Rules (Spec §4.1 & §8.4):
        - Exact match on (display_name, sprite_id) is returned immediately.
        - When ``share_by_name=True`` (known operators & unique named characters), any
          existing row for ``display_name`` is reused regardless of pose/costume sprite_id
          (still upgrading an unlocked empty-sprite log_fallback row in-place).
        - If sprite_id != "" and not found, check if an unlocked log_fallback row
          (display_name, "") exists: upgrade it in-place to (display_name, sprite_id)
          preserving its previously assigned voice so the speaker never changes voice.
        - If a second distinct sprite_id arrives later for a generic crowd display_name
          (``share_by_name=False``), insert a separate row with a freshly allocated voice.
        - If sprite_id == "" and a real sprite_id entry already exists for display_name,
          reuse the highest-priority existing entry (e.g. during Log capture).
        """
        sid = self._clean_sprite_id(sprite_id)
        with self.db.transaction() as conn:
            # 1. Exact key hit
            row = conn.execute(
                "SELECT display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
                "FROM voice_registry WHERE display_name = ? AND sprite_id = ?",
                (display_name, sid),
            ).fetchone()
            if row is not None:
                return self._row_to_entry(row)

            # 1.5 Unique named character / operator: always reuse single canonical row across pose/costume changes
            if share_by_name:
                existing_char = conn.execute(
                    "SELECT id, display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
                    "FROM voice_registry WHERE display_name = ? "
                    "ORDER BY (source = 'user_locked') DESC, (ref_audio_path != '') DESC, (sprite_id != '') DESC, id ASC LIMIT 1",
                    (display_name,),
                ).fetchone()
                if existing_char is not None:
                    if sid and not str(existing_char["sprite_id"] or "").strip() and existing_char["source"] == "log_fallback":
                        new_src = source if source != "log_fallback" else "script_exact"
                        conn.execute(
                            "UPDATE voice_registry SET sprite_id = ?, source = ? WHERE id = ?",
                            (sid, new_src, existing_char["id"]),
                        )
                        return VoiceRegistryEntry(
                            display_name=existing_char["display_name"],
                            sprite_id=sid,
                            base_voice_id=existing_char["base_voice_id"],
                            speed_ratio=float(existing_char["speed_ratio"]),
                            pitch_offset=float(existing_char["pitch_offset"]),
                            source=new_src,
                            ref_audio_path=str(existing_char["ref_audio_path"] or ""),
                            ref_text=str(existing_char["ref_text"] or ""),
                        )
                    return self._row_to_entry(existing_char)

            # 2. Real sprite_id arrived: try upgrading unlocked log_fallback row (display_name, "")
            # Also reuse any user_locked (display_name, "") binding (e.g. from batch local reference audio import!)
            if sid:
                fb = conn.execute(
                    "SELECT id, display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
                    "FROM voice_registry WHERE display_name = ? AND sprite_id = ''",
                    (display_name,),
                ).fetchone()
                if fb is not None:
                    if fb["source"] == "log_fallback":
                        new_src = source if source != "log_fallback" else "script_exact"
                        conn.execute(
                            "UPDATE voice_registry SET sprite_id = ?, source = ? WHERE id = ?",
                            (sid, new_src, fb["id"]),
                        )
                        return VoiceRegistryEntry(
                            display_name=fb["display_name"],
                            sprite_id=sid,
                            base_voice_id=fb["base_voice_id"],
                            speed_ratio=float(fb["speed_ratio"]),
                            pitch_offset=float(fb["pitch_offset"]),
                            source=new_src,
                            ref_audio_path=str(fb["ref_audio_path"] or ""),
                            ref_text=str(fb["ref_text"] or ""),
                        )
                    if fb["source"] == "user_locked" and str(fb["ref_audio_path"] or "").strip():
                        # Character has a character-wide user-bound reference audio -> reuse seamlessly!
                        return self._row_to_entry(fb)
            else:
                # Log fallback query (sprite_id == ""): if we already know this character with a sprite_id,
                # reuse their existing voice rather than creating a duplicate fallback voice.
                existing = conn.execute(
                    "SELECT display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
                    "FROM voice_registry WHERE display_name = ? "
                    "ORDER BY (source = 'user_locked') DESC, (ref_audio_path != '') DESC, id ASC LIMIT 1",
                    (display_name,),
                ).fetchone()
                if existing is not None:
                    return self._row_to_entry(existing)

            # 3. Allocate fresh voice and insert
            params = allocator()
            final_source: RegistrySource = "log_fallback" if not sid and source != "user_locked" else source
            conn.execute(
                "INSERT INTO voice_registry (display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    display_name,
                    sid,
                    params.base_voice_id,
                    float(params.speed_ratio),
                    float(params.pitch_offset),
                    final_source,
                    params.ref_audio_path or "",
                    params.ref_text or "",
                ),
            )
            return VoiceRegistryEntry(
                display_name=display_name,
                sprite_id=sid,
                base_voice_id=params.base_voice_id,
                speed_ratio=float(params.speed_ratio),
                pitch_offset=float(params.pitch_offset),
                source=final_source,
                ref_audio_path=params.ref_audio_path or "",
                ref_text=params.ref_text or "",
            )

    def deduplicate_character_variants(
        self,
        is_unique_name: Callable[[str], bool] | None = None,
    ) -> int:
        """Merge legacy duplicate pose/costume rows in voice_registry without losing user locks or refs.

        - Unique characters (operators & named NPCs): merge all rows sharing ``display_name`` into one.
        - Generic crowd roles: merge only rows sharing the same canonical base sprite_id
          (e.g. ``avg_npc_101`` + ``avg_npc_101_2``), while keeping distinct faces separate.
        Returns the number of redundant rows removed.
        """
        removed = 0
        with self.db.transaction() as conn:
            rows = conn.execute(
                "SELECT id, display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text "
                "FROM voice_registry ORDER BY id ASC"
            ).fetchall()
            if not rows:
                return 0

            groups: dict[tuple[str, str], list] = {}
            for r in rows:
                name = str(r["display_name"] or "")
                canon_sid = canonicalize_sprite_id(str(r["sprite_id"] or ""))
                unique = (
                    bool(is_unique_name(name))
                    if is_unique_name is not None
                    else (not is_generic_crowd_name(name))
                )
                gkey = (name, "__SINGLE__") if unique else (name, canon_sid)
                groups.setdefault(gkey, []).append(r)

            for (name, _), grp in groups.items():
                grp_sorted = sorted(
                    grp,
                    key=lambda r: (
                        0 if str(r["source"]) == "user_locked" else 1,
                        0 if str(r["ref_audio_path"] or "").strip() else 1,
                        0 if str(r["sprite_id"] or "").strip() else 1,
                        int(r["id"]),
                    ),
                )
                keeper = grp_sorted[0]
                losers = grp_sorted[1:]

                best_ref_audio = str(keeper["ref_audio_path"] or "").strip()
                best_ref_text = str(keeper["ref_text"] or "").strip()
                keeper_sid = str(keeper["sprite_id"] or "").strip()
                target_sid = canonicalize_sprite_id(keeper_sid)

                for loser in losers:
                    if not best_ref_audio:
                        la = str(loser["ref_audio_path"] or "").strip()
                        if la:
                            best_ref_audio = la
                            if not best_ref_text:
                                best_ref_text = str(loser["ref_text"] or "").strip()
                    elif not best_ref_text:
                        lt = str(loser["ref_text"] or "").strip()
                        if lt:
                            best_ref_text = lt
                    if not target_sid:
                        lsid = canonicalize_sprite_id(str(loser["sprite_id"] or ""))
                        if lsid:
                            target_sid = lsid
                    conn.execute("DELETE FROM voice_registry WHERE id = ?", (int(loser["id"]),))
                    removed += 1

                # Normalize keeper sprite_id (only if it does not collide with another remaining row)
                final_sid = keeper_sid
                if target_sid and target_sid != keeper_sid:
                    clash = conn.execute(
                        "SELECT id FROM voice_registry WHERE display_name = ? AND sprite_id = ? AND id != ?",
                        (name, target_sid, int(keeper["id"])),
                    ).fetchone()
                    if clash is None:
                        final_sid = target_sid

                if (
                    final_sid != keeper_sid
                    or best_ref_audio != str(keeper["ref_audio_path"] or "").strip()
                    or best_ref_text != str(keeper["ref_text"] or "").strip()
                ):
                    conn.execute(
                        "UPDATE voice_registry SET sprite_id = ?, ref_audio_path = ?, ref_text = ? WHERE id = ?",
                        (final_sid, best_ref_audio, best_ref_text, int(keeper["id"])),
                    )
        return removed

    def set_user_lock(
        self,
        display_name: str,
        sprite_id: str,
        base_voice_id: str,
        speed_ratio: float = 1.0,
        pitch_offset: float = 0.0,
        ref_audio_path: str | None = None,
        ref_text: str | None = None,
    ) -> VoiceRegistryEntry:
        """Manually assign and lock a speaker's voice (source='user_locked')."""
        sid = self._clean_sprite_id(sprite_id)
        with self.db.transaction() as conn:
            prev = conn.execute(
                "SELECT ref_audio_path, ref_text FROM voice_registry WHERE display_name = ? AND sprite_id = ?",
                (display_name, sid),
            ).fetchone()
            final_ref_audio = (
                str(ref_audio_path).strip()
                if ref_audio_path is not None
                else (str(prev["ref_audio_path"] or "") if prev is not None else "")
            )
            final_ref_text = (
                str(ref_text).strip()
                if ref_text is not None
                else (str(prev["ref_text"] or "") if prev is not None else "")
            )
            conn.execute(
                "INSERT INTO voice_registry (display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text) "
                "VALUES (?, ?, ?, ?, ?, 'user_locked', ?, ?) "
                "ON CONFLICT(display_name, sprite_id) DO UPDATE SET "
                "base_voice_id = excluded.base_voice_id, "
                "speed_ratio = excluded.speed_ratio, "
                "pitch_offset = excluded.pitch_offset, "
                "source = 'user_locked', "
                "ref_audio_path = excluded.ref_audio_path, "
                "ref_text = excluded.ref_text",
                (
                    display_name,
                    sid,
                    base_voice_id,
                    float(speed_ratio),
                    float(pitch_offset),
                    final_ref_audio,
                    final_ref_text,
                ),
            )
        return VoiceRegistryEntry(
            display_name=display_name,
            sprite_id=sid,
            base_voice_id=base_voice_id,
            speed_ratio=float(speed_ratio),
            pitch_offset=float(pitch_offset),
            source="user_locked",
            ref_audio_path=final_ref_audio,
            ref_text=final_ref_text,
        )

    def batch_bind_references(
        self,
        bindings: list[tuple[str, str, str, str]],
        overwrite_locked: bool = False,
        only_existing: bool = False,
    ) -> tuple[int, int]:
        """Batch-bind local reference audio (display_name, default_base_voice_id, ref_audio_path, ref_text).

        Updates all existing rows for a display_name (respecting overwrite_locked). When ``only_existing=False``,
        also inserts a canonical (display_name, '') entry locked with the reference audio so both scripts and
        Log capture inherit it; when ``only_existing=True``, characters not yet in voice_registry are skipped
        so importing a 400+ operator voice pack never floods the active table.
        Returns (bound_characters, skipped_characters).
        """
        bound = 0
        skipped = 0
        with self.db.transaction() as conn:
            for display_name, fallback_voice_id, ref_audio_path, ref_text in bindings:
                name = (display_name or "").strip()
                ref_p = (ref_audio_path or "").strip()
                ref_t = (ref_text or "").strip()
                if not name or not ref_p:
                    continue
                existing = conn.execute(
                    "SELECT id, source FROM voice_registry WHERE display_name = ?",
                    (name,),
                ).fetchall()
                if existing:
                    touched = False
                    for r in existing:
                        if r["source"] == "user_locked" and not overwrite_locked:
                            continue
                        conn.execute(
                            "UPDATE voice_registry SET ref_audio_path = ?, ref_text = ?, source = 'user_locked' WHERE id = ?",
                            (ref_p, ref_t, r["id"]),
                        )
                        touched = True
                    if touched:
                        bound += 1
                    else:
                        skipped += 1
                elif not only_existing:
                    conn.execute(
                        "INSERT INTO voice_registry (display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text) "
                        "VALUES (?, '', ?, 1.0, 0.0, 'user_locked', ?, ?)",
                        (name, fallback_voice_id or "zf_001", ref_p, ref_t),
                    )
                    bound += 1
                else:
                    skipped += 1
        return bound, skipped

    def bind_reference_audio(
        self,
        display_name: str,
        sprite_id: str,
        ref_audio_path: str,
        ref_text: str = "",
        sync_same_name: bool = True,
    ) -> bool:
        """Bind or update ref_audio_path/ref_text on an existing row without altering base_voice_id/speed."""
        sid = self._clean_sprite_id(sprite_id)
        ref_p = (ref_audio_path or "").strip()
        ref_t = (ref_text or "").strip()
        if not display_name or not ref_p:
            return False
        with self.db.transaction() as conn:
            if sync_same_name and not is_generic_crowd_name(display_name):
                cur = conn.execute(
                    "UPDATE voice_registry SET ref_audio_path = ?, ref_text = ? WHERE display_name = ?",
                    (ref_p, ref_t, display_name),
                )
                return cur.rowcount > 0
            cur = conn.execute(
                "UPDATE voice_registry SET ref_audio_path = ?, ref_text = ? WHERE display_name = ? AND sprite_id = ?",
                (ref_p, ref_t, display_name, sid),
            )
            return cur.rowcount > 0

    def clear_reference_audio(self, display_name: str, sprite_id: str = "") -> bool:
        """Clear bound ref_audio_path & ref_text on a specific registry row."""
        sid = self._clean_sprite_id(sprite_id)
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE voice_registry SET ref_audio_path = '', ref_text = '' WHERE display_name = ? AND sprite_id = ?",
                (display_name, sid),
            )
            return cur.rowcount > 0

    def unlock(self, display_name: str, sprite_id: str) -> bool:
        """Downgrade a user_locked entry back to script_exact (or log_fallback if empty sprite_id)."""
        sid = self._clean_sprite_id(sprite_id)
        new_source = "script_exact" if sid else "log_fallback"
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE voice_registry SET source = ? WHERE display_name = ? AND sprite_id = ?",
                (new_source, display_name, sid),
            )
            return cur.rowcount > 0

    def update_unlocked_voice(
        self,
        display_name: str,
        sprite_id: str,
        base_voice_id: str,
        speed_ratio: float = 1.0,
        pitch_offset: float = 0.0,
    ) -> bool:
        """Update voice params only if entry exists and is NOT user_locked (used by async L3 VLM refinement)."""
        sid = self._clean_sprite_id(sprite_id)
        with self.db.transaction() as conn:
            cur = conn.execute(
                "UPDATE voice_registry SET base_voice_id = ?, speed_ratio = ?, pitch_offset = ? "
                "WHERE display_name = ? AND sprite_id = ? AND source != 'user_locked'",
                (base_voice_id, float(speed_ratio), float(pitch_offset), display_name, sid),
            )
            return cur.rowcount > 0

    def batch_lock(self, items: list[tuple[str, str, str, float]]) -> int:
        """Atomically lock multiple (display_name, sprite_id, base_voice_id, speed_ratio) rows."""
        count = 0
        with self.db.transaction() as conn:
            for display_name, sprite_id, base_voice_id, speed_ratio in items:
                sid = self._clean_sprite_id(sprite_id)
                conn.execute(
                    "INSERT INTO voice_registry (display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source) "
                    "VALUES (?, ?, ?, ?, 0.0, 'user_locked') "
                    "ON CONFLICT(display_name, sprite_id) DO UPDATE SET "
                    "base_voice_id = excluded.base_voice_id, "
                    "speed_ratio = excluded.speed_ratio, "
                    "source = 'user_locked'",
                    (display_name, sid, base_voice_id, float(speed_ratio)),
                )
                count += 1
        return count

    def batch_unlock(self, keys: list[tuple[str, str]]) -> int:
        """Atomically unlock multiple (display_name, sprite_id) rows."""
        count = 0
        with self.db.transaction() as conn:
            for display_name, sprite_id in keys:
                sid = self._clean_sprite_id(sprite_id)
                new_source = "script_exact" if sid else "log_fallback"
                cur = conn.execute(
                    "UPDATE voice_registry SET source = ? "
                    "WHERE display_name = ? AND sprite_id = ? AND source = 'user_locked'",
                    (new_source, display_name, sid),
                )
                count += cur.rowcount
        return count

    def import_operators_preserve_existing(
        self,
        records: list[tuple[str, str, str, float, float, str, str]],
    ) -> tuple[int, int, int]:
        """Batch-insert new operators into voice_registry while leaving all existing characters untouched.

        Each record is ``(display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, ref_audio_path, ref_text)``.
        If ``display_name`` already exists in ``voice_registry`` (locked or unlocked, any sprite_id),
        it is skipped without mutating its voice, speed, lock state, sprite_id, or reference audio.
        Returns ``(added_count, skipped_existing_count, auto_bound_ref_count)``.
        """
        added = 0
        skipped_existing = 0
        auto_bound_ref = 0
        seen_batch: set[str] = set()
        with self.db.transaction() as conn:
            existing_names = {
                str(r["display_name"] or "").strip()
                for r in conn.execute("SELECT DISTINCT display_name FROM voice_registry").fetchall()
            }
            for display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, ref_audio_path, ref_text in records:
                name = (display_name or "").strip()
                if not name or name in seen_batch:
                    continue
                seen_batch.add(name)
                if name in existing_names:
                    skipped_existing += 1
                    continue
                sid = self._clean_sprite_id(sprite_id)
                ref_p = (ref_audio_path or "").strip()
                ref_t = (ref_text or "").strip()
                conn.execute(
                    "INSERT INTO voice_registry (display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text) "
                    "VALUES (?, ?, ?, ?, ?, 'script_exact', ?, ?)",
                    (
                        name,
                        sid,
                        base_voice_id,
                        float(speed_ratio),
                        float(pitch_offset),
                        ref_p,
                        ref_t,
                    ),
                )
                existing_names.add(name)
                added += 1
                if ref_p:
                    auto_bound_ref += 1
        return added, skipped_existing, auto_bound_ref

    def delete_entries(self, keys: list[tuple[str, str]]) -> int:
        """Atomically delete selected (display_name, sprite_id) rows from voice_registry only.

        Never touches cache_lines or synthesized story .ogg audio files; deleted characters are
        re-allocated cleanly the next time they appear in a script or live companion session.
        """
        count = 0
        with self.db.transaction() as conn:
            for display_name, sprite_id in keys:
                sid = self._clean_sprite_id(sprite_id)
                cur = conn.execute(
                    "DELETE FROM voice_registry WHERE display_name = ? AND sprite_id = ?",
                    (display_name, sid),
                )
                count += cur.rowcount
        return count

    def export_json(self, output_path: Path | str) -> Path:
        """Serialize voice_registry table to Voice_Registry.json on demand (Spec §4.3 & §8.4)."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        entries = self.list_all()
        payload = {
            "schema_version": 1,
            "entries": [
                {
                    "display_name": e.display_name,
                    "sprite_id": e.sprite_id,
                    "base_voice_id": e.base_voice_id,
                    "speed_ratio": e.speed_ratio,
                    "pitch_offset": e.pitch_offset,
                    "source": e.source,
                    "ref_audio_path": e.ref_audio_path,
                    "ref_text": e.ref_text,
                }
                for e in entries
            ],
        }
        out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return out

    def import_json(self, input_path: Path | str, overwrite_unlocked: bool = True) -> int:
        """Import entries from a Voice_Registry.json file, respecting user_locked entries."""
        raw = json.loads(Path(input_path).read_text(encoding="utf-8"))
        entries = raw.get("entries", [])
        count = 0
        with self.db.transaction() as conn:
            for item in entries:
                name = str(item["display_name"])
                sid = self._clean_sprite_id(item.get("sprite_id", ""))
                ref_audio = str(item.get("ref_audio_path", "") or "").strip()
                ref_text = str(item.get("ref_text", "") or "").strip()
                existing = conn.execute(
                    "SELECT source FROM voice_registry WHERE display_name = ? AND sprite_id = ?",
                    (name, sid),
                ).fetchone()
                if existing is not None:
                    if existing["source"] == "user_locked" or not overwrite_unlocked:
                        continue
                    conn.execute(
                        "UPDATE voice_registry SET base_voice_id = ?, speed_ratio = ?, pitch_offset = ?, source = ?, ref_audio_path = ?, ref_text = ? "
                        "WHERE display_name = ? AND sprite_id = ?",
                        (
                            str(item["base_voice_id"]),
                            float(item.get("speed_ratio", 1.0)),
                            float(item.get("pitch_offset", 0.0)),
                            str(item.get("source", "script_exact")),
                            ref_audio,
                            ref_text,
                            name,
                            sid,
                        ),
                    )
                else:
                    conn.execute(
                        "INSERT INTO voice_registry (display_name, sprite_id, base_voice_id, speed_ratio, pitch_offset, source, ref_audio_path, ref_text) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            name,
                            sid,
                            str(item["base_voice_id"]),
                            float(item.get("speed_ratio", 1.0)),
                            float(item.get("pitch_offset", 0.0)),
                            str(item.get("source", "script_exact")),
                            ref_audio,
                            ref_text,
                        ),
                    )
                count += 1
        return count
