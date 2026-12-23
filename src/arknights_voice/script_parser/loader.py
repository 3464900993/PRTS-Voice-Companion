"""Directory scanner and unified script loader for Track 1 offline batch rendering."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import threading

from arknights_voice.script_parser.avg_txt_parser import parse_avg_txt_file
from arknights_voice.script_parser.story_json_parser import parse_story_json_file
from arknights_voice.shared.models import StoryLine


@dataclass(slots=True)
class StageScriptInfo:
    chapter_id: str
    stage_id: str
    path: Path
    fmt: str  # "txt" | "json"
    display_name: str = ""
    remote_story_txt: str = ""  # Relative path under zh_CN/gamedata/story (without .txt) for on-demand fetch


class ScriptLineCountCache:
    """Fast persistent (mtime_ns, size)-keyed cache of exact parsed StoryLine counts per script file."""

    def __init__(self, cache_path: Path | None = None) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, int]] = {}
        self._dirty = False
        if self.cache_path is not None:
            self._load()

    def _load(self) -> None:
        if self.cache_path is None or not self.cache_path.is_file():
            return
        try:
            raw = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._entries = {
                    str(k): {
                        "mtime_ns": int(v.get("mtime_ns", 0)),
                        "size": int(v.get("size", 0)),
                        "count": int(v.get("count", 0)),
                    }
                    for k, v in raw.items()
                    if isinstance(v, dict)
                }
        except Exception:
            self._entries = {}

    def flush(self) -> None:
        if self.cache_path is None:
            return
        with self._lock:
            if not self._dirty:
                return
            payload = dict(self._entries)
            self._dirty = False
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.cache_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except Exception:
            pass

    def get_count(self, info: StageScriptInfo, auto_flush: bool = False) -> int:
        """Return exact speakable StoryLine count for a local script file (0 if missing/unreadable)."""
        try:
            st = info.path.stat()
        except OSError:
            return 0
        if st.st_size <= 0:
            return 0
        key = str(info.path.resolve())
        with self._lock:
            rec = self._entries.get(key)
            if rec is not None and rec["mtime_ns"] == st.st_mtime_ns and rec["size"] == st.st_size:
                return int(rec["count"])
        try:
            count = len(load_stage_lines(info))
        except Exception:
            return 0
        with self._lock:
            self._entries[key] = {
                "mtime_ns": int(st.st_mtime_ns),
                "size": int(st.st_size),
                "count": int(count),
            }
            self._dirty = True
        if auto_flush:
            self.flush()
        return count

    def invalidate(self, path: Path, auto_flush: bool = False) -> bool:
        """Remove a deleted or invalidated script path from the persistent line-count cache."""
        key = str(path.resolve())
        with self._lock:
            removed = self._entries.pop(key, None) is not None
            if removed:
                self._dirty = True
        if removed and auto_flush:
            self.flush()
        return removed


def scan_script_directory(root_dir: Path | str) -> dict[str, list[StageScriptInfo]]:
    """Recursively scan local unpacked story directory into {chapter_id: [StageScriptInfo]}."""
    root = Path(root_dir)
    if not root.is_dir():
        return {}
    chapters: dict[str, list[StageScriptInfo]] = {}
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext not in (".txt", ".json"):
            continue
        # Skip non-story metadata json files commonly found in ArknightsStoryJson repos
        if p.name.lower() in ("review.json", "chars.json", "wordcount.json", "manifest.json"):
            continue
        rel = p.relative_to(root)
        chapter_id = rel.parent.as_posix() if rel.parent != Path(".") else "default"
        info = StageScriptInfo(
            chapter_id=chapter_id,
            stage_id=p.stem,
            path=p,
            fmt="json" if ext == ".json" else "txt",
        )
        chapters.setdefault(chapter_id, []).append(info)
    return chapters


def load_stage_lines(info: StageScriptInfo) -> list[StoryLine]:
    if info.fmt == "json":
        return parse_story_json_file(info.path, stage_id=info.stage_id, chapter_id=info.chapter_id)
    return parse_avg_txt_file(info.path, stage_id=info.stage_id, chapter_id=info.chapter_id)
