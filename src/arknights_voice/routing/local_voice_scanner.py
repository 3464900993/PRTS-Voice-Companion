"""Offline local voice folder batch scanner for zero-shot L2 voice cloning (Spec §11.2).

Strictly local filesystem scanner (ZERO network crawling):
- Recognizes standard `char_xxx_xxx` folder/file names (e.g. locally unpacked or user-curated character folders)
  via synced PRTS `charId -> 中文名` mapping + built-in core operator fallback map.
- Recognizes Chinese/alias character folder or `{角色名}_{编号}.wav/.txt` paired files.
- Automatically selects the optimal reference clip per character (prefers paired .txt transcript,
  Chinese voice tracks, and 4~10s ideal cloning duration).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Iterable

import soundfile as sf

from arknights_voice.routing.operator_presets import (
    KNOWN_CHARACTER_GENDER,
    OPERATOR_ALIASES,
    OPERATOR_PRESETS,
)
from arknights_voice.routing.prts_metadata import PrtsMetadataStore
from arknights_voice.routing.voice_assigner import VoiceAssigner, detect_gender_from_name
from arknights_voice.shared.audio_lock import SNDFILE_LOCK
from arknights_voice.shared.normalize import canonicalize_sprite_id

AUDIO_EXTS = {".wav", ".ogg", ".flac", ".mp3"}
RECENT_DOWNLOAD_EXTS = {".wav", ".ogg", ".flac", ".mp3", ".m4a"}
MIN_AUDIO_BYTES = 1024

_CHAR_ID_TOKEN_RE = re.compile(r"(char_\d+_[a-z0-9]+)", re.IGNORECASE)
_NAME_PREFIX_SPLIT_RE = re.compile(r"^([^_\-\s]+)[_\-\s]+(.+)$")
_SAFE_SLUG_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]+')

# Built-in fallback charId -> CN map for core operators so scanning works even before first PRTS sync
_BUILTIN_CHAR_ID_TO_CN: dict[str, str] = {
    "char_002_amiya": "阿米娅",
    "char_003_kalts": "凯尔希",
    "char_010_chen": "陈",
    "char_017_huang": "煌",
    "char_103_angel": "能天使",
    "char_112_siege": "推进之王",
    "char_136_hsguma": "星熊",
    "char_147_shining": "闪灵",
    "char_172_svrash": "银灰",
    "char_179_cgbird": "夜莺",
    "char_196_sunbr": "古米",
    "char_293_thorns": "棘刺",
    "char_311_mudrok": "泥岩",
    "char_391_rosmon": "迷迭香",
    "char_4064_mlynar": "玛恩纳",
    "char_4087_ines": "伊内丝",
    "char_4088_hodrer": "赫德雷",
    "char_4133_logos": "逻各斯",
    "char_4134_cetsyr": "魔王",
    "char_4145_ulpia": "乌尔比安",
    "char_1014_nearl2": "耀骑士临光",
    "char_1028_texas2": "缄默德克萨斯",
    "char_1035_wisdel": "维什戴尔",
}


@dataclass(slots=True)
class LocalVoiceMatch:
    display_name: str
    match_reason: str
    audio_path: Path
    ref_text: str = ""
    duration_s: float = 0.0
    total_duration_s: float = 0.0
    fallback_voice_id: str = "zf_001"
    candidate_count: int = 1


@dataclass(slots=True)
class RecentDownloadAudio:
    path: Path
    duration_s: float
    size_bytes: int
    mtime: float


@dataclass(slots=True)
class LocalVoiceScanReport:
    root_dir: Path
    scanned_audio_files: int = 0
    matches: list[LocalVoiceMatch] = field(default_factory=list)
    unmatched_files: int = 0

    @property
    def with_transcript_count(self) -> int:
        return sum(1 for m in self.matches if m.ref_text)


def _read_sidecar_text(audio_path: Path) -> str:
    for ext in (".txt", ".lab"):
        side = audio_path.with_suffix(ext)
        if side.is_file() and side.stat().st_size <= 32768:
            for enc in ("utf-8-sig", "utf-8", "gbk"):
                try:
                    txt = side.read_text(encoding=enc).strip()
                    if txt:
                        return " ".join(txt.splitlines()).strip()
                except Exception:
                    continue
    return ""


def _probe_duration_s(audio_path: Path) -> float:
    try:
        with SNDFILE_LOCK:
            info = sf.info(str(audio_path))
        return float(info.duration or 0.0)
    except Exception:
        return 0.0


def _score_candidate(audio_path: Path, ref_text: str, duration_s: float) -> float:
    score = 0.0
    if ref_text:
        score += 100.0

    # Ideal zero-shot cloning sweet spot: 4.0s ~ 10.0s (centered around 7.0s)
    if 4.0 <= duration_s <= 10.0:
        score += 50.0 - abs(duration_s - 7.0) * 2.0
    elif 2.5 <= duration_s <= 15.0:
        score += 22.0 - abs(duration_s - 7.0) * 1.2
    elif 0.0 < duration_s < 2.5:
        score -= 40.0
    elif duration_s > 20.0:
        score -= 35.0

    # Prefer Chinese voice tracks when multi-language directories coexist
    low_path = str(audio_path).replace("\\", "/").lower()
    if any(tok in low_path for tok in ("/voice_cn/", "/cn/", "cn_", "_zh", "中文")):
        score += 35.0
    elif any(tok in low_path for tok in ("/voice_jp/", "/voice_en/", "/voice_kr/", "/jp/", "/en/", "/kr/")):
        score -= 25.0

    ext = audio_path.suffix.lower()
    if ext == ".wav":
        score += 6.0
    elif ext in (".flac", ".ogg"):
        score += 4.0
    return score


def _resolve_character_from_path(
    audio_path: Path,
    root_dir: Path,
    known_names: set[str],
    prts_metadata: PrtsMetadataStore | None,
    has_sidecar_txt: bool,
) -> tuple[str, str] | None:
    """Resolve (canonical_display_name, match_reason) from file path relative to root_dir."""
    try:
        rel_parts = list(audio_path.relative_to(root_dir).parts)
    except ValueError:
        rel_parts = [audio_path.name]

    stem = audio_path.stem.strip()
    parent_parts = rel_parts[:-1]

    # 1. Highest priority: official charId token (e.g. char_002_amiya) in file stem or any parent folder
    for seg in (stem, *reversed(parent_parts)):
        m = _CHAR_ID_TOKEN_RE.search(seg)
        if not m:
            continue
        cid = m.group(1).lower()
        cn = ""
        if prts_metadata is not None:
            cn = prts_metadata.resolve_operator_cn_name(cid)
        if not cn:
            cn = _BUILTIN_CHAR_ID_TO_CN.get(cid, "")
        if cn:
            return OPERATOR_ALIASES.get(cn, cn), f"charId ({cid})"

    # 2. Exact match of parent folder name or file stem against known operator/character names
    for seg in (stem, *reversed(parent_parts)):
        s = seg.strip()
        if not s:
            continue
        if s in OPERATOR_ALIASES:
            return OPERATOR_ALIASES[s], "别名匹配"
        if s in known_names:
            return s, "角色名匹配"
        if prts_metadata is not None:
            cn = prts_metadata.resolve_operator_cn_name(s)
            if cn:
                return OPERATOR_ALIASES.get(cn, cn), "PRTS 名称匹配"

    # 3. `{角色名}_{编号}` or `{角色名}-{编号}` prefix in filename
    m_pref = _NAME_PREFIX_SPLIT_RE.match(stem)
    if m_pref:
        prefix = m_pref.group(1).strip()
        if prefix in OPERATOR_ALIASES:
            return OPERATOR_ALIASES[prefix], "文件名前缀匹配"
        if prefix in known_names:
            return prefix, "文件名前缀匹配"
        if prts_metadata is not None:
            cn = prts_metadata.resolve_operator_cn_name(prefix)
            if cn:
                return OPERATOR_ALIASES.get(cn, cn), "文件名前缀匹配"
        # Allow custom NPC `{角色名}_{编号}.wav + .txt` pairs when sidecar transcript exists
        if has_sidecar_txt and prefix and not prefix.lower().startswith(("cn", "jp", "en", "kr", "voice", "audio")):
            return prefix, "自定义 .wav/.txt 配对"

    return None


def scan_local_voice_folder(
    folder: Path | str,
    prts_metadata: PrtsMetadataStore | None = None,
    existing_names: Iterable[str] | None = None,
    assigner: VoiceAssigner | None = None,
) -> LocalVoiceScanReport:
    """Recursively scan a local folder of reference audio and select the best clip per character."""
    root = Path(folder)
    report = LocalVoiceScanReport(root_dir=root)
    if not root.is_dir():
        return report

    known_names: set[str] = set(OPERATOR_PRESETS.keys()) | set(KNOWN_CHARACTER_GENDER.keys())
    if prts_metadata is not None:
        known_names.update(prts_metadata.operator_genders.keys())
        known_names.update(prts_metadata.char_id_to_cn.values())
    if existing_names:
        known_names.update(n.strip() for n in existing_names if n and n.strip())

    # Map display_name -> list[(score, LocalVoiceMatch)]
    grouped: dict[str, list[tuple[float, str, Path, str, float]]] = {}

    for p in root.rglob("*"):
        if not p.is_file() or p.suffix.lower() not in AUDIO_EXTS:
            continue
        try:
            if p.stat().st_size < MIN_AUDIO_BYTES:
                continue
        except OSError:
            continue

        report.scanned_audio_files += 1
        ref_txt = _read_sidecar_text(p)
        resolved = _resolve_character_from_path(
            audio_path=p,
            root_dir=root,
            known_names=known_names,
            prts_metadata=prts_metadata,
            has_sidecar_txt=bool(ref_txt),
        )
        if resolved is None:
            report.unmatched_files += 1
            continue

        display_name, reason = resolved
        dur_s = _probe_duration_s(p)
        score = _score_candidate(p, ref_txt, dur_s)
        grouped.setdefault(display_name, []).append((score, reason, p, ref_txt, dur_s))

    voice_alloc = assigner or VoiceAssigner()
    for name in sorted(grouped.keys()):
        cands = grouped[name]
        cands.sort(key=lambda item: (-item[0], str(item[2])))
        _best_score, reason, best_path, best_txt, best_dur = cands[0]
        # Total stitchable duration among clips co-located in the best clip's directory (matches MiniMax sibling gather)
        same_dir_durs = [item[4] for item in cands if item[2].parent == best_path.parent and item[4] > 0.0]
        total_dur = sum(same_dir_durs) if same_dir_durs else best_dur

        if name in OPERATOR_PRESETS:
            fb_vid = OPERATOR_PRESETS[name].base_voice_id
        else:
            gender = detect_gender_from_name(name)
            if gender == "unknown" and prts_metadata is not None:
                gender = prts_metadata.lookup_operator_gender(name)
            vp, _ = voice_alloc.allocate_voice(
                name,
                "",
                gender_hint=gender if gender in ("female", "male") else None,
            )
            fb_vid = vp.base_voice_id

        report.matches.append(
            LocalVoiceMatch(
                display_name=name,
                match_reason=reason,
                audio_path=best_path,
                ref_text=best_txt,
                duration_s=round(best_dur, 2),
                total_duration_s=round(total_dur, 2),
                fallback_voice_id=fb_vid,
                candidate_count=len(cands),
            )
        )

    return report


def resolve_character_char_id(
    display_name: str,
    sprite_id: str = "",
    prts_metadata: PrtsMetadataStore | None = None,
) -> str:
    """Resolve canonical Arknights `char_xxx_xxx` ID for an operator when available, else ''."""
    canon_sid = canonicalize_sprite_id(sprite_id)
    m_sid = _CHAR_ID_TOKEN_RE.search(canon_sid)
    if m_sid:
        return m_sid.group(1).lower()

    name = OPERATOR_ALIASES.get((display_name or "").strip(), (display_name or "").strip())
    if not name:
        return ""

    if prts_metadata is not None:
        with prts_metadata._lock:
            for cid, cn in prts_metadata.char_id_to_cn.items():
                if cn == name and cid.startswith("char_"):
                    return cid.lower()

    for cid, cn in _BUILTIN_CHAR_ID_TO_CN.items():
        if cn == name:
            return cid.lower()
    return ""


def resolve_character_archive_slug(
    display_name: str,
    sprite_id: str = "",
    prts_metadata: PrtsMetadataStore | None = None,
) -> str:
    """Resolve a stable, Windows-safe per-character archive directory name (prefer charId, else display_name)."""
    cid = resolve_character_char_id(display_name, sprite_id=sprite_id, prts_metadata=prts_metadata)
    if cid:
        return cid
    raw = (display_name or "unknown").strip()
    cleaned = _SAFE_SLUG_RE.sub("_", raw).strip(" .")
    return cleaned or "unknown"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def archive_reference_clips(
    archive_root: Path | str,
    display_name: str,
    source_paths: Iterable[Path | str],
    sprite_id: str = "",
    prts_metadata: PrtsMetadataStore | None = None,
) -> list[Path]:
    """Copy user-selected reference clips into an isolated per-character folder under `data/ref_audio/<slug>/`.

    Guarantees identically-named files (e.g. `交谈1.wav` from different operators) never collide or mix,
    and stays idempotent if a file is already archived in the target character folder.
    """
    slug = resolve_character_archive_slug(display_name, sprite_id=sprite_id, prts_metadata=prts_metadata)
    char_dir = Path(archive_root) / slug
    char_dir.mkdir(parents=True, exist_ok=True)
    char_dir_resolved = char_dir.resolve()

    archived: list[Path] = []
    seen_targets: set[Path] = set()
    for raw in source_paths:
        src = Path(raw)
        if not src.is_file():
            continue
        try:
            src_resolved = src.resolve()
        except OSError:
            src_resolved = src

        # Already inside this character's archive folder -> keep in-place without duplicating
        if src_resolved.parent == char_dir_resolved:
            if src_resolved not in seen_targets:
                seen_targets.add(src_resolved)
                archived.append(src_resolved)
            continue

        target = char_dir / src.name
        if target.exists():
            try:
                same_content = (
                    target.stat().st_size == src.stat().st_size
                    and _sha256_file(target) == _sha256_file(src)
                )
            except OSError:
                same_content = False
            if not same_content:
                idx = 2
                while True:
                    cand = char_dir / f"{src.stem}_{idx}{src.suffix}"
                    if not cand.exists():
                        target = cand
                        break
                    idx += 1

        if not target.exists():
            shutil.copy2(src, target)

        # Copy optional sidecar transcript (.txt / .lab) alongside the archived clip
        for ext in (".txt", ".lab"):
            side = src.with_suffix(ext)
            if side.is_file() and side.stat().st_size <= 32768:
                side_dst = target.with_suffix(ext)
                if not side_dst.exists():
                    try:
                        shutil.copy2(side, side_dst)
                    except OSError:
                        pass

        resolved_dst = target.resolve()
        if resolved_dst not in seen_targets:
            seen_targets.add(resolved_dst)
            archived.append(resolved_dst)

    return archived


def get_default_downloads_dir() -> Path:
    """Return the user's standard Downloads directory."""
    return Path.home() / "Downloads"


def scan_recent_downloads(
    downloads_dir: Path | str | None = None,
    max_age_minutes: float | None = 180.0,
    limit: int = 25,
) -> list[RecentDownloadAudio]:
    """List recent audio files in the user's Downloads folder (newest first) for quick per-character claiming."""
    root = Path(downloads_dir) if downloads_dir is not None else get_default_downloads_dir()
    if not root.is_dir():
        return []
    now = time.time()
    cutoff = (now - float(max_age_minutes) * 60.0) if max_age_minutes is not None else 0.0

    found: list[RecentDownloadAudio] = []
    try:
        entries = list(root.iterdir())
    except OSError:
        return []

    for p in entries:
        if not p.is_file() or p.suffix.lower() not in RECENT_DOWNLOAD_EXTS:
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        if st.st_size < MIN_AUDIO_BYTES:
            continue
        if cutoff > 0.0 and st.st_mtime < cutoff:
            continue
        dur = _probe_duration_s(p)
        found.append(
            RecentDownloadAudio(
                path=p,
                duration_s=round(dur, 2),
                size_bytes=int(st.st_size),
                mtime=float(st.st_mtime),
            )
        )

    found.sort(key=lambda item: (-item.mtime, item.path.name))
    return found[: max(1, int(limit))]


class LocalVoiceLibraryIndex:
    """Lazy, thread-safe on-demand lookup over a user-selected local voice library directory.

    Remembers the root of a multi-operator community/unpacked voice pack without inserting
    hundreds of unseen operators into voice_registry; newly encountered characters automatically
    claim their optimal reference clip in O(1) lookup time.
    """

    def __init__(
        self,
        library_dir: Path | str | None = None,
        prts_metadata: PrtsMetadataStore | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._library_dir: Path | None = Path(library_dir) if (library_dir and str(library_dir).strip()) else None
        self._prts_metadata = prts_metadata
        self._indexed: bool = False
        self._by_name: dict[str, tuple[Path, str]] = {}

    @property
    def library_dir(self) -> Path | None:
        return self._library_dir

    def set_library_dir(self, library_dir: Path | str | None) -> None:
        new_path = Path(library_dir) if (library_dir and str(library_dir).strip()) else None
        with self._lock:
            if new_path != self._library_dir:
                self._library_dir = new_path
                self._indexed = False
                self._by_name.clear()

    def invalidate(self) -> None:
        with self._lock:
            self._indexed = False
            self._by_name.clear()

    def _ensure_indexed(self) -> None:
        if self._indexed:
            return
        self._indexed = True
        self._by_name.clear()
        if self._library_dir is None or not self._library_dir.is_dir():
            return
        report = scan_local_voice_folder(
            self._library_dir,
            prts_metadata=self._prts_metadata,
        )
        for m in report.matches:
            self._by_name[m.display_name] = (m.audio_path, m.ref_text)

    def lookup(self, display_name: str, sprite_id: str = "") -> tuple[str, str] | None:
        """Return (ref_audio_path, ref_text) for display_name if present in the local library."""
        if not display_name:
            return None
        with self._lock:
            if self._library_dir is None or not self._library_dir.is_dir():
                return None
            self._ensure_indexed()
            canonical = OPERATOR_ALIASES.get(display_name.strip(), display_name.strip())
            hit = self._by_name.get(canonical) or self._by_name.get(display_name.strip())
            if hit is not None and hit[0].is_file():
                return str(hit[0]), hit[1]
            # Fallback: try matching by char_id resolved from sprite_id -> PRTS CN name
            if sprite_id and self._prts_metadata is not None:
                cn = self._prts_metadata.resolve_operator_cn_name(sprite_id)
                if cn:
                    hit2 = self._by_name.get(OPERATOR_ALIASES.get(cn, cn))
                    if hit2 is not None and hit2[0].is_file():
                        return str(hit2[0]), hit2[1]
            return None
