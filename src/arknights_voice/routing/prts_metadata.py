"""Lightweight read-only PRTS Wiki metadata sync (operator gender & on-demand NPC sprite URL index).

Compliance & copyright boundaries (Spec §11.1 & §13):
- ONLY queries lightweight text metadata via PRTS MediaWiki API (`cargoquery` + `Widget:Data_Char`).
- NEVER bulk-downloads official voice audio (.wav) or official portrait images (.png) to disk.
- On-demand single-sprite fetches for unknown NPC VLM gender classification stay strictly in RAM
  and persist only the resulting 1-word gender tag ("female" | "male" | "masked").
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import threading
from typing import Any

import cv2
import httpx
import numpy as np

from arknights_voice.routing.operator_presets import OPERATOR_ALIASES
from arknights_voice.shared.logging_setup import get_logger

logger = get_logger("prts_meta")

PRTS_API_URL = "https://prts.wiki/api.php"
PRTS_MEDIA_HOST_PREFIX = "https://media.prts.wiki/"
PRTS_USER_AGENT = "PRTS-Voice-Companion/0.1 (non-commercial read-only metadata sync)"

_CHAR_ID_STEM_RE = re.compile(r"^(?:avg_char|char|avgnew|avg)_([0-9]+_[a-z0-9]+)", re.IGNORECASE)
_EXPR_DASH_SUFFIX_RE = re.compile(r"-\d+$")
_VARIANT_NUM_SUFFIX_RE = re.compile(r"_\d+$")
_VOICED_PAGE_SUFFIX = "/语音记录"
_PROMOTION_CLASS_SUFFIX_RE = re.compile(
    r"\s*[（(](?:近卫|医疗|术师|先锋|重装|狙击|辅助|特种)[)）]\s*$"
)
_TEMP_MODE_SUFFIX_RE = re.compile(r"[（(]卫戍协议[)）]\s*$")
_GENERIC_PAREN_SUFFIX_RE = re.compile(r"\s*[（(][^()（）]+[)）]\s*$")
_PRTS_VOICED_CATEGORY = "Category:干员语音"


@dataclass(slots=True)
class PrtsSyncResult:
    operator_rows: int
    resolved_operators: int
    gender_entries: int
    char_id_entries: int
    sprite_index_entries: int
    updated_at: str


def normalize_prts_sex(raw: str | None) -> str:
    """Normalize PRTS `chara_extra_info.sex` values into 'female' | 'male' | 'unknown'.

    Verified against live PRTS values:
    - 女 / 女士 / 自称雌性 -> 'female'
    - 男 -> 'male'
    - 未知 / 未公开 / 断罪 / 未录入 / '' -> 'unknown'
    """
    s = (raw or "").strip()
    if not s:
        return "unknown"
    has_f = any(tok in s for tok in ("女", "雌"))
    has_m = any(tok in s for tok in ("男", "雄"))
    if has_f and not has_m:
        return "female"
    if has_m and not has_f:
        return "male"
    return "unknown"


def extract_char_id_stem(raw_id: str | None) -> str:
    """Extract canonical operator ID stem (e.g. 'char_002_amiya' or 'avgnew_112_siege_1' -> '112_siege')."""
    s = (raw_id or "").strip().lower()
    if not s:
        return ""
    s = s.split("#", 1)[0].split("$", 1)[0]
    m = _CHAR_ID_STEM_RE.match(s)
    if m:
        return m.group(1).lower()
    return ""


def normalize_sprite_base_key(raw_key: str | None) -> str:
    """Normalize AVG sprite key or PRTS Data_Char key into a stable lowercase base sprite ID.

    Examples:
    - 'avg_npc_396_1-1$1' -> 'avg_npc_396_1'
    - 'avgnew_112_siege_1-12$2' -> 'avgnew_112_siege_1'
    - 'avg_npc_048#2$1' -> 'avg_npc_048'
    - 'avg_npc_048' -> 'avg_npc_048'
    """
    s = (raw_key or "").strip().lower()
    if not s:
        return ""
    s = s.split("$", 1)[0].split("#", 1)[0].strip()
    s = _EXPR_DASH_SUFFIX_RE.sub("", s)
    return s


def parse_cargo_operators(cargo_rows: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, str], dict[str, str]]:
    """Parse Cargo `chara + chara_extra_info` rows into (name_genders, char_id_genders, char_id_to_cn)."""
    name_genders: dict[str, str] = {}
    char_id_genders: dict[str, str] = {}
    char_id_to_cn: dict[str, str] = {}

    for row in cargo_rows:
        title = row.get("title", row) if isinstance(row, dict) else {}
        if not isinstance(title, dict):
            continue

        cn_name = str(title.get("cn") or title.get("page") or "").strip()
        en_name = str(title.get("en") or "").strip()
        char_id = str(title.get("charId") or "").strip().lower()
        if cn_name:
            if char_id:
                char_id_to_cn[char_id] = cn_name
                stem = extract_char_id_stem(char_id)
                if stem:
                    char_id_to_cn[stem] = cn_name
            if en_name:
                char_id_to_cn.setdefault(en_name.lower(), cn_name)

        gender = normalize_prts_sex(str(title.get("sex") or ""))
        if gender not in ("female", "male"):
            continue

        for field in ("cn", "page", "en"):
            val = str(title.get(field) or "").strip()
            if val:
                name_genders.setdefault(val, gender)
                low = val.lower()
                if low != val:
                    name_genders.setdefault(low, gender)

        if char_id:
            char_id_genders[char_id] = gender
            stem = extract_char_id_stem(char_id)
            if stem:
                char_id_genders[stem] = gender

    return name_genders, char_id_genders, char_id_to_cn


def parse_voiced_operator_pages(
    page_titles: list[str],
    *,
    merge_promotion_forms: bool = True,
) -> list[str]:
    """Parse PRTS `Category:干员语音` titles (`<干员名>/语音记录`) into deduplicated operator names.

    When ``merge_promotion_forms=True`` (default), promotion/class form variants such as
    ``阿米娅(近卫)`` and ``阿米娅(医疗)`` are collapsed into their base operator ``阿米娅``,
    while distinct alter operators (e.g. ``耀骑士临光``, ``假日威龙陈``) stay intact.
    """
    raw_names: list[str] = []
    for raw_title in page_titles or []:
        title = str(raw_title or "").strip()
        if not title or not title.endswith(_VOICED_PAGE_SUFFIX):
            continue
        op_name = title[: -len(_VOICED_PAGE_SUFFIX)].strip()
        if not op_name or "/" in op_name or ":" in op_name:
            continue
        if _TEMP_MODE_SUFFIX_RE.search(op_name):
            continue
        raw_names.append(op_name)

    if not merge_promotion_forms:
        return sorted(set(raw_names))

    raw_set = set(raw_names)
    merged: set[str] = set()
    for op_name in raw_names:
        if _PROMOTION_CLASS_SUFFIX_RE.search(op_name):
            base = _PROMOTION_CLASS_SUFFIX_RE.sub("", op_name).strip()
            merged.add(base or op_name)
            continue
        if _GENERIC_PAREN_SUFFIX_RE.search(op_name):
            base = _GENERIC_PAREN_SUFFIX_RE.sub("", op_name).strip()
            if base and base in raw_set:
                merged.add(base)
                continue
        merged.add(op_name)
    return sorted(merged)


def _sprite_variant_rank(raw_key: str) -> int:
    """Lower rank is preferred as the canonical neutral expression portrait for a base sprite."""
    k = raw_key.strip().lower()
    if "-" not in k and "$" not in k and "#" not in k:
        return 0
    if k.endswith("-1$1") or k.endswith("#1$1"):
        return 1
    if k.endswith("-1") or k.endswith("#1"):
        return 2
    if "$1" in k:
        return 3
    return 4


def parse_data_char_csv(csv_text: str) -> dict[str, str]:
    """Parse PRTS `Widget:Data_Char` CSV text into a compact deduplicated base_sprite -> URL map."""
    best: dict[str, tuple[int, str]] = {}
    for line in (csv_text or "").splitlines():
        s = line.strip()
        if not s or "," not in s:
            continue
        raw_key, url = s.split(",", 1)
        raw_key = raw_key.strip()
        url = url.strip()
        if not raw_key or not url.startswith(("https://", "http://")):
            continue
        base_key = normalize_sprite_base_key(raw_key)
        if not base_key:
            continue
        rank = _sprite_variant_rank(raw_key)
        prev = best.get(base_key)
        if prev is None or rank < prev[0]:
            best[base_key] = (rank, url)
    return {k: v[1] for k, v in best.items()}


def decode_sprite_png_to_bgr(raw_bytes: bytes) -> np.ndarray | None:
    """Decode an in-memory PNG/JPG sprite into a clean 3-channel BGR image for VLM inspection.

    Transparent RGBA cutouts are alpha-composited onto a neutral light-gray backdrop (235, 235, 235)
    so dark hair/outlines never bleed into pure black.
    """
    if not raw_bytes:
        return None
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
    if img is None or img.size == 0:
        return None
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.ndim == 3 and img.shape[2] == 4:
        bgr = img[:, :, :3].astype(np.float32)
        alpha = (img[:, :, 3:4].astype(np.float32)) / 255.0
        bg = np.full_like(bgr, 235.0)
        comp = bgr * alpha + bg * (1.0 - alpha)
        return np.clip(comp, 0, 255).astype(np.uint8)
    if img.ndim == 3 and img.shape[2] >= 3:
        return img[:, :, :3].copy()
    return None


class PrtsMetadataStore:
    """Thread-safe local JSON cache of PRTS operator genders, sprite URL index, and VLM results."""

    SCHEMA_VERSION = 1

    def __init__(self, cache_path: Path | str) -> None:
        self.cache_path = Path(cache_path)
        self._lock = threading.RLock()
        self.updated_at: str = ""
        self.operator_genders: dict[str, str] = {}
        self.char_id_genders: dict[str, str] = {}
        self.char_id_to_cn: dict[str, str] = {}
        self.sprite_urls: dict[str, str] = {}
        self.vlm_sprite_genders: dict[str, str] = {}
        self.voiced_operators: list[str] = []
        self.load()

    def load(self) -> bool:
        with self._lock:
            if not self.cache_path.is_file():
                return False
            try:
                data = json.loads(self.cache_path.read_text(encoding="utf-8"))
                if not isinstance(data, dict):
                    return False
                self.updated_at = str(data.get("updated_at") or "")
                self.operator_genders = {
                    str(k): str(v) for k, v in (data.get("operator_genders") or {}).items()
                }
                self.char_id_genders = {
                    str(k): str(v) for k, v in (data.get("char_id_genders") or {}).items()
                }
                self.char_id_to_cn = {
                    str(k): str(v) for k, v in (data.get("char_id_to_cn") or {}).items()
                }
                self.sprite_urls = {
                    str(k): str(v) for k, v in (data.get("sprite_urls") or {}).items()
                }
                self.vlm_sprite_genders = {
                    str(k): str(v) for k, v in (data.get("vlm_sprite_genders") or {}).items()
                }
                raw_voiced = data.get("voiced_operators") or []
                self.voiced_operators = (
                    [str(x).strip() for x in raw_voiced if str(x).strip()]
                    if isinstance(raw_voiced, list)
                    else []
                )
                return True
            except Exception as exc:
                logger.warning("读取 PRTS 元数据缓存失败 %s: %s", self.cache_path, exc)
                return False

    def save(self) -> None:
        with self._lock:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "schema_version": self.SCHEMA_VERSION,
                "updated_at": self.updated_at,
                "operator_genders": self.operator_genders,
                "char_id_genders": self.char_id_genders,
                "char_id_to_cn": self.char_id_to_cn,
                "sprite_urls": self.sprite_urls,
                "vlm_sprite_genders": self.vlm_sprite_genders,
                "voiced_operators": self.voiced_operators,
            }
            tmp_path = self.cache_path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
            tmp_path.replace(self.cache_path)

    def update_synced_data(
        self,
        operator_genders: dict[str, str],
        char_id_genders: dict[str, str],
        sprite_urls: dict[str, str] | None = None,
        char_id_to_cn: dict[str, str] | None = None,
    ) -> str:
        ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        with self._lock:
            self.updated_at = ts
            self.operator_genders = dict(operator_genders)
            self.char_id_genders = dict(char_id_genders)
            if char_id_to_cn is not None:
                self.char_id_to_cn = dict(char_id_to_cn)
            if sprite_urls is not None:
                self.sprite_urls = dict(sprite_urls)
            self.save()
        return ts

    def update_voiced_operators(self, names: list[str]) -> str:
        ts = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
        cleaned = sorted({str(x).strip() for x in names if str(x).strip()})
        with self._lock:
            self.updated_at = ts
            self.voiced_operators = cleaned
            self.save()
        return ts

    def resolve_operator_char_id(self, display_name: str | None) -> str:
        """Reverse-lookup canonical `char_*` ID for a Chinese operator name (prefers playable gendered IDs)."""
        name = (display_name or "").strip()
        if not name:
            return ""
        canonical = OPERATOR_ALIASES.get(name, name)
        targets = {name, canonical}
        with self._lock:
            candidates = [
                cid
                for cid, cn in self.char_id_to_cn.items()
                if cid.startswith("char_") and cn in targets
            ]
            if not candidates:
                return ""
            candidates.sort(
                key=lambda cid: (
                    0 if cid in self.char_id_genders else 1,
                    len(cid),
                    cid,
                )
            )
            return candidates[0]

    def list_voiced_operator_records(self) -> list[dict[str, str]]:
        """Pair cached voiced operator names with their canonical `char_id` and PRTS gender."""
        with self._lock:
            names = list(self.voiced_operators)
        records: list[dict[str, str]] = []
        for name in names:
            cid = self.resolve_operator_char_id(name)
            gender = self.lookup_operator_gender(name, cid)
            records.append(
                {
                    "display_name": name,
                    "char_id": cid,
                    "gender": gender,
                }
            )
        return records

    def resolve_operator_cn_name(self, token: str | None) -> str:
        """Resolve a charId (e.g. 'char_002_amiya'), stem ('002_amiya'), or EN name to canonical CN name."""
        raw = (token or "").strip()
        if not raw:
            return ""
        low = raw.lower()
        stem = extract_char_id_stem(low)
        with self._lock:
            for cand in (low, stem):
                if cand and cand in self.char_id_to_cn:
                    return self.char_id_to_cn[cand]
            if raw in self.operator_genders:
                return OPERATOR_ALIASES.get(raw, raw)
        return ""

    def summary_counts(self) -> dict[str, int | str]:
        with self._lock:
            unique_char_ids = sum(1 for k in self.char_id_genders if k.startswith("char_"))
            return {
                "operators": unique_char_ids or len(self.operator_genders),
                "operator_keys": len(self.operator_genders),
                "sprites": len(self.sprite_urls),
                "vlm_cached": len(self.vlm_sprite_genders),
                "voiced_operators": len(self.voiced_operators),
                "updated_at": self.updated_at,
            }

    def lookup_operator_gender(self, display_name: str | None, sprite_id: str = "") -> str:
        """Return 'female' | 'male' | 'unknown' from synced PRTS operator names or char_id stems."""
        name = (display_name or "").strip()
        canonical = OPERATOR_ALIASES.get(name, name)
        with self._lock:
            for cand in (canonical, name, canonical.lower(), name.lower()):
                if cand and cand in self.operator_genders:
                    g = self.operator_genders[cand]
                    if g in ("female", "male"):
                        return g

            sid = (sprite_id or "").strip().lower()
            if sid:
                if sid in self.char_id_genders:
                    g = self.char_id_genders[sid]
                    if g in ("female", "male"):
                        return g
                stem = extract_char_id_stem(sid)
                if stem and stem in self.char_id_genders:
                    g = self.char_id_genders[stem]
                    if g in ("female", "male"):
                        return g
        return "unknown"

    def lookup_sprite_url(self, sprite_id: str | None) -> tuple[str, str] | None:
        """Resolve an AVG sprite_id to (canonical_base_key, media.prts.wiki URL) if indexed."""
        base = normalize_sprite_base_key(sprite_id)
        if not base:
            return None
        candidates: list[str] = [base]
        stripped = _VARIANT_NUM_SUFFIX_RE.sub("", base)
        if stripped and stripped != base:
            candidates.append(stripped)
        if not _VARIANT_NUM_SUFFIX_RE.search(base):
            candidates.append(f"{base}_1")
        if base.startswith("char_"):
            rest = base[len("char_"):]
            candidates.extend([f"avg_{rest}", f"avgnew_{rest}", f"avg_{rest}_1", f"avgnew_{rest}_1"])
        elif base.startswith("avg_"):
            rest = base[len("avg_"):]
            candidates.extend([f"avgnew_{rest}", f"char_{rest}"])

        with self._lock:
            for cand in candidates:
                url = self.sprite_urls.get(cand)
                if url:
                    return cand, url
        return None

    def get_vlm_sprite_gender(self, sprite_id_or_key: str | None) -> str | None:
        base = normalize_sprite_base_key(sprite_id_or_key)
        if not base:
            return None
        stripped = _VARIANT_NUM_SUFFIX_RE.sub("", base)
        with self._lock:
            for cand in (base, stripped):
                if cand and cand in self.vlm_sprite_genders:
                    return self.vlm_sprite_genders[cand]
        return None

    def set_vlm_sprite_gender(self, sprite_id_or_key: str, gender: str) -> None:
        base = normalize_sprite_base_key(sprite_id_or_key)
        if not base or gender not in ("female", "male", "masked"):
            return
        with self._lock:
            self.vlm_sprite_genders[base] = gender
            self.save()


class PrtsMetadataClient:
    """Polite read-only HTTP client for PRTS MediaWiki API metadata and single on-demand sprites."""

    MAX_SPRITE_BYTES = 8 * 1024 * 1024  # 8 MB hard cap

    def __init__(
        self,
        api_url: str = PRTS_API_URL,
        timeout_s: float = 15.0,
        sprite_timeout_s: float = 8.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_url = api_url
        self.timeout_s = float(timeout_s)
        self.sprite_timeout_s = float(sprite_timeout_s)
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=self.timeout_s,
            headers={"User-Agent": PRTS_USER_AGENT},
            follow_redirects=True,
        )

    def close(self) -> None:
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass

    def fetch_operator_genders(self, page_size: int = 500) -> tuple[dict[str, str], dict[str, str], dict[str, str], int]:
        """Paginate Cargo `chara + chara_extra_info` to fetch all operators' names, charIds, and genders."""
        all_rows: list[dict[str, Any]] = []
        offset = 0
        limit = max(50, min(500, int(page_size)))
        while True:
            resp = self._client.get(
                self.api_url,
                params={
                    "action": "cargoquery",
                    "tables": "chara,chara_extra_info",
                    "join_on": "chara._pageName=chara_extra_info._pageName",
                    "fields": "chara._pageName=page,chara.charId=charId,chara.cn=cn,chara.en=en,chara_extra_info.sex=sex",
                    "limit": limit,
                    "offset": offset,
                    "format": "json",
                },
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                err_info = data["error"].get("info") or str(data["error"])
                raise RuntimeError(f"PRTS Cargo API 错误: {err_info}")
            batch = data.get("cargoquery") or []
            if not isinstance(batch, list):
                break
            all_rows.extend(batch)
            if len(batch) < limit:
                break
            offset += limit
            if offset >= 5000:
                break

        name_genders, char_id_genders, char_id_to_cn = parse_cargo_operators(all_rows)
        return name_genders, char_id_genders, char_id_to_cn, len(all_rows)

    def fetch_sprite_url_index(self) -> dict[str, str]:
        """Fetch PRTS `Widget:Data_Char` text mapping and deduplicate to base_sprite -> URL."""
        resp = self._client.get(
            self.api_url,
            params={
                "action": "query",
                "titles": "Widget:Data_Char",
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "format": "json",
            },
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        data = resp.json()
        pages = (data.get("query") or {}).get("pages") or {}
        if not isinstance(pages, dict) or not pages:
            return {}
        page = next(iter(pages.values()))
        revs = page.get("revisions") or []
        if not revs:
            return {}
        slots = revs[0].get("slots") or {}
        content = (slots.get("main") or {}).get("*") or revs[0].get("*") or ""
        return parse_data_char_csv(str(content))

    def sync_into_store(self, store: PrtsMetadataStore, include_sprites: bool = True) -> PrtsSyncResult:
        """Fetch operator genders + charId mapping + deduplicated sprite URL index and save atomically."""
        name_genders, char_id_genders, char_id_to_cn, op_rows = self.fetch_operator_genders()
        sprite_urls: dict[str, str] | None = None
        if include_sprites:
            try:
                sprite_urls = self.fetch_sprite_url_index()
            except Exception as exc:
                logger.warning("拉取 PRTS Widget:Data_Char 立绘索引失败（保留已有索引）: %s", exc)
                sprite_urls = None
        ts = store.update_synced_data(
            name_genders,
            char_id_genders,
            sprite_urls=sprite_urls,
            char_id_to_cn=char_id_to_cn,
        )
        resolved_ops = sum(1 for k in char_id_genders if k.startswith("char_"))
        return PrtsSyncResult(
            operator_rows=op_rows,
            resolved_operators=resolved_ops or len(name_genders),
            gender_entries=len(name_genders),
            char_id_entries=len(char_id_genders),
            sprite_index_entries=len(store.sprite_urls),
            updated_at=ts,
        )

    def fetch_voiced_operators(
        self,
        page_size: int = 500,
        merge_promotion_forms: bool = True,
    ) -> list[str]:
        """Paginate PRTS `Category:干员语音` (`<干员名>/语音记录`) to list operators with voice lines."""
        titles: list[str] = []
        cmcontinue: str | None = None
        limit = max(50, min(500, int(page_size)))
        pages_fetched = 0
        while pages_fetched < 25:
            params: dict[str, Any] = {
                "action": "query",
                "list": "categorymembers",
                "cmtitle": _PRTS_VOICED_CATEGORY,
                "cmnamespace": 0,
                "cmtype": "page",
                "cmlimit": limit,
                "format": "json",
            }
            if cmcontinue:
                params["cmcontinue"] = cmcontinue
            resp = self._client.get(
                self.api_url,
                params=params,
                timeout=self.timeout_s,
            )
            resp.raise_for_status()
            data = resp.json()
            if isinstance(data, dict) and "error" in data:
                err_info = data["error"].get("info") or str(data["error"])
                raise RuntimeError(f"PRTS 分类查询错误: {err_info}")
            members = ((data.get("query") or {}).get("categorymembers") or []) if isinstance(data, dict) else []
            if not isinstance(members, list):
                break
            for item in members:
                if isinstance(item, dict) and item.get("title"):
                    titles.append(str(item["title"]))
            pages_fetched += 1
            cont = data.get("continue") if isinstance(data, dict) else None
            next_token = str(cont.get("cmcontinue") or "").strip() if isinstance(cont, dict) else ""
            if not next_token:
                break
            cmcontinue = next_token

        parsed = parse_voiced_operator_pages(titles, merge_promotion_forms=merge_promotion_forms)
        if not parsed:
            raise RuntimeError("未从 PRTS「分类:干员语音」获取到任何干员语音页，请稍后重试或检查网络。")
        return parsed

    def fetch_and_sync_voiced_operators(
        self,
        store: PrtsMetadataStore,
        *,
        ensure_gender_index: bool = True,
        merge_promotion_forms: bool = True,
    ) -> tuple[list[dict[str, str]], bool]:
        """Fetch voiced operators from PRTS, ensure gender index is available, cache, and return paired records."""
        gender_synced_now = False
        if ensure_gender_index and (not store.operator_genders or not store.char_id_to_cn):
            self.sync_into_store(store, include_sprites=(not bool(store.sprite_urls)))
            gender_synced_now = True
        voiced_names = self.fetch_voiced_operators(merge_promotion_forms=merge_promotion_forms)
        store.update_voiced_operators(voiced_names)
        return store.list_voiced_operator_records(), gender_synced_now

    def fetch_sprite_image_bgr(self, url: str) -> np.ndarray | None:
        """Fetch a single portrait PNG into memory only (never persisted to disk) and decode to BGR."""
        target = (url or "").strip()
        if not target.startswith(("https://", "http://")):
            return None
        try:
            resp = self._client.get(target, timeout=self.sprite_timeout_s)
            resp.raise_for_status()
            raw = resp.content
            if not raw or len(raw) > self.MAX_SPRITE_BYTES:
                return None
            return decode_sprite_png_to_bgr(raw)
        except Exception as exc:
            logger.warning("按需拉取 PRTS 立绘失败 (%s): %s", target, exc)
            return None
