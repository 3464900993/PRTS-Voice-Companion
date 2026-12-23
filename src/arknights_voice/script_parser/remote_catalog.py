"""On-demand online catalog & script fetcher for Kengxxiao/ArknightsGameData (zh_CN)."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Callable
from urllib.parse import urlparse

import httpx

from arknights_voice.script_parser.loader import ScriptLineCountCache, StageScriptInfo, load_stage_lines
from arknights_voice.shared.logging_setup import get_logger

logger = get_logger("remote_catalog")

# Multi-mirror bases for Kengxxiao/ArknightsGameData (master branch), prioritized by China-direct availability
DEFAULT_MIRRORS: tuple[str, ...] = (
    "https://hk.gh-proxy.com/https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master",
    "https://jsd.onmicrosoft.cn/gh/Kengxxiao/ArknightsGameData@master",
    "https://gh-proxy.com/https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master",
    "https://gcore.jsdelivr.net/gh/Kengxxiao/ArknightsGameData@master",
    "https://testingcf.jsdelivr.net/gh/Kengxxiao/ArknightsGameData@master",
    "https://gh-proxy.org/https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master",
    "https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master",
)


def build_mirrors_with_custom(custom_mirror: str = "", base_mirrors: tuple[str, ...] = DEFAULT_MIRRORS) -> tuple[str, ...]:
    """Prepend an optional user-specified mirror prefix ahead of the default failover list."""
    raw = (custom_mirror or "").strip().rstrip("/")
    if not raw:
        return tuple(m.rstrip("/") for m in base_mirrors)
    # Allow entering either a full repo base URL (kept verbatim) or a bare proxy origin like https://my-proxy.com
    parsed = urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.path in ("", "/"):
        cand = f"{raw}/https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master"
    else:
        cand = raw
    dedup = [cand] + [m.rstrip("/") for m in base_mirrors if m.rstrip("/") != cand]
    return tuple(dedup)

REVIEW_TABLE_REL = "zh_CN/gamedata/excel/story_review_table.json"
STORY_TXT_PREFIX = "zh_CN/gamedata/story"
PRTS_API_URL = "https://prts.wiki/api.php"
PRTS_FALLBACK_MIRROR_LABEL = "prts.wiki (备用源)"

CATEGORY_META: tuple[tuple[str, str], ...] = (
    ("MAINLINE", "📘 主线剧情"),
    ("ACTIVITY", "📙 别传与插曲"),
    ("MINI_ACTIVITY", "📗 故事集"),
    ("NONE", "📒 干员密录"),
)

_MAIN_NUM_RE = re.compile(r"^main_(\d+)$", re.IGNORECASE)
_MAIN_PATH_EP_RE = re.compile(r"(?:^|/)level_main_(\d+)-", re.IGNORECASE)
_ACT_PATH_RE = re.compile(r"^activities/([^/]+)/", re.IGNORECASE)
_SAFE_TEXT_PATH_RE = re.compile(r"^[A-Za-z0-9_/\-.]+$")
_STAGE_CODE_PREFIX_RE = re.compile(r"^([A-Z0-9]+-[A-Z0-9]+(?:\s*\([^)]+\))?)\s+(.+)$", re.IGNORECASE)
_PRTS_STORY_TYPE_MAP: dict[str, str] = {
    "主线": "MAINLINE",
    "支线": "ACTIVITY",
    "剧情": "MINI_ACTIVITY",
    "干员密录": "NONE",
}
_PRTS_TAG_SUFFIX_MAP: dict[str, str] = {
    "/BEG": "行动前",
    "/END": "行动后",
    "/NBT": "幕间",
}


@dataclass(slots=True)
class RemoteStoryEntry:
    story_id: str
    stage_id: str
    chapter_id: str
    story_code: str
    story_name: str
    avg_tag: str
    story_txt: str
    sort_order: int = 0

    @property
    def display_label(self) -> str:
        parts: list[str] = []
        if self.story_code:
            parts.append(self.story_code)
        if self.avg_tag and self.avg_tag not in ("幕间",):
            parts.append(self.avg_tag)
        elif not self.story_code and self.avg_tag:
            parts.append(self.avg_tag)
        prefix = " ".join(parts)
        if prefix and self.story_name:
            return f"{prefix} · {self.story_name}"
        return self.story_name or prefix or self.stage_id


@dataclass(slots=True)
class RemoteChapterGroup:
    chapter_id: str
    name: str
    entry_type: str  # MAINLINE | ACTIVITY | MINI_ACTIVITY | NONE
    start_time: int = 0
    stories: list[RemoteStoryEntry] = field(default_factory=list)

    @property
    def display_label(self) -> str:
        m = _MAIN_NUM_RE.match(self.chapter_id)
        if m:
            ep = int(m.group(1))
            return f"第{ep}章 · {self.name}"
        return f"{self.name} ({self.chapter_id})" if self.name else self.chapter_id


@dataclass(slots=True)
class RemoteStoryCatalog:
    fetched_at: float
    source_mirror: str
    chapters: list[RemoteChapterGroup] = field(default_factory=list)

    @property
    def total_stories(self) -> int:
        return sum(len(ch.stories) for ch in self.chapters)


def parse_story_review_table(raw_table: dict, source_mirror: str = "") -> RemoteStoryCatalog:
    """Parse ArknightsGameData story_review_table.json into categorized, ordered chapter groups."""
    groups: list[RemoteChapterGroup] = []
    for raw_cid, entry in raw_table.items():
        if not isinstance(entry, dict):
            continue
        cid = str(entry.get("id") or raw_cid).strip()
        name = str(entry.get("name") or cid).strip()
        et = str(entry.get("entryType") or "NONE").strip().upper()
        if et not in ("MAINLINE", "ACTIVITY", "MINI_ACTIVITY", "NONE"):
            et = "NONE"
        start_time = int(entry.get("startTime") or 0)
        unlocks = entry.get("infoUnlockDatas") or []
        if not isinstance(unlocks, list) or not unlocks:
            continue

        stories: list[RemoteStoryEntry] = []
        seen_txt: set[str] = set()
        for idx, item in enumerate(unlocks):
            if not isinstance(item, dict):
                continue
            story_txt = str(item.get("storyTxt") or "").strip().lstrip("/")
            if story_txt.lower().endswith(".txt"):
                story_txt = story_txt[:-4]
            if not story_txt or story_txt in seen_txt:
                continue
            seen_txt.add(story_txt)
            stage_id = Path(story_txt).name
            stories.append(
                RemoteStoryEntry(
                    story_id=str(item.get("storyId") or stage_id).strip(),
                    stage_id=stage_id,
                    chapter_id=cid,
                    story_code=str(item.get("storyCode") or "").strip(),
                    story_name=str(item.get("storyName") or "").strip(),
                    avg_tag=str(item.get("avgTag") or "").strip(),
                    story_txt=story_txt,
                    sort_order=int(item.get("storySort") or idx),
                )
            )
        if not stories:
            continue
        stories.sort(key=lambda s: (s.sort_order, s.stage_id))
        groups.append(
            RemoteChapterGroup(
                chapter_id=cid,
                name=name,
                entry_type=et,
                start_time=start_time,
                stories=stories,
            )
        )

    def _chapter_sort_key(g: RemoteChapterGroup):
        if g.entry_type == "MAINLINE":
            m = _MAIN_NUM_RE.match(g.chapter_id)
            return (0, int(m.group(1)) if m else 9999, g.chapter_id)
        if g.entry_type == "ACTIVITY":
            # Newest side stories / intermezzi first
            return (1, -g.start_time, g.chapter_id)
        if g.entry_type == "MINI_ACTIVITY":
            return (2, -g.start_time, g.chapter_id)
        return (3, g.name, g.chapter_id)

    groups.sort(key=_chapter_sort_key)
    return RemoteStoryCatalog(
        fetched_at=time.time(),
        source_mirror=source_mirror,
        chapters=groups,
    )


def extract_prts_story_script(wikitext: str) -> str:
    """Extract raw AVG .txt script from PRTS Wiki `{{剧情模拟器|...|文本数据=...}}` wikitext.

    Uses balanced `{{` / `}}` depth scanning so single-brace tokens like `{@nickname}`
    and nested wiki escapes like `{{!}}` never truncate dialogue.
    """
    src = str(wikitext or "")
    tpl_idx = src.find("{{剧情模拟器")
    if tpl_idx < 0:
        raise RuntimeError("PRTS 剧情页面缺少 {{剧情模拟器}} 模板")

    # Walk from `{{剧情模拟器` tracking `{{` / `}}` depth to find top-level `文本数据=` and matching `}}`
    i = tpl_idx
    n = len(src)
    depth = 0
    data_start = -1
    data_end = -1
    marker = "文本数据="
    m_len = len(marker)

    while i < n:
        if i + 1 < n and src[i] == "{" and src[i + 1] == "{":
            depth += 1
            i += 2
            continue
        if i + 1 < n and src[i] == "}" and src[i + 1] == "}":
            depth -= 1
            if depth <= 0:
                if data_start >= 0:
                    data_end = i
                break
            i += 2
            continue
        if data_start < 0 and depth == 1 and src.startswith(marker, i):
            data_start = i + m_len
            i = data_start
            continue
        i += 1

    if data_start < 0 or data_end <= data_start:
        raise RuntimeError("PRTS {{剧情模拟器}} 模板中未找到有效 文本数据= 内容")

    script = src[data_start:data_end].replace("{{!}}", "|").strip()
    if not script:
        raise RuntimeError("PRTS 剧情文本数据为空")
    return script + "\n"


def _parse_prts_page_label(page_name: str, fallback_stage_id: str) -> tuple[str, str, str]:
    """Split a PRTS story page title (e.g. '10-2 抢夺目标/BEG') into (story_code, story_name, avg_tag)."""
    raw = (page_name or "").strip()
    avg_tag = ""
    upper = raw.upper()
    for suf, tag in _PRTS_TAG_SUFFIX_MAP.items():
        if upper.endswith(suf):
            raw = raw[: -len(suf)].strip()
            avg_tag = tag
            break
    story_code = ""
    story_name = raw or fallback_stage_id
    m = _STAGE_CODE_PREFIX_RE.match(raw)
    if m:
        story_code = m.group(1).strip()
        story_name = m.group(2).strip()
    return story_code, story_name, avg_tag


def parse_prts_cargo_catalog(
    cargo_rows: list[dict],
    source_mirror: str = PRTS_FALLBACK_MIRROR_LABEL,
) -> tuple[RemoteStoryCatalog, dict[str, str]]:
    """Build a RemoteStoryCatalog and textPath->pageName index from PRTS Cargo `story` rows."""
    chapters_map: dict[str, RemoteChapterGroup] = {}
    page_map: dict[str, str] = {}
    seen_txt: set[str] = set()

    for idx, row in enumerate(cargo_rows):
        title = row.get("title", row) if isinstance(row, dict) else {}
        if not isinstance(title, dict):
            continue
        text_path = str(title.get("textPath") or "").strip().lstrip("/").replace("\\", "/")
        if text_path.lower().endswith(".txt"):
            text_path = text_path[:-4]
        page_name = str(title.get("page") or title.get("_pageName") or "").strip()
        if not text_path or not page_name or text_path in seen_txt:
            continue
        seen_txt.add(text_path)
        page_map[text_path] = page_name

        story_type = str(title.get("storyType") or "").strip()
        story_group = str(title.get("storyGroup") or "").strip()
        entry_type = _PRTS_STORY_TYPE_MAP.get(story_type, "NONE")
        stage_id = Path(text_path).name

        m_main = _MAIN_PATH_EP_RE.search(text_path)
        m_act = _ACT_PATH_RE.match(text_path)
        if m_main and entry_type == "MAINLINE":
            cid = f"main_{int(m_main.group(1))}"
        elif m_act:
            cid = m_act.group(1).strip()
        elif story_group:
            cid = f"prts_{entry_type.lower()}_{story_group}"
        else:
            cid = f"prts_{entry_type.lower()}_{Path(text_path).parent.name or 'misc'}"

        grp = chapters_map.get(cid)
        if grp is None:
            grp = RemoteChapterGroup(
                chapter_id=cid,
                name=story_group or cid,
                entry_type=entry_type,
                start_time=0,
                stories=[],
            )
            chapters_map[cid] = grp

        story_code, story_name, avg_tag = _parse_prts_page_label(page_name, stage_id)
        grp.stories.append(
            RemoteStoryEntry(
                story_id=stage_id,
                stage_id=stage_id,
                chapter_id=cid,
                story_code=story_code,
                story_name=story_name,
                avg_tag=avg_tag,
                story_txt=text_path,
                sort_order=idx,
            )
        )

    groups = list(chapters_map.values())
    for g in groups:
        g.stories.sort(key=lambda s: (s.stage_id, s.sort_order))

    def _prts_sort_key(g: RemoteChapterGroup):
        if g.entry_type == "MAINLINE":
            m = _MAIN_NUM_RE.match(g.chapter_id)
            return (0, int(m.group(1)) if m else 9999, g.chapter_id)
        if g.entry_type == "ACTIVITY":
            return (1, g.name, g.chapter_id)
        if g.entry_type == "MINI_ACTIVITY":
            return (2, g.name, g.chapter_id)
        return (3, g.name, g.chapter_id)

    groups.sort(key=_prts_sort_key)
    catalog = RemoteStoryCatalog(
        fetched_at=time.time(),
        source_mirror=source_mirror,
        chapters=groups,
    )
    return catalog, page_map


def save_remote_catalog(catalog: RemoteStoryCatalog, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    payload = asdict(catalog)
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_remote_catalog(path: Path) -> RemoteStoryCatalog | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        chapters: list[RemoteChapterGroup] = []
        for ch in raw.get("chapters", []):
            stories = [RemoteStoryEntry(**st) for st in ch.get("stories", [])]
            chapters.append(
                RemoteChapterGroup(
                    chapter_id=ch["chapter_id"],
                    name=ch.get("name", ch["chapter_id"]),
                    entry_type=ch.get("entry_type", "NONE"),
                    start_time=int(ch.get("start_time", 0)),
                    stories=stories,
                )
            )
        return RemoteStoryCatalog(
            fetched_at=float(raw.get("fetched_at", 0.0)),
            source_mirror=str(raw.get("source_mirror", "")),
            chapters=chapters,
        )
    except Exception as exc:
        logger.warning("读取本地缓存的在线目录失败: %s", exc)
        return None


def resolve_local_script_path(dest_root: Path, story_txt: str) -> Path:
    """Resolve safe relative local path under dest_root for an ArknightsGameData storyTxt."""
    clean = story_txt.strip().lstrip("/").replace("\\", "/")
    if clean.lower().endswith(".txt"):
        clean = clean[:-4]
    parts = [p for p in clean.split("/") if p and p not in (".", "..")]
    return dest_root.joinpath(*parts).with_suffix(".txt")


class ArknightsGameDataFetcher:
    """Fetches story_review_table.json and on-demand AVG .txt scripts with mirror failover + PRTS fallback."""

    def __init__(
        self,
        mirrors: tuple[str, ...] = DEFAULT_MIRRORS,
        timeout_s: float = 15.0,
        transport: httpx.BaseTransport | None = None,
        custom_mirror: str = "",
        enable_prts_fallback: bool = True,
        prts_api_url: str = PRTS_API_URL,
    ) -> None:
        self._base_mirrors = tuple(m.rstrip("/") for m in mirrors)
        self.mirrors = build_mirrors_with_custom(custom_mirror, self._base_mirrors)
        self.timeout_s = timeout_s
        self._transport = transport
        self.enable_prts_fallback = bool(enable_prts_fallback)
        self.prts_api_url = (prts_api_url or PRTS_API_URL).strip()
        self._preferred_mirror: str | None = None
        self._mirror_lock = threading.Lock()
        self._fs_lock = threading.Lock()
        self._prts_page_map: dict[str, str] = {}
        self._prts_lock = threading.Lock()

    def set_custom_mirror(self, custom_mirror: str = "") -> None:
        with self._mirror_lock:
            self.mirrors = build_mirrors_with_custom(custom_mirror, self._base_mirrors)
            self._preferred_mirror = None

    def _ordered_mirrors(self) -> list[str]:
        with self._mirror_lock:
            pref = self._preferred_mirror
            mirrors = self.mirrors
        if pref and pref in mirrors:
            return [pref] + [m for m in mirrors if m != pref]
        return list(mirrors)

    def _set_preferred(self, mirror: str) -> None:
        with self._mirror_lock:
            self._preferred_mirror = mirror

    def _get_bytes_with_failover(self, rel_path: str) -> tuple[bytes, str]:
        last_err: Exception | None = None
        rel = rel_path.lstrip("/")
        req_timeout = httpx.Timeout(
            connect=min(5.0, float(self.timeout_s)),
            read=float(self.timeout_s),
            write=10.0,
            pool=5.0,
        )
        with httpx.Client(
            timeout=req_timeout,
            follow_redirects=True,
            transport=self._transport,
            headers={"User-Agent": "PRTS-Voice-Companion/1.0"},
        ) as client:
            for mirror in self._ordered_mirrors():
                url = f"{mirror}/{rel}"
                try:
                    resp = client.get(url)
                    if resp.status_code == 200 and resp.content:
                        self._set_preferred(mirror)
                        return resp.content, mirror
                    last_err = RuntimeError(f"HTTP {resp.status_code} ({url})")
                except Exception as exc:
                    last_err = exc
                    logger.debug("镜像请求失败，切换下一个镜像: %s -> %s", url, exc)
        raise RuntimeError(f"所有 ArknightsGameData 镜像源均拉取失败 ({rel}): {last_err}")

    def _fetch_prts_catalog(self) -> RemoteStoryCatalog:
        """Last-resort fallback: build story catalog from PRTS Wiki Cargo `story` table."""
        req_timeout = httpx.Timeout(
            connect=min(6.0, float(self.timeout_s)),
            read=float(self.timeout_s),
            write=10.0,
            pool=5.0,
        )
        all_rows: list[dict] = []
        offset = 0
        limit = 500
        with httpx.Client(
            timeout=req_timeout,
            follow_redirects=True,
            transport=self._transport,
            headers={"User-Agent": "PRTS-Voice-Companion/0.1 (non-commercial story fallback)"},
        ) as client:
            while True:
                resp = client.get(
                    self.prts_api_url,
                    params={
                        "action": "cargoquery",
                        "tables": "story",
                        "fields": "_pageName=page,storyGroup,storyType,textPath",
                        "limit": limit,
                        "offset": offset,
                        "format": "json",
                    },
                )
                resp.raise_for_status()
                data = resp.json()
                if isinstance(data, dict) and "error" in data:
                    raise RuntimeError(f"PRTS Cargo story 错误: {data['error'].get('info') or data['error']}")
                batch = data.get("cargoquery") or []
                if not isinstance(batch, list):
                    break
                all_rows.extend(batch)
                if len(batch) < limit:
                    break
                offset += limit
                if offset >= 10000:
                    break

        if not all_rows:
            raise RuntimeError("PRTS 备用源未返回任何剧情目录数据")

        catalog, page_map = parse_prts_cargo_catalog(all_rows, source_mirror=PRTS_FALLBACK_MIRROR_LABEL)
        with self._prts_lock:
            self._prts_page_map.update(page_map)
        return catalog

    def _download_story_from_prts(self, clean_story_txt: str) -> bytes:
        """Last-resort fallback: fetch a single stage's raw AVG script from PRTS Wiki by textPath."""
        if not _SAFE_TEXT_PATH_RE.match(clean_story_txt):
            raise RuntimeError(f"非法的 textPath 格式，无法查询 PRTS 备用源: {clean_story_txt}")

        req_timeout = httpx.Timeout(
            connect=min(6.0, float(self.timeout_s)),
            read=float(self.timeout_s),
            write=10.0,
            pool=5.0,
        )
        with httpx.Client(
            timeout=req_timeout,
            follow_redirects=True,
            transport=self._transport,
            headers={"User-Agent": "PRTS-Voice-Companion/0.1 (non-commercial story fallback)"},
        ) as client:
            with self._prts_lock:
                page_title = self._prts_page_map.get(clean_story_txt, "")

            if not page_title:
                r_q = client.get(
                    self.prts_api_url,
                    params={
                        "action": "cargoquery",
                        "tables": "story",
                        "fields": "_pageName=page,textPath",
                        "where": f"textPath='{clean_story_txt}'",
                        "limit": 5,
                        "format": "json",
                    },
                )
                r_q.raise_for_status()
                rows = (r_q.json() or {}).get("cargoquery") or []
                for row in rows:
                    t = row.get("title", {}) if isinstance(row, dict) else {}
                    candidate = str(t.get("page") or t.get("_pageName") or "").strip()
                    if candidate:
                        page_title = candidate
                        break
                if not page_title:
                    raise RuntimeError(f"PRTS 备用源中未找到对应剧情页 ({clean_story_txt})")
                with self._prts_lock:
                    self._prts_page_map[clean_story_txt] = page_title

            r_p = client.get(
                self.prts_api_url,
                params={
                    "action": "query",
                    "titles": page_title,
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "format": "json",
                },
            )
            r_p.raise_for_status()
            pages = ((r_p.json() or {}).get("query") or {}).get("pages") or {}
            if not isinstance(pages, dict) or not pages:
                raise RuntimeError(f"PRTS 剧情页面返回为空 ({page_title})")
            page = next(iter(pages.values()))
            revs = page.get("revisions") or []
            if not revs:
                raise RuntimeError(f"PRTS 剧情页面缺少正文修订 ({page_title})")
            slots = revs[0].get("slots") or {}
            wikitext = (slots.get("main") or {}).get("*") or revs[0].get("*") or ""
            script_txt = extract_prts_story_script(str(wikitext))
            logger.info("[PRTS 备用源] 已兜底拉取剧本: %s (%s)", clean_story_txt, page_title)
            return script_txt.encode("utf-8")

    def fetch_catalog(self) -> RemoteStoryCatalog:
        """Download story_review_table.json (~90KB), falling back to PRTS Cargo `story` if all mirrors fail."""
        t0 = time.perf_counter()
        try:
            raw_bytes, mirror = self._get_bytes_with_failover(REVIEW_TABLE_REL)
            raw_table = json.loads(raw_bytes.decode("utf-8-sig"))
            catalog = parse_story_review_table(raw_table, source_mirror=mirror)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "在线剧情目录抓取完成: %d 个章节, %d 个关卡 (%.0fms, mirror=%s)",
                len(catalog.chapters),
                catalog.total_stories,
                elapsed_ms,
                mirror,
            )
            return catalog
        except Exception as primary_exc:
            if not self.enable_prts_fallback:
                raise
            logger.warning("ArknightsGameData 目录拉取全部失败，自动切换至 PRTS 备用源: %s", primary_exc)
            try:
                catalog = self._fetch_prts_catalog()
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                logger.info(
                    "[PRTS 备用源] 剧情目录兜底抓取完成: %d 个章节, %d 个关卡 (%.0fms)",
                    len(catalog.chapters),
                    catalog.total_stories,
                    elapsed_ms,
                )
                return catalog
            except Exception as fb_exc:
                raise RuntimeError(
                    f"{primary_exc}；PRTS 备用源亦失败: {fb_exc}"
                ) from fb_exc

    def test_mirror_url(self, custom_mirror: str = "", timeout_s: float = 12.0) -> tuple[bool, str]:
        """Functionally verify that a story mirror URL serves real ArknightsGameData story_review_table.json.

        Strictly probes ONLY the requested custom mirror (never silently falls back to built-in mirrors).
        When ``custom_mirror`` is empty, probes the primary built-in default mirror.
        """
        raw_input = (custom_mirror or "").strip()
        is_default = not raw_input
        if raw_input:
            parsed = urlparse(raw_input)
            if (
                any(ch.isspace() for ch in raw_input)
                or parsed.scheme not in ("http", "https")
                or not parsed.netloc
                or ("." not in parsed.netloc and parsed.hostname not in ("localhost",))
            ):
                return False, "连接失败：链接格式无效（需以 http:// 或 https:// 开头并包含有效域名）"
            target_mirror = build_mirrors_with_custom(raw_input, base_mirrors=())[0]
        else:
            target_mirror = DEFAULT_MIRRORS[0].rstrip("/")

        probe_url = f"{target_mirror}/{REVIEW_TABLE_REL}"
        t0 = time.perf_counter()
        req_timeout = httpx.Timeout(connect=min(6.0, float(timeout_s)), read=float(timeout_s), write=10.0, pool=5.0)
        try:
            with httpx.Client(
                timeout=req_timeout,
                follow_redirects=True,
                transport=self._transport,
                headers={"User-Agent": "PRTS-Voice-Companion/0.1 (story mirror probe)"},
            ) as client:
                resp = client.get(probe_url)
        except Exception as exc:
            return False, f"连接失败：无法访问该镜像源 ({exc})"

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000.0))
        if resp.status_code != 200:
            return (
                False,
                f"校验失败 (HTTP {resp.status_code})：该站点未能返回明日方舟剧情目录 ({REVIEW_TABLE_REL})",
            )

        raw = resp.content or b""
        head = raw.lstrip()[:64].lower()
        if not raw:
            return False, "校验失败：目标地址返回内容为空"
        if head.startswith((b"<!doctype", b"<html", b"<head", b"<body")):
            return (
                False,
                "校验失败：网站可访问，但返回的是普通 HTML 网页而非明日方舟剧情 JSON，不适用于剧情镜像源",
            )

        try:
            data = json.loads(raw.decode("utf-8-sig"))
        except Exception as exc:
            return (
                False,
                f"校验失败：网站可访问，但返回内容不是有效 JSON ({exc})，不适用于剧情镜像源",
            )

        if not isinstance(data, dict) or not data:
            return (
                False,
                "校验失败：返回了 JSON，但结构不是 ArknightsGameData 剧情目录对象，不适用于剧情镜像源",
            )

        catalog = parse_story_review_table(data, source_mirror=target_mirror)
        if not catalog.chapters or catalog.total_stories <= 0:
            return (
                False,
                "校验失败：网站返回了 JSON，但缺少明日方舟剧情目录字段 (infoUnlockDatas / storyTxt)，不适用于当前功能",
            )

        tag = "默认首选镜像" if is_default else "自定义镜像源"
        return (
            True,
            f"校验通过 ({tag} · 有效明日方舟剧情源：{len(catalog.chapters)} 章 / {catalog.total_stories} 关 · {elapsed_ms}ms)",
        )

    def download_story_txt(self, story_txt: str, dest_root: Path, force: bool = False) -> tuple[Path, bool]:
        """Ensure story_txt exists locally under dest_root; falls back to PRTS Wiki if all mirrors fail."""
        local_path = resolve_local_script_path(dest_root, story_txt)
        if not force and local_path.is_file() and local_path.stat().st_size > 0:
            return local_path, False

        clean = story_txt.strip().lstrip("/").replace("\\", "/")
        if clean.lower().endswith(".txt"):
            clean = clean[:-4]
        rel_url = f"{STORY_TXT_PREFIX}/{clean}.txt"
        try:
            raw_bytes, _ = self._get_bytes_with_failover(rel_url)
        except Exception as primary_exc:
            if not self.enable_prts_fallback:
                raise
            logger.warning("ArknightsGameData 剧本下载失败 (%s)，自动切换 PRTS 备用源: %s", clean, primary_exc)
            try:
                raw_bytes = self._download_story_from_prts(clean)
            except Exception as fb_exc:
                raise RuntimeError(
                    f"{primary_exc}；PRTS 备用源亦失败: {fb_exc}"
                ) from fb_exc

        with self._fs_lock:
            local_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = local_path.with_name(f"{local_path.name}.{threading.get_ident()}.tmp")
        tmp.write_bytes(raw_bytes)
        os.replace(tmp, local_path)
        return local_path, True

    def download_stages_batch(
        self,
        stages: list[StageScriptInfo],
        dest_root: Path,
        concurrency: int = 4,
        stop_event: threading.Event | None = None,
        on_progress: Callable[[int, int, str], None] | None = None,
        force: bool = False,
        on_stage_state: Callable[[str, str, int], None] | None = None,
        line_count_cache: ScriptLineCountCache | None = None,
    ) -> tuple[list[StageScriptInfo], list[tuple[StageScriptInfo, str]]]:
        """Download checked remote stages not yet present on disk (or all remote stages when force=True).

        If on_stage_state is provided, emits per-stage lifecycle transitions:
          - ("queued", 0)      right before workers start
          - ("downloading", 0) right when a worker begins fetching that stage
          - ("downloaded", N)  on completion with exact parsed StoryLine count N
          - ("failed", 0)      on network/IO error
          - ("cancelled", 0)   if stop_event halted before fetching that stage
        """
        to_fetch = [
            st for st in stages
            if st.remote_story_txt and (force or not st.path.is_file() or st.path.stat().st_size == 0)
        ]
        ready_map: dict[str, StageScriptInfo] = {
            st.stage_id: st for st in stages if st not in to_fetch
        }
        failures: list[tuple[StageScriptInfo, str]] = []
        total = len(to_fetch)
        if total == 0:
            # Ensure local line counts are warm even when all checked scripts are already on disk
            if line_count_cache is not None:
                for st in stages:
                    line_count_cache.get_count(st)
                line_count_cache.flush()
            return list(stages), failures

        # Mark all pending remote stages as "queued" (待下载) immediately!
        if on_stage_state is not None:
            for st in to_fetch:
                on_stage_state(st.stage_id, "queued", 0)

        done = 0
        lock = threading.Lock()

        def _count_lines(info: StageScriptInfo) -> int:
            if line_count_cache is not None:
                return line_count_cache.get_count(info)
            try:
                return len(load_stage_lines(info))
            except Exception:
                return 0

        def _fetch_one(st: StageScriptInfo) -> tuple[StageScriptInfo, Path | None, int, str]:
            if stop_event is not None and stop_event.is_set():
                if on_stage_state is not None:
                    on_stage_state(st.stage_id, "cancelled", 0)
                return st, None, 0, "已取消"
            if on_stage_state is not None:
                on_stage_state(st.stage_id, "downloading", 0)
            try:
                p, _ = self.download_story_txt(st.remote_story_txt, dest_root, force=force)
                updated = StageScriptInfo(
                    chapter_id=st.chapter_id,
                    stage_id=st.stage_id,
                    path=p,
                    fmt="txt",
                    display_name=st.display_name,
                    remote_story_txt=st.remote_story_txt,
                )
                line_cnt = _count_lines(updated)
                if on_stage_state is not None:
                    on_stage_state(st.stage_id, "downloaded", line_cnt)
                return st, p, line_cnt, ""
            except Exception as exc:
                if on_stage_state is not None:
                    on_stage_state(st.stage_id, "failed", 0)
                return st, None, 0, str(exc)

        with ThreadPoolExecutor(max_workers=max(1, min(concurrency, 6))) as pool:
            futs = [pool.submit(_fetch_one, st) for st in to_fetch]
            for fut in as_completed(futs):
                st, local_p, line_cnt, err = fut.result()
                with lock:
                    done += 1
                    cur_done = done
                label = st.display_name or st.stage_id
                if local_p is not None:
                    ready_map[st.stage_id] = StageScriptInfo(
                        chapter_id=st.chapter_id,
                        stage_id=st.stage_id,
                        path=local_p,
                        fmt="txt",
                        display_name=st.display_name,
                        remote_story_txt=st.remote_story_txt,
                    )
                    msg = f"[剧本下载 {cur_done}/{total}] ✓ {label}（共 {line_cnt} 句）"
                else:
                    if err != "已取消":
                        failures.append((st, err))
                    msg = f"[剧本下载 {cur_done}/{total}] ✗ {label}: {err}"
                if on_progress is not None:
                    on_progress(cur_done, total, msg)

        if line_count_cache is not None:
            line_count_cache.flush()

        # Preserve original user selection order for ready stages
        ordered_ready = [ready_map[st.stage_id] for st in stages if st.stage_id in ready_map]
        return ordered_ready, failures
