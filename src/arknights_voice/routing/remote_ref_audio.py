"""User-configured custom remote reference audio fetcher (strictly toolchain-neutral).

Compliance & copyright boundaries (Spec §11.1 & §13):
- Contains ZERO hardcoded third-party or official voice repository URLs.
- Only operates when the user explicitly configures `custom_ref_audio_source_url`.
- Supports generic open source layouts:
  1. Direct URL template containing `{char_id}`, `{stem}`, or `{name}`
     (e.g. `https://my-host.example/voices/{char_id}/sample.wav`).
  2. Generic JSON manifest / index URL (ending with `.json`, or `<base>/index.json` / `<base>/voice_data.json`).
  3. User-supplied GitHub repository / tree URL
     (e.g. `https://github.com/<owner>/<repo>` or `https://github.com/<owner>/<repo>/tree/<branch>/<subdir>`),
     listing only the single requested character folder via standard GitHub Contents API and fetching
     only the minimal 1~3 clips (~12~20s) needed for reference cloning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
from pathlib import Path
import re
import time
from typing import Any
from urllib.parse import quote, urljoin, urlparse

import httpx
import soundfile as sf

from arknights_voice.routing.local_voice_scanner import (
    AUDIO_EXTS,
    resolve_character_archive_slug,
    resolve_character_char_id,
)
from arknights_voice.routing.prts_metadata import PrtsMetadataStore, extract_char_id_stem
from arknights_voice.shared.audio_lock import SNDFILE_LOCK
from arknights_voice.shared.logging_setup import get_logger

logger = get_logger("remote_ref_audio")

_SUPPORTED_REMOTE_EXTS = AUDIO_EXTS | {".m4a"}
_GITHUB_REPO_RE = re.compile(
    r"^https?://github\.com/(?P<owner>[^/]+)/(?P<repo>[^/?#]+?)(?:\.git)?(?:/tree/(?P<branch>[^/]+)(?:/(?P<subdir>.*))?)?/?$",
    re.IGNORECASE,
)
_PROXY_GITHUB_RAW_RE = re.compile(
    r"^(?P<proxy>https?://[^/]+)/https?://raw\.githubusercontent\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/(?P<branch>[^/]+)(?:/(?P<subdir>.*))?/?$",
    re.IGNORECASE,
)
_RAW_GITHUB_RE = re.compile(
    r"^https?://raw\.githubusercontent\.com/(?P<owner>[^/]+)/(?P<repo>[^/]+)/(?P<branch>[^/]+)(?:/(?P<subdir>.*))?/?$",
    re.IGNORECASE,
)
_MAX_SINGLE_CLIP_BYTES = 18 * 1024 * 1024


class RemoteRefAudioError(RuntimeError):
    """Raised when fetching from a user-configured reference audio source fails."""


@dataclass(slots=True)
class RemoteRefFetchResult:
    display_name: str
    char_id: str
    archived_paths: list[Path] = field(default_factory=list)
    ref_text: str = ""
    total_duration_s: float = 0.0
    source_summary: str = ""


def _probe_bytes_audio_meta(raw_bytes: bytes, suffix: str) -> tuple[float, int]:
    """Verify bytes decode as real audio and return (duration_s, sample_rate); (0.0, 0) on non-audio."""
    if not raw_bytes:
        return 0.0, 0
    head = raw_bytes.lstrip()[:64].lower()
    if head.startswith((b"<!doctype", b"<html", b"<head", b"<body", b"{", b"[")):
        return 0.0, 0
    try:
        with SNDFILE_LOCK:
            info = sf.info(io.BytesIO(raw_bytes))
        return float(info.duration or 0.0), int(info.samplerate or 0)
    except Exception:
        # .m4a (MP4 ftyp box) cannot always be probed via libsndfile directly, still verify ISO BMFF header
        if suffix.lower() == ".m4a" and len(raw_bytes) >= 4096 and b"ftyp" in raw_bytes[:32]:
            return 12.0, 44100
        return 0.0, 0


def _probe_bytes_duration_s(raw_bytes: bytes, suffix: str) -> float:
    dur, _sr = _probe_bytes_audio_meta(raw_bytes, suffix)
    return dur


def _is_story_review_json(obj: Any) -> bool:
    """Detect if a JSON object is actually ArknightsGameData story_review_table.json (wrong feature URL)."""
    if not isinstance(obj, dict) or not obj:
        return False
    checked = 0
    for val in obj.values():
        if isinstance(val, dict):
            if "infoUnlockDatas" in val and "entryType" in val:
                return True
            checked += 1
            if checked >= 8:
                break
    return False


def _extract_any_sample_url_from_manifest(manifest: Any, base_url: str) -> list[str]:
    """Fallback when probing a custom JSON manifest that does not include Amiya."""
    if not isinstance(manifest, dict):
        return []
    containers: list[dict[str, Any]] = [manifest]
    for k in ("characters", "operators", "voices", "data", "entries"):
        sub = manifest.get(k)
        if isinstance(sub, dict):
            containers.append(sub)
    for box in containers:
        for k in list(box.keys())[:10]:
            urls, _ = _extract_urls_from_manifest({k: box[k]}, base_url=base_url, candidate_keys=[str(k)])
            if urls:
                return urls
    return []


def _sanitize_filename(name: str, fallback_ext: str = ".wav") -> str:
    base = Path(urlparse(name).path).name or name
    base = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", base).strip(" .")
    if not base:
        return f"sample{fallback_ext}"
    if Path(base).suffix.lower() not in _SUPPORTED_REMOTE_EXTS:
        return f"{base}{fallback_ext}"
    return base


def _apply_proxy_prefix(url: str, proxy_prefix: str) -> str:
    p = (proxy_prefix or "").strip().rstrip("/")
    if not p or not url.startswith(("https://raw.githubusercontent.com/", "https://github.com/")):
        return url
    # Only wrap if proxy looks like a bare proxy host (e.g. https://hk.gh-proxy.com)
    parsed = urlparse(p)
    if parsed.scheme in ("http", "https") and parsed.netloc and parsed.path in ("", "/"):
        return f"{p}/{url}"
    return url


def _parse_github_source(source_url: str) -> tuple[str, str, str, str, str] | None:
    """Return (owner, repo, branch, subdir, raw_proxy_prefix) if source_url points to a GitHub repo/raw URL."""
    u = source_url.strip().rstrip("/")
    m = _GITHUB_REPO_RE.match(u)
    if m:
        return (
            m.group("owner"),
            m.group("repo"),
            (m.group("branch") or "").strip(),
            (m.group("subdir") or "").strip("/"),
            "",
        )
    m_prx = _PROXY_GITHUB_RAW_RE.match(u)
    if m_prx:
        return (
            m_prx.group("owner"),
            m_prx.group("repo"),
            (m_prx.group("branch") or "").strip(),
            (m_prx.group("subdir") or "").strip("/"),
            m_prx.group("proxy").rstrip("/"),
        )
    m_raw = _RAW_GITHUB_RE.match(u)
    if m_raw:
        return (
            m_raw.group("owner"),
            m_raw.group("repo"),
            (m_raw.group("branch") or "").strip(),
            (m_raw.group("subdir") or "").strip("/"),
            "",
        )
    return None


def _extract_urls_from_manifest(
    manifest: Any,
    base_url: str,
    candidate_keys: list[str],
) -> tuple[list[str], str]:
    """Extract (list_of_audio_urls, optional_ref_text) from a generic JSON index manifest."""
    if not isinstance(manifest, dict):
        return [], ""

    # Support either top-level mapping or nested under common container keys
    containers: list[dict[str, Any]] = [manifest]
    for k in ("characters", "operators", "voices", "data", "entries"):
        sub = manifest.get(k)
        if isinstance(sub, dict):
            containers.append(sub)

    matched_val: Any = None
    for box in containers:
        lower_map = {str(k).lower(): v for k, v in box.items()}
        for key in candidate_keys:
            if not key:
                continue
            if key in box:
                matched_val = box[key]
                break
            low = key.lower()
            if low in lower_map:
                matched_val = lower_map[low]
                break
        if matched_val is not None:
            break

    if matched_val is None:
        return [], ""

    urls: list[str] = []
    ref_text = ""

    def _add_url(raw_u: Any) -> None:
        if isinstance(raw_u, str) and raw_u.strip():
            u = raw_u.strip()
            if not u.startswith(("http://", "https://")):
                u = urljoin(base_url, u)
            if u not in urls:
                urls.append(u)

    if isinstance(matched_val, str):
        _add_url(matched_val)
    elif isinstance(matched_val, list):
        for item in matched_val:
            if isinstance(item, str):
                _add_url(item)
            elif isinstance(item, dict):
                _add_url(item.get("url") or item.get("audio") or item.get("path") or item.get("file"))
                if not ref_text and isinstance(item.get("text"), str):
                    ref_text = item["text"].strip()
    elif isinstance(matched_val, dict):
        if isinstance(matched_val.get("text"), str):
            ref_text = matched_val["text"].strip()
        elif isinstance(matched_val.get("ref_text"), str):
            ref_text = matched_val["ref_text"].strip()
        for k in ("url", "audio", "file", "cn", "voice_cn"):
            val = matched_val.get(k)
            if isinstance(val, str):
                _add_url(val)
            elif isinstance(val, list):
                for sub in val:
                    if isinstance(sub, str):
                        _add_url(sub)
                    elif isinstance(sub, dict):
                        _add_url(sub.get("url") or sub.get("audio") or sub.get("path"))
        for k in ("files", "urls", "clips", "samples"):
            arr = matched_val.get(k)
            if isinstance(arr, list):
                for item in arr:
                    if isinstance(item, str):
                        _add_url(item)
                    elif isinstance(item, dict):
                        _add_url(item.get("url") or item.get("audio") or item.get("path") or item.get("file"))
                        if not ref_text and isinstance(item.get("text"), str):
                            ref_text = item["text"].strip()

    return urls, ref_text


class RemoteRefAudioFetcher:
    """On-demand reference audio downloader for user-configured custom HTTP / JSON / GitHub sources."""

    def __init__(
        self,
        source_url: str,
        proxy_mirror: str = "",
        timeout_s: float = 20.0,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.source_url = (source_url or "").strip()
        self.proxy_mirror = (proxy_mirror or "").strip()
        self._owns_client = http_client is None
        self._client = http_client or httpx.Client(
            timeout=httpx.Timeout(timeout_s, connect=8.0),
            follow_redirects=True,
            headers={"User-Agent": "PRTS-Voice-Companion/0.1 (user-configured reference audio client)"},
        )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _download_bytes(self, url: str) -> bytes:
        resp = self._client.get(url)
        if resp.status_code != 200:
            raise RemoteRefAudioError(f"HTTP {resp.status_code}: {url}")
        raw = resp.content
        if len(raw) > _MAX_SINGLE_CLIP_BYTES:
            raise RemoteRefAudioError(f"音频文件超过大小限制 ({len(raw)} bytes): {url}")
        return raw

    def _save_validated_clips(
        self,
        urls: list[str],
        archive_root: Path,
        display_name: str,
        sprite_id: str,
        prts_metadata: PrtsMetadataStore | None,
        target_min_duration_s: float = 11.5,
        max_clips: int = 3,
        ref_text: str = "",
        source_summary: str = "",
    ) -> RemoteRefFetchResult:
        char_id = resolve_character_char_id(display_name, sprite_id=sprite_id, prts_metadata=prts_metadata)
        slug = resolve_character_archive_slug(display_name, sprite_id=sprite_id, prts_metadata=prts_metadata)
        char_dir = Path(archive_root) / slug
        char_dir.mkdir(parents=True, exist_ok=True)

        archived: list[Path] = []
        total_dur = 0.0
        last_err = ""

        for idx, url in enumerate(urls):
            if len(archived) >= max_clips and total_dur >= target_min_duration_s:
                break
            if len(archived) >= max(max_clips, 5):
                break
            try:
                raw = self._download_bytes(url)
            except Exception as exc:
                last_err = str(exc)
                continue

            fname = _sanitize_filename(url, fallback_ext=".wav")
            ext = Path(fname).suffix.lower()
            dur = _probe_bytes_duration_s(raw, ext)
            if dur <= 0.4:
                last_err = f"下载内容不是有效音频: {fname}"
                continue

            dst = char_dir / fname
            if dst.exists() and dst.stat().st_size != len(raw):
                dst = char_dir / f"{dst.stem}_{idx + 1}{dst.suffix}"
            dst.write_bytes(raw)
            archived.append(dst.resolve())
            total_dur += dur + (0.25 if len(archived) > 1 else 0.0)
            if total_dur >= target_min_duration_s and len(archived) >= 1:
                break

        if not archived:
            raise RemoteRefAudioError(
                f"未能从自定义源获取到「{display_name}」的有效音频"
                + (f"（原因：{last_err}）" if last_err else "")
            )

        if ref_text and archived:
            side_txt = archived[0].with_suffix(".txt")
            if not side_txt.exists():
                try:
                    side_txt.write_text(ref_text, encoding="utf-8")
                except OSError:
                    pass

        return RemoteRefFetchResult(
            display_name=display_name,
            char_id=char_id,
            archived_paths=archived,
            ref_text=ref_text,
            total_duration_s=round(total_dur, 2),
            source_summary=source_summary,
        )

    def _fetch_from_github_repo(
        self,
        owner: str,
        repo: str,
        branch: str,
        subdir: str,
        raw_proxy: str,
        display_name: str,
        char_id: str,
        sprite_id: str,
        archive_root: Path,
        prts_metadata: PrtsMetadataStore | None,
        target_min_duration_s: float,
    ) -> RemoteRefFetchResult:
        proxy = raw_proxy or self.proxy_mirror
        candidate_dirs: list[str] = []
        base_sub = subdir.strip("/")
        for token in [char_id, display_name]:
            if not token:
                continue
            for rel in (
                token,
                f"voice_cn/{token}",
                f"cn/{token}",
                f"voices/{token}",
            ):
                full_p = f"{base_sub}/{rel}".strip("/") if base_sub else rel
                if full_p not in candidate_dirs:
                    candidate_dirs.append(full_p)

        audio_urls: list[str] = []
        found_dir = ""
        for rel_dir in candidate_dirs:
            api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{quote(rel_dir, safe='/')}"
            params = {"ref": branch} if branch else {}
            try:
                resp = self._client.get(api_url, params=params)
            except Exception:
                continue
            if resp.status_code != 200:
                continue
            try:
                items = resp.json()
            except Exception:
                continue
            if not isinstance(items, list):
                continue

            # Prefer Chinese voice clips and standard .wav/.ogg/.mp3 files
            candidates: list[tuple[int, str]] = []
            for entry in items:
                if not isinstance(entry, dict) or entry.get("type") != "file":
                    continue
                name = str(entry.get("name") or "")
                dl = str(entry.get("download_url") or "").strip()
                if not dl or Path(name).suffix.lower() not in _SUPPORTED_REMOTE_EXTS:
                    continue
                low = name.lower()
                # Prefer mid-length talk lines over ultra-short battle grunts
                prio = 10
                if any(tok in low for tok in ("cn_001", "cn_002", "cn_003", "cn_004", "交谈", "talk")):
                    prio = 1
                elif low.endswith(".wav"):
                    prio = 4
                elif low.endswith((".ogg", ".flac", ".mp3")):
                    prio = 6
                candidates.append((prio, _apply_proxy_prefix(dl, proxy)))

            if candidates:
                candidates.sort(key=lambda x: (x[0], x[1]))
                audio_urls = [u for _, u in candidates[:6]]
                found_dir = rel_dir
                break

        if not audio_urls:
            # Fallback: check if repo root/subdir has an index.json / voice_data.json manifest
            ref_branch = branch or "main"
            for manifest_name in ("index.json", "voice_data.json"):
                rel_m = f"{base_sub}/{manifest_name}".strip("/") if base_sub else manifest_name
                m_url = _apply_proxy_prefix(
                    f"https://raw.githubusercontent.com/{owner}/{repo}/{ref_branch}/{rel_m}",
                    proxy,
                )
                try:
                    m_resp = self._client.get(m_url)
                    if m_resp.status_code == 200:
                        manifest_obj = m_resp.json()
                        stem = extract_char_id_stem(char_id or sprite_id)
                        urls, rtxt = _extract_urls_from_manifest(
                            manifest_obj,
                            base_url=m_url,
                            candidate_keys=[char_id, stem, display_name],
                        )
                        if urls:
                            proxied = [_apply_proxy_prefix(u, proxy) for u in urls]
                            return self._save_validated_clips(
                                urls=proxied,
                                archive_root=archive_root,
                                display_name=display_name,
                                sprite_id=sprite_id,
                                prts_metadata=prts_metadata,
                                target_min_duration_s=target_min_duration_s,
                                ref_text=rtxt,
                                source_summary=f"GitHub 清单 ({owner}/{repo}/{rel_m})",
                            )
                except Exception:
                    continue

            raise RemoteRefAudioError(
                f"在 GitHub 仓库 {owner}/{repo} 中未找到「{display_name}」({char_id or '无charId'}) 的语音目录或清单。"
            )

        return self._save_validated_clips(
            urls=audio_urls,
            archive_root=archive_root,
            display_name=display_name,
            sprite_id=sprite_id,
            prts_metadata=prts_metadata,
            target_min_duration_s=target_min_duration_s,
            source_summary=f"GitHub 目录 ({owner}/{repo}/{found_dir})",
        )

    def fetch_for_character(
        self,
        display_name: str,
        archive_root: Path | str,
        sprite_id: str = "",
        prts_metadata: PrtsMetadataStore | None = None,
        target_min_duration_s: float = 11.5,
    ) -> RemoteRefFetchResult:
        """Fetch reference audio for ONE character from the user-configured custom source URL."""
        src = self.source_url
        if not src:
            raise RemoteRefAudioError("尚未配置「自定义远程参考音频源 URL」，请先前往「引擎与环境设置」填写。")

        parsed = urlparse(src)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            raise RemoteRefAudioError(f"自定义音频源地址格式无效（需以 http:// 或 https:// 开头）：{src}")

        char_id = resolve_character_char_id(display_name, sprite_id=sprite_id, prts_metadata=prts_metadata)
        stem = extract_char_id_stem(char_id or sprite_id)
        archive_path = Path(archive_root)

        # Mode 1: Direct URL template with {char_id}, {stem}, or {name}
        if any(tok in src for tok in ("{char_id}", "{stem}", "{name}")):
            if "{char_id}" in src and not char_id:
                raise RemoteRefAudioError(
                    f"无法解析「{display_name}」的干员 charId（请先点击「同步 PRTS 性别与立绘索引」）。"
                )
            resolved_url = (
                src.replace("{char_id}", quote(char_id, safe=""))
                .replace("{stem}", quote(stem, safe=""))
                .replace("{name}", quote(display_name, safe=""))
            )
            return self._save_validated_clips(
                urls=[resolved_url],
                archive_root=archive_path,
                display_name=display_name,
                sprite_id=sprite_id,
                prts_metadata=prts_metadata,
                target_min_duration_s=target_min_duration_s,
                source_summary="自定义 URL 模板",
            )

        # Mode 2: Explicit JSON manifest URL
        if parsed.path.lower().endswith(".json"):
            resp = self._client.get(src)
            if resp.status_code != 200:
                raise RemoteRefAudioError(f"拉取自定义音频清单失败 (HTTP {resp.status_code}): {src}")
            try:
                manifest = resp.json()
            except Exception as exc:
                raise RemoteRefAudioError(f"自定义音频清单 JSON 解析失败：{exc}") from exc
            urls, ref_text = _extract_urls_from_manifest(
                manifest,
                base_url=src,
                candidate_keys=[char_id, stem, display_name],
            )
            if not urls:
                raise RemoteRefAudioError(
                    f"自定义音频清单中未收录「{display_name}」({char_id or '无charId'})。"
                )
            return self._save_validated_clips(
                urls=urls,
                archive_root=archive_path,
                display_name=display_name,
                sprite_id=sprite_id,
                prts_metadata=prts_metadata,
                target_min_duration_s=target_min_duration_s,
                ref_text=ref_text,
                source_summary="自定义 JSON 清单",
            )

        # Mode 3: User-supplied GitHub repo / tree / raw URL
        gh = _parse_github_source(src)
        if gh is not None:
            owner, repo, branch, subdir, raw_proxy = gh
            return self._fetch_from_github_repo(
                owner=owner,
                repo=repo,
                branch=branch,
                subdir=subdir,
                raw_proxy=raw_proxy,
                display_name=display_name,
                char_id=char_id,
                sprite_id=sprite_id,
                archive_root=archive_path,
                prts_metadata=prts_metadata,
                target_min_duration_s=target_min_duration_s,
            )

        # Mode 4: Generic HTTP directory base -> try index.json / voice_data.json then standard filenames
        base = src.rstrip("/") + "/"
        for m_name in ("index.json", "voice_data.json"):
            m_url = urljoin(base, m_name)
            try:
                resp = self._client.get(m_url)
                if resp.status_code == 200:
                    urls, ref_text = _extract_urls_from_manifest(
                        resp.json(),
                        base_url=m_url,
                        candidate_keys=[char_id, stem, display_name],
                    )
                    if urls:
                        return self._save_validated_clips(
                            urls=urls,
                            archive_root=archive_path,
                            display_name=display_name,
                            sprite_id=sprite_id,
                            prts_metadata=prts_metadata,
                            target_min_duration_s=target_min_duration_s,
                            ref_text=ref_text,
                            source_summary=f"自定义 HTTP 清单 ({m_name})",
                        )
            except Exception:
                continue

        probe_urls: list[str] = []
        for token in [char_id, quote(display_name, safe="")]:
            if not token:
                continue
            for rel in (
                f"{token}.wav",
                f"{token}.ogg",
                f"{token}.mp3",
                f"{token}/CN_001.wav",
                f"{token}/CN_002.wav",
                f"{token}/CN_003.wav",
            ):
                u = urljoin(base, rel)
                if u not in probe_urls:
                    probe_urls.append(u)

        return self._save_validated_clips(
            urls=probe_urls,
            archive_root=archive_path,
            display_name=display_name,
            sprite_id=sprite_id,
            prts_metadata=prts_metadata,
            target_min_duration_s=target_min_duration_s,
            source_summary="自定义 HTTP 目录",
        )

    def _probe_first_valid_audio(self, urls: list[str]) -> tuple[float, int, str] | None:
        """Download and verify in RAM (zero disk writes) that at least one candidate URL returns real audio."""
        last_reason = ""
        for url in urls[:4]:
            try:
                raw = self._download_bytes(url)
            except Exception as exc:
                last_reason = str(exc)
                continue
            fname = _sanitize_filename(url, fallback_ext=".wav")
            ext = Path(fname).suffix.lower()
            dur, sr = _probe_bytes_audio_meta(raw, ext)
            if dur > 0.4:
                return dur, sr, fname
            head = raw.lstrip()[:32].lower()
            if head.startswith((b"<!doctype", b"<html")):
                last_reason = "返回的是 HTML 网页而非音频文件"
            elif head.startswith((b"{", b"[")):
                last_reason = "返回的是 JSON 文本而非音频文件"
            else:
                last_reason = f"返回内容无法解码为有效音频 ({fname})"
        if last_reason:
            raise RemoteRefAudioError(last_reason)
        return None

    def test_source_connection(
        self,
        prts_metadata: PrtsMetadataStore | None = None,
        probe_display_name: str = "阿米娅",
        probe_char_id: str = "char_002_amiya",
    ) -> tuple[bool, str]:
        """Functionally verify in RAM (zero disk writes) that `source_url` serves valid decodable reference audio."""
        src = self.source_url
        if not src:
            return False, "连接失败：尚未填写自定义远程音频源 URL"
        parsed = urlparse(src)
        if (
            any(ch.isspace() for ch in src)
            or parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or ("." not in parsed.netloc and parsed.hostname not in ("localhost",))
        ):
            return False, "连接失败：链接格式无效（需以 http:// 或 https:// 开头并包含有效域名）"

        char_id = resolve_character_char_id(probe_display_name, sprite_id=probe_char_id, prts_metadata=prts_metadata) or probe_char_id
        stem = extract_char_id_stem(char_id) or "002_amiya"
        t0 = time.perf_counter()

        try:
            # Mode 1: Direct URL template ({char_id} / {stem} / {name})
            if any(tok in src for tok in ("{char_id}", "{stem}", "{name}")):
                resolved_url = (
                    src.replace("{char_id}", quote(char_id, safe=""))
                    .replace("{stem}", quote(stem, safe=""))
                    .replace("{name}", quote(probe_display_name, safe=""))
                )
                hit = self._probe_first_valid_audio([resolved_url])
                if hit is None:
                    return False, "校验失败：模板 URL 未返回有效音频"
                dur, sr, _ = hit
                ms = int(round((time.perf_counter() - t0) * 1000.0))
                return True, f"校验通过（URL 模板 · 探针 {probe_display_name} 音频 {dur:.1f}s / {sr}Hz · {ms}ms）"

            # Mode 2: Explicit JSON manifest URL
            if parsed.path.lower().endswith(".json"):
                resp = self._client.get(src)
                if resp.status_code != 200:
                    return False, f"校验失败 (HTTP {resp.status_code})：无法读取该 JSON 清单"
                head = (resp.content or b"").lstrip()[:48].lower()
                if head.startswith((b"<!doctype", b"<html")):
                    return False, "校验失败：网站可访问，但返回的是 HTML 网页而非 JSON 音频清单"
                try:
                    manifest = resp.json()
                except Exception as exc:
                    return False, f"校验失败：返回内容不是有效 JSON ({exc})"
                if _is_story_review_json(manifest):
                    return (
                        False,
                        "校验失败：该地址返回的是「明日方舟剧情目录 JSON」，而非音频清单；请填到「自定义剧情镜像源」",
                    )
                urls, _ = _extract_urls_from_manifest(
                    manifest,
                    base_url=src,
                    candidate_keys=[char_id, stem, probe_display_name],
                )
                if not urls:
                    urls = _extract_any_sample_url_from_manifest(manifest, base_url=src)
                if not urls:
                    return False, "校验失败：该 JSON 可访问，但未识别到可用音频链接，不适用于远程音频源"
                hit = self._probe_first_valid_audio(urls)
                if hit is None:
                    return False, "校验失败：JSON 清单内的音频链接无法解码为有效音频"
                dur, sr, _ = hit
                ms = int(round((time.perf_counter() - t0) * 1000.0))
                return True, f"校验通过（JSON 音频清单 · 探针音频 {dur:.1f}s / {sr}Hz · {ms}ms）"

            # Mode 3: User-supplied GitHub repo / tree / raw URL
            gh = _parse_github_source(src)
            if gh is not None:
                owner, repo, branch, subdir, raw_proxy = gh
                proxy = raw_proxy or self.proxy_mirror
                base_sub = subdir.strip("/")
                candidate_dirs: list[str] = []
                for token in (char_id, probe_display_name):
                    for rel in (token, f"voice_cn/{token}", f"cn/{token}", f"voices/{token}"):
                        full_p = f"{base_sub}/{rel}".strip("/") if base_sub else rel
                        if full_p not in candidate_dirs:
                            candidate_dirs.append(full_p)
                found_urls: list[str] = []
                for rel_dir in candidate_dirs:
                    api_url = f"https://api.github.com/repos/{owner}/{repo}/contents/{quote(rel_dir, safe='/')}"
                    params = {"ref": branch} if branch else {}
                    try:
                        resp = self._client.get(api_url, params=params)
                    except Exception:
                        continue
                    if resp.status_code != 200:
                        continue
                    items = resp.json() if isinstance(resp.json(), list) else []
                    for entry in items:
                        if not isinstance(entry, dict) or entry.get("type") != "file":
                            continue
                        nm = str(entry.get("name") or "")
                        dl = str(entry.get("download_url") or "").strip()
                        if dl and Path(nm).suffix.lower() in _SUPPORTED_REMOTE_EXTS:
                            found_urls.append(_apply_proxy_prefix(dl, proxy))
                            if len(found_urls) >= 2:
                                break
                    if found_urls:
                        break
                if not found_urls:
                    ref_branch = branch or "main"
                    for m_name in ("index.json", "voice_data.json"):
                        rel_m = f"{base_sub}/{m_name}".strip("/") if base_sub else m_name
                        m_url = _apply_proxy_prefix(
                            f"https://raw.githubusercontent.com/{owner}/{repo}/{ref_branch}/{rel_m}",
                            proxy,
                        )
                        try:
                            mr = self._client.get(m_url)
                            if mr.status_code == 200:
                                m_obj = mr.json()
                                if _is_story_review_json(m_obj):
                                    continue
                                urls, _ = _extract_urls_from_manifest(
                                    m_obj,
                                    base_url=m_url,
                                    candidate_keys=[char_id, stem, probe_display_name],
                                )
                                if not urls:
                                    urls = _extract_any_sample_url_from_manifest(m_obj, base_url=m_url)
                                if urls:
                                    found_urls = [_apply_proxy_prefix(u, proxy) for u in urls[:2]]
                                    break
                        except Exception:
                            continue
                if not found_urls:
                    return (
                        False,
                        f"校验失败：未在 GitHub 仓库 {owner}/{repo} 找到干员音频目录或音频清单（请确认分支路径或使用含 {{char_id}} 的直链模板）",
                    )
                hit = self._probe_first_valid_audio(found_urls)
                if hit is None:
                    return False, f"校验失败：GitHub 仓库 {owner}/{repo} 中的文件不是有效可解码音频"
                dur, sr, _ = hit
                ms = int(round((time.perf_counter() - t0) * 1000.0))
                return True, f"校验通过（GitHub 音频源 {owner}/{repo} · 探针音频 {dur:.1f}s / {sr}Hz · {ms}ms）"

            # Mode 4: Generic HTTP directory base
            base = src.rstrip("/") + "/"
            for m_name in ("index.json", "voice_data.json"):
                m_url = urljoin(base, m_name)
                try:
                    resp = self._client.get(m_url)
                    if resp.status_code == 200:
                        m_obj = resp.json()
                        if _is_story_review_json(m_obj):
                            return False, "校验失败：该站点返回的是剧情 JSON，不适用于远程音频源"
                        urls, _ = _extract_urls_from_manifest(
                            m_obj,
                            base_url=m_url,
                            candidate_keys=[char_id, stem, probe_display_name],
                        )
                        if not urls:
                            urls = _extract_any_sample_url_from_manifest(m_obj, base_url=m_url)
                        if urls:
                            hit = self._probe_first_valid_audio(urls)
                            if hit is not None:
                                dur, sr, _ = hit
                                ms = int(round((time.perf_counter() - t0) * 1000.0))
                                return True, f"校验通过（HTTP 清单 {m_name} · 探针音频 {dur:.1f}s / {sr}Hz · {ms}ms）"
                except Exception:
                    continue

            probe_urls = [
                urljoin(base, f"{char_id}.ogg"),
                urljoin(base, f"{char_id}.wav"),
                urljoin(base, f"{char_id}.mp3"),
                urljoin(base, f"{char_id}/CN_001.wav"),
            ]
            hit = self._probe_first_valid_audio(probe_urls)
            if hit is None:
                return False, "校验失败：该网站可访问，但未找到有效的音频文件或音频清单，不适用于远程音频源"
            dur, sr, _ = hit
            ms = int(round((time.perf_counter() - t0) * 1000.0))
            return True, f"校验通过（HTTP 音频目录 · 探针音频 {dur:.1f}s / {sr}Hz · {ms}ms）"
        except RemoteRefAudioError as exc:
            return False, f"校验失败：网站可能可访问，但功能校验未通过（{exc}）"
        except Exception as exc:
            return False, f"连接失败：无法访问该音频源 ({exc})"
