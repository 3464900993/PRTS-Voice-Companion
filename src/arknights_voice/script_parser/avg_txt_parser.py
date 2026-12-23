"""Regex state-machine parser for native ArknightsGameData AVG .txt scripts."""
from __future__ import annotations

from pathlib import Path
import re

from arknights_voice.shared.models import StoryLine
from arknights_voice.shared.normalize import normalize_speaker, strip_avg_rich_text


_CMD_RE = re.compile(r"^\s*\[(?P<cmd>[A-Za-z_][A-Za-z0-9_]*)\s*(?:\((?P<args>.*)\))?\s*\](?P<rest>.*)$")
_BARE_ASSIGN_CMD_RE = re.compile(r"^\s*\[[A-Za-z_][A-Za-z0-9_]*\s*=\s*[^\]]*\]\s*$")
_NAME_LINE_RE = re.compile(r'^\s*\[name\s*=\s*"(?P<name>[^"]*)"\s*\](?P<text>.*)$', re.IGNORECASE)
_KV_RE = re.compile(r'([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(?:"([^"]*)"|\'([^\']*)\'|([^,\s)]+))')


def _parse_kv(args_str: str) -> dict[str, str]:
    if not args_str:
        return {}
    out: dict[str, str] = {}
    for m in _KV_RE.finditer(args_str):
        key = m.group(1).lower()
        val = m.group(2) if m.group(2) is not None else (m.group(3) if m.group(3) is not None else m.group(4))
        out[key] = val or ""
    return out


def _clean_sprite_name(raw_sprite: str) -> str:
    """Strip variant suffixes like '#1' or '$1' to keep stable base sprite_id if needed."""
    s = (raw_sprite or "").strip()
    if not s or s.lower() == "char_empty":
        return ""
    # Preserve base sprite asset name before '#' expression suffix (e.g. avg_char_002_amiya#2 -> avg_char_002_amiya)
    return s.split("#", 1)[0].split("$", 1)[0].strip()


def parse_avg_txt(
    content: str,
    stage_id: str,
    chapter_id: str = "",
) -> list[StoryLine]:
    """Parse native Arknights AVG .txt script into standardized StoryLine list.

    Rules (Spec §7.1):
    - [Decision] options are skipped (not voiced).
    - [Subtitle] and [Sticker] are ingested as narration (speaker="", is_narration=True).
    - [Character] / [charslot] directives track currently focused sprite_id.
    - Rich text tags (<color=...>, <i>, etc.) are stripped; {@nickname} is preserved.
    """
    lines: list[StoryLine] = []
    line_index = 0

    # Active character slots tracking
    # Legacy [Character(name=..., name2=..., focus=1|2)]
    char_slots: dict[str, str] = {}
    focused_sprite: str = ""

    # Buffer for [multiline(name="...")] segments
    multiline_speaker: str | None = None
    multiline_sprite: str = ""
    multiline_parts: list[str] = []

    def emit(speaker_raw: str, text_raw: str, sprite_id: str, is_narration: bool) -> None:
        nonlocal line_index
        cleaned = strip_avg_rich_text(text_raw)
        if not cleaned:
            return
        speaker = "" if is_narration else normalize_speaker(speaker_raw)
        sid = "" if is_narration else sprite_id
        line_uuid = f"{stage_id}__{line_index:05d}"
        lines.append(
            StoryLine(
                line_uuid=line_uuid,
                stage_id=stage_id,
                chapter_id=chapter_id,
                line_index=line_index,
                speaker=speaker,
                sprite_id=sid,
                text=cleaned,
                is_narration=is_narration or (speaker == ""),
                raw_text=text_raw.strip(),
            )
        )
        line_index += 1

    def flush_multiline() -> None:
        nonlocal multiline_speaker, multiline_sprite, multiline_parts
        if multiline_speaker is not None and multiline_parts:
            combined = "".join(multiline_parts)
            emit(multiline_speaker, combined, multiline_sprite, is_narration=(multiline_speaker == ""))
        multiline_speaker = None
        multiline_sprite = ""
        multiline_parts = []

    for raw_line in content.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith("//"):
            continue

        # 1. Standard dialogue line: [name="阿米娅"]台词文本
        m_name = _NAME_LINE_RE.match(stripped)
        if m_name:
            flush_multiline()
            speaker_raw = m_name.group("name")
            text_raw = m_name.group("text").strip()
            emit(speaker_raw, text_raw, focused_sprite, is_narration=False)
            continue

        # 1.5 Bare assignment directive without parentheses (e.g. [delay=0.5], [delay=1])
        if _BARE_ASSIGN_CMD_RE.match(stripped):
            flush_multiline()
            continue

        # 2. Directive line: [Cmd(k=v, ...)]optional_rest
        m_cmd = _CMD_RE.match(stripped)
        if m_cmd:
            cmd = m_cmd.group("cmd").lower()
            args = _parse_kv(m_cmd.group("args") or "")
            rest = (m_cmd.group("rest") or "").strip()

            if cmd == "decision":
                # Spec: player [Decision] options are skipped
                flush_multiline()
                continue

            if cmd in ("subtitle", "sticker"):
                flush_multiline()
                txt = args.get("text", "").strip()
                if txt:
                    emit("", txt, "", is_narration=True)
                continue

            if cmd == "multiline":
                sp = args.get("name", "")
                if multiline_speaker is not None and sp != multiline_speaker:
                    flush_multiline()
                if multiline_speaker is None:
                    multiline_speaker = sp
                    multiline_sprite = focused_sprite
                if rest:
                    multiline_parts.append(rest)
                if args.get("end", "").lower() == "true":
                    flush_multiline()
                continue

            if cmd == "character":
                flush_multiline()
                if not args:
                    char_slots.clear()
                    focused_sprite = ""
                else:
                    n1 = _clean_sprite_name(args.get("name", ""))
                    n2 = _clean_sprite_name(args.get("name2", ""))
                    char_slots.clear()
                    if n1:
                        char_slots["1"] = n1
                    if n2:
                        char_slots["2"] = n2
                    focus = args.get("focus", "")
                    if focus == "2" and n2:
                        focused_sprite = n2
                    elif focus == "1" and n1:
                        focused_sprite = n1
                    elif focus == "-1":
                        focused_sprite = ""
                    else:
                        focused_sprite = n1 or n2
                continue

            if cmd == "charslot":
                flush_multiline()
                if not args:
                    char_slots.clear()
                    focused_sprite = ""
                else:
                    slot = args.get("slot", "m").lower()
                    name = _clean_sprite_name(args.get("name", ""))
                    if "name" in args:
                        if name:
                            char_slots[slot] = name
                        else:
                            char_slots.pop(slot, None)
                    focus = args.get("focus", "").lower()
                    if focus == "none" or focus == "all":
                        focused_sprite = "" if focus == "none" else char_slots.get(slot, focused_sprite)
                    elif focus in char_slots:
                        focused_sprite = char_slots[focus]
                    elif name:
                        focused_sprite = name
                continue

            if cmd == "dialog":
                flush_multiline()
                continue

            # All other directives ([PlayMusic], [Image], [Blocker], [Predicate], etc.)
            continue

        # 3. Plain text line -> narration (Spec §7.1)
        flush_multiline()
        emit("", stripped, "", is_narration=True)

    flush_multiline()
    return lines


def parse_avg_txt_file(path: Path | str, stage_id: str | None = None, chapter_id: str = "") -> list[StoryLine]:
    p = Path(path)
    content = p.read_text(encoding="utf-8-sig")
    return parse_avg_txt(content, stage_id=stage_id or p.stem, chapter_id=chapter_id)
