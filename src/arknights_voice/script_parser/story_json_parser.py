"""Parser for ArknightsStoryJson (ASTR-Script) and simplified JSON story files."""
from __future__ import annotations

import json
from pathlib import Path

from arknights_voice.script_parser.avg_txt_parser import _clean_sprite_name
from arknights_voice.shared.models import StoryLine
from arknights_voice.shared.normalize import normalize_speaker, strip_avg_rich_text


def parse_story_json(
    data: dict | list,
    stage_id: str,
    chapter_id: str = "",
) -> list[StoryLine]:
    """Parse ArknightsStoryJson (ASTR-Script output) or simplified list JSON into StoryLines."""
    lines: list[StoryLine] = []
    line_index = 0

    def emit(speaker_raw: str, text_raw: str, sprite_id: str, is_narration: bool, explicit_uuid: str = "") -> None:
        nonlocal line_index
        cleaned = strip_avg_rich_text(text_raw)
        if not cleaned:
            return
        speaker = "" if is_narration else normalize_speaker(speaker_raw)
        sid = "" if is_narration else _clean_sprite_name(sprite_id)
        lu = explicit_uuid or f"{stage_id}__{line_index:05d}"
        lines.append(
            StoryLine(
                line_uuid=lu,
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

    # Case 1: Simplified list format [{"speaker": "...", "text": "...", "sprite_id": "..."}]
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            sp = str(item.get("speaker", item.get("name", "")) or "")
            txt = str(item.get("text", item.get("content", "")) or "")
            sid = str(item.get("sprite_id", "") or "")
            is_narr = bool(item.get("is_narration", sp == ""))
            emit(sp, txt, sid, is_narration=is_narr, explicit_uuid=str(item.get("line_uuid", "") or ""))
        return lines

    # Case 2: ArknightsStoryJson (ASTR-Script) format: {"storyList": [...]}
    story_list = data.get("storyList") or data.get("lines") or []
    char_slots: dict[str, str] = {}
    focused_sprite = ""
    multiline_speaker: str | None = None
    multiline_sprite = ""
    multiline_parts: list[str] = []

    def flush_multiline() -> None:
        nonlocal multiline_speaker, multiline_sprite, multiline_parts
        if multiline_speaker is not None and multiline_parts:
            emit(
                multiline_speaker,
                "".join(multiline_parts),
                multiline_sprite,
                is_narration=(multiline_speaker == ""),
            )
        multiline_speaker = None
        multiline_sprite = ""
        multiline_parts = []

    for item in story_list:
        if not isinstance(item, dict):
            continue
        prop = str(item.get("prop", "")).lower()
        attrs = item.get("attributes") or {}
        if not isinstance(attrs, dict):
            attrs = {}
        attrs_l = {str(k).lower(): str(v) for k, v in attrs.items() if v is not None}

        if prop == "decision":
            flush_multiline()
            continue

        if prop in ("subtitle", "sticker"):
            flush_multiline()
            txt = attrs_l.get("text", "") or str(item.get("content", "") or "")
            emit("", txt, "", is_narration=True)
            continue

        if prop == "character":
            flush_multiline()
            if not attrs_l:
                char_slots.clear()
                focused_sprite = ""
            else:
                n1 = _clean_sprite_name(attrs_l.get("name", ""))
                n2 = _clean_sprite_name(attrs_l.get("name2", ""))
                char_slots.clear()
                if n1:
                    char_slots["1"] = n1
                if n2:
                    char_slots["2"] = n2
                focus = attrs_l.get("focus", "")
                if focus == "2" and n2:
                    focused_sprite = n2
                elif focus == "1" and n1:
                    focused_sprite = n1
                elif focus == "-1":
                    focused_sprite = ""
                else:
                    focused_sprite = n1 or n2
            continue

        if prop == "charslot":
            flush_multiline()
            if not attrs_l:
                char_slots.clear()
                focused_sprite = ""
            else:
                slot = attrs_l.get("slot", "m").lower()
                name = _clean_sprite_name(attrs_l.get("name", ""))
                if "name" in attrs_l:
                    if name:
                        char_slots[slot] = name
                    else:
                        char_slots.pop(slot, None)
                focus = attrs_l.get("focus", "").lower()
                if focus == "none":
                    focused_sprite = ""
                elif focus in char_slots:
                    focused_sprite = char_slots[focus]
                elif name:
                    focused_sprite = name
            continue

        if prop == "name":
            flush_multiline()
            sp = attrs_l.get("name", "")
            txt = attrs_l.get("content", "") or str(item.get("content", "") or "")
            emit(sp, txt, focused_sprite, is_narration=False)
            continue

        if prop == "multiline":
            sp = attrs_l.get("name", "")
            txt = attrs_l.get("content", "") or str(item.get("content", "") or "")
            if multiline_speaker is not None and sp != multiline_speaker:
                flush_multiline()
            if multiline_speaker is None:
                multiline_speaker = sp
                multiline_sprite = focused_sprite
            if txt:
                multiline_parts.append(txt)
            if attrs_l.get("end", "").lower() == "true":
                flush_multiline()
            continue

        if prop in ("narration", "text", ""):
            flush_multiline()
            txt = attrs_l.get("content", "") or str(item.get("content", "") or "")
            if txt:
                emit("", txt, "", is_narration=True)
            continue

    flush_multiline()
    return lines


def parse_story_json_file(path: Path | str, stage_id: str | None = None, chapter_id: str = "") -> list[StoryLine]:
    p = Path(path)
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    resolved_stage = stage_id or (data.get("storyCode") if isinstance(data, dict) else None) or p.stem
    return parse_story_json(data, stage_id=str(resolved_stage), chapter_id=chapter_id)
