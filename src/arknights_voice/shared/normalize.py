"""Text cleaning, nickname substitution, punctuation normalization, and hashing."""
from __future__ import annotations

import hashlib
import re
import unicodedata


_RICH_TAG_RE = re.compile(r"</?(?:color|i|b|size|ruby|rt)(?:=[^>]*)?>", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_ELLIPSIS_RE = re.compile(r"(?:…|\.{2,}|。{2,})+")
_DASH_RE = re.compile(r"(?:—{2,}|-{2,}|─{2,})")
_QUESTION_MARK_RUN_RE = re.compile(r"^[?？]{2,}$")
_EXPR_DASH_SUFFIX_RE = re.compile(r"-\d+$")
_CANON_CHAR_SPRITE_RE = re.compile(
    r"^(?:avg_char|char|avgnew|avg)_([0-9]+_[a-z0-9]+)(?:_.*)?$",
    re.IGNORECASE,
)
_CANON_NPC_SPRITE_RE = re.compile(
    r"^(?:avgnew_npc|avg_npc|npc)_(\d+)(?:_.*)?$",
    re.IGNORECASE,
)
_CROWD_TRAIL_TAG_RE = re.compile(r"[\s_\-]*(?:[A-Za-z]|[0-9]+|[甲乙丙丁戊己庚辛])$")

# Generic unnamed / crowd role suffixes whose distinct sprite_ids represent different people
_GENERIC_CROWD_SUFFIXES: tuple[str, ...] = (
    "士兵", "干员", "成员", "路人", "市民", "民众", "群众", "村民", "居民", "难民",
    "平民", "工人", "矿工", "贵族", "官员", "卫兵", "警卫", "护卫", "侍卫", "警官",
    "军官", "佣兵", "雇佣兵", "杀手", "感染者", "骑士", "术师", "术士", "战士", "学生",
    "记者", "医生", "护士", "研究员", "学者", "信使", "随从", "游客", "乘客", "店主",
    "老板", "侍者", "服务员", "传令兵", "侦察兵", "传教士", "修女", "神父", "女性", "男性",
    "女子", "男子", "少女", "少年", "老人", "老妇", "老头", "老伯", "大叔", "阿姨",
    "孩子", "小孩", "男孩", "女孩", "声音", "众人", "黑影", "神秘人", "来客", "贵客",
    "暴徒", "劫匪", "强盗", "囚犯", "犯人", "看守", "狱警", "线人", "特工", "探员",
    "教徒", "信徒", "船员", "水手", "商贩", "商人",
)

# Map common full-width / variant punctuation to canonical forms for cache matching
_PUNCT_MAP = str.maketrans({
    "，": ",",
    "．": ".",
    "！": "!",
    "？": "?",
    "：": ":",
    "；": ";",
    "“": '"',
    "”": '"',
    "「": '"',
    "」": '"',
    "『": '"',
    "』": '"',
    "‘": "'",
    "’": "'",
    "（": "(",
    "）": ")",
    "【": "[",
    "】": "]",
    "～": "~",
})


def strip_avg_rich_text(text: str) -> str:
    """Strip Arknights AVG inline tags (<color=...>, <i>, etc.) and escaped newlines."""
    if not text:
        return ""
    cleaned = text.replace("\\n", " ").replace("\r\n", " ").replace("\n", " ")
    cleaned = _RICH_TAG_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def replace_nickname_to_placeholder(text: str, doctor_nickname: str) -> str:
    """Replace player's in-game Doctor nickname with canonical {@nickname} placeholder."""
    if not text:
        return ""
    nick = (doctor_nickname or "").strip()
    if not nick:
        return text
    return text.replace(nick, "{@nickname}")


def render_text_for_tts(text: str, doctor_nickname: str = "") -> str:
    """Prepare clean dialogue text for TTS synthesis (replace {@nickname} cleanly)."""
    cleaned = strip_avg_rich_text(text)
    nick = (doctor_nickname or "").strip() or "博士"
    cleaned = cleaned.replace("{@nickname}", nick)
    # Remove bracketed stage directions if empty or stray quotes spacing
    return cleaned.strip()


def normalize_speaker(speaker: str | None) -> str:
    """Normalize speaker name; empty/None becomes empty string (narration)."""
    if not speaker:
        return ""
    s = strip_avg_rich_text(speaker).strip()
    if not s:
        return ""
    s = unicodedata.normalize("NFKC", s)
    if _QUESTION_MARK_RUN_RE.match(s):
        return "???"
    return s


def normalize_text(text: str, doctor_nickname: str = "") -> str:
    """Normalize dialogue text for deterministic SQLite lookup and fuzzy matching.

    Rules (Spec §5.3):
    1. Strip AVG rich text tags and leading/trailing whitespace.
    2. Bidirectional {@nickname} replacement when doctor_nickname is configured.
    3. Unify full-width/half-width punctuation and ellipsis length variations.
    """
    if not text:
        return ""
    s = strip_avg_rich_text(text)
    s = replace_nickname_to_placeholder(s, doctor_nickname)
    # Protect {@nickname} while normalizing full-width forms
    s = _ELLIPSIS_RE.sub("…", s)
    s = _DASH_RE.sub("—", s)
    s = s.translate(_PUNCT_MAP)
    s = _WHITESPACE_RE.sub("", s)
    return s.strip()


def compute_content_hash(
    text: str,
    base_voice_id: str,
    pitch_offset: float = 0.0,
    speed_ratio: float = 1.0,
    ref_audio_path: str = "",
) -> str:
    """Compute MD5 content hash for hotfix auto-invalidation (Spec §8.2 & §8.3)."""
    payload = f"{text}|{base_voice_id}|{pitch_offset:.4f}|{speed_ratio:.4f}"
    if ref_audio_path:
        payload += f"|{ref_audio_path}"
    return hashlib.md5(payload.encode("utf-8")).hexdigest()


def canonicalize_sprite_id(sprite_id: str | None) -> str:
    """Collapse pose/expression/costume variants of the same character sprite into a stable base ID.

    Examples:
    - 'avg_char_002_amiya', 'char_002_amiya_1', 'char_002_amiya_summer_1' -> 'char_002_amiya'
    - 'avg_003_kalts_1', 'char_003_kalts_5' -> 'char_003_kalts'
    - 'char_130_doberm_ex_2' -> 'char_130_doberm'
    - 'avg_npc_017_2', 'avg_npc_017_6' -> 'avg_npc_017'
    - 'avg_npc_064_weapon_3' -> 'avg_npc_064'
    - 'avg_npc_101' / 'avg_npc_202' stay distinct ('avg_npc_101' / 'avg_npc_202')
    """
    s = (sprite_id or "").strip()
    if not s or s.lower() == "char_empty":
        return ""
    s = s.split("#", 1)[0].split("$", 1)[0].strip()
    s = _EXPR_DASH_SUFFIX_RE.sub("", s)
    if not s:
        return ""
    low = s.lower()
    m_char = _CANON_CHAR_SPRITE_RE.match(low)
    if m_char:
        return f"char_{m_char.group(1)}"
    m_npc = _CANON_NPC_SPRITE_RE.match(low)
    if m_npc:
        return f"avg_npc_{m_npc.group(1)}"
    return low


def is_generic_crowd_name(display_name: str | None) -> bool:
    """Return True if display_name is a generic/unnamed crowd role (e.g. '维多利亚士兵', '医疗干员', '女性')."""
    s = (display_name or "").strip()
    if not s:
        return True
    base = _CROWD_TRAIL_TAG_RE.sub("", s).strip()
    for cand in (s, base):
        if cand and cand.endswith(_GENERIC_CROWD_SUFFIXES):
            return True
    return False
