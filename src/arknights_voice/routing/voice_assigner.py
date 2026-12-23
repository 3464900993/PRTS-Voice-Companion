"""Deterministic voice allocation, gender/emotion extraction, and crowd anti-collision."""
from __future__ import annotations

import hashlib
from pathlib import Path
import re

from arknights_voice.routing.operator_presets import (
    KNOWN_CHARACTER_GENDER,
    OPERATOR_ALIASES,
    OPERATOR_PRESETS,
    discover_voices,
)
from arknights_voice.shared.models import VoiceParams


_FEMALE_KEYWORDS = (
    "女", "少女", "老妇", "婆婆", "太太", "女士", "小姐", "修女", "夫人",
    "母亲", "妈妈", "姐姐", "妹妹", "公主", "女皇", "女仆", "护士", "阿姨", "姑娘",
)
_MALE_KEYWORDS = (
    "男", "少年", "老头", "老人", "老伯", "大叔", "先生", "老爷", "绅士",
    "父亲", "爸爸", "哥哥", "弟弟", "士兵", "佣兵", "卫兵", "警官", "军官",
    "中校", "上校", "少校", "将军", "队长", "团长", "教官", "大汉", "壮汉", "骑士", "警卫",
)

_ANXIOUS_KEYWORDS = ("惊慌", "焦急", "慌张", "愤怒", "暴怒", "激昂", "急促", "恐慌", "紧张", "颤抖")
_CALM_KEYWORDS = ("平静", "冷静", "虚弱", "疲惫", "低落", "悲伤", "沉重", "缓慢", "冷漠", "年迈", "沉稳")

# Crowd differentiators:
# - ASCII suffix (A/B/C) or digit (1/2/3) appended after a Chinese role word (e.g. 整合运动成员A, 士兵1)
# - Heavenly stems (甲乙丙丁...) ONLY when preceded by a generic NPC role noun (never proper names like 戈尔丁/马丁!)
_ASCII_CROWD_SUFFIX_RE = re.compile(r"[\u4e00-\u9fff\s_\-](?:[A-Z]|[0-9]+)$")
_STEM_CROWD_SUFFIX_RE = re.compile(
    r"(?:士兵|成员|干员|市民|贵族|卫兵|警卫|雇佣兵|佣兵|村民|工人|路人|感染者|骑士|警官|特工|"
    r"研究员|学者|信使|术师|术士|战士|学生|记者|医生|护士|护卫|侍卫|随从|军官|民众|游客|难民)[甲乙丙丁戊己庚辛]$"
)


def detect_gender_from_name(display_name: str, sprite_id: str = "") -> str:
    """Infer 'female', 'male', or 'unknown' from known dictionary, display name, and sprite_id hints."""
    name = (display_name or "").strip()
    canonical = OPERATOR_ALIASES.get(name, name)
    if canonical in KNOWN_CHARACTER_GENDER:
        return KNOWN_CHARACTER_GENDER[canonical]
    if name in KNOWN_CHARACTER_GENDER:
        return KNOWN_CHARACTER_GENDER[name]
    if canonical in OPERATOR_PRESETS:
        vid = OPERATOR_PRESETS[canonical].base_voice_id
        if vid.startswith("zf_"):
            return "female"
        if vid.startswith("zm_"):
            return "male"
    for kw in _FEMALE_KEYWORDS:
        if kw in name:
            return "female"
    for kw in _MALE_KEYWORDS:
        if kw in name:
            return "male"
    sid = (sprite_id or "").lower()
    if "_f_" in sid or "female" in sid or "girl" in sid or "woman" in sid:
        return "female"
    if "_m_" in sid or "male" in sid or "boy" in sid or "man" in sid or "soldier" in sid:
        return "male"
    return "unknown"


def extract_emotion_and_speed_delta(display_name: str) -> tuple[str, float]:
    """Extract emotion tag and speed adjustment from NPC prefix adjectives (Spec §4.2)."""
    name = display_name or ""
    for kw in _ANXIOUS_KEYWORDS:
        if kw in name:
            return "anxious", 0.08
    for kw in _CALM_KEYWORDS:
        if kw in name:
            return "calm", -0.06
    return "neutral", 0.0


def has_crowd_suffix(display_name: str) -> bool:
    """Return True if display_name ends with a crowd differentiator (A/B/C, 1/2/3, or role+甲/乙/丙/丁)."""
    s = (display_name or "").strip()
    return bool(_ASCII_CROWD_SUFFIX_RE.search(s) or _STEM_CROWD_SUFFIX_RE.search(s))


class VoiceAssigner:
    """Allocates deterministic L1 Kokoro voices with Voice Blending and native speed shift."""

    SPEED_MIN = 0.92
    SPEED_MAX = 1.12

    def __init__(self, voices_dir: Path | str | None = None) -> None:
        self.female_voices, self.male_voices = discover_voices(voices_dir)
        preset_ids = {p.base_voice_id for p in OPERATOR_PRESETS.values()}
        # Prefer non-preset voices for background NPCs so main operators stay distinctive
        self.npc_female_pool = [v for v in self.female_voices if v not in preset_ids] or self.female_voices
        self.npc_male_pool = [v for v in self.male_voices if v not in preset_ids] or self.male_voices

    def allocate_voice(
        self,
        display_name: str,
        sprite_id: str = "",
        gender_hint: str | None = None,
    ) -> tuple[VoiceParams, str]:
        """Deterministically allocate (VoiceParams, emotion_tag) for a non-preset NPC.

        Uses SHA-256(display_name + sprite_id) gender-bucketed modulo + Voice Blending
        for crowd suffixes and native speed micro-offset clamped to [0.92, 1.12].
        No DSP pitch shift in L1 (pitch_offset stays 0.0).
        """
        gender = gender_hint or detect_gender_from_name(display_name, sprite_id)
        digest = hashlib.sha256(f"{display_name}|{sprite_id}".encode("utf-8")).digest()
        h1 = int.from_bytes(digest[0:4], "big")
        h2 = int.from_bytes(digest[4:8], "big")
        h3 = int.from_bytes(digest[8:12], "big")

        if gender == "female":
            pool = self.npc_female_pool
        elif gender == "male":
            pool = self.npc_male_pool
        else:
            # Deterministic bucket selection when gender is unknown
            pool = self.npc_female_pool if (h1 % 2 == 0) else self.npc_male_pool

        primary = pool[h1 % len(pool)]
        is_crowd = has_crowd_suffix(display_name)

        if is_crowd and len(pool) >= 2:
            # Blend two voices from the same gender pool for distinct crowd speakers (A/B/C)
            sec_idx = (h1 + 1 + (h2 % (len(pool) - 1))) % len(pool)
            secondary = pool[sec_idx]
            base_voice_id = f"{primary}:0.70+{secondary}:0.30"
        else:
            base_voice_id = primary

        # Deterministic speed offset in [-0.05, +0.05] plus emotion adjective adjustment
        micro_speed = ((h3 % 11) - 5) * 0.01  # -0.05 .. +0.05
        emotion_tag, emo_delta = extract_emotion_and_speed_delta(display_name)
        speed_ratio = round(
            max(self.SPEED_MIN, min(self.SPEED_MAX, 1.0 + micro_speed + emo_delta)),
            3,
        )

        return (
            VoiceParams(base_voice_id=base_voice_id, pitch_offset=0.0, speed_ratio=speed_ratio),
            emotion_tag,
        )
