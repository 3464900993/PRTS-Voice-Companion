"""Tests for gender routing accuracy: crowd suffix fix, lore dictionary, and real L3 InternVL2.5-1B VLM."""
from __future__ import annotations

import os
from pathlib import Path
import pytest

from arknights_voice.routing.router import VoiceRouter
from arknights_voice.routing.vlm_stub import InternVlSubprocessAnalyzer, crop_highlighted_speaker_portrait
from arknights_voice.routing.voice_assigner import has_crowd_suffix
from arknights_voice.shared.config import DEFAULT_WORKBENCH, AppConfig
from arknights_voice.shared.models import SceneKind
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.vision.capture import extract_content_16_9, imread_unicode


MEDIA_PC = Path(os.environ.get("PRTS_TEST_MEDIA_ROOT", str(DEFAULT_WORKBENCH.parent / "实机剧情截图"))) / "pc版"
WORKBENCH = DEFAULT_WORKBENCH
VLM_DIR = AppConfig().vlm_dir


def test_crowd_suffix_no_false_positive_on_proper_names() -> None:
    assert has_crowd_suffix("戈尔丁") is False
    assert has_crowd_suffix("马丁") is False
    assert has_crowd_suffix("W") is False
    assert has_crowd_suffix("Logos") is False
    assert has_crowd_suffix("整合运动成员A") is True
    assert has_crowd_suffix("维多利亚士兵2") is True
    assert has_crowd_suffix("市民丁") is True


def test_known_characters_gender_routing(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "g.db")
    repo = VoiceRegistryRepository(db)
    router = VoiceRouter(repo)

    goldin = router.route("戈尔丁", sprite_id="")
    leto = router.route("莱托中校", sprite_id="")
    heidi = router.route("海蒂", sprite_id="")
    manfred = router.route("曼弗雷德", sprite_id="")

    assert goldin.voice_params.base_voice_id.startswith("zf_")
    assert "+" not in goldin.voice_params.base_voice_id  # not treated as crowd grunt
    assert leto.voice_params.base_voice_id.startswith("zm_")
    assert heidi.voice_params.base_voice_id.startswith("zf_")
    assert manfred.voice_params.base_voice_id.startswith("zm_")
    db.close()


def test_real_l3_vlm_unknown_character_gender_routing(tmp_path: Path) -> None:
    """Verify completely unlisted character names get accurate gender from real InternVL2.5-1B portrait scan."""
    if not VLM_DIR.is_dir() or not (MEDIA_PC / "Screenshot_20261210134327.png").is_file():
        pytest.skip("Local InternVL2.5-1B model or PC screenshots not present")
    db = DatabaseManager(tmp_path / "vlm.db")
    repo = VoiceRegistryRepository(db)
    vlm = InternVlSubprocessAnalyzer(workbench_dir=WORKBENCH, model_dir=VLM_DIR, device_mode="auto")
    assert vlm.enabled is True
    router = VoiceRouter(repo, vlm_analyzer=vlm)

    # 1. Unknown name (NOT in any dictionary!) + female-highlighted screenshot (134327.png) -> MUST get zf_* female voice!
    img_female, _ = extract_content_16_9(imread_unicode(MEDIA_PC / "Screenshot_20261210134327.png"))
    _, slot_f, _ = crop_highlighted_speaker_portrait(img_female)
    assert slot_f == "right"
    d_f = router.route("某未知新角色", sprite_id="", scene_kind=SceneKind.NORMAL_DIALOG, frame_bgr=img_female)
    assert d_f.voice_params.base_voice_id.startswith("zf_"), f"Expected female voice, got {d_f.voice_params}"

    # 2. Unknown name (NOT in any dictionary!) + male-highlighted screenshot (134415.png) -> MUST get zm_* male voice!
    img_male, _ = extract_content_16_9(imread_unicode(MEDIA_PC / "Screenshot_20261210134415.png"))
    _, slot_m, _ = crop_highlighted_speaker_portrait(img_male)
    assert slot_m == "left"
    d_m = router.route("另一未知新角色", sprite_id="", scene_kind=SceneKind.NORMAL_DIALOG, frame_bgr=img_male)
    assert d_m.voice_params.base_voice_id.startswith("zm_"), f"Expected male voice, got {d_m.voice_params}"
    db.close()
