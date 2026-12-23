"""Phase 1 unit tests: normalization, DPAPI config, SQLite WAL, parsers, and 4-tier routing."""
from __future__ import annotations

import concurrent.futures
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from arknights_voice.routing.router import VoiceRouter
from arknights_voice.script_parser.avg_txt_parser import parse_avg_txt
from arknights_voice.script_parser.story_json_parser import parse_story_json
from arknights_voice.shared.config import AppConfig, mask_api_key
from arknights_voice.shared.models import CacheStatus, SceneKind, VoiceParams
from arknights_voice.shared.normalize import (
    compute_content_hash,
    normalize_speaker,
    normalize_text,
    render_text_for_tts,
    strip_avg_rich_text,
)
from arknights_voice.storage.cache_store import CacheStore, read_ogg_watermark
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository


def _make_dummy_ogg() -> bytes:
    buf = io.BytesIO()
    audio = np.zeros(2400, dtype=np.float32)
    sf.write(buf, audio, 24000, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def test_normalize_and_nickname() -> None:
    raw = '<color=#ff0000>博士{@nickname}</color>，<i>早上好</i>……\n'
    assert strip_avg_rich_text(raw) == "博士{@nickname}，早上好……"
    assert normalize_text("博士小明，早上好...", doctor_nickname="小明") == normalize_text(
        "博士{@nickname}, 早上好……", doctor_nickname="小明"
    )
    assert render_text_for_tts("欢迎回来，{@nickname}。", doctor_nickname="罗德") == "欢迎回来，罗德。"
    assert render_text_for_tts("欢迎回来，{@nickname}。", doctor_nickname="") == "欢迎回来，博士。"
    assert normalize_speaker("？？？") == "???"
    assert normalize_speaker("   ") == ""


def test_dpapi_config_roundtrip(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(doctor_nickname="测试博士")
    cfg.set_api_key("sk-test-secret-key-3a9F")
    cfg.save(cfg_path)

    raw_text = cfg_path.read_text(encoding="utf-8")
    assert "sk-test-secret-key-3a9F" not in raw_text
    loaded = AppConfig.load(cfg_path)
    assert loaded.get_api_key() == "sk-test-secret-key-3a9F"
    assert mask_api_key(loaded.get_api_key()) == "sk-......3a9F"


def test_avg_txt_parser_rules() -> None:
    sample = """
    // Comment line
    [Subtitle(text="那是很久以前的事了。", x=300, y=370)]
    [Character(name="avg_npc_012#2", name2="avg_char_002_amiya", focus=2)]
    [name="阿米娅"]<color=#ffffff>{@nickname}</color>，请做好准备！
    [Decision(options="立刻出发;再等一下", values="1;2")]
    [Predicate(references="1;2")]
    [charslot(slot="l", name="avg_npc_042", focus="l")]
    [multiline(name="惊慌的士兵A")]敌袭！
    [multiline(name="惊慌的士兵A", end=true)]他们从东门攻进来了！
    [Sticker(id="st1", text="警报声响彻走廊。")]
    一阵沉默笼罩了指挥室。
    """
    lines = parse_avg_txt(sample, stage_id="main_00_01", chapter_id="main_00")
    assert len(lines) == 5
    # [Subtitle] -> narration
    assert lines[0].is_narration and lines[0].speaker == "" and lines[0].text == "那是很久以前的事了。"
    # [name] with focus=2 -> avg_char_002_amiya, rich tags stripped, {@nickname} preserved
    assert lines[1].speaker == "阿米娅" and lines[1].sprite_id == "avg_char_002_amiya"
    assert lines[1].text == "{@nickname}，请做好准备！"
    # [Decision] skipped!
    # [multiline] merged with charslot sprite_id
    assert lines[2].speaker == "惊慌的士兵A" and lines[2].sprite_id == "avg_npc_042"
    assert lines[2].text == "敌袭！他们从东门攻进来了！"
    # [Sticker] -> narration
    assert lines[3].is_narration and lines[3].text == "警报声响彻走廊。"
    # Plain text -> narration
    assert lines[4].is_narration and lines[4].text == "一阵沉默笼罩了指挥室。"


def test_story_json_parser_rules() -> None:
    data = {
        "storyCode": "0-1",
        "storyList": [
            {"id": 1, "prop": "Subtitle", "attributes": {"text": "切尔诺伯格。"}},
            {"id": 2, "prop": "Character", "attributes": {"name": "avg_char_003_kalts", "focus": "1"}},
            {"id": 3, "prop": "name", "attributes": {"name": "凯尔希", "content": "欢迎醒来，{@nickname}。"}},
            {"id": 4, "prop": "Decision", "attributes": {"options": "你是谁？"}},
            {"id": 5, "prop": "Sticker", "attributes": {"text": "监测仪发出微弱鸣响。"}},
        ],
    }
    lines = parse_story_json(data, stage_id="0-1", chapter_id="main_00")
    assert len(lines) == 3
    assert lines[0].is_narration and lines[0].text == "切尔诺伯格。"
    assert lines[1].speaker == "凯尔希" and lines[1].sprite_id == "avg_char_003_kalts"
    assert lines[2].is_narration and lines[2].text == "监测仪发出微弱鸣响。"


def test_sqlite_registry_empty_string_unique_and_upgrade(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    repo = VoiceRegistryRepository(db)
    router = VoiceRouter(repo)

    # 1. Log capture without sprite_id -> stored with sprite_id="" and source="log_fallback"
    d1 = router.route("维多利亚士兵", sprite_id="", scene_kind=SceneKind.LOG_SCREEN)
    assert d1.speaker_meta.sprite_id == ""
    assert d1.source == "log_fallback"

    # Calling again with None/"" hits UNIQUE(display_name, "") cleanly without duplicating
    d1_again = router.route("维多利亚士兵", sprite_id="", scene_kind=SceneKind.LOG_SCREEN)
    assert d1_again.voice_params.base_voice_id == d1.voice_params.base_voice_id
    assert len(repo.list_all()) == 1

    # 2. Later script provides real sprite_id -> upgrades log_fallback in-place preserving original voice!
    d2 = router.route("维多利亚士兵", sprite_id="avg_npc_101", scene_kind=SceneKind.NORMAL_DIALOG)
    assert d2.speaker_meta.sprite_id == "avg_npc_101"
    assert d2.source == "script_exact"
    assert d2.voice_params.base_voice_id == d1.voice_params.base_voice_id
    assert len(repo.list_all()) == 1

    # 3. A SECOND distinct sprite_id with the same name gets a NEW row!
    d3 = router.route("维多利亚士兵", sprite_id="avg_npc_202", scene_kind=SceneKind.NORMAL_DIALOG)
    assert d3.speaker_meta.sprite_id == "avg_npc_202"
    assert len(repo.list_all()) == 2

    # 4. User lock overrides automatic routing and survives JSON export/import
    repo.set_user_lock("阿米娅", "avg_char_002_amiya", "zf_099", speed_ratio=1.05)
    locked = router.route("阿米娅", sprite_id="avg_char_002_amiya")
    assert locked.voice_params.base_voice_id == "zf_099"
    assert locked.source == "user_locked"

    exported = repo.export_json(tmp_path / "Voice_Registry.json")
    assert exported.exists()
    raw = json.loads(exported.read_text(encoding="utf-8"))
    assert len(raw["entries"]) == 3
    db.close()


def test_crowd_anti_collision_and_emotion_speed(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "crowd.db")
    repo = VoiceRegistryRepository(db)
    router = VoiceRouter(repo)

    a = router.route("整合运动成员A", sprite_id="avg_npc_001")
    b = router.route("整合运动成员B", sprite_id="avg_npc_001")
    assert "+" in a.voice_params.base_voice_id  # Voice blending enabled for crowd suffixes
    assert a.voice_params.base_voice_id != b.voice_params.base_voice_id
    assert 0.92 <= a.voice_params.speed_ratio <= 1.12
    assert 0.92 <= b.voice_params.speed_ratio <= 1.12

    anxious = router.route("惊慌的男游客", sprite_id="avg_npc_050")
    calm = router.route("平静的男游客", sprite_id="avg_npc_050")
    assert anxious.speaker_meta.emotion_tag == "anxious"
    assert calm.speaker_meta.emotion_tag == "calm"
    assert anxious.voice_params.speed_ratio > calm.voice_params.speed_ratio

    # Narration & mystery L4
    narr = router.route("", sprite_id="")
    mys = router.route("???", sprite_id="")
    assert narr.tier == "L4" and mys.tier == "L4"
    assert narr.voice_params.base_voice_id != mys.voice_params.base_voice_id
    db.close()


def test_concurrent_wal_and_ogg_watermark(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "wal.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    ogg_bytes = _make_dummy_ogg()

    # Concurrent voice registration across 8 threads must not corrupt SQLite WAL
    def _worker(idx: int) -> None:
        repo.resolve_or_register(
            display_name=f"路人{idx % 10}",
            sprite_id=f"avg_npc_{idx:03d}",
            allocator=lambda: VoiceParams("zf_001", 0.0, 1.0),
        )
        h = compute_content_hash(f"台词{idx}", "zf_001", 0.0, 1.0)
        store.save_synthesized_audio(
            line_uuid=f"st_01__{idx:05d}",
            stage_id="st_01",
            chapter_id="ch_01",
            line_index=idx,
            speaker_norm=f"路人{idx % 10}",
            text_norm=f"台词{idx}",
            content_hash=h,
            audio_bytes=ogg_bytes,
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_worker, i) for i in range(40)]
        for f in futs:
            f.result()

    assert len(store.get_stage_lines("st_01")) == 40
    rec = store.get_by_uuid("st_01__00000")
    assert rec is not None and rec.status == CacheStatus.DONE
    wm = read_ogg_watermark(store.resolve_audio_path(rec.audio_path))
    assert wm.get("copyright") == "AI Generated"
    assert "离线 AI 合成语音" in wm.get("comment", "")

    bak = db.backup()
    assert bak.is_file()
    db.close()


def test_sprite_pose_canonicalization_and_operator_deduplication(tmp_path: Path) -> None:
    from arknights_voice.routing.prts_metadata import extract_char_id_stem
    from arknights_voice.shared.normalize import canonicalize_sprite_id, is_generic_crowd_name

    # 1. Sprite canonicalization collapses pose/costume/prefix variants while keeping distinct NPCs separate
    assert extract_char_id_stem("avg_char_002_amiya") == "002_amiya"
    assert canonicalize_sprite_id("avg_char_002_amiya") == "char_002_amiya"
    assert canonicalize_sprite_id("char_002_amiya_1#2") == "char_002_amiya"
    assert canonicalize_sprite_id("char_002_amiya_11") == "char_002_amiya"
    assert canonicalize_sprite_id("char_002_amiya_summer_1") == "char_002_amiya"
    assert canonicalize_sprite_id("char_130_doberm_ex_3") == "char_130_doberm"
    assert canonicalize_sprite_id("avg_npc_017_2") == "avg_npc_017"
    assert canonicalize_sprite_id("avg_npc_064_weapon_4") == "avg_npc_064"
    assert canonicalize_sprite_id("avg_npc_101") != canonicalize_sprite_id("avg_npc_202")

    assert is_generic_crowd_name("维多利亚士兵") is True
    assert is_generic_crowd_name("整合运动成员A") is True
    assert is_generic_crowd_name("医疗干员") is True
    assert is_generic_crowd_name("女性") is True
    assert is_generic_crowd_name("阿米娅") is False
    assert is_generic_crowd_name("耀骑士临光") is False
    assert is_generic_crowd_name("莱托中校") is False

    # 2. Routing an operator or named character across poses/costumes/off-screen sprites never creates duplicates
    db = DatabaseManager(tmp_path / "dedup_route.db")
    repo = VoiceRegistryRepository(db)
    router = VoiceRouter(repo)
    try:
        for sid in (
            "avg_char_002_amiya",
            "char_002_amiya_1",
            "char_002_amiya_2",
            "char_002_amiya_summer_1",
            "avg_1037_amiya3_1",
            "char_016_medic",  # off-screen focus bleed
            "",
        ):
            dec = router.route("阿米娅", sprite_id=sid)
            assert dec.voice_params.base_voice_id == "zf_001"
        amiya_rows = [e for e in repo.list_all() if e.display_name == "阿米娅"]
        assert len(amiya_rows) == 1
        assert amiya_rows[0].sprite_id == "char_002_amiya"

        # Generic crowd collapses pose suffix (_2) into the same row, while distinct base sprite gets a new row
        router.route("维多利亚士兵", sprite_id="avg_npc_101")
        router.route("维多利亚士兵", sprite_id="avg_npc_101_2")
        router.route("维多利亚士兵", sprite_id="avg_npc_202")
        soldier_rows = [e for e in repo.list_all() if e.display_name == "维多利亚士兵"]
        assert len(soldier_rows) == 2
        assert {e.sprite_id for e in soldier_rows} == {"avg_npc_101", "avg_npc_202"}
    finally:
        db.close()

    # 3. Legacy database deduplication preserves user_locked + ref_audio_path and removes duplicate operator/pose rows
    db2 = DatabaseManager(tmp_path / "dedup_legacy.db")
    repo2 = VoiceRegistryRepository(db2)
    try:
        repo2.resolve_or_register("阿米娅", "avg_char_002_amiya", lambda: VoiceParams("zf_001"), source="script_exact")
        repo2.set_user_lock(
            "阿米娅",
            "char_002_amiya_1",
            "prts_amiya_cloned",
            speed_ratio=1.02,
            ref_audio_path="D:/voices/amiya.wav",
            ref_text="博士。",
        )
        repo2.resolve_or_register("维多利亚士兵", "avg_npc_101", lambda: VoiceParams("zm_010"), source="script_exact")
        repo2.resolve_or_register("维多利亚士兵", "avg_npc_101_2", lambda: VoiceParams("zm_011"), source="script_exact")
        repo2.resolve_or_register("维多利亚士兵", "avg_npc_202", lambda: VoiceParams("zm_012"), source="script_exact")

        removed = repo2.deduplicate_character_variants()
        assert removed == 2  # 1 duplicate 阿米娅 + 1 duplicate avg_npc_101_2

        amiya = [e for e in repo2.list_all() if e.display_name == "阿米娅"]
        assert len(amiya) == 1
        assert amiya[0].sprite_id == "char_002_amiya"
        assert amiya[0].base_voice_id == "prts_amiya_cloned"
        assert amiya[0].source == "user_locked"
        assert amiya[0].ref_audio_path == "D:/voices/amiya.wav"

        soldiers = [e for e in repo2.list_all() if e.display_name == "维多利亚士兵"]
        assert len(soldiers) == 2
        assert {e.sprite_id for e in soldiers} == {"avg_npc_101", "avg_npc_202"}
    finally:
        db2.close()
