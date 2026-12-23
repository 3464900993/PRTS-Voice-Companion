"""Tests for Log/live capture display aliases, isolated log_cap_* buckets, and Voice Tree rename UX."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QAbstractItemView, QApplication

from arknights_voice.afk.visual_afk_worker import VisualAfkStats, VisualAfkWorker
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.script_parser.remote_catalog import parse_story_review_table, resolve_local_script_path
from arknights_voice.shared.config import AppConfig
from arknights_voice.shared.models import CacheStatus, SynthesisResult
from arknights_voice.storage.cache_store import (
    LIVE_FALLBACK_STAGE_ID,
    LOG_CAPTURE_DEFAULT_STAGE_ID,
    LOG_CAPTURE_STAGE_PREFIX,
    CacheStore,
    default_stage_display_name,
    generate_log_capture_stage_id,
    is_log_capture_stage_id,
)
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.ui.main_app import ArknightsVoiceApp
from arknights_voice.vision.log_scraper import ScrapedLogLine


SAMPLE_REVIEW_TABLE = {
    "main_10": {
        "id": "main_10",
        "name": "破碎日冕",
        "entryType": "MAINLINE",
        "startTime": -1,
        "infoUnlockDatas": [
            {
                "storyId": "main_10_10-1_beg",
                "storyCode": "10-1",
                "storyName": "阴云",
                "avgTag": "行动前",
                "storyTxt": "obt/main/level_main_10-01_beg",
                "storySort": 1,
            }
        ],
    }
}

SAMPLE_AVG_TXT = '[name="阿米娅"]博士，我们已经进入伦蒂尼姆外围。\n[name="推进之王"]跟紧我，别掉队。\n'


def _make_fake_ogg_bytes() -> bytes:
    """Create minimal valid Ogg Vorbis bytes via soundfile for watermark write tests."""
    import io
    import numpy as np
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="OGG", subtype="VORBIS")
    return buf.getvalue()


class _FakeTtsClient:
    def __init__(self) -> None:
        self._ogg = _make_fake_ogg_bytes()

    def synthesize(self, req, priority: bool = False) -> SynthesisResult:
        return SynthesisResult(task_id=req.task_id, audio_bytes=self._ogg, duration_ms=100, sample_rate=24000)


class _DummyScraper:
    pass


def test_stage_alias_crud_defaults_and_priority(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    store = CacheStore(db, tmp_path / "cache")
    try:
        # Built-in friendly defaults
        assert default_stage_display_name(LOG_CAPTURE_DEFAULT_STAGE_ID) == "Log 视觉捕获（默认）"
        assert default_stage_display_name(LIVE_FALLBACK_STAGE_ID) == "实时伴随兜底语音"
        assert default_stage_display_name("log_cap_20261216_173045") == "Log 视觉捕获 · 12-16 17:30"
        assert default_stage_display_name("log_cap_20261216_173045_2") == "Log 视觉捕获 · 12-16 17:30 (2)"
        assert default_stage_display_name("level_rhodes_demo") == "示例剧本 · 罗德岛演示"

        assert store.resolve_stage_display_name("log_capture") == "Log 视觉捕获（默认）"

        # Custom alias CRUD
        assert store.set_stage_alias("log_capture", "  新活动 EX-1  ") == "新活动 EX-1"
        assert store.get_stage_alias("log_capture") == "新活动 EX-1"
        assert store.resolve_stage_display_name("log_capture") == "新活动 EX-1"

        # Official ArknightsGameData catalog label always wins over aliases for official stage IDs
        store.set_stage_alias("level_main_10-01_beg", "不应覆盖官方名")
        assert (
            store.resolve_stage_display_name(
                "level_main_10-01_beg",
                catalog_labels={"level_main_10-01_beg": "10-1 行动前 · 阴云"},
            )
            == "10-1 行动前 · 阴云"
        )

        # Clearing alias reverts to built-in Chinese default
        assert store.set_stage_alias("log_capture", "   ") == ""
        assert store.get_stage_alias("log_capture") is None
        assert store.resolve_stage_display_name("log_capture") == "Log 视觉捕获（默认）"
    finally:
        db.close()


def test_named_log_capture_buckets_isolated_and_resume_line_index(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    store = CacheStore(db, tmp_path / "cache")
    repo = VoiceRegistryRepository(db)
    router = VoiceRouter(repo)
    tts = _FakeTtsClient()
    try:
        # 1. Blank name -> default log_capture bucket
        sid_def, lbl_def = store.get_or_create_log_capture_stage("")
        assert sid_def == LOG_CAPTURE_DEFAULT_STAGE_ID
        assert lbl_def == "Log 视觉捕获（默认）"

        # 2. Custom name that mimics an official ArknightsGameData stage_id MUST stay in log_cap_* namespace
        sid_a, lbl_a = store.get_or_create_log_capture_stage("level_main_10-01_beg")
        assert sid_a.startswith(LOG_CAPTURE_STAGE_PREFIX)
        assert sid_a != "level_main_10-01_beg"
        assert is_log_capture_stage_id(sid_a)
        assert lbl_a == "level_main_10-01_beg"

        # 3. Same custom name reuses the same isolated bucket; different name creates distinct bucket
        sid_a_again, _ = store.get_or_create_log_capture_stage("level_main_10-01_beg")
        assert sid_a_again == sid_a

        sid_b, lbl_b = store.get_or_create_log_capture_stage("新活动 EX-2")
        assert sid_b.startswith(LOG_CAPTURE_STAGE_PREFIX)
        assert sid_b != sid_a
        assert lbl_b == "新活动 EX-2"

        # 4. Same-second timestamp collision avoidance
        dt = datetime(2026, 12, 16, 17, 30, 0)
        g1 = generate_log_capture_stage_id(existing_ids=set(), now=dt)
        g2 = generate_log_capture_stage_id(existing_ids={g1}, now=dt)
        assert g1 == "log_cap_20261216_173000"
        assert g2 == "log_cap_20261216_173000_2"

        # 5. VisualAfkWorker resumes line_index cleanly across restarts on the same bucket
        w1 = VisualAfkWorker(
            scraper=_DummyScraper(),  # type: ignore[arg-type]
            router=router,
            cache_store=store,
            tts_client=tts,  # type: ignore[arg-type]
            stage_id=sid_b,
        )
        st1 = VisualAfkStats()
        w1.ingest_line(ScrapedLogLine(speaker="阿米娅", text="第一句测试。", y_norm=0.5, is_current=True, dedup_hash="h_one"), st1)
        w1.ingest_line(ScrapedLogLine(speaker="阿米娅", text="第二句测试。", y_norm=0.5, is_current=True, dedup_hash="h_two"), st1)

        w2 = VisualAfkWorker(
            scraper=_DummyScraper(),  # type: ignore[arg-type]
            router=router,
            cache_store=store,
            tts_client=tts,  # type: ignore[arg-type]
            stage_id=sid_b,
        )
        st2 = VisualAfkStats()
        w2.ingest_line(ScrapedLogLine(speaker="凯尔希", text="第三句续录。", y_norm=0.5, is_current=True, dedup_hash="h_three"), st2)

        recs = store.get_stage_lines(sid_b, only_done=True)
        assert [r.line_index for r in recs] == [0, 1, 2]
        assert all(r.stage_id == sid_b for r in recs)
    finally:
        db.close()


def test_voice_tree_rename_and_drawer_sync_without_gamedata_collision(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()

        # Populate Log capture + live fallback rows in DB
        ctrl.cache_store.mark_status(
            line_uuid="log_aaa",
            stage_id=LOG_CAPTURE_DEFAULT_STAGE_ID,
            chapter_id="log_visual",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="测试捕获台词一。",
            content_hash="ch1",
            status=CacheStatus.DONE,
            audio_path="log_visual/log_capture/log_aaa.ogg",
        )
        ctrl.cache_store.mark_status(
            line_uuid="live_bbb",
            stage_id=LIVE_FALLBACK_STAGE_ID,
            chapter_id="live_fallback",
            line_index=0,
            speaker_norm="凯尔希",
            text_norm="实时兜底台词。",
            content_hash="ch2",
            status=CacheStatus.DONE,
            audio_path="live_fallback/live_fallback/live_bbb.ogg",
        )

        # Load remote ArknightsGameData catalog and download stage script for 10-1
        st1_path = resolve_local_script_path(ctrl.remote_scripts_dir, "obt/main/level_main_10-01_beg")
        st1_path.parent.mkdir(parents=True, exist_ok=True)
        st1_path.write_text(SAMPLE_AVG_TXT, encoding="utf-8")
        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)
        ctrl._refresh_drawer_stages()

        # Voice tree shows friendly Chinese defaults for extra stages instead of raw English IDs
        assert LOG_CAPTURE_DEFAULT_STAGE_ID in ctrl.console._extra_voice_tree_items
        assert ctrl.console._extra_voice_tree_items[LOG_CAPTURE_DEFAULT_STAGE_ID].text(0) == "Log 视觉捕获（默认）"
        assert ctrl.console._extra_voice_tree_items[LIVE_FALLBACK_STAGE_ID].text(0) == "实时伴随兜底语音"
        assert "内部ID: log_capture" in ctrl.console._extra_voice_tree_items[LOG_CAPTURE_DEFAULT_STAGE_ID].toolTip(0)

        # Drawer combo displays Chinese labels while preserving internal stage_id as itemData
        idx_log = ctrl.drawer.stage_combo.findData(LOG_CAPTURE_DEFAULT_STAGE_ID)
        assert idx_log >= 0
        assert ctrl.drawer.stage_combo.itemText(idx_log) == "Log 视觉捕获（默认）"

        # Rename log_capture to EXACT official stage_id AND official Chinese title -> zero DB/catalog collision!
        ctrl.console.rename_extra_stage(LOG_CAPTURE_DEFAULT_STAGE_ID, "level_main_10-01_beg")
        app.processEvents()
        assert ctrl.console._extra_voice_tree_items[LOG_CAPTURE_DEFAULT_STAGE_ID].text(0) == "level_main_10-01_beg"
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].text(0) == "10-1 行动前 · 阴云"
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].text(1) == "⚪ 未配音 (0/2句)"
        # Underlying cache_lines.stage_id MUST remain untouched
        assert len(ctrl.cache_store.get_stage_lines(LOG_CAPTURE_DEFAULT_STAGE_ID, only_done=True)) == 1
        assert len(ctrl.cache_store.get_stage_lines("level_main_10-01_beg", only_done=False)) == 0

        # Rename to exact Chinese official title and confirm drawer syncs automatically via Qt signal
        ctrl.console.rename_extra_stage(LOG_CAPTURE_DEFAULT_STAGE_ID, "10-1 行动前 · 阴云")
        app.processEvents()
        idx_log2 = ctrl.drawer.stage_combo.findData(LOG_CAPTURE_DEFAULT_STAGE_ID)
        assert ctrl.drawer.stage_combo.itemText(idx_log2) == "10-1 行动前 · 阴云"
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].text(1) == "⚪ 未配音 (0/2句)"

        # Reset alias -> restores built-in Chinese default
        ctrl.console.rename_extra_stage(LOG_CAPTURE_DEFAULT_STAGE_ID, "")
        app.processEvents()
        assert ctrl.console._extra_voice_tree_items[LOG_CAPTURE_DEFAULT_STAGE_ID].text(0) == "Log 视觉捕获（默认）"
        assert ctrl.drawer.stage_combo.itemText(ctrl.drawer.stage_combo.findData(LOG_CAPTURE_DEFAULT_STAGE_ID)) == "Log 视觉捕获（默认）"

        # Visual AFK card optional name input passes capture_name cleanly when starting Track 2
        captured_args: list[str] = []
        ctrl.console._on_start_visual_afk = lambda name="": (captured_args.append(name), ("log_cap_test", name))[1]
        ctrl.console.radio_visual.setChecked(True)
        ctrl.console.visual_name_edit.setText("新活动 EX-1")
        ctrl.console._handle_start_afk()
        assert captured_args == ["新活动 EX-1"]
        assert not ctrl.console.visual_name_edit.isEnabled()
        ctrl.console._handle_stop_afk()
        assert ctrl.console.visual_name_edit.isEnabled()
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_dual_level_log_folders_crud_depth_limits_and_safe_delete(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "test.db")
    store = CacheStore(db, tmp_path / "cache")
    try:
        f1 = store.create_log_folder("主线新章节")
        f2 = store.create_log_folder("活动剧情")
        f3 = store.create_log_folder("支线整理")
        sub1 = store.create_log_folder("上篇", parent_folder_id=f1.folder_id)

        assert store.get_log_folder_depth(f1.folder_id) == 1
        assert store.get_log_folder_depth(sub1.folder_id) == 2

        # Depth > 2 creation MUST be rejected
        with pytest.raises(ValueError):
            store.create_log_folder("禁止第三层", parent_folder_id=sub1.folder_id)

        # Empty L1 folder f2 can move into f1 -> becomes L2 subfolder
        assert store.move_log_tree_item("folder", f2.folder_id, f1.folder_id, None, [])
        assert store.get_log_folder_depth(f2.folder_id) == 2

        # L1 folder f1 (which has child folders) MUST NOT move into f3 (would create depth 3)
        assert not store.move_log_tree_item("folder", f1.folder_id, f3.folder_id, None, [])
        assert store.get_log_folder_depth(f1.folder_id) == 1

        # Subfolder f2 MUST NOT move into subfolder sub1 (depth-2 cannot contain folders)
        assert not store.move_log_tree_item("folder", f2.folder_id, sub1.folder_id, None, [])

        # Stage can move into L2 subfolder, then reorder, then move to L1 and root
        stages = ["log_cap_1", "log_cap_2", "log_cap_3"]
        assert store.move_log_tree_item("stage", "log_cap_1", sub1.folder_id, 0, stages)
        assert store.move_log_tree_item("stage", "log_cap_2", sub1.folder_id, 0, stages)
        assert store.move_log_tree_item("stage", "log_cap_3", f2.folder_id, 0, stages)
        assert store.get_log_container_entries(sub1.folder_id, stages) == [
            ("stage", "log_cap_2"),
            ("stage", "log_cap_1"),
        ]

        # Rename preserves folder_id & children
        assert store.rename_log_folder(sub1.folder_id, "上篇（已重命名）") == "上篇（已重命名）"
        assert store.get_log_folder(sub1.folder_id).name == "上篇（已重命名）"  # type: ignore[union-attr]

        # Delete L2 subfolder sub1 -> stages relocate safely back to parent L1 folder f1
        moved_st, promoted_sub = store.delete_log_folder(sub1.folder_id)
        assert moved_st == 2 and promoted_sub == 0
        f1_entries = store.get_log_container_entries(f1.folder_id, stages)
        assert ("folder", f2.folder_id) in f1_entries
        assert ("stage", "log_cap_2") in f1_entries
        assert ("stage", "log_cap_1") in f1_entries

        # Delete L1 folder f1 -> direct stages go to root '', child subfolder f2 promotes to root '' with its stage intact!
        moved_st2, promoted_sub2 = store.delete_log_folder(f1.folder_id)
        assert moved_st2 == 2 and promoted_sub2 == 1
        assert store.get_log_folder_depth(f2.folder_id) == 1
        assert store.get_log_container_entries(f2.folder_id, stages) == [("stage", "log_cap_3")]
        root_entries = store.get_log_container_entries("", stages)
        assert ("folder", f2.folder_id) in root_entries
        assert ("stage", "log_cap_2") in root_entries
        assert ("stage", "log_cap_1") in root_entries
    finally:
        db.close()


def test_voice_tree_drag_drop_isolation_dual_level_and_persistence(tmp_path: Path) -> None:
    QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()

        # Populate official ArknightsGameData stage + 3 Log capture stages
        st1_path = resolve_local_script_path(ctrl.remote_scripts_dir, "obt/main/level_main_10-01_beg")
        st1_path.parent.mkdir(parents=True, exist_ok=True)
        st1_path.write_text(SAMPLE_AVG_TXT, encoding="utf-8")
        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")

        for sid, uid, txt in (
            ("log_cap_a", "log_u1", "第一关台词。"),
            ("log_cap_b", "log_u2", "第二关台词。"),
            ("log_cap_c", "log_u3", "第三关台词。"),
        ):
            ctrl.cache_store.mark_status(
                line_uuid=uid,
                stage_id=sid,
                chapter_id="log_visual",
                line_index=0,
                speaker_norm="阿米娅",
                text_norm=txt,
                content_hash=f"h_{uid}",
                status=CacheStatus.DONE,
                audio_path=f"log_visual/{sid}/{uid}.ogg",
            )
        ctrl.cache_store.set_stage_alias("log_cap_a", "关卡A")
        ctrl.cache_store.set_stage_alias("log_cap_b", "关卡B")
        ctrl.cache_store.set_stage_alias("log_cap_c", "关卡C")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        vt = ctrl.console.voice_tree
        official_item = ctrl.console._voice_tree_items["level_main_10-01_beg"]
        official_ch = official_item.parent()
        assert official_ch is not None
        official_cat = official_ch.parent()
        assert official_cat is not None

        # 1. Official ArknightsGameData nodes MUST have drag & drop completely disabled
        for node in (official_cat, official_ch, official_item):
            assert not (node.flags() & Qt.ItemFlag.ItemIsDragEnabled)
            assert not (node.flags() & Qt.ItemFlag.ItemIsDropEnabled)

        # 2. Create L1 folders and L2 subfolder via Console actions
        f_main = ctrl.console.create_log_folder_action("大活动合集")
        f_sub = ctrl.console.create_log_folder_action("EX 突袭", parent_folder_id=f_main.folder_id)
        f_other = ctrl.console.create_log_folder_action("杂项收集")

        official_item = ctrl.console._voice_tree_items["level_main_10-01_beg"]
        official_ch = official_item.parent()
        assert official_ch is not None
        item_a = ctrl.console._extra_voice_tree_items["log_cap_a"]
        item_b = ctrl.console._extra_voice_tree_items["log_cap_b"]
        item_c = ctrl.console._extra_voice_tree_items["log_cap_c"]
        item_f_main = ctrl.console._log_folder_items[f_main.folder_id]
        item_f_sub = ctrl.console._log_folder_items[f_sub.folder_id]
        item_f_other = ctrl.console._log_folder_items[f_other.folder_id]
        log_root = ctrl.console._log_root_item
        assert log_root is not None

        # 3. Drag-drop boundary validation: official nodes & depth > 2 MUST be rejected
        OnItem = QAbstractItemView.DropIndicatorPosition.OnItem
        AboveItem = QAbstractItemView.DropIndicatorPosition.AboveItem
        BelowItem = QAbstractItemView.DropIndicatorPosition.BelowItem
        OnViewport = QAbstractItemView.DropIndicatorPosition.OnViewport

        assert vt.resolve_drop_target(official_item, item_f_main, OnItem) is None
        assert vt.resolve_drop_target(item_a, official_item, AboveItem) is None
        assert vt.resolve_drop_target(item_a, official_ch, OnItem) is None
        assert vt.resolve_drop_target(item_a, log_root, AboveItem) is None
        assert vt.resolve_drop_target(item_a, None, OnViewport) is None
        # Folder with child subfolder cannot be dropped into another L1 folder
        assert vt.resolve_drop_target(item_f_main, item_f_other, OnItem) is None
        # No folder can be dropped onto/into a depth-2 subfolder
        assert vt.resolve_drop_target(item_f_other, item_f_sub, OnItem) is None
        # Folder cannot be dropped onto its own child
        assert vt.resolve_drop_target(item_f_main, item_f_sub, BelowItem) is None

        # 4. Valid drops: drag stage into L2 subfolder & reorder in root
        drop_into_sub = vt.resolve_drop_target(item_a, item_f_sub, OnItem)
        assert drop_into_sub == ("stage", "log_cap_a", f_sub.folder_id, 0)
        assert ctrl.console._handle_log_tree_drop(*drop_into_sub)

        # Drag stage B into L1 folder f_main
        item_b = ctrl.console._extra_voice_tree_items["log_cap_b"]
        item_f_main = ctrl.console._log_folder_items[f_main.folder_id]
        drop_into_l1 = vt.resolve_drop_target(item_b, item_f_main, OnItem)
        assert drop_into_l1 is not None
        assert ctrl.console._handle_log_tree_drop(*drop_into_l1)

        # Check recursive counts: f_sub has (1) / 1 句, f_main has (2) / 2 句
        assert ctrl.console._log_folder_items[f_sub.folder_id].text(0) == "📂 EX 突袭 (1)"
        assert ctrl.console._log_folder_items[f_sub.folder_id].text(1) == "1 句"
        assert ctrl.console._log_folder_items[f_main.folder_id].text(0) == "📁 大活动合集 (2)"
        assert ctrl.console._log_folder_items[f_main.folder_id].text(1) == "2 句"

        # Drag stage C above f_main in root -> C becomes index 0 in log_root!
        item_c = ctrl.console._extra_voice_tree_items["log_cap_c"]
        item_f_main = ctrl.console._log_folder_items[f_main.folder_id]
        drop_c_top = vt.resolve_drop_target(item_c, item_f_main, AboveItem)
        assert drop_c_top == ("stage", "log_cap_c", "", 0)
        assert ctrl.console._handle_log_tree_drop(*drop_c_top)

        # Drag stage A back out from L2 subfolder to root
        item_a = ctrl.console._extra_voice_tree_items["log_cap_a"]
        log_root = ctrl.console._log_root_item
        assert log_root is not None
        drop_a_out = vt.resolve_drop_target(item_a, log_root, OnItem)
        assert drop_a_out is not None and drop_a_out[2] == ""
        assert ctrl.console._handle_log_tree_drop(*drop_a_out)

        # Search filter active -> drag is safely blocked
        ctrl.console.tree_search_edit.setText("关卡")
        assert vt.resolve_drop_target(
            ctrl.console._extra_voice_tree_items["log_cap_a"],
            ctrl.console._log_folder_items[f_main.folder_id],
            OnItem,
        ) is None
        ctrl.console.tree_search_edit.clear()

        # Full cold reload from SQLite preserves exact custom order & folder hierarchy
        ctrl.console.reload_voice_tree(preserve_state=False)
        log_root = ctrl.console._log_root_item
        assert log_root is not None
        assert log_root.child(0).text(0) == "关卡C"
        assert ctrl.console._extra_voice_tree_items["log_cap_b"].parent() is ctrl.console._log_folder_items[f_main.folder_id]
        assert ctrl.console._extra_voice_tree_items["log_cap_a"].parent() is log_root
        assert ctrl.console._log_folder_items[f_sub.folder_id].parent() is ctrl.console._log_folder_items[f_main.folder_id]

        # 5. One-click organize: stably groups folders before stages in both L1 folder & root
        # Arrange interleaved root: [stage C, folder f_main, stage A, folder f_other]
        # Arrange interleaved f_main: [stage B, subfolder f_sub]
        assert ctrl.console._handle_log_tree_drop("stage", "log_cap_a", "", 2)
        assert ctrl.console._handle_log_tree_drop("stage", "log_cap_b", f_main.folder_id, 0)
        assert ctrl.cache_store.get_log_container_entries(f_main.folder_id, ["log_cap_a", "log_cap_b", "log_cap_c"]) == [
            ("stage", "log_cap_b"),
            ("folder", f_sub.folder_id),
        ]
        assert ctrl.cache_store.get_log_container_entries("", ["log_cap_a", "log_cap_b", "log_cap_c"]) == [
            ("stage", "log_cap_c"),
            ("folder", f_main.folder_id),
            ("stage", "log_cap_a"),
            ("folder", f_other.folder_id),
        ]

        # Organizing only f_main groups f_sub before stage B while leaving root interleaved
        ctrl.console.organize_log_tree_action(f_main.folder_id)
        assert ctrl.cache_store.get_log_container_entries(f_main.folder_id, ["log_cap_a", "log_cap_b", "log_cap_c"]) == [
            ("folder", f_sub.folder_id),
            ("stage", "log_cap_b"),
        ]
        assert ctrl.cache_store.get_log_container_entries("", ["log_cap_a", "log_cap_b", "log_cap_c"])[0] == (
            "stage",
            "log_cap_c",
        )

        # Full organize (container_id=None) groups folders first & stages second while preserving relative order!
        ctrl.console.organize_log_tree_action(None)
        assert ctrl.cache_store.get_log_container_entries("", ["log_cap_a", "log_cap_b", "log_cap_c"]) == [
            ("folder", f_main.folder_id),
            ("folder", f_other.folder_id),
            ("stage", "log_cap_c"),
            ("stage", "log_cap_a"),
        ]
        # Cold reload confirms organized order in actual Voice Tree UI
        ctrl.console.reload_voice_tree(preserve_state=False)
        log_root = ctrl.console._log_root_item
        assert log_root is not None
        root_labels = [log_root.child(i).text(0) for i in range(log_root.childCount())]
        assert root_labels == ["📁 大活动合集 (1)", "📁 杂项收集 (0)", "关卡C", "关卡A"]
        f_main_node = ctrl.console._log_folder_items[f_main.folder_id]
        f_main_labels = [f_main_node.child(i).text(0) for i in range(f_main_node.childCount())]
        assert f_main_labels == ["📂 EX 突袭 (0)", "关卡B"]
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()
