"""Tests for ArknightsGameData online catalog fetcher, mirror failover, on-demand downloads, and UI tree."""
from __future__ import annotations

import json
import os
from pathlib import Path
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import httpx
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from arknights_voice.script_parser.avg_txt_parser import parse_avg_txt
from arknights_voice.script_parser.loader import StageScriptInfo, load_stage_lines
from arknights_voice.script_parser.remote_catalog import (
    PRTS_FALLBACK_MIRROR_LABEL,
    ArknightsGameDataFetcher,
    extract_prts_story_script,
    load_remote_catalog,
    parse_prts_cargo_catalog,
    parse_story_review_table,
    resolve_local_script_path,
    save_remote_catalog,
)
from arknights_voice.shared.config import AppConfig
from arknights_voice.ui.main_app import ArknightsVoiceApp


SAMPLE_REVIEW_TABLE = {
    "main_10": {
        "id": "main_10",
        "name": "破碎日冕",
        "entryType": "MAINLINE",
        "startTime": 1650000000,
        "infoUnlockDatas": [
            {
                "storyId": "main_10_st01",
                "storySort": 1,
                "storyCode": "10-1",
                "storyName": "阴云",
                "avgTag": "行动前",
                "storyTxt": "obt/main/level_main_10-01_beg",
            },
            {
                "storyId": "main_10_st02",
                "storySort": 2,
                "storyCode": "10-1",
                "storyName": "阴云",
                "avgTag": "行动后",
                "storyTxt": "obt/main/level_main_10-01_end",
            },
        ],
    },
    "main_0": {
        "id": "main_0",
        "name": "黑暗时代·上",
        "entryType": "MAINLINE",
        "startTime": 1556668800,
        "infoUnlockDatas": [
            {
                "storyId": "main_0_01",
                "storySort": 1,
                "storyCode": "0-1",
                "storyName": "坍塌",
                "avgTag": "行动前",
                "storyTxt": "obt/main/level_main_00-01_beg",
            }
        ],
    },
    "act25side": {
        "id": "act25side",
        "name": "孤星",
        "entryType": "ACTIVITY",
        "startTime": 1682928000,
        "infoUnlockDatas": [
            {
                "storyId": "act25side_01",
                "storySort": 1,
                "storyCode": "CW-1",
                "storyName": "漫步",
                "avgTag": "行动前",
                "storyTxt": "activities/act25side/level_act25side_01_beg",
            }
        ],
    },
    "story_amiya_set_1": {
        "id": "story_amiya_set_1",
        "name": "小小愿望",
        "entryType": "NONE",
        "startTime": 0,
        "infoUnlockDatas": [
            {
                "storyId": "story_amiya_1",
                "storySort": 1,
                "storyCode": None,
                "storyName": "小小愿望",
                "avgTag": "幕间",
                "storyTxt": "obt/memory/story_amiya_1_1",
            }
        ],
    },
}

SAMPLE_AVG_TXT = """[HEADER(key="title_test")]
[charslot(slot="m", name="avg_char_002_amiya")]
[name="阿米娅"]博士，我们已经进入伦蒂尼姆外围。
[name="推进之王"]跟紧我，别掉队。
"""


def test_parse_save_load_remote_catalog_and_mirror_failover(tmp_path: Path) -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        calls.append(url)
        # First mirror fails with 503 -> fetcher MUST automatically fail over to second mirror!
        if url.startswith("https://mirror1.invalid/"):
            return httpx.Response(503, text="unavailable")
        if url.endswith("story_review_table.json"):
            return httpx.Response(200, json=SAMPLE_REVIEW_TABLE)
        if url.endswith(".txt"):
            return httpx.Response(200, text=SAMPLE_AVG_TXT)
        return httpx.Response(404)

    fetcher = ArknightsGameDataFetcher(
        mirrors=("https://mirror1.invalid", "https://mirror2.valid"),
        transport=httpx.MockTransport(handler),
    )

    catalog = fetcher.fetch_catalog()
    assert catalog.source_mirror == "https://mirror2.valid"
    assert len(catalog.chapters) == 4
    assert catalog.total_stories == 5
    # Mainline sorted numerically: main_0 before main_10
    mainline = [c for c in catalog.chapters if c.entry_type == "MAINLINE"]
    assert [c.chapter_id for c in mainline] == ["main_0", "main_10"]
    assert mainline[1].display_label == "第10章 · 破碎日冕"
    assert mainline[1].stories[0].display_label == "10-1 行动前 · 阴云"

    # Persist and reload cleanly
    cat_path = tmp_path / "remote_story_catalog.json"
    save_remote_catalog(catalog, cat_path)
    loaded = load_remote_catalog(cat_path)
    assert loaded is not None
    assert loaded.total_stories == 5
    assert loaded.chapters[1].name == "破碎日冕"

    # Batch on-demand download only fetches missing files & prefers working mirror2 directly
    dest_root = tmp_path / "remote_scripts"
    stages = [
        StageScriptInfo(
            chapter_id="main_10",
            stage_id=st.stage_id,
            path=resolve_local_script_path(dest_root, st.story_txt),
            fmt="txt",
            display_name=st.display_label,
            remote_story_txt=st.story_txt,
        )
        for st in mainline[1].stories
    ]
    progress_log: list[tuple[int, int, str]] = []
    ready, failures = fetcher.download_stages_batch(
        stages,
        dest_root,
        concurrency=2,
        on_progress=lambda d, t, m: progress_log.append((d, t, m)),
    )
    assert failures == []
    assert len(ready) == 2
    assert len(progress_log) == 2
    assert all(st.path.is_file() for st in ready)

    # Verify downloaded .txt parses cleanly into StoryLines
    parsed = load_stage_lines(ready[0])
    assert len(parsed) == 2
    assert parsed[0].speaker == "阿米娅"
    assert parsed[0].sprite_id == "avg_char_002_amiya"

    # Re-running batch download skips already-downloaded files (0 new HTTP requests!)
    calls_before = len(calls)
    ready2, failures2 = fetcher.download_stages_batch(ready, dest_root, concurrency=2)
    assert failures2 == [] and len(ready2) == 2
    assert len(calls) == calls_before


def test_console_online_tree_search_check_and_collect(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "抓取成功", catalog)
        assert ctrl.console._tree_mode == "remote"
        assert ctrl.console.chapter_tree.topLevelItemCount() == 3  # MAINLINE, ACTIVITY, NONE

        # Search filter hides non-matching chapters while revealing matching ones
        ctrl.console.tree_search_edit.setText("孤星")
        app.processEvents()
        act_cat = ctrl.console.chapter_tree.topLevelItem(1)
        assert act_cat.isHidden() is False
        main_cat = ctrl.console.chapter_tree.topLevelItem(0)
        assert main_cat.isHidden() is True

        # Check the matched chapter ("孤星"), clear search, and verify checked stage is collected!
        lone_star_ch = act_cat.child(0)
        lone_star_ch.setCheckState(0, Qt.CheckState.Checked)
        ctrl.console.tree_search_edit.clear()
        app.processEvents()

        checked = ctrl.console._collect_checked_stages()
        assert len(checked) == 1
        assert checked[0].stage_id == "level_act25side_01_beg"
        assert checked[0].remote_story_txt == "activities/act25side/level_act25side_01_beg"
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_six_stage_states_line_count_cache_and_honest_interrupted_badge(tmp_path: Path) -> None:
    """Verify all 6 stage states (未下载 / 待下载 / 下载中 / 已下载 / 未完成 / 已完成),
    exact script line count denominator (never false green on interrupted stage), and preserved checkmarks."""
    from arknights_voice.script_parser.loader import ScriptLineCountCache
    from arknights_voice.shared.models import CacheStatus

    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")

    # 1. Verify download_stages_batch emits queued -> downloading -> downloaded with exact line count
    state_events: list[tuple[str, str, int]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=SAMPLE_AVG_TXT)

    fetcher = ArknightsGameDataFetcher(mirrors=("https://mock.local",), transport=httpx.MockTransport(handler))
    lc_cache = ScriptLineCountCache(wb / "data" / "script_line_counts.json")
    dest = wb / "data" / "remote_scripts"
    st_info = StageScriptInfo(
        chapter_id="main_10",
        stage_id="level_main_10-01_beg",
        path=resolve_local_script_path(dest, "obt/main/level_main_10-01_beg"),
        fmt="txt",
        display_name="10-1 行动前 · 阴云",
        remote_story_txt="obt/main/level_main_10-01_beg",
    )
    ready, fails = fetcher.download_stages_batch(
        [st_info],
        dest,
        concurrency=1,
        on_stage_state=lambda sid, st, cnt: state_events.append((sid, st, cnt)),
        line_count_cache=lc_cache,
    )
    assert not fails and len(ready) == 1
    assert state_events == [
        ("level_main_10-01_beg", "queued", 0),
        ("level_main_10-01_beg", "downloading", 0),
        ("level_main_10-01_beg", "downloaded", 2),
    ]

    # 2. Verify live 6-state UI transitions & honest incomplete detection (1/2 DONE != complete!)
    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        st1_item = ctrl.console._stage_tree_items["level_main_10-01_beg"]
        st2_item = ctrl.console._stage_tree_items["level_main_10-01_end"]
        ch10_item = st1_item.parent()
        assert ch10_item is not None

        # Initial: Text Tree shows downloaded text size+lines for st1, cloud for st2;
        # Voice Tree shows ONLY locally downloaded st1 with pure audio status ⚪ 未配音 (0/2句)!
        assert st1_item.text(1).startswith("📄 已下载 (2句")
        assert st2_item.text(1) == "☁️ 未下载"
        assert "level_main_10-01_beg" in ctrl.console._voice_tree_items
        assert "level_main_10-01_end" not in ctrl.console._voice_tree_items
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].text(1) == "⚪ 未配音 (0/2句)"

        # Check st2 and simulate queued -> downloading -> downloaded in-place on Text Tree (checkmark MUST survive!)
        st2_item.setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._on_stage_download_state("level_main_10-01_end", "queued", 0)
        assert st2_item.text(1) == "🕒 待下载"
        assert "待下载" in ch10_item.text(1)

        ctrl.console._on_stage_download_state("level_main_10-01_end", "downloading", 0)
        assert st2_item.text(1) == "⬇️ 下载中…"
        assert "下载中" in ch10_item.text(1)

        # Write st2 file locally and mark downloaded
        st2_path = resolve_local_script_path(ctrl.remote_scripts_dir, "obt/main/level_main_10-01_end")
        st2_path.parent.mkdir(parents=True, exist_ok=True)
        st2_path.write_text(SAMPLE_AVG_TXT, encoding="utf-8")
        ctrl.console._on_stage_download_state("level_main_10-01_end", "downloaded", 2)
        assert st2_item.text(1).startswith("📄 已下载 (2句")
        assert st2_item.checkState(0) == Qt.CheckState.Checked  # Checkmark preserved!
        assert ch10_item.text(1) == "📄 已下载 (2关 · 4句)"

        # Trigger download finished -> Voice Tree now lists BOTH downloaded stages (0/4句)!
        ctrl.console._on_script_download_finished(1, 1, 0, 4)
        assert ctrl.console._voice_tree_items["level_main_10-01_end"].text(1) == "⚪ 未配音 (0/2句)"
        assert ctrl.console._voice_tree_items["level_main_10-01_end"].parent().text(1) == "⚪ 未配音 (0/4句)"

        # Simulate interrupted AFK: ONLY 1 of 2 lines inserted & DONE in SQLite!
        # Voice Tree MUST honestly show 🟡 未完成 (1/2句) (never false green 1/1)!
        ctrl.cache_store.mark_status(
            line_uuid="level_main_10-01_beg__00000",
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="博士，我们已经进入伦蒂尼姆外围。",
            content_hash="h0",
            status=CacheStatus.DONE,
            audio_path="a.ogg",
        )
        ctrl.console.reload_script_tree()
        v1 = ctrl.console._voice_tree_items["level_main_10-01_beg"]
        assert v1.text(1) == "🟡 未完成 (1/2句)"
        assert v1.parent().text(1) == "🟡 未完成 (1/4句)"

        # Complete line 2 of st1 -> Voice Tree st1 becomes 🟢 已完成 (2/2句), chapter stays 🟡 未完成 (2/4句)
        ctrl.cache_store.mark_status(
            line_uuid="level_main_10-01_beg__00001",
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=1,
            speaker_norm="推进之王",
            text_norm="跟紧我，别掉队。",
            content_hash="h1",
            status=CacheStatus.DONE,
            audio_path="b.ogg",
        )
        ctrl.console.reload_script_tree()
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].text(1) == "🟢 已完成 (2/2句)"
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].parent().text(1) == "🟡 未完成 (2/4句)"

        # Checking a stage inside Voice Tree is collected cleanly when Voice Tree tab is active
        ctrl.console.tree_tabs.setCurrentIndex(1)
        ctrl.console._voice_tree_items["level_main_10-01_end"].setCheckState(0, Qt.CheckState.Checked)
        picked = ctrl.console._collect_checked_stages()
        assert len(picked) == 1 and picked[0].stage_id == "level_main_10-01_end"
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_voice_tree_realtime_line_and_stage_progress_updates(tmp_path: Path) -> None:
    """Voice Tree MUST update leaf counts, completed stages, chapter totals, and tab title LIVE before batch finishes."""
    from arknights_voice.shared.models import CacheStatus

    _ = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        # Download both stages of main_10 locally first (2 lines each -> 4 lines total)
        for st_txt in ("obt/main/level_main_10-01_beg", "obt/main/level_main_10-01_end"):
            p = resolve_local_script_path(ctrl.remote_scripts_dir, st_txt)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(SAMPLE_AVG_TXT, encoding="utf-8")

        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        v1 = ctrl.console._voice_tree_items["level_main_10-01_beg"]
        v2 = ctrl.console._voice_tree_items["level_main_10-01_end"]
        ch = v1.parent()
        cat = ch.parent()
        assert ch is not None and cat is not None
        assert v1.text(1) == "⚪ 未配音 (0/2句)"
        assert v2.text(1) == "⚪ 未配音 (0/2句)"
        assert ctrl.console.tree_tabs.tabText(1) == "🎙️ 语音树 (0/4句)"

        # 1. Check both stages in Text Tree & Voice Tree before voicing starts
        t1 = ctrl.console._stage_tree_items["level_main_10-01_beg"]
        t2 = ctrl.console._stage_tree_items["level_main_10-01_end"]
        t1.setCheckState(0, Qt.CheckState.Checked)
        t2.setCheckState(0, Qt.CheckState.Checked)
        v1.setCheckState(0, Qt.CheckState.Checked)
        v2.setCheckState(0, Qt.CheckState.Checked)

        # Batch starts -> both stages marked queued & tab switches to Voice Tree
        ctrl.console._on_batch_stages_queued(["level_main_10-01_beg", "level_main_10-01_end"])
        assert ctrl.console.tree_tabs.currentIndex() == 1
        assert v1.text(1) == "🕒 待配音 (0/2句)"
        assert v2.text(1) == "🕒 待配音 (0/2句)"
        assert ch.text(1) == "🕒 待配音 (0/4句)"

        # 2. Stage 1 begins synthesizing
        ctrl.console._on_stage_voice_progress("level_main_10-01_beg", "synthesizing")
        assert v1.text(1) == "🎙️ 配音中 (0/2句)"
        assert v2.text(1) == "🕒 待配音 (0/2句)"
        assert ch.text(1) == "🎙️ 配音中 (0/4句)"

        # 3. Line 1 of Stage 1 completes -> numbers increment LIVE (no batch_finished!)
        ctrl.cache_store.mark_status(
            line_uuid="level_main_10-01_beg__00000",
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="博士，我们已经进入伦蒂尼姆外围。",
            content_hash="h0",
            status=CacheStatus.DONE,
            audio_path="a.ogg",
        )
        ctrl.console._on_stage_voice_progress("level_main_10-01_beg", "generated")
        assert v1.text(1) == "🎙️ 配音中 (1/2句)"
        assert ch.text(1) == "🎙️ 配音中 (1/4句)"
        assert ctrl.console.tree_tabs.tabText(1) == "🎙️ 语音树 (1/4句)"

        # 4. Line 2 of Stage 1 completes -> Stage 1 IMMEDIATELY turns 🟢 已完成 while Stage 2 is still 待配音!
        ctrl.cache_store.mark_status(
            line_uuid="level_main_10-01_beg__00001",
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=1,
            speaker_norm="推进之王",
            text_norm="跟紧我，别掉队。",
            content_hash="h1",
            status=CacheStatus.DONE,
            audio_path="b.ogg",
        )
        ctrl.console._on_stage_voice_progress("level_main_10-01_beg", "generated")
        assert v1.text(1) == "🟢 已完成 (2/2句)"
        assert v2.text(1) == "🕒 待配音 (0/2句)"
        assert ch.text(1) == "🕒 待配音 (2/4句)"
        assert ctrl.console.tree_tabs.tabText(1) == "🎙️ 语音树 (2/4句)"

        # 4b. Simulate user clicking Stop midway (Stage 1 complete, Stage 2 incomplete):
        # Completed Stage 1 MUST auto-uncheck in BOTH trees; incomplete Stage 2 stays checked for 1-click resume!
        ctrl.console._on_batch_finished(2, 0, 0, 4)
        assert v1.checkState(0) == Qt.CheckState.Unchecked
        assert t1.checkState(0) == Qt.CheckState.Unchecked
        assert v2.checkState(0) == Qt.CheckState.Checked
        assert t2.checkState(0) == Qt.CheckState.Checked
        assert v2.text(1) == "⚪ 未配音 (0/2句)"
        assert ch.text(1) == "🟡 未完成 (2/4句)"

        # 5. Resume Stage 2 & finish -> chapter and category IMMEDIATELY flip to 🟢 已完成 before batch_finished!
        ctrl.console._on_batch_stages_queued(["level_main_10-01_end"])
        ctrl.console._on_stage_voice_progress("level_main_10-01_end", "synthesizing")
        assert v2.text(1) == "🎙️ 配音中 (0/2句)"
        assert ch.text(1) == "🎙️ 配音中 (2/4句)"
        for idx, uid in enumerate(("level_main_10-01_end__00000", "level_main_10-01_end__00001")):
            ctrl.cache_store.mark_status(
                line_uuid=uid,
                stage_id="level_main_10-01_end",
                chapter_id="main_10",
                line_index=idx,
                speaker_norm="阿米娅",
                text_norm=f"台词{idx}",
                content_hash=f"he{idx}",
                status=CacheStatus.DONE,
                audio_path=f"e{idx}.ogg",
            )
            ctrl.console._on_stage_voice_progress("level_main_10-01_end", "generated")
        assert v2.text(1) == "🟢 已完成 (2/2句)"
        assert ch.text(1) == "🟢 已完成 (4/4句)"
        assert cat.text(1) == "已完成 1/1 章"
        assert ctrl.console.tree_tabs.tabText(1) == "🎙️ 语音树 (4/4句)"

        # Batch finishes cleanly -> Stage 2 & parent chapter are automatically unchecked in BOTH trees!
        ctrl.console._on_batch_finished(2, 0, 0, 2)
        assert v2.checkState(0) == Qt.CheckState.Unchecked
        assert t2.checkState(0) == Qt.CheckState.Unchecked
        assert ch.checkState(0) == Qt.CheckState.Unchecked

        # Clear-all button cleanly clears any manual selection across both trees
        t1.setCheckState(0, Qt.CheckState.Checked)
        v1.setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._clear_all_tree_checks()
        assert t1.checkState(0) == Qt.CheckState.Unchecked
        assert v1.checkState(0) == Qt.CheckState.Unchecked
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_prts_story_script_extraction_and_catalog_fallback(tmp_path: Path) -> None:
    sample_wikitext = (
        "{{剧情模拟器|图片数据={{Widget:Data_Image}}|角色数据={{Widget:Data_Char}}|"
        "文本路径=obt/main/level_main_10-01_beg|剧情类型=主线|剧情分组=破碎日冕|文本数据=\n"
        '[HEADER(key="title_test", is_skippable=true)]\n'
        '[Character(name="avg_npc_012")]\n'
        '[name="阿米娅"]{@nickname}，欢迎来到伦蒂尼姆{{!}}请保持警惕。\n'
        '[name="因陀罗"]放心吧。\n'
        "[Image]\n"
        "}}\n"
        "{{剧情导航}}\n"
    )
    extracted = extract_prts_story_script(sample_wikitext)
    assert "{{剧情模拟器" not in extracted
    assert "{{剧情导航}}" not in extracted
    lines = parse_avg_txt(extracted, stage_id="level_main_10-01_beg", chapter_id="main_10")
    assert len(lines) == 2
    assert lines[0].speaker == "阿米娅"
    assert "{@nickname}" in lines[0].text and "|" in lines[0].text
    assert lines[0].sprite_id == "avg_npc_012"

    # Parse PRTS Cargo catalog rows across all 4 storyType categories
    cargo_rows = [
        {"title": {"page": "10-2 抢夺目标/BEG", "storyGroup": "破碎日冕", "storyType": "主线", "textPath": "obt/main/level_main_10-01_beg"}},
        {"title": {"page": "0-1 坍塌/BEG", "storyGroup": "黑暗时代·上", "storyType": "主线", "textPath": "obt/main/level_main_00-01_beg"}},
        {"title": {"page": "CW-1 漫步/END", "storyGroup": "孤星", "storyType": "支线", "textPath": "activities/act25side/level_act25side_01_end"}},
        {"title": {"page": "小小愿望", "storyGroup": "阿米娅", "storyType": "干员密录", "textPath": "obt/memory/story_amiya_1_1"}},
    ]
    prts_cat, page_map = parse_prts_cargo_catalog(cargo_rows)
    assert prts_cat.total_stories == 4
    main_chs = [c for c in prts_cat.chapters if c.entry_type == "MAINLINE"]
    assert [c.chapter_id for c in main_chs] == ["main_0", "main_10"]
    assert main_chs[1].stories[0].stage_id == "level_main_10-01_beg"
    assert main_chs[1].stories[0].avg_tag == "行动前"
    assert page_map["obt/main/level_main_10-01_beg"] == "10-2 抢夺目标/BEG"

    # 1. When ArknightsGameData mirror works -> ZERO requests to prts.wiki!
    prts_hits = 0

    def _primary_ok(request: httpx.Request) -> httpx.Response:
        nonlocal prts_hits
        url = str(request.url)
        if "prts.wiki" in url:
            prts_hits += 1
        if url.endswith("story_review_table.json"):
            return httpx.Response(200, json=SAMPLE_REVIEW_TABLE)
        if url.endswith(".txt"):
            return httpx.Response(200, text=SAMPLE_AVG_TXT)
        return httpx.Response(404)

    ok_fetcher = ArknightsGameDataFetcher(
        mirrors=("https://mirror.ok",),
        transport=httpx.MockTransport(_primary_ok),
    )
    ok_cat = ok_fetcher.fetch_catalog()
    assert ok_cat.source_mirror == "https://mirror.ok"
    ok_fetcher.download_story_txt("obt/main/level_main_10-01_beg", tmp_path / "ok_scripts")
    assert prts_hits == 0

    # 2. When ALL ArknightsGameData mirrors fail -> seamless PRTS fallback for BOTH catalog & story txt!
    fb_calls: list[str] = []

    def _all_mirrors_down(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        fb_calls.append(url)
        if "mirror.dead" in url:
            return httpx.Response(503, text="down")
        params = dict(request.url.params)
        if params.get("action") == "cargoquery" and params.get("tables") == "story":
            return httpx.Response(200, json={"cargoquery": cargo_rows})
        if params.get("action") == "query" and params.get("titles") == "10-2 抢夺目标/BEG":
            return httpx.Response(
                200,
                json={"query": {"pages": {"1": {"revisions": [{"slots": {"main": {"*": sample_wikitext}}}]}}}},
            )
        return httpx.Response(404)

    fb_fetcher = ArknightsGameDataFetcher(
        mirrors=("https://mirror.dead",),
        transport=httpx.MockTransport(_all_mirrors_down),
    )
    fb_cat = fb_fetcher.fetch_catalog()
    assert fb_cat.source_mirror == PRTS_FALLBACK_MIRROR_LABEL
    assert fb_cat.total_stories == 4

    local_p, downloaded_now = fb_fetcher.download_story_txt("obt/main/level_main_10-01_beg", tmp_path / "fb_scripts")
    assert downloaded_now is True
    assert local_p.is_file()
    parsed = parse_avg_txt(local_p.read_text(encoding="utf-8"), stage_id="level_main_10-01_beg", chapter_id="main_10")
    assert len(parsed) == 2
    assert parsed[0].speaker == "阿米娅"
    assert parsed[0].line_uuid == "level_main_10-01_beg__00000"
