"""Tests for Text/Voice Tree single & batch deletion and editable Log stage line dialog."""
from __future__ import annotations

import io
from pathlib import Path
import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QInputDialog
import soundfile as sf

from arknights_voice.script_parser.remote_catalog import parse_story_review_table, resolve_local_script_path
from arknights_voice.shared.config import AppConfig
from arknights_voice.shared.models import CacheStatus, SynthesisResult
from arknights_voice.ui import dialogs
from arknights_voice.ui.log_stage_dialog import LogStageLinesDialog
from arknights_voice.ui.main_app import ArknightsVoiceApp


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
            },
            {
                "storyId": "main_10_10-1_end",
                "storyCode": "10-1",
                "storyName": "阴云",
                "avgTag": "行动后",
                "storyTxt": "obt/main/level_main_10-01_end",
                "storySort": 2,
            },
        ],
    }
}

SAMPLE_AVG_TXT = '[name="阿米娅"]博士，我们已经进入伦蒂尼姆外围。\n[name="推进之王"]跟紧我，别掉队。\n'


def _make_ogg_bytes() -> bytes:
    buf = io.BytesIO()
    sf.write(buf, np.zeros(2400, dtype=np.float32), 24000, format="OGG", subtype="VORBIS")
    return buf.getvalue()


class _ToggleableTtsClient:
    def __init__(self, online: bool = True) -> None:
        self.online = online
        self._ogg = _make_ogg_bytes()
        self.calls: list[str] = []

    def synthesize(self, req, priority: bool = False) -> SynthesisResult:
        self.calls.append(req.text)
        if not self.online:
            raise ConnectionError("TTS backend offline")
        return SynthesisResult(task_id=req.task_id, audio_bytes=self._ogg, duration_ms=100, sample_rate=24000)

    def close(self) -> None:
        pass


def _setup_app(tmp_path: Path) -> ArknightsVoiceApp:
    QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")
    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    ctrl.console._health_timer.stop()
    return ctrl


def _write_remote_stage(ctrl: ArknightsVoiceApp, story_txt: str) -> Path:
    p = resolve_local_script_path(ctrl.remote_scripts_dir, story_txt)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(SAMPLE_AVG_TXT, encoding="utf-8")
    return p


def test_text_tree_single_and_batch_delete_with_confirmation(tmp_path: Path, monkeypatch) -> None:
    ctrl = _setup_app(tmp_path)
    ogg_bytes = _make_ogg_bytes()
    try:
        p1 = _write_remote_stage(ctrl, "obt/main/level_main_10-01_beg")
        p2 = _write_remote_stage(ctrl, "obt/main/level_main_10-01_end")
        # Also create cached audio for stage 1 -> deleting text MUST NOT delete cached audio
        rec1 = ctrl.cache_store.save_synthesized_audio(
            line_uuid="level_main_10-01_beg__00000",
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="博士，我们已经进入伦蒂尼姆外围。",
            content_hash="h1",
            audio_bytes=ogg_bytes,
        )
        audio_abs = ctrl.cache_store.resolve_audio_path(rec1.audio_path)
        assert audio_abs.is_file()

        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        assert ctrl.console._stage_tree_items["level_main_10-01_beg"].text(1).startswith("📄 已下载")
        assert ctrl.console._stage_tree_items["level_main_10-01_end"].text(1).startswith("📄 已下载")

        # 1. Cancel confirmation -> nothing deleted
        monkeypatch.setattr(dialogs, "ask_confirm", lambda *a, **k: False)
        ctrl.console.tree_tabs.setCurrentIndex(0)
        ctrl.console._stage_tree_items["level_main_10-01_beg"].setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._handle_delete_checked_tree_items()
        assert p1.is_file() and p2.is_file()

        # 2. Confirm single stage deletion -> p1 removed, cache .ogg untouched, status reverts to ☁️ 未下载
        monkeypatch.setattr(dialogs, "ask_confirm", lambda *a, **k: True)
        st1_info = ctrl.console._stage_tree_items["level_main_10-01_beg"].data(0, Qt.ItemDataRole.UserRole)
        deleted = ctrl.console._confirm_and_delete_text_stages([st1_info], scope_title="10-1 行动前")
        assert deleted == 1
        assert not p1.is_file()
        assert p2.is_file()
        assert audio_abs.is_file()  # Audio untouched!
        assert ctrl.console._stage_tree_items["level_main_10-01_beg"].text(1) == "☁️ 未下载"

        # 3. Batch delete checked in Text Tree -> removes p2
        ctrl.console.tree_tabs.setCurrentIndex(0)
        ctrl.console._stage_tree_items["level_main_10-01_end"].setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._handle_delete_checked_tree_items()
        assert not p2.is_file()
        assert ctrl.console._stage_tree_items["level_main_10-01_end"].text(1) == "☁️ 未下载"
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()



def test_voice_tree_single_and_batch_delete_official_and_log_stages(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = _setup_app(tmp_path)
    ogg_bytes = _make_ogg_bytes()
    try:
        p1 = _write_remote_stage(ctrl, "obt/main/level_main_10-01_beg")
        p2 = _write_remote_stage(ctrl, "obt/main/level_main_10-01_end")

        r_off1 = ctrl.cache_store.save_synthesized_audio(
            line_uuid="level_main_10-01_beg__00000",
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="博士，我们已经进入伦蒂尼姆外围。",
            content_hash="h1",
            audio_bytes=ogg_bytes,
        )
        r_off2 = ctrl.cache_store.save_synthesized_audio(
            line_uuid="level_main_10-01_end__00000",
            stage_id="level_main_10-01_end",
            chapter_id="main_10",
            line_index=0,
            speaker_norm="推进之王",
            text_norm="跟紧我，别掉队。",
            content_hash="h2",
            audio_bytes=ogg_bytes,
        )
        r_log1 = ctrl.cache_store.save_synthesized_audio(
            line_uuid="log_line_1",
            stage_id="log_cap_1",
            chapter_id="log_visual",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="捕获一句。",
            content_hash="hl1",
            audio_bytes=ogg_bytes,
        )
        r_log2 = ctrl.cache_store.save_synthesized_audio(
            line_uuid="log_line_2",
            stage_id="log_cap_2",
            chapter_id="log_visual",
            line_index=0,
            speaker_norm="凯尔希",
            text_norm="捕获二句。",
            content_hash="hl2",
            audio_bytes=ogg_bytes,
        )
        ctrl.cache_store.set_stage_alias("log_cap_1", "新活动 第1关")
        ctrl.cache_store.set_stage_alias("log_cap_2", "新活动 第2关")
        folder = ctrl.cache_store.create_log_folder("新活动合集")
        ctrl.cache_store.move_log_tree_item("stage", "log_cap_1", folder.folder_id, 0, ["log_cap_1", "log_cap_2"])

        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        # Checking a Log capture item MUST NOT leak into Track 1 batch AFK _collect_checked_stages()
        ctrl.console.tree_tabs.setCurrentIndex(1)
        ctrl.console._extra_voice_tree_items["log_cap_1"].setCheckState(0, Qt.CheckState.Checked)
        assert ctrl.console._collect_checked_stages() == []
        assert ctrl.console._collect_checked_extra_stages() == ["log_cap_1"]

        # 1. Cancel confirmation -> nothing deleted
        monkeypatch.setattr(dialogs, "ask_confirm", lambda *a, **k: False)
        ctrl.console._handle_delete_checked_tree_items()
        assert ctrl.cache_store.resolve_audio_path(r_log1.audio_path).is_file()

        # 2. Confirm single delete of official stage voice cache -> .ogg & DB removed, .txt preserved!
        monkeypatch.setattr(dialogs, "ask_confirm", lambda *a, **k: True)
        st1_info = ctrl.console._voice_tree_items["level_main_10-01_beg"].data(0, Qt.ItemDataRole.UserRole)
        rows, files = ctrl.console._confirm_and_delete_voice_stages([st1_info], [])
        assert rows == 1 and files == 1
        assert not ctrl.cache_store.resolve_audio_path(r_off1.audio_path).is_file()
        assert p1.is_file()  # Script text preserved!
        assert ctrl.console._voice_tree_items["level_main_10-01_beg"].text(1) == "⚪ 未配音 (0/2句)"

        # 3. Batch delete both official stage 2 + Log stage 1 & 2 from Voice Tree
        ctrl.console.tree_tabs.setCurrentIndex(1)
        ctrl.console._voice_tree_items["level_main_10-01_end"].setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._extra_voice_tree_items["log_cap_1"].setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._extra_voice_tree_items["log_cap_2"].setCheckState(0, Qt.CheckState.Checked)
        ctrl.console._handle_delete_checked_tree_items()
        app.processEvents()

        assert not ctrl.cache_store.resolve_audio_path(r_off2.audio_path).is_file()
        assert not ctrl.cache_store.resolve_audio_path(r_log1.audio_path).is_file()
        assert not ctrl.cache_store.resolve_audio_path(r_log2.audio_path).is_file()
        assert p2.is_file()
        assert "log_cap_1" not in ctrl.console._extra_voice_tree_items
        assert "log_cap_2" not in ctrl.console._extra_voice_tree_items
        # Alias & layout metadata cleaned for deleted Log stages, while user folder survives safely
        assert ctrl.cache_store.get_stage_alias("log_cap_1") is None
        assert ctrl.cache_store.get_log_folder(folder.folder_id) is not None
        assert ctrl.drawer.stage_combo.findData("log_cap_1") < 0

        # 4. Deleting while AFK is running MUST be blocked
        info_msgs: list[str] = []
        monkeypatch.setattr(dialogs, "show_info", lambda _p, _t, m, **k: info_msgs.append(m))
        ctrl.console._afk_running = True
        ctrl.console._handle_delete_checked_tree_items()
        assert info_msgs and "停止" in info_msgs[-1]
        ctrl.console._afk_running = False
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()



def test_log_stage_editor_add_edit_delete_and_official_readonly(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = _setup_app(tmp_path)
    fake_tts = _ToggleableTtsClient(online=True)
    ctrl.tts_client.close()
    ctrl.tts_client = fake_tts  # type: ignore[assignment]
    ogg_bytes = _make_ogg_bytes()

    def _wait_synth(dlg: LogStageLinesDialog, timeout_s: float = 3.0) -> None:
        t0 = time.perf_counter()
        while dlg._synthesizing and (time.perf_counter() - t0) < timeout_s:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

    try:
        # Seed a Log capture stage with 2 lines
        r0 = ctrl.cache_store.save_synthesized_audio(
            line_uuid="log_seed_0",
            stage_id="log_cap_edit",
            chapter_id="log_visual",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="第一句原始台词。",
            content_hash="hs0",
            audio_bytes=ogg_bytes,
        )
        ctrl.cache_store.save_synthesized_audio(
            line_uuid="log_seed_1",
            stage_id="log_cap_edit",
            chapter_id="log_visual",
            line_index=1,
            speaker_norm="凯尔希",
            text_norm="第二句原始台词。",
            content_hash="hs1",
            audio_bytes=ogg_bytes,
        )
        ctrl.console.reload_voice_tree()

        dlg = ctrl.console.open_log_stage_dialog("log_cap_edit")
        try:
            assert dlg.table.rowCount() == 2

            # 1. Add a line inserted after line_index=0 -> becomes index 1, auto-synthesizes .ogg!
            added = dlg.add_line("博士", "插入在中间的台词。", insert_after_index=0, auto_synthesize=True)
            _wait_synth(dlg)
            recs = ctrl.cache_store.get_stage_lines("log_cap_edit", only_done=False)
            assert [r.text_norm for r in recs] == ["第一句原始台词。", "插入在中间的台词。", "第二句原始台词。"]
            added_rec = ctrl.cache_store.get_by_uuid(added.line_uuid)
            assert added_rec is not None and added_rec.status == CacheStatus.DONE
            assert ctrl.cache_store.resolve_audio_path(added_rec.audio_path).is_file()

            # 2. Edit line 0 -> old .ogg replaced, fresh .ogg synthesized!
            old_audio_path = ctrl.cache_store.resolve_audio_path(r0.audio_path)
            assert old_audio_path.is_file()
            edited_rec, changed = dlg.edit_line("log_seed_0", "能天使", "修改后的第一句！", auto_synthesize=True)
            assert changed is True
            _wait_synth(dlg)
            reloaded0 = ctrl.cache_store.get_by_uuid("log_seed_0")
            assert reloaded0 is not None
            assert reloaded0.speaker_norm == "能天使"
            assert reloaded0.text_norm == "修改后的第一句!"
            assert reloaded0.status == CacheStatus.DONE
            assert ctrl.cache_store.resolve_audio_path(reloaded0.audio_path).is_file()

            # 3. Add line while TTS backend is OFFLINE -> preserved as PENDING, visible in Voice Tree as 待补合成, then re-synthesized!
            fake_tts.online = False
            monkeypatch.setattr(dialogs, "show_warning", lambda *a, **k: None)
            pending_rec = dlg.add_line("", "离线添加的旁白。", auto_synthesize=True)
            _wait_synth(dlg)
            p_db = ctrl.cache_store.get_by_uuid(pending_rec.line_uuid)
            assert p_db is not None and p_db.status == CacheStatus.PENDING
            assert "待补合成" in ctrl.console._extra_voice_tree_items["log_cap_edit"].text(1)
            assert dlg.btn_synth_pending.isEnabled()

            # Bring TTS back online and synthesize pending
            fake_tts.online = True
            dlg._handle_synth_pending_clicked()
            _wait_synth(dlg)
            p_db2 = ctrl.cache_store.get_by_uuid(pending_rec.line_uuid)
            assert p_db2 is not None and p_db2.status == CacheStatus.DONE
            assert ctrl.console._extra_voice_tree_items["log_cap_edit"].text(1) == "🟢 已缓存 (4句)"

            # 4. Single delete + batch delete with reindexing and .ogg file cleanup
            assert dlg.table.rowCount() == 4
            # Single delete row 1 (inserted line)
            del_rows, del_files = dlg.delete_lines([added.line_uuid])
            assert del_rows == 1 and del_files == 1
            assert dlg.table.rowCount() == 3

            # Batch delete rows 0 and 2 via checkbox selection + confirmed dialog
            monkeypatch.setattr(dialogs, "ask_confirm", lambda *a, **k: True)
            dlg.table.item(0, 0).setCheckState(Qt.CheckState.Checked)
            dlg.table.item(2, 0).setCheckState(Qt.CheckState.Checked)
            dlg._handle_batch_delete_clicked()
            remaining = ctrl.cache_store.get_stage_lines("log_cap_edit", only_done=False)
            assert len(remaining) == 1
            assert remaining[0].line_uuid == "log_seed_1"
            assert remaining[0].line_index == 0  # Cleanly reindexed!
            assert ctrl.console._extra_voice_tree_items["log_cap_edit"].text(1) == "🟢 已缓存 (1句)"
        finally:
            dlg.close()

        # 5. Official ArknightsGameData stage double-click MUST NOT open LogStageLinesDialog (read-only)
        _write_remote_stage(ctrl, "obt/main/level_main_10-01_beg")
        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        opened_editable = False
        orig_open = ctrl.console.open_log_stage_dialog

        def _spy_open(sid: str):
            nonlocal opened_editable
            opened_editable = True
            return orig_open(sid)

        monkeypatch.setattr(ctrl.console, "open_log_stage_dialog", _spy_open)
        from PySide6.QtWidgets import QDialog

        monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.DialogCode.Accepted)
        official_item = ctrl.console._voice_tree_items["level_main_10-01_beg"]
        ctrl.console._on_voice_tree_double_clicked(official_item, 0)
        assert opened_editable is False
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()



def test_log_line_position_reorder_and_positional_insert(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = _setup_app(tmp_path)
    fake_tts = _ToggleableTtsClient(online=True)
    ctrl.tts_client.close()
    ctrl.tts_client = fake_tts  # type: ignore[assignment]
    ogg_bytes = _make_ogg_bytes()

    try:
        # Seed 6 lines with legacy gapped/duplicate line_index values to verify self-healing too!
        seed_specs = [
            ("uA", 0, "A"),
            ("uB", 0, "B"),
            ("uC", 3, "C"),
            ("uD", 5, "D"),
            ("uE", 8, "E"),
            ("uF", 12, "F"),
        ]
        for uid, lidx, label in seed_specs:
            ctrl.cache_store.save_synthesized_audio(
                line_uuid=uid,
                stage_id="log_cap_pos",
                chapter_id="log_visual",
                line_index=lidx,
                speaker_norm="阿米娅",
                text_norm=f"台词{label}",
                content_hash=f"h_{uid}",
                audio_bytes=ogg_bytes,
            )

        dlg = ctrl.console.open_log_stage_dialog("log_cap_pos")
        try:
            def _order() -> list[tuple[int, str]]:
                recs = ctrl.cache_store.get_stage_lines("log_cap_pos", only_done=False)
                return [(r.line_index, r.line_uuid) for r in recs]

            # 1. Move #5 (uE) -> #2 (forward move): B,C,D shift down to 3,4,5; F stays 6; ZERO TTS calls!
            assert dlg.move_line("uE", 2) == 2
            assert _order() == [(0, "uA"), (1, "uE"), (2, "uB"), (3, "uC"), (4, "uD"), (5, "uF")]
            assert fake_tts.calls == []

            # 2. Move #2 (uE) -> #5 (backward move): B,C,D backfill to 2,3,4; uE lands at 5; F stays 6!
            assert dlg.move_line("uE", 5) == 5
            assert _order() == [(0, "uA"), (1, "uB"), (2, "uC"), (3, "uD"), (4, "uE"), (5, "uF")]

            # 3. Out-of-bounds clamping: move uA -> 999 lands at 6; move uA -> 0 lands at 1
            assert dlg.move_line("uA", 999) == 6
            assert _order() == [(0, "uB"), (1, "uC"), (2, "uD"), (3, "uE"), (4, "uF"), (5, "uA")]
            assert dlg.move_line("uA", 0) == 1
            assert _order() == [(0, "uA"), (1, "uB"), (2, "uC"), (3, "uD"), (4, "uE"), (5, "uF")]

            # 4. Inline '#' column edit: invalid text reverts safely; valid number moves cleanly on next tick
            num_item_row1 = dlg.table.item(1, 1)
            assert num_item_row1 is not None
            assert bool(num_item_row1.flags() & Qt.ItemFlag.ItemIsEditable)
            assert not bool(dlg.table.item(1, 4).flags() & Qt.ItemFlag.ItemIsEditable)

            num_item_row1.setText("not_a_num")
            app.processEvents()
            assert dlg.table.item(1, 1).text() == "002"

            dlg.table.item(4, 1).setText("2")  # Move row 4 (#5 uE) -> #2 via inline cell edit
            app.processEvents()
            assert _order() == [(0, "uA"), (1, "uE"), (2, "uB"), (3, "uC"), (4, "uD"), (5, "uF")]
            assert [dlg.table.item(i, 1).text() for i in range(6)] == ["001", "002", "003", "004", "005", "006"]

            # 5. Edit ONLY position via edit_line -> moves without triggering TTS re-synthesis!
            _, changed = dlg.edit_line("uE", "阿米娅", "台词E", target_position=5, auto_synthesize=True)
            assert changed is False
            assert fake_tts.calls == []
            assert _order() == [(0, "uA"), (1, "uB"), (2, "uC"), (3, "uD"), (4, "uE"), (5, "uF")]

            # 6. Positional add: insert at #1 (head), #4 (middle), and #9 (tail) -> always contiguous 0..N-1
            r_head = dlg.add_line("博士", "最前面一句", insert_position=1, auto_synthesize=False)
            assert r_head.line_index == 0
            r_mid = dlg.add_line("博士", "第四位一句", insert_position=4, auto_synthesize=False)
            assert r_mid.line_index == 3
            r_tail = dlg.add_line("博士", "最后面一句", insert_position=9, auto_synthesize=False)
            assert r_tail.line_index == 8

            final_recs = ctrl.cache_store.get_stage_lines("log_cap_pos", only_done=False)
            assert [r.line_index for r in final_recs] == list(range(9))
            assert [r.line_uuid for r in final_recs] == [
                r_head.line_uuid,
                "uA",
                "uB",
                r_mid.line_uuid,
                "uC",
                "uD",
                "uE",
                "uF",
                r_tail.line_uuid,
            ]
        finally:
            dlg.close()
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_dialogs_use_chinese_buttons_without_translator() -> None:
    app = QApplication.instance() or QApplication([])
    confirm_box = dialogs.build_confirm_box(None, "确认删除语音缓存", "确定删除？")
    try:
        btn_texts = [b.text() for b in confirm_box.buttons()]
        assert set(btn_texts) == {"确认", "取消"}
        assert "Yes" not in btn_texts and "No" not in btn_texts
    finally:
        confirm_box.close()

    input_dlg = dialogs.build_text_input_dialog(None, "新建 Log 捕获文件夹", "请输入新文件夹名称：")
    try:
        input_dlg.setOption(QInputDialog.InputDialogOption.NoButtons, False)
        input_dlg.show()
        app.processEvents()
        assert input_dlg.okButtonText() == "确认"
        assert input_dlg.cancelButtonText() == "取消"
        button_boxes = input_dlg.findChildren(QDialogButtonBox)
        assert button_boxes
        input_btn_texts = [b.text() for b in button_boxes[0].buttons()]
        assert set(input_btn_texts) == {"确认", "取消"}
        assert "OK" not in input_btn_texts and "Cancel" not in input_btn_texts
    finally:
        input_dlg.close()

    notice_box = dialogs.build_notice_box(None, "提示", "操作完成。")
    try:
        notice_texts = [b.text() for b in notice_box.buttons()]
        assert notice_texts == ["确认"]
    finally:
        notice_box.close()


def test_masthead_two_row_no_overlap_on_resize(tmp_path: Path) -> None:
    app = QApplication.instance() or QApplication([])
    ctrl = _setup_app(tmp_path)
    try:
        ctrl.console.apply_theme("yan_ink_wash")
        ctrl.console.gpu_badge_lbl.setText("🖥️ NVIDIA GeForce RTX 2060 (6GB)")
        long_status = "云端 minimax · speech-2.8-hd · 超长自定义接入状态测试文本验证不重叠"
        ctrl.console._apply_backend_health(True, long_status)
        ctrl.console.show()

        for width, height in ((980, 660), (1040, 700), (1280, 800)):
            ctrl.console.resize(width, height)
            app.processEvents()

            widgets = [
                ctrl.console.brand_lbl,
                ctrl.console.watermark_lbl,
                ctrl.console.gpu_badge_lbl,
                ctrl.console.backend_status_lbl,
                ctrl.console.btn_start_backend,
            ]
            rects = [w.geometry() for w in widgets]
            for w, r in zip(widgets, rects):
                assert r.width() > 0 and r.height() > 0, f"zero rect for {w}: {r}"

            # Zero pairwise overlap between any masthead widgets at any window size
            for i in range(len(rects)):
                for j in range(i + 1, len(rects)):
                    assert not rects[i].intersects(rects[j]), (
                        f"Overlap at {width}x{height}: {widgets[i]} {rects[i]} vs {widgets[j]} {rects[j]}"
                    )

            # Brand & watermark sit cleanly on row 1, above GPU/backend/button on row 2
            assert ctrl.console.watermark_lbl.geometry().bottom() < ctrl.console.gpu_badge_lbl.geometry().top()
            # Full untruncated backend text remains intact for diagnostic reports
            assert long_status in ctrl.console.backend_status_lbl.text()
            # Watermark is not clipped narrower than its styled sizeHint
            assert ctrl.console.watermark_lbl.width() >= ctrl.console.watermark_lbl.sizeHint().width()
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_voice_detail_dialogs_line_audition(tmp_path: Path) -> None:
    import threading
    from PySide6.QtWidgets import QAbstractItemView
    from arknights_voice.script_parser.loader import load_stage_lines
    from arknights_voice.ui.official_stage_dialog import OfficialStageVoiceDialog

    app = QApplication.instance() or QApplication([])
    ctrl = _setup_app(tmp_path)
    ogg_bytes = _make_ogg_bytes()

    played_calls: list[tuple[Path, object]] = []
    stop_count = 0

    def _spy_play(path: Path, on_done=None) -> None:
        played_calls.append((path, on_done))
        # Verify real audio decoding through headless SingleChannelAudioPlayer
        ctrl.player.play_file(path, on_finished=None)

    def _spy_stop() -> None:
        nonlocal stop_count
        stop_count += 1
        ctrl.player.stop()

    ctrl.console._on_play_audio = _spy_play
    ctrl.console._on_stop_audio = _spy_stop

    try:
        # 1. Official stage dialog: strictly read-only, speaker button ONLY on voiced lines
        script_path = _write_remote_stage(ctrl, "obt/main/level_main_10-01_beg")
        catalog = parse_story_review_table(SAMPLE_REVIEW_TABLE, source_mirror="https://mock")
        ctrl.console._on_remote_catalog_fetched(True, "ok", catalog)

        info = ctrl.console._voice_tree_items["level_main_10-01_beg"].data(0, Qt.ItemDataRole.UserRole)
        parsed_lines = load_stage_lines(info)
        assert len(parsed_lines) == 2

        # Seed valid audio for line 1 ONLY; leave line 2 unvoiced
        ctrl.cache_store.save_synthesized_audio(
            line_uuid=parsed_lines[0].line_uuid,
            stage_id="level_main_10-01_beg",
            chapter_id="main_10",
            line_index=0,
            speaker_norm=parsed_lines[0].speaker,
            text_norm=parsed_lines[0].text,
            content_hash="h_official_1",
            audio_bytes=ogg_bytes,
        )

        odlg = ctrl.console.open_official_stage_dialog(info)
        assert isinstance(odlg, OfficialStageVoiceDialog)
        try:
            assert odlg.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
            assert odlg.table.rowCount() == 2
            uid0, uid1 = parsed_lines[0].line_uuid, parsed_lines[1].line_uuid
            assert uid0 in odlg._play_buttons
            assert uid1 not in odlg._play_buttons
            assert odlg.table.item(1, 4).text() == "—"

            # Click speaker on line 1 -> starts playback, icon switches to ⏹
            odlg._play_buttons[uid0].click()
            app.processEvents()
            assert len(played_calls) == 1
            assert played_calls[0][0].is_file()
            assert odlg._play_buttons[uid0].text() == "⏹"
            assert odlg._playing_uuid == uid0

            # Click same button again -> stops playback, resets to 🔊
            odlg._play_buttons[uid0].click()
            app.processEvents()
            assert stop_count == 1
            assert odlg._play_buttons[uid0].text() == "🔊"
            assert odlg._playing_uuid == ""

            # Play again and simulate natural playback finish from worker thread
            odlg._play_buttons[uid0].click()
            app.processEvents()
            assert len(played_calls) == 2
            cb = played_calls[1][1]
            assert callable(cb)
            t = threading.Thread(target=cb)
            t.start()
            t.join()
            app.processEvents()
            assert odlg._play_buttons[uid0].text() == "🔊"
            assert odlg._playing_uuid == ""

            # Play again and close dialog -> must auto-stop playback
            odlg._play_buttons[uid0].click()
            app.processEvents()
            prev_stops = stop_count
            odlg.accept()
            app.processEvents()
            assert stop_count == prev_stops + 1
        finally:
            odlg.close()

        # 2. Log capture dialog: speaker button on voiced rows only, supports track switching & auto-stop
        ctrl.cache_store.save_synthesized_audio(
            line_uuid="log_aud_1",
            stage_id="log_cap_aud",
            chapter_id="log_visual",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="第一句已配音台词。",
            content_hash="ha1",
            audio_bytes=ogg_bytes,
        )
        ctrl.cache_store.save_synthesized_audio(
            line_uuid="log_aud_2",
            stage_id="log_cap_aud",
            chapter_id="log_visual",
            line_index=1,
            speaker_norm="凯尔希",
            text_norm="第二句已配音台词。",
            content_hash="ha2",
            audio_bytes=ogg_bytes,
        )
        rec_pending = ctrl.cache_store.add_manual_log_line(
            stage_id="log_cap_aud",
            speaker_norm="博士",
            text_norm="第三句未配音台词。",
        )

        ldlg = ctrl.console.open_log_stage_dialog("log_cap_aud")
        try:
            assert "log_aud_1" in ldlg._play_buttons
            assert "log_aud_2" in ldlg._play_buttons
            assert rec_pending.line_uuid not in ldlg._play_buttons

            # Play line 1 -> switch directly to line 2 -> line 1 resets, line 2 plays
            ldlg._play_buttons["log_aud_1"].click()
            app.processEvents()
            assert ldlg._play_buttons["log_aud_1"].text() == "⏹"
            assert ldlg._playing_uuid == "log_aud_1"

            ldlg._play_buttons["log_aud_2"].click()
            app.processEvents()
            assert ldlg._play_buttons["log_aud_1"].text() == "🔊"
            assert ldlg._play_buttons["log_aud_2"].text() == "⏹"
            assert ldlg._playing_uuid == "log_aud_2"
            assert played_calls[-1][0] == ldlg._audio_paths["log_aud_2"]

            # Closing Log dialog while playing stops audio
            prev_stops = stop_count
            ldlg.close()
            app.processEvents()
            assert stop_count == prev_stops + 1
        finally:
            ldlg.close()
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


