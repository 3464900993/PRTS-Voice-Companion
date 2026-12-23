"""Phase 5 UI smoke tests (PySide6 offscreen) and dual-mode interaction checks."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from arknights_voice.shared.config import AppConfig
from arknights_voice.shared.models import ReviewItem
from arknights_voice.ui.main_app import ArknightsVoiceApp


def _get_qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_pyside6_dual_mode_ui_lifecycle(tmp_path: Path) -> None:
    _get_qapp()
    # Point sample_scripts into temp workbench
    wb = tmp_path / "wb"
    sample_dir = wb / "sample_scripts" / "victoria_demo"
    sample_dir.mkdir(parents=True)
    (sample_dir / "demo.txt").write_text(
        '[name="阿米娅"]博士，早上好。\n[name="凯尔希"]请检查日程。\n',
        encoding="utf-8",
    )
    # Isolate test DB/cache/logs inside tmp_path so pytest never touches real user data_dir
    test_cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    test_cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    ctrl.console._health_timer.stop()

    # Chapter tree loaded sample script
    assert ctrl.console.chapter_tree.topLevelItemCount() == 1
    ch = ctrl.console.chapter_tree.topLevelItem(0)
    assert ch.childCount() == 1

    # Switch rich themes cleanly (including legacy solid fallback)
    for theme in ("originium_blueprint", "yan_ink_wash", "lone_trail_cosmos", "kjerag_frost"):
        ctrl.console.apply_theme(theme)
        ctrl.orb.apply_theme(theme)

    # Ring buffer limit enforced (Feasibility Report §1.1.2)
    assert ctrl.console.log_box.maximumBlockCount() == 5000

    # Floating orb fold / unfold & review drawer item addition
    ctrl.orb.fold_to_edge()
    assert ctrl.orb._folded is True
    ctrl.orb.unfold_from_edge()
    assert ctrl.orb._folded is False

    ctrl.drawer.add_review_item(
        ReviewItem(
            line_uuid="demo__00000",
            stage_id="demo",
            speaker="阿米娅",
            text="博士，早上好。",
            audio_path="",
        )
    )
    assert ctrl.drawer.list_layout.count() >= 2

    # Voice registry search, multi-dimensional filters, single lock/unlock & batch lock/unlock
    ctrl.registry_repo.resolve_or_register("阿米娅", "avg_char_002_amiya", lambda: ctrl.router.assigner.allocate_voice("阿米娅", "avg_char_002_amiya", "female")[0], source="script_exact")
    ctrl.registry_repo.resolve_or_register("银灰", "avg_char_172_svrash", lambda: ctrl.router.assigner.allocate_voice("银灰", "avg_char_172_svrash", "male")[0], source="script_exact")
    ctrl.registry_repo.resolve_or_register("龙门市民", "", lambda: ctrl.router.assigner.allocate_voice("龙门市民", "", "female")[0], source="log_fallback")
    ctrl.console.reload_registry_table()
    assert ctrl.console.reg_table.rowCount() >= 3

    # Search by name
    ctrl.console.reg_search_edit.setText("银灰")
    assert ctrl.console.reg_table.rowCount() == 1
    assert ctrl.console.reg_table.item(0, 1).text() == "银灰"
    ctrl.console._reset_registry_filters()

    # Filter by gender = male
    idx_m = ctrl.console.reg_gender_filter.findData("male")
    ctrl.console.reg_gender_filter.setCurrentIndex(idx_m)
    assert all(
        ctrl.console.classify_voice_gender(ctrl.console._extract_voice_id_from_combo(vc)) == "male"
        for _, _, vc, _ in ctrl.console._reg_row_meta
    )
    ctrl.console._reset_registry_filters()

    # Filter by source = log_fallback
    idx_fb = ctrl.console.reg_source_filter.findData("log_fallback")
    ctrl.console.reg_source_filter.setCurrentIndex(idx_fb)
    assert ctrl.console.reg_table.rowCount() >= 1
    assert all(sid == "" for _, sid, _, _ in ctrl.console._reg_row_meta)
    ctrl.console._reset_registry_filters()

    # Single lock via helper + filter by locked
    ctrl.console._lock_voice_row("阿米娅", "avg_char_002_amiya", "zf_001", 1.02)
    locked = ctrl.registry_repo.get("阿米娅", "avg_char_002_amiya")
    assert locked is not None and locked.source == "user_locked"

    # Batch lock all currently filtered unlocked rows, then batch unlock them
    idx_un = ctrl.console.reg_lock_filter.findData("unlocked")
    ctrl.console.reg_lock_filter.setCurrentIndex(idx_un)
    unlocked_before = ctrl.console.reg_table.rowCount()
    assert unlocked_before >= 2
    ctrl.console.select_all_registry_rows(True)
    locked_cnt = ctrl.console.batch_lock_selected_rows()
    assert locked_cnt == unlocked_before
    assert ctrl.console.reg_table.rowCount() == 0  # All unlocked entries are now locked!

    idx_lk = ctrl.console.reg_lock_filter.findData("locked")
    ctrl.console.reg_lock_filter.setCurrentIndex(idx_lk)
    assert ctrl.console.reg_table.rowCount() >= unlocked_before + 1
    ctrl.console.select_all_registry_rows(True)
    unlocked_cnt = ctrl.console.batch_unlock_selected_rows()
    assert unlocked_cnt >= unlocked_before + 1
    ctrl.console._reset_registry_filters()

    # Diagnostic log tab present, populated on startup, and builds exportable report
    assert ctrl.console.tabs.tabText(ctrl.console.diag_tab_index) == "📋 诊断日志"
    ctrl.console.open_diagnostics_tab()
    assert ctrl.console.tabs.currentIndex() == ctrl.console.diag_tab_index
    report = ctrl.console.build_current_diagnostic_report()
    assert "PRTS 语音伴随引擎 · 诊断日志报告" in report
    assert "硬件探针" in report

    # Thread-safe backend health refresh updates label out of '检测中…' via Qt signal bus
    import time

    # Drain any pending initial 400ms QTimer.singleShot before testing deterministic single probe
    ctrl.console._on_check_backend = lambda: (True, "GPU CUDA · RTX 2060 · 显存 550MB")
    ctrl.console._checking_health = False
    ctrl.console.backend_status_lbl.setText("TTS 后端: 检测中…")
    ctrl.console.refresh_backend_health()
    deadline = time.perf_counter() + 1.5
    while time.perf_counter() < deadline and (
        "在线" not in ctrl.console.backend_status_lbl.text() or ctrl.console._checking_health
    ):
        _get_qapp().processEvents()
        time.sleep(0.02)
    assert "在线" in ctrl.console.backend_status_lbl.text()
    assert ctrl.console._checking_health is False

    # Compact action row height prevents font clipping on 女 / 男 / 🔒锁定 buttons,
    # and high-contrast [ − ] / [ + ] stepper buttons adjust speed cleanly
    assert ctrl.console.reg_table.verticalHeader().defaultSectionSize() >= 36
    assert ctrl.console.reg_table.columnWidth(4) >= 118
    assert ctrl.console.reg_table.columnWidth(6) >= 240
    from PySide6.QtWidgets import QPushButton

    spd_cell = ctrl.console.reg_table.cellWidget(0, 4)
    assert spd_cell is not None
    step_btns = [b for b in spd_cell.findChildren(QPushButton) if b.property("stepper")]
    assert len(step_btns) == 2
    assert {b.text() for b in step_btns} == {"−", "+"}
    spd_sb = ctrl.console._reg_row_meta[0][3]
    val_before = spd_sb.value()
    plus_btn = next(b for b in step_btns if b.text() == "+")
    minus_btn = next(b for b in step_btns if b.text() == "−")
    plus_btn.click()
    assert abs(spd_sb.value() - (val_before + 0.02)) < 1e-4
    minus_btn.click()
    assert abs(spd_sb.value() - val_before) < 1e-4

    # Dual-track AFK cards are clickable end-to-end and toggle selected border property
    assert ctrl.console.radio_batch.isChecked() is True
    assert ctrl.console.card_batch.property("selected") is True
    assert ctrl.console.card_visual.property("selected") is False
    ctrl.console.radio_visual.setChecked(True)
    assert ctrl.console.radio_visual.isChecked() is True
    assert ctrl.console.card_visual.property("selected") is True
    assert ctrl.console.card_batch.property("selected") is False

    # AFK action button state transitions give unmistakable label + running-property feedback
    ctrl.console._set_afk_buttons_state("idle")
    assert ctrl.console.btn_start_afk.isEnabled() is True
    assert ctrl.console.btn_stop_afk.isEnabled() is False
    assert "开始挂机" in ctrl.console.btn_start_afk.text()
    ctrl.console._set_afk_buttons_state("batch_running")
    assert ctrl.console.btn_start_afk.isEnabled() is False
    assert ctrl.console.btn_start_afk.property("running") is True
    assert "挂机运行中" in ctrl.console.btn_start_afk.text()
    assert ctrl.console.btn_stop_afk.isEnabled() is True
    ctrl.console._set_afk_buttons_state("stopping")
    assert ctrl.console.btn_stop_afk.isEnabled() is False
    assert "正在停止" in ctrl.console.btn_stop_afk.text()
    ctrl.console._set_afk_buttons_state("auditing")
    assert ctrl.console.btn_verify_integrity.property("running") is True
    assert "校验中" in ctrl.console.btn_verify_integrity.text()
    ctrl.console._set_afk_buttons_state("idle")

    ctrl.console.close()
    ctrl.orb.close()
    ctrl.drawer.close()
    ctrl.tts_client.close()
    ctrl.db.close()
    ctrl.log_manager.close()


def test_console_close_prompt_background_quit_cancel_and_reopen(tmp_path: Path, monkeypatch) -> None:
    _get_qapp()
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True).save(
        wb / "data" / "config.json"
    )
    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        ctrl.console.show()
        ctrl.orb.show()

        from PySide6.QtGui import QCloseEvent

        class _FakeSpontaneousCloseEvent(QCloseEvent):
            def spontaneous(self) -> bool:
                return True

        # AFK warning appears dynamically in prompt text when running
        ctrl.console._afk_running = True
        assert "正在运行" in ctrl.console._build_close_prompt_text()
        ctrl.console._afk_running = False
        assert "正在运行" not in ctrl.console._build_close_prompt_text()

        quit_calls: list[int] = []
        ctrl.console._on_quit_app = lambda: quit_calls.append(1)

        # 1. Cancel -> stays visible, event ignored, no quit
        monkeypatch.setattr(ctrl.console, "prompt_close_action", lambda: "cancel")
        ev_cancel = _FakeSpontaneousCloseEvent()
        ctrl.console.closeEvent(ev_cancel)
        assert ev_cancel.isAccepted() is False
        assert ctrl.console.isVisible() is True
        assert quit_calls == []

        # 2. Background -> hides console, keeps orb visible, no quit; show_console() restores & resumes timer
        monkeypatch.setattr(ctrl.console, "prompt_close_action", lambda: "background")
        ev_bg = _FakeSpontaneousCloseEvent()
        ctrl.console.closeEvent(ev_bg)
        assert ev_bg.isAccepted() is False
        assert ctrl.console.isVisible() is False
        assert ctrl.orb.isVisible() is True
        assert quit_calls == []

        ctrl.console._on_check_backend = lambda: (True, "ok")
        ctrl.show_console()
        assert ctrl.console.isVisible() is True
        assert ctrl.console._health_timer.isActive() is True
        ctrl.console._health_timer.stop()

        # 3. Quit -> accepts close event and triggers full app quit callback
        monkeypatch.setattr(ctrl.console, "prompt_close_action", lambda: "quit")
        ev_quit = _FakeSpontaneousCloseEvent()
        ctrl.console.closeEvent(ev_quit)
        assert ev_quit.isAccepted() is True
        assert ctrl.console._force_close is True
        assert quit_calls == [1]

        # 4. shutdown_and_quit() is idempotent (safe if triggered twice via aboutToQuit)
        qapp_quit_calls: list[int] = []
        monkeypatch.setattr(QApplication, "quit", lambda *a, **k: qapp_quit_calls.append(1))
        ctrl.shutdown_and_quit()
        ctrl.shutdown_and_quit()
        assert qapp_quit_calls == [1]
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_all_four_art_themes_legacy_fallback_and_registry_pinyin_sort(tmp_path: Path) -> None:
    from PySide6.QtWidgets import QLabel, QPushButton

    from arknights_voice.shared.models import VoiceRegistryEntry
    from arknights_voice.ui.backdrop import THEME_ASSETS_DIR, get_theme_backdrop_pixmap
    from arknights_voice.ui.console_window import HamsterConsoleWindow
    from arknights_voice.ui.theme import DEFAULT_THEME, LEGACY_THEME_FALLBACKS, THEMES, resolve_theme_name

    _get_qapp()
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    # Legacy solid theme in saved config.json MUST auto-migrate cleanly on load
    AppConfig(
        data_dir=str(wb / "data"),
        theme="rhodes_yellow",
        auto_start_local_tts=False,
        l1_warning_acknowledged=True,
    ).save(wb / "data" / "config.json")
    migrated = AppConfig.load(wb / "data" / "config.json")
    assert migrated.theme == "originium_blueprint"
    assert resolve_theme_name("daylight_white") == "kjerag_frost"
    assert resolve_theme_name("babel_red") == "lone_trail_cosmos"
    assert resolve_theme_name("unknown_theme") == DEFAULT_THEME

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        removed_solid = ["rhodes_yellow", "babel_red", "midnight_black", "daylight_white"]
        expected_art = ["originium_blueprint", "yan_ink_wash", "lone_trail_cosmos", "kjerag_frost"]

        combo_keys = [ctrl.console.theme_combo.itemData(i) for i in range(ctrl.console.theme_combo.count())]
        assert combo_keys == expected_art
        for old_key in removed_solid:
            assert old_key not in THEMES
            assert old_key in LEGACY_THEME_FALLBACKS
            assert old_key not in combo_keys

        for key in expected_art:
            assert "（纯色）" not in THEMES[key]["label"]
            if THEMES[key].get("backdrop_kind") == "image":
                assert (THEME_ASSETS_DIR / THEMES[key]["backdrop_image"]).is_file()
            pm = get_theme_backdrop_pixmap(key, 640, 360)
            assert pm is not None and not pm.isNull()
            assert pm.width() == 640 and pm.height() == 360

        # Seed a review item, then switch across all 4 themes and verify semantic styling
        ctrl.drawer.add_review_item(ReviewItem("r_theme", "s1", "阿米娅", "主题切换测试台词。", "a.ogg"))
        ctrl.console._apply_backend_health(True, "GPU CUDA")
        for key in expected_art:
            ctrl.console.apply_theme(key)
            ctrl.orb.apply_theme(key)
            assert THEMES[key]["bg"] in ctrl.console.styleSheet()
            assert THEMES[key]["drawer_bg"] in ctrl.drawer.container.styleSheet()
            assert THEMES[key]["success"] in ctrl.console.backend_status_lbl.styleSheet()

        # Verify Chinese Pinyin -> English A-Z -> Digits -> Symbols ordering in Voice Registry
        sample_names = [
            "12F",
            "W",
            "Castle-3",
            "CONFESS-47",
            "银灰",
            "阿消",
            "阿米娅",
            "阿兰娜",
            "白雪",
            "白金",
            "凯尔希",
            "“暴躁铁皮”",
            "???",
            "2B",
            "Mon3tr",
        ]
        entries = [
            VoiceRegistryEntry(display_name=n, sprite_id="", base_voice_id="zf_001")
            for n in sample_names
        ]
        ordered = [e.display_name for e in HamsterConsoleWindow.sort_registry_entries(entries)]
        # Chinese first (Pinyin order, leading quote stripped for “暴躁铁皮” -> 暴), then English A-Z, then digits, then symbols
        assert ordered.index("阿兰娜") < ordered.index("阿米娅") < ordered.index("阿消")
        assert ordered.index("阿消") < ordered.index("白金") < ordered.index("白雪")
        assert ordered.index("白雪") < ordered.index("“暴躁铁皮”") < ordered.index("凯尔希") < ordered.index("银灰")
        assert ordered.index("银灰") < ordered.index("Castle-3") < ordered.index("CONFESS-47") < ordered.index("Mon3tr") < ordered.index("W")
        assert ordered.index("W") < ordered.index("12F") < ordered.index("2B") < ordered.index("???")

        # Verify crisp Chinese row action buttons (no squished paperclip emoji) & ref_bound state
        ctrl.registry_repo.set_user_lock(
            "阿米娅",
            "char_002_amiya",
            "zf_001",
            ref_audio_path=str(tmp_path / "amiya.wav"),
        )
        ctrl.registry_repo.resolve_or_register(
            "12F",
            "char_009_12fce",
            lambda: ctrl.router.assigner.allocate_voice("12F", "char_009_12fce", "male")[0],
            source="script_exact",
        )
        ctrl.console.reload_registry_table()
        # Chinese 阿米娅 MUST come before digit 12F in live table!
        assert ctrl.console.reg_table.item(0, 1).text() == "阿米娅"
        assert ctrl.console.reg_table.item(1, 1).text() == "12F"
        row0_btns = ctrl.console.reg_table.cellWidget(0, 6).findChildren(QPushButton)
        row1_btns = ctrl.console.reg_table.cellWidget(1, 6).findChildren(QPushButton)
        assert [b.text() for b in row0_btns] == ["女", "男", "✓ 参考音", "锁定", "解锁"]
        assert row0_btns[2].property("ref_bound") is True
        assert [b.text() for b in row1_btns] == ["女", "男", "参考音", "锁定"]
        assert not row1_btns[2].property("ref_bound")

        speaker_labels = [lb for lb in ctrl.drawer.list_widget.findChildren(QLabel) if lb.property("review_speaker")]
        body_labels = [lb for lb in ctrl.drawer.list_widget.findChildren(QLabel) if lb.property("review_body")]
        assert len(speaker_labels) == 1 and speaker_labels[0].styleSheet() == ""
        assert len(body_labels) == 1 and body_labels[0].styleSheet() == ""

        # App icon assets & window icons are wired on console, orb, and drawer
        from PIL import Image
        from arknights_voice.ui.main_app import set_windows_app_user_model_id
        from arknights_voice.ui.theme import APP_ICON_ICO, APP_ICON_PNG, load_app_icon

        assert APP_ICON_ICO.is_file() and APP_ICON_PNG.is_file()
        with Image.open(APP_ICON_ICO) as im:
            ico_sizes = set(im.info.get("sizes", ()))
            assert {(16, 16), (32, 32), (48, 48), (256, 256)}.issubset(ico_sizes)
        assert not load_app_icon().isNull()
        assert not ctrl.console.windowIcon().isNull()
        assert not ctrl.orb.windowIcon().isNull()
        assert not ctrl.drawer.windowIcon().isNull()
        set_windows_app_user_model_id()

        # Desktop shortcut helper creates a valid .lnk pointing at app_icon.ico inside isolated tmp_path
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "create_desktop_shortcut",
            Path(__file__).resolve().parent.parent / "scripts" / "create_desktop_shortcut.py",
        )
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        lnk = mod.create_shortcut(desktop_dir=tmp_path)
        assert lnk.is_file() and lnk.stat().st_size > 200
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_registry_pagination_shared_model_inplace_ops_and_fast_save(tmp_path: Path, monkeypatch) -> None:
    from PySide6.QtWidgets import QPushButton

    from arknights_voice.ui import dialogs

    _get_qapp()
    monkeypatch.setattr(dialogs, "show_info", lambda *_a, **_kw: None)

    wb = tmp_path / "wb_perf"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    AppConfig(
        data_dir=str(wb / "data"),
        theme="yan_ink_wash",
        auto_start_local_tts=False,
        l1_warning_acknowledged=True,
    ).save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        # Insert 125 rows -> 3 pages at default page size 50 (50 + 50 + 25)
        batch = [(f"干员{i:03d}", f"char_{i:03d}_op", "zf_001", 1.0, 0.0, "", "") for i in range(125)]
        ctrl.registry_repo.import_operators_preserve_existing(batch)
        ctrl.console.reload_registry_table()

        assert ctrl.console.reg_table.rowCount() == 50
        assert ctrl.console._reg_total_pages == 3
        assert ctrl.console._reg_current_page == 1
        assert "第 1 / 3 页" in ctrl.console.reg_page_info_lbl.text()
        assert not ctrl.console.btn_reg_page_prev.isEnabled()
        assert ctrl.console.btn_reg_page_next.isEnabled()

        # Shared QStandardItemModel across rows; custom voice_id does NOT mutate shared model
        vc0 = ctrl.console._reg_row_meta[0][2]
        vc1 = ctrl.console._reg_row_meta[1][2]
        assert vc0.model() is vc1.model()
        base_model_count = vc0.model().rowCount()
        ctrl.console._lock_voice_row("干员000", "char_000_op", "prts_custom_minimax_01", 1.04)
        assert vc0.model().rowCount() == base_model_count

        # In-place lock MUST keep the exact same combo widget instance (no full table rebuild!)
        assert ctrl.console._reg_row_meta[0][2] is vc0
        assert ctrl.console._extract_voice_id_from_combo(vc0) == "prts_custom_minimax_01"
        assert "🔒锁" in ctrl.console.reg_table.item(0, 5).text()
        row0_btns = [b.text() for b in ctrl.console.reg_table.cellWidget(0, 6).findChildren(QPushButton)]
        assert "解锁" in row0_btns

        # In-place unlock MUST also preserve widget instance and remove 解锁 button
        ctrl.console._unlock_voice_row("干员000", "char_000_op")
        assert ctrl.console._reg_row_meta[0][2] is vc0
        assert "script_exact" in ctrl.console.reg_table.item(0, 5).text()
        row0_btns_after = [b.text() for b in ctrl.console.reg_table.cellWidget(0, 6).findChildren(QPushButton)]
        assert "解锁" not in row0_btns_after

        # Pagination navigation works across pages & page size switching
        ctrl.console.set_registry_page(3)
        assert ctrl.console._reg_current_page == 3
        assert ctrl.console.reg_table.rowCount() == 25
        assert not ctrl.console.btn_reg_page_next.isEnabled()

        # Search searches across ALL 125 entries and resets to page 1
        ctrl.console.reg_search_edit.setText("干员120")
        ctrl.console._on_reg_filter_changed()
        assert ctrl.console._reg_current_page == 1
        assert ctrl.console.reg_table.rowCount() == 1
        assert ctrl.console.reg_table.item(0, 1).text() == "干员120"
        ctrl.console._reset_registry_filters()
        assert ctrl.console.reg_table.rowCount() == 50

        # Saving orb opacity when theme & protocol are unchanged MUST NOT call apply_theme or reload_registry_table
        theme_calls = 0
        reload_calls = 0
        orig_apply = ctrl.console.apply_theme
        orig_reload = ctrl.console.reload_registry_table

        def _spy_apply(t: str) -> None:
            nonlocal theme_calls
            theme_calls += 1
            orig_apply(t)

        def _spy_reload() -> None:
            nonlocal reload_calls
            reload_calls += 1
            orig_reload()

        monkeypatch.setattr(ctrl.console, "apply_theme", _spy_apply)
        monkeypatch.setattr(ctrl.console, "reload_registry_table", _spy_reload)

        ctrl.console.opacity_slider.setValue(72)
        ctrl.console._handle_save_settings()
        assert theme_calls == 0
        assert reload_calls == 0
        assert abs(ctrl.config.overlay_opacity - 0.72) < 1e-6

        # Deleting a row on page 1 refreshes smoothly and decrements total count to 124
        deleted, _ = ctrl.console.delete_registry_rows_direct([("干员000", "char_000_op")])
        assert deleted == 1
        assert ctrl.console._reg_total_count == 124
        assert ctrl.console.reg_table.rowCount() == 50
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()
