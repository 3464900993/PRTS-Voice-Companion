"""Unified main application controller tying dual UI modes, workers, and TTS backend together."""
from __future__ import annotations

from pathlib import Path
import sys
import threading
from typing import Callable

from PySide6.QtWidgets import QApplication

from arknights_voice.afk.batch_worker import BatchAfkWorker, BatchProgress
from arknights_voice.afk.visual_afk_worker import VisualAfkStats, VisualAfkWorker
from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.playback.companion_engine import CompanionEngine
from arknights_voice.playback.cursor_matcher import CursorCacheMatcher
from arknights_voice.routing.local_voice_scanner import LocalVoiceLibraryIndex
from arknights_voice.routing.prts_metadata import PrtsMetadataClient, PrtsMetadataStore
from arknights_voice.routing.remote_ref_audio import RemoteRefAudioFetcher
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.routing.vlm_stub import InternVlSubprocessAnalyzer
from arknights_voice.script_parser.loader import ScriptLineCountCache, StageScriptInfo, load_stage_lines
from arknights_voice.script_parser.remote_catalog import (
    ArknightsGameDataFetcher,
    save_remote_catalog,
)
from arknights_voice.shared.config import DEFAULT_WORKBENCH, AppConfig
from arknights_voice.shared.hardware import probe_hardware
from arknights_voice.shared.logging_setup import DiagnosticLogManager, get_logger
from arknights_voice.shared.models import ReviewItem, SceneKind, StoryLine, SynthesisRequest
from arknights_voice.shared.normalize import compute_content_hash, render_text_for_tts
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.integrity import IntegrityAuditReport, audit_stages_integrity
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.tts_client.client import (
    TTS_PROTOCOL_SPECS,
    TtsHttpClient,
    parse_volcengine_credentials,
)
from arknights_voice.tts_client.voice_cloner import (
    clone_voice_for_protocol,
    get_voice_clone_spec,
    resolve_clone_protocol,
)
from arknights_voice.ui import dialogs
from arknights_voice.ui.backend_launcher import LocalTtsBackendSupervisor
from arknights_voice.ui.bus import AppEventBus
from arknights_voice.ui.console_window import HamsterConsoleWindow
from arknights_voice.ui.floating_ball import FloatingCompanionOrb
from arknights_voice.ui.review_drawer import ReviewDrawer
from arknights_voice.ui.theme import APP_ICON_ICO, load_app_icon
from arknights_voice.ui.win_taskbar import (
    apply_window_taskbar_identity,
    build_relaunch_command,
    set_process_app_user_model_id,
)
from arknights_voice.vision.capture import ScreenCapturer
from arknights_voice.vision.dialog_watcher import NormalDialogWatcher
from arknights_voice.vision.log_scraper import LogVisualScraper
from arknights_voice.vision.ocr_engine import PaddleOcrEngine


class ArknightsVoiceApp:
    """Top-level controller wiring Main Process components without leaking AI weights into UI."""

    def __init__(self, workbench_dir: Path | None = None, headless_audio: bool = False) -> None:
        self.workbench_dir = Path(workbench_dir or DEFAULT_WORKBENCH)
        self.config_path = self.workbench_dir / "data" / "config.json"
        self.config = AppConfig.load(self.config_path)

        # Install rotating diagnostic file + memory logging immediately on startup
        self.log_manager = DiagnosticLogManager(self.config.data_path / "logs")
        self.log_manager.install()
        self.logger = get_logger("app")
        self.hardware = probe_hardware()
        self.logger.info(
            "应用启动: workbench=%s compute_device=%s tts_tier=%s endpoint=%s",
            self.workbench_dir,
            self.config.compute_device,
            self.config.tts_tier,
            self.config.tts_endpoint,
        )
        self.logger.info("硬件探针结果: %s", self.hardware.summary)

        # Auto-point to bundled sample scripts if user hasn't picked a script directory yet
        sample_dir = self.workbench_dir / "sample_scripts"
        if not self.config.script_source_dir and sample_dir.is_dir():
            self.config.script_source_dir = str(sample_dir)

        self.db = DatabaseManager(self.config.db_path)
        self.cache_store = CacheStore(self.db, self.config.cache_dir)
        self.registry_repo = VoiceRegistryRepository(self.db)
        self.vlm_analyzer = InternVlSubprocessAnalyzer(
            workbench_dir=self.workbench_dir,
            model_dir=self.config.vlm_dir,
            device_mode=self.config.compute_device,
        )
        self.prts_metadata = PrtsMetadataStore(self.config.data_path / "prts_metadata_cache.json")
        self.prts_client = PrtsMetadataClient()
        self.voice_library = LocalVoiceLibraryIndex(
            library_dir=self.config.local_voice_library_dir,
            prts_metadata=self.prts_metadata,
        )
        self.router = VoiceRouter(
            self.registry_repo,
            voices_dir=self.config.kokoro_dir / "voices",
            vlm_analyzer=self.vlm_analyzer,
            prts_metadata=self.prts_metadata,
            prts_client=self.prts_client,
            prts_npc_vlm_enabled=self.config.prts_npc_vlm_enabled,
            voice_library=self.voice_library,
        )
        merged_variants = self.registry_repo.deduplicate_character_variants(
            is_unique_name=self.router.is_unique_character_name
        )
        if merged_variants > 0:
            self.logger.info("启动自动归并音色表同角色重复立绘记录: 合并 %d 条冗余项", merged_variants)
        self.tts_client = TtsHttpClient(
            base_url=self.config.tts_endpoint,
            api_key=self.config.get_api_key(),
            protocol=self.config.tts_protocol,
            model=self.config.tts_model,
            app_id=self.config.tts_app_id,
        )
        self.supervisor = LocalTtsBackendSupervisor(
            workbench_dir=self.workbench_dir,
            model_dir=self.config.kokoro_dir,
            endpoint=self.config.tts_endpoint,
            device_mode=self.config.compute_device,
            log_file=self.log_manager.backend_log_path,
        )
        self.ocr = PaddleOcrEngine(
            rec_model_dir=self.config.paddle_rec_dir,
            det_model_dir=self.config.paddle_det_dir,
            device_mode=self.config.compute_device,
        )
        self.player = SingleChannelAudioPlayer(headless=headless_audio)
        self.matcher = CursorCacheMatcher(self.cache_store, doctor_nickname=self.config.doctor_nickname)
        self.watcher = NormalDialogWatcher(debounce_ms=150.0)
        self.companion = CompanionEngine(
            watcher=self.watcher,
            ocr=self.ocr,
            matcher=self.matcher,
            cache_store=self.cache_store,
            router=self.router,
            player=self.player,
            tts_client=self.tts_client,
            doctor_nickname=self.config.doctor_nickname,
        )

        self.bus = AppEventBus()
        self.remote_catalog_path = self.config.data_path / "remote_story_catalog.json"
        self.remote_scripts_dir = self.config.data_path / "remote_scripts"
        self.line_count_cache = ScriptLineCountCache(self.config.data_path / "script_line_counts.json")
        self.remote_fetcher = ArknightsGameDataFetcher(custom_mirror=self.config.story_mirror_url)
        self._fetching_catalog = False
        self._syncing_prts_meta = False
        self._importing_voiced_ops = False
        self._cloning_minimax = False
        self._fetching_ref_audio = False
        self._ref_audio_http_transport = None
        self._auditing_integrity = False
        self._batch_stop: threading.Event | None = None
        self._visual_stop: threading.Event | None = None
        self._companion_stop: threading.Event | None = None
        self._shutting_down = False

        # Forward structured diagnostic logs to Qt signal bus (thread-safe)
        self._diag_log_listener = lambda lvl, line: self.bus.diagnostic_log.emit(lvl, line)
        self.log_manager.memory_handler.add_listener(self._diag_log_listener)

        # Wire companion callbacks -> Qt signals
        self.companion.on_review_item = lambda item: self.bus.review_item_added.emit(item)
        self.companion.on_stage_changed = lambda st: self.bus.stage_lock_changed.emit(st or "")
        self.companion.on_status = lambda msg: self.bus.companion_status.emit(msg)

        # Build dual UI modes
        self.drawer = ReviewDrawer(
            theme_name=self.config.theme,
            on_replay=self._handle_replay,
            on_stage_override=self._handle_stage_override,
            on_toggle_companion=self._handle_toggle_companion,
        )
        self.orb = FloatingCompanionOrb(
            drawer=self.drawer,
            theme_name=self.config.theme,
            opacity=self.config.overlay_opacity,
            on_open_console=self.show_console,
            on_open_logs=self.show_logs,
            on_toggle_companion=lambda: self._handle_toggle_companion(self._companion_stop is None),
            on_quit=self.shutdown_and_quit,
        )
        self.console = HamsterConsoleWindow(
            config=self.config,
            config_path=self.config_path,
            cache_store=self.cache_store,
            registry_repo=self.registry_repo,
            bus=self.bus,
            on_start_batch=self.start_batch_afk,
            on_start_batch_stages=self.start_batch_afk_stages,
            on_stop_batch=self.stop_batch_afk,
            on_start_visual_afk=self.start_visual_afk,
            on_stop_visual_afk=self.stop_visual_afk,
            on_config_saved=self.apply_config_update,
            on_check_backend=self.check_backend_health,
            on_start_backend=lambda: self.supervisor.start(wait_ready_s=0.0),
            on_fetch_remote_catalog=self.fetch_remote_catalog,
            on_download_scripts_only=self.start_script_download_only,
            on_run_integrity_check=self.run_integrity_check,
            on_repair_integrity=self.repair_integrity_report,
            remote_catalog_path=self.remote_catalog_path,
            remote_scripts_dir=self.remote_scripts_dir,
            line_count_cache=self.line_count_cache,
            hardware=self.hardware,
            on_unload_vram=self.unload_backend_vram,
            on_synthesize_log_line=self.synthesize_log_line,
            on_play_audio=self.play_preview_audio,
            on_stop_audio=self.stop_preview_audio,
            on_sync_prts_metadata=self.sync_prts_metadata,
            on_import_voiced_operators=self.import_voiced_operators_from_prts,
            prts_metadata=self.prts_metadata,
            on_start_minimax_clone=self.start_voice_clone_batch,
            on_fetch_remote_ref_audio=self.fetch_remote_ref_audio_for_character,
            on_set_local_voice_library=self.set_local_voice_library_dir,
            on_test_story_mirror=self.test_story_mirror,
            on_test_remote_ref_source=self.test_remote_ref_audio_source,
            on_quit_app=self.shutdown_and_quit,
            get_ocr_device=lambda: self.ocr.active_device,
            log_manager=self.log_manager,
        )
        self.console.append_log(f"[硬件探针] {self.hardware.summary}")

        self.app_icon = load_app_icon()
        if not self.app_icon.isNull():
            app_inst = QApplication.instance()
            if app_inst is not None:
                app_inst.setWindowIcon(self.app_icon)
            self.console.setWindowIcon(self.app_icon)
            self.orb.setWindowIcon(self.app_icon)
            self.drawer.setWindowIcon(self.app_icon)
        self._apply_taskbar_identity()

        self.bus.review_item_added.connect(self.drawer.add_review_item)
        self.bus.stage_lock_changed.connect(self.drawer.set_locked_stage_display)
        self.bus.companion_status.connect(self.drawer.status_lbl.setText)
        self.bus.theme_changed.connect(self.orb.apply_theme)
        self.bus.opacity_changed.connect(self.orb.set_opacity_level)
        self.bus.cache_stats_changed.connect(self._refresh_drawer_stages)
        self.bus.stage_aliases_changed.connect(self._refresh_drawer_stages)
        self.bus.remote_catalog_fetched.connect(lambda *_: self._refresh_drawer_stages())
        self.bus.batch_finished.connect(lambda *_: self._refresh_drawer_stages())
        self._refresh_drawer_stages()

    def _build_catalog_stage_labels(self) -> dict[str, str]:
        labels: dict[str, str] = {}
        catalog = getattr(self.console, "_remote_catalog", None)
        if catalog is not None:
            for ch in catalog.chapters:
                for st in ch.stories:
                    labels[st.stage_id] = st.display_label or st.stage_id
        return labels

    def _refresh_drawer_stages(self) -> None:
        aliases = self.cache_store.list_stage_aliases()
        catalog_labels = self._build_catalog_stage_labels()
        stages = [
            (
                str(row["stage_id"]),
                self.cache_store.resolve_stage_display_name(
                    str(row["stage_id"]),
                    aliases=aliases,
                    catalog_labels=catalog_labels,
                ),
            )
            for row in self.cache_store.list_stages_summary()
        ]
        self.drawer.set_stages(stages)

    def _apply_taskbar_identity(self) -> None:
        """Bind custom app name, icon & relaunch command onto console HWND for Windows taskbar JumpList."""
        try:
            hwnd = int(self.console.winId())
        except Exception:
            return
        apply_window_taskbar_identity(
            hwnd,
            app_id="PRTS.ArknightsVoiceCompanion",
            display_name="PRTS 语音伴随引擎",
            icon_path=APP_ICON_ICO,
            relaunch_command=build_relaunch_command(self.workbench_dir),
        )

    def show_all(self) -> None:
        if self.config.tts_tier == "L1" and not self.config.l1_warning_acknowledged:
            dialogs.show_info(
                self.console,
                "L1 内置语音能力提示",
                "当前默认启用 L1 极简内置引擎（Kokoro-82M 纯 CPU）：\n"
                "• 零显存、开箱即用，内置 100 个中文音色。\n"
                "• 能力边界：仅基础朗读，不支持声线克隆与情感表演。\n"
                "可在「引擎与环境设置」中随时切换 L2 本地克隆引擎或 L3 云端 API。",
            )
            self.config.l1_warning_acknowledged = True
            self.config.save(self.config_path)

        if self.config.auto_start_local_tts and self.config.tts_tier == "L1" and self.config.tts_protocol == "prts":
            self.supervisor.start(wait_ready_s=0.0)
        self.console.show()
        self.orb.show()

    def show_console(self) -> None:
        if hasattr(self.console, "_health_timer") and not self.console._health_timer.isActive():
            self.console._health_timer.start()
            self.console.refresh_backend_health()
        self.console.showNormal()
        self.console.raise_()
        self.console.activateWindow()

    def show_logs(self) -> None:
        self.show_console()
        self.console.open_diagnostics_tab()

    def check_backend_health(self) -> tuple[bool, str]:
        if self.tts_client.protocol == "gpt_sovits_v2":
            try:
                self.tts_client.health_check(timeout_s=1.5)
                return True, "本地 L2 GPT-SoVITS v2"
            except Exception:
                return False, "L2 GPT-SoVITS 未连接"
        if self.tts_client.protocol != "prts":
            if self.tts_client.api_key or self.tts_client._is_local:
                return True, f"云端 {self.tts_client.protocol} · {self.tts_client.model}"
            return False, f"云端 {self.tts_client.protocol} 未配置 API Key"
        try:
            info = self.tts_client.health_check(timeout_s=1.5)
            dev = str(info.get("device", "cpu")).upper()
            vram = int(info.get("vram_mb", 0) or 0)
            gpu_name = info.get("gpu_name", "")
            if dev.startswith("CUDA"):
                return True, f"GPU {dev} · {gpu_name} · 显存 {vram}MB"
            if info.get("cuda_wheel_missing"):
                return True, f"CPU（检测到 {gpu_name}，缺 CUDA 版 Torch）"
            return True, f"{info.get('engine', 'TTS')} / {dev}"
        except Exception:
            if self.supervisor.is_running():
                return False, "模型加载预热中（约 15 秒）…"
            if not self.supervisor.is_model_ready():
                return False, "未安装 Kokoro-82M 模型"
            return False, "未连接"

    def unload_backend_vram(self) -> bool:
        try:
            return self.tts_client.unload(timeout_s=5.0)
        except Exception:
            return False

    def synthesize_log_line(self, line_uuid: str) -> tuple[bool, str]:
        """Synthesize (or re-synthesize) a single user-added/edited Log capture line."""
        rec = self.cache_store.get_by_uuid(line_uuid)
        if rec is None:
            return False, "找不到对应台词记录"
        tts_text = render_text_for_tts(rec.text_norm, doctor_nickname=self.config.doctor_nickname)
        if not tts_text.strip():
            return False, "台词内容无可朗读文本"
        decision = self.router.route(
            display_name=rec.speaker_norm,
            sprite_id="",
            scene_kind=SceneKind.LOG_SCREEN,
        )
        content_hash = compute_content_hash(
            text=tts_text,
            base_voice_id=decision.voice_params.base_voice_id,
            pitch_offset=decision.voice_params.pitch_offset,
            speed_ratio=decision.voice_params.speed_ratio,
            ref_audio_path=decision.voice_params.ref_audio_path,
        )
        req = SynthesisRequest(
            task_id=f"edit_{rec.line_uuid}",
            text=tts_text,
            speaker_meta=decision.speaker_meta,
            voice_params=decision.voice_params,
            output_format="ogg",
        )
        try:
            res = self.tts_client.synthesize(req, priority=True)
            chapter_id = self.cache_store.get_stage_chapter_id(rec.stage_id, default="log_visual")
            self.cache_store.save_synthesized_audio(
                line_uuid=rec.line_uuid,
                stage_id=rec.stage_id,
                chapter_id=chapter_id,
                line_index=rec.line_index,
                speaker_norm=rec.speaker_norm,
                text_norm=rec.text_norm,
                content_hash=content_hash,
                audio_bytes=res.audio_bytes,
            )
            try:
                self.bus.registry_changed.emit()
            except RuntimeError:
                pass
            return True, f"已合成语音（音色：{decision.voice_params.base_voice_id}）"
        except Exception as exc:
            self.logger.warning("Log 手动台词合成失败 line_uuid=%s: %s", line_uuid, exc)
            return False, str(exc)

    def apply_config_update(self, cfg: AppConfig) -> None:
        prev_device = self.supervisor.device_mode
        prev_protocol = self.tts_client.protocol
        self.logger.info(
            "应用配置更新: tier=%s device=%s->%s endpoint=%s concurrency=%d",
            cfg.tts_tier,
            prev_device,
            cfg.compute_device,
            cfg.tts_endpoint,
            cfg.batch_concurrency,
        )
        self.config = cfg
        self.tts_client.close()
        self.tts_client = TtsHttpClient(
            base_url=cfg.tts_endpoint,
            api_key=cfg.get_api_key(),
            protocol=cfg.tts_protocol,
            model=cfg.tts_model,
            app_id=cfg.tts_app_id,
        )
        self.companion.tts_client = self.tts_client
        self.companion.set_doctor_nickname(cfg.doctor_nickname)
        self.remote_fetcher.set_custom_mirror(cfg.story_mirror_url)
        self.supervisor.endpoint = cfg.tts_endpoint.rstrip("/")
        self.supervisor.device_mode = cfg.compute_device
        self.supervisor.model_dir = cfg.kokoro_dir
        self.ocr.device_mode = cfg.compute_device
        self.vlm_analyzer.device_mode = cfg.compute_device
        self.router.prts_npc_vlm_enabled = bool(cfg.prts_npc_vlm_enabled)
        self.voice_library.set_library_dir(cfg.local_voice_library_dir)
        if prev_device != cfg.compute_device and self.supervisor.is_running() and cfg.tts_protocol == "prts":
            self.supervisor.stop()
            self.supervisor.start(wait_ready_s=0.0)
            self.console.append_log(f"[硬件调度] 计算设备已切换为 {cfg.compute_device}，正在重启本地 TTS 后端…")
        if prev_protocol != self.tts_client.protocol:
            self.console.reload_registry_table()
        if hasattr(self.console, "refresh_clone_provider_ui"):
            self.console.refresh_clone_provider_ui()
        self.console.refresh_backend_health()

    def _handle_replay(self, item: ReviewItem) -> None:
        self.companion.replay_item(item)

    def play_preview_audio(
        self,
        audio_path: Path,
        on_finished: Callable[[], None] | None = None,
    ) -> None:
        """Play a cached .ogg line through the shared single-channel player for Voice Tree audition."""
        self.player.play_file(audio_path, on_finished=on_finished)

    def stop_preview_audio(self) -> None:
        """Stop active Voice Tree audition playback immediately."""
        self.player.stop()

    def _handle_stage_override(self, stage_id: str) -> None:
        self.companion.set_manual_stage(stage_id or None)

    def _handle_toggle_companion(self, enable: bool) -> None:
        if enable:
            if self._companion_stop is not None:
                return
            self.logger.info("用户开启实时伴随配音")
            self._companion_stop = threading.Event()
            self.drawer.set_companion_active(True)
            self.orb.set_active_indicator(True)
            stop_ev = self._companion_stop

            def _run() -> None:
                cap = ScreenCapturer(monitor_index=self.config.capture_monitor_index)
                try:
                    self.companion.run_live(cap, stop_ev)
                finally:
                    cap.close()

            threading.Thread(target=_run, daemon=True).start()
        else:
            if self._companion_stop is not None:
                self.logger.info("用户停止实时伴随配音")
                self._companion_stop.set()
                self._companion_stop = None
            self.player.stop()
            self.drawer.set_companion_active(False)
            self.orb.set_active_indicator(False)

    def sync_prts_metadata(self) -> None:
        """Fetch PRTS operator gender table + AVG sprite URL index on background thread (metadata only)."""
        if self._syncing_prts_meta:
            return
        self._syncing_prts_meta = True

        def _run() -> None:
            try:
                res = self.prts_client.sync_into_store(self.prts_metadata, include_sprites=True)
                fixed = self.router.apply_prts_operator_genders_to_unlocked_registry()
                msg = (
                    f"已从 PRTS 同步 {res.operator_rows} 名干员（有效性别 {res.resolved_operators} 名）"
                    f"、{res.sprite_index_entries} 条立绘映射索引"
                    + (f"，并自动修正 {fixed} 条未锁定角色音色。" if fixed > 0 else "。")
                )
                self.logger.info("PRTS 元数据同步完成: %s", msg)
                try:
                    self.bus.prts_metadata_synced.emit(True, msg)
                    if fixed > 0:
                        self.bus.registry_changed.emit()
                except RuntimeError:
                    pass
            except Exception as exc:
                self.logger.warning("同步 PRTS 干员性别与立绘索引失败: %s", exc)
                try:
                    self.bus.prts_metadata_synced.emit(False, f"同步 PRTS 元数据失败：{exc}")
                except RuntimeError:
                    pass
            finally:
                self._syncing_prts_meta = False

        threading.Thread(target=_run, name="prts-meta-sync", daemon=True).start()

    def import_voiced_operators_from_prts(self) -> bool:
        """Fetch PRTS voiced operators (`Category:干员语音`), pair with gender index, and import non-destructively."""
        if self._importing_voiced_ops:
            return False
        self._importing_voiced_ops = True

        def _run() -> None:
            try:
                records, synced_gender = self.prts_client.fetch_and_sync_voiced_operators(
                    self.prts_metadata,
                    ensure_gender_index=True,
                    merge_promotion_forms=True,
                )
                stats = self.router.import_voiced_operators(records)
                parts = [
                    f"共获取 {stats['total']} 名有语音干员（♀{stats['female']} / ♂{stats['male']}"
                    + (f" / 未知{stats['unknown']}" if stats["unknown"] > 0 else "")
                    + "）",
                    f"新增入表 {stats['added']} 名",
                ]
                if stats["skipped_existing"] > 0:
                    parts.append(f"原样保留已有 {stats['skipped_existing']} 名")
                if stats["auto_bound_ref"] > 0:
                    parts.append(f"自动关联本地参考音 {stats['auto_bound_ref']} 名")
                if synced_gender:
                    parts.append("并已顺带同步 PRTS 性别索引")
                msg = "，".join(parts) + "。"
                self.logger.info("PRTS 有语音干员一键导入完成: %s", msg)
                try:
                    self.bus.voiced_operators_imported.emit(True, msg)
                except RuntimeError:
                    pass
            except Exception as exc:
                self.logger.warning("获取 PRTS 有语音干员失败: %s", exc)
                try:
                    self.bus.voiced_operators_imported.emit(False, f"获取有语音干员失败：{exc}")
                except RuntimeError:
                    pass
            finally:
                self._importing_voiced_ops = False

        threading.Thread(target=_run, name="prts-voiced-import", daemon=True).start()
        return True

    def set_local_voice_library_dir(self, folder: str) -> None:
        """Persist a remembered local voice library directory for on-demand auto-claiming."""
        cleaned = (folder or "").strip()
        self.config.local_voice_library_dir = cleaned
        self.config.save(self.config_path)
        self.voice_library.set_library_dir(cleaned)
        if hasattr(self.console, "local_voice_lib_edit"):
            self.console.local_voice_lib_edit.setText(cleaned)
        if cleaned:
            self.logger.info("已记住本地参考语音库目录: %s", cleaned)

    def test_story_mirror(self, custom_mirror: str = "") -> tuple[bool, str]:
        """Functionally verify a story mirror URL (run from a background thread by UI)."""
        return self.remote_fetcher.test_mirror_url(custom_mirror=custom_mirror)

    def test_remote_ref_audio_source(
        self,
        source_url: str,
        proxy_mirror: str = "",
    ) -> tuple[bool, str]:
        """Functionally verify a user-configured remote reference audio URL in RAM (zero disk writes)."""
        import httpx

        transport = self._ref_audio_http_transport
        http_client = (
            httpx.Client(transport=transport, follow_redirects=True)
            if transport is not None
            else None
        )
        fetcher = RemoteRefAudioFetcher(
            source_url=source_url,
            proxy_mirror=proxy_mirror or self.config.story_mirror_url,
            http_client=http_client,
        )
        try:
            return fetcher.test_source_connection(prts_metadata=self.prts_metadata)
        finally:
            fetcher.close()
            if http_client is not None:
                http_client.close()

    def fetch_remote_ref_audio_for_character(
        self,
        display_name: str,
        sprite_id: str = "",
        source_url_override: str = "",
    ) -> bool:
        """Fetch reference audio for ONE character from user-configured custom source URL on a background thread."""
        if self._fetching_ref_audio:
            return False
        src_url = (source_url_override or self.config.custom_ref_audio_source_url or "").strip()
        if not src_url:
            try:
                self.bus.ref_audio_fetch_finished.emit(
                    False,
                    "尚未配置「自定义远程参考音频源 URL」，请先在「⚙️ 引擎与环境设置」中填写，或直接选择本地音频。",
                    display_name,
                    [],
                )
            except RuntimeError:
                pass
            return False

        self._fetching_ref_audio = True
        proxy_mirror = self.config.story_mirror_url
        archive_root = self.config.ref_audio_dir
        transport = self._ref_audio_http_transport

        def _run() -> None:
            import httpx

            http_client = (
                httpx.Client(transport=transport, follow_redirects=True)
                if transport is not None
                else None
            )
            fetcher = RemoteRefAudioFetcher(
                source_url=src_url,
                proxy_mirror=proxy_mirror,
                http_client=http_client,
            )
            try:
                try:
                    self.bus.ref_audio_fetch_progress.emit(
                        f"⏳ 正在从自定义源拉取「{display_name}」的参考音频…"
                    )
                except RuntimeError:
                    pass
                res = fetcher.fetch_for_character(
                    display_name=display_name,
                    archive_root=archive_root,
                    sprite_id=sprite_id,
                    prts_metadata=self.prts_metadata,
                )
                primary = str(res.archived_paths[0])
                self.registry_repo.bind_reference_audio(
                    display_name,
                    sprite_id,
                    primary,
                    ref_text=res.ref_text,
                )
                msg = (
                    f"已从 {res.source_summary} 拉取并归档「{display_name}」的 "
                    f"{len(res.archived_paths)} 段参考音频（约 {res.total_duration_s:.1f}s）。"
                )
                self.logger.info("自定义源参考音频拉取成功: %s", msg)
                try:
                    self.bus.registry_changed.emit()
                    self.bus.ref_audio_fetch_finished.emit(
                        True,
                        msg,
                        display_name,
                        [str(p) for p in res.archived_paths],
                    )
                except RuntimeError:
                    pass
            except Exception as exc:
                err_msg = f"拉取「{display_name}」参考音频失败：{exc}"
                self.logger.warning(err_msg)
                try:
                    self.bus.ref_audio_fetch_finished.emit(False, err_msg, display_name, [])
                except RuntimeError:
                    pass
            finally:
                fetcher.close()
                if http_client is not None:
                    http_client.close()
                self._fetching_ref_audio = False

        threading.Thread(target=_run, name=f"ref-audio-{display_name}", daemon=True).start()
        return True

    def start_minimax_voice_clone_batch(
        self,
        tasks: list[dict],
        need_noise_reduction: bool = True,
        need_volume_normalization: bool = True,
        generate_preview: bool = False,
    ) -> bool:
        """Backward-compatible wrapper invoking MiniMax voice clone specifically."""
        return self.start_voice_clone_batch(
            tasks,
            need_noise_reduction=need_noise_reduction,
            need_volume_normalization=need_volume_normalization,
            generate_preview=generate_preview,
            protocol_override="minimax",
        )

    def start_voice_clone_batch(
        self,
        tasks: list[dict],
        need_noise_reduction: bool = True,
        need_volume_normalization: bool = True,
        generate_preview: bool = False,
        protocol_override: str = "",
    ) -> bool:
        """Run unified multi-provider voice cloning (or local GPT-SoVITS zero-shot bind) on a background thread."""
        if self._cloning_minimax or not tasks:
            return False

        eff_proto = resolve_clone_protocol(protocol_override or self.config.tts_protocol, self.config.tts_endpoint)
        spec = get_voice_clone_spec(eff_proto, self.config.tts_endpoint)
        if spec.mode == "unsupported":
            try:
                self.bus.minimax_clone_finished.emit(0, len(tasks), spec.summary_hint)
            except RuntimeError:
                pass
            return False

        api_key = self.config.get_api_key()
        app_id = self.config.tts_app_id
        if spec.mode == "cloud_clone":
            if eff_proto == "volcengine_doubao":
                aid, tok = parse_volcengine_credentials(app_id, api_key)
                if not aid or not tok:
                    try:
                        self.bus.minimax_clone_finished.emit(
                            0,
                            len(tasks),
                            "未完整配置火山引擎豆包的 AppID 与 Access Token，请先前往「引擎与环境设置」填写并保存。",
                        )
                    except RuntimeError:
                        pass
                    return False
            elif not api_key:
                try:
                    self.bus.minimax_clone_finished.emit(
                        0,
                        len(tasks),
                        f"未配置 {spec.provider_name} API Key，请先前往「引擎与环境设置」填写并保存。",
                    )
                except RuntimeError:
                    pass
                return False

        self._cloning_minimax = True
        endpoint = (self.config.tts_endpoint or "").strip()
        if protocol_override == "minimax" and "minimax" not in endpoint.lower():
            endpoint = TTS_PROTOCOL_SPECS["minimax"]["default_endpoint"]
        elif not endpoint:
            endpoint = TTS_PROTOCOL_SPECS.get(eff_proto, {}).get("default_endpoint", "")
        model = (self.config.tts_model or "").strip() or TTS_PROTOCOL_SPECS.get(eff_proto, {}).get("default_model", "")
        transport = getattr(self.tts_client, "_transport", None)
        work_items = list(tasks)

        def _run() -> None:
            ok_cnt = 0
            fail_cnt = 0
            details: list[str] = []
            client = TtsHttpClient(
                base_url=endpoint,
                timeout_s=45.0,
                api_key=api_key,
                transport=transport,
                protocol=eff_proto,
                model=model,
                app_id=app_id,
            )
            try:
                total = len(work_items)
                action_verb = "绑定零样本参考音" if spec.mode == "local_zero_shot" else "复刻"
                for idx, item in enumerate(work_items, start=1):
                    display_name = str(item.get("display_name") or "").strip()
                    sprite_id = str(item.get("sprite_id") or "").strip()
                    voice_id = str(item.get("voice_id") or "").strip()
                    speed_ratio = float(item.get("speed_ratio", 1.0) or 1.0)
                    raw_paths = item.get("audio_paths") or []
                    audio_paths = [Path(p) for p in raw_paths if str(p).strip()]
                    prompt_path_raw = str(item.get("prompt_audio_path") or "").strip()
                    prompt_audio_path = Path(prompt_path_raw) if prompt_path_raw else None
                    prompt_text = str(item.get("prompt_text") or "").strip()
                    existing_entry = self.registry_repo.get(display_name, sprite_id)
                    existing_vid = existing_entry.base_voice_id if existing_entry is not None else ""

                    try:
                        target_hint = f" -> {voice_id}" if voice_id and spec.needs_custom_voice_id else ""
                        self.bus.minimax_clone_progress.emit(
                            idx - 1,
                            total,
                            f"⏳ [{spec.provider_name}] 正在{action_verb} ({idx}/{total})：{display_name}{target_hint}…",
                        )
                    except RuntimeError:
                        pass

                    try:
                        preview_txt = (
                            f"博士，我是{display_name}，音色复刻已完成，当前一切正常。"
                            if (generate_preview and spec.supports_preview_text)
                            else ""
                        )
                        res = clone_voice_for_protocol(
                            client,
                            display_name=display_name,
                            audio_paths=audio_paths,
                            voice_id=voice_id,
                            existing_voice_id=existing_vid,
                            prompt_audio_path=prompt_audio_path,
                            prompt_text=prompt_text,
                            preview_text=preview_txt,
                            model=model,
                            need_noise_reduction=need_noise_reduction,
                            need_volume_normalization=need_volume_normalization,
                            seed_hint=sprite_id,
                        )
                        final_vid = res.voice_id
                        primary_ref = str(audio_paths[0]) if audio_paths else None
                        self.registry_repo.set_user_lock(
                            display_name,
                            sprite_id,
                            final_vid,
                            speed_ratio=speed_ratio,
                            ref_audio_path=primary_ref,
                            ref_text=prompt_text or None,
                        )
                        for other in self.registry_repo.list_all():
                            if (
                                other.display_name == display_name
                                and other.sprite_id != sprite_id
                                and other.source != "user_locked"
                            ):
                                self.registry_repo.set_user_lock(
                                    other.display_name,
                                    other.sprite_id,
                                    final_vid,
                                    speed_ratio=other.speed_ratio,
                                    ref_audio_path=primary_ref,
                                    ref_text=prompt_text or None,
                                )
                        invalidated = self.cache_store.invalidate_speaker_lines(display_name)
                        ok_cnt += 1
                        dur_s = res.duration_s
                        inv_note = f"，已失效 {invalidated} 句旧配音" if invalidated > 0 else ""
                        extra_note = f"，{res.note}" if res.note else ""
                        details.append(f"✅ {display_name} → {final_vid}（素材 {dur_s:.1f}s，已锁定{extra_note}{inv_note}）")
                        self.logger.info(
                            "%s 音色复刻成功并锁定: speaker=%s voice_id=%s dur=%.2fs",
                            spec.provider_name,
                            display_name,
                            final_vid,
                            float(dur_s or 0.0),
                        )
                    except Exception as exc:
                        fail_cnt += 1
                        details.append(f"❌ {display_name}：{exc}")
                        self.logger.warning("%s 音色复刻失败 speaker=%s: %s", spec.provider_name, display_name, exc)

                    try:
                        self.bus.minimax_clone_progress.emit(
                            idx,
                            total,
                            f"[{spec.provider_name}] 进度 {idx}/{total}（成功 {ok_cnt} / 失败 {fail_cnt}）",
                        )
                    except RuntimeError:
                        pass

                header = f"{spec.provider_name} 音色{action_verb}结束：成功 {ok_cnt} 个，失败 {fail_cnt} 个。"
                if ok_cnt > 0:
                    if spec.mode == "local_zero_shot":
                        header += "\n提示：已归档并锁定本地参考音频，挂机合成时 GPT-SoVITS v2 将自动透传参考音频与参考台词。"
                    else:
                        header += (
                            "\n提示：已自动填入并锁定 voice_id；可在「双轨挂机」执行合成"
                            "（或点「🛡️ 校验完整性 → 一键补录」）以用新音色重配对应台词。"
                        )
                summary = header + "\n\n" + "\n".join(details[:12])
                if len(details) > 12:
                    summary += f"\n… 等共 {len(details)} 项"
                try:
                    self.bus.registry_changed.emit()
                    self.bus.minimax_clone_finished.emit(ok_cnt, fail_cnt, summary)
                except RuntimeError:
                    pass
            finally:
                client.close()
                self._cloning_minimax = False

        threading.Thread(target=_run, name=f"voice-clone-{eff_proto}", daemon=True).start()
        return True

    def fetch_remote_catalog(self) -> None:
        if self._fetching_catalog:
            return
        self._fetching_catalog = True

        def _run() -> None:
            try:
                catalog = self.remote_fetcher.fetch_catalog()
                save_remote_catalog(catalog, self.remote_catalog_path)
                msg = (
                    f"已从 ArknightsGameData 抓取在线目录：共 {len(catalog.chapters)} 个章节，"
                    f"{catalog.total_stories} 个剧情关卡。"
                )
                try:
                    self.bus.remote_catalog_fetched.emit(True, msg, catalog)
                except RuntimeError:
                    pass
            except Exception as exc:
                self.logger.warning("抓取在线剧情目录失败: %s", exc)
                try:
                    self.bus.remote_catalog_fetched.emit(False, f"抓取在线目录失败：{exc}", None)
                except RuntimeError:
                    pass
            finally:
                self._fetching_catalog = False

        threading.Thread(target=_run, name="remote-catalog-fetch", daemon=True).start()

    def _emit_stage_download_state(self, stage_id: str, state: str, line_count: int) -> None:
        try:
            self.bus.stage_download_state.emit(stage_id, state, line_count)
        except RuntimeError:
            pass

    def start_script_download_only(self, stages: list[StageScriptInfo]) -> None:
        """Download checked remote .txt scripts and compute exact line counts WITHOUT starting TTS."""
        self._batch_stop = threading.Event()
        stop_ev = self._batch_stop

        def _on_dl(done: int, total: int, msg: str) -> None:
            try:
                self.bus.stage_download_progress.emit(done, total, msg)
            except RuntimeError:
                pass

        def _run() -> None:
            try:
                need_dl = [
                    st for st in stages
                    if st.remote_story_txt and (not st.path.is_file() or st.path.stat().st_size == 0)
                ]
                already_local = len(stages) - len(need_dl)
                ready_stages, failures = self.remote_fetcher.download_stages_batch(
                    stages=stages,
                    dest_root=self.remote_scripts_dir,
                    concurrency=4,
                    stop_event=stop_ev,
                    on_progress=_on_dl,
                    on_stage_state=self._emit_stage_download_state,
                    line_count_cache=self.line_count_cache,
                )
                total_lines = 0
                for st in ready_stages:
                    total_lines += self.line_count_cache.get_count(st)
                self.line_count_cache.flush()
                downloaded_now = max(0, len(ready_stages) - already_local)
                try:
                    self.bus.script_download_finished.emit(downloaded_now, already_local, len(failures), total_lines)
                except RuntimeError:
                    pass
            except Exception as exc:
                self.logger.exception("单独下载剧本失败")
                try:
                    self.bus.log_message.emit(f"[下载异常] {exc}")
                    self.bus.script_download_finished.emit(0, 0, 1, 0)
                except RuntimeError:
                    pass

        threading.Thread(target=_run, name="script-download-only", daemon=True).start()

    def start_batch_afk_stages(self, stages: list[StageScriptInfo]) -> None:
        """Download any unchecked-out remote scripts on demand, parse them, and batch-synthesize."""
        self._batch_stop = threading.Event()
        stop_ev = self._batch_stop
        worker = BatchAfkWorker(
            db=self.db,
            cache_store=self.cache_store,
            router=self.router,
            tts_client=self.tts_client,
            doctor_nickname=self.config.doctor_nickname,
            concurrency=self.config.batch_concurrency,
        )

        def _on_dl(done: int, total: int, msg: str) -> None:
            try:
                self.bus.stage_download_progress.emit(done, total, msg)
            except RuntimeError:
                pass

        def _on_prog(p: BatchProgress) -> None:
            try:
                self.bus.batch_progress.emit(p.generated, p.skipped, p.failed, p.total, p.last_message)
                if p.stage_id:
                    self.bus.stage_voice_progress.emit(p.stage_id, p.event_kind or "generated")
            except RuntimeError:
                pass

        def _on_stage_active(stage_id: str) -> None:
            try:
                self.bus.stage_voice_progress.emit(stage_id, "synthesizing")
            except RuntimeError:
                pass

        def _run() -> None:
            try:
                ready_stages, dl_failures = self.remote_fetcher.download_stages_batch(
                    stages=stages,
                    dest_root=self.remote_scripts_dir,
                    concurrency=4,
                    stop_event=stop_ev,
                    on_progress=_on_dl,
                    on_stage_state=self._emit_stage_download_state,
                    line_count_cache=self.line_count_cache,
                )
                if dl_failures:
                    self.bus.log_message.emit(
                        f"[警告] {len(dl_failures)} 个关卡剧本下载失败，将继续处理已就绪的 {len(ready_stages)} 个关卡。"
                    )
                if stop_ev.is_set():
                    self.bus.batch_finished.emit(0, 0, len(dl_failures), 0)
                    return

                all_lines: list[StoryLine] = []
                for st in ready_stages:
                    if stop_ev.is_set():
                        break
                    try:
                        all_lines.extend(load_stage_lines(st))
                    except Exception as exc:
                        self.logger.warning("解析剧本失败 %s: %s", st.path, exc)
                        self.bus.log_message.emit(f"[解析跳过] {st.display_name or st.stage_id}: {exc}")

                if stop_ev.is_set() or not all_lines:
                    if not all_lines and not stop_ev.is_set():
                        self.bus.log_message.emit("[提示] 所选关卡未解析出有效台词。")
                    self.bus.batch_finished.emit(0, 0, len(dl_failures), 0)
                    return

                queued_stage_ids = list(dict.fromkeys(ln.stage_id for ln in all_lines if ln.stage_id))
                try:
                    self.bus.batch_stages_queued.emit(queued_stage_ids)
                except RuntimeError:
                    pass
                self.bus.log_message.emit(
                    f"剧本就绪：共 {len(ready_stages)} 关，{len(all_lines)} 句台词，开始轨道一后台极速合成…"
                )
                res = worker.run(all_lines, stop_event=stop_ev, on_progress=_on_prog, on_stage_active=_on_stage_active)
                self.bus.batch_finished.emit(res.generated, res.skipped, res.failed, res.total)
            except Exception as exc:
                self.logger.exception("后台极速挂机流水线异常")
                try:
                    self.bus.log_message.emit(f"[挂机异常] {exc}")
                    self.bus.batch_finished.emit(0, 0, 1, 0)
                except RuntimeError:
                    pass

        threading.Thread(target=_run, name="batch-afk-pipeline", daemon=True).start()

    def run_integrity_check(
        self,
        stages: list[StageScriptInfo],
        force_refresh_scripts: bool = False,
        scope_label: str = "",
    ) -> None:
        """Run non-blocking script + disk .ogg + hash integrity audit in background thread."""
        if self._auditing_integrity:
            return
        self._auditing_integrity = True

        def _emit_prog(done: int, total: int, msg: str) -> None:
            try:
                self.bus.integrity_progress.emit(done, total, msg)
            except RuntimeError:
                pass

        def _run() -> None:
            try:
                target_stages = list(stages)
                if force_refresh_scripts and target_stages:
                    remote_targets = [st for st in target_stages if st.remote_story_txt]
                    if remote_targets:
                        _emit_prog(0, len(remote_targets), f"正在从 ArknightsGameData 同步最新剧本 ({len(remote_targets)} 关)…")
                        ready_refreshed, dl_fail = self.remote_fetcher.download_stages_batch(
                            stages=remote_targets,
                            dest_root=self.remote_scripts_dir,
                            concurrency=4,
                            on_progress=_emit_prog,
                            force=True,
                            on_stage_state=self._emit_stage_download_state,
                            line_count_cache=self.line_count_cache,
                        )
                        refreshed_map = {st.stage_id: st for st in ready_refreshed}
                        target_stages = [refreshed_map.get(st.stage_id, st) for st in target_stages]
                        if dl_fail:
                            self.bus.log_message.emit(
                                f"[同步提醒] {len(dl_fail)} 个关卡重拉剧本失败，将按本地已有文件继续校验。"
                            )

                report = audit_stages_integrity(
                    stages=target_stages,
                    cache_store=self.cache_store,
                    registry_repo=self.registry_repo,
                    doctor_nickname=self.config.doctor_nickname,
                    fix_db_status=True,
                    audit_db_files_when_empty=True,
                    scope_label=scope_label,
                    on_progress=_emit_prog,
                )
                try:
                    self.bus.integrity_finished.emit(report)
                except RuntimeError:
                    pass
            except Exception as exc:
                self.logger.exception("完整性校验异常")
                err_report = IntegrityAuditReport(scope_label=scope_label or "校验中断")
                try:
                    self.bus.log_message.emit(f"[校验异常] {exc}")
                    self.bus.integrity_finished.emit(err_report)
                except RuntimeError:
                    pass
            finally:
                self._auditing_integrity = False

        threading.Thread(target=_run, name="integrity-audit", daemon=True).start()

    def repair_integrity_report(self, report: IntegrityAuditReport) -> None:
        """One-click repair: download missing remote scripts and synthesize ONLY missing/corrupt/stale lines."""
        self._batch_stop = threading.Event()
        stop_ev = self._batch_stop
        worker = BatchAfkWorker(
            db=self.db,
            cache_store=self.cache_store,
            router=self.router,
            tts_client=self.tts_client,
            doctor_nickname=self.config.doctor_nickname,
            concurrency=self.config.batch_concurrency,
        )

        def _on_dl(done: int, total: int, msg: str) -> None:
            try:
                self.bus.stage_download_progress.emit(done, total, msg)
            except RuntimeError:
                pass

        def _on_prog(p: BatchProgress) -> None:
            try:
                self.bus.batch_progress.emit(p.generated, p.skipped, p.failed, p.total, p.last_message)
                if p.stage_id:
                    self.bus.stage_voice_progress.emit(p.stage_id, p.event_kind or "generated")
            except RuntimeError:
                pass

        def _on_stage_active(stage_id: str) -> None:
            try:
                self.bus.stage_voice_progress.emit(stage_id, "synthesizing")
            except RuntimeError:
                pass

        def _run() -> None:
            try:
                lines_by_uuid: dict[str, StoryLine] = {ln.line_uuid: ln for ln in report.lines_needing_repair}
                dl_failures = 0
                if report.stages_needing_script_download:
                    ready_st, fails = self.remote_fetcher.download_stages_batch(
                        stages=report.stages_needing_script_download,
                        dest_root=self.remote_scripts_dir,
                        concurrency=4,
                        stop_event=stop_ev,
                        on_progress=_on_dl,
                        on_stage_state=self._emit_stage_download_state,
                        line_count_cache=self.line_count_cache,
                    )
                    dl_failures = len(fails)
                    if stop_ev.is_set():
                        self.bus.batch_finished.emit(0, 0, dl_failures, 0)
                        return
                    for st in ready_st:
                        try:
                            for ln in load_stage_lines(st):
                                lines_by_uuid.setdefault(ln.line_uuid, ln)
                        except Exception as exc:
                            self.bus.log_message.emit(f"[解析跳过] {st.display_name or st.stage_id}: {exc}")

                all_repair_lines = list(lines_by_uuid.values())
                if stop_ev.is_set() or not all_repair_lines:
                    self.bus.batch_finished.emit(0, 0, dl_failures, 0)
                    return

                queued_stage_ids = list(dict.fromkeys(ln.stage_id for ln in all_repair_lines if ln.stage_id))
                try:
                    self.bus.batch_stages_queued.emit(queued_stage_ids)
                except RuntimeError:
                    pass
                self.bus.log_message.emit(f"开始一键补录修复：共 {len(all_repair_lines)} 句缺漏/损坏/过期台词…")
                res = worker.run(all_repair_lines, stop_event=stop_ev, on_progress=_on_prog, on_stage_active=_on_stage_active)
                self.bus.batch_finished.emit(res.generated, res.skipped, res.failed, res.total)
            except Exception as exc:
                self.logger.exception("一键补录修复异常")
                try:
                    self.bus.log_message.emit(f"[修复异常] {exc}")
                    self.bus.batch_finished.emit(0, 0, 1, 0)
                except RuntimeError:
                    pass

        threading.Thread(target=_run, name="integrity-repair", daemon=True).start()

    def start_batch_afk(self, lines: list[StoryLine]) -> None:
        self._batch_stop = threading.Event()
        stop_ev = self._batch_stop
        worker = BatchAfkWorker(
            db=self.db,
            cache_store=self.cache_store,
            router=self.router,
            tts_client=self.tts_client,
            doctor_nickname=self.config.doctor_nickname,
            concurrency=self.config.batch_concurrency,
        )

        def _on_prog(p: BatchProgress) -> None:
            try:
                self.bus.batch_progress.emit(p.generated, p.skipped, p.failed, p.total, p.last_message)
                if p.stage_id:
                    self.bus.stage_voice_progress.emit(p.stage_id, p.event_kind or "generated")
            except RuntimeError:
                pass

        def _on_stage_active(stage_id: str) -> None:
            try:
                self.bus.stage_voice_progress.emit(stage_id, "synthesizing")
            except RuntimeError:
                pass

        def _run() -> None:
            queued_stage_ids = list(dict.fromkeys(ln.stage_id for ln in lines if ln.stage_id))
            try:
                self.bus.batch_stages_queued.emit(queued_stage_ids)
            except RuntimeError:
                pass
            res = worker.run(lines, stop_event=stop_ev, on_progress=_on_prog, on_stage_active=_on_stage_active)
            self.bus.batch_finished.emit(res.generated, res.skipped, res.failed, res.total)

        threading.Thread(target=_run, daemon=True).start()

    def stop_batch_afk(self) -> None:
        if self._batch_stop is not None:
            self._batch_stop.set()

    def start_visual_afk(self, capture_name: str = "") -> tuple[str, str]:
        self.stop_visual_afk()
        stage_id, display_name = self.cache_store.get_or_create_log_capture_stage(capture_name)
        self.logger.info("启动 Log 视觉挂机: stage_id=%s display_name=%s", stage_id, display_name)
        self._visual_stop = threading.Event()
        stop_ev = self._visual_stop
        scraper = LogVisualScraper(ocr=self.ocr, doctor_nickname=self.config.doctor_nickname)
        worker = VisualAfkWorker(
            scraper=scraper,
            router=self.router,
            cache_store=self.cache_store,
            tts_client=self.tts_client,
            stage_id=stage_id,
            chapter_id="log_visual",
            doctor_nickname=self.config.doctor_nickname,
        )

        def _on_upd(st: VisualAfkStats) -> None:
            state_label = f"{st.last_state} · 待合成 {st.queued}" if st.queued > 0 else st.last_state
            self.bus.visual_afk_update.emit(st.captured_lines, st.synthesized, st.failed, state_label, st.last_message)

        def _run() -> None:
            cap = ScreenCapturer(monitor_index=self.config.capture_monitor_index)
            try:
                worker.run_live(cap, stop_ev, on_update=_on_upd)
            finally:
                cap.close()
                self.bus.cache_stats_changed.emit()
                self.bus.registry_changed.emit()

        threading.Thread(target=_run, daemon=True).start()
        return stage_id, display_name

    def stop_visual_afk(self) -> None:
        if self._visual_stop is not None:
            self._visual_stop.set()
            self._visual_stop = None

    def shutdown_and_quit(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self.logger.info("应用正在退出，释放资源…")
        self.stop_batch_afk()
        self.stop_visual_afk()
        self._handle_toggle_companion(False)
        self.player.stop()
        self.console._force_close = True
        try:
            self.drawer.close()
            self.orb.close()
            self.console.close()
        except Exception:
            pass
        self.tts_client.close()
        self.prts_client.close()
        self.supervisor.stop()
        self.db.close()
        self.log_manager.memory_handler.remove_listener(self._diag_log_listener)
        self.log_manager.close()
        app = QApplication.instance()
        if app is not None:
            app.quit()


def set_windows_app_user_model_id(app_id: str = "PRTS.ArknightsVoiceCompanion") -> None:
    """Register an explicit Windows AppUserModelID so the taskbar uses our custom icon."""
    set_process_app_user_model_id(app_id)


def main() -> int:
    set_windows_app_user_model_id()
    app = QApplication(sys.argv)
    app.setApplicationName("PRTS 语音伴随引擎")
    icon = load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    app.setQuitOnLastWindowClosed(False)
    controller = ArknightsVoiceApp()
    app.aboutToQuit.connect(controller.shutdown_and_quit)
    controller.show_all()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
