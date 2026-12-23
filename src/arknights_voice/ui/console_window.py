"""Background management window: Hamster Console (Spec §6.2, §7.3, §11, §12)."""
from __future__ import annotations

from datetime import datetime
import gc
import inspect
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import threading
from urllib.parse import quote, urlparse
import webbrowser
from typing import Callable

from PySide6.QtCore import QCollator, QEvent, QLocale, QPoint, QSize, Qt, QTimer
from PySide6.QtGui import QDragEnterEvent, QDragMoveEvent, QDropEvent, QStandardItem, QStandardItemModel
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from arknights_voice.routing.local_voice_scanner import (
    RECENT_DOWNLOAD_EXTS,
    LocalVoiceScanReport,
    RecentDownloadAudio,
    archive_reference_clips,
    resolve_character_archive_slug,
    resolve_character_char_id,
    scan_local_voice_folder,
    scan_recent_downloads,
)
from arknights_voice.routing.operator_presets import OPERATOR_PRESETS, discover_voices
from arknights_voice.routing.prts_metadata import PrtsMetadataStore
from arknights_voice.routing.voice_assigner import VoiceAssigner
from arknights_voice.script_parser.loader import (
    ScriptLineCountCache,
    StageScriptInfo,
    load_stage_lines,
    scan_script_directory,
)
from arknights_voice.script_parser.remote_catalog import (
    CATEGORY_META,
    RemoteStoryCatalog,
    load_remote_catalog,
    resolve_local_script_path,
)
from arknights_voice.shared.config import AppConfig, mask_api_key
from arknights_voice.shared.hardware import HardwareProfile, probe_hardware
from arknights_voice.shared.logging_setup import DiagnosticLogManager
from arknights_voice.shared.models import StoryLine
from arknights_voice.storage.cache_store import (
    LIVE_FALLBACK_STAGE_ID,
    CacheStore,
    LogFolderRecord,
    is_log_capture_stage_id,
)
from arknights_voice.storage.integrity import IntegrityAuditReport
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.tts_client.client import (
    TTS_PROTOCOL_SPECS,
    TtsHttpClient,
    _probe_audio_duration_s,
    gather_sibling_clips_for_minimax,
    generate_minimax_voice_id,
    is_cloud_protocol,
    normalize_protocol,
    parse_volcengine_credentials,
    validate_minimax_voice_id,
)
from arknights_voice.tts_client.voice_cloner import (
    VoiceCloneSpec,
    get_voice_clone_spec,
    resolve_clone_protocol,
)
from arknights_voice.ui import dialogs
from arknights_voice.ui.backdrop import ThemedBackdropWidget
from arknights_voice.ui.bus import AppEventBus
from arknights_voice.ui.log_stage_dialog import LogStageLinesDialog
from arknights_voice.ui.official_stage_dialog import OfficialStageVoiceDialog, OfficialVoiceLineRow
from arknights_voice.ui.theme import THEMES, build_console_stylesheet, get_theme_palette, resolve_theme_name


VOICE_ROLE_SCRIPT_INFO = Qt.ItemDataRole.UserRole
VOICE_ROLE_EXTRA_STAGE_ID = Qt.ItemDataRole.UserRole + 1
VOICE_ROLE_NODE_KIND = Qt.ItemDataRole.UserRole + 2     # "log_root" | "log_folder" | "log_stage"
VOICE_ROLE_FOLDER_ID = Qt.ItemDataRole.UserRole + 3     # folder_id for "log_folder"
VOICE_ROLE_FOLDER_DEPTH = Qt.ItemDataRole.UserRole + 4  # 1 or 2 for "log_folder"

_LEADING_DECOR_CHARS = " \t\r\n\"'“”‘’「」『』【】()（）《》〈〉·•-_"
_ZH_PINYIN_COLLATOR: QCollator | None = None


def _get_zh_pinyin_collator() -> QCollator:
    global _ZH_PINYIN_COLLATOR
    if _ZH_PINYIN_COLLATOR is None:
        col = QCollator(QLocale("zh_CN"))
        col.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        _ZH_PINYIN_COLLATOR = col
    return _ZH_PINYIN_COLLATOR


def _is_cjk_char(ch: str) -> bool:
    code = ord(ch)
    return (
        0x4E00 <= code <= 0x9FFF
        or 0x3400 <= code <= 0x4DBF
        or 0xF900 <= code <= 0xFAFF
        or 0x20000 <= code <= 0x2A6DF
    )


def registry_display_sort_key(display_name: str, sprite_id: str = "") -> tuple:
    """Sort key: Chinese (zh_CN Pinyin A-Z) -> English (A-Z) -> Digits (0-9) -> Symbols."""
    raw = (display_name or "").strip()
    core = raw.lstrip(_LEADING_DECOR_CHARS) or raw
    if not core:
        group = 3
    else:
        first = core[0]
        if _is_cjk_char(first):
            group = 0
        elif first.isalpha():
            group = 1
        elif first.isdigit():
            group = 2
        else:
            group = 3

    col = _get_zh_pinyin_collator()
    if group == 0:
        primary = col.sortKey(core)
    elif group in (1, 2):
        primary = col.sortKey(core.lower())
    else:
        primary = col.sortKey(raw.lower())
    return (group, primary, raw.lower(), (sprite_id or "").lower())


def _extract_dropped_audio_paths(urls) -> list[Path]:
    """Extract supported local audio files from Qt drag-and-drop QUrl list (expands 1-level folders)."""
    out: list[Path] = []
    seen: set[Path] = set()
    for url in urls or []:
        if not url.isLocalFile():
            continue
        raw = Path(url.toLocalFile())
        if raw.is_file() and raw.suffix.lower() in RECENT_DOWNLOAD_EXTS:
            rp = raw.resolve()
            if rp not in seen:
                seen.add(rp)
                out.append(rp)
        elif raw.is_dir():
            count_in_dir = 0
            try:
                for child in sorted(raw.iterdir()):
                    if child.is_file() and child.suffix.lower() in RECENT_DOWNLOAD_EXTS:
                        rp = child.resolve()
                        if rp not in seen:
                            seen.add(rp)
                            out.append(rp)
                            count_in_dir += 1
                            if count_in_dir >= 20:
                                break
            except OSError:
                pass
    return out


class _AudioDropDialog(QDialog):
    """QDialog subclass accepting external audio file/folder drag-and-drop from Windows Explorer."""

    def __init__(
        self,
        parent: QWidget | None = None,
        on_audio_dropped: Callable[[list[Path]], None] | None = None,
        on_invalid_drop: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_audio_dropped = on_audio_dropped
        self._on_invalid_drop = on_invalid_drop
        self.setAcceptDrops(True)

    def set_drop_handlers(
        self,
        on_audio_dropped: Callable[[list[Path]], None] | None,
        on_invalid_drop: Callable[[], None] | None = None,
    ) -> None:
        self._on_audio_dropped = on_audio_dropped
        self._on_invalid_drop = on_invalid_drop

    def ingest_dropped_paths(self, paths: list[Path]) -> int:
        valid = [
            Path(p).resolve()
            for p in paths
            if Path(p).is_file() and Path(p).suffix.lower() in RECENT_DOWNLOAD_EXTS
        ]
        if valid and self._on_audio_dropped is not None:
            self._on_audio_dropped(valid)
            return len(valid)
        if not valid and self._on_invalid_drop is not None:
            self._on_invalid_drop()
        return 0

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            for url in mime.urls():
                if url.isLocalFile():
                    p = Path(url.toLocalFile())
                    if p.is_dir() or p.suffix.lower() in RECENT_DOWNLOAD_EXTS:
                        event.acceptProposedAction()
                        return
        event.ignore()

    def dragMoveEvent(self, event: QDragMoveEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is not None and mime.hasUrls():
            event.acceptProposedAction()
            return
        event.ignore()

    def dropEvent(self, event: QDropEvent) -> None:  # noqa: N802
        mime = event.mimeData()
        if mime is None or not mime.hasUrls():
            event.ignore()
            return
        paths = _extract_dropped_audio_paths(mime.urls())
        if paths:
            self.ingest_dropped_paths(paths)
            event.acceptProposedAction()
        else:
            if self._on_invalid_drop is not None:
                self._on_invalid_drop()
            event.ignore()


class _ElidingLabel(QLabel):
    """Single-line QLabel that cleanly elides overflow text on resize without pushing or overlapping siblings."""

    def __init__(self, text: str = "", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._full_text: str = ""
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:  # type: ignore[override]
        self._full_text = str(text or "")
        self.setToolTip(self._full_text)
        self._update_elided()

    def text(self) -> str:  # type: ignore[override]
        return self._full_text

    def displayed_text(self) -> str:
        return super().text()

    def minimumSizeHint(self) -> QSize:
        h = max(18, super().minimumSizeHint().height())
        return QSize(80, h)

    def _update_elided(self) -> None:
        avail = self.contentsRect().width()
        if avail <= 4:
            super().setText(self._full_text)
            return
        elided = self.fontMetrics().elidedText(self._full_text, Qt.TextElideMode.ElideRight, avail)
        super().setText(elided)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._update_elided()

    def changeEvent(self, event) -> None:
        super().changeEvent(event)
        if event.type() in (QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self._update_elided()


class _VoiceTreeWidget(QTreeWidget):
    """Voice Tree with long-press drag-and-drop strictly scoped to Log/live capture items & 2-level folders."""

    def __init__(
        self,
        on_drop_move: Callable[[str, str, str, int | None], None],
        is_drag_blocked: Callable[[], bool],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_drop_move = on_drop_move
        self._is_drag_blocked = is_drag_blocked
        self._drag_source_item: QTreeWidgetItem | None = None
        self._press_item: QTreeWidgetItem | None = None

        self._hold_timer = QTimer(self)
        self._hold_timer.setSingleShot(True)
        self._hold_timer.setInterval(200)
        self._hold_timer.timeout.connect(self._on_long_press_ready)

        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDropIndicatorShown(True)
        self.setAutoExpandDelay(500)
        self.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.setDefaultDropAction(Qt.DropAction.MoveAction)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

    @staticmethod
    def _is_draggable_item(item: QTreeWidgetItem | None) -> bool:
        if item is None:
            return False
        try:
            return str(item.data(0, VOICE_ROLE_NODE_KIND) or "") in ("log_folder", "log_stage")
        except RuntimeError:
            return False

    @staticmethod
    def _item_has_child_folder(item: QTreeWidgetItem) -> bool:
        for i in range(item.childCount()):
            child = item.child(i)
            if child is not None and str(child.data(0, VOICE_ROLE_NODE_KIND) or "") == "log_folder":
                return True
        return False

    def _clear_hold_feedback(self) -> None:
        self._hold_timer.stop()
        self._press_item = None
        self.viewport().unsetCursor()

    def clear(self) -> None:
        self._clear_hold_feedback()
        self._drag_source_item = None
        super().clear()

    def _on_long_press_ready(self) -> None:
        if self._press_item is not None and not self._is_drag_blocked():
            self.viewport().setCursor(Qt.CursorShape.ClosedHandCursor)

    def mousePressEvent(self, event) -> None:
        self._clear_hold_feedback()
        if event.button() == Qt.MouseButton.LeftButton:
            item = self.itemAt(event.position().toPoint())
            if self._is_draggable_item(item) and not self._is_drag_blocked():
                self._press_item = item
                self._hold_timer.start()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._clear_hold_feedback()
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._clear_hold_feedback()
        super().leaveEvent(event)

    def resolve_drop_target(
        self,
        src_item: QTreeWidgetItem | None,
        target: QTreeWidgetItem | None,
        indicator: QAbstractItemView.DropIndicatorPosition,
    ) -> tuple[str, str, str, int | None] | None:
        """Validate and resolve a drag-drop onto Log capture root / L1 / L2 folder.

        Returns (item_kind: 'folder'|'stage', item_id, target_container_id, insert_index) or None.
        Enforces strict isolation from ArknightsGameData and max folder nesting depth = 2.
        """
        if src_item is None or self._is_drag_blocked():
            return None
        try:
            src_kind = str(src_item.data(0, VOICE_ROLE_NODE_KIND) or "")
        except RuntimeError:
            return None
        if src_kind == "log_stage":
            api_kind = "stage"
            src_id = str(src_item.data(0, VOICE_ROLE_EXTRA_STAGE_ID) or "")
        elif src_kind == "log_folder":
            api_kind = "folder"
            src_id = str(src_item.data(0, VOICE_ROLE_FOLDER_ID) or "")
        else:
            return None
        if not src_id:
            return None

        if target is None or indicator == QAbstractItemView.DropIndicatorPosition.OnViewport:
            return None

        tgt_kind = str(target.data(0, VOICE_ROLE_NODE_KIND) or "")
        if tgt_kind not in ("log_root", "log_folder", "log_stage"):
            return None

        # Prevent dropping a node onto itself or any of its own descendants
        anc: QTreeWidgetItem | None = target
        while anc is not None:
            if anc is src_item:
                return None
            anc = anc.parent()

        if indicator == QAbstractItemView.DropIndicatorPosition.OnItem:
            if tgt_kind == "log_root":
                return api_kind, src_id, "", target.childCount()
            if tgt_kind == "log_folder":
                tgt_fid = str(target.data(0, VOICE_ROLE_FOLDER_ID) or "")
                tgt_depth = int(target.data(0, VOICE_ROLE_FOLDER_DEPTH) or 1)
                if not tgt_fid:
                    return None
                if api_kind == "folder":
                    if tgt_depth >= 2 or self._item_has_child_folder(src_item):
                        return None
                return api_kind, src_id, tgt_fid, target.childCount()
            return None

        if indicator in (
            QAbstractItemView.DropIndicatorPosition.AboveItem,
            QAbstractItemView.DropIndicatorPosition.BelowItem,
        ):
            if tgt_kind == "log_root":
                return None
            parent = target.parent()
            if parent is None:
                return None
            parent_kind = str(parent.data(0, VOICE_ROLE_NODE_KIND) or "")
            if parent_kind == "log_root":
                target_cid = ""
                parent_depth = 0
            elif parent_kind == "log_folder":
                target_cid = str(parent.data(0, VOICE_ROLE_FOLDER_ID) or "")
                parent_depth = int(parent.data(0, VOICE_ROLE_FOLDER_DEPTH) or 1)
                if not target_cid:
                    return None
            else:
                return None

            if api_kind == "folder":
                if parent_depth >= 2:
                    return None
                if parent_depth == 1 and self._item_has_child_folder(src_item):
                    return None

            idx = parent.indexOfChild(target) + (
                1 if indicator == QAbstractItemView.DropIndicatorPosition.BelowItem else 0
            )
            return api_kind, src_id, target_cid, idx

        return None

    def startDrag(self, supportedActions) -> None:
        src = self.currentItem()
        if src is None:
            sel = self.selectedItems()
            src = sel[0] if sel else None
        if not self._is_draggable_item(src) or self._is_drag_blocked():
            self._clear_hold_feedback()
            return
        self._drag_source_item = src
        self._clear_hold_feedback()
        try:
            super().startDrag(supportedActions)
        finally:
            self._drag_source_item = None

    def dragEnterEvent(self, event) -> None:
        if event.source() is not self or self._is_drag_blocked():
            event.ignore()
            return
        src = self._drag_source_item or self.currentItem()
        if not self._is_draggable_item(src):
            event.ignore()
            return
        super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.source() is not self or self._is_drag_blocked():
            event.ignore()
            return
        super().dragMoveEvent(event)
        pos = event.position().toPoint()
        target = self.itemAt(pos)
        indicator = self.dropIndicatorPosition()
        src = self._drag_source_item or self.currentItem()
        if self.resolve_drop_target(src, target, indicator) is None:
            event.ignore()
        else:
            event.setDropAction(Qt.DropAction.MoveAction)
            event.accept()

    def dropEvent(self, event) -> None:
        if event.source() is not self or self._is_drag_blocked():
            event.ignore()
            return
        pos = event.position().toPoint()
        target = self.itemAt(pos)
        indicator = self.dropIndicatorPosition()
        src = self._drag_source_item or self.currentItem()
        resolved = self.resolve_drop_target(src, target, indicator)
        if resolved is None:
            event.ignore()
            return
        api_kind, src_id, target_cid, idx = resolved
        # Prevent QAbstractItemView::startDrag from mutating/deleting rows after dropEvent returns;
        # persist and rebuild tree safely on the next event loop tick.
        event.setDropAction(Qt.DropAction.IgnoreAction)
        event.accept()
        QTimer.singleShot(0, lambda k=api_kind, i=src_id, c=target_cid, p=idx: self._on_drop_move(k, i, c, p))


class HamsterConsoleWindow(QMainWindow):
    """Modern management console for batch AFK rendering, voice registry, and settings."""

    MAX_LOG_LINES = 5000  # Ring buffer limit (Feasibility Report §1.1.2)

    def __init__(
        self,
        config: AppConfig,
        config_path: Path,
        cache_store: CacheStore,
        registry_repo: VoiceRegistryRepository,
        bus: AppEventBus,
        on_start_batch: Callable[[list[StoryLine]], None],
        on_stop_batch: Callable[[], None],
        on_start_visual_afk: Callable[..., object],
        on_stop_visual_afk: Callable[[], None],
        on_config_saved: Callable[[AppConfig], None],
        on_check_backend: Callable[[], tuple[bool, str]],
        on_start_backend: Callable[[], bool],
        on_start_batch_stages: Callable[[list[StageScriptInfo]], None] | None = None,
        on_fetch_remote_catalog: Callable[[], None] | None = None,
        on_download_scripts_only: Callable[[list[StageScriptInfo]], None] | None = None,
        on_run_integrity_check: Callable[[list[StageScriptInfo], bool, str], None] | None = None,
        on_repair_integrity: Callable[[IntegrityAuditReport], None] | None = None,
        remote_catalog_path: Path | None = None,
        remote_scripts_dir: Path | None = None,
        line_count_cache: ScriptLineCountCache | None = None,
        hardware: HardwareProfile | None = None,
        on_unload_vram: Callable[[], bool] | None = None,
        on_synthesize_log_line: Callable[[str], tuple[bool, str]] | None = None,
        on_play_audio: Callable[[Path, Callable[[], None] | None], None] | None = None,
        on_stop_audio: Callable[[], None] | None = None,
        on_sync_prts_metadata: Callable[[], None] | None = None,
        on_import_voiced_operators: Callable[[], bool] | None = None,
        prts_metadata: PrtsMetadataStore | None = None,
        on_start_minimax_clone: Callable[..., bool] | None = None,
        on_fetch_remote_ref_audio: Callable[..., bool] | None = None,
        on_set_local_voice_library: Callable[[str], None] | None = None,
        on_test_story_mirror: Callable[[str], tuple[bool, str]] | None = None,
        on_test_remote_ref_source: Callable[[str, str], tuple[bool, str]] | None = None,
        on_quit_app: Callable[[], None] | None = None,
        get_ocr_device: Callable[[], str] | None = None,
        log_manager: DiagnosticLogManager | None = None,
    ) -> None:
        super().__init__()
        self.setWindowTitle("PRTS 语音伴随引擎 · 仓鼠控制台")
        self.resize(1160, 760)
        self.setMinimumSize(980, 660)

        self.config = config
        self.config_path = config_path
        self.cache_store = cache_store
        self.registry_repo = registry_repo
        self.bus = bus
        self.hardware = hardware or probe_hardware()
        self.log_manager = log_manager
        self._on_start_batch = on_start_batch
        self._on_start_batch_stages = on_start_batch_stages
        self._on_stop_batch = on_stop_batch
        self._on_start_visual_afk = on_start_visual_afk
        self._on_stop_visual_afk = on_stop_visual_afk
        self._on_config_saved = on_config_saved
        self._on_check_backend = on_check_backend
        self._on_start_backend = on_start_backend
        self._on_fetch_remote_catalog = on_fetch_remote_catalog
        self._on_download_scripts_only = on_download_scripts_only
        self._on_run_integrity_check = on_run_integrity_check
        self._on_repair_integrity = on_repair_integrity
        self._on_unload_vram = on_unload_vram
        self._on_synthesize_log_line = on_synthesize_log_line
        self._on_play_audio = on_play_audio
        self._on_stop_audio = on_stop_audio
        self._on_sync_prts_metadata = on_sync_prts_metadata
        self._on_import_voiced_operators = on_import_voiced_operators
        self._prts_metadata = prts_metadata
        self._on_start_minimax_clone = on_start_minimax_clone
        self._on_fetch_remote_ref_audio = on_fetch_remote_ref_audio
        self._on_set_local_voice_library = on_set_local_voice_library
        self._on_test_story_mirror = on_test_story_mirror
        self._on_test_remote_ref_source = on_test_remote_ref_source
        self._ref_audio_fetch_listener: Callable[[bool, str, str, list], None] | None = None
        self._ref_source_test_listener: Callable[[bool, str], None] | None = None
        self._minimax_cloning = False
        self._on_quit_app = on_quit_app
        self._get_ocr_device = get_ocr_device
        self._force_close = False

        self._remote_catalog_path = remote_catalog_path or (config.data_path / "remote_story_catalog.json")
        self._remote_scripts_dir = remote_scripts_dir or (config.data_path / "remote_scripts")
        self._line_count_cache = line_count_cache or ScriptLineCountCache(config.data_path / "script_line_counts.json")
        self._remote_catalog: RemoteStoryCatalog | None = load_remote_catalog(self._remote_catalog_path)
        self._tree_mode: str = "remote" if self._remote_catalog is not None else "local"

        self._chapters: dict[str, list[StageScriptInfo]] = {}
        self._stage_tree_items: dict[str, QTreeWidgetItem] = {}       # Text tree leaf map
        self._voice_tree_items: dict[str, QTreeWidgetItem] = {}       # Voice tree leaf map (script stages)
        self._extra_voice_tree_items: dict[str, QTreeWidgetItem] = {}  # Voice tree extra/Log leaf map
        self._log_folder_items: dict[str, QTreeWidgetItem] = {}        # Voice tree Log folder map (L1 & L2)
        self._log_root_item: QTreeWidgetItem | None = None             # Voice tree Log root container
        self._stage_dl_states: dict[str, str] = {}     # stage_id -> "queued" | "downloading" | "failed"
        self._stage_voice_states: dict[str, str] = {}  # stage_id -> "queued" | "voicing"
        self._voice_stage_counts: dict[str, tuple[int, int]] = {}
        self._voice_total_done: int = 0
        self._voice_total_lines: int = 0
        self._pending_voice_stage_updates: set[str] = set()
        self._active_batch_stage_ids: set[str] = set()
        self._last_visual_synth_count: int = 0
        self._summary_map: dict[str, dict] = {}
        self._afk_running = False
        self._active_afk_track: str = ""  # "batch" | "visual" | "download" | ""
        self._voice_flush_timer = QTimer(self)
        self._voice_flush_timer.setSingleShot(True)
        self._voice_flush_timer.setInterval(60)
        self._voice_flush_timer.timeout.connect(self._flush_pending_voice_updates)
        self._reg_search_timer = QTimer(self)
        self._reg_search_timer.setSingleShot(True)
        self._reg_search_timer.setInterval(120)
        self._reg_search_timer.timeout.connect(self._on_reg_filter_changed)
        self._reg_page_size: int = 50
        self._reg_current_page: int = 1
        self._reg_total_pages: int = 1
        self._reg_filtered_count: int = 0
        self._reg_total_count: int = 0
        self._shared_voice_model_key: tuple | None = None
        self._shared_voice_model: QStandardItemModel | None = None
        self._shared_voice_index_by_id: dict[str, int] = {}
        zf, zm = discover_voices(config.kokoro_dir / "voices")
        self._female_voices = zf
        self._male_voices = zm
        self._all_voices = zf + zm

        central = ThemedBackdropWidget(config.theme, self)
        self._central_backdrop = central
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        # Unified PRTS tactical two-row masthead bar (never overlaps when resizing window)
        masthead = QFrame()
        masthead.setProperty("masthead", True)
        self.masthead_frame = masthead
        mast_lay = QVBoxLayout(masthead)
        mast_lay.setContentsMargins(12, 8, 10, 8)
        mast_lay.setSpacing(6)

        row_brand = QHBoxLayout()
        row_brand.setContentsMargins(0, 0, 0, 0)
        row_brand.setSpacing(10)
        brand_lbl = QLabel("PRTS 语音伴随引擎")
        brand_lbl.setProperty("role", "brand")
        brand_lbl.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Preferred)
        self.brand_lbl = brand_lbl
        watermark = QLabel("⚠️ 离线 AI 合成语音，非官方配音 · 内存零侵入 · AGPL-3.0")
        watermark.setProperty("watermark", True)
        watermark.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        self.watermark_lbl = watermark
        row_brand.addWidget(brand_lbl)
        row_brand.addWidget(watermark)
        row_brand.addStretch(1)

        row_status = QHBoxLayout()
        row_status.setContentsMargins(0, 0, 0, 0)
        row_status.setSpacing(10)
        gpu_short = (
            f"🖥️ {self.hardware.primary_gpu.name} ({self.hardware.primary_gpu.vram_total_mb / 1024:.0f}GB)"
            if self.hardware.primary_gpu
            else "🖥️ 纯 CPU 模式"
        )
        self.gpu_badge_lbl = QLabel(gpu_short)
        self.gpu_badge_lbl.setToolTip(self.hardware.summary)
        self.gpu_badge_lbl.setProperty("role", "accent_text")
        self.gpu_badge_lbl.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Preferred)
        status_sep = QLabel("·")
        status_sep.setProperty("role", "muted")
        self.backend_status_lbl = _ElidingLabel("TTS 后端: 检测中…")
        self.backend_status_lbl.setProperty("role", "secondary")
        self.btn_start_backend = QPushButton("启动本地 L1 后端")
        self.btn_start_backend.setProperty("compact", True)
        self.btn_start_backend.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.btn_start_backend.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start_backend.clicked.connect(self._handle_start_backend)

        row_status.addWidget(self.gpu_badge_lbl)
        row_status.addWidget(status_sep)
        row_status.addWidget(self.backend_status_lbl, 1)
        row_status.addWidget(self.btn_start_backend)

        mast_lay.addLayout(row_brand)
        mast_lay.addLayout(row_status)
        root.addWidget(masthead)

        self.tabs = QTabWidget()
        self.tabs.setObjectName("mainTabs")
        root.addWidget(self.tabs, 1)

        self.tabs.addTab(self._build_afk_tab(), "⚡ 双轨挂机与章节树")
        self.tabs.addTab(self._build_registry_tab(), "🎙️ 音色路由与手动导入")
        self.tabs.addTab(self._build_settings_tab(), "⚙️ 引擎与环境设置")
        self.diag_tab_index = self.tabs.addTab(self._build_diagnostics_tab(), "📋 诊断日志")

        self._connect_bus()
        self.apply_theme(config.theme)
        self.reload_script_tree()
        self.reload_registry_table()
        self.reload_diagnostic_log_view()

        # Poll TTS backend health gently in background thread so warming -> online updates automatically
        self._health_timer = QTimer(self)
        self._health_timer.setInterval(3000)
        self._health_timer.timeout.connect(self.refresh_backend_health)
        self._health_timer.start()
        QTimer.singleShot(400, self.refresh_backend_health)

    def _build_close_prompt_text(self) -> str:
        base = (
            "请选择关闭仓鼠控制台后的操作：\n\n"
            "• 后台运行：隐藏控制台窗口，保留 PRTS 悬浮球与后台服务，随时可右键悬浮球重新打开。\n"
            "• 完全退出：停止全部挂机、实时伴随及本地 TTS 后端进程并彻底退出程序。"
        )
        if self._afk_running:
            return (
                "⚠️ 当前有挂机或下载任务正在运行！\n"
                "选择「后台运行」可继续执行；选择「完全退出」将安全停止任务并关闭程序。\n\n"
                + base
            )
        return base

    def prompt_close_action(self) -> str:
        """Ask the user whether clicking X should run in background, quit completely, or cancel."""
        box = QMessageBox(self)
        box.setWindowTitle("退出确认 · PRTS 语音伴随引擎")
        box.setIcon(QMessageBox.Icon.Question)
        box.setText(self._build_close_prompt_text())
        btn_bg = box.addButton("🌙 后台运行（保留悬浮球）", QMessageBox.ButtonRole.AcceptRole)
        btn_quit = box.addButton("🚪 完全退出", QMessageBox.ButtonRole.DestructiveRole)
        btn_cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(btn_bg)
        box.setEscapeButton(btn_cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked == btn_bg:
            return "background"
        if clicked == btn_quit:
            return "quit"
        return "cancel"

    def closeEvent(self, event) -> None:
        if not self._force_close and event.spontaneous():
            action = self.prompt_close_action()
            if action == "cancel":
                event.ignore()
                return
            if action == "background":
                event.ignore()
                if hasattr(self, "_health_timer"):
                    self._health_timer.stop()
                self.hide()
                self.append_log("仓鼠控制台已转入后台运行，可右键 PRTS 悬浮球随时重新打开。")
                return
            # action == "quit"
            self._force_close = True
            if hasattr(self, "_health_timer"):
                self._health_timer.stop()
            if hasattr(self, "_voice_flush_timer"):
                self._voice_flush_timer.stop()
            super().closeEvent(event)
            if self._on_quit_app is not None:
                self._on_quit_app()
            return

        if hasattr(self, "_health_timer"):
            self._health_timer.stop()
        if hasattr(self, "_voice_flush_timer"):
            self._voice_flush_timer.stop()
        super().closeEvent(event)

    def apply_theme(self, theme_name: str) -> None:
        self._active_theme_name = theme_name
        if hasattr(self, "_central_backdrop"):
            self._central_backdrop.set_theme(theme_name)
        self.setStyleSheet(build_console_stylesheet(theme_name))
        last_health = getattr(self, "_last_backend_health", None)
        if last_health is not None:
            self._apply_backend_health(last_health[0], last_health[1])

    def _connect_bus(self) -> None:
        self.bus.batch_progress.connect(self._on_batch_progress)
        self.bus.batch_stages_queued.connect(self._on_batch_stages_queued)
        self.bus.stage_voice_progress.connect(self._on_stage_voice_progress)
        self.bus.batch_finished.connect(self._on_batch_finished)
        self.bus.remote_catalog_fetched.connect(self._on_remote_catalog_fetched)
        self.bus.stage_download_progress.connect(self._on_stage_download_progress)
        self.bus.stage_download_state.connect(self._on_stage_download_state)
        self.bus.script_download_finished.connect(self._on_script_download_finished)
        self.bus.integrity_progress.connect(self._on_integrity_progress)
        self.bus.integrity_finished.connect(self._on_integrity_finished)
        self.bus.visual_afk_update.connect(self._on_visual_afk_update)
        self.bus.log_message.connect(self.append_log)
        self.bus.diagnostic_log.connect(self._on_diagnostic_log_line)
        self.bus.backend_health_updated.connect(self._apply_backend_health)
        self.bus.connection_test_finished.connect(self._on_connection_test_finished)
        self.bus.mirror_test_finished.connect(self._on_mirror_test_finished)
        self.bus.ref_source_test_finished.connect(self._on_ref_source_test_finished)
        self.bus.prts_metadata_synced.connect(self._on_prts_metadata_synced)
        self.bus.voiced_operators_imported.connect(self._on_voiced_operators_imported)
        self.bus.minimax_clone_progress.connect(self._on_minimax_clone_progress)
        self.bus.minimax_clone_finished.connect(self._on_minimax_clone_finished)
        self.bus.ref_audio_fetch_progress.connect(self._on_ref_audio_fetch_progress)
        self.bus.ref_audio_fetch_finished.connect(self._on_ref_audio_fetch_finished)
        self.bus.cache_stats_changed.connect(self.reload_script_tree)
        self.bus.registry_changed.connect(self.reload_registry_table)

    # ---------------- Tab 1: Chapter Tree + Dual-Track AFK ----------------

    def _build_afk_tab(self) -> QWidget:
        page = QWidget()
        layout = QHBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.setChildrenCollapsible(False)
        layout.addWidget(splitter)

        # Left pane: Chapter Tree (Online ArknightsGameData Catalog + Local Directory)
        left = QWidget()
        l_lay = QVBoxLayout(left)
        l_lay.setContentsMargins(0, 0, 6, 0)
        l_lay.setSpacing(8)

        l_hdr = QHBoxLayout()
        l_hdr.setSpacing(6)
        self.tree_source_lbl = QLabel("剧本章节树")
        self.tree_source_lbl.setProperty("role", "section_title")
        self.btn_fetch_online = QPushButton("🌐 抓取在线目录")
        self.btn_fetch_online.setProperty("compact", True)
        self.btn_fetch_online.setProperty("primary", True)
        self.btn_fetch_online.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_fetch_online.setToolTip("一键从 ArknightsGameData 拉取全游戏剧情目录（勾选后再按需下载剧情正文）")
        self.btn_fetch_online.clicked.connect(self._handle_fetch_online_catalog)
        btn_dir = QPushButton("📁 本地目录")
        btn_dir.setProperty("compact", True)
        btn_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_dir.setToolTip("切换并选择本地解包剧本文件夹")
        btn_dir.clicked.connect(self._choose_script_dir)
        btn_refresh = QPushButton("🔄")
        btn_refresh.setProperty("compact", True)
        btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_refresh.setToolTip("刷新章节缓存状态")
        btn_refresh.setFixedWidth(32)
        btn_refresh.clicked.connect(self.reload_script_tree)
        l_hdr.addWidget(self.tree_source_lbl, 1)
        l_hdr.addWidget(self.btn_fetch_online)
        l_hdr.addWidget(btn_dir)
        l_hdr.addWidget(btn_refresh)
        l_lay.addLayout(l_hdr)

        search_row = QHBoxLayout()
        search_row.setSpacing(6)
        self.tree_search_edit = QLineEdit()
        self.tree_search_edit.setPlaceholderText("🔍 搜索章节 / 关卡（如：破碎日冕、孤星、10-1）…")
        self.tree_search_edit.setClearButtonEnabled(True)
        self.tree_search_edit.textChanged.connect(self._filter_chapter_tree)
        self.btn_clear_tree_checks = QPushButton("☐ 清空勾选")
        self.btn_clear_tree_checks.setProperty("compact", True)
        self.btn_clear_tree_checks.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_clear_tree_checks.setToolTip("取消文本树与语音树中的所有已勾选项")
        self.btn_clear_tree_checks.clicked.connect(self._clear_all_tree_checks)
        self.btn_delete_checked = QPushButton("🗑️ 删除勾选")
        self.btn_delete_checked.setProperty("ghost_danger", True)
        self.btn_delete_checked.setProperty("compact", True)
        self.btn_delete_checked.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_delete_checked.setToolTip("批量删除当前页签（文本树删已下剧本 / 语音树删已缓存语音）中已勾选的条目")
        self.btn_delete_checked.clicked.connect(self._handle_delete_checked_tree_items)
        search_row.addWidget(self.tree_search_edit, 1)
        search_row.addWidget(self.btn_clear_tree_checks)
        search_row.addWidget(self.btn_delete_checked)
        l_lay.addLayout(search_row)

        # Dual sub-trees: Text Tree (downloaded scripts) vs Voice Tree (cached voices)
        self.tree_tabs = QTabWidget()
        self.tree_tabs.setProperty("subtabs", True)

        self.chapter_tree = QTreeWidget()
        self.chapter_tree.setHeaderLabels(["章节 / 关卡（剧情文本）", "文本状态"])
        self.chapter_tree.setColumnWidth(0, 245)
        self.chapter_tree.setIndentation(18)
        self.chapter_tree.itemDoubleClicked.connect(self._on_text_tree_double_clicked)
        self.chapter_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.chapter_tree.customContextMenuRequested.connect(self._on_text_tree_context_menu)

        self.voice_tree = _VoiceTreeWidget(
            on_drop_move=self._handle_log_tree_drop,
            is_drag_blocked=lambda: bool(hasattr(self, "tree_search_edit") and self.tree_search_edit.text().strip()),
        )
        self.voice_tree.setHeaderLabels(["章节 / 关卡（配音缓存）", "配音进度"])
        self.voice_tree.setColumnWidth(0, 245)
        self.voice_tree.setIndentation(18)
        self.voice_tree.itemDoubleClicked.connect(self._on_voice_tree_double_clicked)
        self.voice_tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.voice_tree.customContextMenuRequested.connect(self._on_voice_tree_context_menu)

        self.tree_tabs.addTab(self.chapter_tree, "📄 文本树")
        self.tree_tabs.addTab(self.voice_tree, "🎙️ 语音树")
        l_lay.addWidget(self.tree_tabs, 1)

        tree_tip = QLabel(
            "💡 提示：双击「文本树」可预览剧本；双击「语音树」可查看明细；「实时 / Log 捕获语音」支持长按拖动排序，右键可重命名或创建双层文件夹。"
        )
        tree_tip.setProperty("role", "hint")
        tree_tip.setWordWrap(True)
        l_lay.addWidget(tree_tip)
        splitter.addWidget(left)

        # Right pane: Dual-track AFK cards + progress + ring-buffer logs
        right = QWidget()
        r_lay = QVBoxLayout(right)
        r_lay.setContentsMargins(8, 0, 0, 0)
        r_lay.setSpacing(10)

        # Dual-track equal-weight clickable radio cards (Spec §7)
        cards_row = QHBoxLayout()
        cards_row.setSpacing(10)
        self.track_group = QButtonGroup(self)

        class _ClickableCard(QFrame):
            def __init__(self, on_click: Callable[[], None]) -> None:
                super().__init__()
                self._on_click = on_click
                self.setProperty("card", True)
                self.setCursor(Qt.CursorShape.PointingHandCursor)

            def mousePressEvent(self, event) -> None:
                if event.button() == Qt.MouseButton.LeftButton:
                    self._on_click()
                super().mousePressEvent(event)

        self.radio_batch = QRadioButton("⚡ 后台极速挂机（数据流）")
        self.radio_batch.setCursor(Qt.CursorShape.PointingHandCursor)
        self.radio_visual = QRadioButton("👁️ Log 视觉挂机（屏幕捕获）")
        self.radio_visual.setCursor(Qt.CursorShape.PointingHandCursor)

        self.card_batch = _ClickableCard(lambda: self.radio_batch.setChecked(True))
        c1_lay = QVBoxLayout(self.card_batch)
        c1_lay.setContentsMargins(14, 12, 14, 12)
        c1_lay.setSpacing(6)
        c1_hint = QLabel("一键抓取 ArknightsGameData 全游戏目录并按需下载选中章节，或解析本地剧本批量渲染，无需打开游戏。")
        c1_hint.setWordWrap(True)
        c1_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        c1_hint.setProperty("role", "muted")
        c1_lay.addWidget(self.radio_batch)
        c1_lay.addWidget(c1_hint)
        c1_lay.addStretch(1)

        class _SelectTrackLineEdit(QLineEdit):
            def __init__(self, on_focus: Callable[[], None]) -> None:
                super().__init__()
                self._on_focus = on_focus

            def mousePressEvent(self, event) -> None:
                self._on_focus()
                super().mousePressEvent(event)

            def focusInEvent(self, event) -> None:
                self._on_focus()
                super().focusInEvent(event)

        self.card_visual = _ClickableCard(lambda: self.radio_visual.setChecked(True))
        c2_lay = QVBoxLayout(self.card_visual)
        c2_lay.setContentsMargins(14, 12, 14, 12)
        c2_lay.setSpacing(6)
        c2_hint = QLabel("进入游戏内 Log 界面并保持贴底；上滑查看历史时只补缓存，不重复配音。适用于 Day-1 新版本。")
        c2_hint.setWordWrap(True)
        c2_hint.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        c2_hint.setProperty("role", "muted")
        visual_name_row = QHBoxLayout()
        visual_name_row.setContentsMargins(0, 4, 0, 0)
        visual_name_row.setSpacing(6)
        visual_name_lbl = QLabel("捕获名称:")
        visual_name_lbl.setProperty("role", "secondary")
        self.visual_name_edit = _SelectTrackLineEdit(lambda: self.radio_visual.setChecked(True))
        self.visual_name_edit.setPlaceholderText("可选：如 新活动 EX-1（留空写入默认分组）")
        self.visual_name_edit.setClearButtonEnabled(True)
        self.visual_name_edit.setToolTip(
            "为本次 Log 视觉挂机指定易读分组名称（底层自动使用独立 log_cap_* ID，绝不与 ArknightsGameData 冲突；留空写入默认分组）"
        )
        visual_name_row.addWidget(visual_name_lbl)
        visual_name_row.addWidget(self.visual_name_edit, 1)
        c2_lay.addWidget(self.radio_visual)
        c2_lay.addWidget(c2_hint)
        c2_lay.addLayout(visual_name_row)

        self.track_group.addButton(self.radio_batch, 1)
        self.track_group.addButton(self.radio_visual, 2)
        self.radio_batch.toggled.connect(self._sync_track_card_styles)
        self.radio_visual.toggled.connect(self._sync_track_card_styles)
        self.radio_batch.setChecked(True)
        self._sync_track_card_styles()

        cards_row.addWidget(self.card_batch, 1)
        cards_row.addWidget(self.card_visual, 1)
        r_lay.addLayout(cards_row)

        # Control buttons + progress bar
        ctrl = QHBoxLayout()
        ctrl.setSpacing(8)
        self.btn_download_scripts = QPushButton("📥 下载剧本")
        self.btn_download_scripts.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_download_scripts.setToolTip(
            "仅下载勾选章节的文本剧本并统计精确总句数（不开始语音合成，1~2秒完成）"
        )
        self.btn_download_scripts.clicked.connect(self._handle_download_scripts_only)
        self.btn_start_afk = QPushButton("▶ 开始挂机")
        self.btn_start_afk.setProperty("primary", True)
        self.btn_start_afk.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_start_afk.clicked.connect(self._handle_start_afk)
        self.btn_stop_afk = QPushButton("■ 停止")
        self.btn_stop_afk.setProperty("danger", True)
        self.btn_stop_afk.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop_afk.setEnabled(False)
        self.btn_stop_afk.clicked.connect(self._handle_stop_afk)
        self.btn_verify_integrity = QPushButton("🛡️ 校验完整性")
        self.btn_verify_integrity.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_verify_integrity.setToolTip(
            "校验剧本完整性、硬盘 .ogg 音频头完好度与文本/音色哈希一致性，发现缺漏支持一键补录修复"
        )
        self.btn_verify_integrity.clicked.connect(self._handle_verify_integrity)
        self.stats_lbl = QLabel("就绪 · 勾选左侧章节下载剧本或开始挂机")
        self.stats_lbl.setProperty("role", "secondary")
        ctrl.addWidget(self.btn_download_scripts)
        ctrl.addWidget(self.btn_start_afk)
        ctrl.addWidget(self.btn_stop_afk)
        ctrl.addWidget(self.btn_verify_integrity)
        ctrl.addStretch(1)
        r_lay.addLayout(ctrl)
        r_lay.addWidget(self.stats_lbl)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        r_lay.addWidget(self.progress_bar)

        # Ring-buffer log box (max 5000 blocks)
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setProperty("terminal", True)
        self.log_box.setMaximumBlockCount(self.MAX_LOG_LINES)
        r_lay.addWidget(self.log_box, 1)

        splitter.addWidget(right)
        splitter.setSizes([450, 690])
        return page

    def _sync_track_card_styles(self) -> None:
        if not hasattr(self, "card_batch") or not hasattr(self, "card_visual"):
            return
        batch_on = self.radio_batch.isChecked()
        self.card_batch.setProperty("selected", batch_on)
        self.card_visual.setProperty("selected", not batch_on)
        for card in (self.card_batch, self.card_visual):
            st = card.style()
            if st is not None:
                st.unpolish(card)
                st.polish(card)
            card.update()

    def _choose_script_dir(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "选择本地解包剧本目录", self.config.script_source_dir or "")
        if chosen:
            self.config.script_source_dir = chosen
            self.config.save(self.config_path)
            self._tree_mode = "local"
            self.reload_script_tree()

    def _handle_fetch_online_catalog(self) -> None:
        if self._on_fetch_remote_catalog is None:
            return
        self.btn_fetch_online.setEnabled(False)
        self.btn_fetch_online.setText("⏳ 抓取中…")
        self.btn_fetch_online.setProperty("running", True)
        self._repolish(self.btn_fetch_online)
        self.append_log("正在从 ArknightsGameData 抓取全游戏剧情目录…")
        self._on_fetch_remote_catalog()

    def _on_remote_catalog_fetched(self, ok: bool, msg: str, catalog: object) -> None:
        self.btn_fetch_online.setEnabled(True)
        self.btn_fetch_online.setText("🌐 抓取在线目录")
        self.btn_fetch_online.setProperty("running", False)
        self._repolish(self.btn_fetch_online)
        self.append_log(msg)
        if ok and isinstance(catalog, RemoteStoryCatalog):
            self._remote_catalog = catalog
            self._tree_mode = "remote"
            self.reload_script_tree()
            self.stats_lbl.setText(
                f"在线目录就绪 · {len(catalog.chapters)} 章 / {catalog.total_stories} 关 · 勾选后点击「开始挂机」自动下载并缓存"
            )
        elif not ok:
            dialogs.show_warning(self, "抓取在线目录失败", msg)

    def _on_stage_download_progress(self, done: int, total: int, msg: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)
        self.stats_lbl.setText(f"正在按需拉取剧本 {done}/{total}…")
        if msg:
            self.append_log(msg)

    def _filter_chapter_tree(self, keyword: str) -> None:
        """Filter chapter tree items in place while preserving user check states."""
        kw = (keyword or "").strip().lower()

        def _apply_node(item: QTreeWidgetItem) -> bool:
            text_blob = f"{item.text(0)} {item.toolTip(0)}".lower()
            self_match = (not kw) or (kw in text_blob)
            child_cnt = item.childCount()
            if child_cnt == 0:
                item.setHidden(not self_match)
                return self_match
            any_child = False
            for idx in range(child_cnt):
                child = item.child(idx)
                if self_match and kw:
                    # Parent matched -> reveal its entire subtree
                    _reveal_all(child)
                    any_child = True
                elif _apply_node(child):
                    any_child = True
            visible = self_match or any_child
            item.setHidden(not visible)
            if kw and visible:
                item.setExpanded(True)
            return visible

        def _reveal_all(node: QTreeWidgetItem) -> None:
            node.setHidden(False)
            for idx in range(node.childCount()):
                _reveal_all(node.child(idx))

        for tree_w in (self.chapter_tree, self.voice_tree):
            for i in range(tree_w.topLevelItemCount()):
                _apply_node(tree_w.topLevelItem(i))

    @staticmethod
    def _format_size_kb(byte_size: int) -> str:
        if byte_size < 1024:
            return f"{byte_size}B"
        return f"{byte_size / 1024.0:.1f}KB"

    def _format_text_stage_badge(
        self,
        st: StageScriptInfo,
        known_line_count: int | None = None,
    ) -> tuple[str, bool, int]:
        """Compute pure text-download badge for Text Tree + (is_downloaded, script_lines)."""
        dl_st = self._stage_dl_states.get(st.stage_id, "")
        try:
            fsize = st.path.stat().st_size if st.path.is_file() else 0
        except OSError:
            fsize = 0
        is_downloaded = fsize > 0
        if known_line_count is not None and known_line_count > 0:
            script_total = known_line_count
        elif is_downloaded:
            script_total = self._line_count_cache.get_count(st)
        else:
            script_total = 0

        if dl_st == "downloading":
            return "⬇️ 下载中…", is_downloaded, script_total
        if dl_st == "queued":
            return "🕒 待下载", is_downloaded, script_total
        if dl_st == "failed":
            return "❌ 下载失败", is_downloaded, script_total
        if not is_downloaded:
            return "☁️ 未下载", False, 0
        return f"📄 已下载 ({script_total}句 · {self._format_size_kb(fsize)})", True, script_total

    def _format_voice_stage_badge(
        self,
        st: StageScriptInfo,
        summary_map: dict[str, dict],
        known_line_count: int | None = None,
    ) -> tuple[str, int, int]:
        """Compute pure voice-cache progress badge for Voice Tree + (done_lines, total_lines)."""
        st_sum = summary_map.get(st.stage_id)
        done_lines = int(st_sum["done"]) if st_sum else 0
        is_downloaded = st.path.is_file() and st.path.stat().st_size > 0
        if known_line_count is not None and known_line_count > 0:
            script_total = known_line_count
        elif is_downloaded:
            script_total = self._line_count_cache.get_count(st)
        else:
            script_total = 0

        denom = script_total if script_total > 0 else (int(st_sum["total"]) if st_sum else 0)
        done_clamped = min(done_lines, denom) if denom > 0 else done_lines
        if denom > 0 and done_lines >= denom:
            self._stage_voice_states.pop(st.stage_id, None)
            return f"🟢 已完成 ({denom}/{denom}句)", denom, denom
        v_state = self._stage_voice_states.get(st.stage_id, "")
        if v_state == "voicing":
            txt = f"🎙️ 配音中 ({done_clamped}/{denom}句)" if denom > 0 else f"🎙️ 配音中 ({done_lines}句)"
            return txt, done_clamped, denom
        if v_state == "queued":
            txt = f"🕒 待配音 ({done_clamped}/{denom}句)" if denom > 0 else f"🕒 待配音 ({done_lines}句)"
            return txt, done_clamped, denom
        if done_lines > 0:
            txt = f"🟡 未完成 ({done_clamped}/{denom}句)" if denom > 0 else f"🟡 未完成 ({done_lines}句)"
            return txt, done_clamped, denom
        txt = f"⚪ 未配音 (0/{denom}句)" if denom > 0 else "⚪ 未配音 (0句)"
        return txt, 0, denom

    def _refresh_text_chapter_badge(self, ch_item: QTreeWidgetItem) -> bool:
        """Update Text Tree chapter badge based purely on script download status."""
        n_stages = ch_item.childCount()
        n_downloading = 0
        n_queued = 0
        n_downloaded = 0
        sum_lines = 0

        for idx in range(n_stages):
            leaf = ch_item.child(idx)
            info = leaf.data(0, Qt.ItemDataRole.UserRole)
            if not isinstance(info, StageScriptInfo):
                continue
            dl_st = self._stage_dl_states.get(info.stage_id, "")
            if dl_st == "downloading":
                n_downloading += 1
            elif dl_st == "queued":
                n_queued += 1
            _, is_dl, tot_l = self._format_text_stage_badge(info)
            if is_dl:
                n_downloaded += 1
                sum_lines += tot_l

        if n_downloading > 0:
            ch_item.setText(1, f"⬇️ 下载中 ({n_downloaded}/{n_stages}关)")
            return False
        if n_queued > 0:
            ch_item.setText(1, f"🕒 待下载 ({n_queued}/{n_stages}关)")
            return False
        if n_downloaded == 0:
            ch_item.setText(1, f"☁️ 未下载 ({n_stages}关)")
            return False
        if n_downloaded < n_stages:
            ch_item.setText(1, f"📥 已下 {n_downloaded}/{n_stages}关 ({sum_lines}句)")
            return False
        ch_item.setText(1, f"📄 已下载 ({n_stages}关 · {sum_lines}句)")
        return True

    def _refresh_voice_chapter_badge(self, ch_item: QTreeWidgetItem, summary_map: dict[str, dict]) -> tuple[bool, int, int]:
        """Update Voice Tree chapter badge based purely on audio cache progress."""
        n_stages = ch_item.childCount()
        sum_done = 0
        sum_total = 0
        n_voicing = 0
        n_queued = 0
        for idx in range(n_stages):
            leaf = ch_item.child(idx)
            info = leaf.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(info, StageScriptInfo):
                _, d_l, t_l = self._format_voice_stage_badge(info, summary_map)
                sum_done += d_l
                sum_total += t_l
                v_st = self._stage_voice_states.get(info.stage_id, "")
                if v_st == "voicing":
                    n_voicing += 1
                elif v_st == "queued":
                    n_queued += 1
            else:
                # Non-script DB-only stage (e.g. Log visual AFK cache)
                sid = str(leaf.data(0, Qt.ItemDataRole.UserRole + 1) or "")
                st_sum = summary_map.get(sid)
                if st_sum:
                    sum_done += int(st_sum["done"])
                    sum_total += int(st_sum["total"])

        if sum_total > 0 and sum_done >= sum_total:
            ch_item.setText(1, f"🟢 已完成 ({sum_total}/{sum_total}句)")
            return True, sum_done, sum_total
        if n_voicing > 0:
            ch_item.setText(1, f"🎙️ 配音中 ({sum_done}/{sum_total}句)")
            return False, sum_done, sum_total
        if n_queued > 0:
            ch_item.setText(1, f"🕒 待配音 ({sum_done}/{sum_total}句)")
            return False, sum_done, sum_total
        if sum_done > 0:
            ch_item.setText(1, f"🟡 未完成 ({sum_done}/{sum_total}句)")
            return False, sum_done, sum_total
        ch_item.setText(1, f"⚪ 未配音 (0/{sum_total}句)")
        return False, sum_done, sum_total

    def _on_stage_download_state(self, stage_id: str, state: str, line_count: int) -> None:
        """Update an individual stage and its parent chapter badge in-place on Text Tree (preserves checkmarks)."""
        if state in ("queued", "downloading", "failed"):
            self._stage_dl_states[stage_id] = state
        else:
            self._stage_dl_states.pop(stage_id, None)

        st_item = self._stage_tree_items.get(stage_id)
        if st_item is None:
            return
        info = st_item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(info, StageScriptInfo):
            return
        badge, _, _ = self._format_text_stage_badge(
            info,
            known_line_count=line_count if state == "downloaded" and line_count > 0 else None,
        )
        st_item.setText(1, badge)

        ch_item = st_item.parent()
        if ch_item is not None:
            self._refresh_text_chapter_badge(ch_item)
            cat_item = ch_item.parent()
            if cat_item is not None:
                dl_chs = sum(
                    1 for i in range(cat_item.childCount()) if cat_item.child(i).text(1).startswith("📄")
                )
                total_chs = cat_item.childCount()
                cat_item.setText(1, f"已下载 {dl_chs}/{total_chs} 章" if dl_chs else f"{total_chs} 章")

    def _reload_remote_script_tree(self, summary_map: dict[str, dict]) -> None:
        catalog = self._remote_catalog
        if catalog is None or not catalog.chapters:
            self.tree_source_lbl.setText("剧本目录（在线为空）")
            placeholder = QTreeWidgetItem(["（点击上方「🌐 抓取在线目录」拉取全游戏目录）", "☁️ 未抓取"])
            self.chapter_tree.addTopLevelItem(placeholder)
            self.tree_tabs.setTabText(0, "📄 文本树")
            return

        self.tree_source_lbl.setText(f"剧本目录（🌐 在线 · {len(catalog.chapters)}章）")
        by_type: dict[str, list] = {code: [] for code, _ in CATEGORY_META}
        for ch in catalog.chapters:
            by_type.setdefault(ch.entry_type, []).append(ch)

        total_dl_stages = 0
        for et_code, et_label in CATEGORY_META:
            ch_list = by_type.get(et_code, [])
            if not ch_list:
                continue
            cat_item = QTreeWidgetItem([f"{et_label} ({len(ch_list)})", ""])
            cat_item.setFlags(cat_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            cat_item.setCheckState(0, Qt.CheckState.Unchecked)
            cat_dl_chapters = 0

            for ch in ch_list:
                ch_item = QTreeWidgetItem([ch.display_label, ""])
                ch_item.setToolTip(0, f"{ch.name} [{ch.chapter_id}]")
                ch_item.setFlags(ch_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
                ch_item.setCheckState(0, Qt.CheckState.Unchecked)

                for st in ch.stories:
                    local_path = resolve_local_script_path(self._remote_scripts_dir, st.story_txt)
                    st_info = StageScriptInfo(
                        chapter_id=ch.chapter_id,
                        stage_id=st.stage_id,
                        path=local_path,
                        fmt="txt",
                        display_name=st.display_label,
                        remote_story_txt=st.story_txt,
                    )
                    badge, is_dl, _ = self._format_text_stage_badge(st_info)
                    if is_dl:
                        total_dl_stages += 1
                    st_item = QTreeWidgetItem([st.display_label, badge])
                    st_item.setToolTip(0, f"{st.stage_id} ({st.story_txt}.txt)")
                    st_item.setFlags(st_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    st_item.setCheckState(0, Qt.CheckState.Unchecked)
                    st_item.setData(0, Qt.ItemDataRole.UserRole, st_info)
                    ch_item.addChild(st_item)
                    self._stage_tree_items[st.stage_id] = st_item

                if self._refresh_text_chapter_badge(ch_item):
                    cat_dl_chapters += 1
                cat_item.addChild(ch_item)

            cat_item.setText(1, f"已下载 {cat_dl_chapters}/{len(ch_list)} 章" if cat_dl_chapters else f"{len(ch_list)} 章")
            self.chapter_tree.addTopLevelItem(cat_item)
            if et_code == "MAINLINE":
                cat_item.setExpanded(True)
        self.tree_tabs.setTabText(0, f"📄 文本树 (已下{total_dl_stages}关)")
        self._line_count_cache.flush()

    @staticmethod
    def _disable_dnd(item: QTreeWidgetItem) -> None:
        item.setFlags(item.flags() & ~(Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsDropEnabled))

    @staticmethod
    def _expand_ancestors(item: QTreeWidgetItem | None) -> None:
        anc = item.parent() if item is not None else None
        while anc is not None:
            anc.setExpanded(True)
            anc = anc.parent()

    def reload_voice_tree(
        self,
        summary_map: dict[str, dict] | None = None,
        preserve_state: bool = False,
    ) -> None:
        """Populate Voice Tree with chapters/stages that have local scripts or cached voices."""
        checked_sids: set[str] = set()
        checked_extra_sids: set[str] = set()
        expanded_keys: set[str] = set()
        expanded_folder_ids: set[str] = set()
        log_root_was_expanded = False
        prev_scroll = 0
        if preserve_state:
            checked_sids = {
                sid
                for sid, item in self._voice_tree_items.items()
                if item.checkState(0) == Qt.CheckState.Checked
            }
            checked_extra_sids = {
                sid
                for sid, item in self._extra_voice_tree_items.items()
                if item.checkState(0) == Qt.CheckState.Checked
            }
            expanded_folder_ids = {
                fid for fid, item in self._log_folder_items.items() if item.isExpanded()
            }
            log_root_was_expanded = bool(self._log_root_item is not None and self._log_root_item.isExpanded())
            prev_scroll = self.voice_tree.verticalScrollBar().value()
            for i in range(self.voice_tree.topLevelItemCount()):
                top = self.voice_tree.topLevelItem(i)
                if top is None:
                    continue
                if top.isExpanded():
                    expanded_keys.add(f"top:{top.text(0).split(' (')[0]}")
                for j in range(top.childCount()):
                    ch = top.child(j)
                    if ch is not None and ch.isExpanded():
                        expanded_keys.add(f"ch:{ch.text(0)}")

        self.voice_tree.clear()
        self._voice_tree_items.clear()
        self._extra_voice_tree_items.clear()
        self._log_folder_items.clear()
        self._log_root_item = None
        self._voice_stage_counts.clear()
        if summary_map is None:
            summary_map = {row["stage_id"]: row for row in self.cache_store.list_stages_summary()}
            self._summary_map = summary_map

        covered_stage_ids: set[str] = set()
        total_voice_done = 0
        total_voice_lines = 0
        visible_chapters = 0

        if self._tree_mode == "remote" and self._remote_catalog is not None:
            by_type: dict[str, list] = {code: [] for code, _ in CATEGORY_META}
            for ch in self._remote_catalog.chapters:
                by_type.setdefault(ch.entry_type, []).append(ch)

            for et_code, et_label in CATEGORY_META:
                ch_list = by_type.get(et_code, [])
                ready_ch_items: list[QTreeWidgetItem] = []
                cat_done_chs = 0

                for ch in ch_list:
                    ready_stages: list[tuple[StageScriptInfo, str]] = []
                    for st in ch.stories:
                        local_path = resolve_local_script_path(self._remote_scripts_dir, st.story_txt)
                        is_dl = local_path.is_file() and local_path.stat().st_size > 0
                        has_db = st.stage_id in summary_map
                        if not is_dl and not has_db:
                            continue
                        st_info = StageScriptInfo(
                            chapter_id=ch.chapter_id,
                            stage_id=st.stage_id,
                            path=local_path,
                            fmt="txt",
                            display_name=st.display_label,
                            remote_story_txt=st.story_txt,
                        )
                        ready_stages.append((st_info, f"{st.stage_id} ({st.story_txt}.txt)"))

                    if not ready_stages:
                        continue
                    visible_chapters += 1
                    ch_item = QTreeWidgetItem([ch.display_label, ""])
                    ch_item.setToolTip(0, f"{ch.name} [{ch.chapter_id}]")
                    ch_item.setFlags(ch_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
                    self._disable_dnd(ch_item)
                    ch_item.setCheckState(0, Qt.CheckState.Unchecked)
                    for st_info, tip in ready_stages:
                        badge, d_l, t_l = self._format_voice_stage_badge(st_info, summary_map)
                        st_item = QTreeWidgetItem([st_info.display_name or st_info.stage_id, badge])
                        st_item.setToolTip(0, tip)
                        st_item.setFlags(st_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                        self._disable_dnd(st_item)
                        st_item.setCheckState(
                            0,
                            Qt.CheckState.Checked if st_info.stage_id in checked_sids else Qt.CheckState.Unchecked,
                        )
                        st_item.setData(0, Qt.ItemDataRole.UserRole, st_info)
                        ch_item.addChild(st_item)
                        self._voice_tree_items[st_info.stage_id] = st_item
                        self._voice_stage_counts[st_info.stage_id] = (d_l, t_l)
                        covered_stage_ids.add(st_info.stage_id)

                    is_ch_done, ch_d, ch_t = self._refresh_voice_chapter_badge(ch_item, summary_map)
                    total_voice_done += ch_d
                    total_voice_lines += ch_t
                    if is_ch_done:
                        cat_done_chs += 1
                    ready_ch_items.append(ch_item)

                if ready_ch_items:
                    cat_item = QTreeWidgetItem([f"{et_label} ({len(ready_ch_items)})", ""])
                    cat_item.setFlags(cat_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
                    self._disable_dnd(cat_item)
                    cat_item.setCheckState(0, Qt.CheckState.Unchecked)
                    for ci in ready_ch_items:
                        cat_item.addChild(ci)
                    cat_item.setText(
                        1,
                        f"已完成 {cat_done_chs}/{len(ready_ch_items)} 章" if cat_done_chs else f"{len(ready_ch_items)} 章",
                    )
                    self.voice_tree.addTopLevelItem(cat_item)
                    cat_item.setExpanded(True)
                    if preserve_state:
                        for ci in ready_ch_items:
                            if f"ch:{ci.text(0)}" in expanded_keys:
                                ci.setExpanded(True)
        else:
            for chapter_id, stages in self._chapters.items():
                if not stages:
                    continue
                visible_chapters += 1
                ch_item = QTreeWidgetItem([chapter_id, ""])
                ch_item.setFlags(ch_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
                self._disable_dnd(ch_item)
                ch_item.setCheckState(0, Qt.CheckState.Unchecked)
                for st in stages:
                    badge, d_l, t_l = self._format_voice_stage_badge(st, summary_map)
                    st_item = QTreeWidgetItem([st.stage_id, badge])
                    st_item.setFlags(st_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                    self._disable_dnd(st_item)
                    st_item.setCheckState(
                        0,
                        Qt.CheckState.Checked if st.stage_id in checked_sids else Qt.CheckState.Unchecked,
                    )
                    st_item.setData(0, Qt.ItemDataRole.UserRole, st)
                    ch_item.addChild(st_item)
                    self._voice_tree_items[st.stage_id] = st_item
                    self._voice_stage_counts[st.stage_id] = (d_l, t_l)
                    covered_stage_ids.add(st.stage_id)
                _, ch_d, ch_t = self._refresh_voice_chapter_badge(ch_item, summary_map)
                total_voice_done += ch_d
                total_voice_lines += ch_t
                self.voice_tree.addTopLevelItem(ch_item)
                ch_item.setExpanded(True)

        # Also surface any extra cached audio stages (Log visual AFK / live fallback) + user 2-level folders!
        aliases = self.cache_store.list_stage_aliases()
        folders = self.cache_store.list_log_folders()
        folder_map: dict[str, LogFolderRecord] = {f.folder_id: f for f in folders}
        stage_layouts = self.cache_store.list_log_stage_layouts()
        extra_map: dict[str, dict] = {
            sid: row for sid, row in summary_map.items()
            if sid not in covered_stage_ids
            and (
                int(row.get("done", 0)) > 0
                or ((is_log_capture_stage_id(sid) or sid == LIVE_FALLBACK_STAGE_ID) and int(row.get("total", 0)) > 0)
            )
        }
        if extra_map or folders:
            extra_cat = QTreeWidgetItem([f"🎧 实时 / Log 捕获语音 ({len(extra_map)})", ""])
            extra_cat.setData(0, VOICE_ROLE_NODE_KIND, "log_root")
            extra_cat.setFlags(
                (
                    extra_cat.flags()
                    | Qt.ItemFlag.ItemIsDropEnabled
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsAutoTristate
                )
                & ~Qt.ItemFlag.ItemIsDragEnabled
            )
            extra_cat.setCheckState(0, Qt.CheckState.Unchecked)
            extra_cat.setToolTip(0, "长按拖动可自由排序，或拖入/拖出双层文件夹；右键可新建文件夹或一键整理")
            self._log_root_item = extra_cat

            def _make_stage_leaf(sid: str) -> tuple[QTreeWidgetItem, int, int]:
                d_cnt = int(extra_map[sid].get("done", 0))
                t_cnt = max(d_cnt, int(extra_map[sid].get("total", d_cnt)))
                display = self.cache_store.resolve_stage_display_name(sid, aliases=aliases)
                badge = f"🟢 已缓存 ({d_cnt}句)" if d_cnt >= t_cnt else f"🟡 待补合成 ({d_cnt}/{t_cnt}句)"
                leaf = QTreeWidgetItem([display, badge])
                leaf.setToolTip(0, f"{display} [内部ID: {sid}] · 双击编辑明细，长按拖动排序，右键重命名/删除")
                leaf.setData(0, VOICE_ROLE_EXTRA_STAGE_ID, sid)
                leaf.setData(0, VOICE_ROLE_NODE_KIND, "log_stage")
                leaf.setFlags(
                    (leaf.flags() | Qt.ItemFlag.ItemIsDragEnabled | Qt.ItemFlag.ItemIsUserCheckable)
                    & ~Qt.ItemFlag.ItemIsDropEnabled
                )
                leaf.setCheckState(
                    0,
                    Qt.CheckState.Checked if sid in checked_extra_sids else Qt.CheckState.Unchecked,
                )
                self._extra_voice_tree_items[sid] = leaf
                self._voice_stage_counts[sid] = (d_cnt, t_cnt)
                return leaf, d_cnt, t_cnt

            def _build_folder_node(frec: LogFolderRecord, depth: int) -> tuple[QTreeWidgetItem, int, int, int]:
                icon = "📁" if depth == 1 else "📂"
                f_item = QTreeWidgetItem(["", ""])
                f_item.setData(0, VOICE_ROLE_NODE_KIND, "log_folder")
                f_item.setData(0, VOICE_ROLE_FOLDER_ID, frec.folder_id)
                f_item.setData(0, VOICE_ROLE_FOLDER_DEPTH, depth)
                f_item.setFlags(
                    f_item.flags()
                    | Qt.ItemFlag.ItemIsDragEnabled
                    | Qt.ItemFlag.ItemIsDropEnabled
                    | Qt.ItemFlag.ItemIsUserCheckable
                    | Qt.ItemFlag.ItemIsAutoTristate
                )
                f_item.setCheckState(0, Qt.CheckState.Unchecked)
                if depth == 1:
                    f_item.setToolTip(0, f"{frec.name}（一级文件夹 · 可拖入捕获语音或子文件夹，右键管理）")
                else:
                    f_item.setToolTip(0, f"{frec.name}（子文件夹 · 可拖入捕获语音，不可再放文件夹，右键管理）")

                entries = self.cache_store.get_log_container_entries(
                    frec.folder_id,
                    extra_map.keys(),
                    folders=folders,
                    stage_layouts=stage_layouts,
                )
                st_total = 0
                done_total = 0
                line_total = 0
                for kind, eid in entries:
                    if kind == "folder" and depth == 1 and eid in folder_map:
                        sub_item, sub_st, sub_done, sub_lines = _build_folder_node(folder_map[eid], depth=2)
                        f_item.addChild(sub_item)
                        st_total += sub_st
                        done_total += sub_done
                        line_total += sub_lines
                    elif kind == "stage" and eid in extra_map:
                        leaf, d_cnt, t_cnt = _make_stage_leaf(eid)
                        f_item.addChild(leaf)
                        st_total += 1
                        done_total += d_cnt
                        line_total += t_cnt

                f_item.setText(0, f"{icon} {frec.name} ({st_total})")
                f_item.setText(1, f"{done_total} 句" if done_total >= line_total else f"{done_total}/{line_total} 句")
                self._log_folder_items[frec.folder_id] = f_item
                return f_item, st_total, done_total, line_total

            root_entries = self.cache_store.get_log_container_entries(
                "",
                extra_map.keys(),
                folders=folders,
                stage_layouts=stage_layouts,
            )
            ex_done = 0
            ex_lines = 0
            for kind, eid in root_entries:
                if kind == "folder" and eid in folder_map:
                    f_item, _, f_done, f_lines = _build_folder_node(folder_map[eid], depth=1)
                    extra_cat.addChild(f_item)
                    ex_done += f_done
                    ex_lines += f_lines
                elif kind == "stage" and eid in extra_map:
                    leaf, d_cnt, t_cnt = _make_stage_leaf(eid)
                    extra_cat.addChild(leaf)
                    ex_done += d_cnt
                    ex_lines += t_cnt

            extra_cat.setText(1, f"{ex_done} 句" if ex_done >= ex_lines else f"{ex_done}/{ex_lines} 句")
            self.voice_tree.addTopLevelItem(extra_cat)
            if preserve_state:
                if log_root_was_expanded or "top:🎧 实时 / Log 捕获语音" in expanded_keys:
                    extra_cat.setExpanded(True)
                for fid, f_item in self._log_folder_items.items():
                    if fid in expanded_folder_ids:
                        f_item.setExpanded(True)
            total_voice_done += ex_done
            total_voice_lines += ex_lines

        self._voice_total_done = total_voice_done
        self._voice_total_lines = total_voice_lines

        if self.voice_tree.topLevelItemCount() == 0:
            placeholder = QTreeWidgetItem(
                ["（尚无本地剧本或已配音关卡，请先在「📄 文本树」勾选并下载剧本）", "⚪ 空"]
            )
            self._disable_dnd(placeholder)
            self.voice_tree.addTopLevelItem(placeholder)
            self.tree_tabs.setTabText(1, "🎙️ 语音树")
        else:
            self.tree_tabs.setTabText(1, f"🎙️ 语音树 ({total_voice_done}/{total_voice_lines}句)")

        if preserve_state:
            if hasattr(self, "tree_search_edit") and self.tree_search_edit.text().strip():
                self._filter_chapter_tree(self.tree_search_edit.text())
            self.voice_tree.verticalScrollBar().setValue(prev_scroll)

    def reload_script_tree(self) -> None:
        self.chapter_tree.clear()
        self._stage_tree_items.clear()
        summary_map = {row["stage_id"]: row for row in self.cache_store.list_stages_summary()}
        self._summary_map = summary_map

        if self._tree_mode == "remote" and self._remote_catalog is not None:
            self._reload_remote_script_tree(summary_map)
            self.reload_voice_tree(summary_map)
            if hasattr(self, "tree_search_edit") and self.tree_search_edit.text().strip():
                self._filter_chapter_tree(self.tree_search_edit.text())
            return

        self.tree_source_lbl.setText("剧本目录（📁 本地）")
        src_dir = self.config.script_source_dir
        self._chapters = scan_script_directory(src_dir) if src_dir else {}

        if not self._chapters:
            placeholder = QTreeWidgetItem(["（尚未选择剧本目录，或点「🌐 抓取在线目录」）", "⚪ 未加载"])
            self.chapter_tree.addTopLevelItem(placeholder)
            self.tree_tabs.setTabText(0, "📄 文本树")
            self.reload_voice_tree(summary_map)
            return

        total_local_stages = 0
        for chapter_id, stages in self._chapters.items():
            ch_item = QTreeWidgetItem([chapter_id, ""])
            ch_item.setFlags(ch_item.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsAutoTristate)
            ch_item.setCheckState(0, Qt.CheckState.Unchecked)
            for st in stages:
                badge, is_dl, _ = self._format_text_stage_badge(st)
                if is_dl:
                    total_local_stages += 1
                st_item = QTreeWidgetItem([st.stage_id, badge])
                st_item.setFlags(st_item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
                st_item.setCheckState(0, Qt.CheckState.Unchecked)
                st_item.setData(0, Qt.ItemDataRole.UserRole, st)
                ch_item.addChild(st_item)
                self._stage_tree_items[st.stage_id] = st_item

            self._refresh_text_chapter_badge(ch_item)
            self.chapter_tree.addTopLevelItem(ch_item)
        self.tree_tabs.setTabText(0, f"📄 文本树 ({total_local_stages}关)")
        self._line_count_cache.flush()
        self.reload_voice_tree(summary_map)

        if hasattr(self, "tree_search_edit") and self.tree_search_edit.text().strip():
            self._filter_chapter_tree(self.tree_search_edit.text())

    def _on_text_tree_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        """Double-clicking a downloaded stage in Text Tree previews its full parsed script text."""
        info = item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(info, StageScriptInfo):
            return
        if not info.path.is_file() or info.path.stat().st_size == 0:
            dialogs.show_info(
                self,
                "剧本尚未下载",
                f"关卡「{info.display_name or info.stage_id}」的剧本文本尚未下载。\n请勾选后点击「📥 下载剧本」。",
            )
            return
        try:
            lines = load_stage_lines(info)
            fsize = info.path.stat().st_size
        except Exception as exc:
            dialogs.show_warning(self, "解析剧本失败", f"无法读取 {info.path}：\n{exc}")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(f"📄 剧本文本预览 · {info.display_name or info.stage_id}")
        dlg.resize(760, 560)
        lay = QVBoxLayout(dlg)
        meta = QLabel(f"文件：{info.path}  |  大小：{self._format_size_kb(fsize)}  |  共解析 {len(lines)} 句台词")
        meta.setProperty("role", "muted")
        meta.setWordWrap(True)
        lay.addWidget(meta)

        viewer = QPlainTextEdit()
        viewer.setReadOnly(True)
        rendered = [
            f"{ln.line_index + 1:03d}. [{ln.speaker or '旁白'}"
            + (f" | {ln.sprite_id}" if ln.sprite_id else "")
            + f"]  {ln.text}"
            for ln in lines
        ]
        viewer.setPlainText("\n".join(rendered) if rendered else "（该剧本未包含可朗读台词）")
        lay.addWidget(viewer, 1)

        btn_row = QHBoxLayout()
        btn_open_dir = QPushButton("📂 打开剧本所在文件夹")
        btn_open_dir.clicked.connect(lambda: os.startfile(str(info.path.parent)) if sys.platform == "win32" else None)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_open_dir)
        btn_row.addStretch(1)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)
        dlg.exec()

    def _collect_other_voice_display_names(self, exclude_stage_id: str) -> set[str]:
        """Collect display names currently used by other stages (official catalog + extra captures)."""
        names: set[str] = set()
        if self._remote_catalog is not None:
            for ch in self._remote_catalog.chapters:
                for st in ch.stories:
                    if st.stage_id != exclude_stage_id:
                        lbl = (st.display_label or st.stage_id).strip()
                        if lbl:
                            names.add(lbl)
        for sid, item in self._voice_tree_items.items():
            if sid != exclude_stage_id:
                txt = item.text(0).strip()
                if txt:
                    names.add(txt)
        for sid, item in self._extra_voice_tree_items.items():
            if sid != exclude_stage_id:
                txt = item.text(0).strip()
                if txt:
                    names.add(txt)
        return names

    def rename_extra_stage(self, stage_id: str, new_name: str) -> str:
        """Persist or reset a custom display alias for an extra/Log stage without altering stage_id."""
        cleaned = (new_name or "").strip()
        if cleaned:
            self.cache_store.set_stage_alias(stage_id, cleaned)
        else:
            self.cache_store.delete_stage_alias(stage_id)
        resolved = self.cache_store.resolve_stage_display_name(stage_id)
        self.reload_voice_tree(preserve_state=True)
        leaf = self._extra_voice_tree_items.get(stage_id)
        if leaf is not None:
            self._expand_ancestors(leaf)
            self.voice_tree.setCurrentItem(leaf)
        self.bus.stage_aliases_changed.emit()
        if cleaned:
            self.append_log(f"[语音树] 已将「{stage_id}」显示名更新为「{resolved}」（底层 ID 保持隔离）。")
        else:
            self.append_log(f"[语音树] 已将「{stage_id}」恢复默认显示名「{resolved}」。")
        return resolved

    def _handle_log_tree_drop(
        self,
        item_kind: str,
        item_id: str,
        target_container_id: str,
        insert_index: int | None,
    ) -> bool:
        """Persist a Log folder/stage move or reorder and refresh Voice Tree cleanly."""
        visible_extra_ids = set(self._extra_voice_tree_items.keys())
        ok = self.cache_store.move_log_tree_item(
            item_kind=item_kind,
            item_id=item_id,
            target_container_id=target_container_id,
            insert_index=insert_index,
            visible_stage_ids=visible_extra_ids,
        )
        if not ok:
            return False
        self.reload_voice_tree(preserve_state=True)
        if self._log_root_item is not None:
            self._log_root_item.setExpanded(True)
        if target_container_id:
            tgt_item = self._log_folder_items.get(target_container_id)
            if tgt_item is not None:
                self._expand_ancestors(tgt_item)
                tgt_item.setExpanded(True)
        moved_item = (
            self._log_folder_items.get(item_id)
            if item_kind == "folder"
            else self._extra_voice_tree_items.get(item_id)
        )
        if moved_item is not None:
            self._expand_ancestors(moved_item)
            self.voice_tree.setCurrentItem(moved_item)
        return True

    def create_log_folder_action(self, name: str, parent_folder_id: str = "") -> LogFolderRecord:
        """Create a Log folder (L1) or subfolder (L2) and expand it in Voice Tree."""
        rec = self.cache_store.create_log_folder(name=name, parent_folder_id=parent_folder_id)
        self.reload_voice_tree(preserve_state=True)
        f_item = self._log_folder_items.get(rec.folder_id)
        if f_item is not None:
            self._expand_ancestors(f_item)
            f_item.setExpanded(True)
            self.voice_tree.setCurrentItem(f_item)
        level_lbl = "子文件夹" if rec.parent_folder_id else "文件夹"
        self.append_log(f"[语音树] 已创建 Log 捕获{level_lbl}「{rec.name}」。")
        return rec

    def rename_log_folder_action(self, folder_id: str, new_name: str) -> str:
        updated = self.cache_store.rename_log_folder(folder_id, new_name)
        self.reload_voice_tree(preserve_state=True)
        f_item = self._log_folder_items.get(folder_id)
        if f_item is not None:
            self._expand_ancestors(f_item)
            self.voice_tree.setCurrentItem(f_item)
        self.append_log(f"[语音树] 已将文件夹重命名为「{updated}」。")
        return updated

    def delete_log_folder_action(self, folder_id: str) -> tuple[int, int]:
        rec = self.cache_store.get_log_folder(folder_id)
        moved_stages, promoted_subs = self.cache_store.delete_log_folder(folder_id)
        self.reload_voice_tree(preserve_state=True)
        if self._log_root_item is not None:
            self._log_root_item.setExpanded(True)
        if rec is not None and rec.parent_folder_id:
            parent_item = self._log_folder_items.get(rec.parent_folder_id)
            if parent_item is not None:
                self._expand_ancestors(parent_item)
                parent_item.setExpanded(True)
        fname = rec.name if rec is not None else folder_id
        self.append_log(
            f"[语音树] 已删除文件夹「{fname}」（{moved_stages} 条语音与 {promoted_subs} 个子文件夹已安全保留并移出）。"
        )
        return moved_stages, promoted_subs

    def organize_log_tree_action(self, container_id: str | None = None) -> int:
        """Group folders before stages in Log capture tree while preserving relative order."""
        count = self.cache_store.organize_log_tree(
            visible_stage_ids=set(self._extra_voice_tree_items.keys()),
            container_id=container_id,
        )
        self.reload_voice_tree(preserve_state=True)
        if self._log_root_item is not None:
            self._log_root_item.setExpanded(True)
        if container_id:
            f_item = self._log_folder_items.get(container_id)
            if f_item is not None:
                self._expand_ancestors(f_item)
                f_item.setExpanded(True)
            frec = self.cache_store.get_log_folder(container_id)
            fname = frec.name if frec is not None else container_id
            self.append_log(f"[语音树] 已整理文件夹「{fname}」（子文件夹在前、文件在后）。")
        else:
            self.append_log("[语音树] 已一键整理 Log 捕获语音（文件夹在前、文件在后）。")
        return count

    def _prompt_create_log_folder(self, parent_folder_id: str = "") -> LogFolderRecord | None:
        is_sub = bool(parent_folder_id)
        parent_rec = self.cache_store.get_log_folder(parent_folder_id) if is_sub else None
        if is_sub and (parent_rec is None or parent_rec.parent_folder_id):
            dialogs.show_info(self, "提示", "子文件夹内不能再创建子文件夹（最多支持两层文件夹）。")
            return None
        title = "新建子文件夹" if is_sub else "新建 Log 捕获文件夹"
        prompt = (
            f"在「{parent_rec.name}」下新建子文件夹（子文件夹内不可再嵌套文件夹）："
            if is_sub and parent_rec is not None
            else "请输入新文件夹名称（仅用于整理实时 / Log 捕获语音，不影响 ArknightsGameData）："
        )
        text, ok = dialogs.ask_text(self, title, prompt)
        if not ok:
            return None
        cleaned = text.strip()
        if not cleaned:
            dialogs.show_info(self, "提示", "文件夹名称不能为空。")
            return None
        try:
            return self.create_log_folder_action(cleaned, parent_folder_id=parent_folder_id)
        except ValueError as exc:
            dialogs.show_warning(self, "无法创建文件夹", str(exc))
            return None

    def _prompt_rename_log_folder(self, folder_id: str) -> str | None:
        rec = self.cache_store.get_log_folder(folder_id)
        if rec is None:
            return None
        text, ok = dialogs.ask_text(
            self,
            "重命名文件夹",
            "请输入新的文件夹名称：",
            text=rec.name,
        )
        if not ok:
            return None
        cleaned = text.strip()
        if not cleaned:
            dialogs.show_info(self, "提示", "文件夹名称不能为空。")
            return None
        return self.rename_log_folder_action(folder_id, cleaned)

    def _prompt_delete_log_folder(self, folder_id: str) -> None:
        rec = self.cache_store.get_log_folder(folder_id)
        if rec is None:
            return
        if rec.parent_folder_id:
            detail = "该子文件夹内的所有捕获语音将自动安全移回其上级文件夹，不会删除任何音频缓存。"
        else:
            detail = (
                "该文件夹直接包含的捕获语音将自动安全移回根目录；"
                "其下的子文件夹（及子文件夹内语音）将自动提升到根目录保留，不会删除任何音频缓存。"
            )
        confirmed = dialogs.ask_confirm(
            self,
            "确认删除文件夹",
            f"确定要删除文件夹「{rec.name}」吗？\n\n{detail}",
            default_confirm=False,
        )
        if confirmed:
            self.delete_log_folder_action(folder_id)

    def _prompt_rename_extra_stage(self, stage_id: str) -> str | None:
        cur_display = self.cache_store.resolve_stage_display_name(stage_id)
        text, ok = dialogs.ask_text(
            self,
            "自定义捕获语音名称",
            f"当前内部 ID：{stage_id}\n"
            "请输入新的显示名称（仅修改显示别名，底层 ID 保持独立，绝不会与 ArknightsGameData 冲突；\n"
            "留空确认可恢复默认名称）：",
            text=cur_display,
        )
        if not ok:
            return None
        candidate = text.strip()
        if candidate and candidate in self._collect_other_voice_display_names(stage_id):
            confirmed = dialogs.ask_confirm(
                self,
                "显示名称重复提醒",
                f"名称「{candidate}」与现有章节或捕获分组的显示名相同。\n\n"
                f"由于底层内部 ID（{stage_id}）独立隔离，不会覆盖或影响 ArknightsGameData 数据，"
                "但列表中可能不易区分。\n\n是否仍要使用该名称？",
                default_confirm=False,
            )
            if not confirmed:
                return None
        return self.rename_extra_stage(stage_id, candidate)

    def _on_voice_tree_context_menu(self, pos: QPoint) -> None:
        item = self.voice_tree.itemAt(pos)
        global_pos = self.voice_tree.viewport().mapToGlobal(pos)

        # Empty area right-click: allow creating an L1 Log capture folder or organizing directly
        if item is None:
            menu = QMenu(self)
            act_new = menu.addAction("📁 新建 Log 捕获文件夹…")
            act_org = None
            if self._log_root_item is not None:
                act_org = menu.addAction("🧹 一键整理（文件夹与文件分组）")
            chosen = menu.exec(global_pos)
            if chosen == act_new:
                self._prompt_create_log_folder("")
            elif act_org is not None and chosen == act_org:
                self.organize_log_tree_action(None)
            return

        info = item.data(0, VOICE_ROLE_SCRIPT_INFO)
        if isinstance(info, StageScriptInfo):
            menu = QMenu(self)
            act_detail = menu.addAction("📋 查看配音明细（只读）")
            has_cache = info.stage_id in self._summary_map and int(self._summary_map[info.stage_id].get("total", 0)) > 0
            act_del_voice = menu.addAction("🗑️ 删除本关语音缓存…")
            act_del_voice.setEnabled(has_cache and not self._afk_running)
            menu.addSeparator()
            act_locked = menu.addAction("🔒 官方剧本由目录同步（不可编辑台词/改名/拖拽）")
            act_locked.setEnabled(False)
            chosen = menu.exec(global_pos)
            if chosen == act_detail:
                self._on_voice_tree_double_clicked(item, 0)
            elif chosen == act_del_voice:
                self._confirm_and_delete_voice_stages([info], [], scope_title=info.display_name or info.stage_id)
            return

        node_kind = str(item.data(0, VOICE_ROLE_NODE_KIND) or "")
        if not node_kind and item.childCount() > 0:
            desc_stages = self._collect_descendant_script_stages(item)
            cached_desc = [
                st for st in desc_stages
                if st.stage_id in self._summary_map and int(self._summary_map[st.stage_id].get("total", 0)) > 0
            ]
            if desc_stages:
                menu = QMenu(self)
                act_del_group = menu.addAction(f"🗑️ 删除本分组语音缓存 ({len(cached_desc)} 关)…")
                act_del_group.setEnabled(bool(cached_desc) and not self._afk_running)
                if menu.exec(global_pos) == act_del_group:
                    self._confirm_and_delete_voice_stages(cached_desc, [], scope_title=item.text(0))
                return
        if node_kind == "log_root":
            menu = QMenu(self)
            act_new = menu.addAction("📁 新建文件夹…")
            act_org = menu.addAction("🧹 一键整理（文件夹与文件分组）")
            chosen = menu.exec(global_pos)
            if chosen == act_new:
                self._prompt_create_log_folder("")
            elif chosen == act_org:
                self.organize_log_tree_action(None)
            return

        if node_kind == "log_folder":
            fid = str(item.data(0, VOICE_ROLE_FOLDER_ID) or "")
            depth = int(item.data(0, VOICE_ROLE_FOLDER_DEPTH) or 1)
            frec = self.cache_store.get_log_folder(fid)
            if frec is None:
                return
            all_folders = self.cache_store.list_log_folders()
            l1_folders = [f for f in all_folders if not f.parent_folder_id]

            menu = QMenu(self)
            act_new_sub = None
            act_org_folder = None
            if depth == 1:
                act_new_sub = menu.addAction("📁 新建子文件夹…")
                act_org_folder = menu.addAction("🧹 整理此文件夹（子文件夹在前）")
            else:
                act_limit = menu.addAction("🔒 子文件夹内不可再建文件夹")
                act_limit.setEnabled(False)
            act_rename = menu.addAction("✏️ 重命名文件夹…")

            act_to_root = None
            move_l1_actions: dict[object, str] = {}
            if depth == 2:
                act_to_root = menu.addAction("⬆️ 移出到根目录（升为一级文件夹）")
                other_l1 = [f for f in l1_folders if f.folder_id != frec.parent_folder_id]
                if other_l1:
                    sub_move = menu.addMenu("📂 移动到其他一级文件夹")
                    for target_f in other_l1:
                        act = sub_move.addAction(f"📁 {target_f.name}")
                        move_l1_actions[act] = target_f.folder_id
            elif depth == 1 and not self.cache_store.has_child_log_folders(fid):
                other_l1 = [f for f in l1_folders if f.folder_id != fid]
                if other_l1:
                    sub_move = menu.addMenu("📂 移入其他文件夹（变为子文件夹）")
                    for target_f in other_l1:
                        act = sub_move.addAction(f"📁 {target_f.name}")
                        move_l1_actions[act] = target_f.folder_id

            menu.addSeparator()
            act_delete = menu.addAction("🗑️ 删除文件夹…")

            chosen = menu.exec(global_pos)
            if chosen is None:
                return
            if chosen == act_new_sub:
                self._prompt_create_log_folder(fid)
            elif act_org_folder is not None and chosen == act_org_folder:
                self.organize_log_tree_action(fid)
            elif chosen == act_rename:
                self._prompt_rename_log_folder(fid)
            elif chosen == act_to_root:
                self._handle_log_tree_drop("folder", fid, "", None)
            elif chosen in move_l1_actions:
                self._handle_log_tree_drop("folder", fid, move_l1_actions[chosen], None)
            elif chosen == act_delete:
                self._prompt_delete_log_folder(fid)
            return

        extra_sid = str(item.data(0, VOICE_ROLE_EXTRA_STAGE_ID) or "")
        if not extra_sid:
            return

        all_folders = self.cache_store.list_log_folders()
        l1_folders = [f for f in all_folders if not f.parent_folder_id]
        subs_by_parent: dict[str, list[LogFolderRecord]] = {}
        for f in all_folders:
            if f.parent_folder_id:
                subs_by_parent.setdefault(f.parent_folder_id, []).append(f)
        layouts = self.cache_store.list_log_stage_layouts()
        cur_folder_id = layouts[extra_sid][0] if extra_sid in layouts else ""

        menu = QMenu(self)
        act_rename = menu.addAction("✏️ 重命名…")
        has_alias = bool(self.cache_store.get_stage_alias(extra_sid))
        act_reset = menu.addAction("↩️ 恢复默认名称")
        act_reset.setEnabled(has_alias)

        move_menu = menu.addMenu("📂 移动到文件夹")
        move_target_actions: dict[object, str] = {}
        if cur_folder_id:
            act_root = move_menu.addAction("⬆️ 移出到根目录")
            move_target_actions[act_root] = ""
            if l1_folders:
                move_menu.addSeparator()
        for f in l1_folders:
            if f.folder_id != cur_folder_id:
                act_f = move_menu.addAction(f"📁 {f.name}")
                move_target_actions[act_f] = f.folder_id
            for sf in subs_by_parent.get(f.folder_id, []):
                if sf.folder_id != cur_folder_id:
                    act_sf = move_menu.addAction(f"    └ 📂 {sf.name}")
                    move_target_actions[act_sf] = sf.folder_id
        if move_target_actions:
            move_menu.addSeparator()
        act_new_and_move = move_menu.addAction("➕ 新建文件夹并移入…")

        act_new_folder = menu.addAction("📁 新建文件夹…")
        cur_depth = self.cache_store.get_log_folder_depth(cur_folder_id) if cur_folder_id else 0
        act_org_here = menu.addAction(
            "🧹 一键整理当前层级" if cur_depth in (0, 1) else "🧹 一键整理全部捕获语音"
        )
        menu.addSeparator()
        act_detail = menu.addAction("📋 查看 / 编辑剧情明细…")
        act_del_extra = menu.addAction("🗑️ 删除此捕获语音…")
        act_del_extra.setEnabled(not self._afk_running)

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if chosen == act_rename:
            self._prompt_rename_extra_stage(extra_sid)
        elif chosen == act_reset:
            self.rename_extra_stage(extra_sid, "")
        elif chosen in move_target_actions:
            self._handle_log_tree_drop("stage", extra_sid, move_target_actions[chosen], None)
        elif chosen == act_new_and_move:
            created = self._prompt_create_log_folder("")
            if created is not None:
                self._handle_log_tree_drop("stage", extra_sid, created.folder_id, None)
        elif chosen == act_new_folder:
            self._prompt_create_log_folder("")
        elif chosen == act_org_here:
            self.organize_log_tree_action(cur_folder_id if cur_depth in (0, 1) else None)
        elif chosen == act_detail:
            self._on_voice_tree_double_clicked(item, 0)
        elif chosen == act_del_extra:
            disp = self.cache_store.resolve_stage_display_name(extra_sid)
            self._confirm_and_delete_voice_stages([], [extra_sid], scope_title=disp)

    @staticmethod
    def _collect_descendant_script_stages(node: QTreeWidgetItem) -> list[StageScriptInfo]:
        out: list[StageScriptInfo] = []

        def _walk(cur: QTreeWidgetItem) -> None:
            info = cur.data(0, VOICE_ROLE_SCRIPT_INFO)
            if isinstance(info, StageScriptInfo):
                out.append(info)
                return
            for i in range(cur.childCount()):
                _walk(cur.child(i))

        _walk(node)
        return out

    def _collect_checked_extra_stages(self) -> list[str]:
        return [
            sid
            for sid, item in self._extra_voice_tree_items.items()
            if item.checkState(0) == Qt.CheckState.Checked
        ]

    def _on_text_tree_context_menu(self, pos: QPoint) -> None:
        item = self.chapter_tree.itemAt(pos)
        if item is None:
            return
        global_pos = self.chapter_tree.viewport().mapToGlobal(pos)
        info = item.data(0, VOICE_ROLE_SCRIPT_INFO)
        if isinstance(info, StageScriptInfo):
            has_file = info.path.is_file() and info.path.stat().st_size > 0
            menu = QMenu(self)
            act_preview = menu.addAction("📄 预览剧本文本")
            act_preview.setEnabled(has_file)
            act_del = menu.addAction("🗑️ 删除本地剧本…")
            act_del.setEnabled(has_file and not self._afk_running)
            chosen = menu.exec(global_pos)
            if chosen == act_preview:
                self._on_text_tree_double_clicked(item, 0)
            elif chosen == act_del:
                self._confirm_and_delete_text_stages([info], scope_title=info.display_name or info.stage_id)
            return

        desc = self._collect_descendant_script_stages(item)
        dl_desc = [st for st in desc if st.path.is_file() and st.path.stat().st_size > 0]
        if desc:
            menu = QMenu(self)
            act_del_group = menu.addAction(f"🗑️ 删除本分组已下载剧本 ({len(dl_desc)} 关)…")
            act_del_group.setEnabled(bool(dl_desc) and not self._afk_running)
            if menu.exec(global_pos) == act_del_group:
                self._confirm_and_delete_text_stages(dl_desc, scope_title=item.text(0))

    def delete_text_stages(self, stages: list[StageScriptInfo]) -> int:
        """Delete local script files for given stages and invalidate line-count cache (keeps audio cache)."""
        deleted = 0
        remote_root = self._remote_scripts_dir.resolve()
        seen_paths: set[Path] = set()
        for st in stages:
            try:
                p = st.path.resolve()
            except OSError:
                p = st.path
            if p in seen_paths or not p.is_file():
                continue
            seen_paths.add(p)
            try:
                p.unlink(missing_ok=True)
                deleted += 1
                self._line_count_cache.invalidate(p)
                # Prune empty subdirs ONLY inside remote_scripts_dir (never touch external local folders)
                try:
                    p.relative_to(remote_root)
                    parent = p.parent
                    while parent != remote_root:
                        try:
                            parent.rmdir()
                        except OSError:
                            break
                        parent = parent.parent
                except ValueError:
                    pass
            except OSError as exc:
                self.append_log(f"[删除失败] 无法删除剧本 {p}: {exc}")
        self._line_count_cache.flush()
        self.reload_script_tree()
        self.bus.stage_aliases_changed.emit()
        if deleted > 0:
            self.append_log(f"[文本树] 已删除 {deleted} 个本地剧本文件（已缓存的语音 .ogg 不受影响）。")
        return deleted

    def delete_voice_stages(
        self,
        script_stage_ids: list[str],
        extra_stage_ids: list[str],
    ) -> tuple[int, int]:
        """Delete cached voice DB rows and .ogg files for selected script and/or Log capture stages."""
        all_sids = list(dict.fromkeys([*script_stage_ids, *extra_stage_ids]))
        if not all_sids:
            return 0, 0
        deleted_rows, deleted_files = self.cache_store.delete_stages_cache(
            stage_ids=all_sids,
            cleanup_log_meta_for=set(extra_stage_ids),
        )
        self.reload_voice_tree(preserve_state=True)
        self.bus.stage_aliases_changed.emit()
        self.append_log(
            f"[语音树] 已删除 {len(all_sids)} 个关卡/分组的语音缓存（共清理 {deleted_rows} 条记录、{deleted_files} 个 .ogg 文件）。"
        )
        return deleted_rows, deleted_files

    def _confirm_and_delete_text_stages(
        self,
        stages: list[StageScriptInfo],
        scope_title: str = "",
    ) -> int:
        if self._afk_running:
            dialogs.show_info(self, "提示", "当前有挂机或下载任务正在运行，请先停止后再删除。")
            return 0
        existing = [st for st in stages if st.path.is_file() and st.path.stat().st_size > 0]
        if not existing:
            dialogs.show_info(self, "提示", "所选条目中没有已下载的本地剧本文件可删除。")
            return 0
        preview = [f"• {st.display_name or st.stage_id}" for st in existing[:8]]
        if len(existing) > 8:
            preview.append(f"… 等共 {len(existing)} 个本地剧本")
        local_warn = ""
        if self._tree_mode == "local":
            local_warn = f"\n⚠️ 当前为本地目录模式，将直接删除硬盘中的原始剧本文件（目录：{self.config.script_source_dir}）。"
        header = f"确定要删除「{scope_title}」下的 {len(existing)} 个本地剧本文件吗？" if scope_title else f"确定要删除已勾选的 {len(existing)} 个本地剧本文件吗？"
        confirmed = dialogs.ask_confirm(
            self,
            "确认删除本地剧本",
            f"{header}\n\n"
            + "\n".join(preview)
            + "\n\n说明：仅删除剧本文本文件（在线模式可随时重新下载），不会删除已缓存的 .ogg 语音。"
            + local_warn,
            default_confirm=False,
        )
        if not confirmed:
            return 0
        return self.delete_text_stages(existing)

    def _confirm_and_delete_voice_stages(
        self,
        script_stages: list[StageScriptInfo],
        extra_stage_ids: list[str],
        scope_title: str = "",
    ) -> tuple[int, int]:
        if self._afk_running:
            dialogs.show_info(self, "提示", "当前有挂机或下载任务正在运行，请先停止后再删除。")
            return 0, 0
        summary_map = {row["stage_id"]: row for row in self.cache_store.list_stages_summary()}
        cached_scripts = [
            st for st in script_stages
            if st.stage_id in summary_map and int(summary_map[st.stage_id].get("total", 0)) > 0
        ]
        cached_extras = [
            sid for sid in extra_stage_ids
            if sid in summary_map and int(summary_map[sid].get("total", 0)) > 0
        ]
        if not cached_scripts and not cached_extras:
            dialogs.show_info(self, "提示", "所选条目中暂无已缓存的语音记录可删除。")
            return 0, 0

        labels: list[str] = []
        total_lines = 0
        for st in cached_scripts:
            cnt = int(summary_map[st.stage_id].get("total", 0))
            total_lines += cnt
            labels.append(f"• {st.display_name or st.stage_id} ({cnt} 句)")
        for sid in cached_extras:
            cnt = int(summary_map[sid].get("total", 0))
            total_lines += cnt
            disp = self.cache_store.resolve_stage_display_name(sid)
            labels.append(f"• [Log捕获] {disp} ({cnt} 句)")
        preview = labels[:8]
        if len(labels) > 8:
            preview.append(f"… 等共 {len(labels)} 个关卡/分组")
        header = (
            f"确定要删除「{scope_title}」的语音缓存（共 {total_lines} 句）吗？"
            if scope_title
            else f"确定要批量删除已勾选的 {len(labels)} 个关卡/分组的语音缓存（共 {total_lines} 句）吗？"
        )
        confirmed = dialogs.ask_confirm(
            self,
            "确认删除语音缓存",
            f"{header}\n\n"
            + "\n".join(preview)
            + "\n\n说明：将彻底删除对应的 .ogg 音频文件与数据库缓存记录（不会删除已下载的剧本文本），不可撤销。",
            default_confirm=False,
        )
        if not confirmed:
            return 0, 0
        return self.delete_voice_stages(
            [st.stage_id for st in cached_scripts],
            cached_extras,
        )

    def _handle_delete_checked_tree_items(self) -> None:
        if self._afk_running:
            dialogs.show_info(self, "提示", "当前有挂机或下载任务正在运行，请先停止后再执行删除。")
            return
        if self.tree_tabs.currentIndex() == 0:
            stages = self._collect_checked_from_tree(self.chapter_tree)
            if not stages:
                dialogs.show_info(self, "提示", "请先在「📄 文本树」勾选要删除的章节或关卡。")
                return
            self._confirm_and_delete_text_stages(stages)
        else:
            script_stages = self._collect_checked_from_tree(self.voice_tree)
            extra_sids = self._collect_checked_extra_stages()
            if not script_stages and not extra_sids:
                dialogs.show_info(self, "提示", "请先在「🎙️ 语音树」勾选要删除语音缓存的章节、关卡或捕获项。")
                return
            self._confirm_and_delete_voice_stages(script_stages, extra_sids)

    def _on_log_stage_lines_modified(self) -> None:
        self.reload_voice_tree(preserve_state=True)
        self.bus.stage_aliases_changed.emit()

    def open_log_stage_dialog(self, stage_id: str) -> LogStageLinesDialog:
        """Create editable Log/live capture line dialog (never used for official ArknightsGameData stages)."""
        return LogStageLinesDialog(
            stage_id=stage_id,
            cache_store=self.cache_store,
            doctor_nickname=self.config.doctor_nickname,
            on_rename_stage=self._prompt_rename_extra_stage,
            on_synthesize_line=self._on_synthesize_log_line,
            on_changed=self._on_log_stage_lines_modified,
            on_play_audio=self._on_play_audio,
            on_stop_audio=self._on_stop_audio,
            parent=self,
        )

    def open_official_stage_dialog(self, info: StageScriptInfo) -> OfficialStageVoiceDialog:
        """Create strictly read-only voice cache detail dialog with per-line audition for official stages."""
        stage_id = info.stage_id
        title = info.display_name or info.stage_id
        db_recs = {r.line_uuid: r for r in self.cache_store.get_stage_lines(stage_id, only_done=False)}

        rows: list[OfficialVoiceLineRow] = []
        done_cnt = 0
        total_cnt = 0
        stage_audio_dir: Path | None = None

        if info.path.is_file():
            try:
                script_lines = load_stage_lines(info)
            except Exception:
                script_lines = []
            total_cnt = len(script_lines)
            for ln in script_lines:
                rec = db_recs.get(ln.line_uuid)
                audio_p: Path | None = None
                if rec is not None and rec.status.value == 2:
                    abs_p = self.cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
                    ok_file = bool(rec.audio_path) and abs_p.is_file() and abs_p.stat().st_size >= 64
                    if ok_file:
                        done_cnt += 1
                        audio_p = abs_p
                        if stage_audio_dir is None:
                            stage_audio_dir = abs_p.parent
                        tag = f"🟢 已配音 ({self._format_size_kb(abs_p.stat().st_size)})"
                    else:
                        tag = "💥 文件丢失/损坏"
                elif rec is not None and rec.status.value == 3:
                    tag = "❌ 合成失败"
                else:
                    tag = "⚪ 未配音"
                rows.append(
                    OfficialVoiceLineRow(
                        line_num=ln.line_index + 1,
                        line_uuid=ln.line_uuid,
                        status_text=tag,
                        speaker=ln.speaker or "（旁白）",
                        text=ln.text,
                        audio_path=audio_p,
                    )
                )
        else:
            all_recs = sorted(db_recs.values(), key=lambda r: r.line_index)
            total_cnt = len(all_recs)
            for rec in all_recs:
                abs_p = self.cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
                audio_p = None
                if rec.status.value == 2 and bool(rec.audio_path) and abs_p.is_file() and abs_p.stat().st_size >= 64:
                    done_cnt += 1
                    audio_p = abs_p
                    if stage_audio_dir is None:
                        stage_audio_dir = abs_p.parent
                    tag = f"🟢 已配音 ({self._format_size_kb(abs_p.stat().st_size)})"
                elif rec.status.value == 3:
                    tag = "❌ 合成失败"
                elif rec.status.value == 2:
                    tag = "💥 文件丢失/损坏"
                else:
                    tag = "⚪ 未配音"
                rows.append(
                    OfficialVoiceLineRow(
                        line_num=rec.line_index + 1,
                        line_uuid=rec.line_uuid,
                        status_text=tag,
                        speaker=rec.speaker_norm or "（旁白）",
                        text=rec.text_norm,
                        audio_path=audio_p,
                    )
                )

        open_dir = (
            stage_audio_dir
            if (stage_audio_dir is not None and stage_audio_dir.is_dir())
            else self.cache_store.cache_root
        )
        return OfficialStageVoiceDialog(
            title=title,
            stage_id=stage_id,
            rows=rows,
            done_count=done_cnt,
            total_count=total_cnt,
            open_dir=open_dir,
            on_play_audio=self._on_play_audio,
            on_stop_audio=self._on_stop_audio,
            parent=self,
        )

    def _on_voice_tree_double_clicked(self, item: QTreeWidgetItem, _col: int) -> None:
        """Double-clicking a stage in Voice Tree opens read-only inspector (official) or editable dialog (Log)."""
        info = item.data(0, Qt.ItemDataRole.UserRole)
        is_script_stage = isinstance(info, StageScriptInfo)
        stage_id = info.stage_id if is_script_stage else str(item.data(0, Qt.ItemDataRole.UserRole + 1) or "")
        if not stage_id:
            return

        # Log / live capture stages open the editable line manager dialog (add / edit / delete / audition)
        if not is_script_stage:
            dlg = self.open_log_stage_dialog(stage_id)
            dlg.exec()
            return

        # Official ArknightsGameData / local script stages remain strictly read-only (with audition only)
        dlg = self.open_official_stage_dialog(info)
        dlg.exec()

    @staticmethod
    def _collect_checked_from_tree(tree_w: QTreeWidget) -> list[StageScriptInfo]:
        selected: list[StageScriptInfo] = []

        def _walk(node: QTreeWidgetItem) -> None:
            info = node.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(info, StageScriptInfo):
                if node.checkState(0) == Qt.CheckState.Checked:
                    selected.append(info)
                return
            for idx in range(node.childCount()):
                _walk(node.child(idx))

        for i in range(tree_w.topLevelItemCount()):
            _walk(tree_w.topLevelItem(i))
        return selected

    def _collect_checked_stages(self, prefer_text_tree: bool = False) -> list[StageScriptInfo]:
        """Collect checked stages from the active tree tab (with fallback to the other tab)."""
        if prefer_text_tree or self.tree_tabs.currentIndex() == 0:
            primary = self._collect_checked_from_tree(self.chapter_tree)
            if primary or prefer_text_tree:
                return primary
            return self._collect_checked_from_tree(self.voice_tree)
        primary = self._collect_checked_from_tree(self.voice_tree)
        if primary:
            return primary
        return self._collect_checked_from_tree(self.chapter_tree)

    def _collect_local_downloaded_stages(self) -> list[StageScriptInfo]:
        """Collect all StageScriptInfo leaves in the tree whose script file already exists locally."""
        local_stages: list[StageScriptInfo] = []

        def _walk(node: QTreeWidgetItem) -> None:
            info = node.data(0, Qt.ItemDataRole.UserRole)
            if isinstance(info, StageScriptInfo):
                if info.path.is_file() and info.path.stat().st_size > 0:
                    local_stages.append(info)
                return
            for idx in range(node.childCount()):
                _walk(node.child(idx))

        for i in range(self.chapter_tree.topLevelItemCount()):
            _walk(self.chapter_tree.topLevelItem(i))
        return local_stages

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        st = widget.style()
        if st is not None:
            st.unpolish(widget)
            st.polish(widget)
        widget.update()

    def _set_afk_buttons_state(self, mode: str) -> None:
        """Update button labels, enabled state, and running highlight immediately on click."""
        if mode == "idle":
            self.btn_download_scripts.setText("📥 下载剧本")
            self.btn_download_scripts.setEnabled(True)
            self.btn_download_scripts.setProperty("running", False)
            self.btn_start_afk.setText("▶ 开始挂机")
            self.btn_start_afk.setEnabled(True)
            self.btn_start_afk.setProperty("running", False)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(False)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("🛡️ 校验完整性")
            self.btn_verify_integrity.setEnabled(True)
            self.btn_verify_integrity.setProperty("running", False)
        elif mode == "downloading_only":
            self.btn_download_scripts.setText("⏳ 下载剧本中…")
            self.btn_download_scripts.setEnabled(False)
            self.btn_download_scripts.setProperty("running", True)
            self.btn_start_afk.setText("▶ 开始挂机")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", False)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(True)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("🛡️ 校验完整性")
            self.btn_verify_integrity.setEnabled(False)
            self.btn_verify_integrity.setProperty("running", False)
        elif mode == "downloading":
            self.btn_download_scripts.setText("📥 下载剧本")
            self.btn_download_scripts.setEnabled(False)
            self.btn_download_scripts.setProperty("running", False)
            self.btn_start_afk.setText("⏳ 拉取剧本中…")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", True)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(True)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("🛡️ 校验完整性")
            self.btn_verify_integrity.setEnabled(False)
            self.btn_verify_integrity.setProperty("running", False)
        elif mode == "batch_running":
            self.btn_download_scripts.setText("📥 下载剧本")
            self.btn_download_scripts.setEnabled(False)
            self.btn_download_scripts.setProperty("running", False)
            self.btn_start_afk.setText("⏳ 挂机运行中…")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", True)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(True)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("🛡️ 校验完整性")
            self.btn_verify_integrity.setEnabled(False)
            self.btn_verify_integrity.setProperty("running", False)
        elif mode == "repairing":
            self.btn_download_scripts.setText("📥 下载剧本")
            self.btn_download_scripts.setEnabled(False)
            self.btn_download_scripts.setProperty("running", False)
            self.btn_start_afk.setText("⏳ 补录修复中…")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", True)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(True)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("🛡️ 校验完整性")
            self.btn_verify_integrity.setEnabled(False)
            self.btn_verify_integrity.setProperty("running", False)
        elif mode == "visual_running":
            self.btn_download_scripts.setText("📥 下载剧本")
            self.btn_download_scripts.setEnabled(False)
            self.btn_download_scripts.setProperty("running", False)
            self.btn_start_afk.setText("👁️ Log 挂机中…")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", True)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(True)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("🛡️ 校验完整性")
            self.btn_verify_integrity.setEnabled(False)
            self.btn_verify_integrity.setProperty("running", False)
        elif mode == "stopping":
            self.btn_download_scripts.setEnabled(False)
            self.btn_start_afk.setText("⏳ 正在停止…")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", True)
            self.btn_stop_afk.setText("⏳ 正在停止…")
            self.btn_stop_afk.setEnabled(False)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setEnabled(False)
        elif mode == "auditing":
            self.btn_download_scripts.setText("📥 下载剧本")
            self.btn_download_scripts.setEnabled(False)
            self.btn_download_scripts.setProperty("running", False)
            self.btn_start_afk.setText("▶ 开始挂机")
            self.btn_start_afk.setEnabled(False)
            self.btn_start_afk.setProperty("running", False)
            self.btn_stop_afk.setText("■ 停止")
            self.btn_stop_afk.setEnabled(False)
            self.btn_stop_afk.setProperty("running", False)
            self.btn_verify_integrity.setText("⏳ 校验中…")
            self.btn_verify_integrity.setEnabled(False)
            self.btn_verify_integrity.setProperty("running", True)

        if hasattr(self, "visual_name_edit"):
            self.visual_name_edit.setEnabled(mode == "idle")
        if hasattr(self, "btn_delete_checked"):
            self.btn_delete_checked.setEnabled(mode == "idle")
        for btn in (self.btn_download_scripts, self.btn_start_afk, self.btn_stop_afk, self.btn_verify_integrity):
            self._repolish(btn)

    def _handle_download_scripts_only(self) -> None:
        if self._afk_running or self._on_download_scripts_only is None:
            return
        stages = self._collect_checked_stages(prefer_text_tree=True)
        if not stages:
            dialogs.show_info(self, "提示", "请先在左侧「📄 文本树」勾选至少一个章节或关卡。")
            return

        missing = [
            st for st in stages
            if st.remote_story_txt and (not st.path.is_file() or st.path.stat().st_size == 0)
        ]
        if not missing:
            # All selected stages already exist locally: compute exact total sentence count immediately!
            total_lines = 0
            done_lines = 0
            summary_map = {row["stage_id"]: row for row in self.cache_store.list_stages_summary()}
            self._summary_map = summary_map
            for st in stages:
                _, d_cnt, t_cnt = self._format_voice_stage_badge(st, summary_map)
                done_lines += d_cnt
                total_lines += t_cnt
            self._line_count_cache.flush()
            msg = f"所选 {len(stages)} 关剧本文本均已下载完毕，共 {total_lines} 句（语音已配 {done_lines}/{total_lines} 句），可直接点击「▶ 开始挂机」。"
            self.stats_lbl.setText(f"文本就绪 · 共 {total_lines} 句（语音已配 {done_lines}/{total_lines} 句）")
            self.append_log(msg)
            return

        self.tree_tabs.setCurrentIndex(0)  # Show live 待下载 / 下载中 transitions in Text Tree
        self._afk_running = True
        self._active_afk_track = "download"
        self._set_afk_buttons_state("downloading_only")
        self.progress_bar.setRange(0, len(missing))
        self.progress_bar.setValue(0)
        self.stats_lbl.setText(f"正在下载 {len(missing)} 个关卡剧本文本（不合成音频）…")
        self.append_log(f"开始仅下载剧本：共勾选 {len(stages)} 关，其中 {len(missing)} 关待从 ArknightsGameData 下载。")
        self._on_download_scripts_only(stages)

    def _on_script_download_finished(self, downloaded: int, skipped: int, failed: int, total_lines: int) -> None:
        self._afk_running = False
        self._active_afk_track = ""
        self._set_afk_buttons_state("idle")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100 if failed == 0 else 0)
        # Refresh Voice Tree and Text Tree tab badge without wiping checkmarks in Text Tree
        dl_total = sum(
            1 for item in self._stage_tree_items.values() if item.text(1).startswith("📄")
        )
        self.tree_tabs.setTabText(0, f"📄 文本树 (已下{dl_total}关)")
        self.reload_voice_tree(preserve_state=True)
        self.stats_lbl.setText(
            f"剧本就绪 · 新下载 {downloaded} 关 · 已有 {skipped} 关 · 共 {total_lines} 句（可切至「🎙️ 语音树」或直接点「▶ 开始挂机」）"
        )
        self.append_log(
            f"=== 剧本下载完成：新下载={downloaded} 关，已有={skipped} 关，失败={failed} 关，所选总计 {total_lines} 句 ==="
        )

    def _handle_verify_integrity(self) -> None:
        if self._on_run_integrity_check is None:
            return
        if self._afk_running:
            dialogs.show_info(self, "提示", "挂机任务正在运行，请等待完成或先点击「停止」后再执行校验。")
            return

        checked = self._collect_checked_stages()
        if checked:
            target_stages = checked
            scope_label = f"已勾选的 {len(checked)} 个关卡"
        else:
            local_ready = self._collect_local_downloaded_stages()
            if local_ready:
                target_stages = local_ready
                scope_label = f"当前目录已就绪的 {len(local_ready)} 个关卡"
            else:
                target_stages = []
                scope_label = "全库已缓存音频文件"

        force_refresh = False
        has_remote = any(st.remote_story_txt for st in target_stages)
        if has_remote:
            box = QMessageBox(self)
            box.setWindowTitle("选择完整性校验方式")
            box.setIcon(QMessageBox.Icon.Question)
            box.setText(
                f"即将校验「{scope_label}」：\n\n"
                "• ⚡ 快速本地校验：不联网，秒级核对本地剧本、硬盘 .ogg 是否丢失/损坏及改音色后的过期项。\n"
                "• 🌐 同步最新剧本并校验：先联网从 ArknightsGameData 重新拉取最新剧本覆盖本地，再核对官方热更改词。"
            )
            btn_local = box.addButton("⚡ 快速本地校验", QMessageBox.ButtonRole.AcceptRole)
            btn_sync = box.addButton("🌐 同步最新剧本并校验", QMessageBox.ButtonRole.ActionRole)
            btn_cancel = box.addButton("取消", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(btn_local)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_cancel or clicked is None:
                return
            force_refresh = clicked is btn_sync

        self._set_afk_buttons_state("auditing")
        self.progress_bar.setRange(0, max(1, len(target_stages)))
        self.progress_bar.setValue(0)
        self.stats_lbl.setText(f"正在校验完整性（{scope_label}）…")
        self.append_log(
            f"=== 开始完整性校验：{scope_label}"
            + ("（含同步最新在线剧本） ===" if force_refresh else " ===")
        )
        self._on_run_integrity_check(target_stages, force_refresh, scope_label)

    def _on_integrity_progress(self, done: int, total: int, msg: str) -> None:
        self.progress_bar.setRange(0, max(1, total))
        self.progress_bar.setValue(done)
        self.stats_lbl.setText(f"校验进度 {done}/{total}")
        if msg:
            self.append_log(msg)

    def _on_integrity_finished(self, report: object, show_dialog: bool = True) -> None:
        if not self._afk_running:
            self._set_afk_buttons_state("idle")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)

        if not isinstance(report, IntegrityAuditReport):
            self.stats_lbl.setText("校验结束")
            return

        summary = report.format_summary()
        self.append_log("=== 完整性校验报告 ===\n" + summary)
        self.reload_script_tree()

        if not report.has_issues:
            self.stats_lbl.setText(f"校验通过 · {report.valid_lines or report.db_only_checked} 项全部完好")
            if show_dialog:
                dialogs.show_info(self, "完整性校验通过", summary)
            return

        self.stats_lbl.setText(
            f"校验发现异常 · 缺 {report.missing_lines} · 坏 {report.corrupt_audio_lines + report.db_only_corrupt} · 过期 {report.stale_hash_lines}"
        )
        if not show_dialog:
            return

        if report.has_repairable_work and self._on_repair_integrity is not None:
            confirmed = dialogs.ask_confirm(
                self,
                "发现可修复的剧情/音频缺口",
                summary + "\n\n是否立即一键补录修复缺漏、损坏或过期的条目？",
                default_confirm=True,
            )
            if confirmed:
                self._start_integrity_repair(report)
        else:
            dialogs.show_warning(self, "完整性校验发现异常", summary)

    def _start_integrity_repair(self, report: IntegrityAuditReport) -> None:
        if self._afk_running or self._on_repair_integrity is None:
            return
        self.radio_batch.setChecked(True)
        self._afk_running = True
        self._active_afk_track = "batch"
        self._set_afk_buttons_state("repairing")
        self.progress_bar.setRange(0, 0)
        self.stats_lbl.setText("正在启动一键补录修复…")
        self._on_repair_integrity(report)

    def _handle_start_afk(self) -> None:
        if self._afk_running:
            return
        if self.radio_batch.isChecked():
            stages = self._collect_checked_stages()
            if not stages:
                dialogs.show_info(self, "提示", "请先在左侧章节树勾选至少一个章节或关卡。")
                return
            self._afk_running = True
            self._active_afk_track = "batch"
            if self._on_start_batch_stages is not None:
                remote_missing = sum(
                    1 for st in stages if st.remote_story_txt and (not st.path.is_file() or st.path.stat().st_size == 0)
                )
                if remote_missing > 0:
                    self._set_afk_buttons_state("downloading")
                    self.progress_bar.setRange(0, remote_missing)
                    self.progress_bar.setValue(0)
                    self.stats_lbl.setText(f"准备从 ArknightsGameData 拉取 {remote_missing} 个关卡剧本…")
                    self.append_log(
                        f"开始轨道一挂机：共选 {len(stages)} 关（其中 {remote_missing} 关需先从 ArknightsGameData 拉取剧本）。"
                    )
                else:
                    self._set_afk_buttons_state("batch_running")
                    self.progress_bar.setRange(0, 0)
                    self.stats_lbl.setText(f"正在解析 {len(stages)} 个本地剧本…")
                    self.append_log(f"开始轨道一后台极速挂机：共 {len(stages)} 关，正在解析剧本…")
                self._on_start_batch_stages(stages)
            else:
                self._set_afk_buttons_state("batch_running")
                all_lines: list[StoryLine] = []
                for st in stages:
                    all_lines.extend(load_stage_lines(st))
                if not all_lines:
                    self._afk_running = False
                    self._active_afk_track = ""
                    self._set_afk_buttons_state("idle")
                    dialogs.show_info(self, "提示", "所选剧本未解析出有效台词。")
                    return
                self.progress_bar.setMaximum(len(all_lines))
                self.progress_bar.setValue(0)
                self.append_log(f"开始轨道一后台极速挂机：共 {len(stages)} 关，{len(all_lines)} 句台词。")
                self._on_start_batch(all_lines)
        else:
            capture_name = self.visual_name_edit.text().strip() if hasattr(self, "visual_name_edit") else ""
            self._afk_running = True
            self._active_afk_track = "visual"
            self._last_visual_synth_count = 0
            self._set_afk_buttons_state("visual_running")
            self.progress_bar.setRange(0, 0)  # Indeterminate activity bar
            started_res = self._invoke_start_visual_afk(capture_name)
            active_label = capture_name
            if isinstance(started_res, tuple) and len(started_res) >= 2 and started_res[1]:
                active_label = str(started_res[1])
            if active_label:
                self.stats_lbl.setText(f"Log 视觉挂机已启动（{active_label}） · 等待进入游戏 Log 界面…")
                self.append_log(f"开始轨道二 Log 视觉挂机 · 分组「{active_label}」（请进入游戏 Log 界面并保持贴底）。")
            else:
                self.stats_lbl.setText("Log 视觉挂机已启动 · 等待进入游戏 Log 界面…")
                self.append_log("开始轨道二 Log 视觉挂机（请进入游戏 Log 界面并保持贴底）。")

    def _invoke_start_visual_afk(self, capture_name: str) -> object:
        """Pass capture_name when callback accepts it, staying backward compatible with 0-arg callbacks."""
        try:
            sig = inspect.signature(self._on_start_visual_afk)
            params = list(sig.parameters.values())
            accepts_arg = any(
                p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)
                for p in params
            )
        except (TypeError, ValueError):
            accepts_arg = False
        if accepts_arg:
            return self._on_start_visual_afk(capture_name)
        return self._on_start_visual_afk()

    def _handle_stop_afk(self) -> None:
        if not self._afk_running:
            return
        active = self._active_afk_track or ("batch" if self.radio_batch.isChecked() else "visual")
        if active in ("batch", "download"):
            self._set_afk_buttons_state("stopping")
            self.stats_lbl.setText("已收到停止指令，正在等待当前任务安全收尾…")
            self.append_log(
                "已请求停止剧本下载，等待当前请求结束…"
                if active == "download"
                else "已请求停止后台挂机，等待当前处理中的条目安全结束…"
            )
            self._on_stop_batch()
        else:
            self._on_stop_visual_afk()
            self._afk_running = False
            self._active_afk_track = ""
            self._set_afk_buttons_state("idle")
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
            self.stats_lbl.setText("已停止 Log 视觉挂机")
            self.append_log("已停止 Log 视觉挂机。")

    def _refresh_voice_stage_now(self, stage_id: str, query_db: bool = True) -> None:
        """Update a single stage's Voice Tree badge, chapter total, category count, and tab header in-place."""
        if not stage_id:
            return
        if query_db:
            row = self.cache_store.get_stage_summary(stage_id)
            if row is not None:
                self._summary_map[stage_id] = row

        st_item = self._voice_tree_items.get(stage_id)
        if st_item is None:
            return
        info = st_item.data(0, Qt.ItemDataRole.UserRole)
        if not isinstance(info, StageScriptInfo):
            return

        badge, new_done, new_denom = self._format_voice_stage_badge(info, self._summary_map)
        st_item.setText(1, badge)

        old_done, old_denom = self._voice_stage_counts.get(stage_id, (0, 0))
        self._voice_stage_counts[stage_id] = (new_done, new_denom)
        self._voice_total_done = max(0, self._voice_total_done + (new_done - old_done))
        self._voice_total_lines = max(0, self._voice_total_lines + (new_denom - old_denom))
        if self._voice_total_lines > 0 or self._voice_total_done > 0:
            self.tree_tabs.setTabText(1, f"🎙️ 语音树 ({self._voice_total_done}/{self._voice_total_lines}句)")

        ch_item = st_item.parent()
        if ch_item is not None:
            self._refresh_voice_chapter_badge(ch_item, self._summary_map)
            cat_item = ch_item.parent()
            if cat_item is not None:
                done_chs = sum(
                    1 for i in range(cat_item.childCount()) if cat_item.child(i).text(1).startswith("🟢")
                )
                total_chs = cat_item.childCount()
                cat_item.setText(1, f"已完成 {done_chs}/{total_chs} 章" if done_chs else f"{total_chs} 章")

    def _flush_pending_voice_updates(self) -> None:
        if not self._pending_voice_stage_updates:
            return
        dirty = list(self._pending_voice_stage_updates)
        self._pending_voice_stage_updates.clear()
        for sid in dirty:
            self._refresh_voice_stage_now(sid, query_db=True)

    def _clear_all_tree_checks(self) -> None:
        """Uncheck all checked leaves across both Text Tree and Voice Tree (including Log items)."""
        for item in self._stage_tree_items.values():
            if item.checkState(0) != Qt.CheckState.Unchecked:
                item.setCheckState(0, Qt.CheckState.Unchecked)
        for item in self._voice_tree_items.values():
            if item.checkState(0) != Qt.CheckState.Unchecked:
                item.setCheckState(0, Qt.CheckState.Unchecked)
        for item in self._extra_voice_tree_items.values():
            if item.checkState(0) != Qt.CheckState.Unchecked:
                item.setCheckState(0, Qt.CheckState.Unchecked)
        for item in self._log_folder_items.values():
            if item.checkState(0) != Qt.CheckState.Unchecked:
                item.setCheckState(0, Qt.CheckState.Unchecked)
        if self._log_root_item is not None and self._log_root_item.checkState(0) != Qt.CheckState.Unchecked:
            self._log_root_item.setCheckState(0, Qt.CheckState.Unchecked)

    def _uncheck_stage_in_both_trees(self, stage_id: str) -> None:
        for mapping in (self._stage_tree_items, self._voice_tree_items):
            item = mapping.get(stage_id)
            if item is not None and item.checkState(0) != Qt.CheckState.Unchecked:
                item.setCheckState(0, Qt.CheckState.Unchecked)

    def _on_batch_stages_queued(self, stage_ids: list) -> None:
        """Called right before voice synthesis begins: ensure newly downloaded stages exist in Voice Tree and mark queued."""
        if not stage_ids:
            return
        self._active_batch_stage_ids = set(stage_ids)
        dl_total = sum(
            1 for item in self._stage_tree_items.values() if item.text(1).startswith("📄")
        )
        if self._tree_mode == "remote" and dl_total > 0:
            self.tree_tabs.setTabText(0, f"📄 文本树 (已下{dl_total}关)")

        if any(sid not in self._voice_tree_items for sid in stage_ids):
            self.reload_voice_tree(preserve_state=True)

        for sid in stage_ids:
            st_item = self._voice_tree_items.get(sid)
            if st_item is None:
                continue
            info = st_item.data(0, Qt.ItemDataRole.UserRole)
            if not isinstance(info, StageScriptInfo):
                continue
            badge, _, _ = self._format_voice_stage_badge(info, self._summary_map)
            if not badge.startswith("🟢"):
                self._stage_voice_states[sid] = "queued"
                self._refresh_voice_stage_now(sid, query_db=False)
        self.tree_tabs.setCurrentIndex(1)

    def _on_stage_voice_progress(self, stage_id: str, event_kind: str) -> None:
        """Real-time Voice Tree update as each stage/line transitions queued -> voicing -> done."""
        if not stage_id:
            return
        if event_kind == "synthesizing":
            self._stage_voice_states[stage_id] = "voicing"
            self._refresh_voice_stage_now(stage_id, query_db=False)
            return
        if event_kind == "skipped":
            self._pending_voice_stage_updates.add(stage_id)
            if not self._voice_flush_timer.isActive():
                self._voice_flush_timer.start()
            return
        # "generated" / "failed": refresh immediately so every completed line and stage flips live!
        self._pending_voice_stage_updates.discard(stage_id)
        self._refresh_voice_stage_now(stage_id, query_db=True)

    def _on_batch_progress(self, gen: int, skip: int, fail: int, total: int, msg: str) -> None:
        if self._afk_running and self.btn_stop_afk.isEnabled() and self.btn_start_afk.text() != "⏳ 挂机运行中…":
            self._set_afk_buttons_state("batch_running")
        self.progress_bar.setMaximum(max(1, total))
        self.progress_bar.setValue(gen + skip + fail)
        self.stats_lbl.setText(f"进度 {gen + skip + fail}/{total} · 新生成 {gen} · 跳过 {skip} · 失败 {fail}")
        if msg:
            self.append_log(msg)

    def _on_batch_finished(self, gen: int, skip: int, fail: int, total: int) -> None:
        self._voice_flush_timer.stop()
        self._pending_voice_stage_updates.clear()
        touched_sids = set(self._stage_voice_states.keys()) | set(self._active_batch_stage_ids)
        self._stage_voice_states.clear()
        self._active_batch_stage_ids.clear()
        self._afk_running = False
        self._active_afk_track = ""
        self._set_afk_buttons_state("idle")
        if total <= 0:
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setValue(0)
        self.stats_lbl.setText(f"挂机结束 · 新生成 {gen} · 跳过 {skip} · 失败 {fail} / 总计 {total}")
        self.append_log(f"=== 挂机批次完成：新生成={gen}, 跳过={skip}, 失败={fail} ===")

        # Sync Voice Tree badges in-place (preserving expanded chapters & scroll) and auto-uncheck completed stages
        summary_map = {row["stage_id"]: row for row in self.cache_store.list_stages_summary()}
        self._summary_map = summary_map
        if any(sid not in self._voice_tree_items for sid in touched_sids):
            self.reload_voice_tree(summary_map, preserve_state=True)
        else:
            for sid in touched_sids:
                self._refresh_voice_stage_now(sid, query_db=False)

        # Auto-uncheck stages that completed voicing in BOTH Text Tree & Voice Tree;
        # keep unfinished/interrupted/failed stages checked so resuming takes 1 click.
        batch_all_done = total > 0 and fail == 0 and (gen + skip) >= total
        for sid in touched_sids:
            v_item = self._voice_tree_items.get(sid)
            is_complete = v_item is not None and v_item.text(1).startswith("🟢")
            if is_complete or batch_all_done:
                self._uncheck_stage_in_both_trees(sid)

        self.reload_registry_table()
        # Trigger Python GC post-batch (Feasibility Report §1.1.2)
        QTimer.singleShot(500, gc.collect)

    def _on_visual_afk_update(self, captured: int, synth: int, failed: int, state: str, msg: str) -> None:
        self.stats_lbl.setText(f"Log 状态: {state} · 捕获 {captured} · 已缓存 {synth} · 失败 {failed}")
        if msg:
            self.append_log(msg)
        if synth > self._last_visual_synth_count:
            self._last_visual_synth_count = synth
            self.reload_voice_tree(preserve_state=True)

    def append_log(self, text: str) -> None:
        self.log_box.appendPlainText(text)

    # ---------------- Tab 2: Voice Registry + Manual Import ----------------

    @staticmethod
    def classify_voice_gender(base_voice_id: str) -> str:
        """Classify single, blended, or cloud preset voice ID into 'female' | 'male' | 'other'."""
        raw = (base_voice_id or "").strip()
        vid = raw.lower()
        has_f = "zf_" in vid
        has_m = "zm_" in vid
        if has_f and not has_m:
            return "female"
        if has_m and not has_f:
            return "male"
        for spec in TTS_PROTOCOL_SPECS.values():
            if raw in spec.get("female_voices", ()):
                return "female"
            if raw in spec.get("male_voices", ()):
                return "male"
        return "other"

    @classmethod
    def sort_registry_entries(cls, entries: list) -> list:
        """Sort registry entries: Chinese (Pinyin) -> English (A-Z) -> Digits (0-9) -> Symbols."""
        return sorted(
            entries,
            key=lambda e: registry_display_sort_key(
                getattr(e, "display_name", ""),
                getattr(e, "sprite_id", ""),
            ),
        )

    @classmethod
    def filter_registry_entries(
        cls,
        entries: list,
        keyword: str = "",
        gender: str = "all",
        source: str = "all",
        lock_state: str = "all",
    ) -> list:
        kw = (keyword or "").strip().lower()
        out = []
        for entry in entries:
            if kw:
                hay = f"{entry.display_name} {entry.sprite_id} {entry.base_voice_id}".lower()
                if kw not in hay:
                    continue
            if gender != "all" and cls.classify_voice_gender(entry.base_voice_id) != gender:
                continue
            if source != "all" and entry.source != source:
                continue
            is_locked = entry.source == "user_locked"
            if lock_state == "locked" and not is_locked:
                continue
            if lock_state == "unlocked" and is_locked:
                continue
            out.append(entry)
        return cls.sort_registry_entries(out)

    def _build_registry_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Row 1: Top actions & PRTS metadata sync / manual download guidance (Spec §11.1 — no audio crawler)
        guide_bar = QHBoxLayout()
        guide_bar.setSpacing(6)
        btn_prts = QPushButton("🔗 PRTS 干员语音页")
        btn_prts.setProperty("compact", True)
        btn_prts.setToolTip(
            "打开 PRTS Wiki 干员语音页（若已勾选或选中单个干员则直达其 /语音记录 页；如需克隆参考音频请手动下载，本工具绝不内置官方语音爬虫）"
        )
        btn_prts.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_prts.clicked.connect(self._handle_open_prts_voice_page)

        self.btn_sync_prts = QPushButton("🌐 同步 PRTS 性别与立绘索引")
        self.btn_sync_prts.setProperty("compact", True)
        self.btn_sync_prts.setProperty("primary", True)
        self.btn_sync_prts.setToolTip(
            "通过 PRTS Cargo API 拉取全干员性别表与 AVG 立绘映射文本（仅同步轻量文本，绝不下载官方音频或图片；同步后自动修正未锁定角色男女音色）"
        )
        self.btn_sync_prts.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_sync_prts.setEnabled(self._on_sync_prts_metadata is not None)
        self.btn_sync_prts.clicked.connect(self._handle_sync_prts_metadata)

        self.btn_import_voiced_ops = QPushButton("📋 获取有语音干员")
        self.btn_import_voiced_ops.setProperty("compact", True)
        self.btn_import_voiced_ops.setProperty("accent", True)
        self.btn_import_voiced_ops.setToolTip(
            "一键通过 PRTS API 拉取「分类:干员语音」全干员名，联动性别索引自动分配男女音色并直接写入角色表"
            "（自动合并阿米娅升变形态；已有角色配置原样保留绝不覆盖；绝不下载官方音频）"
        )
        self.btn_import_voiced_ops.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_import_voiced_ops.setEnabled(self._on_import_voiced_operators is not None)
        self.btn_import_voiced_ops.clicked.connect(self._handle_import_voiced_operators)

        btn_export = QPushButton("导出 JSON")
        btn_export.setProperty("compact", True)
        btn_export.setToolTip("导出 Voice_Registry.json")
        btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_export.clicked.connect(self._export_registry)
        btn_import_reg = QPushButton("导入 JSON")
        btn_import_reg.setProperty("compact", True)
        btn_import_reg.setToolTip("导入 Voice_Registry.json")
        btn_import_reg.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_import_reg.clicked.connect(self._import_registry)
        btn_batch_pair = QPushButton("📂 批量扫描语音目录")
        btn_batch_pair.setProperty("compact", True)
        btn_batch_pair.setToolTip(
            "纯离线扫描本地语音文件夹（支持 char_xxx 干员目录、中文名目录及 干员名_01.wav/.txt 配对），自动按 charId/中文名批量绑定参考音频供克隆引擎使用"
        )
        btn_batch_pair.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_batch_pair.clicked.connect(self._batch_pair_samples)
        btn_refresh = QPushButton("🔄 刷新")
        btn_refresh.setProperty("compact", True)
        btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_refresh.clicked.connect(self.reload_registry_table)

        guide_bar.addWidget(btn_prts)
        guide_bar.addWidget(self.btn_sync_prts)
        guide_bar.addWidget(self.btn_import_voiced_ops)
        guide_bar.addStretch(1)
        guide_bar.addWidget(btn_batch_pair)
        guide_bar.addWidget(btn_import_reg)
        guide_bar.addWidget(btn_export)
        guide_bar.addWidget(btn_refresh)
        layout.addLayout(guide_bar)

        # Row 2: Real-time search + multi-dimensional filters (gender / source / lock status)
        filter_strip = QFrame()
        filter_strip.setProperty("toolbar_strip", True)
        filter_bar = QHBoxLayout(filter_strip)
        filter_bar.setContentsMargins(10, 8, 10, 8)
        filter_bar.setSpacing(8)
        self.reg_search_edit = QLineEdit()
        self.reg_search_edit.setPlaceholderText("🔍 按角色名 / 立绘 ID / 音色 ID 搜索…")
        self.reg_search_edit.setClearButtonEnabled(True)
        self.reg_search_edit.textChanged.connect(self._on_reg_search_text_changed)

        self.reg_gender_filter = QComboBox()
        self.reg_gender_filter.addItem("全部性别", "all")
        self.reg_gender_filter.addItem("♀ 女声 (zf_*)", "female")
        self.reg_gender_filter.addItem("♂ 男声 (zm_*)", "male")
        self.reg_gender_filter.addItem("混合 / 其他", "other")
        self.reg_gender_filter.currentIndexChanged.connect(self._on_reg_filter_changed)

        self.reg_source_filter = QComboBox()
        self.reg_source_filter.addItem("全部来源", "all")
        self.reg_source_filter.addItem("手动锁定 (user_locked)", "user_locked")
        self.reg_source_filter.addItem("剧本精确 (script_exact)", "script_exact")
        self.reg_source_filter.addItem("Log 回退 (log_fallback)", "log_fallback")
        self.reg_source_filter.currentIndexChanged.connect(self._on_reg_filter_changed)

        self.reg_lock_filter = QComboBox()
        self.reg_lock_filter.addItem("全部锁定状态", "all")
        self.reg_lock_filter.addItem("🔒 仅已锁定", "locked")
        self.reg_lock_filter.addItem("🔓 仅未锁定", "unlocked")
        self.reg_lock_filter.currentIndexChanged.connect(self._on_reg_filter_changed)

        btn_reset_filter = QPushButton("重置筛选")
        btn_reset_filter.setProperty("compact", True)
        btn_reset_filter.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_reset_filter.clicked.connect(self._reset_registry_filters)

        lbl_g = QLabel("性别:")
        lbl_g.setProperty("role", "muted")
        lbl_s = QLabel("来源:")
        lbl_s.setProperty("role", "muted")
        lbl_l = QLabel("状态:")
        lbl_l.setProperty("role", "muted")
        filter_bar.addWidget(self.reg_search_edit, 2)
        filter_bar.addWidget(lbl_g)
        filter_bar.addWidget(self.reg_gender_filter)
        filter_bar.addWidget(lbl_s)
        filter_bar.addWidget(self.reg_source_filter)
        filter_bar.addWidget(lbl_l)
        filter_bar.addWidget(self.reg_lock_filter)
        filter_bar.addWidget(btn_reset_filter)
        layout.addWidget(filter_strip)

        # Row 3: Selection & Batch Lock / Unlock / MiniMax Clone toolbar + filtered count indicator
        batch_bar = QHBoxLayout()
        batch_bar.setSpacing(6)
        btn_sel_all = QPushButton("☑️ 全选")
        btn_sel_all.setProperty("compact", True)
        btn_sel_all.setToolTip("全选当前筛选结果")
        btn_sel_all.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_sel_all.clicked.connect(lambda: self.select_all_registry_rows(True))
        btn_sel_none = QPushButton("☐ 取消")
        btn_sel_none.setProperty("compact", True)
        btn_sel_none.setToolTip("取消全选")
        btn_sel_none.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_sel_none.clicked.connect(lambda: self.select_all_registry_rows(False))
        btn_batch_lock = QPushButton("🔒 批量锁定")
        btn_batch_lock.setProperty("accent", True)
        btn_batch_lock.setProperty("compact", True)
        btn_batch_lock.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_batch_lock.clicked.connect(self.batch_lock_selected_rows)
        btn_batch_unlock = QPushButton("🔓 批量解锁")
        btn_batch_unlock.setProperty("compact", True)
        btn_batch_unlock.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_batch_unlock.clicked.connect(self.batch_unlock_selected_rows)
        self.btn_minimax_batch_clone = QPushButton("🎙️ 音色复刻所选")
        self.btn_minimax_batch_clone.setProperty("compact", True)
        self.btn_minimax_batch_clone.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_minimax_batch_clone.setEnabled(self._on_start_minimax_clone is not None)
        self.btn_minimax_batch_clone.clicked.connect(self._handle_minimax_batch_clone_clicked)
        self.refresh_clone_provider_ui()
        self.btn_batch_delete_reg = QPushButton("🗑️ 批量删除")
        self.btn_batch_delete_reg.setProperty("compact", True)
        self.btn_batch_delete_reg.setToolTip(
            "删除已勾选的角色音色注册记录（绝不删除语音树中已合成的剧情配音缓存；下次出场将自动重建）"
        )
        self.btn_batch_delete_reg.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_batch_delete_reg.clicked.connect(self._handle_batch_delete_registry_rows)
        self.prts_meta_status_lbl = QLabel("")
        self.prts_meta_status_lbl.setProperty("role", "hint")
        self._refresh_prts_meta_status_label()
        self.reg_count_lbl = QLabel("共 0 个角色")
        self.reg_count_lbl.setProperty("role", "muted")

        batch_bar.addWidget(btn_sel_all)
        batch_bar.addWidget(btn_sel_none)
        batch_bar.addWidget(btn_batch_lock)
        batch_bar.addWidget(btn_batch_unlock)
        batch_bar.addWidget(self.btn_minimax_batch_clone)
        batch_bar.addWidget(self.btn_batch_delete_reg)
        batch_bar.addStretch(1)
        batch_bar.addWidget(self.prts_meta_status_lbl)
        batch_bar.addWidget(self.reg_count_lbl)
        layout.addLayout(batch_bar)

        self.reg_import_status_lbl = QLabel("")
        self.reg_import_status_lbl.setWordWrap(True)
        self.reg_import_status_lbl.setVisible(False)
        layout.addWidget(self.reg_import_status_lbl)

        self._reg_row_meta: list[tuple[str, str, QComboBox, QDoubleSpinBox]] = []
        self.reg_table = QTableWidget(0, 7)
        self.reg_table.setAlternatingRowColors(True)
        self.reg_table.setShowGrid(False)
        self.reg_table.verticalHeader().setVisible(False)
        self.reg_table.setHorizontalHeaderLabels([
            "选择",
            "角色名",
            "立绘 ID (sprite_id)",
            "音色 (zf/zm/云端)",
            "语速",
            "来源 / 锁定状态",
            "快捷修正 / 单条锁",
        ])
        hdr = self.reg_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        self.reg_table.setColumnWidth(0, 44)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.reg_table.setColumnWidth(4, 134)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.reg_table.setColumnWidth(5, 152)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.Fixed)
        self.reg_table.setColumnWidth(6, 262)
        self.reg_table.verticalHeader().setDefaultSectionSize(38)
        self.reg_table.itemChanged.connect(self._on_registry_item_changed)
        self.reg_table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.reg_table.customContextMenuRequested.connect(self._on_registry_context_menu)
        layout.addWidget(self.reg_table, 1)

        # Row 5: Lightweight pagination bar (keeps live QWidget count <= 50 rows for instant UI & theme switching)
        page_bar = QHBoxLayout()
        page_bar.setContentsMargins(2, 0, 2, 0)
        page_bar.setSpacing(6)
        self.reg_page_info_lbl = QLabel("第 1 / 1 页")
        self.reg_page_info_lbl.setProperty("role", "muted")
        self.btn_reg_page_first = QPushButton("« 首页")
        self.btn_reg_page_first.setProperty("compact", True)
        self.btn_reg_page_first.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reg_page_first.clicked.connect(lambda: self.set_registry_page(1))
        self.btn_reg_page_prev = QPushButton("‹ 上一页")
        self.btn_reg_page_prev.setProperty("compact", True)
        self.btn_reg_page_prev.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reg_page_prev.clicked.connect(lambda: self.set_registry_page(self._reg_current_page - 1))
        self.btn_reg_page_next = QPushButton("下一页 ›")
        self.btn_reg_page_next.setProperty("compact", True)
        self.btn_reg_page_next.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reg_page_next.clicked.connect(lambda: self.set_registry_page(self._reg_current_page + 1))
        self.btn_reg_page_last = QPushButton("末页 »")
        self.btn_reg_page_last.setProperty("compact", True)
        self.btn_reg_page_last.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_reg_page_last.clicked.connect(lambda: self.set_registry_page(self._reg_total_pages))

        self.reg_page_size_combo = QComboBox()
        for sz in (30, 50, 100):
            self.reg_page_size_combo.addItem(f"每页 {sz} 条", sz)
        self.reg_page_size_combo.setCurrentIndex(1)  # default 50
        self.reg_page_size_combo.setFixedWidth(124)
        self.reg_page_size_combo.currentIndexChanged.connect(self._on_reg_page_size_changed)

        page_bar.addWidget(self.reg_page_info_lbl)
        page_bar.addStretch(1)
        page_bar.addWidget(self.btn_reg_page_first)
        page_bar.addWidget(self.btn_reg_page_prev)
        page_bar.addWidget(self.btn_reg_page_next)
        page_bar.addWidget(self.btn_reg_page_last)
        page_bar.addWidget(self.reg_page_size_combo)
        layout.addLayout(page_bar)
        return page

    def _refresh_prts_meta_status_label(self) -> None:
        if not hasattr(self, "prts_meta_status_lbl"):
            return
        if self._prts_metadata is None:
            self.prts_meta_status_lbl.setText("")
            return
        info = self._prts_metadata.summary_counts()
        ops = int(info.get("operators", 0) or 0)
        voiced = int(info.get("voiced_operators", 0) or 0)
        sprites = int(info.get("sprites", 0) or 0)
        if ops > 0 or sprites > 0 or voiced > 0:
            segs = [f"{ops} 干员"]
            if voiced > 0:
                segs.append(f"{voiced} 有语音")
            segs.append(f"{sprites} 立绘索引")
            self.prts_meta_status_lbl.setText(f"PRTS 缓存：{' · '.join(segs)}  |")
            updated_at = str(info.get("updated_at") or "")
            if updated_at:
                self.prts_meta_status_lbl.setToolTip(
                    f"上次同步：{updated_at}（已缓存 VLM 判别结果：{info.get('vlm_cached', 0)} 条，不保存官方图片）"
                )
        else:
            self.prts_meta_status_lbl.setText("PRTS 缓存：未同步  |")

    def _handle_import_voiced_operators(self) -> None:
        if self._on_import_voiced_operators is None:
            return
        self.btn_import_voiced_ops.setEnabled(False)
        self.btn_import_voiced_ops.setText("⏳ 获取有语音干员中…")
        if hasattr(self, "reg_import_status_lbl"):
            self.reg_import_status_lbl.setStyleSheet("color: #6b7280; padding: 2px 4px;")
            self.reg_import_status_lbl.setText("⏳ 正在通过 PRTS API 获取有语音干员名单并匹配性别索引…")
            self.reg_import_status_lbl.setVisible(True)
        self.append_log("开始通过 PRTS API 获取有语音干员名并联动性别索引一键导入角色表…")
        started = self._on_import_voiced_operators()
        if started is False:
            self.btn_import_voiced_ops.setEnabled(True)
            self.btn_import_voiced_ops.setText("📋 获取有语音干员")

    def _on_voiced_operators_imported(self, ok: bool, msg: str) -> None:
        if hasattr(self, "btn_import_voiced_ops"):
            self.btn_import_voiced_ops.setEnabled(True)
            self.btn_import_voiced_ops.setText("📋 获取有语音干员")
        self._refresh_prts_meta_status_label()
        self.append_log(f"[有语音干员导入] {msg}")
        if hasattr(self, "reg_import_status_lbl"):
            if ok:
                self.reg_import_status_lbl.setStyleSheet("color: #16a34a; font-weight: 600; padding: 2px 4px;")
                self.reg_import_status_lbl.setText(f"✅ {msg}")
            else:
                self.reg_import_status_lbl.setStyleSheet("color: #dc2626; font-weight: 600; padding: 2px 4px;")
                self.reg_import_status_lbl.setText(f"❌ {msg}")
            self.reg_import_status_lbl.setVisible(True)
        if ok:
            self.reload_registry_table()
        else:
            dialogs.show_warning(self, "获取有语音干员失败", msg)

    def _on_reg_filter_changed(self, *_args) -> None:
        self._reg_current_page = 1
        self.reload_registry_table()

    def _on_reg_search_text_changed(self, _text: str = "") -> None:
        self._reg_current_page = 1
        if getattr(self, "_reg_total_count", 0) > 80:
            self._reg_search_timer.start()
        else:
            self.reload_registry_table()

    def set_registry_page(self, page: int) -> None:
        target = max(1, min(int(page), max(1, self._reg_total_pages)))
        if target == self._reg_current_page:
            return
        self._reg_current_page = target
        self.reload_registry_table()

    def _on_reg_page_size_changed(self) -> None:
        sz = int(self.reg_page_size_combo.currentData() or 50)
        if sz != self._reg_page_size:
            self._reg_page_size = sz
            self._reg_current_page = 1
            self.reload_registry_table()

    def _update_registry_pagination_ui(self) -> None:
        if not hasattr(self, "reg_page_info_lbl"):
            return
        total_f = max(0, int(self._reg_filtered_count))
        total_p = max(1, int(self._reg_total_pages))
        cur_p = max(1, min(int(self._reg_current_page), total_p))
        shown = self.reg_table.rowCount()
        if total_f == 0:
            self.reg_page_info_lbl.setText("第 1 / 1 页 · 暂无匹配角色")
        else:
            start_idx = (cur_p - 1) * self._reg_page_size + 1
            end_idx = min(total_f, start_idx + shown - 1)
            self.reg_page_info_lbl.setText(
                f"第 {cur_p} / {total_p} 页 · 当前显示第 {start_idx}–{end_idx} 项（筛选命中 {total_f} 项）"
            )
        self.btn_reg_page_first.setEnabled(cur_p > 1)
        self.btn_reg_page_prev.setEnabled(cur_p > 1)
        self.btn_reg_page_next.setEnabled(cur_p < total_p)
        self.btn_reg_page_last.setEnabled(cur_p < total_p)

    def _handle_sync_prts_metadata(self) -> None:
        if self._on_sync_prts_metadata is None:
            return
        self.btn_sync_prts.setEnabled(False)
        self.btn_sync_prts.setText("⏳ 同步 PRTS 元数据中…")
        self.append_log("开始从 PRTS Wiki 同步全干员性别表与 AVG 立绘索引（仅拉取轻量文本）…")
        self._on_sync_prts_metadata()

    def _on_prts_metadata_synced(self, ok: bool, msg: str) -> None:
        if hasattr(self, "btn_sync_prts"):
            self.btn_sync_prts.setEnabled(True)
            self.btn_sync_prts.setText("🌐 同步 PRTS 性别与立绘索引")
        self._refresh_prts_meta_status_label()
        self.append_log(f"[PRTS 元数据] {msg}")
        if ok:
            self.reload_registry_table()
            dialogs.show_info(self, "PRTS 元数据同步完成", msg)
        else:
            dialogs.show_warning(self, "PRTS 元数据同步失败", msg)

    def _reset_registry_filters(self) -> None:
        if hasattr(self, "_reg_search_timer"):
            self._reg_search_timer.stop()
        self.reg_search_edit.blockSignals(True)
        self.reg_gender_filter.blockSignals(True)
        self.reg_source_filter.blockSignals(True)
        self.reg_lock_filter.blockSignals(True)
        self.reg_search_edit.clear()
        self.reg_gender_filter.setCurrentIndex(0)
        self.reg_source_filter.setCurrentIndex(0)
        self.reg_lock_filter.setCurrentIndex(0)
        self.reg_search_edit.blockSignals(False)
        self.reg_gender_filter.blockSignals(False)
        self.reg_source_filter.blockSignals(False)
        self.reg_lock_filter.blockSignals(False)
        self._reg_current_page = 1
        self.reload_registry_table()

    def _update_registry_count_label(self, total_all: int | None = None) -> None:
        if not hasattr(self, "reg_count_lbl"):
            return
        shown = self.reg_table.rowCount()
        checked = sum(
            1
            for r in range(shown)
            if (it := self.reg_table.item(r, 0)) is not None and it.checkState() == Qt.CheckState.Checked
        )
        if total_all is None:
            total_all = getattr(self, "_reg_total_count", shown)
        filtered = getattr(self, "_reg_filtered_count", shown)
        if self._reg_total_pages > 1:
            self.reg_count_lbl.setText(
                f"本页 {shown} / 命中 {filtered} / 共 {total_all} 个角色 · 已勾选 {checked} 项"
            )
        else:
            self.reg_count_lbl.setText(f"显示 {shown} / 共 {total_all} 个角色 · 已勾选 {checked} 项")

    def _on_registry_item_changed(self, item: QTableWidgetItem) -> None:
        if item.column() == 0:
            self._update_registry_count_label()

    @staticmethod
    def _make_stepper_widget(
        spinbox: QSpinBox | QDoubleSpinBox,
        dec_tip: str,
        inc_tip: str,
        spin_width: int = 52,
    ) -> QWidget:
        """Build a high-contrast [ − ] [ value ] [ + ] stepper so buttons stand out clearly on dark themes."""
        spinbox.setButtonSymbols(QAbstractSpinBox.ButtonSymbols.NoButtons)
        spinbox.setAlignment(Qt.AlignmentFlag.AlignCenter)
        spinbox.setProperty("stepper_input", True)
        spinbox.setFixedWidth(spin_width)
        spinbox.setFixedHeight(24)

        w = QWidget()
        w.setStyleSheet("background-color: transparent;")
        lay = QHBoxLayout(w)
        lay.setContentsMargins(3, 2, 3, 2)
        lay.setSpacing(4)

        btn_dec = QPushButton("−")
        btn_dec.setProperty("stepper", True)
        btn_dec.setToolTip(dec_tip)
        btn_dec.setAutoRepeat(True)
        btn_dec.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_dec.clicked.connect(spinbox.stepDown)

        btn_inc = QPushButton("+")
        btn_inc.setProperty("stepper", True)
        btn_inc.setToolTip(inc_tip)
        btn_inc.setAutoRepeat(True)
        btn_inc.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn_inc.clicked.connect(spinbox.stepUp)

        lay.addWidget(btn_dec)
        lay.addWidget(spinbox)
        lay.addWidget(btn_inc)
        return w

    @staticmethod
    def _extract_voice_id_from_combo(voice_cb: QComboBox) -> str:
        cur_text = voice_cb.currentText().strip()
        cur_data = voice_cb.currentData()
        # Respect manually typed custom/blended/cloned voice text if it doesn't match the selected dropdown label
        if cur_data and (cur_text == voice_cb.itemText(voice_cb.currentIndex())):
            return str(cur_data).strip()
        for prefix in ("云端女声 · ", "云端男声 · ", "女声 · ", "男声 · "):
            cur_text = cur_text.replace(prefix, "")
        return cur_text.strip()

    def _ensure_shared_voice_combo_model(self) -> tuple[QStandardItemModel, dict[str, int]]:
        """Build & cache a single read-only QStandardItemModel shared across all table voice comboboxes."""
        proto = normalize_protocol(getattr(self.config, "tts_protocol", "prts"))
        cache_key = (proto, tuple(self._female_voices), tuple(self._male_voices))
        if self._shared_voice_model is not None and self._shared_voice_model_key == cache_key:
            return self._shared_voice_model, self._shared_voice_index_by_id

        voice_options: list[tuple[str, str]] = []
        if is_cloud_protocol(proto):
            spec = TTS_PROTOCOL_SPECS[proto]
            for vid in spec.get("female_voices", []):
                voice_options.append((f"云端女声 · {vid}", vid))
            for vid in spec.get("male_voices", []):
                voice_options.append((f"云端男声 · {vid}", vid))
        for vid in self._female_voices:
            voice_options.append((f"女声 · {vid}", vid))
        for vid in self._male_voices:
            voice_options.append((f"男声 · {vid}", vid))

        model = QStandardItemModel(self)
        index_by_id: dict[str, int] = {}
        for idx, (lbl, vid) in enumerate(voice_options):
            item = QStandardItem(lbl)
            item.setData(vid, Qt.ItemDataRole.UserRole)
            model.appendRow(item)
            index_by_id.setdefault(vid, idx)
        self._shared_voice_model = model
        self._shared_voice_model_key = cache_key
        self._shared_voice_index_by_id = index_by_id
        return model, index_by_id

    @staticmethod
    def _set_combo_voice_id(voice_cb: QComboBox, voice_id: str, index_by_id: dict[str, int]) -> None:
        cur_idx = index_by_id.get(voice_id, -1)
        if cur_idx >= 0:
            voice_cb.setCurrentIndex(cur_idx)
        else:
            voice_cb.setCurrentIndex(-1)
            voice_cb.setEditText(voice_id)
        if voice_cb.lineEdit() is not None:
            voice_cb.lineEdit().setCursorPosition(0)

    def _populate_registry_status_item(self, row: int, entry) -> None:
        g = self.classify_voice_gender(entry.base_voice_id)
        gender_tag = "♀" if g == "female" else ("♂" if g == "male" else "混")
        is_locked = entry.source == "user_locked"
        ref_tag = " · 参考音" if entry.ref_audio_path else ""
        src_lbl = QTableWidgetItem(
            f"{gender_tag} · {'🔒锁' if is_locked else entry.source}{ref_tag}"
        )
        src_lbl.setFlags(src_lbl.flags() & ~Qt.ItemFlag.ItemIsEditable)
        if entry.ref_audio_path:
            tip_lines = [f"参考音频：{entry.ref_audio_path}"]
            if entry.ref_text:
                tip_lines.append(f"参考台词：{entry.ref_text}")
            tip_lines.append("（右键该行可试听或清除参考音频）")
            src_lbl.setToolTip("\n".join(tip_lines))
        self.reg_table.setItem(row, 5, src_lbl)

    def _build_registry_action_cell(self, entry, voice_cb: QComboBox, spd_sb: QDoubleSpinBox) -> QWidget:
        is_locked = entry.source == "user_locked"
        has_ref = bool(entry.ref_audio_path)
        act_w = QWidget()
        act_lay = QHBoxLayout(act_w)
        act_lay.setContentsMargins(4, 2, 4, 2)
        act_lay.setSpacing(4)
        btn_f = QPushButton("女")
        btn_f.setProperty("row_btn", True)
        btn_f.setToolTip("一键切换为女声并锁定")
        btn_f.setFixedWidth(30)
        btn_f.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_m = QPushButton("男")
        btn_m.setProperty("row_btn", True)
        btn_m.setToolTip("一键切换为男声并锁定")
        btn_m.setFixedWidth(30)
        btn_m.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ref = QPushButton("✓ 参考音" if has_ref else "参考音")
        btn_ref.setProperty("row_btn", True)
        btn_ref.setProperty("ref_btn", True)
        btn_ref.setProperty("ref_bound", has_ref)
        btn_ref.setFixedWidth(68)
        btn_ref.setCursor(Qt.CursorShape.PointingHandCursor)
        if has_ref:
            btn_ref.setToolTip(
                f"已绑定参考音频：{Path(entry.ref_audio_path).name}\n"
                f"点击管理参考音频 / 试听 / 发起音色复刻"
            )
        else:
            btn_ref.setToolTip("绑定本地参考音频 / 认领刚下载的音频 / 从自定义源拉取 / 发起音色复刻")
        save_btn = QPushButton("锁定")
        save_btn.setProperty("row_btn", True)
        save_btn.setFixedWidth(56)
        save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        save_btn.setToolTip("保存当前音色与语速并锁定")
        btn_f.clicked.connect(
            lambda _=False, n=entry.display_name, s=entry.sprite_id, sp=spd_sb: self._quick_switch_gender(n, s, "female", sp.value())
        )
        btn_m.clicked.connect(
            lambda _=False, n=entry.display_name, s=entry.sprite_id, sp=spd_sb: self._quick_switch_gender(n, s, "male", sp.value())
        )
        btn_ref.clicked.connect(
            lambda _=False, n=entry.display_name, s=entry.sprite_id, sp=spd_sb: self._open_character_ref_audio_dialog(
                n, s, float(sp.value())
            )
        )
        save_btn.clicked.connect(
            lambda _=False, n=entry.display_name, s=entry.sprite_id, vc=voice_cb, sp=spd_sb: self._lock_voice_row(
                n, s, self._extract_voice_id_from_combo(vc), sp.value()
            )
        )
        act_lay.addWidget(btn_f)
        act_lay.addWidget(btn_m)
        act_lay.addWidget(btn_ref)
        act_lay.addWidget(save_btn)
        if is_locked:
            unlock_btn = QPushButton("解锁")
            unlock_btn.setProperty("row_btn", True)
            unlock_btn.setProperty("unlock_btn", True)
            unlock_btn.setFixedWidth(48)
            unlock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            unlock_btn.setToolTip("解除手动锁定")
            unlock_btn.clicked.connect(
                lambda _=False, n=entry.display_name, s=entry.sprite_id: self._unlock_voice_row(n, s)
            )
            act_lay.addWidget(unlock_btn)
        act_lay.addStretch(1)
        return act_w

    def _update_registry_action_cell_in_place(self, act_w: QWidget, entry) -> None:
        """Mutate existing row action cell in place without replacing QTableWidget cellWidget (prevents ghosts)."""
        is_locked = entry.source == "user_locked"
        has_ref = bool(entry.ref_audio_path)
        act_lay = act_w.layout()
        unlock_btn: QPushButton | None = None
        for btn in act_w.findChildren(QPushButton):
            if btn.property("ref_btn"):
                btn.setText("✓ 参考音" if has_ref else "参考音")
                btn.setProperty("ref_bound", has_ref)
                self._repolish(btn)
                if has_ref:
                    btn.setToolTip(
                        f"已绑定参考音频：{Path(entry.ref_audio_path).name}\n"
                        f"点击管理参考音频 / 试听 / 发起 MiniMax 音色复刻"
                    )
                else:
                    btn.setToolTip("绑定本地参考音频 / 认领刚下载的音频 / 从自定义源拉取 / MiniMax 音色复刻")
            elif btn.property("unlock_btn"):
                unlock_btn = btn

        if is_locked and unlock_btn is None and isinstance(act_lay, QHBoxLayout):
            ub = QPushButton("解锁")
            ub.setProperty("row_btn", True)
            ub.setProperty("unlock_btn", True)
            ub.setFixedWidth(48)
            ub.setCursor(Qt.CursorShape.PointingHandCursor)
            ub.setToolTip("解除手动锁定")
            ub.clicked.connect(
                lambda _=False, n=entry.display_name, s=entry.sprite_id: self._unlock_voice_row(n, s)
            )
            # Insert right before trailing stretch item
            insert_pos = max(0, act_lay.count() - 1)
            act_lay.insertWidget(insert_pos, ub)
        elif not is_locked and unlock_btn is not None:
            if act_lay is not None:
                act_lay.removeWidget(unlock_btn)
            unlock_btn.hide()
            unlock_btn.setParent(None)
            unlock_btn.deleteLater()

    def _find_registry_row_index(self, display_name: str, sprite_id: str) -> int:
        sid = (sprite_id or "").strip()
        for r, (n, s, _, _) in enumerate(self._reg_row_meta):
            if n == display_name and s == sid:
                return r
        return -1

    def _entry_matches_current_registry_filters(self, entry) -> bool:
        kw = self.reg_search_edit.text() if hasattr(self, "reg_search_edit") else ""
        gender = str(self.reg_gender_filter.currentData() or "all") if hasattr(self, "reg_gender_filter") else "all"
        source = str(self.reg_source_filter.currentData() or "all") if hasattr(self, "reg_source_filter") else "all"
        lock_state = str(self.reg_lock_filter.currentData() or "all") if hasattr(self, "reg_lock_filter") else "all"
        return bool(
            self.filter_registry_entries(
                [entry],
                keyword=kw,
                gender=gender,
                source=source,
                lock_state=lock_state,
            )
        )

    def _refresh_registry_row_in_place(self, display_name: str, sprite_id: str) -> bool:
        """Update a single visible row in place (< 5 ms) without rebuilding the whole table or jumping scroll."""
        row = self._find_registry_row_index(display_name, sprite_id)
        if row < 0:
            return False
        entry = self.registry_repo.get(display_name, sprite_id)
        if entry is None:
            return False
        if not self._entry_matches_current_registry_filters(entry):
            if self._reg_total_pages <= 1:
                self.reg_table.blockSignals(True)
                try:
                    self.reg_table.removeRow(row)
                    del self._reg_row_meta[row]
                finally:
                    self.reg_table.blockSignals(False)
                self._reg_filtered_count = max(0, self._reg_filtered_count - 1)
                self._update_registry_count_label()
                self._update_registry_pagination_ui()
                return True
            self.reload_registry_table()
            return True

        _, _, voice_cb, spd_sb = self._reg_row_meta[row]
        _, voice_index_by_id = self._ensure_shared_voice_combo_model()
        self.reg_table.blockSignals(True)
        try:
            self._set_combo_voice_id(voice_cb, entry.base_voice_id, voice_index_by_id)
            spd_sb.setValue(entry.speed_ratio)
            self._populate_registry_status_item(row, entry)
            existing_act = self.reg_table.cellWidget(row, 6)
            if existing_act is not None:
                self._update_registry_action_cell_in_place(existing_act, entry)
            else:
                self.reg_table.setCellWidget(row, 6, self._build_registry_action_cell(entry, voice_cb, spd_sb))
        finally:
            self.reg_table.blockSignals(False)
        return True

    def reload_registry_table(self) -> None:
        all_entries = self.registry_repo.list_all()
        self._reg_total_count = len(all_entries)
        filtered = self.filter_registry_entries(
            all_entries,
            keyword=self.reg_search_edit.text() if hasattr(self, "reg_search_edit") else "",
            gender=str(self.reg_gender_filter.currentData() or "all") if hasattr(self, "reg_gender_filter") else "all",
            source=str(self.reg_source_filter.currentData() or "all") if hasattr(self, "reg_source_filter") else "all",
            lock_state=str(self.reg_lock_filter.currentData() or "all") if hasattr(self, "reg_lock_filter") else "all",
        )
        self._reg_filtered_count = len(filtered)
        page_size = max(10, int(self._reg_page_size))
        self._reg_total_pages = max(1, (self._reg_filtered_count + page_size - 1) // page_size)
        self._reg_current_page = max(1, min(self._reg_current_page, self._reg_total_pages))
        start_idx = (self._reg_current_page - 1) * page_size
        entries = filtered[start_idx : start_idx + page_size]

        self.reg_table.blockSignals(True)
        self.reg_table.setUpdatesEnabled(False)
        self._reg_row_meta = []
        shared_model, voice_index_by_id = self._ensure_shared_voice_combo_model()

        try:
            # Reset to 0 first so Qt cleanly destroys previous cell widgets (avoids ghost overlays on reload)
            self.reg_table.setRowCount(0)
            self.reg_table.setRowCount(len(entries))
            for r, entry in enumerate(entries):
                chk_item = QTableWidgetItem()
                chk_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                chk_item.setCheckState(Qt.CheckState.Unchecked)
                self.reg_table.setItem(r, 0, chk_item)

                name_item = QTableWidgetItem(entry.display_name)
                name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.reg_table.setItem(r, 1, name_item)

                sid_item = QTableWidgetItem(entry.sprite_id or "(空串占位)")
                sid_item.setFlags(sid_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.reg_table.setItem(r, 2, sid_item)

                voice_cb = QComboBox()
                voice_cb.setEditable(True)
                voice_cb.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
                voice_cb.setModel(shared_model)
                if voice_cb.lineEdit() is not None:
                    voice_cb.lineEdit().setPlaceholderText("可选择或直接粘贴云端复刻 voice_id")
                self._set_combo_voice_id(voice_cb, entry.base_voice_id, voice_index_by_id)
                self.reg_table.setCellWidget(r, 3, voice_cb)

                spd_sb = QDoubleSpinBox()
                spd_sb.setRange(0.70, 1.50)
                spd_sb.setSingleStep(0.02)
                spd_sb.setDecimals(2)
                spd_sb.setValue(entry.speed_ratio)
                spd_widget = self._make_stepper_widget(
                    spd_sb,
                    dec_tip="调慢语速 (-0.02)",
                    inc_tip="调快语速 (+0.02)",
                    spin_width=54,
                )
                self.reg_table.setCellWidget(r, 4, spd_widget)

                self._populate_registry_status_item(r, entry)
                self.reg_table.setCellWidget(r, 6, self._build_registry_action_cell(entry, voice_cb, spd_sb))
                self._reg_row_meta.append((entry.display_name, entry.sprite_id, voice_cb, spd_sb))
        finally:
            self.reg_table.setUpdatesEnabled(True)
            self.reg_table.blockSignals(False)
        self._update_registry_count_label(total_all=len(all_entries))
        self._update_registry_pagination_ui()

    def select_all_registry_rows(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        self.reg_table.blockSignals(True)
        for r in range(self.reg_table.rowCount()):
            item = self.reg_table.item(r, 0)
            if item is not None:
                item.setCheckState(state)
        self.reg_table.blockSignals(False)
        self._update_registry_count_label()

    def batch_lock_selected_rows(self) -> int:
        to_lock: list[tuple[str, str, str, float]] = []
        for r, (name, sid, vc, sp) in enumerate(self._reg_row_meta):
            item = self.reg_table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                vid = self._extract_voice_id_from_combo(vc)
                if vid:
                    to_lock.append((name, sid, vid, float(sp.value())))
        if not to_lock:
            return 0
        count = self.registry_repo.batch_lock(to_lock)
        invalidated = 0
        for name, _, _, _ in to_lock:
            invalidated += self.cache_store.invalidate_speaker_lines(name)
        self.append_log(
            f"[批量锁定] 已锁定 {count} 个角色音色"
            + (f"（已失效 {invalidated} 条旧缓存音频）" if invalidated else "")
        )
        lock_f = str(self.reg_lock_filter.currentData() or "all") if hasattr(self, "reg_lock_filter") else "all"
        src_f = str(self.reg_source_filter.currentData() or "all") if hasattr(self, "reg_source_filter") else "all"
        if lock_f == "all" and src_f == "all":
            all_ok = all(self._refresh_registry_row_in_place(name, sid) for name, sid, _, _ in to_lock)
            if not all_ok:
                self.reload_registry_table()
            else:
                self.select_all_registry_rows(False)
        else:
            self.reload_registry_table()
        return count

    def batch_unlock_selected_rows(self) -> int:
        keys: list[tuple[str, str]] = []
        for r, (name, sid, _, _) in enumerate(self._reg_row_meta):
            item = self.reg_table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                keys.append((name, sid))
        if not keys:
            return 0
        count = self.registry_repo.batch_unlock(keys)
        self.append_log(f"[批量解锁] 已解除 {count} 个角色的手动锁定")
        lock_f = str(self.reg_lock_filter.currentData() or "all") if hasattr(self, "reg_lock_filter") else "all"
        src_f = str(self.reg_source_filter.currentData() or "all") if hasattr(self, "reg_source_filter") else "all"
        if lock_f == "all" and src_f == "all":
            all_ok = all(self._refresh_registry_row_in_place(name, sid) for name, sid in keys)
            if not all_ok:
                self.reload_registry_table()
            else:
                self.select_all_registry_rows(False)
        else:
            self.reload_registry_table()
        return count

    def delete_registry_rows_direct(
        self,
        keys: list[tuple[str, str]],
        also_delete_archived_ref: bool = False,
    ) -> tuple[int, int]:
        """Delete specified (display_name, sprite_id) rows from voice_registry (never deletes story .ogg cache)."""
        if not keys:
            return 0, 0
        removed_dirs = 0
        if also_delete_archived_ref:
            seen_dirs: set[Path] = set()
            ref_root = self.config.ref_audio_dir.resolve()
            for name, sid in keys:
                slug = resolve_character_archive_slug(name, sprite_id=sid, prts_metadata=self._prts_metadata)
                cand = (self.config.ref_audio_dir / slug).resolve()
                if cand.is_dir() and cand.parent == ref_root and cand not in seen_dirs:
                    seen_dirs.add(cand)
                    try:
                        shutil.rmtree(cand)
                        removed_dirs += 1
                    except OSError:
                        pass
        deleted = self.registry_repo.delete_entries(keys)
        if deleted > 0 and self._reg_total_pages <= 1:
            key_set = {(n, (s or "").strip()) for n, s in keys}
            rows_to_remove = [
                r for r, (n, s, _, _) in enumerate(self._reg_row_meta) if (n, s) in key_set
            ]
            if rows_to_remove:
                self.reg_table.blockSignals(True)
                self.reg_table.setUpdatesEnabled(False)
                try:
                    for r in reversed(rows_to_remove):
                        self.reg_table.removeRow(r)
                        del self._reg_row_meta[r]
                finally:
                    self.reg_table.setUpdatesEnabled(True)
                    self.reg_table.blockSignals(False)
                self._reg_total_count = max(0, self._reg_total_count - deleted)
                self._reg_filtered_count = max(0, self._reg_filtered_count - len(rows_to_remove))
                self._update_registry_count_label()
                self._update_registry_pagination_ui()
                return deleted, removed_dirs
        self.reload_registry_table()
        return deleted, removed_dirs

    def _delete_registry_rows_with_confirm(self, keys: list[tuple[str, str]]) -> int:
        if not keys:
            dialogs.show_info(self, "提示", "请先勾选至少一个需要删除的角色。")
            return 0
        names_preview = [n for n, _ in keys[:6]]
        preview_txt = "、".join(names_preview) + (f" 等共 {len(keys)} 条" if len(keys) > 6 else f"（共 {len(keys)} 条）")

        ref_root = self.config.ref_audio_dir.resolve()
        archive_dirs: list[Path] = []
        seen_dirs: set[Path] = set()
        for name, sid in keys:
            slug = resolve_character_archive_slug(name, sprite_id=sid, prts_metadata=self._prts_metadata)
            cand = (self.config.ref_audio_dir / slug).resolve()
            if cand.is_dir() and cand.parent == ref_root and cand not in seen_dirs:
                seen_dirs.add(cand)
                archive_dirs.append(cand)

        dlg = QDialog(self)
        dlg.setWindowTitle("确认删除角色音色记录")
        dlg.resize(500, 215 if archive_dirs else 185)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        msg_lbl = QLabel(
            f"确定要删除以下角色的音色注册记录吗？\n"
            f"• {preview_txt}\n\n"
            "说明：仅删除角色音色路由记录，绝不会删除语音树中已生成的剧情配音缓存；"
            "后续剧情中该角色再次出场时将自动重新分配音色。"
        )
        msg_lbl.setWordWrap(True)
        lay.addWidget(msg_lbl)

        chk_del_archive: QCheckBox | None = None
        if archive_dirs:
            chk_del_archive = QCheckBox(
                f"同时删除这些角色已归档的本地参考音频目录（共 {len(archive_dirs)} 个，位于 data/ref_audio/）"
            )
            chk_del_archive.setChecked(False)
            lay.addWidget(chk_del_archive)

        lay.addStretch(1)
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(dlg.reject)
        btn_del = QPushButton(f"🗑️ 确认删除 ({len(keys)})")
        btn_del.setProperty("accent", True)
        btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_del.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_del)
        lay.addLayout(btn_row)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return 0
        also_ref = bool(chk_del_archive is not None and chk_del_archive.isChecked())
        deleted, removed_dirs = self.delete_registry_rows_direct(keys, also_delete_archived_ref=also_ref)
        self.append_log(
            f"[音色路由] 已删除 {deleted} 条角色音色记录"
            + (f"（并清理 {removed_dirs} 个归档参考音频目录）" if removed_dirs > 0 else "")
            + "。"
        )
        return deleted

    def _handle_batch_delete_registry_rows(self) -> int:
        keys: list[tuple[str, str]] = []
        for r, (name, sid, _, _) in enumerate(self._reg_row_meta):
            item = self.reg_table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                keys.append((name, sid))
        return self._delete_registry_rows_with_confirm(keys)

    def _quick_switch_gender(self, name: str, sprite_id: str, gender: str, speed: float) -> None:
        import hashlib

        pool = self._female_voices if gender == "female" else self._male_voices
        if not pool:
            return
        idx = int.from_bytes(hashlib.sha256(f"{name}|{sprite_id}".encode("utf-8")).digest()[:4], "big") % len(pool)
        self._lock_voice_row(name, sprite_id, pool[idx], speed)

    def _lock_voice_row(self, name: str, sprite_id: str, voice_id: str, speed: float) -> None:
        if not voice_id:
            return
        self.registry_repo.set_user_lock(name, sprite_id, voice_id, speed_ratio=speed)
        invalidated = self.cache_store.invalidate_speaker_lines(name)
        self.append_log(
            f"[音色锁定] {name} ({sprite_id or '无立绘ID'}) -> {voice_id} x{speed:.2f}"
            + (f"（已失效 {invalidated} 条旧缓存音频，下次自动用新声线重渲染）" if invalidated else "")
        )
        if not self._refresh_registry_row_in_place(name, sprite_id):
            self.reload_registry_table()

    def _unlock_voice_row(self, name: str, sprite_id: str) -> None:
        if self.registry_repo.unlock(name, sprite_id):
            self.append_log(f"[音色解锁] {name} ({sprite_id or '无立绘ID'}) 已解除手动锁定")
            if not self._refresh_registry_row_in_place(name, sprite_id):
                self.reload_registry_table()

    def _export_registry(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "导出音色注册表", "Voice_Registry.json", "JSON (*.json)")
        if path:
            self.registry_repo.export_json(path)
            dialogs.show_info(self, "导出成功", f"已导出至：{path}")

    def _import_registry(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "导入音色注册表", "", "JSON (*.json)")
        if path:
            cnt = self.registry_repo.import_json(path)
            self.reload_registry_table()
            dialogs.show_info(self, "导入完成", f"已导入/更新 {cnt} 条记录（已锁定项保持不变）。")

    def _build_prts_voice_page_url(self, display_name: str = "", sprite_id: str = "") -> str:
        name = (display_name or "").strip()
        if not name:
            return "https://prts.wiki/w/%E5%B9%B2%E5%91%98%E4%B8%80%E8%A7%88"
        is_operator = bool(
            resolve_character_char_id(name, sprite_id=sprite_id, prts_metadata=self._prts_metadata)
            or name in OPERATOR_PRESETS
            or (
                self._prts_metadata is not None
                and (name in self._prts_metadata.operator_genders or name in self._prts_metadata.voiced_operators)
            )
        )
        if is_operator:
            return f"https://prts.wiki/w/{quote(name, safe='')}/%E8%AF%AD%E9%9F%B3%E8%AE%B0%E5%BD%95"
        return f"https://prts.wiki/w/{quote(name, safe='')}"

    def _handle_open_prts_voice_page(self) -> None:
        checked_names: list[tuple[str, str]] = []
        for r, (name, sid, _, _) in enumerate(self._reg_row_meta):
            item = self.reg_table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                checked_names.append((name, sid))
        if len(checked_names) == 1:
            n, s = checked_names[0]
            webbrowser.open(self._build_prts_voice_page_url(n, s))
            return
        cur_row = self.reg_table.currentRow()
        if 0 <= cur_row < len(self._reg_row_meta) and not checked_names:
            n, s, _, _ = self._reg_row_meta[cur_row]
            webbrowser.open(self._build_prts_voice_page_url(n, s))
            return
        webbrowser.open(self._build_prts_voice_page_url())

    def _on_registry_context_menu(self, pos: QPoint) -> None:
        idx = self.reg_table.indexAt(pos)
        if not idx.isValid():
            return
        row = idx.row()
        if not (0 <= row < len(self._reg_row_meta)):
            return
        display_name, sprite_id, _, spd_sb = self._reg_row_meta[row]
        entry = self.registry_repo.get(display_name, sprite_id)
        if entry is None:
            return
        spec = get_voice_clone_spec(self.config.tts_protocol, self.config.tts_endpoint)
        menu = QMenu(self)
        act_manage_ref = menu.addAction(f"🎙️ 管理参考音频 / {spec.provider_name} 复刻（{display_name}）…")
        act_minimax_clone = None
        act_open_prts = menu.addAction(f"🌐 打开「{display_name}」PRTS 语音页")
        menu.addSeparator()
        act_play = None
        act_clear = None
        if entry.ref_audio_path:
            ref_p = Path(entry.ref_audio_path)
            act_play = menu.addAction(f"🔊 试听参考音频 ({ref_p.name})")
            act_play.setEnabled(ref_p.is_file() and self._on_play_audio is not None)
            act_clear = menu.addAction("🧹 清除该角色参考音频绑定")
        else:
            act_hint = menu.addAction("💡 未绑定参考音频（点该行「参考音」可拖入/认领音频并自动隔离归档）")
            act_hint.setEnabled(False)
        menu.addSeparator()
        act_delete = menu.addAction(f"🗑️ 删除「{display_name}」角色记录…")
        chosen = menu.exec(self.reg_table.viewport().mapToGlobal(pos))
        if chosen is None:
            return
        if chosen == act_manage_ref:
            self._open_minimax_single_clone_dialog(display_name, sprite_id, entry, float(spd_sb.value()))
        elif act_minimax_clone is not None and chosen == act_minimax_clone:
            self._open_minimax_single_clone_dialog(display_name, sprite_id, entry, float(spd_sb.value()))
        elif chosen == act_open_prts:
            webbrowser.open(self._build_prts_voice_page_url(display_name, sprite_id))
        elif act_play is not None and chosen == act_play and self._on_play_audio is not None:
            try:
                self._on_play_audio(Path(entry.ref_audio_path), None)
            except Exception as exc:
                dialogs.show_warning(self, "试听失败", f"无法播放参考音频：\n{exc}")
        elif act_clear is not None and chosen == act_clear:
            if self.registry_repo.clear_reference_audio(display_name, sprite_id):
                self.append_log(f"[音色路由] 已清除「{display_name}」的参考音频绑定。")
                self.reload_registry_table()
        elif chosen == act_delete:
            self._delete_registry_rows_with_confirm([(display_name, sprite_id)])

    def _on_ref_audio_fetch_progress(self, msg: str) -> None:
        if msg:
            self.append_log(f"[参考音频源] {msg}")

    def _on_ref_audio_fetch_finished(self, ok: bool, msg: str, display_name: str, archived_paths: list) -> None:
        if msg:
            self.append_log(f"[参考音频源] {msg}")
        if ok:
            self.reload_registry_table()
        listener = self._ref_audio_fetch_listener
        if listener is not None:
            try:
                listener(ok, msg, display_name, archived_paths)
            except Exception:
                pass
            return
        if ok:
            dialogs.show_info(self, "参考音频拉取完成", msg)
        else:
            dialogs.show_warning(self, "参考音频拉取失败", msg)

    def _open_character_ref_audio_dialog(self, display_name: str, sprite_id: str, speed_ratio: float) -> None:
        entry = self.registry_repo.get(display_name, sprite_id)
        if entry is None:
            return
        self._open_minimax_single_clone_dialog(display_name, sprite_id, entry, speed_ratio)

    @staticmethod
    def _validate_custom_ref_source_url(raw_url: str) -> tuple[bool, str]:
        """Validate user-supplied custom remote reference audio source URL before fetching."""
        u = (raw_url or "").strip()
        if not u:
            return False, "尚未配置自定义远程参考音频源 URL。"
        if any(ch.isspace() for ch in u):
            return False, f"链接不能包含空白字符，请检查后重新填写：\n{u}"
        parsed = urlparse(u)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.netloc
            or ("." not in parsed.netloc and parsed.hostname not in ("localhost",))
        ):
            return (
                False,
                f"当前链接格式无效（需以 http:// 或 https:// 开头并包含有效主机名）：\n{u}",
            )
        return True, ""

    def _prompt_custom_ref_source_dialog(
        self,
        parent: QWidget,
        error_reason: str,
        current_url: str = "",
        retry_label: str = "💾 保存并立即拉取",
    ) -> str | None:
        """Show an explicit error notice + inline URL input box so users can fix/fill the custom source URL directly."""
        dlg = QDialog(parent)
        dlg.setWindowTitle("⚠️ 自定义远程参考音频源配置")
        dlg.resize(620, 270)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
        err_lbl = QLabel(f"⚠️ {error_reason}")
        err_lbl.setWordWrap(True)
        err_lbl.setStyleSheet(f"color: {pal['danger']}; font-weight: bold;")
        lay.addWidget(err_lbl)

        form = QFormLayout()
        form.setSpacing(8)
        url_row = QHBoxLayout()
        url_row.setSpacing(6)
        url_edit = QLineEdit((current_url or "").strip())
        url_edit.setClearButtonEnabled(True)
        url_edit.setPlaceholderText(
            "请输入地址，如 https://example.com/voices/{char_id}/sample.wav、index.json 或自备 GitHub 仓库 URL"
        )
        btn_test_inline = QPushButton("🔍 测试连接")
        btn_test_inline.setProperty("compact", True)
        btn_test_inline.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_test_inline.setEnabled(self._on_test_remote_ref_source is not None)
        url_row.addWidget(url_edit, 1)
        url_row.addWidget(btn_test_inline)
        form.addRow("自定义音频源 URL：", url_row)
        lay.addLayout(form)

        inline_err = QLabel("")
        inline_err.setWordWrap(True)
        inline_err.setStyleSheet(f"color: {pal['danger']};")
        inline_err.setVisible(False)
        lay.addWidget(inline_err)

        def _test_inline_url() -> None:
            if self._on_test_remote_ref_source is None:
                return
            cand = url_edit.text().strip()
            ok_u, err_u = self._validate_custom_ref_source_url(cand)
            if not ok_u:
                inline_err.setStyleSheet(f"color: {pal['danger']}; font-weight: bold;")
                inline_err.setText(f"❌ {err_u}")
                inline_err.setVisible(True)
                return
            btn_test_inline.setEnabled(False)
            btn_test_inline.setText("⏳ 检测中…")
            inline_err.setStyleSheet("")
            inline_err.setText("正在真校验该地址是否为有效音频源…")
            inline_err.setVisible(True)

            def _on_inline_done(ok: bool, msg: str) -> None:
                self._ref_source_test_listener = None
                btn_test_inline.setEnabled(True)
                btn_test_inline.setText("🔍 测试连接")
                color = pal["success"] if ok else pal["danger"]
                inline_err.setStyleSheet(f"color: {color}; font-weight: bold;")
                inline_err.setText(f"{'✅' if ok else '❌'} {msg}")
                inline_err.setVisible(True)

            self._ref_source_test_listener = _on_inline_done
            proxy_m = self.mirror_edit.text().strip() if hasattr(self, "mirror_edit") else self.config.story_mirror_url
            self._launch_ref_source_test_worker(cand, proxy_m)

        btn_test_inline.clicked.connect(_test_inline_url)

        hint_lbl = QLabel(
            "支持格式：① 含 {char_id}/{name} 的 HTTP 模板；② 通用 JSON 清单（.json）；③ 用户自备 GitHub 仓库地址。\n"
            "合规说明：本工具严守工具链中立红线，默认不内置任何官方原声仓库，请仅填写您合法拥有或获授权使用的源地址。"
        )
        hint_lbl.setProperty("role", "hint")
        hint_lbl.setWordWrap(True)
        lay.addWidget(hint_lbl)
        lay.addStretch(1)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(dlg.reject)
        btn_ok = QPushButton(retry_label)
        btn_ok.setProperty("primary", True)
        btn_ok.setCursor(Qt.CursorShape.PointingHandCursor)

        chosen_url = {"val": ""}

        def _confirm() -> None:
            cand = url_edit.text().strip()
            ok_u, err_u = self._validate_custom_ref_source_url(cand)
            if not ok_u:
                inline_err.setText(f"❌ {err_u}")
                inline_err.setVisible(True)
                url_edit.setFocus()
                return
            chosen_url["val"] = cand
            dlg.accept()

        btn_ok.clicked.connect(_confirm)
        url_edit.returnPressed.connect(_confirm)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)

        url_edit.setFocus()
        url_edit.selectAll()
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return None
        finally:
            self._ref_source_test_listener = None

        new_url = chosen_url["val"]
        self.config.custom_ref_audio_source_url = new_url
        self.config.save(self.config_path)
        if hasattr(self, "custom_ref_source_edit"):
            self.custom_ref_source_edit.setText(new_url)
        self.append_log(f"[参考音频源] 已保存自定义远程音频源 URL：{new_url}")
        return new_url

    def _open_claim_recent_downloads_dialog(self, parent: QWidget, display_name: str) -> list[Path]:
        """Let the user preview, drag-and-drop, and claim local audio files (e.g. `交谈1.wav`) for one character."""
        dlg = _AudioDropDialog(parent)
        dlg.setWindowTitle(f"⚡ 认领音频（支持外部拖入） · {display_name}")
        dlg.resize(760, 470)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(8)

        tip = QLabel(
            f"下方为系统「下载」目录最近保存的音频文件（解决不同干员均叫「交谈1.wav」无法区分的问题），"
            f"也支持直接把外部音频文件（.wav / .mp3 / .m4a / .ogg / .flac）拖入本窗口！\n"
            f"请先点 🔊 试听确认是「{display_name}」的声音，勾选 1~3 段后点击认领，程序会自动复制到该干员专属目录隔离保存。"
        )
        tip.setProperty("role", "secondary")
        tip.setWordWrap(True)
        lay.addWidget(tip)

        drop_banner = QLabel("📥 支持拖拽：直接从文件夹将外部音频拖入本窗口，拖入后将置顶并自动勾选，可立即 🔊 试听确认")
        drop_banner.setProperty("role", "hint")
        drop_banner.setWordWrap(True)
        lay.addWidget(drop_banner)

        top_bar = QHBoxLayout()
        chk_all_time = QCheckBox("显示更早历史音频（不限 4 小时内）")
        chk_all_time.setChecked(False)
        btn_add_ext = QPushButton("📂 选择外部音频…")
        btn_add_ext.setProperty("compact", True)
        btn_refresh_dl = QPushButton("🔄 刷新下载目录")
        btn_refresh_dl.setProperty("compact", True)
        btn_stop_aud = QPushButton("⏹ 停止试听")
        btn_stop_aud.setProperty("compact", True)
        btn_stop_aud.setEnabled(self._on_stop_audio is not None)
        btn_stop_aud.clicked.connect(lambda: self._on_stop_audio() if self._on_stop_audio else None)
        top_bar.addWidget(chk_all_time)
        top_bar.addStretch(1)
        top_bar.addWidget(btn_add_ext)
        top_bar.addWidget(btn_stop_aud)
        top_bar.addWidget(btn_refresh_dl)
        lay.addLayout(top_bar)

        tbl = QTableWidget(0, 5)
        tbl.setAlternatingRowColors(True)
        tbl.setShowGrid(False)
        tbl.setAcceptDrops(False)
        tbl.viewport().setAcceptDrops(False)
        tbl.verticalHeader().setVisible(False)
        tbl.setHorizontalHeaderLabels(["选择", "文件名", "时长", "来源 / 时间", "试听"])
        hdr = tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        tbl.setColumnWidth(0, 44)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        tbl.setColumnWidth(2, 68)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        tbl.setColumnWidth(3, 152)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        tbl.setColumnWidth(4, 68)
        lay.addWidget(tbl, 1)

        summary_lbl = QLabel("")
        summary_lbl.setProperty("role", "muted")
        lay.addWidget(summary_lbl)

        recent_items: list[tuple[RecentDownloadAudio, bool]] = []  # (record, is_dropped)
        dropped_records: list[RecentDownloadAudio] = []
        checked_paths: set[Path] = set()

        def _snapshot_checked() -> None:
            for r_i, (rec, _is_drop) in enumerate(recent_items):
                it = tbl.item(r_i, 0)
                if it is None:
                    continue
                try:
                    rp = rec.path.resolve()
                except OSError:
                    rp = rec.path
                if it.checkState() == Qt.CheckState.Checked:
                    checked_paths.add(rp)
                else:
                    checked_paths.discard(rp)

        def _update_summary() -> None:
            cnt = 0
            tot = 0.0
            for r_i, (rec, _is_drop) in enumerate(recent_items):
                it = tbl.item(r_i, 0)
                if it is not None and it.checkState() == Qt.CheckState.Checked:
                    cnt += 1
                    tot += rec.duration_s + (0.25 if cnt > 1 else 0.0)
            if not recent_items:
                summary_lbl.setText("暂无音频文件：可直接拖入外部音频，或勾选「显示更早历史音频」/ 点「📂 选择外部音频…」。")
            elif cnt == 0:
                summary_lbl.setText(f"共找到 {len(recent_items)} 个音频文件，请试听并勾选属于「{display_name}」的片段。")
            else:
                ok_hint = "✅ 满足 MiniMax ≥10s" if tot >= 10.0 else "⚠️ 不足 10s，建议再多勾或拖入 1~2 段"
                summary_lbl.setText(f"已勾选 {cnt} 段 · 预计合并时长 {tot:.1f}s（{ok_hint}）")

        def _reload_downloads() -> None:
            nonlocal recent_items
            _snapshot_checked()
            max_age = None if chk_all_time.isChecked() else 240.0
            dl_list = scan_recent_downloads(max_age_minutes=max_age, limit=30)

            combined: list[tuple[RecentDownloadAudio, bool]] = []
            seen: set[Path] = set()
            for rec in dropped_records:
                if not rec.path.is_file():
                    continue
                try:
                    rp = rec.path.resolve()
                except OSError:
                    rp = rec.path
                if rp not in seen:
                    seen.add(rp)
                    combined.append((rec, True))
            for rec in dl_list:
                try:
                    rp = rec.path.resolve()
                except OSError:
                    rp = rec.path
                if rp not in seen:
                    seen.add(rp)
                    combined.append((rec, False))

            recent_items = combined
            tbl.blockSignals(True)
            tbl.setRowCount(0)
            tbl.setRowCount(len(recent_items))
            for r_i, (rec, is_drop) in enumerate(recent_items):
                tbl.setRowHeight(r_i, 34)
                try:
                    rp = rec.path.resolve()
                except OSError:
                    rp = rec.path
                chk = QTableWidgetItem()
                chk.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsSelectable)
                chk.setCheckState(
                    Qt.CheckState.Checked if rp in checked_paths else Qt.CheckState.Unchecked
                )
                tbl.setItem(r_i, 0, chk)

                fn = QTableWidgetItem(rec.path.name)
                fn.setFlags(fn.flags() & ~Qt.ItemFlag.ItemIsEditable)
                fn.setToolTip(str(rec.path))
                tbl.setItem(r_i, 1, fn)

                dur_it = QTableWidgetItem(f"{rec.duration_s:.1f}s" if rec.duration_s > 0 else "—")
                dur_it.setFlags(dur_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                dur_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(r_i, 2, dur_it)

                ts_str = datetime.fromtimestamp(rec.mtime).strftime("%m-%d %H:%M")
                src_label = f"📥 拖入 · {ts_str}" if is_drop else f"下载 · {ts_str}"
                ts_it = QTableWidgetItem(src_label)
                ts_it.setFlags(ts_it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                ts_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tbl.setItem(r_i, 3, ts_it)

                aud_w = QWidget()
                aud_l = QHBoxLayout(aud_w)
                aud_l.setContentsMargins(4, 2, 4, 2)
                btn_aud = QPushButton("🔊")
                btn_aud.setProperty("compact", True)
                btn_aud.setFixedWidth(44)
                btn_aud.setEnabled(self._on_play_audio is not None)
                btn_aud.setToolTip(f"试听 {rec.path.name}")
                btn_aud.clicked.connect(
                    lambda _=False, p=rec.path: self._play_preview_safe(dlg, p)
                )
                aud_l.addWidget(btn_aud)
                tbl.setCellWidget(r_i, 4, aud_w)
            tbl.blockSignals(False)
            _update_summary()

        def _ingest_external_audio(paths: list[Path]) -> None:
            added = 0
            existing_drop_paths = {r.path.resolve() for r in dropped_records if r.path.is_file()}
            for p in reversed(paths):
                if not p.is_file():
                    continue
                rp = p.resolve()
                checked_paths.add(rp)
                if rp not in existing_drop_paths:
                    try:
                        st = rp.stat()
                        sz = int(st.st_size)
                        mt = float(st.st_mtime)
                    except OSError:
                        sz, mt = 0, datetime.now().timestamp()
                    dur = round(_probe_audio_duration_s(rp), 2)
                    dropped_records.insert(
                        0,
                        RecentDownloadAudio(path=rp, duration_s=dur, size_bytes=sz, mtime=mt),
                    )
                    existing_drop_paths.add(rp)
                    added += 1
            _reload_downloads()
            if added > 0:
                drop_banner.setText(f"✅ 已拖入并自动勾选 {added} 个外部音频文件，可点击 🔊 试听确认后认领归档。")

        def _on_bad_drop() -> None:
            dialogs.show_warning(
                dlg,
                "不支持的文件格式",
                "仅支持拖入 .wav / .mp3 / .m4a / .ogg / .flac 音频文件（或包含音频文件的文件夹）。",
            )

        def _pick_external_files() -> None:
            picked, _ = QFileDialog.getOpenFileNames(
                dlg,
                f"选择要认领给「{display_name}」的外部音频",
                "",
                "音频文件 (*.wav *.mp3 *.m4a *.ogg *.flac)",
            )
            if picked:
                _ingest_external_audio([Path(x) for x in picked])

        dlg.set_drop_handlers(_ingest_external_audio, _on_bad_drop)
        btn_add_ext.clicked.connect(_pick_external_files)
        tbl.itemChanged.connect(lambda _it: _update_summary())
        chk_all_time.toggled.connect(lambda _c: _reload_downloads())
        btn_refresh_dl.clicked.connect(_reload_downloads)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(dlg.reject)
        btn_claim = QPushButton(f"✅ 认领并归档至「{display_name}」")
        btn_claim.setProperty("primary", True)
        btn_claim.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_claim.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_claim)
        lay.addLayout(btn_row)

        _reload_downloads()
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return []
            picked: list[Path] = []
            for r_i, (rec, _is_drop) in enumerate(recent_items):
                it = tbl.item(r_i, 0)
                if it is not None and it.checkState() == Qt.CheckState.Checked:
                    picked.append(rec.path)
            return picked
        finally:
            if self._on_stop_audio is not None:
                try:
                    self._on_stop_audio()
                except Exception:
                    pass

    def _play_preview_safe(self, parent: QWidget, audio_path: Path) -> None:
        if self._on_play_audio is None:
            return
        try:
            self._on_play_audio(audio_path, None)
        except Exception as exc:
            dialogs.show_warning(parent, "试听失败", f"无法播放音频 {audio_path.name}：\n{exc}")

    def refresh_clone_provider_ui(self) -> None:
        """Refresh universal voice-clone button tooltip & label to reflect active TTS provider."""
        if not hasattr(self, "btn_minimax_batch_clone"):
            return
        spec = get_voice_clone_spec(self.config.tts_protocol, self.config.tts_endpoint)
        if not getattr(self, "_minimax_cloning", False):
            self.btn_minimax_batch_clone.setText("🎙️ 音色复刻所选")
        self.btn_minimax_batch_clone.setToolTip(
            f"当前复刻引擎：{spec.provider_name}\n"
            f"{spec.summary_hint}\n"
            "• 勾选 1 位角色点击可直接打开参考音频归档与复刻窗口；勾选多位可批量提交。"
        )

    def _on_minimax_clone_progress(self, done: int, total: int, msg: str) -> None:
        if hasattr(self, "btn_minimax_batch_clone"):
            self.btn_minimax_batch_clone.setText(f"⏳ 复刻中 ({done}/{total})…")
        if msg:
            self.append_log(f"[音色复刻] {msg}")

    def _on_minimax_clone_finished(self, ok_cnt: int, fail_cnt: int, summary: str) -> None:
        self._minimax_cloning = False
        if hasattr(self, "btn_minimax_batch_clone"):
            self.btn_minimax_batch_clone.setEnabled(self._on_start_minimax_clone is not None)
            self.refresh_clone_provider_ui()
        self.reload_registry_table()
        self.reload_voice_tree(preserve_state=True)
        self.append_log(f"[音色复刻完成] 成功 {ok_cnt} 个，失败 {fail_cnt} 个。")
        if fail_cnt == 0 and ok_cnt > 0:
            dialogs.show_info(self, "音色复刻完成", summary)
        else:
            dialogs.show_warning(self, "音色复刻结果", summary)

    def _ensure_voice_clone_ready(self, spec: VoiceCloneSpec | None = None) -> bool:
        if self._minimax_cloning:
            dialogs.show_info(self, "提示", "当前已有音色复刻任务正在执行，请等待完成。")
            return False
        active_spec = spec or get_voice_clone_spec(self.config.tts_protocol, self.config.tts_endpoint)
        if active_spec.mode == "unsupported":
            dialogs.show_warning(self, f"{active_spec.provider_name} 不支持在线复刻", active_spec.summary_hint)
            return False
        if active_spec.mode == "local_zero_shot":
            return True
        if active_spec.protocol == "volcengine_doubao":
            aid, tok = parse_volcengine_credentials(self.config.tts_app_id, self.config.get_api_key())
            if not aid or not tok:
                dialogs.show_warning(
                    self,
                    "未完整配置火山引擎豆包凭证",
                    "请先前往「⚙️ 引擎与环境设置」选择「火山引擎豆包」，填写 AppID 与 API Key (Access Token) 并点击「💾 保存配置」。",
                )
                return False
            return True
        if not self.config.get_api_key():
            dialogs.show_warning(
                self,
                f"未配置 {active_spec.provider_name} API Key",
                f"请先前往「⚙️ 引擎与环境设置」选择「{active_spec.provider_name}」、填写 API Key 并点击「💾 保存配置」。",
            )
            return False
        return True

    def _ensure_minimax_ready_for_clone(self) -> bool:
        return self._ensure_voice_clone_ready()

    def _open_minimax_single_clone_dialog(
        self,
        display_name: str,
        sprite_id: str,
        entry,
        speed_ratio: float,
    ) -> None:
        spec = get_voice_clone_spec(self.config.tts_protocol, self.config.tts_endpoint)
        selected_paths: list[Path] = []
        if entry.ref_audio_path and Path(entry.ref_audio_path).is_file():
            selected_paths = gather_sibling_clips_for_minimax(Path(entry.ref_audio_path))

        archive_slug = resolve_character_archive_slug(
            display_name,
            sprite_id=sprite_id,
            prts_metadata=self._prts_metadata,
        )

        dlg = _AudioDropDialog(self)
        dlg.setWindowTitle(f"🎙️ 参考音频与音色复刻（{spec.provider_name} · 支持拖入音频） · {display_name}")
        dlg.resize(710, 560)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        provider_lbl = QLabel(f"当前引擎：{spec.provider_name} · {spec.summary_hint}")
        provider_lbl.setProperty("role", "hint")
        provider_lbl.setWordWrap(True)
        lay.addWidget(provider_lbl)

        form = QFormLayout()
        form.setSpacing(8)

        files_lbl = QLabel()
        files_lbl.setWordWrap(True)
        files_lbl.setProperty("role", "secondary")

        dur_lbl = QLabel()
        dur_lbl.setWordWrap(True)

        fetch_status_lbl = QLabel("")
        fetch_status_lbl.setProperty("role", "hint")
        fetch_status_lbl.setWordWrap(True)
        fetch_status_lbl.setVisible(False)

        ref_text_edit = QLineEdit(entry.ref_text or "")
        ref_text_edit.setPlaceholderText(
            "必填：填写参考音频里实际念出的台词（自动读取同目录 .txt）"
            if spec.needs_ref_text
            else "可选：参考音频对应的台词文本（GPT-SoVITS / MiniMax / Fish 可用于提升相似度）"
        )

        def _try_autofill_sidecar_text() -> None:
            if ref_text_edit.text().strip():
                return
            for p in selected_paths:
                txt_cand = p.with_suffix(".txt")
                if txt_cand.is_file():
                    try:
                        txt_val = txt_cand.read_text(encoding="utf-8", errors="ignore").strip()
                    except OSError:
                        txt_val = ""
                    if txt_val:
                        ref_text_edit.setText(txt_val.splitlines()[0].strip())
                        return

        def _refresh_files_ui() -> float:
            _try_autofill_sidecar_text()
            total_dur = 0.0
            for idx_p, p in enumerate(selected_paths):
                d = _probe_audio_duration_s(p)
                total_dur += d + (0.25 if idx_p > 0 else 0.0)
            if selected_paths:
                names = [f"{p.name} ({_probe_audio_duration_s(p):.1f}s)" for p in selected_paths[:6]]
                if len(selected_paths) > 6:
                    names.append(f"… 等共 {len(selected_paths)} 个文件")
                files_lbl.setText(
                    f"已选素材（保存/复刻时将自动隔离归档至 data/ref_audio/{archive_slug}/）：\n"
                    + "\n".join(f"• {n}" for n in names)
                )
            else:
                files_lbl.setText(
                    f"尚未为「{display_name}」选择参考音频（可直接将外部音频拖入本窗口）。\n"
                    f"提示：也可点「⚡ 认领刚下载」试听认领 Downloads 里的交谈1.wav，或从本地选文件/自定义远程源拉取。"
                )
            pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
            min_req = spec.min_duration_s
            if total_dur >= min_req:
                dur_lbl.setStyleSheet(f"color: {pal['success']}; font-weight: bold;")
                dur_lbl.setText(
                    f"✅ 合并总时长约 {total_dur:.1f} 秒（满足 {spec.provider_name} ≥ {min_req:.0f} 秒要求）"
                )
            elif selected_paths:
                dur_lbl.setStyleSheet(f"color: {pal['danger']}; font-weight: bold;")
                dur_lbl.setText(
                    f"⚠️ 当前总时长约 {total_dur:.1f} 秒（{spec.provider_name} 建议/要求 ≥ {min_req:.0f} 秒，可再追加 1~2 段）"
                )
            else:
                dur_lbl.setStyleSheet("")
                dur_lbl.setText(
                    f"提示：{spec.provider_name} 要求参考音频总时长 ≥ {min_req:.0f} 秒且 ≤ {spec.max_duration_s:.0f} 秒。"
                )
            btn_aud.setEnabled(bool(selected_paths) and self._on_play_audio is not None)
            btn_clear_sel.setEnabled(bool(selected_paths))
            return total_dur

        def _pick_files(append: bool = False) -> None:
            picked, _ = QFileDialog.getOpenFileNames(
                dlg,
                f"选择「{display_name}」的本地干音文件（可多选自动拼接）",
                str(selected_paths[0].parent) if selected_paths else "",
                "音频文件 (*.wav *.mp3 *.m4a *.ogg *.flac)",
            )
            if not picked:
                return
            if not append:
                selected_paths.clear()
            for raw in picked:
                p = Path(raw)
                if p not in selected_paths:
                    selected_paths.append(p)
            _refresh_files_ui()

        def _claim_recent() -> None:
            claimed = self._open_claim_recent_downloads_dialog(dlg, display_name)
            if not claimed:
                return
            for p in claimed:
                if p not in selected_paths:
                    selected_paths.append(p)
            _refresh_files_ui()

        def _clear_selection() -> None:
            selected_paths.clear()
            _refresh_files_ui()

        def _on_dialog_drop(paths: list[Path]) -> None:
            for p in paths:
                if p not in selected_paths:
                    selected_paths.append(p)
            _refresh_files_ui()

        def _on_dialog_bad_drop() -> None:
            dialogs.show_warning(
                dlg,
                "不支持的文件格式",
                "仅支持拖入 .wav / .mp3 / .m4a / .ogg / .flac 音频文件（或包含音频文件的文件夹）。",
            )

        dlg.set_drop_handlers(_on_dialog_drop, _on_dialog_bad_drop)

        file_btn_row = QHBoxLayout()
        file_btn_row.setSpacing(6)
        btn_pick = QPushButton("📂 选择本地音频…")
        btn_pick.setProperty("compact", True)
        btn_pick.clicked.connect(lambda: _pick_files(False))
        btn_add_more = QPushButton("➕ 追加片段")
        btn_add_more.setProperty("compact", True)
        btn_add_more.clicked.connect(lambda: _pick_files(True))
        btn_claim_dl = QPushButton("⚡ 认领刚下载")
        btn_claim_dl.setProperty("compact", True)
        btn_claim_dl.setToolTip("查看系统「下载」目录最新保存的音频，试听确认后一键认领并隔离归档")
        btn_claim_dl.clicked.connect(_claim_recent)
        btn_aud = QPushButton("🔊 试听")
        btn_aud.setProperty("compact", True)
        btn_aud.clicked.connect(
            lambda: self._play_preview_safe(dlg, selected_paths[0]) if selected_paths else None
        )
        btn_clear_sel = QPushButton("清空")
        btn_clear_sel.setProperty("compact", True)
        btn_clear_sel.clicked.connect(_clear_selection)
        file_btn_row.addWidget(btn_pick)
        file_btn_row.addWidget(btn_add_more)
        file_btn_row.addWidget(btn_claim_dl)
        file_btn_row.addWidget(btn_aud)
        file_btn_row.addWidget(btn_clear_sel)
        file_btn_row.addStretch(1)
        form.addRow("本地音频素材：", file_btn_row)

        acq_btn_row = QHBoxLayout()
        acq_btn_row.setSpacing(6)
        btn_open_prts = QPushButton(f"🌐 打开「{display_name}」PRTS 语音页")
        btn_open_prts.setProperty("compact", True)
        btn_open_prts.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open_prts.setToolTip("浏览器打开该干员 PRTS 语音记录页手动下载 1~2 条中文干音后，点上方「⚡ 认领刚下载」即可隔离归档")
        btn_open_prts.clicked.connect(
            lambda: webbrowser.open(self._build_prts_voice_page_url(display_name, sprite_id))
        )
        btn_remote_fetch = QPushButton("⬇️ 从自定义源拉取")
        btn_remote_fetch.setProperty("compact", True)
        btn_remote_fetch.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_remote_fetch.setEnabled(self._on_fetch_remote_ref_audio is not None)
        btn_remote_fetch.setToolTip(
            "使用您在「⚙️ 引擎与环境设置」自行填写的远程参考音频源 URL（默认留空，不内置官方源）按需拉取该干员干音"
        )

        def _start_remote_fetch_with_url(target_url: str) -> None:
            if self._on_fetch_remote_ref_audio is None:
                return
            btn_remote_fetch.setEnabled(False)
            btn_remote_fetch.setText("⏳ 拉取中…")
            fetch_status_lbl.setVisible(True)
            fetch_status_lbl.setText(f"正在从自定义源按需拉取「{display_name}」的参考音频…")

            def _on_done(ok: bool, msg: str, _name: str, paths_str: list) -> None:
                self._ref_audio_fetch_listener = None
                btn_remote_fetch.setEnabled(True)
                btn_remote_fetch.setText("⬇️ 从自定义源拉取")
                fetch_status_lbl.setVisible(True)
                fetch_status_lbl.setText(msg)
                if ok and paths_str:
                    selected_paths.clear()
                    for raw_p in paths_str:
                        p = Path(raw_p)
                        if p.is_file():
                            selected_paths.append(p)
                    _refresh_files_ui()
                elif not ok:
                    retry_url = self._prompt_custom_ref_source_dialog(
                        dlg,
                        error_reason=msg,
                        current_url=target_url or self.config.custom_ref_audio_source_url,
                        retry_label="💾 保存并重试拉取",
                    )
                    if retry_url:
                        _start_remote_fetch_with_url(retry_url)

            self._ref_audio_fetch_listener = _on_done
            started = self._on_fetch_remote_ref_audio(
                display_name,
                sprite_id,
                source_url_override=target_url,
            )
            if not started:
                self._ref_audio_fetch_listener = None
                btn_remote_fetch.setEnabled(True)
                btn_remote_fetch.setText("⬇️ 从自定义源拉取")
                dialogs.show_warning(
                    dlg,
                    "无法发起拉取",
                    "当前已有参考音频拉取任务正在执行，请稍后再试。",
                )

        def _handle_remote_fetch() -> None:
            if self._on_fetch_remote_ref_audio is None:
                dialogs.show_warning(dlg, "功能未启用", "当前上下文未挂载自定义远程音频源拉取服务。")
                return
            src_url = (self.config.custom_ref_audio_source_url or "").strip()
            ok_u, err_u = self._validate_custom_ref_source_url(src_url)
            if not ok_u:
                new_url = self._prompt_custom_ref_source_dialog(
                    dlg,
                    error_reason=err_u,
                    current_url=src_url,
                    retry_label="💾 保存并立即拉取",
                )
                if not new_url:
                    return
                src_url = new_url
            _start_remote_fetch_with_url(src_url)

        btn_remote_fetch.clicked.connect(_handle_remote_fetch)
        acq_btn_row.addWidget(btn_open_prts)
        acq_btn_row.addWidget(btn_remote_fetch)
        acq_btn_row.addStretch(1)
        form.addRow("获取参考音频：", acq_btn_row)

        initial_vid = ""
        if spec.protocol == "minimax":
            initial_vid = generate_minimax_voice_id(display_name, sprite_id)
        elif spec.protocol == "volcengine_doubao":
            cur_v = (entry.base_voice_id or "").strip()
            initial_vid = cur_v if cur_v.startswith("S_") else ""
        vid_edit = QLineEdit(initial_vid)
        vid_edit.setPlaceholderText(spec.voice_id_placeholder)
        if spec.needs_custom_voice_id:
            form.addRow(f"{spec.voice_id_label}：", vid_edit)

        if spec.supports_ref_text:
            form.addRow("参考台词（必填）：" if spec.needs_ref_text else "参考台词（可选）：", ref_text_edit)

        lay.addLayout(form)
        lay.addWidget(files_lbl)
        lay.addWidget(dur_lbl)
        lay.addWidget(fetch_status_lbl)

        chk_nr = QCheckBox(f"{spec.provider_name} 复刻时开启智能降噪")
        chk_nr.setChecked(spec.protocol == "minimax")
        chk_nr.setVisible(spec.supports_noise_reduction)
        chk_vn = QCheckBox("MiniMax 复刻时开启音量归一化 (need_volume_normalization)")
        chk_vn.setChecked(True)
        chk_vn.setVisible(spec.supports_volume_normalization)
        lay.addWidget(chk_nr)
        lay.addWidget(chk_vn)

        notice_text = ""
        if spec.protocol == "minimax":
            notice_text = (
                "⚠️ MiniMax 官方规则：需账号已完成实名认证；复刻本身不扣复刻费，首次用该 voice_id 正式合成时收取一次复刻费；"
                "复刻后 7 天内未调用合成会被 MiniMax 自动删除。"
            )
        elif spec.protocol == "volcengine_doubao":
            notice_text = "⚠️ 火山引擎豆包规则：请先在火山语音控制台获取专属 speaker_id（S_ 开头），并在「设置」填写 AppID 与 Token。"
        elif spec.protocol == "qwen_dashscope":
            notice_text = "💡 阿里云百炼提示：复刻生成的 voice_id 与「设置」中的目标模型绑定，合成时请保持同一目标模型。"
        elif spec.protocol == "siliconflow":
            notice_text = "💡 硅基流动提示：参考台词必须与音频内容一致，上传后返回 speech:... URI 并自动回填锁定。"
        if notice_text:
            notice = QLabel(notice_text)
            notice.setProperty("role", "hint")
            notice.setWordWrap(True)
            lay.addWidget(notice)
        lay.addStretch(1)

        chosen_action = {"mode": "cancel", "archived": []}

        def _archive_and_bind() -> list[Path]:
            archived = archive_reference_clips(
                self.config.ref_audio_dir,
                display_name=display_name,
                source_paths=selected_paths,
                sprite_id=sprite_id,
                prts_metadata=self._prts_metadata,
            )
            if archived:
                self.registry_repo.bind_reference_audio(
                    display_name,
                    sprite_id,
                    str(archived[0]),
                    ref_text=ref_text_edit.text().strip() or (entry.ref_text if entry.ref_text else ""),
                )
                self.reload_registry_table()
            return archived

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(dlg.reject)

        btn_save_only = QPushButton("💾 仅归档并绑定音频")
        btn_save_only.setCursor(Qt.CursorShape.PointingHandCursor)

        def _confirm_save_only() -> None:
            if not selected_paths:
                dialogs.show_warning(dlg, "请选择音频", "请先选择或认领至少 1 个本地音频文件。")
                return
            archived = _archive_and_bind()
            if not archived:
                dialogs.show_warning(dlg, "归档失败", "未能归档所选音频文件，请检查文件是否存在。")
                return
            chosen_action["mode"] = "save_only"
            chosen_action["archived"] = archived
            dlg.accept()

        btn_save_only.clicked.connect(_confirm_save_only)

        if spec.mode == "local_zero_shot":
            ok_label = "💾 归档并锁定（GPT-SoVITS 直用）"
        elif spec.mode == "cloud_clone":
            ok_label = f"🎙️ 归档并开始 {spec.provider_name} 复刻"
        else:
            ok_label = f"🎙️ 当前引擎 ({spec.provider_name}) 不支持在线复刻"
        btn_ok = QPushButton(ok_label)
        btn_ok.setProperty("primary", True)
        btn_ok.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ok.setEnabled(self._on_start_minimax_clone is not None and spec.mode != "unsupported")
        if spec.mode == "unsupported":
            btn_ok.setToolTip(spec.summary_hint)

        def _confirm_clone() -> None:
            if not self._ensure_voice_clone_ready(spec):
                return
            vid = vid_edit.text().strip()
            if spec.protocol == "minimax":
                ok_v, err_v = validate_minimax_voice_id(vid)
                if not ok_v:
                    dialogs.show_warning(dlg, "voice_id 格式不合法", err_v)
                    return
            elif spec.protocol == "volcengine_doubao" and not vid:
                dialogs.show_warning(
                    dlg,
                    "请填写豆包 speaker_id",
                    "火山引擎豆包复刻必须填写控制台分配的 speaker_id（如 S_xxxxxxxx）。",
                )
                return
            if spec.needs_ref_text and not ref_text_edit.text().strip():
                dialogs.show_warning(
                    dlg,
                    "请填写参考台词",
                    f"{spec.provider_name} 音色复刻要求提供与音频内容一致的「参考台词」，请填写后再提交。",
                )
                return
            if not selected_paths:
                dialogs.show_warning(dlg, "请选择音频", "请先选择或认领至少 1 个本地音频文件。")
                return
            tot = _refresh_files_ui()
            if tot < spec.min_duration_s:
                dialogs.show_warning(
                    dlg,
                    f"音频时长不足 {spec.min_duration_s:.0f} 秒",
                    f"当前所选音频合计仅 {tot:.1f} 秒，低于 {spec.provider_name} 要求的 {spec.min_duration_s:.0f} 秒下限。\n"
                    "请点击「➕ 追加片段」或「⚡ 认领刚下载」多选 1~2 条该角色干音合并上传。",
                )
                return
            archived = _archive_and_bind()
            if not archived:
                dialogs.show_warning(dlg, "归档失败", "未能归档所选音频文件，请检查文件是否存在。")
                return
            chosen_action["mode"] = "clone"
            chosen_action["archived"] = archived
            dlg.accept()

        btn_ok.clicked.connect(_confirm_clone)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_save_only)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)

        _refresh_files_ui()
        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
        finally:
            self._ref_audio_fetch_listener = None
            if self._on_stop_audio is not None:
                try:
                    self._on_stop_audio()
                except Exception:
                    pass

        archived_paths: list[Path] = chosen_action["archived"]
        if chosen_action["mode"] == "save_only":
            self.append_log(
                f"[参考音频归档] 已为「{display_name}」归档并绑定 {len(archived_paths)} 段音频 -> {archived_paths[0].parent}"
            )
            dialogs.show_info(
                self,
                "参考音频已归档绑定",
                f"已将 {len(archived_paths)} 段音频隔离归档至：\n{archived_paths[0].parent}\n\n"
                f"「{display_name}」已完成绑定，随时可用于本地零样本或任意云端音色复刻。",
            )
            return

        if chosen_action["mode"] == "clone":
            task = {
                "display_name": display_name,
                "sprite_id": sprite_id,
                "voice_id": vid_edit.text().strip(),
                "speed_ratio": speed_ratio,
                "audio_paths": [str(p) for p in archived_paths],
                "prompt_audio_path": str(archived_paths[0]) if archived_paths else "",
                "prompt_text": ref_text_edit.text().strip() or (entry.ref_text if entry.ref_text else ""),
            }
            self._launch_minimax_clone_tasks(
                [task],
                need_noise_reduction=chk_nr.isChecked(),
                need_volume_normalization=chk_vn.isChecked(),
            )

    def _handle_minimax_batch_clone_clicked(self) -> None:
        if self._on_start_minimax_clone is None:
            return

        spec = get_voice_clone_spec(self.config.tts_protocol, self.config.tts_endpoint)
        checked_rows: list[tuple[str, str, float]] = []
        for r, (name, sid, _, sp) in enumerate(self._reg_row_meta):
            item = self.reg_table.item(r, 0)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                checked_rows.append((name, sid, float(sp.value())))

        if not checked_rows:
            dialogs.show_info(
                self,
                "提示",
                f"当前复刻引擎：{spec.provider_name}\n\n"
                "请先勾选需要复刻的角色：\n"
                "• 只勾 1 位角色点击本按钮，可直接打开该角色的选文件 / 认领刚下载 / 复刻窗口；\n"
                "• 勾选多位角色时，请先通过「📂 批量扫描语音目录」或每行「参考音」按钮绑定参考音频。",
            )
            return

        if len(checked_rows) == 1:
            name, sid, spd = checked_rows[0]
            entry = self.registry_repo.get(name, sid)
            if entry is not None:
                self._open_minimax_single_clone_dialog(name, sid, entry, spd)
                return

        if not self._ensure_voice_clone_ready(spec):
            return

        preview_rows: list[tuple[str, str, str, str, dict | None]] = []
        seen_names: set[str] = set()
        ready_tasks: list[dict] = []
        for idx_c, (name, sid, spd) in enumerate(checked_rows):
            if name in seen_names:
                continue
            seen_names.add(name)
            entry = self.registry_repo.get(name, sid)
            if entry is None or not entry.ref_audio_path or not Path(entry.ref_audio_path).is_file():
                preview_rows.append((name, "—", "未绑定有效参考音频", "⚠️ 跳过（无音频）", None))
                continue
            clips = gather_sibling_clips_for_minimax(Path(entry.ref_audio_path))
            tot_dur = sum(_probe_audio_duration_s(p) for p in clips) + max(0, len(clips) - 1) * 0.25
            clip_desc = f"{len(clips)} 段 · 约 {tot_dur:.1f}s ({clips[0].name})"
            if tot_dur < spec.min_duration_s:
                preview_rows.append((name, "—", clip_desc, f"⚠️ 跳过（不足 {spec.min_duration_s:.0f}s）", None))
                continue
            ref_txt = (entry.ref_text or "").strip()
            if not ref_txt and clips:
                sidecar = clips[0].with_suffix(".txt")
                if sidecar.is_file():
                    try:
                        ref_txt = sidecar.read_text(encoding="utf-8", errors="ignore").strip().splitlines()[0].strip()
                    except Exception:
                        ref_txt = ""
            if spec.needs_ref_text and not ref_txt:
                preview_rows.append((name, "—", clip_desc, "⚠️ 跳过（缺参考台词）", None))
                continue

            vid = ""
            vid_show = "云端自动生成"
            if spec.protocol == "minimax":
                vid = generate_minimax_voice_id(name, f"{sid}_{idx_c}")
                vid_show = vid
            elif spec.protocol == "volcengine_doubao":
                cur_v = (entry.base_voice_id or "").strip()
                if not cur_v.startswith("S_"):
                    preview_rows.append((name, "—", clip_desc, "⚠️ 需单选填 S_ ID", None))
                    continue
                vid = cur_v
                vid_show = cur_v
            elif spec.mode == "local_zero_shot":
                vid = entry.base_voice_id
                vid_show = "本地零样本直绑"

            task = {
                "display_name": name,
                "sprite_id": sid,
                "voice_id": vid,
                "speed_ratio": spd,
                "audio_paths": [str(p) for p in clips],
                "prompt_audio_path": entry.ref_audio_path,
                "prompt_text": ref_txt,
            }
            ready_tasks.append(task)
            preview_rows.append((name, vid_show, clip_desc, "✅ 可提交", task))

        if not ready_tasks:
            help_dlg = QDialog(self)
            help_dlg.setWindowTitle(f"尚无满足 {spec.provider_name} 复刻条件的角色")
            help_dlg.resize(540, 235)
            h_lay = QVBoxLayout(help_dlg)
            h_lay.setContentsMargins(16, 14, 16, 14)
            h_lay.setSpacing(10)
            extra_hint = ""
            if spec.protocol == "volcengine_doubao":
                extra_hint = "\n• 火山引擎豆包需为每个角色填写控制台分配的 S_... speaker_id，请单选 1 位角色点「参考音」填入。"
            elif spec.needs_ref_text:
                extra_hint = f"\n• {spec.provider_name} 要求绑定音频附带「参考台词」（同目录 .txt 或单角色弹窗中填写）。"
            h_lbl = QLabel(
                f"已勾选 {len(seen_names)} 个角色，但目前均未满足 {spec.provider_name} 复刻条件（需有效本地参考音频且 ≥ {spec.min_duration_s:.0f}s）。\n\n"
                "您可以：\n"
                "• 点下方「📂 批量扫描语音目录」从本地社区语音包自动识别并绑定；\n"
                "• 只勾选 1 位角色（或直接点该行「参考音」按钮）打开弹窗拖入/认领音频并复刻。"
                + extra_hint
            )
            h_lbl.setWordWrap(True)
            h_lay.addWidget(h_lbl)
            h_lay.addStretch(1)
            act_choice = {"go": ""}
            h_btns = QHBoxLayout()
            h_btns.addStretch(1)
            b_scan = QPushButton("📂 批量扫描语音目录")
            b_scan.setProperty("primary", True)
            b_scan.clicked.connect(lambda: (act_choice.__setitem__("go", "scan"), help_dlg.accept()))
            b_prts = QPushButton("🌐 打开 PRTS 干员一览")
            b_prts.clicked.connect(lambda: webbrowser.open(self._build_prts_voice_page_url()))
            b_close = QPushButton("关闭")
            b_close.clicked.connect(help_dlg.reject)
            h_btns.addWidget(b_prts)
            h_btns.addWidget(b_scan)
            h_btns.addWidget(b_close)
            h_lay.addLayout(h_btns)
            if help_dlg.exec() == QDialog.DialogCode.Accepted and act_choice["go"] == "scan":
                self._batch_pair_samples()
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(f"🎙️ {spec.provider_name} 批量音色复刻确认 ({len(ready_tasks)} 位)")
        dlg.resize(820, 500)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        warn_lbl = QLabel(
            f"即将向「{spec.provider_name}」提交 {len(ready_tasks)} 个角色的音色复刻。\n{spec.summary_hint}"
        )
        warn_lbl.setProperty("role", "secondary")
        warn_lbl.setWordWrap(True)
        lay.addWidget(warn_lbl)

        tbl = QTableWidget(len(preview_rows), 4)
        tbl.setAlternatingRowColors(True)
        tbl.setShowGrid(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.verticalHeader().setVisible(False)
        tbl.setHorizontalHeaderLabels(["角色名", "目标音色 ID", "本地素材与时长", "状态"])
        hdr = tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        tbl.setColumnWidth(0, 110)
        tbl.setColumnWidth(1, 210)
        tbl.setColumnWidth(3, 145)
        for r_i, (nm, vid, cdesc, st_txt, _) in enumerate(preview_rows):
            tbl.setRowHeight(r_i, 30)
            tbl.setItem(r_i, 0, QTableWidgetItem(nm))
            tbl.setItem(r_i, 1, QTableWidgetItem(vid))
            tbl.setItem(r_i, 2, QTableWidgetItem(cdesc))
            tbl.setItem(r_i, 3, QTableWidgetItem(st_txt))
        lay.addWidget(tbl, 1)

        opt_row = QHBoxLayout()
        chk_nr = QCheckBox("开启智能降噪")
        chk_nr.setChecked(spec.protocol == "minimax")
        chk_nr.setVisible(spec.supports_noise_reduction)
        chk_vn = QCheckBox("开启音量归一化")
        chk_vn.setChecked(True)
        chk_vn.setVisible(spec.supports_volume_normalization)
        opt_row.addWidget(chk_nr)
        opt_row.addWidget(chk_vn)
        opt_row.addStretch(1)
        if spec.supports_noise_reduction or spec.supports_volume_normalization:
            lay.addLayout(opt_row)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(dlg.reject)
        btn_ok = QPushButton(f"🎙️ 确认提交 ({len(ready_tasks)} 位)")
        btn_ok.setProperty("primary", True)
        btn_ok.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ok.clicked.connect(dlg.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)

        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        self._launch_minimax_clone_tasks(
            ready_tasks,
            need_noise_reduction=chk_nr.isChecked(),
            need_volume_normalization=chk_vn.isChecked(),
        )

    def _launch_minimax_clone_tasks(
        self,
        tasks: list[dict],
        need_noise_reduction: bool = True,
        need_volume_normalization: bool = True,
    ) -> None:
        if self._on_start_minimax_clone is None or not tasks:
            return
        self._minimax_cloning = True
        if hasattr(self, "btn_minimax_batch_clone"):
            self.btn_minimax_batch_clone.setEnabled(False)
            self.btn_minimax_batch_clone.setText(f"⏳ 复刻中 (0/{len(tasks)})…")
        started = self._on_start_minimax_clone(
            tasks,
            need_noise_reduction=need_noise_reduction,
            need_volume_normalization=need_volume_normalization,
        )
        if not started:
            self._minimax_cloning = False
            if hasattr(self, "btn_minimax_batch_clone"):
                self.btn_minimax_batch_clone.setEnabled(True)
                self.refresh_clone_provider_ui()

    def scan_and_bind_local_voice_folder(
        self,
        folder: Path | str,
        overwrite_locked: bool = False,
        only_existing: bool = False,
        remember_library: bool = False,
    ) -> tuple[LocalVoiceScanReport, int, int]:
        """Scan a local voice folder and persist matched reference audio bindings into voice_registry."""
        existing_names = [e.display_name for e in self.registry_repo.list_all()]
        assigner = VoiceAssigner(voices_dir=self.config.kokoro_dir / "voices")
        report = scan_local_voice_folder(
            folder,
            prts_metadata=self._prts_metadata,
            existing_names=existing_names,
            assigner=assigner,
        )
        bindings = [
            (m.display_name, m.fallback_voice_id, str(m.audio_path), m.ref_text)
            for m in report.matches
        ]
        bound, skipped = self.registry_repo.batch_bind_references(
            bindings,
            overwrite_locked=overwrite_locked,
            only_existing=only_existing,
        )
        if remember_library and self._on_set_local_voice_library is not None:
            self._on_set_local_voice_library(str(Path(folder)))
        if bound > 0:
            self.reload_registry_table()
        return report, bound, skipped

    def _batch_pair_samples(self) -> None:
        """Offline local voice folder batch scanner & auto-binder by charId / operator CN name (Spec §11.2)."""
        folder = QFileDialog.getExistingDirectory(
            self,
            "选择本地干员参考语音目录（支持 char_xxx 子目录、社区整合包或 干员名_01.wav/.txt）",
            self.config.local_voice_library_dir or "",
        )
        if not folder:
            return
        existing_names = {e.display_name for e in self.registry_repo.list_all()}
        assigner = VoiceAssigner(voices_dir=self.config.kokoro_dir / "voices")
        report = scan_local_voice_folder(
            folder,
            prts_metadata=self._prts_metadata,
            existing_names=existing_names,
            assigner=assigner,
        )
        if not report.matches:
            tip_sync = (
                "\n\n提示：当前尚未同步 PRTS 干员对照表，如果目录是按 char_002_amiya 等干员 ID 命名，"
                "请先点击「🌐 同步 PRTS 性别与立绘索引」后再扫描。"
                if self._prts_metadata is None or not self._prts_metadata.char_id_to_cn
                else ""
            )
            dialogs.show_info(
                self,
                "未识别到干员参考音频",
                f"已扫描 {report.scanned_audio_files} 个音频文件，未能匹配到已知干员/角色名称。\n"
                "提示：如果文件夹里全是无干员名的「交谈1.wav」，请直接点击对应干员行的「📎」按钮单独认领归档。"
                + tip_sync,
            )
            return

        # Sort currently-present characters first so user immediately sees the active story cast
        sorted_matches = sorted(
            report.matches,
            key=lambda m: (0 if m.display_name in existing_names else 1, m.display_name),
        )
        existing_hit_count = sum(1 for m in sorted_matches if m.display_name in existing_names)

        dlg = QDialog(self)
        dlg.setWindowTitle("📂 批量扫描本地语音目录 · 绑定确认")
        dlg.resize(940, 580)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        summary = QLabel(
            f"目录：{report.root_dir}\n"
            f"共扫描 {report.scanned_audio_files} 个音频，自动识别 {len(sorted_matches)} 位干员/角色"
            f"（命中当前已出场角色 {existing_hit_count} 位；自带台词 .txt {report.with_transcript_count} 位；未识别文件 {report.unmatched_files} 个）。"
        )
        summary.setProperty("role", "muted")
        summary.setWordWrap(True)
        lay.addWidget(summary)

        tbl = QTableWidget(len(sorted_matches), 6)
        tbl.setAlternatingRowColors(True)
        tbl.setShowGrid(False)
        tbl.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tbl.verticalHeader().setVisible(False)
        tbl.setHorizontalHeaderLabels(["干员 / 角色名", "识别依据", "优选参考音频", "累计时长", "试听", "出场 / MiniMax 状态"])
        hdr = tbl.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Interactive)
        tbl.setColumnWidth(0, 112)
        tbl.setColumnWidth(1, 138)
        tbl.setColumnWidth(3, 96)
        tbl.setColumnWidth(4, 62)
        tbl.setColumnWidth(5, 160)
        for r_idx, m in enumerate(sorted_matches):
            tbl.setRowHeight(r_idx, 34)
            tbl.setItem(r_idx, 0, QTableWidgetItem(m.display_name))
            tbl.setItem(r_idx, 1, QTableWidgetItem(m.match_reason))
            try:
                rel_show = str(m.audio_path.relative_to(report.root_dir))
            except ValueError:
                rel_show = m.audio_path.name
            p_item = QTableWidgetItem(rel_show)
            p_item.setToolTip(f"{m.audio_path}" + (f"\n参考台词：{m.ref_text}" if m.ref_text else ""))
            tbl.setItem(r_idx, 2, p_item)

            tot_d = m.total_duration_s if m.total_duration_s > 0 else m.duration_s
            d_txt = f"{tot_d:.1f}s ({m.candidate_count}段)" if tot_d > 0 else "—"
            d_item = QTableWidgetItem(d_txt)
            d_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            d_item.setToolTip(f"首选单段时长：{m.duration_s:.1f}s；同目录可用总时长：{tot_d:.1f}s")
            tbl.setItem(r_idx, 3, d_item)

            aud_w = QWidget()
            aud_l = QHBoxLayout(aud_w)
            aud_l.setContentsMargins(4, 2, 4, 2)
            btn_aud = QPushButton("🔊")
            btn_aud.setProperty("compact", True)
            btn_aud.setFixedWidth(40)
            btn_aud.setEnabled(self._on_play_audio is not None)
            btn_aud.setToolTip(f"试听 {m.display_name}（{m.audio_path.name}）")
            btn_aud.clicked.connect(lambda _=False, p=m.audio_path: self._play_preview_safe(dlg, p))
            aud_l.addWidget(btn_aud)
            tbl.setCellWidget(r_idx, 4, aud_w)

            in_table = m.display_name in existing_names
            mm_ok = tot_d >= 10.0
            status_txt = (
                ("⭐ 已出场" if in_table else "未出场")
                + " · "
                + ("✅ ≥10s" if mm_ok else "⚠️ <10s")
            )
            tbl.setItem(r_idx, 5, QTableWidgetItem(status_txt))
        lay.addWidget(tbl, 1)

        chk_only_existing = QCheckBox(
            f"仅绑定当前音色表已有角色（命中 {existing_hit_count} / {len(sorted_matches)} 位，避免未出场干员塞满列表）"
        )
        chk_only_existing.setChecked(bool(existing_names and existing_hit_count > 0))
        lay.addWidget(chk_only_existing)

        chk_remember_lib = QCheckBox(
            "记住此目录为「本地参考语音库目录」（后续挂机新章节出现新干员时，自动按 charId 按需认领绑定）"
        )
        chk_remember_lib.setChecked(True)
        lay.addWidget(chk_remember_lib)

        chk_overwrite = QCheckBox("同时覆盖已手动锁定（🔒）角色的旧参考音频绑定")
        chk_overwrite.setChecked(False)
        lay.addWidget(chk_overwrite)

        btn_row = QHBoxLayout()
        btn_stop_aud = QPushButton("⏹ 停止试听")
        btn_stop_aud.setProperty("compact", True)
        btn_stop_aud.setEnabled(self._on_stop_audio is not None)
        btn_stop_aud.clicked.connect(lambda: self._on_stop_audio() if self._on_stop_audio else None)
        btn_row.addWidget(btn_stop_aud)
        btn_row.addStretch(1)
        btn_cancel = QPushButton("取消")
        btn_cancel.clicked.connect(dlg.reject)
        btn_ok = QPushButton()
        btn_ok.setProperty("primary", True)
        btn_ok.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_ok.clicked.connect(dlg.accept)

        def _sync_ok_label() -> None:
            cnt = existing_hit_count if chk_only_existing.isChecked() else len(sorted_matches)
            btn_ok.setText(f"✅ 确认绑定 ({cnt} 位)")

        chk_only_existing.toggled.connect(lambda _c: _sync_ok_label())
        _sync_ok_label()

        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_ok)
        lay.addLayout(btn_row)

        try:
            if dlg.exec() != QDialog.DialogCode.Accepted:
                return
        finally:
            if self._on_stop_audio is not None:
                try:
                    self._on_stop_audio()
                except Exception:
                    pass

        if chk_remember_lib.isChecked() and self._on_set_local_voice_library is not None:
            self._on_set_local_voice_library(str(report.root_dir))

        bindings = [
            (m.display_name, m.fallback_voice_id, str(m.audio_path), m.ref_text)
            for m in sorted_matches
        ]
        bound, skipped = self.registry_repo.batch_bind_references(
            bindings,
            overwrite_locked=chk_overwrite.isChecked(),
            only_existing=chk_only_existing.isChecked(),
        )
        self.reload_registry_table()
        lib_note = (
            "\n已记住该目录为「本地参考语音库」，后续新剧情出现新干员时会自动按需认领。"
            if chk_remember_lib.isChecked()
            else ""
        )
        msg = (
            f"已成功绑定 {bound} 位角色的本地参考音频"
            + (f"（跳过 {skipped} 位未出场或已锁定角色）" if skipped > 0 else "")
            + "。"
            + lib_note
        )
        self.append_log(
            f"[本地语音批量绑定] 绑定 {bound} 位，跳过 {skipped} 位（仅已有={chk_only_existing.isChecked()}，来源：{report.root_dir}）"
        )
        dialogs.show_info(self, "批量绑定完成", msg)

    # ---------------- Tab 3: Settings & Engine ----------------

    def _build_settings_tab(self) -> QWidget:
        outer = QWidget()
        outer_lay = QVBoxLayout(outer)
        outer_lay.setContentsMargins(12, 12, 12, 12)
        outer_lay.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        layout.setContentsMargins(0, 0, 6, 0)
        layout.setSpacing(12)

        # Card 1: Detected GPU hardware banner
        hw_card = QFrame()
        hw_card.setProperty("card", True)
        hw_lay = QVBoxLayout(hw_card)
        hw_lay.setContentsMargins(16, 14, 16, 14)
        hw_lay.setSpacing(6)
        hw_title = QLabel("🖥️ 自动显卡硬件探测结果")
        hw_title.setProperty("role", "section_title")
        self.hw_summary_lbl = QLabel(self.hardware.summary)
        self.hw_summary_lbl.setWordWrap(True)
        gpu_lines = [
            f"• {g.name} | 厂商: {g.vendor.upper()} | 显存: {g.vram_total_mb} MiB"
            + (f" | 驱动: {g.driver_version}" if g.driver_version else "")
            + (f" | CUDA: {g.cuda_version}" if g.cuda_version else "")
            for g in self.hardware.gpus
        ]
        self.hw_detail_lbl = QLabel("\n".join(gpu_lines) if gpu_lines else "• 未发现独立显卡，使用纯 CPU 推理")
        self.hw_detail_lbl.setProperty("role", "muted")
        self.hw_detail_lbl.setWordWrap(True)
        hw_lay.addWidget(hw_title)
        hw_lay.addWidget(self.hw_summary_lbl)
        hw_lay.addWidget(self.hw_detail_lbl)
        layout.addWidget(hw_card)

        # Card 2: Compute Device & TTS Engine
        engine_card = QFrame()
        engine_card.setProperty("card", True)
        eng_lay = QVBoxLayout(engine_card)
        eng_lay.setContentsMargins(16, 14, 16, 14)
        eng_lay.setSpacing(10)
        eng_title = QLabel("⚙️ 算力调度与 TTS 引擎配置")
        eng_title.setProperty("role", "section_title")
        eng_lay.addWidget(eng_title)

        form_engine = QFormLayout()
        form_engine.setSpacing(10)
        form_engine.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.device_combo = QComboBox()
        self.device_combo.addItem("自动检测（有显卡自动启用 GPU，无显卡自动用 CPU）", "auto")
        self.device_combo.addItem("强制 GPU（CUDA 加速）", "cuda")
        self.device_combo.addItem("强制 CPU（零显存占用）", "cpu")
        d_idx = self.device_combo.findData(self.config.compute_device)
        self.device_combo.setCurrentIndex(max(0, d_idx))
        form_engine.addRow("计算设备模式：", self.device_combo)

        self.tier_combo = QComboBox()
        self.tier_combo.addItem("L1 极简内置（Kokoro-82M，支持自动 GPU/CPU 加速）", "L1")
        self.tier_combo.addItem("L2 本地高清（GPT-SoVITS / Index-TTS 2 / CosyVoice 3 API）", "L2")
        self.tier_combo.addItem("L3 云端商业 API（MiniMax / 阿里云 Qwen / 硅基流动 / 豆包 / Fish Audio / ElevenLabs）", "L3")
        idx = self.tier_combo.findData(self.config.tts_tier)
        self.tier_combo.setCurrentIndex(max(0, idx))
        self.tier_combo.currentIndexChanged.connect(self._on_tier_changed)
        form_engine.addRow("TTS 算力档位：", self.tier_combo)

        self.protocol_combo = QComboBox()
        for pkey, pspec in TTS_PROTOCOL_SPECS.items():
            self.protocol_combo.addItem(pspec["label"], pkey)
        p_idx = self.protocol_combo.findData(normalize_protocol(self.config.tts_protocol))
        self.protocol_combo.setCurrentIndex(max(0, p_idx))
        self.protocol_combo.currentIndexChanged.connect(self._on_protocol_changed)
        form_engine.addRow("TTS API 协议：", self.protocol_combo)

        preset_col = QVBoxLayout()
        preset_col.setContentsMargins(0, 0, 0, 0)
        preset_col.setSpacing(6)
        preset_rows = (
            (
                ("MiniMax 国内", "L3", "minimax", "https://api.minimaxi.com/v1/t2a_v2", "speech-2.8-hd"),
                ("MiniMax 国际", "L3", "minimax", "https://api.minimax.io/v1/t2a_v2", "speech-2.8-hd"),
                (
                    "阿里云百炼 Qwen",
                    "L3",
                    "qwen_dashscope",
                    "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
                    "qwen3-tts-vc",
                ),
                ("硅基流动", "L3", "siliconflow", "https://api.siliconflow.cn/v1/audio/speech", "FunAudioLLM/CosyVoice2-0.5B"),
                ("火山豆包", "L3", "volcengine_doubao", "https://openspeech.bytedance.com/api/v1/tts", "volcano_icl"),
            ),
            (
                ("Fish Audio", "L3", "fish_audio", "https://api.fish.audio/v1/tts", "s1"),
                ("ElevenLabs", "L3", "elevenlabs", "https://api.elevenlabs.io/v1/text-to-speech", "eleven_multilingual_v2"),
                ("OpenAI 兼容", "L3", "openai", "https://api.openai.com/v1/audio/speech", "tts-1"),
                ("L2 GPT-SoVITS", "L2", "gpt_sovits_v2", "http://127.0.0.1:9880", ""),
                ("恢复本地 L1", "L1", "prts", "http://127.0.0.1:18765", ""),
            ),
        )
        for row_items in preset_rows:
            p_row = QHBoxLayout()
            p_row.setSpacing(6)
            for label, tier_v, proto_v, ep_v, model_v in row_items:
                pbtn = QPushButton(label)
                pbtn.setProperty("compact", True)
                pbtn.setCursor(Qt.CursorShape.PointingHandCursor)
                pbtn.clicked.connect(
                    lambda _=False, t=tier_v, pr=proto_v, ep=ep_v, md=model_v: self._apply_tts_preset(t, pr, ep, md)
                )
                p_row.addWidget(pbtn)
            p_row.addStretch(1)
            preset_col.addLayout(p_row)
        form_engine.addRow("快捷预设填充：", preset_col)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self._populate_model_combo(normalize_protocol(self.config.tts_protocol), self.config.tts_model)
        if self.model_combo.lineEdit() is not None:
            self.model_combo.lineEdit().setPlaceholderText(
                "本地 L1 留空；云端可下拉选择或直接手填新模型/复刻模型名（如 speech-2.8-hd、qwen3-tts-flash）"
            )
        form_engine.addRow("云端模型名：", self.model_combo)

        ep_col = QVBoxLayout()
        ep_col.setContentsMargins(0, 0, 0, 0)
        ep_col.setSpacing(4)
        ep_row = QHBoxLayout()
        ep_row.setSpacing(8)
        self.endpoint_edit = QLineEdit(self.config.tts_endpoint)
        self.btn_test_conn = QPushButton("测试连接")
        self.btn_test_conn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test_conn.clicked.connect(self._handle_test_connection)
        ep_row.addWidget(self.endpoint_edit, 1)
        ep_row.addWidget(self.btn_test_conn)
        ep_col.addLayout(ep_row)

        self.conn_result_lbl = QLabel("")
        self.conn_result_lbl.setProperty("role", "secondary")
        self.conn_result_lbl.setWordWrap(True)
        self.conn_result_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.conn_result_lbl.setVisible(False)
        ep_col.addWidget(self.conn_result_lbl)
        form_engine.addRow("TTS API 地址：", ep_col)

        key_row = QHBoxLayout()
        key_row.setSpacing(8)
        self.api_key_edit = QLineEdit()
        self.api_key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key_edit.setPlaceholderText("留空表示保持原密钥（DPAPI 加密存储，禁止明文写入）")
        existing_key = self.config.get_api_key()
        self.api_key_mask_lbl = QLabel(mask_api_key(existing_key) if existing_key else "未配置")
        self.api_key_mask_lbl.setProperty("role", "muted")
        key_row.addWidget(self.api_key_edit, 1)
        key_row.addWidget(self.api_key_mask_lbl)
        form_engine.addRow("API Key（云端）：", key_row)

        self.app_id_lbl = QLabel("AppID（火山豆包）：")
        self.app_id_edit = QLineEdit(self.config.tts_app_id)
        self.app_id_edit.setPlaceholderText("火山引擎语音控制台 AppID（与上方 Access Token 配对使用）")
        form_engine.addRow(self.app_id_lbl, self.app_id_edit)
        self._sync_provider_specific_settings_fields()

        cloud_tip = QLabel(
            "💡 通用复刻指南：① 选好上方引擎并保存后，在「音色路由」点击每行「参考音」或勾选后点「🎙️ 音色复刻所选」即可按当前引擎自动复刻并锁定 voice_id；"
            "② 已内置 MiniMax / 阿里云百炼 Qwen / 硅基流动 / 火山豆包 / Fish Audio / ElevenLabs 复刻及本地 GPT-SoVITS v2 零样本直绑，亦可直接粘贴外部 voice_id 透传。"
        )
        cloud_tip.setProperty("role", "hint")
        cloud_tip.setWordWrap(True)
        eng_lay.addLayout(form_engine)
        eng_lay.addWidget(cloud_tip)
        layout.addWidget(engine_card)

        # Card 3: Companion Preferences & Appearance
        pref_card = QFrame()
        pref_card.setProperty("card", True)
        pref_lay = QVBoxLayout(pref_card)
        pref_lay.setContentsMargins(16, 14, 16, 14)
        pref_lay.setSpacing(10)
        pref_title = QLabel("🎨 伴随体验与界面外观")
        pref_title.setProperty("role", "section_title")
        pref_lay.addWidget(pref_title)

        form_pref = QFormLayout()
        form_pref.setSpacing(10)
        form_pref.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        self.nickname_edit = QLineEdit(self.config.doctor_nickname)
        self.nickname_edit.setPlaceholderText("游戏内博士昵称（用于 {@nickname} 双向归一化）")
        form_pref.addRow("游戏内博士昵称：", self.nickname_edit)

        self.concurrency_spin = QSpinBox()
        self.concurrency_spin.setRange(1, 4)
        self.concurrency_spin.setValue(self.config.batch_concurrency)
        conc_row = QHBoxLayout()
        conc_row.setContentsMargins(0, 0, 0, 0)
        conc_row.addWidget(
            self._make_stepper_widget(
                self.concurrency_spin,
                dec_tip="减少并发数 (-1)",
                inc_tip="增加并发数 (+1)",
                spin_width=54,
            )
        )
        conc_row.addStretch(1)
        form_pref.addRow("挂机批量并发数：", conc_row)

        mirror_col = QVBoxLayout()
        mirror_col.setContentsMargins(0, 0, 0, 0)
        mirror_col.setSpacing(4)
        mirror_row = QHBoxLayout()
        mirror_row.setSpacing(6)
        self.mirror_edit = QLineEdit(self.config.story_mirror_url)
        self.mirror_edit.setPlaceholderText("留空自动使用内置国内优选多镜像（hk.gh-proxy / jsd.onmicrosoft.cn 等）")
        self.btn_test_mirror = QPushButton("🔍 测试连接")
        self.btn_test_mirror.setProperty("compact", True)
        self.btn_test_mirror.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test_mirror.setToolTip("真校验该镜像是否可正常返回 ArknightsGameData 剧情目录 JSON（不仅测 HTTP 连通性）")
        self.btn_test_mirror.setEnabled(self._on_test_story_mirror is not None)
        self.btn_test_mirror.clicked.connect(self._handle_test_story_mirror)
        mirror_row.addWidget(self.mirror_edit, 1)
        mirror_row.addWidget(self.btn_test_mirror)
        mirror_col.addLayout(mirror_row)
        self.mirror_test_lbl = QLabel("")
        self.mirror_test_lbl.setProperty("role", "secondary")
        self.mirror_test_lbl.setWordWrap(True)
        self.mirror_test_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.mirror_test_lbl.setVisible(False)
        mirror_col.addWidget(self.mirror_test_lbl)
        form_pref.addRow("自定义剧情镜像源：", mirror_col)

        lib_row = QHBoxLayout()
        lib_row.setSpacing(6)
        self.local_voice_lib_edit = QLineEdit(self.config.local_voice_library_dir)
        self.local_voice_lib_edit.setPlaceholderText("可选：记住本地社区/解包语音库根目录，新干员出场时按 charId 自动认领")
        btn_browse_lib = QPushButton("浏览…")
        btn_browse_lib.setProperty("compact", True)

        def _browse_local_lib() -> None:
            d = QFileDialog.getExistingDirectory(
                self,
                "选择本地参考语音库根目录",
                self.local_voice_lib_edit.text().strip(),
            )
            if d:
                self.local_voice_lib_edit.setText(d)

        btn_browse_lib.clicked.connect(_browse_local_lib)
        btn_clear_lib = QPushButton("清除")
        btn_clear_lib.setProperty("compact", True)
        btn_clear_lib.clicked.connect(self.local_voice_lib_edit.clear)
        lib_row.addWidget(self.local_voice_lib_edit, 1)
        lib_row.addWidget(btn_browse_lib)
        lib_row.addWidget(btn_clear_lib)
        form_pref.addRow("本地参考语音库目录：", lib_row)

        ref_src_col = QVBoxLayout()
        ref_src_col.setContentsMargins(0, 0, 0, 0)
        ref_src_col.setSpacing(4)
        ref_src_row = QHBoxLayout()
        ref_src_row.setSpacing(6)
        self.custom_ref_source_edit = QLineEdit(self.config.custom_ref_audio_source_url)
        self.custom_ref_source_edit.setPlaceholderText(
            "可选，默认留空（零内置官方源）；可填自有 HTTP 模板({char_id})、JSON 清单或自备 GitHub 仓库地址"
        )
        self.custom_ref_source_edit.setToolTip(
            "严格工具链中立：本工具不内置、不索引任何第三方语音源。\n"
            "仅填写您合法拥有或获授权使用的自定义音频库/镜像地址，合规责任由使用者自行承担。"
        )
        self.btn_test_ref_source = QPushButton("🔍 测试连接")
        self.btn_test_ref_source.setProperty("compact", True)
        self.btn_test_ref_source.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_test_ref_source.setToolTip("内存中探针测试该地址是否真实返回可解码的参考音频（不写入本地磁盘）")
        self.btn_test_ref_source.setEnabled(self._on_test_remote_ref_source is not None)
        self.btn_test_ref_source.clicked.connect(self._handle_test_ref_source)
        ref_src_row.addWidget(self.custom_ref_source_edit, 1)
        ref_src_row.addWidget(self.btn_test_ref_source)
        ref_src_col.addLayout(ref_src_row)
        self.ref_source_test_lbl = QLabel("")
        self.ref_source_test_lbl.setProperty("role", "secondary")
        self.ref_source_test_lbl.setWordWrap(True)
        self.ref_source_test_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.ref_source_test_lbl.setVisible(False)
        ref_src_col.addWidget(self.ref_source_test_lbl)
        form_pref.addRow("自定义远程音频源 URL：", ref_src_col)

        self.prts_npc_vlm_chk = QCheckBox(
            "挂机遇到未知 NPC 时，按需查 PRTS 立绘并用本地 VLM 判别男女（仅内存中识图，不保存图片）"
        )
        self.prts_npc_vlm_chk.setChecked(bool(self.config.prts_npc_vlm_enabled))
        form_pref.addRow("PRTS 立绘识图：", self.prts_npc_vlm_chk)

        self.theme_combo = QComboBox()
        for key, pal in THEMES.items():
            self.theme_combo.addItem(pal["label"], key)
        t_idx = self.theme_combo.findData(resolve_theme_name(self.config.theme))
        self.theme_combo.setCurrentIndex(max(0, t_idx))
        form_pref.addRow("UI 主题配色：", self.theme_combo)

        op_row = QHBoxLayout()
        op_row.setSpacing(10)
        self.opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.opacity_slider.setRange(20, 100)
        self.opacity_slider.setValue(int(round(self.config.overlay_opacity * 100)))
        self.opacity_lbl = QLabel(f"{self.opacity_slider.value()}%")
        self.opacity_lbl.setProperty("role", "accent_text")
        self.opacity_lbl.setFixedWidth(40)
        self.opacity_slider.valueChanged.connect(lambda v: self.opacity_lbl.setText(f"{v}%"))
        op_row.addWidget(self.opacity_slider, 1)
        op_row.addWidget(self.opacity_lbl)
        form_pref.addRow("悬浮球透明度：", op_row)
        pref_lay.addLayout(form_pref)
        layout.addWidget(pref_card)

        layout.addStretch(1)
        scroll.setWidget(content)
        outer_lay.addWidget(scroll, 1)

        # Save + Unload VRAM + Environment Health check
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        btn_save = QPushButton("💾 保存配置")
        btn_save.setProperty("primary", True)
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.clicked.connect(self._handle_save_settings)
        btn_unload = QPushButton("释放后端显存 (休眠)")
        btn_unload.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_unload.clicked.connect(self._handle_unload_vram)
        btn_health = QPushButton("环境健康度检查")
        btn_health.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_health.clicked.connect(self._handle_env_health_check)
        btn_row.addWidget(btn_save)
        btn_row.addWidget(btn_unload)
        btn_row.addWidget(btn_health)
        btn_row.addStretch(1)
        outer_lay.addLayout(btn_row)
        return outer

    def _handle_unload_vram(self) -> None:
        if self._on_unload_vram is not None and self._on_unload_vram():
            self.append_log("[显存管理] 已通知 TTS 后端休眠并释放显存。")
            QTimer.singleShot(300, self.refresh_backend_health)
            dialogs.show_info(self, "显存已释放", "已将 TTS 模型移出显存，下次合成时将自动重新载入。")
        else:
            dialogs.show_warning(self, "释放失败", "未能连接至 TTS 后端。")

    def _populate_model_combo(self, protocol: str, current_model: str = "") -> None:
        proto = normalize_protocol(protocol)
        spec = TTS_PROTOCOL_SPECS[proto]
        self.model_combo.blockSignals(True)
        self.model_combo.clear()
        for m in spec.get("models", []):
            self.model_combo.addItem(m, m)
        target = (current_model or "").strip() or spec.get("default_model", "")
        if target:
            m_idx = self.model_combo.findText(target)
            if m_idx >= 0:
                self.model_combo.setCurrentIndex(m_idx)
            else:
                self.model_combo.setCurrentText(target)
        else:
            self.model_combo.setCurrentText("")
        self.model_combo.blockSignals(False)

    def _apply_tts_preset(self, tier: str, protocol: str, endpoint: str, model: str) -> None:
        t_idx = self.tier_combo.findData(tier)
        if t_idx >= 0:
            self.tier_combo.blockSignals(True)
            self.tier_combo.setCurrentIndex(t_idx)
            self.tier_combo.blockSignals(False)
        p_idx = self.protocol_combo.findData(normalize_protocol(protocol))
        if p_idx >= 0:
            self.protocol_combo.blockSignals(True)
            self.protocol_combo.setCurrentIndex(p_idx)
            self.protocol_combo.blockSignals(False)
        self.endpoint_edit.setText(endpoint)
        self._populate_model_combo(protocol, model)
        self._sync_provider_specific_settings_fields()
        self.conn_result_lbl.setText("")
        self.conn_result_lbl.setVisible(False)

    def _sync_provider_specific_settings_fields(self) -> None:
        if not hasattr(self, "app_id_edit") or not hasattr(self, "protocol_combo"):
            return
        proto = normalize_protocol(str(self.protocol_combo.currentData()))
        show_app_id = proto == "volcengine_doubao"
        self.app_id_edit.setVisible(show_app_id)
        if hasattr(self, "app_id_lbl"):
            self.app_id_lbl.setVisible(show_app_id)

    def _on_protocol_changed(self) -> None:
        proto = normalize_protocol(str(self.protocol_combo.currentData()))
        spec = TTS_PROTOCOL_SPECS[proto]
        known_defaults = {
            s["default_endpoint"] for s in TTS_PROTOCOL_SPECS.values()
        } | {
            "https://api.minimax.io/v1/t2a_v2",
            "https://api.minimaxi.chat/v1/t2a_v2",
            "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation",
            "https://api.siliconflow.com/v1/audio/speech",
            "",
        }
        if self.endpoint_edit.text().strip() in known_defaults:
            self.endpoint_edit.setText(spec["default_endpoint"])
        self._populate_model_combo(proto, spec["default_model"])
        self._sync_provider_specific_settings_fields()

    def _on_tier_changed(self) -> None:
        tier = str(self.tier_combo.currentData())
        # Mandatory L1 capability-boundary reminder (Spec §3.2)
        if tier == "L1" and not self.config.l1_warning_acknowledged:
            dialogs.show_warning(
                self,
                "L1 内置引擎能力边界提醒",
                "L1 极简内置引擎（Kokoro-82M）仅具备基础中文朗读能力，\n"
                "不支持声线克隆与情感表演，无法还原干员真实官方声线。\n"
                "如需角色声线克隆，请在设置中接入 L2 本地高清引擎或 L3 云端 API。",
            )
            self.config.l1_warning_acknowledged = True
        if tier == "L1" and hasattr(self, "protocol_combo"):
            p_idx = self.protocol_combo.findData("prts")
            if p_idx >= 0 and self.protocol_combo.currentIndex() != p_idx:
                self.protocol_combo.setCurrentIndex(p_idx)
        elif tier == "L2" and hasattr(self, "protocol_combo"):
            if normalize_protocol(str(self.protocol_combo.currentData())) not in ("gpt_sovits_v2", "prts"):
                p_idx = self.protocol_combo.findData("gpt_sovits_v2")
                if p_idx >= 0:
                    self.protocol_combo.setCurrentIndex(p_idx)
        elif tier == "L3" and hasattr(self, "protocol_combo"):
            if not is_cloud_protocol(str(self.protocol_combo.currentData())):
                p_idx = self.protocol_combo.findData("minimax")
                if p_idx >= 0:
                    self.protocol_combo.setCurrentIndex(p_idx)

    def _on_connection_test_finished(self, ok: bool, msg: str) -> None:
        self.btn_test_conn.setEnabled(True)
        pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
        color = pal["success"] if ok else pal["danger"]
        self.conn_result_lbl.setStyleSheet(f"color: {color}; font-weight: bold;")
        self.conn_result_lbl.setText(msg)
        self.conn_result_lbl.setVisible(True)
        self.append_log(f"[连接测试] {'成功' if ok else '失败'}: {msg}")

    def _handle_test_connection(self) -> None:
        """Non-blocking background connectivity test delivered back to UI thread via Qt Signal."""
        endpoint = self.endpoint_edit.text().strip()
        tier = str(self.tier_combo.currentData())
        protocol = normalize_protocol(str(self.protocol_combo.currentData()))
        model = self.model_combo.currentText().strip()
        key = self.api_key_edit.text().strip() or self.config.get_api_key()
        app_id = self.app_id_edit.text().strip() if hasattr(self, "app_id_edit") else self.config.tts_app_id
        self.btn_test_conn.setEnabled(False)
        self.conn_result_lbl.setStyleSheet("")
        self.conn_result_lbl.setText("测试中…")
        self.conn_result_lbl.setVisible(True)

        def _worker() -> None:
            ok = False
            msg = "连接失败：未知错误"
            client: TtsHttpClient | None = None
            try:
                client = TtsHttpClient(
                    base_url=endpoint,
                    timeout_s=15.0 if is_cloud_protocol(protocol) else 8.0,
                    api_key=key,
                    protocol=protocol,
                    model=model,
                    app_id=app_id,
                )
                ok, msg = client.test_connection(is_cloud=(tier == "L3"))
            except Exception as exc:
                ok, msg = False, f"连接失败: {exc}"
            finally:
                if client is not None:
                    try:
                        client.close()
                    except Exception:
                        pass
                try:
                    self.bus.connection_test_finished.emit(bool(ok), str(msg))
                except RuntimeError:
                    pass

        threading.Thread(target=_worker, name="tts-conn-test", daemon=True).start()

    def _on_mirror_test_finished(self, ok: bool, msg: str) -> None:
        if hasattr(self, "btn_test_mirror"):
            self.btn_test_mirror.setEnabled(self._on_test_story_mirror is not None)
            self.btn_test_mirror.setText("🔍 测试连接")
        if hasattr(self, "mirror_test_lbl"):
            pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
            color = pal["success"] if ok else pal["danger"]
            self.mirror_test_lbl.setStyleSheet(f"color: {color}; font-weight: bold;")
            self.mirror_test_lbl.setText(f"{'✅' if ok else '❌'} {msg}")
            self.mirror_test_lbl.setVisible(True)
        self.append_log(f"[剧情镜像测试] {'通过' if ok else '失败'}: {msg}")

    def _handle_test_story_mirror(self) -> None:
        if self._on_test_story_mirror is None:
            return
        mirror_url = self.mirror_edit.text().strip()
        self.btn_test_mirror.setEnabled(False)
        self.btn_test_mirror.setText("⏳ 检测中…")
        self.mirror_test_lbl.setStyleSheet("")
        self.mirror_test_lbl.setText(
            "正在校验自定义剧情镜像是否返回有效 ArknightsGameData 目录…"
            if mirror_url
            else "输入框留空，正在校验默认内置首选剧情镜像…"
        )
        self.mirror_test_lbl.setVisible(True)
        probe_fn = self._on_test_story_mirror

        def _worker() -> None:
            try:
                ok, msg = probe_fn(mirror_url)
            except Exception as exc:
                ok, msg = False, f"测试异常: {exc}"
            try:
                self.bus.mirror_test_finished.emit(bool(ok), str(msg))
            except RuntimeError:
                pass

        threading.Thread(target=_worker, name="story-mirror-test", daemon=True).start()

    def _launch_ref_source_test_worker(self, source_url: str, proxy_mirror: str = "") -> None:
        if self._on_test_remote_ref_source is None:
            return
        probe_fn = self._on_test_remote_ref_source

        def _worker() -> None:
            try:
                ok, msg = probe_fn(source_url, proxy_mirror)
            except Exception as exc:
                ok, msg = False, f"测试异常: {exc}"
            try:
                self.bus.ref_source_test_finished.emit(bool(ok), str(msg))
            except RuntimeError:
                pass

        threading.Thread(target=_worker, name="ref-source-test", daemon=True).start()

    def _on_ref_source_test_finished(self, ok: bool, msg: str) -> None:
        self.append_log(f"[远程音频源测试] {'通过' if ok else '失败'}: {msg}")
        listener = self._ref_source_test_listener
        if listener is not None:
            try:
                listener(ok, msg)
            except Exception:
                pass
            return
        if hasattr(self, "btn_test_ref_source"):
            self.btn_test_ref_source.setEnabled(self._on_test_remote_ref_source is not None)
            self.btn_test_ref_source.setText("🔍 测试连接")
        if hasattr(self, "ref_source_test_lbl"):
            pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
            color = pal["success"] if ok else pal["danger"]
            self.ref_source_test_lbl.setStyleSheet(f"color: {color}; font-weight: bold;")
            self.ref_source_test_lbl.setText(f"{'✅' if ok else '❌'} {msg}")
            self.ref_source_test_lbl.setVisible(True)

    def _handle_test_ref_source(self) -> None:
        if self._on_test_remote_ref_source is None:
            return
        src_url = self.custom_ref_source_edit.text().strip()
        ok_u, err_u = self._validate_custom_ref_source_url(src_url)
        if not ok_u:
            pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
            self.ref_source_test_lbl.setStyleSheet(f"color: {pal['danger']}; font-weight: bold;")
            self.ref_source_test_lbl.setText(f"❌ {err_u}")
            self.ref_source_test_lbl.setVisible(True)
            return
        self.btn_test_ref_source.setEnabled(False)
        self.btn_test_ref_source.setText("⏳ 检测中…")
        self.ref_source_test_lbl.setStyleSheet("")
        self.ref_source_test_lbl.setText("正在内存中探针检测该地址是否返回有效可解码音频…")
        self.ref_source_test_lbl.setVisible(True)
        proxy_m = self.mirror_edit.text().strip() if hasattr(self, "mirror_edit") else self.config.story_mirror_url
        self._launch_ref_source_test_worker(src_url, proxy_m)

    def _handle_save_settings(self) -> None:
        self.config.compute_device = str(self.device_combo.currentData())
        self.config.tts_tier = str(self.tier_combo.currentData())
        self.config.tts_protocol = normalize_protocol(str(self.protocol_combo.currentData()))
        self.config.tts_model = self.model_combo.currentText().strip()
        if hasattr(self, "app_id_edit"):
            self.config.tts_app_id = self.app_id_edit.text().strip()
        default_ep = TTS_PROTOCOL_SPECS[self.config.tts_protocol]["default_endpoint"]
        self.config.tts_endpoint = self.endpoint_edit.text().strip() or default_ep
        self.config.story_mirror_url = self.mirror_edit.text().strip()
        self.config.local_voice_library_dir = self.local_voice_lib_edit.text().strip()
        self.config.custom_ref_audio_source_url = self.custom_ref_source_edit.text().strip()
        self.config.prts_npc_vlm_enabled = bool(self.prts_npc_vlm_chk.isChecked())
        self.config.doctor_nickname = self.nickname_edit.text().strip()
        self.config.batch_concurrency = int(self.concurrency_spin.value())
        prev_theme = resolve_theme_name(getattr(self, "_active_theme_name", self.config.theme))
        self.config.theme = resolve_theme_name(str(self.theme_combo.currentData()))
        self.config.overlay_opacity = self.opacity_slider.value() / 100.0

        new_key = self.api_key_edit.text().strip()
        if new_key:
            self.config.set_api_key(new_key)
            self.api_key_edit.clear()
            self.api_key_mask_lbl.setText(mask_api_key(new_key))

        self.config.save(self.config_path)
        if self.config.theme != prev_theme:
            self.apply_theme(self.config.theme)
            self.bus.theme_changed.emit(self.config.theme)
        self.bus.opacity_changed.emit(self.config.overlay_opacity)
        self._on_config_saved(self.config)
        dialogs.show_info(self, "保存成功", "配置已保存（API Key 已使用 Windows DPAPI 加密）。")

    def _handle_env_health_check(self) -> None:
        ocr_dev = self._get_ocr_device() if self._get_ocr_device else "cpu"
        checks = [
            (f"硬件探针: {self.hardware.summary}", True),
            ("Kokoro-82M 权重", (self.config.kokoro_dir / "kokoro-v1_1-zh.pth").is_file()),
            ("Kokoro 中文音色目录", (self.config.kokoro_dir / "voices").is_dir()),
            ("PaddleOCR det 推理模型", (self.config.paddle_det_dir / "inference.json").is_file()),
            (f"PaddleOCR rec 推理模型（设备: {ocr_dev}）", (self.config.paddle_rec_dir / "inference.json").is_file()),
            ("SQLite 缓存库", self.config.db_path.is_file()),
        ]
        ok_be, msg_be = self._on_check_backend()
        checks.append((f"TTS 后端 ({msg_be})", ok_be))
        lines = [f"{'✅' if ok else '❌'} {label}" for label, ok in checks]
        dialogs.show_info(self, "环境健康度诊断", "\n".join(lines))

    def _apply_backend_health(self, ok: bool, msg: str) -> None:
        self._checking_health = False
        self._last_backend_health = (bool(ok), str(msg))
        pal = get_theme_palette(getattr(self, "_active_theme_name", self.config.theme))
        if ok:
            color, status_txt = pal["success"], f"● TTS 后端: 在线 ({msg})"
        elif "预热" in msg:
            color, status_txt = pal["warning"], f"◐ TTS 后端: {msg}"
        else:
            color, status_txt = pal["danger"], f"○ TTS 后端: 离线 ({msg})"
        self.backend_status_lbl.setStyleSheet(f"color: {color}; font-weight: bold; font-size: 12px;")
        self.backend_status_lbl.setText(status_txt)

    def refresh_backend_health(self) -> None:
        if getattr(self, "_checking_health", False):
            return
        self._checking_health = True

        def _probe() -> None:
            try:
                ok, msg = self._on_check_backend()
            except Exception as exc:
                ok, msg = False, f"检测异常: {exc}"
            try:
                self.bus.backend_health_updated.emit(bool(ok), str(msg))
            except RuntimeError:
                pass

        threading.Thread(target=_probe, name="tts-health-probe", daemon=True).start()

    def _handle_start_backend(self) -> None:
        self.backend_status_lbl.setText("TTS 后端: 启动中…")
        ok = self._on_start_backend()
        QTimer.singleShot(1500, self.refresh_backend_health)
        if not ok:
            kdir = self.config.kokoro_dir
            model_missing = (
                not (kdir / "kokoro-v1_1-zh.pth").is_file()
                or not (kdir / "config.json").is_file()
                or not (kdir / "voices").is_dir()
            )
            if model_missing:
                dialogs.show_warning(
                    self,
                    "缺少免费本地离线配音模型 (Kokoro-82M)",
                    f"未检测到免费本地离线配音模型（Kokoro-82M，自带 100+ 中文声线）：\n{kdir}\n\n"
                    "解决方法（任选其一）：\n"
                    "1. 双击根目录「安装运行环境.bat」，按提示选 Y 顺手一键下载（国内 ModelScope 直连，约 363 MB）；\n"
                    "2. 按 README 指引手动下载开源权重放入上述目录；\n"
                    "3. 前往「引擎与环境设置」直接接入第三方云端语音 API（无需本地配音模型）。",
                )
            else:
                dialogs.show_warning(self, "启动失败", "未能启动本地 TTS 后端进程，请检查 .venv-tts 环境与诊断日志。")

    # ---------------- Tab 4: Real-Time Diagnostic Logs & Export ----------------

    def _build_diagnostics_tab(self) -> QWidget:
        tab = QWidget()
        layout = QVBoxLayout(tab)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)

        # Toolbar row 1: Source + Level + Keyword filter
        filter_strip = QFrame()
        filter_strip.setProperty("toolbar_strip", True)
        filter_row = QHBoxLayout(filter_strip)
        filter_row.setContentsMargins(10, 8, 10, 8)
        filter_row.setSpacing(8)
        self.diag_source_combo = QComboBox()
        self.diag_source_combo.addItem("主程序日志 (app.log)", "app")
        self.diag_source_combo.addItem("TTS 后端日志 (tts_backend.log)", "backend")
        self.diag_source_combo.currentIndexChanged.connect(self.reload_diagnostic_log_view)

        self.diag_level_combo = QComboBox()
        self.diag_level_combo.addItem("全部明细 (DEBUG+)", logging.DEBUG)
        self.diag_level_combo.addItem("常规事件 (INFO+)", logging.INFO)
        self.diag_level_combo.addItem("仅警告与错误 (WARN+)", logging.WARNING)
        self.diag_level_combo.setCurrentIndex(1)
        self.diag_level_combo.currentIndexChanged.connect(self.reload_diagnostic_log_view)

        self.diag_search_edit = QLineEdit()
        self.diag_search_edit.setPlaceholderText("🔍 关键字筛选（如：博士 / 悬浮字幕 / OCR / 失败 / VLM）…")
        self.diag_search_edit.setClearButtonEnabled(True)
        self.diag_search_edit.textChanged.connect(self.reload_diagnostic_log_view)

        self.diag_autoscroll_chk = QCheckBox("自动滚到底部")
        self.diag_autoscroll_chk.setChecked(True)

        lbl_src = QLabel("日志源:")
        lbl_src.setProperty("role", "muted")
        lbl_lvl = QLabel("级别:")
        lbl_lvl.setProperty("role", "muted")
        filter_row.addWidget(lbl_src)
        filter_row.addWidget(self.diag_source_combo)
        filter_row.addWidget(lbl_lvl)
        filter_row.addWidget(self.diag_level_combo)
        filter_row.addWidget(self.diag_search_edit, 1)
        filter_row.addWidget(self.diag_autoscroll_chk)
        layout.addWidget(filter_strip)

        # Toolbar row 2: One-click copy / export / open folder / refresh / clear
        action_row = QHBoxLayout()
        action_row.setSpacing(6)
        btn_copy = QPushButton("📋 一键复制诊断日志")
        btn_copy.setProperty("accent", True)
        btn_copy.setProperty("compact", True)
        btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy.setToolTip("复制环境摘要 + 最近主程序与 TTS 后端日志到剪贴板，方便直接发给开发者排查")
        btn_copy.clicked.connect(self._handle_copy_diagnostic_report)

        btn_export = QPushButton("💾 导出完整诊断报告 (.txt)")
        btn_export.setProperty("compact", True)
        btn_export.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_export.clicked.connect(self._handle_export_diagnostic_report)

        btn_open_dir = QPushButton("📂 打开日志文件夹")
        btn_open_dir.setProperty("compact", True)
        btn_open_dir.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open_dir.clicked.connect(self._handle_open_log_folder)

        btn_refresh = QPushButton("🔄 刷新")
        btn_refresh.setProperty("compact", True)
        btn_refresh.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_refresh.clicked.connect(self.reload_diagnostic_log_view)

        btn_clear = QPushButton("🧹 清空当前视图")
        btn_clear.setProperty("compact", True)
        btn_clear.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_clear.clicked.connect(lambda: self.diag_log_view.clear())

        action_row.addWidget(btn_copy)
        action_row.addWidget(btn_export)
        action_row.addWidget(btn_open_dir)
        action_row.addWidget(btn_refresh)
        action_row.addWidget(btn_clear)
        action_row.addStretch(1)
        layout.addLayout(action_row)

        log_dir_txt = str(self.log_manager.log_dir) if self.log_manager else str(self.config.data_path / "logs")
        self.diag_path_lbl = QLabel(f"落盘路径: {log_dir_txt}（自动 5MB 滚动轮转，最多保留 5 份；API Key 已自动脱敏）")
        self.diag_path_lbl.setProperty("role", "hint")
        layout.addWidget(self.diag_path_lbl)

        self.diag_log_view = QPlainTextEdit()
        self.diag_log_view.setReadOnly(True)
        self.diag_log_view.setProperty("terminal", True)
        self.diag_log_view.setMaximumBlockCount(3000)
        layout.addWidget(self.diag_log_view, 1)
        return tab

    def open_diagnostics_tab(self) -> None:
        self.tabs.setCurrentIndex(self.diag_tab_index)
        self.reload_diagnostic_log_view()
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def _build_config_summary_for_report(self) -> dict[str, object]:
        return {
            "tts_tier": self.config.tts_tier,
            "tts_endpoint": self.config.tts_endpoint,
            "compute_device": self.config.compute_device,
            "batch_concurrency": self.config.batch_concurrency,
            "doctor_nickname_set": bool(self.config.doctor_nickname),
            "api_key": mask_api_key(self.config.get_api_key()) or "<未配置>",
            "data_dir": self.config.data_dir,
        }

    def build_current_diagnostic_report(self) -> str:
        ocr_dev = self._get_ocr_device() if self._get_ocr_device else "unknown"
        backend_txt = self.backend_status_lbl.text()
        if self.log_manager is not None:
            return self.log_manager.build_diagnostic_report(
                hardware_summary=self.hardware.summary,
                backend_status=backend_txt,
                ocr_device=ocr_dev,
                config_summary=self._build_config_summary_for_report(),
            )
        return self.diag_log_view.toPlainText()

    def _on_diagnostic_log_line(self, level: int, line: str) -> None:
        if not hasattr(self, "diag_log_view"):
            return
        if self.diag_source_combo.currentData() != "app":
            return
        min_level = int(self.diag_level_combo.currentData() or logging.DEBUG)
        if level < min_level:
            return
        kw = self.diag_search_edit.text().strip().lower()
        if kw and kw not in line.lower():
            return
        self.diag_log_view.appendPlainText(line)
        if self.diag_autoscroll_chk.isChecked():
            sb = self.diag_log_view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def reload_diagnostic_log_view(self) -> None:
        if not hasattr(self, "diag_log_view"):
            return
        src = str(self.diag_source_combo.currentData() or "app")
        kw = self.diag_search_edit.text().strip().lower()
        lines: list[str] = []
        if self.log_manager is not None:
            if src == "backend":
                raw = self.log_manager.read_backend_log_tail(max_lines=600)
                lines = raw.splitlines() if raw else []
            else:
                min_level = int(self.diag_level_combo.currentData() or logging.DEBUG)
                mem_lines = self.log_manager.memory_handler.get_records(min_level=min_level)
                if mem_lines:
                    lines = mem_lines
                else:
                    raw = self.log_manager.read_app_log_tail(max_lines=600)
                    lines = raw.splitlines() if raw else []
        if kw:
            lines = [ln for ln in lines if kw in ln.lower()]
        self.diag_log_view.setPlainText("\n".join(lines))
        if self.diag_autoscroll_chk.isChecked():
            sb = self.diag_log_view.verticalScrollBar()
            sb.setValue(sb.maximum())

    def _handle_copy_diagnostic_report(self) -> None:
        report = self.build_current_diagnostic_report()
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(report)
        dialogs.show_info(
            self,
            "已复制到剪贴板",
            f"已复制完整诊断日志报告（共 {len(report.splitlines())} 行，含硬件/后端状态及最近运行记录），可直接粘贴发送排查。",
        )

    def _handle_export_diagnostic_report(self) -> None:
        default_name = f"prts_voice_diag_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
        default_dir = self.log_manager.log_dir if self.log_manager else (self.config.data_path / "logs")
        default_dir.mkdir(parents=True, exist_ok=True)
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出诊断日志报告",
            str(default_dir / default_name),
            "Text Files (*.txt)",
        )
        if not path:
            return
        report = self.build_current_diagnostic_report()
        Path(path).write_text(report, encoding="utf-8")
        dialogs.show_info(self, "导出成功", f"诊断报告已保存至：\n{path}")

    def _handle_open_log_folder(self) -> None:
        log_dir = self.log_manager.log_dir if self.log_manager else (self.config.data_path / "logs")
        log_dir.mkdir(parents=True, exist_ok=True)
        try:
            if sys.platform == "win32":
                os.startfile(str(log_dir))  # type: ignore[attr-defined]
            else:
                webbrowser.open(log_dir.as_uri())
        except Exception as exc:
            dialogs.show_warning(self, "打开失败", f"无法打开日志目录：{exc}")
