"""Editable per-line dialogue & voice cache dialog exclusively for Log/live capture stages.

Official ArknightsGameData script stages MUST NOT use this dialog (they remain strictly read-only).
"""
from __future__ import annotations

import os
from pathlib import Path
import sys
import threading
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.shared.models import CacheLineRecord, CacheStatus
from arknights_voice.shared.normalize import normalize_speaker, normalize_text
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.ui import dialogs


def _format_size_kb(size_bytes: int) -> str:
    if size_bytes >= 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{max(0.1, size_bytes / 1024.0):.1f} KB"


class _LineEditorDialog(QDialog):
    """Modal form to add or edit a single Log capture dialogue line with exact 1-based position."""

    def __init__(
        self,
        title: str,
        speaker: str = "",
        text: str = "",
        position_value: int = 1,
        position_max: int = 1,
        is_add: bool = False,
        quick_after_pos: int | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(540, 285)

        lay = QVBoxLayout(self)
        form = QFormLayout()
        form.setSpacing(8)

        self.speaker_edit = QLineEdit(speaker)
        self.speaker_edit.setPlaceholderText("留空表示旁白（例如：阿米娅、凯尔希）")
        form.addRow("说话人:", self.speaker_edit)

        self.text_edit = QPlainTextEdit(text)
        self.text_edit.setPlaceholderText("请输入台词正文…")
        self.text_edit.setFixedHeight(100)
        form.addRow("台词正文:", self.text_edit)

        pos_row = QHBoxLayout()
        pos_row.setSpacing(6)
        self.pos_spin = QSpinBox()
        max_p = max(1, int(position_max))
        self.pos_spin.setRange(1, max_p)
        self.pos_spin.setValue(max(1, min(int(position_value), max_p)))
        self.pos_spin.setFixedWidth(92)
        pos_row.addWidget(self.pos_spin)

        if is_add:
            pos_hint = QLabel(f"范围 1 ~ {max_p}（填已有序号将自动后移让位）")
        else:
            pos_hint = QLabel(f"范围 1 ~ {max_p}（仅改位置秒级移动，不重合成语音）")
        pos_hint.setProperty("role", "hint")
        pos_row.addWidget(pos_hint, 1)

        if is_add and quick_after_pos is not None and 1 <= quick_after_pos <= max_p and quick_after_pos != max_p:
            btn_after = QPushButton(f"选中行后 (#{quick_after_pos})")
            btn_after.setProperty("compact", True)
            btn_after.clicked.connect(lambda: self.pos_spin.setValue(quick_after_pos))
            pos_row.addWidget(btn_after)

        form.addRow("位置序号 (#):", pos_row)
        lay.addLayout(form)

        tip = QLabel(
            "保存后若台词或说话人有变化，会自动调用本地 TTS 按当前音色路由合成语音；若后端未启动，将先保存为待合成状态。"
        )
        tip.setWordWrap(True)
        tip.setProperty("role", "hint")
        lay.addWidget(tip)

        btns = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        ok_btn = btns.button(QDialogButtonBox.StandardButton.Ok)
        if ok_btn is not None:
            ok_btn.setText("保存")
        cancel_btn = btns.button(QDialogButtonBox.StandardButton.Cancel)
        if cancel_btn is not None:
            cancel_btn.setText("取消")
        btns.accepted.connect(self._on_accept)
        btns.rejected.connect(self.reject)
        lay.addWidget(btns)

    def _on_accept(self) -> None:
        if not self.text_edit.toPlainText().strip():
            dialogs.show_info(self, "提示", "台词正文不能为空。")
            return
        self.accept()

    @property
    def speaker_value(self) -> str:
        return self.speaker_edit.text().strip()

    @property
    def text_value(self) -> str:
        return self.text_edit.toPlainText().strip()

    @property
    def position_value(self) -> int:
        return int(self.pos_spin.value())


class LogStageLinesDialog(QDialog):
    """Interactive dialogue manager (add / edit / single & batch delete / synthesize / audition) for Log capture stages."""

    _synth_finished = Signal(int, int, str)  # (ok_cnt, fail_cnt, last_err)
    _playback_finished = Signal(int)         # monotonic audition sequence token

    def __init__(
        self,
        stage_id: str,
        cache_store: CacheStore,
        doctor_nickname: str = "",
        on_rename_stage: Callable[[str], str | None] | None = None,
        on_synthesize_line: Callable[[str], tuple[bool, str]] | None = None,
        on_changed: Callable[[], None] | None = None,
        on_play_audio: Callable[[Path, Callable[[], None] | None], None] | None = None,
        on_stop_audio: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.stage_id = stage_id
        self.cache_store = cache_store
        self.doctor_nickname = doctor_nickname
        self._on_rename_stage = on_rename_stage
        self._on_synthesize_line = on_synthesize_line
        self._on_changed = on_changed
        self._on_play_audio = on_play_audio
        self._on_stop_audio = on_stop_audio
        self._fallback_player: SingleChannelAudioPlayer | None = None
        self._play_seq: int = 0
        self._playing_uuid: str = ""
        self._play_buttons: dict[str, QPushButton] = {}
        self._audio_paths: dict[str, Path] = {}
        self._line_numbers: dict[str, int] = {}
        self._records: list[CacheLineRecord] = []
        self._stage_audio_dir: Path = cache_store.cache_root
        self._synthesizing = False
        self._reloading_table = False
        self._closed = False

        self.resize(960, 640)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        self.meta_lbl = QLabel()
        self.meta_lbl.setProperty("role", "muted")
        self.meta_lbl.setWordWrap(True)
        lay.addWidget(self.meta_lbl)

        # Toolbar strip: Add, Select All / Clear, Batch Delete, Synthesize Pending
        toolbar_frame = QFrame()
        toolbar_frame.setProperty("toolbar_strip", True)
        bar = QHBoxLayout(toolbar_frame)
        bar.setContentsMargins(10, 8, 10, 8)
        bar.setSpacing(8)
        self.btn_add = QPushButton("➕ 添加台词")
        self.btn_add.setProperty("primary", True)
        self.btn_add.setProperty("compact", True)
        self.btn_add.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add.clicked.connect(self._handle_add_clicked)

        self.btn_select_all = QPushButton("☑️ 全选")
        self.btn_select_all.setProperty("compact", True)
        self.btn_select_all.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_select_all.clicked.connect(lambda: self._set_all_checks(True))

        self.btn_unselect_all = QPushButton("☐ 取消全选")
        self.btn_unselect_all.setProperty("compact", True)
        self.btn_unselect_all.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_unselect_all.clicked.connect(lambda: self._set_all_checks(False))

        self.btn_batch_delete = QPushButton("🗑️ 批量删除选中")
        self.btn_batch_delete.setProperty("ghost_danger", True)
        self.btn_batch_delete.setProperty("compact", True)
        self.btn_batch_delete.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_batch_delete.clicked.connect(self._handle_batch_delete_clicked)

        self.btn_synth_pending = QPushButton("🔄 补合成未配音句")
        self.btn_synth_pending.setProperty("compact", True)
        self.btn_synth_pending.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_synth_pending.clicked.connect(self._handle_synth_pending_clicked)

        self.status_lbl = QLabel("")
        self.status_lbl.setProperty("role", "secondary")

        bar.addWidget(self.btn_add)
        bar.addWidget(self.btn_select_all)
        bar.addWidget(self.btn_unselect_all)
        bar.addWidget(self.btn_batch_delete)
        bar.addWidget(self.btn_synth_pending)
        bar.addWidget(self.status_lbl, 1)
        lay.addWidget(toolbar_frame)

        # Structured editable table (# column supports double-click inline reordering)
        self.table = QTableWidget(0, 6)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setHorizontalHeaderLabels(["选", "#", "语音状态", "说话人", "台词正文", "操作"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(
            QAbstractItemView.EditTrigger.DoubleClicked | QAbstractItemView.EditTrigger.EditKeyPressed
        )
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 38)
        self.table.setColumnWidth(1, 56)
        self.table.setColumnWidth(2, 170)
        self.table.setColumnWidth(3, 128)
        self.table.setColumnWidth(5, 196)
        self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)
        self.table.itemChanged.connect(self._on_table_item_changed)
        lay.addWidget(self.table, 1)

        hint = QLabel(
            "💡 提示：点击已配音句子后的「🔊」可试听语音（再点停止）；双击「#」序号列可直接输入数字调整句子位置（自动让位与补位）；双击台词或点「✏️ 改」修改内容；勾选多行可批量删除（仅 Log 捕获语音开放编辑，官方剧情严格只读）。"
        )
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        # Bottom action row
        btn_row = QHBoxLayout()
        self.btn_open_cache = QPushButton("📂 打开语音缓存目录")
        self.btn_open_cache.clicked.connect(self._open_cache_dir)
        btn_row.addWidget(self.btn_open_cache)

        if self._on_rename_stage is not None:
            self.btn_rename = QPushButton("✏️ 重命名分组")
            self.btn_rename.clicked.connect(self._handle_rename_stage)
            btn_row.addWidget(self.btn_rename)

        btn_row.addStretch(1)
        btn_close = QPushButton("关闭")
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        self._synth_finished.connect(self._on_synth_finished)
        self._playback_finished.connect(self._on_playback_finished)
        self.reload_table()

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        st = widget.style()
        if st is not None:
            st.unpolish(widget)
            st.polish(widget)
        widget.update()

    def _set_button_playing(self, line_uuid: str, playing: bool) -> None:
        btn = self._play_buttons.get(line_uuid)
        if btn is None:
            return
        try:
            btn.setText("⏹" if playing else "🔊")
            btn.setProperty("playing", playing)
            btn.setToolTip("正在试听 · 点击停止" if playing else "试听此句配音（再次点击停止）")
            self._repolish(btn)
        except RuntimeError:
            pass

    def _emit_playback_finished_safe(self, seq: int) -> None:
        try:
            self._playback_finished.emit(seq)
        except RuntimeError:
            pass

    def _on_playback_finished(self, seq: int) -> None:
        if seq != self._play_seq:
            return
        prev = self._playing_uuid
        self._playing_uuid = ""
        if prev:
            self._set_button_playing(prev, False)
        if self.status_lbl.text().startswith("🔊 正在试听"):
            self.status_lbl.setText("")

    def stop_audition(self) -> None:
        """Stop active preview playback immediately and reset active speaker icon."""
        had_playing = bool(self._playing_uuid)
        self._play_seq += 1
        prev = self._playing_uuid
        self._playing_uuid = ""
        if prev:
            self._set_button_playing(prev, False)
        if hasattr(self, "status_lbl") and self.status_lbl.text().startswith("🔊 正在试听"):
            self.status_lbl.setText("")
        if not had_playing:
            return
        try:
            if self._on_stop_audio is not None:
                self._on_stop_audio()
            elif self._fallback_player is not None:
                self._fallback_player.stop()
        except Exception:
            pass

    def toggle_audition(self, line_uuid: str) -> None:
        """Play a voiced line, or stop it if it is already playing."""
        if self._playing_uuid == line_uuid:
            self.stop_audition()
            return

        audio_path = self._audio_paths.get(line_uuid)
        if audio_path is None or not audio_path.is_file():
            self.stop_audition()
            dialogs.show_warning(self, "无法试听", "未找到该句对应的本地 .ogg 语音文件。")
            return

        if self._playing_uuid:
            self._set_button_playing(self._playing_uuid, False)
        self._play_seq += 1
        seq = self._play_seq
        self._playing_uuid = line_uuid
        self._set_button_playing(line_uuid, True)
        line_num = self._line_numbers.get(line_uuid, 0)
        self.status_lbl.setText(f"🔊 正在试听第 {line_num:03d} 句…")

        on_done = lambda s=seq: self._emit_playback_finished_safe(s)
        try:
            if self._on_play_audio is not None:
                self._on_play_audio(audio_path, on_done)
            else:
                if self._fallback_player is None:
                    self._fallback_player = SingleChannelAudioPlayer(headless=False)
                self._fallback_player.play_file(audio_path, on_finished=on_done)
        except Exception as exc:
            self._playing_uuid = ""
            self._set_button_playing(line_uuid, False)
            if self.status_lbl.text().startswith("🔊 正在试听"):
                self.status_lbl.setText("")
            dialogs.show_warning(self, "试听失败", f"播放音频失败：\n{exc}")

    def done(self, r: int) -> None:
        self._closed = True
        self.stop_audition()
        super().done(r)

    def closeEvent(self, event) -> None:
        self._closed = True
        self.stop_audition()
        super().closeEvent(event)

    def _open_cache_dir(self) -> None:
        target = self._stage_audio_dir if self._stage_audio_dir.is_dir() else self.cache_store.cache_root
        if sys.platform == "win32":
            os.startfile(str(target))  # type: ignore[attr-defined]

    def _handle_rename_stage(self) -> None:
        if self._on_rename_stage is None:
            return
        updated = self._on_rename_stage(self.stage_id)
        if updated:
            self._update_header_meta()

    def _set_all_checks(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.table.rowCount()):
            chk = self.table.item(r, 0)
            if chk is not None:
                chk.setCheckState(state)

    def get_checked_uuids(self) -> list[str]:
        out: list[str] = []
        for r in range(self.table.rowCount()):
            chk = self.table.item(r, 0)
            if chk is not None and chk.checkState() == Qt.CheckState.Checked:
                uid = str(chk.data(Qt.ItemDataRole.UserRole) or "")
                if uid:
                    out.append(uid)
        return out

    def get_pending_uuids(self) -> list[str]:
        out: list[str] = []
        for rec in self._records:
            abs_p = self.cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
            ok_audio = rec.status == CacheStatus.DONE and bool(rec.audio_path) and abs_p.is_file() and abs_p.stat().st_size >= 64
            if not ok_audio:
                out.append(rec.line_uuid)
        return out

    def _update_header_meta(self) -> None:
        title = self.cache_store.resolve_stage_display_name(self.stage_id)
        self.setWindowTitle(f"🎙️ Log 捕获剧情明细 · {title}")
        done_cnt = 0
        audio_dir: Path | None = None
        for rec in self._records:
            abs_p = self.cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
            if rec.status == CacheStatus.DONE and bool(rec.audio_path) and abs_p.is_file() and abs_p.stat().st_size >= 64:
                done_cnt += 1
                if audio_dir is None:
                    audio_dir = abs_p.parent
        self._stage_audio_dir = audio_dir if (audio_dir is not None and audio_dir.is_dir()) else self.cache_store.cache_root
        self.meta_lbl.setText(
            f"分组：{title}（内部ID：{self.stage_id}）  |  已配音：{done_cnt}/{len(self._records)} 句  |  缓存目录：{self._stage_audio_dir}"
        )

    def reload_table(self) -> None:
        self.stop_audition()
        self._play_buttons.clear()
        self._audio_paths.clear()
        self._line_numbers.clear()
        checked_before = set(self.get_checked_uuids())
        self._records = self.cache_store.get_stage_lines(self.stage_id, only_done=False)

        self._reloading_table = True
        self.table.blockSignals(True)
        try:
            # Clear old cell widgets strictly via setRowCount(0) to prevent Qt ghost overlays
            self.table.setRowCount(0)
            self.table.setRowCount(len(self._records))

            readonly_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
            num_flags = (
                (readonly_flags | Qt.ItemFlag.ItemIsEditable)
                if not self._synthesizing
                else readonly_flags
            )

            num_font = QFont()
            num_font.setBold(True)
            pending_cnt = 0
            for row_idx, rec in enumerate(self._records):
                self.table.setRowHeight(row_idx, 38)

                chk = QTableWidgetItem("")
                chk.setFlags(readonly_flags | Qt.ItemFlag.ItemIsUserCheckable)
                chk.setCheckState(
                    Qt.CheckState.Checked if rec.line_uuid in checked_before else Qt.CheckState.Unchecked
                )
                chk.setData(Qt.ItemDataRole.UserRole, rec.line_uuid)
                self.table.setItem(row_idx, 0, chk)

                num_item = QTableWidgetItem(f"{row_idx + 1:03d}")
                num_item.setFlags(num_flags)
                num_item.setFont(num_font)
                num_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                num_item.setData(Qt.ItemDataRole.UserRole, rec.line_uuid)
                num_item.setToolTip("双击此处可直接输入目标序号调位置（自动让位与补位）")
                self.table.setItem(row_idx, 1, num_item)

                abs_p = self.cache_store.resolve_audio_path(rec.audio_path) if rec.audio_path else Path("")
                has_valid_audio = (
                    rec.status == CacheStatus.DONE
                    and bool(rec.audio_path)
                    and abs_p.is_file()
                    and abs_p.stat().st_size >= 64
                )
                if has_valid_audio:
                    st_text = f"🟢 已配音 ({_format_size_kb(abs_p.stat().st_size)})"
                elif rec.status == CacheStatus.FAILED:
                    st_text = "❌ 合成失败"
                    pending_cnt += 1
                elif rec.status == CacheStatus.DONE:
                    st_text = "💥 文件丢失"
                    pending_cnt += 1
                else:
                    st_text = "⚪ 待合成"
                    pending_cnt += 1
                st_item = QTableWidgetItem(st_text)
                st_item.setFlags(readonly_flags)
                self.table.setItem(row_idx, 2, st_item)

                sp_item = QTableWidgetItem(rec.speaker_norm or "（旁白）")
                sp_item.setFlags(readonly_flags)
                self.table.setItem(row_idx, 3, sp_item)

                txt_item = QTableWidgetItem(rec.text_norm)
                txt_item.setFlags(readonly_flags)
                txt_item.setToolTip(rec.text_norm)
                self.table.setItem(row_idx, 4, txt_item)

                # Row actions: Audition (voiced lines only) + Edit + Delete
                op_box = QWidget()
                op_lay = QHBoxLayout(op_box)
                op_lay.setContentsMargins(4, 2, 4, 2)
                op_lay.setSpacing(4)
                if has_valid_audio:
                    btn_play = QPushButton("🔊")
                    btn_play.setProperty("audition", True)
                    btn_play.setProperty("playing", False)
                    btn_play.setCursor(Qt.CursorShape.PointingHandCursor)
                    btn_play.setToolTip("试听此句配音（再次点击停止）")
                    btn_play.clicked.connect(lambda _=False, uid=rec.line_uuid: self.toggle_audition(uid))
                    op_lay.addWidget(btn_play)
                    self._play_buttons[rec.line_uuid] = btn_play
                    self._audio_paths[rec.line_uuid] = abs_p
                    self._line_numbers[rec.line_uuid] = row_idx + 1
                else:
                    op_lay.addSpacing(38)

                btn_edit = QPushButton("✏️ 改")
                btn_edit.setProperty("compact", True)
                btn_edit.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_edit.setEnabled(not self._synthesizing)
                btn_edit.clicked.connect(lambda _=False, uid=rec.line_uuid: self._prompt_edit_line(uid))

                btn_del = QPushButton("🗑️ 删")
                btn_del.setProperty("compact", True)
                btn_del.setProperty("ghost_danger", True)
                btn_del.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_del.setEnabled(not self._synthesizing)
                btn_del.clicked.connect(lambda _=False, uid=rec.line_uuid: self._prompt_delete_single(uid))

                op_lay.addWidget(btn_edit)
                op_lay.addWidget(btn_del)
                self.table.setCellWidget(row_idx, 5, op_box)
        finally:
            self.table.blockSignals(False)
            self._reloading_table = False

        self._update_header_meta()
        self.btn_synth_pending.setText(
            f"🔄 补合成未配音句 ({pending_cnt})" if pending_cnt > 0 else "🔄 补合成未配音句"
        )
        self.btn_synth_pending.setEnabled(
            (not self._synthesizing) and pending_cnt > 0 and self._on_synthesize_line is not None
        )
        self.btn_add.setEnabled(not self._synthesizing)
        self.btn_batch_delete.setEnabled((not self._synthesizing) and len(self._records) > 0)

    def _select_and_scroll_row(self, row_idx: int) -> None:
        if 0 <= row_idx < self.table.rowCount():
            self.table.selectRow(row_idx)
            it = self.table.item(row_idx, 1)
            if it is not None:
                self.table.scrollToItem(it, QAbstractItemView.ScrollHint.PositionAtCenter)

    def _on_table_item_changed(self, item: QTableWidgetItem) -> None:
        if self._reloading_table or self._synthesizing or item.column() != 1:
            return
        row_idx = item.row()
        line_uuid = str(item.data(Qt.ItemDataRole.UserRole) or "")
        if not line_uuid or not (0 <= row_idx < len(self._records)):
            return
        raw = item.text().strip()
        try:
            target_pos = int(raw)
        except ValueError:
            self.table.blockSignals(True)
            item.setText(f"{row_idx + 1:03d}")
            self.table.blockSignals(False)
            self.status_lbl.setText("⚠️ 序号请输入有效数字")
            return
        clamped = max(1, min(target_pos, len(self._records)))
        if clamped == row_idx + 1:
            self.table.blockSignals(True)
            item.setText(f"{clamped:03d}")
            self.table.blockSignals(False)
            return
        # Defer full table rebuild until Qt finishes closing the inline cell editor cleanly
        QTimer.singleShot(0, lambda uid=line_uuid, pos=clamped: self.move_line(uid, pos))

    def move_line(self, line_uuid: str, target_position_1based: int) -> int:
        """Move an existing line to 1-based position with automatic shifting (no TTS re-synthesis)."""
        final_pos = self.cache_store.move_log_line_to_position(
            stage_id=self.stage_id,
            line_uuid=line_uuid,
            target_position_1based=target_position_1based,
        )
        self.reload_table()
        self._select_and_scroll_row(final_pos - 1)
        self.status_lbl.setText(f"已将台词移动至第 {final_pos:03d} 位（其余序号已自动让位/补位）")
        return final_pos

    def _notify_changed(self) -> None:
        if self._on_changed is not None:
            self._on_changed()

    def add_line(
        self,
        speaker: str,
        text: str,
        insert_after_index: int | None = None,
        insert_position: int | None = None,
        auto_synthesize: bool = True,
    ) -> CacheLineRecord:
        sp_norm = normalize_speaker(speaker)
        txt_norm = normalize_text(text, doctor_nickname=self.doctor_nickname)
        if not txt_norm:
            raise ValueError("台词正文不能为空")
        rec = self.cache_store.add_manual_log_line(
            stage_id=self.stage_id,
            speaker_norm=sp_norm,
            text_norm=txt_norm,
            insert_after_index=insert_after_index,
            insert_position_1based=insert_position,
        )
        self.reload_table()
        self._select_and_scroll_row(rec.line_index)
        self._notify_changed()
        if auto_synthesize and self._on_synthesize_line is not None:
            self.synthesize_uuids_async([rec.line_uuid])
        return rec

    def edit_line(
        self,
        line_uuid: str,
        speaker: str,
        text: str,
        target_position: int | None = None,
        auto_synthesize: bool = True,
    ) -> tuple[CacheLineRecord, bool]:
        sp_norm = normalize_speaker(speaker)
        txt_norm = normalize_text(text, doctor_nickname=self.doctor_nickname)
        if not txt_norm:
            raise ValueError("台词正文不能为空")
        cur_pos_1based = next((idx + 1 for idx, r in enumerate(self._records) if r.line_uuid == line_uuid), None)
        rec, changed = self.cache_store.update_manual_log_line(
            line_uuid=line_uuid,
            speaker_norm=sp_norm,
            text_norm=txt_norm,
        )
        moved_pos: int | None = None
        if target_position is not None and cur_pos_1based is not None:
            clamped_pos = max(1, min(int(target_position), max(1, len(self._records))))
            if clamped_pos != cur_pos_1based:
                moved_pos = self.cache_store.move_log_line_to_position(
                    stage_id=self.stage_id,
                    line_uuid=line_uuid,
                    target_position_1based=clamped_pos,
                )
                rec = self.cache_store.get_by_uuid(line_uuid) or rec
        self.reload_table()
        if moved_pos is not None:
            self._select_and_scroll_row(moved_pos - 1)
            if not changed:
                self.status_lbl.setText(f"已将台词移动至第 {moved_pos:03d} 位（其余序号已自动让位/补位）")
        if changed:
            self._notify_changed()
            if auto_synthesize and self._on_synthesize_line is not None:
                self.synthesize_uuids_async([rec.line_uuid])
        return rec, changed

    def delete_lines(self, line_uuids: list[str]) -> tuple[int, int]:
        self.stop_audition()
        deleted_rows, deleted_files = self.cache_store.delete_lines_with_audio(
            line_uuids,
            reindex_stages=True,
        )
        self.reload_table()
        if deleted_rows > 0:
            self.status_lbl.setText(f"已删除 {deleted_rows} 句台词（清理 {deleted_files} 个音频文件）")
            self._notify_changed()
        return deleted_rows, deleted_files

    def synthesize_uuids_async(self, line_uuids: list[str]) -> None:
        if not line_uuids or self._on_synthesize_line is None or self._synthesizing:
            return
        self.stop_audition()
        self._synthesizing = True
        self.status_lbl.setText(f"⏳ 正在合成 {len(line_uuids)} 句语音…")
        self.reload_table()
        synth_fn = self._on_synthesize_line
        targets = list(line_uuids)

        def _worker() -> None:
            ok_cnt = 0
            fail_cnt = 0
            last_err = ""
            for uid in targets:
                ok, msg = synth_fn(uid)
                if ok:
                    ok_cnt += 1
                else:
                    fail_cnt += 1
                    last_err = msg
            try:
                self._synth_finished.emit(ok_cnt, fail_cnt, last_err)
            except RuntimeError:
                pass

        threading.Thread(target=_worker, name="log-line-synth", daemon=True).start()

    def _on_synth_finished(self, ok_cnt: int, fail_cnt: int, last_err: str) -> None:
        self._synthesizing = False
        if self._closed:
            self._notify_changed()
            return
        self.reload_table()
        self._notify_changed()
        if fail_cnt == 0:
            self.status_lbl.setText(f"✅ 已完成 {ok_cnt} 句语音合成")
        elif ok_cnt > 0:
            self.status_lbl.setText(f"⚠️ 成功 {ok_cnt} 句，失败 {fail_cnt} 句（{last_err[:40]}）")
        else:
            self.status_lbl.setText("⚠️ 台词已保存为待合成（TTS 后端未连接或失败）")
            dialogs.show_warning(
                self,
                "台词已保存（语音待补合成）",
                f"台词已成功保存，但语音合成失败：\n{last_err}\n\n"
                "请确认本地 TTS 后端已启动后，点击上方「🔄 补合成未配音句」生成音频。",
            )

    def _handle_add_clicked(self) -> None:
        if self._synthesizing:
            return
        cur_row = self.table.currentRow()
        next_end = len(self._records) + 1
        quick_after = (cur_row + 2) if 0 <= cur_row < len(self._records) else None
        dlg = _LineEditorDialog(
            title="添加 Log 捕获台词",
            position_value=next_end,
            position_max=next_end,
            is_add=True,
            quick_after_pos=quick_after,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.add_line(
                dlg.speaker_value,
                dlg.text_value,
                insert_position=dlg.position_value,
                auto_synthesize=True,
            )
        except ValueError as exc:
            dialogs.show_warning(self, "添加失败", str(exc))

    def _on_cell_double_clicked(self, row: int, col: int) -> None:
        # Col 0 = checkbox, Col 1 = inline '#' position editor, Col 5 = action buttons
        if col in (0, 1, 5) or self._synthesizing:
            return
        if 0 <= row < len(self._records):
            self._prompt_edit_line(self._records[row].line_uuid)

    def _prompt_edit_line(self, line_uuid: str) -> None:
        if self._synthesizing:
            return
        idx_match = next(((idx, r) for idx, r in enumerate(self._records) if r.line_uuid == line_uuid), None)
        if idx_match is None:
            return
        cur_idx, rec = idx_match
        dlg = _LineEditorDialog(
            title=f"修改第 {cur_idx + 1:03d} 句台词",
            speaker=rec.speaker_norm,
            text=rec.text_norm,
            position_value=cur_idx + 1,
            position_max=max(1, len(self._records)),
            is_add=False,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self.edit_line(
                line_uuid,
                dlg.speaker_value,
                dlg.text_value,
                target_position=dlg.position_value,
                auto_synthesize=True,
            )
        except ValueError as exc:
            dialogs.show_warning(self, "修改失败", str(exc))

    def _prompt_delete_single(self, line_uuid: str) -> None:
        if self._synthesizing:
            return
        rec = next((r for r in self._records if r.line_uuid == line_uuid), None)
        if rec is None:
            return
        preview = rec.text_norm[:45] + ("…" if len(rec.text_norm) > 45 else "")
        confirmed = dialogs.ask_confirm(
            self,
            "确认删除台词",
            f"确定要删除以下台词及其缓存语音吗？\n\n"
            f"[{rec.speaker_norm or '旁白'}] {preview}\n\n"
            "此操作将同时删除对应的 .ogg 音频文件，不可撤销。",
            default_confirm=False,
        )
        if confirmed:
            self.delete_lines([line_uuid])

    def _handle_batch_delete_clicked(self) -> None:
        if self._synthesizing:
            return
        uids = self.get_checked_uuids()
        if not uids:
            dialogs.show_info(self, "提示", "请先勾选要删除的台词行。")
            return
        rec_map = {r.line_uuid: r for r in self._records}
        preview_lines = []
        for uid in uids[:6]:
            r = rec_map.get(uid)
            if r is not None:
                snippet = r.text_norm[:28] + ("…" if len(r.text_norm) > 28 else "")
                preview_lines.append(f"• [{r.speaker_norm or '旁白'}] {snippet}")
        if len(uids) > 6:
            preview_lines.append(f"… 等共 {len(uids)} 句")
        confirmed = dialogs.ask_confirm(
            self,
            "确认批量删除台词",
            f"确定要批量删除已勾选的 {len(uids)} 句台词及其对应的 .ogg 音频文件吗？\n\n"
            + "\n".join(preview_lines)
            + "\n\n此操作不可撤销。",
            default_confirm=False,
        )
        if confirmed:
            self.delete_lines(uids)

    def _handle_synth_pending_clicked(self) -> None:
        pending = self.get_pending_uuids()
        if not pending:
            return
        self.synthesize_uuids_async(pending)
