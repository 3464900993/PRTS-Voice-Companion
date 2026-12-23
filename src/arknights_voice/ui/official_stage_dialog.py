"""Strictly read-only voice cache detail dialog with per-line audio audition for official script stages.

Official ArknightsGameData / local script stages MUST remain strictly read-only
(no add / edit / delete / reorder controls). Only voiced lines with valid .ogg files
display a clickable speaker button for quick single-track auditioning.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from arknights_voice.playback.audio_player import SingleChannelAudioPlayer
from arknights_voice.ui import dialogs


@dataclass(slots=True)
class OfficialVoiceLineRow:
    """Display row for a single line in an official script stage's voice cache detail dialog."""

    line_num: int
    line_uuid: str
    status_text: str
    speaker: str
    text: str
    audio_path: Path | None = None


class OfficialStageVoiceDialog(QDialog):
    """Strictly read-only inspector with per-line 🔊 audition buttons for voiced lines."""

    _playback_finished = Signal(int)  # monotonic play sequence token

    def __init__(
        self,
        title: str,
        stage_id: str,
        rows: list[OfficialVoiceLineRow],
        done_count: int,
        total_count: int,
        open_dir: Path,
        on_play_audio: Callable[[Path, Callable[[], None] | None], None] | None = None,
        on_stop_audio: Callable[[], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.stage_id = stage_id
        self._rows = list(rows)
        self._open_dir = open_dir
        self._on_play_audio = on_play_audio
        self._on_stop_audio = on_stop_audio
        self._fallback_player: SingleChannelAudioPlayer | None = None
        self._play_seq: int = 0
        self._playing_uuid: str = ""
        self._play_buttons: dict[str, QPushButton] = {}
        self._audio_paths: dict[str, Path] = {}
        self._line_numbers: dict[str, int] = {}

        self.setWindowTitle(f"🎙️ 配音缓存明细（只读） · {title}")
        self.resize(900, 600)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        self.meta_lbl = QLabel(
            f"关卡：{stage_id}  |  已配音：{done_count}/{total_count} 句  |  缓存目录：{open_dir}"
        )
        self.meta_lbl.setProperty("role", "muted")
        self.meta_lbl.setWordWrap(True)
        lay.addWidget(self.meta_lbl)

        self.table = QTableWidget(0, 5)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.setHorizontalHeaderLabels(["#", "语音状态", "说话人", "台词正文", "试听"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Interactive)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(0, 56)
        self.table.setColumnWidth(1, 168)
        self.table.setColumnWidth(2, 128)
        self.table.setColumnWidth(4, 58)
        lay.addWidget(self.table, 1)

        hint = QLabel(
            "💡 提示：点击已配音句子末尾的「🔊」即可试听该句语音（再次点击停止，点其他句自动切播）；官方剧情严格只读。"
        )
        hint.setProperty("role", "hint")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self.btn_open_cache = QPushButton("📂 打开语音缓存目录")
        self.btn_open_cache.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_open_cache.clicked.connect(self._open_cache_dir)
        btn_row.addWidget(self.btn_open_cache)

        self.playback_status_lbl = QLabel("")
        self.playback_status_lbl.setProperty("role", "accent_text")
        btn_row.addWidget(self.playback_status_lbl, 1)

        btn_close = QPushButton("关闭")
        btn_close.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_close.clicked.connect(self.accept)
        btn_row.addWidget(btn_close)
        lay.addLayout(btn_row)

        self._playback_finished.connect(self._on_playback_finished)
        self._populate_table()

    @staticmethod
    def _repolish(widget: QWidget) -> None:
        st = widget.style()
        if st is not None:
            st.unpolish(widget)
            st.polish(widget)
        widget.update()

    def _populate_table(self) -> None:
        self._play_buttons.clear()
        self._audio_paths.clear()
        self._line_numbers.clear()

        readonly_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        num_font = QFont()
        num_font.setBold(True)

        self.table.setUpdatesEnabled(False)
        try:
            self.table.setRowCount(0)
            self.table.setRowCount(len(self._rows))
            for r_idx, row in enumerate(self._rows):
                self.table.setRowHeight(r_idx, 36)

                num_item = QTableWidgetItem(f"{row.line_num:03d}")
                num_item.setFlags(readonly_flags)
                num_item.setFont(num_font)
                num_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                self.table.setItem(r_idx, 0, num_item)

                st_item = QTableWidgetItem(row.status_text)
                st_item.setFlags(readonly_flags)
                self.table.setItem(r_idx, 1, st_item)

                sp_item = QTableWidgetItem(row.speaker or "（旁白）")
                sp_item.setFlags(readonly_flags)
                self.table.setItem(r_idx, 2, sp_item)

                txt_item = QTableWidgetItem(row.text)
                txt_item.setFlags(readonly_flags)
                txt_item.setToolTip(row.text)
                self.table.setItem(r_idx, 3, txt_item)

                if row.audio_path is not None:
                    box = QWidget()
                    b_lay = QHBoxLayout(box)
                    b_lay.setContentsMargins(4, 2, 4, 2)
                    b_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    btn = QPushButton("🔊")
                    btn.setProperty("audition", True)
                    btn.setProperty("playing", False)
                    btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    btn.setToolTip("试听此句配音（再次点击停止）")
                    btn.clicked.connect(lambda _=False, uid=row.line_uuid: self.toggle_audition(uid))
                    b_lay.addWidget(btn)
                    self.table.setCellWidget(r_idx, 4, box)
                    self._play_buttons[row.line_uuid] = btn
                    self._audio_paths[row.line_uuid] = row.audio_path
                    self._line_numbers[row.line_uuid] = row.line_num
                else:
                    empty_item = QTableWidgetItem("—")
                    empty_item.setFlags(readonly_flags)
                    empty_item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    empty_item.setToolTip("该句尚未生成有效语音缓存")
                    self.table.setItem(r_idx, 4, empty_item)
        finally:
            self.table.setUpdatesEnabled(True)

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

    def _emit_finished_safe(self, seq: int) -> None:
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
        self.playback_status_lbl.setText("")

    def stop_audition(self) -> None:
        """Stop active preview playback immediately and reset active speaker icon."""
        had_playing = bool(self._playing_uuid)
        self._play_seq += 1
        prev = self._playing_uuid
        self._playing_uuid = ""
        if prev:
            self._set_button_playing(prev, False)
        self.playback_status_lbl.setText("")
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
        self.playback_status_lbl.setText(f"🔊 正在试听第 {line_num:03d} 句…")

        on_done = lambda s=seq: self._emit_finished_safe(s)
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
            self.playback_status_lbl.setText("")
            dialogs.show_warning(self, "试听失败", f"播放音频失败：\n{exc}")

    def _open_cache_dir(self) -> None:
        if sys.platform == "win32" and self._open_dir.is_dir():
            os.startfile(str(self._open_dir))  # type: ignore[attr-defined]

    def done(self, r: int) -> None:
        self.stop_audition()
        super().done(r)

    def closeEvent(self, event) -> None:
        self.stop_audition()
        super().closeEvent(event)
