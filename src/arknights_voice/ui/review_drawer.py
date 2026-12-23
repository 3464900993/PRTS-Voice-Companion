"""Semi-transparent non-invasive story review side drawer with one-click offline replay (Spec §6.1)."""
from __future__ import annotations

from typing import Callable

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from arknights_voice.shared.models import ReviewItem
from arknights_voice.ui.backdrop import ThemedDrawerFrame
from arknights_voice.ui.theme import DEFAULT_THEME, build_drawer_stylesheet, get_theme_palette, resolve_theme_name


class ReviewDrawer(QWidget):
    """Left-expanding semi-transparent dialogue review sidebar."""

    def __init__(
        self,
        theme_name: str = DEFAULT_THEME,
        on_replay: Callable[[ReviewItem], None] | None = None,
        on_stage_override: Callable[[str], None] | None = None,
        on_toggle_companion: Callable[[bool], None] | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.resize(376, 510)

        self._theme_name = theme_name
        self._on_replay = on_replay
        self._on_stage_override = on_stage_override
        self._on_toggle_companion = on_toggle_companion
        self._companion_active = False
        self._stage_labels: dict[str, str] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.container = ThemedDrawerFrame(theme_name, self)
        outer.addWidget(self.container)

        layout = QVBoxLayout(self.container)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(8)

        # Header + permanent AI watermark (Spec §6.1 & §13.3)
        hdr = QHBoxLayout()
        self.title_lbl = QLabel("PRTS 剧情回顾")
        self.title_lbl.setStyleSheet("font-weight: bold; font-size: 14px;")
        self.close_btn = QPushButton("✕")
        self.close_btn.setFixedSize(26, 26)
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.hide)
        hdr.addWidget(self.title_lbl)
        hdr.addStretch(1)
        hdr.addWidget(self.close_btn)
        layout.addLayout(hdr)

        self.watermark_lbl = QLabel("⚠️ 离线 AI 合成语音，非官方配音")
        self.watermark_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.watermark_lbl)

        # Stage override & companion live toggle
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)
        self.stage_combo = QComboBox()
        self.stage_combo.setEditable(False)
        self.stage_combo.addItem("自动识别关卡", "")
        self.stage_combo.currentIndexChanged.connect(self._emit_stage_override)
        self.companion_btn = QPushButton("▶ 开启伴随")
        self.companion_btn.setProperty("primary", True)
        self.companion_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.companion_btn.clicked.connect(self._toggle_companion)
        ctrl_row.addWidget(self.stage_combo, 1)
        ctrl_row.addWidget(self.companion_btn)
        layout.addLayout(ctrl_row)

        self.status_lbl = QLabel("待机中 · 零内存侵入纯视觉捕获")
        self.status_lbl.setStyleSheet("font-size: 11px;")
        layout.addWidget(self.status_lbl)

        # Scrollable list of dialogue items
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.list_widget = QWidget()
        self.list_layout = QVBoxLayout(self.list_widget)
        self.list_layout.setContentsMargins(2, 2, 2, 2)
        self.list_layout.setSpacing(6)
        self.list_layout.addStretch(1)
        self.scroll.setWidget(self.list_widget)
        layout.addWidget(self.scroll, 1)

        self.apply_theme(theme_name)

    def apply_theme(self, theme_name: str) -> None:
        self._theme_name = theme_name
        p = get_theme_palette(theme_name)
        self.container.set_theme(theme_name)
        self.container.setStyleSheet(build_drawer_stylesheet(theme_name))
        self.watermark_lbl.setStyleSheet(
            f"color: {p['accent']}; font-size: 11px; font-weight: bold; "
            f"background-color: {p['accent_soft']}; border: 1px solid {p['accent_border_soft']}; "
            f"border-radius: 5px; padding: 4px 8px;"
        )
        self.status_lbl.setStyleSheet(f"color: {p['muted']}; font-size: 11px;")

    def set_stages(self, stages: list[str] | list[tuple[str, str]]) -> None:
        cur = self.stage_combo.currentData()
        self.stage_combo.blockSignals(True)
        self.stage_combo.clear()
        self._stage_labels.clear()
        self.stage_combo.addItem("自动识别关卡", "")
        for entry in stages:
            if isinstance(entry, tuple):
                sid, label = str(entry[0]), str(entry[1] or entry[0])
            else:
                sid = str(entry)
                label = sid
            self._stage_labels[sid] = label
            self.stage_combo.addItem(label, sid)
        idx = self.stage_combo.findData(cur)
        self.stage_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self.stage_combo.blockSignals(False)

    def set_locked_stage_display(self, stage_id: str) -> None:
        self.stage_combo.blockSignals(True)
        if not stage_id:
            self.stage_combo.setCurrentIndex(0)
        else:
            idx = self.stage_combo.findData(stage_id)
            if idx < 0:
                label = self._stage_labels.get(stage_id, stage_id)
                self.stage_combo.addItem(label, stage_id)
                idx = self.stage_combo.count() - 1
            self.stage_combo.setCurrentIndex(idx)
        self.stage_combo.blockSignals(False)

    def set_companion_active(self, active: bool) -> None:
        self._companion_active = active
        self.companion_btn.setText("■ 停止伴随" if active else "▶ 开启伴随")
        self.companion_btn.setProperty("primary", not active)
        self.companion_btn.setProperty("active", active)
        st = self.companion_btn.style()
        if st is not None:
            st.unpolish(self.companion_btn)
            st.polish(self.companion_btn)
        self.companion_btn.update()
        self.status_lbl.setText("实时伴随运行中（纯视觉前景差分）" if active else "待机中 · 零内存侵入纯视觉捕获")

    def _toggle_companion(self) -> None:
        self._companion_active = not self._companion_active
        self.set_companion_active(self._companion_active)
        if self._on_toggle_companion:
            self._on_toggle_companion(self._companion_active)

    def _emit_stage_override(self) -> None:
        if self._on_stage_override:
            self._on_stage_override(str(self.stage_combo.currentData() or ""))

    def add_review_item(self, item: ReviewItem) -> None:
        card = QFrame()
        card.setProperty("review_card", True)
        row = QHBoxLayout(card)
        row.setContentsMargins(10, 8, 8, 8)
        row.setSpacing(8)

        text_col = QVBoxLayout()
        text_col.setSpacing(3)
        sp_lbl = QLabel(item.speaker or "旁白")
        sp_lbl.setProperty("review_speaker", True)
        body_lbl = QLabel(item.text)
        body_lbl.setWordWrap(True)
        body_lbl.setProperty("review_body", True)
        text_col.addWidget(sp_lbl)
        text_col.addWidget(body_lbl)

        play_btn = QPushButton("▶")
        play_btn.setProperty("replay", True)
        play_btn.setFixedSize(28, 28)
        play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        play_btn.setEnabled(bool(item.audio_path))
        play_btn.setToolTip("复读该句离线语音" if item.audio_path else "无缓存音频")
        play_btn.clicked.connect(lambda: self._on_replay(item) if self._on_replay else None)

        row.addLayout(text_col, 1)
        row.addWidget(play_btn)

        # Insert above trailing stretch, keep max 80 visible cards
        insert_pos = max(0, self.list_layout.count() - 1)
        self.list_layout.insertWidget(insert_pos, card)
        while self.list_layout.count() > 81:
            old = self.list_layout.takeAt(0)
            if old and old.widget():
                old.widget().deleteLater()

        bar = self.scroll.verticalScrollBar()
        bar.setValue(bar.maximum())
