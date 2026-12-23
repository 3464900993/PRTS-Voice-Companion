"""Foreground companion floating orb with 2s edge-magnet capsule animation (Spec §6.1)."""
from __future__ import annotations

import math
from typing import Callable

from PySide6.QtCore import QEasingCurve, QPoint, QPointF, QPropertyAnimation, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QBrush, QColor, QFont, QMouseEvent, QPainter, QPen, QPolygonF, QRadialGradient
from PySide6.QtWidgets import QApplication, QMenu, QWidget

from arknights_voice.ui.review_drawer import ReviewDrawer
from arknights_voice.ui.theme import DEFAULT_THEME, get_theme_palette, resolve_theme_name


class FloatingCompanionOrb(QWidget):
    """Frameless translucent floating orb that snaps to screen edge as a capsule after 2s idle."""

    ORB_SIZE = 56
    CAPSULE_W = 18
    CAPSULE_H = 64

    def __init__(
        self,
        drawer: ReviewDrawer,
        theme_name: str = DEFAULT_THEME,
        opacity: float = 0.85,
        on_open_console: Callable[[], None] | None = None,
        on_open_logs: Callable[[], None] | None = None,
        on_toggle_companion: Callable[[], None] | None = None,
        on_quit: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(None)
        self.drawer = drawer
        self._theme_name = theme_name
        self._on_open_console = on_open_console
        self._on_open_logs = on_open_logs
        self._on_toggle_companion = on_toggle_companion
        self._on_quit = on_quit

        self.setWindowFlags(
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setWindowOpacity(max(0.2, min(1.0, opacity)))
        self.resize(self.ORB_SIZE, self.ORB_SIZE)

        self._dragging = False
        self._drag_moved = False
        self._drag_offset = QPoint()
        self._folded = False
        self._snapped_side = "right"
        self._active_badge = False

        # 2-second idle timer for edge magnet folding (Spec §6.1)
        self._idle_timer = QTimer(self)
        self._idle_timer.setSingleShot(True)
        self._idle_timer.setInterval(2000)
        self._idle_timer.timeout.connect(self.fold_to_edge)

        self._anim = QPropertyAnimation(self, b"geometry", self)
        self._anim.setDuration(240)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)

        # Position near right screen edge initially
        screen = QApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            self.move(geo.right() - self.ORB_SIZE - 24, geo.center().y() - self.ORB_SIZE // 2)
        self._idle_timer.start()

    def apply_theme(self, theme_name: str) -> None:
        self._theme_name = theme_name
        self.drawer.apply_theme(theme_name)
        self.update()

    def set_opacity_level(self, opacity: float) -> None:
        clamped = max(0.2, min(1.0, float(opacity)))
        self.setWindowOpacity(clamped)
        self.drawer.setWindowOpacity(max(0.75, clamped))

    def set_active_indicator(self, active: bool) -> None:
        self._active_badge = active
        self.update()

    def _screen_geo(self) -> QRect:
        scr = self.screen() or QApplication.primaryScreen()
        return scr.availableGeometry() if scr else QRect(0, 0, 1920, 1080)

    def fold_to_edge(self) -> None:
        """Smoothly animate orb to nearest screen edge and collapse into side capsule."""
        if self._dragging or self.drawer.isVisible() or self._folded:
            return
        geo = self._screen_geo()
        cur = self.geometry()
        dist_left = abs(cur.left() - geo.left())
        dist_right = abs(geo.right() - cur.right())
        self._folded = True
        if dist_left < dist_right:
            self._snapped_side = "left"
            target = QRect(geo.left(), cur.y(), self.CAPSULE_W, self.CAPSULE_H)
        else:
            self._snapped_side = "right"
            target = QRect(geo.right() - self.CAPSULE_W + 1, cur.y(), self.CAPSULE_W, self.CAPSULE_H)
        self._anim.stop()
        self._anim.setStartValue(cur)
        self._anim.setEndValue(target)
        self._anim.start()
        self.update()

    def unfold_from_edge(self) -> None:
        if not self._folded:
            return
        geo = self._screen_geo()
        cur = self.geometry()
        self._folded = False
        if self._snapped_side == "left":
            x = geo.left() + 6
        else:
            x = geo.right() - self.ORB_SIZE - 6
        target = QRect(x, cur.y(), self.ORB_SIZE, self.ORB_SIZE)
        self._anim.stop()
        self._anim.setStartValue(cur)
        self._anim.setEndValue(target)
        self._anim.start()
        self.update()

    def toggle_drawer(self) -> None:
        if self.drawer.isVisible():
            self.drawer.hide()
            self._idle_timer.start()
            return
        self.unfold_from_edge()
        geo = self._screen_geo()
        cur = self.geometry()
        dw, dh = self.drawer.width(), self.drawer.height()
        # Expand to the left of the orb by default (or right if orb is on left edge)
        if cur.left() - dw - 10 >= geo.left():
            dx = cur.left() - dw - 10
        else:
            dx = min(geo.right() - dw, cur.right() + 10)
        dy = max(geo.top() + 8, min(geo.bottom() - dh - 8, cur.center().y() - dh // 2))
        self.drawer.move(dx, dy)
        self.drawer.show()
        self.drawer.raise_()
        self._idle_timer.stop()

    def enterEvent(self, event) -> None:
        self._idle_timer.stop()
        self.unfold_from_edge()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        if not self._dragging and not self.drawer.isVisible():
            self._idle_timer.start()
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._drag_moved = False
            self._drag_offset = event.globalPosition().toPoint() - self.frameGeometry().topLeft()
            self._idle_timer.stop()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self._show_context_menu(event.globalPosition().toPoint())
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._dragging:
            new_pos = event.globalPosition().toPoint() - self._drag_offset
            if (new_pos - self.pos()).manhattanLength() > 4:
                self._drag_moved = True
            self.move(new_pos)
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            self._dragging = False
            if not self._drag_moved:
                self.toggle_drawer()
            else:
                self._idle_timer.start()
            event.accept()

    def _show_context_menu(self, global_pos: QPoint) -> None:
        p = get_theme_palette(self._theme_name)
        menu = QMenu(self)
        menu.setStyleSheet(
            f"QMenu {{ background-color: {p['panel']}; color: {p['text']}; border: 1px solid {p['border']}; "
            f"border-radius: 7px; padding: 5px; font-family: 'Microsoft YaHei UI', sans-serif; font-size: 13px; }}"
            f"QMenu::item {{ padding: 6px 18px; border-radius: 5px; }}"
            f"QMenu::item:selected {{ background-color: {p['accent_soft']}; color: {p['accent']}; }}"
            f"QMenu::separator {{ height: 1px; background: {p['border_subtle']}; margin: 5px 8px; }}"
        )
        act_drawer = menu.addAction("展开/收起剧情回顾")
        act_comp = menu.addAction("切换实时伴随播放")
        act_console = menu.addAction("打开仓鼠控制台")
        act_logs = menu.addAction("📋 查看 / 导出诊断日志")
        menu.addSeparator()
        act_quit = menu.addAction("退出程序")
        chosen = menu.exec(global_pos)
        if chosen == act_drawer:
            self.toggle_drawer()
        elif chosen == act_comp and self._on_toggle_companion:
            self._on_toggle_companion()
        elif chosen == act_console and self._on_open_console:
            self._on_open_console()
        elif chosen == act_logs and self._on_open_logs:
            self._on_open_logs()
        elif chosen == act_quit and self._on_quit:
            self._on_quit()

    def paintEvent(self, event) -> None:
        p = get_theme_palette(self._theme_name)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        accent = QColor(p["success"] if self._active_badge else p["accent"])
        bg_dark = QColor(p["bg"])
        bg_dark.setAlpha(242)
        panel_col = QColor(p["card"])
        panel_col.setAlpha(245)

        if self._folded:
            rect = self.rect().adjusted(1, 2, -1, -2)
            painter.setBrush(bg_dark)
            border_c = QColor(accent)
            border_c.setAlpha(185)
            painter.setPen(QPen(border_c, 1.5))
            painter.drawRoundedRect(rect, 8, 8)

            # Vertical PRTS tactile light bar
            painter.setBrush(accent)
            painter.setPen(Qt.PenStyle.NoPen)
            bar_rect = rect.adjusted(6, 16, -6, -16)
            painter.drawRoundedRect(bar_rect, 2, 2)

            if self._active_badge:
                dot_c = QColor(p["success"])
                painter.setBrush(dot_c)
                painter.drawEllipse(QPointF(rect.center().x(), rect.top() + 9), 2.5, 2.5)
            return

        # Unfolded PRTS Tactical Orb
        outer = self.rect().adjusted(3, 3, -3, -3)
        center = QPointF(outer.center())
        radius = min(outer.width(), outer.height()) / 2.0

        # Subtle outer halo ring
        halo = QColor(accent)
        halo.setAlpha(45)
        painter.setPen(QPen(halo, 3.0))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(outer)

        # Deep radial glass core
        grad = QRadialGradient(QPointF(center.x() - radius * 0.25, center.y() - radius * 0.25), radius * 1.25)
        grad.setColorAt(0.0, panel_col)
        grad.setColorAt(1.0, bg_dark)
        painter.setBrush(QBrush(grad))
        painter.setPen(QPen(accent, 1.8))
        painter.drawEllipse(outer)

        # Inner fine instrument ring + theme motif ornament + 4 cardinal ticks
        inner = outer.adjusted(5, 5, -5, -5)
        inner_c = QColor(accent)
        inner_c.setAlpha(75)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(inner_c, 1.0))
        painter.drawEllipse(inner)

        cx, cy = center.x(), center.y()
        if self._theme_name == "originium_blueprint":
            hex_pts = [
                QPointF(cx + (radius - 6.5) * math.cos(math.radians(60 * i - 30)),
                        cy + (radius - 6.5) * math.sin(math.radians(60 * i - 30)))
                for i in range(6)
            ]
            motif_c = QColor(accent)
            motif_c.setAlpha(68)
            painter.setPen(QPen(motif_c, 0.9))
            painter.drawPolygon(QPolygonF(hex_pts))
        elif self._theme_name == "lone_trail_cosmos":
            motif_c = QColor(accent)
            motif_c.setAlpha(85)
            painter.save()
            painter.translate(cx, cy)
            painter.rotate(-26)
            painter.setPen(QPen(motif_c, 0.9))
            painter.drawEllipse(QRectF(-(radius - 4.5), -(radius * 0.42), (radius - 4.5) * 2, radius * 0.84))
            painter.restore()
        elif self._theme_name == "kjerag_frost":
            motif_c = QColor(accent)
            motif_c.setAlpha(70)
            r_d = radius - 6.5
            diamond = QPolygonF([
                QPointF(cx, cy - r_d),
                QPointF(cx + r_d, cy),
                QPointF(cx, cy + r_d),
                QPointF(cx - r_d, cy),
            ])
            painter.setPen(QPen(motif_c, 0.9))
            painter.drawPolygon(diamond)

        tick_pen = QPen(accent, 1.4)
        painter.setPen(tick_pen)
        r_out = radius - 1.0
        r_in = radius - 4.2
        painter.drawLine(QPointF(cx, cy - r_out), QPointF(cx, cy - r_in))
        painter.drawLine(QPointF(cx, cy + r_out), QPointF(cx, cy + r_in))
        painter.drawLine(QPointF(cx - r_out, cy), QPointF(cx - r_in, cy))
        painter.drawLine(QPointF(cx + r_out, cy), QPointF(cx + r_in, cy))

        # Crisp PRTS wordmark
        painter.setPen(QColor(p["text"]))
        font_main = QFont("Microsoft YaHei UI", 8, QFont.Weight.Bold)
        painter.setFont(font_main)
        text_rect = outer.adjusted(6, -3, -6, -8)
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, "PRTS")

        # Status dot at lower horizon (green = companion active, accent = standby)
        painter.setPen(Qt.PenStyle.NoPen)
        dot_color = QColor(p["success"] if self._active_badge else accent)
        painter.setBrush(dot_color)
        painter.drawEllipse(QPointF(cx, cy + radius * 0.48), 2.8, 2.8)
