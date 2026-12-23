"""Cached procedural vector pattern & artwork backdrop painter for rich PRTS themes."""
from __future__ import annotations

from collections import OrderedDict
import math
from pathlib import Path

from PySide6.QtCore import QPointF, QRect, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRadialGradient,
)
from PySide6.QtWidgets import QFrame, QStyle, QStyleOption, QWidget

from arknights_voice.ui.theme import DEFAULT_THEME, get_theme_palette, resolve_theme_name

THEME_ASSETS_DIR = Path(__file__).resolve().parent / "assets" / "themes"

_RAW_IMAGE_CACHE: dict[str, QPixmap] = {}
_SCALED_CACHE: OrderedDict[tuple[str, int, int, bool], QPixmap] = OrderedDict()
_MAX_SCALED_CACHE = 16


def _load_raw_theme_pixmap(filename: str) -> QPixmap | None:
    if not filename:
        return None
    cached = _RAW_IMAGE_CACHE.get(filename)
    if cached is not None:
        return cached if not cached.isNull() else None
    path = THEME_ASSETS_DIR / filename
    if not path.is_file():
        return None
    pm = QPixmap(str(path))
    if pm.isNull():
        return None
    _RAW_IMAGE_CACHE[filename] = pm
    return pm


def _put_scaled_cache(key: tuple[str, int, int, bool], pm: QPixmap) -> QPixmap:
    _SCALED_CACHE[key] = pm
    _SCALED_CACHE.move_to_end(key)
    while len(_SCALED_CACHE) > _MAX_SCALED_CACHE:
        _SCALED_CACHE.popitem(last=False)
    return pm


def _hexagon_polygon(cx: float, cy: float, radius: float) -> QPolygonF:
    pts: list[QPointF] = []
    for i in range(6):
        ang = math.radians(60 * i - 30)
        pts.append(QPointF(cx + radius * math.cos(ang), cy + radius * math.sin(ang)))
    return QPolygonF(pts)


def _render_originium_blueprint(w: int, h: int, subtle: bool) -> QPixmap:
    """Pure-code procedural PRTS tactical blueprint: hex originium lattice, contour lines & star arcs."""
    pm = QPixmap(w, h)
    pm.fill(QColor("#070C14"))

    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 1. Atmospheric midnight-blueprint radial + linear gradient
    base_grad = QLinearGradient(0, 0, w, h)
    base_grad.setColorAt(0.0, QColor("#0B1422"))
    base_grad.setColorAt(0.5, QColor("#080E18"))
    base_grad.setColorAt(1.0, QColor("#060A12"))
    p.fillRect(0, 0, w, h, base_grad)

    # Subtle ambient glow spots (amber-gold upper right, cool steel lower left)
    alpha_scale = 0.65 if subtle else 1.0
    g_tr = QRadialGradient(QPointF(w * 0.86, h * 0.14), max(w, h) * 0.48)
    g_tr.setColorAt(0.0, QColor(240, 180, 41, int(36 * alpha_scale)))
    g_tr.setColorAt(0.45, QColor(56, 114, 176, int(24 * alpha_scale)))
    g_tr.setColorAt(1.0, QColor(0, 0, 0, 0))
    p.fillRect(0, 0, w, h, g_tr)

    g_bl = QRadialGradient(QPointF(w * 0.14, h * 0.88), max(w, h) * 0.50)
    g_bl.setColorAt(0.0, QColor(64, 138, 206, int(34 * alpha_scale)))
    g_bl.setColorAt(0.55, QColor(32, 66, 112, int(18 * alpha_scale)))
    g_bl.setColorAt(1.0, QColor(0, 0, 0, 0))
    p.fillRect(0, 0, w, h, g_bl)

    # 2. Fine tactical blueprint coordinate grid & micro crosshairs
    grid_step = 48
    grid_pen = QPen(QColor(135, 178, 224, int(16 * alpha_scale)), 1.0)
    p.setPen(grid_pen)
    for x in range(grid_step, w, grid_step):
        p.drawLine(x, 0, x, h)
    for y in range(grid_step, h, grid_step):
        p.drawLine(0, y, w, y)

    cross_pen = QPen(QColor(175, 210, 245, int(34 * alpha_scale)), 1.0)
    p.setPen(cross_pen)
    for x in range(grid_step, w, grid_step * 2):
        for y in range(grid_step, h, grid_step * 2):
            p.drawLine(x - 3, y, x + 3, y)
            p.drawLine(x, y - 3, x, y + 3)

    # 3. Originium hexagonal crystal honeycomb clusters anchored near upper-right & lower-left corners
    hex_r = 24.0 if w >= 700 else 18.0
    dx = math.sqrt(3.0) * hex_r
    dy = 1.5 * hex_r
    cols = int(w / dx) + 3
    rows = int(h / dy) + 3
    diag = math.hypot(w, h)
    anchors = [
        (w * 0.94, h * 0.08, diag * 0.36, True),   # upper-right amber-tinted cluster
        (w * 0.06, h * 0.92, diag * 0.34, False),  # lower-left steel-blue cluster
    ]
    for row in range(-1, rows):
        for col in range(-1, cols):
            cx = col * dx + (dx * 0.5 if row % 2 else 0.0)
            cy = row * dy
            best_strength = 0.0
            warm = False
            for ax, ay, span, is_warm in anchors:
                dist = math.hypot(cx - ax, cy - ay)
                if dist < span:
                    s = (1.0 - dist / span) ** 1.5
                    if s > best_strength:
                        best_strength = s
                        warm = is_warm
            if best_strength <= 0.04:
                continue
            poly = _hexagon_polygon(cx, cy, hex_r - 1.4)
            # Subtle crystalline fill on select deterministic lattice cells
            cell_hash = (row * 31 + col * 17) % 11
            if cell_hash in (0, 3) and best_strength > 0.25:
                fill_c = (
                    QColor(240, 180, 41, int(26 * best_strength * alpha_scale))
                    if warm
                    else QColor(90, 165, 235, int(24 * best_strength * alpha_scale))
                )
                p.setBrush(fill_c)
            else:
                p.setBrush(Qt.BrushStyle.NoBrush)
            stroke_c = (
                QColor(240, 180, 41, int(92 * best_strength * alpha_scale))
                if (warm and cell_hash in (0, 2, 5))
                else QColor(125, 178, 232, int(68 * best_strength * alpha_scale))
            )
            p.setPen(QPen(stroke_c, 1.0))
            p.drawPolygon(poly)

    # 4. Sweeping PRTS tactical elevation contour waves across lower horizon
    p.setBrush(Qt.BrushStyle.NoBrush)
    for i in range(6):
        t = i / 5.0
        y0 = h * (0.70 + t * 0.06)
        path = QPainterPath(QPointF(-20, y0 + 26 * math.sin(t * 2.0)))
        path.cubicTo(
            QPointF(w * 0.28, y0 - 44 + i * 14),
            QPointF(w * 0.62, y0 + 52 - i * 10),
            QPointF(w + 20, y0 - 18 + i * 12),
        )
        c = (
            QColor(240, 180, 41, int((52 - i * 6) * alpha_scale))
            if i == 1
            else QColor(122, 174, 228, int((44 - i * 5) * alpha_scale))
        )
        p.setPen(QPen(c, 1.2 if i == 1 else 0.9))
        p.drawPath(path)

    # 5. Precision astrolabe / orbital blueprint arcs anchored off top-right
    arc_center = QPointF(w * 0.90, h * 0.14)
    for idx, r_frac in enumerate((0.18, 0.27, 0.37, 0.49)):
        rad = min(w, h) * r_frac
        rect = QRectF(arc_center.x() - rad, arc_center.y() - rad, rad * 2, rad * 2)
        pen_c = (
            QColor(240, 180, 41, int(74 * alpha_scale))
            if idx == 1
            else QColor(150, 195, 240, int((44 - idx * 6) * alpha_scale))
        )
        pen = QPen(pen_c, 1.1 if idx == 1 else 0.8)
        if idx == 2:
            pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(pen)
        p.drawEllipse(rect)

    # Diagonal tactical sightline
    p.setPen(QPen(QColor(240, 180, 41, int(36 * alpha_scale)), 0.9))
    p.drawLine(QPointF(w * 0.56, 0), QPointF(w, h * 0.44))

    p.end()
    return pm


def _render_image_backdrop(theme_name: str, w: int, h: int, subtle: bool) -> QPixmap | None:
    pal = get_theme_palette(theme_name)
    raw = _load_raw_theme_pixmap(pal.get("backdrop_image", ""))
    if raw is None:
        return None
    scaled = raw.scaled(
        w,
        h,
        Qt.AspectRatioMode.KeepAspectRatioByExpanding,
        Qt.TransformationMode.SmoothTransformation,
    )
    sx = max(0, (scaled.width() - w) // 2)
    sy = max(0, (scaled.height() - h) // 2)
    cropped = scaled.copy(sx, sy, w, h)

    veil = pal.get("backdrop_veil_subtle" if subtle else "backdrop_veil", "")
    if veil:
        p = QPainter(cropped)
        # Parse rgba(r, g, b, a) or hex cleanly
        if veil.startswith("rgba(") and veil.endswith(")"):
            parts = [s.strip() for s in veil[5:-1].split(",")]
            if len(parts) == 4:
                r, g, b = int(float(parts[0])), int(float(parts[1])), int(float(parts[2]))
                a_raw = float(parts[3])
                a = int(round(a_raw * 255)) if a_raw <= 1.0 else int(round(a_raw))
                p.fillRect(0, 0, w, h, QColor(r, g, b, max(0, min(255, a))))
        else:
            p.fillRect(0, 0, w, h, QColor(veil))
        p.end()
    return cropped


def get_theme_backdrop_pixmap(theme_name: str, width: int, height: int, *, subtle: bool = False) -> QPixmap | None:
    """Return a cached QPixmap backdrop for patterned/artwork themes, or None for solid themes."""
    if width <= 0 or height <= 0:
        return None
    resolved = resolve_theme_name(theme_name)
    pal = get_theme_palette(resolved)
    kind = pal.get("backdrop_kind", "")
    if not kind:
        return None
    key = (resolved, width, height, subtle)
    cached = _SCALED_CACHE.get(key)
    if cached is not None:
        _SCALED_CACHE.move_to_end(key)
        return cached

    pm: QPixmap | None = None
    if kind == "pattern":
        pm = _render_originium_blueprint(width, height, subtle=subtle)
    elif kind == "image":
        pm = _render_image_backdrop(resolved, width, height, subtle=subtle)

    if pm is None or pm.isNull():
        return None
    return _put_scaled_cache(key, pm)


def paint_theme_backdrop(painter: QPainter, rect: QRect, theme_name: str, *, subtle: bool = False) -> bool:
    """Paint theme artwork/pattern into rect. Returns True when painted, False for solid themes."""
    pm = get_theme_backdrop_pixmap(theme_name, rect.width(), rect.height(), subtle=subtle)
    if pm is None:
        return False
    painter.drawPixmap(rect.topLeft(), pm)
    return True


class ThemedBackdropWidget(QWidget):
    """Central window canvas that paints procedural patterns or artwork for non-solid themes."""

    def __init__(self, theme_name: str = DEFAULT_THEME, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme_name = resolve_theme_name(theme_name)
        self.setObjectName("centralRoot")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)

    def set_theme(self, theme_name: str) -> None:
        self._theme_name = resolve_theme_name(theme_name)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        if not paint_theme_backdrop(painter, self.rect(), self._theme_name, subtle=False):
            opt = QStyleOption()
            opt.initFrom(self)
            self.style().drawPrimitive(QStyle.PrimitiveElement.PE_Widget, opt, painter, self)
        painter.end()


class ThemedDrawerFrame(QFrame):
    """Rounded translucent foreground drawer frame with optional subtle theme backdrop."""

    def __init__(self, theme_name: str = DEFAULT_THEME, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme_name = resolve_theme_name(theme_name)
        self.setObjectName("drawerFrame")

    def set_theme(self, theme_name: str) -> None:
        self._theme_name = resolve_theme_name(theme_name)
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        pm = get_theme_backdrop_pixmap(self._theme_name, self.width(), self.height(), subtle=True)
        if pm is not None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
            clip = QPainterPath()
            clip.addRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 10.0, 10.0)
            painter.setClipPath(clip)
            painter.drawPixmap(0, 0, pm)
            painter.end()
        super().paintEvent(event)
