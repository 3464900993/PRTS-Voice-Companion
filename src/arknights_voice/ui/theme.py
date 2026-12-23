"""PRTS-inspired QSS design system: 4 patterned/artwork themes (Spec §6.1)."""
from __future__ import annotations

from pathlib import Path
import tempfile

from PySide6.QtGui import QIcon

APP_ASSETS_DIR = Path(__file__).resolve().parent / "assets"
APP_ICON_ICO = APP_ASSETS_DIR / "app_icon.ico"
APP_ICON_PNG = APP_ASSETS_DIR / "app_icon.png"


def load_app_icon() -> QIcon:
    """Load the multi-resolution PRTS Voice Companion application icon."""
    icon = QIcon()
    if APP_ICON_ICO.is_file():
        icon.addFile(str(APP_ICON_ICO))
    if APP_ICON_PNG.is_file():
        icon.addFile(str(APP_ICON_PNG))
    return icon


def _ensure_chevron_svg(color_hex: str, tag: str) -> str:
    """Write a tiny crisp downward chevron SVG in ASCII temp dir for Qt QSS url()."""
    out_dir = Path(tempfile.gettempdir()) / "prts_voice_ui_icons"
    out_dir.mkdir(parents=True, exist_ok=True)
    svg_path = out_dir / f"chevron_{tag}.svg"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" width="12" height="12" viewBox="0 0 12 12">'
        f'<path d="M2.5 4.25 L6 7.75 L9.5 4.25" fill="none" stroke="{color_hex}" '
        'stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round"/>'
        "</svg>"
    )
    try:
        if not svg_path.is_file() or svg_path.read_text(encoding="utf-8") != svg:
            svg_path.write_text(svg, encoding="utf-8")
    except OSError:
        return ""
    return svg_path.as_posix()


DEFAULT_THEME = "originium_blueprint"

# Legacy solid themes removed by user preference; map saved old configs cleanly to matching dark/light art themes
LEGACY_THEME_FALLBACKS: dict[str, str] = {
    "rhodes_yellow": "originium_blueprint",
    "babel_red": "lone_trail_cosmos",
    "midnight_black": "lone_trail_cosmos",
    "daylight_white": "kjerag_frost",
}

THEMES: dict[str, dict[str, str]] = {
    "originium_blueprint": {
        "label": "源石星图",
        "backdrop_kind": "pattern",
        "bg": "#080D15",
        "panel": "#0E1624",
        "panel_surface": "rgba(14, 22, 36, 0.68)",
        "card": "#142033",
        "card_surface": "rgba(20, 32, 51, 0.78)",
        "card_alt": "#111B2B",
        "card_alt_surface": "rgba(17, 27, 43, 0.56)",
        "field_surface": "rgba(8, 13, 21, 0.50)",
        "hover": "#1C2C44",
        "border": "#263B59",
        "border_subtle": "#1A2940",
        "stepper_bg": "#223450",
        "stepper_hover": "#2F476B",
        "stepper_border": "#4D6D9A",
        "stepper_text": "#FFFFFF",
        "accent": "#F0B429",
        "accent_hover": "#FFCC4D",
        "accent_pressed": "#D19612",
        "accent_text": "#090E16",
        "accent_soft": "rgba(240, 180, 41, 0.15)",
        "accent_border_soft": "rgba(240, 180, 41, 0.45)",
        "text": "#EAF2FB",
        "text_secondary": "#AFC2DA",
        "muted": "#7F96B2",
        "danger": "#E05A5A",
        "danger_hover": "#F06E6E",
        "danger_pressed": "#C24040",
        "danger_soft": "rgba(224, 90, 90, 0.13)",
        "danger_border": "rgba(224, 90, 90, 0.48)",
        "danger_text": "#FCA5A5",
        "success": "#42CC7E",
        "warning": "#F0B429",
        "scroll_handle": "#2E4466",
        "scroll_hover": "#446391",
        "disabled_text": "#566882",
        "drawer_bg": "rgba(10, 16, 26, 214)",
    },
    "yan_ink_wash": {
        "label": "炎国水墨",
        "backdrop_kind": "image",
        "backdrop_image": "yan_ink_wash.jpg",
        "backdrop_veil": "rgba(246, 242, 234, 0.14)",
        "backdrop_veil_subtle": "rgba(248, 244, 236, 0.42)",
        "bg": "#F3EFE6",
        "panel": "#FAF7F0",
        "panel_surface": "rgba(250, 247, 240, 0.68)",
        "card": "#F5F0E6",
        "card_surface": "rgba(245, 240, 230, 0.78)",
        "card_alt": "#F8F4EC",
        "card_alt_surface": "rgba(248, 244, 236, 0.58)",
        "field_surface": "rgba(252, 249, 242, 0.50)",
        "hover": "#EAE2D4",
        "border": "#D4CBB8",
        "border_subtle": "#E3DCCB",
        "stepper_bg": "#E8E0D1",
        "stepper_hover": "#DCD2BE",
        "stepper_border": "#BEB29B",
        "stepper_text": "#232527",
        "accent": "#B8332A",
        "accent_hover": "#CF4137",
        "accent_pressed": "#96241C",
        "accent_text": "#FFFDF9",
        "accent_soft": "rgba(184, 51, 42, 0.10)",
        "accent_border_soft": "rgba(184, 51, 42, 0.38)",
        "text": "#202426",
        "text_secondary": "#4A5154",
        "muted": "#6B7275",
        "danger": "#B8332A",
        "danger_hover": "#CF4137",
        "danger_pressed": "#96241C",
        "danger_soft": "rgba(184, 51, 42, 0.09)",
        "danger_border": "rgba(184, 51, 42, 0.38)",
        "danger_text": "#9C261E",
        "success": "#267852",
        "warning": "#B06E18",
        "scroll_handle": "#C7BDA8",
        "scroll_hover": "#A5987F",
        "disabled_text": "#9E9689",
        "drawer_bg": "rgba(249, 245, 237, 214)",
    },
    "lone_trail_cosmos": {
        "label": "孤星穹顶",
        "backdrop_kind": "image",
        "backdrop_image": "lone_trail_cosmos.jpg",
        "backdrop_veil": "rgba(8, 11, 20, 0.16)",
        "backdrop_veil_subtle": "rgba(8, 11, 20, 0.40)",
        "bg": "#090D16",
        "panel": "#101626",
        "panel_surface": "rgba(16, 22, 38, 0.66)",
        "card": "#161E33",
        "card_surface": "rgba(22, 30, 51, 0.76)",
        "card_alt": "#12192B",
        "card_alt_surface": "rgba(18, 25, 43, 0.54)",
        "field_surface": "rgba(9, 13, 22, 0.48)",
        "hover": "#202B47",
        "border": "#2B3857",
        "border_subtle": "#1E2840",
        "stepper_bg": "#243150",
        "stepper_hover": "#32436B",
        "stepper_border": "#536896",
        "stepper_text": "#FFFFFF",
        "accent": "#D9B166",
        "accent_hover": "#EBC882",
        "accent_pressed": "#BA9044",
        "accent_text": "#0B0E17",
        "accent_soft": "rgba(217, 177, 102, 0.14)",
        "accent_border_soft": "rgba(217, 177, 102, 0.44)",
        "text": "#F2EFE9",
        "text_secondary": "#C2C6D4",
        "muted": "#8B93A8",
        "danger": "#E05A64",
        "danger_hover": "#F26E78",
        "danger_pressed": "#BF414B",
        "danger_soft": "rgba(224, 90, 100, 0.12)",
        "danger_border": "rgba(224, 90, 100, 0.46)",
        "danger_text": "#FDA4AF",
        "success": "#47C786",
        "warning": "#E8B04A",
        "scroll_handle": "#354366",
        "scroll_hover": "#4C5E8C",
        "disabled_text": "#5A647D",
        "drawer_bg": "rgba(11, 16, 28, 212)",
    },
    "kjerag_frost": {
        "label": "雪境冰晶",
        "backdrop_kind": "image",
        "backdrop_image": "kjerag_frost.jpg",
        "backdrop_veil": "rgba(238, 245, 252, 0.12)",
        "backdrop_veil_subtle": "rgba(242, 248, 254, 0.40)",
        "bg": "#EAF2F8",
        "panel": "#F7FBFF",
        "panel_surface": "rgba(247, 251, 255, 0.68)",
        "card": "#F0F6FC",
        "card_surface": "rgba(240, 246, 252, 0.78)",
        "card_alt": "#F5FAFE",
        "card_alt_surface": "rgba(245, 250, 254, 0.56)",
        "field_surface": "rgba(250, 253, 255, 0.50)",
        "hover": "#E0ECF6",
        "border": "#C3D6E8",
        "border_subtle": "#D7E5F2",
        "stepper_bg": "#DCE8F4",
        "stepper_hover": "#C9DCEF",
        "stepper_border": "#9EBBD6",
        "stepper_text": "#152538",
        "accent": "#2167A6",
        "accent_hover": "#2D7BC0",
        "accent_pressed": "#174F82",
        "accent_text": "#FFFFFF",
        "accent_soft": "rgba(33, 103, 166, 0.10)",
        "accent_border_soft": "rgba(33, 103, 166, 0.38)",
        "text": "#142230",
        "text_secondary": "#3B5168",
        "muted": "#5D748B",
        "danger": "#C93842",
        "danger_hover": "#DC4A54",
        "danger_pressed": "#A82730",
        "danger_soft": "rgba(201, 56, 66, 0.09)",
        "danger_border": "rgba(201, 56, 66, 0.38)",
        "danger_text": "#AD2630",
        "success": "#1A8259",
        "warning": "#B06D16",
        "scroll_handle": "#B4CBE0",
        "scroll_hover": "#8EADCA",
        "disabled_text": "#8FA3B8",
        "drawer_bg": "rgba(244, 250, 255, 214)",
    },
}


def resolve_theme_name(theme_name: str | None) -> str:
    """Resolve an active theme key, migrating removed legacy solid keys cleanly."""
    key = (theme_name or "").strip()
    if key in THEMES:
        return key
    mapped = LEGACY_THEME_FALLBACKS.get(key, DEFAULT_THEME)
    return mapped if mapped in THEMES else DEFAULT_THEME


def get_theme_palette(theme_name: str) -> dict[str, str]:
    return THEMES[resolve_theme_name(theme_name)]


def _build_scrollbar_qss(p: dict[str, str]) -> str:
    return f"""
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 1px 2px 1px;
    }}
    QScrollBar::handle:vertical {{
        background: {p['scroll_handle']};
        min-height: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {p['scroll_hover']};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{
        height: 0px;
        background: none;
    }}
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 1px 2px 1px 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {p['scroll_handle']};
        min-width: 28px;
        border-radius: 4px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {p['scroll_hover']};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{
        width: 0px;
        background: none;
    }}
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
    }}
    """


def build_console_stylesheet(theme_name: str) -> str:
    resolved = resolve_theme_name(theme_name)
    p = THEMES[resolved]
    has_backdrop = bool(p.get("backdrop_kind"))
    central_bg = "transparent" if has_backdrop else p["bg"]
    panel_surf = p.get("panel_surface", p["panel"])
    card_surf = p.get("card_surface", p["card"])
    card_alt_surf = p.get("card_alt_surface", p["card_alt"])
    field_surf = p.get("field_surface", p["bg"])
    scroll_qss = _build_scrollbar_qss(p)
    chev_muted = _ensure_chevron_svg(p["muted"], f"{resolved}_muted")
    chev_accent = _ensure_chevron_svg(p["accent"], f"{resolved}_accent")
    down_arrow_qss = (
        f"image: url({chev_muted}); width: 12px; height: 12px;"
        if chev_muted
        else f"width: 0px; height: 0px; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid {p['muted']};"
    )
    down_arrow_hover_qss = (
        f"image: url({chev_accent});"
        if chev_accent
        else f"border-top: 5px solid {p['accent']};"
    )
    return f"""
    /* ---- Base & Typography (QWidget MUST precede QMainWindow/QDialog so bg is not overridden!) ---- */
    QWidget {{
        background-color: transparent;
        color: {p['text']};
        font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
        font-size: 13px;
    }}
    QMainWindow, QDialog {{
        background-color: {p['bg']};
        color: {p['text']};
    }}
    QWidget#centralRoot {{
        background-color: {central_bg};
        color: {p['text']};
    }}
    QMessageBox {{
        background-color: {p['panel']};
    }}
    QMessageBox QLabel {{
        color: {p['text']};
        background: transparent;
    }}
    QToolTip {{
        background-color: {p['panel']};
        color: {p['text']};
        border: 1px solid {p['accent_border_soft']};
        border-radius: 5px;
        padding: 5px 8px;
        font-size: 12px;
    }}

    /* ---- Masthead & Semantic Panels ---- */
    QFrame[masthead="true"] {{
        background-color: {panel_surf};
        border: 1px solid {p['border']};
        border-left: 3px solid {p['accent']};
        border-top-left-radius: 3px;
        border-bottom-left-radius: 3px;
        border-top-right-radius: 8px;
        border-bottom-right-radius: 8px;
    }}
    QFrame[toolbar_strip="true"] {{
        background-color: {card_surf};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
    }}
    QLabel[role="brand"] {{
        color: {p['text']};
        font-size: 15px;
        font-weight: bold;
    }}
    QLabel[role="section_title"] {{
        color: {p['text']};
        font-size: 13px;
        font-weight: bold;
    }}
    QLabel[role="secondary"] {{
        color: {p['text_secondary']};
        font-size: 12px;
    }}
    QLabel[role="muted"] {{
        color: {p['muted']};
        font-size: 12px;
    }}
    QLabel[role="hint"] {{
        color: {p['muted']};
        font-size: 11px;
    }}
    QLabel[role="accent_text"] {{
        color: {p['accent']};
        font-weight: bold;
        font-size: 12px;
    }}
    QLabel[watermark="true"] {{
        color: {p['accent']};
        font-size: 11px;
        font-weight: bold;
        padding: 3px 9px;
        background-color: {p['accent_soft']};
        border: 1px solid {p['accent_border_soft']};
        border-radius: 4px;
    }}

    /* ---- Main Navigation Tabs ---- */
    QTabWidget#mainTabs::pane {{
        border: 1px solid {p['border']};
        background-color: {panel_surf};
        border-radius: 8px;
        top: -1px;
    }}
    QTabWidget#mainTabs > QTabBar::tab {{
        background-color: transparent;
        color: {p['muted']};
        padding: 9px 20px;
        margin-right: 4px;
        border: 1px solid transparent;
        border-top: 2px solid transparent;
        border-bottom: none;
        border-top-left-radius: 7px;
        border-top-right-radius: 7px;
        font-weight: 600;
    }}
    QTabWidget#mainTabs > QTabBar::tab:hover:!selected {{
        background-color: {card_surf};
        color: {p['text']};
    }}
    QTabWidget#mainTabs > QTabBar::tab:selected {{
        background-color: {panel_surf};
        color: {p['accent']};
        border: 1px solid {p['border']};
        border-top: 2px solid {p['accent']};
        border-bottom: 1px solid {panel_surf};
        font-weight: bold;
    }}

    /* ---- Sub-Tabs (Text Tree / Voice Tree) ---- */
    QTabWidget[subtabs="true"]::pane {{
        border: 1px solid {p['border']};
        background-color: {field_surf};
        border-radius: 6px;
        top: -1px;
    }}
    QTabWidget[subtabs="true"] > QTabBar::tab {{
        background-color: {card_surf};
        color: {p['muted']};
        padding: 6px 14px;
        margin-right: 4px;
        border: 1px solid {p['border_subtle']};
        border-bottom: none;
        border-top-left-radius: 6px;
        border-top-right-radius: 6px;
        font-size: 12px;
        font-weight: 600;
    }}
    QTabWidget[subtabs="true"] > QTabBar::tab:hover:!selected {{
        background-color: {p['hover']};
        color: {p['text']};
    }}
    QTabWidget[subtabs="true"] > QTabBar::tab:selected {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['accent_border_soft']};
        border-bottom: 2px solid {p['accent']};
        font-weight: bold;
    }}

    /* ---- Buttons (General states MUST precede compact & stepper per cascade rules) ---- */
    QPushButton {{
        background-color: {card_surf};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 6px 14px;
        font-weight: 500;
    }}
    QPushButton:hover {{
        background-color: {p['hover']};
        border-color: {p['accent_border_soft']};
    }}
    QPushButton:pressed {{
        background-color: {p['bg']};
        border-color: {p['accent']};
        padding-top: 7px;
        padding-bottom: 5px;
    }}
    QPushButton:disabled {{
        background-color: {p['panel']};
        color: {p['disabled_text']};
        border: 1px solid {p['border_subtle']};
    }}
    QPushButton[primary="true"], QPushButton[accent="true"] {{
        background-color: {p['accent']};
        color: {p['accent_text']};
        border: 1px solid {p['accent']};
        font-weight: bold;
    }}
    QPushButton[primary="true"]:hover, QPushButton[accent="true"]:hover {{
        background-color: {p['accent_hover']};
        border-color: {p['accent_hover']};
    }}
    QPushButton[primary="true"]:pressed, QPushButton[accent="true"]:pressed {{
        background-color: {p['accent_pressed']};
        border-color: {p['accent_pressed']};
        padding-top: 7px;
        padding-bottom: 5px;
    }}
    QPushButton[primary="true"]:disabled, QPushButton[accent="true"]:disabled {{
        background-color: {p['panel']};
        color: {p['disabled_text']};
        border: 1px solid {p['border_subtle']};
    }}
    QPushButton[danger="true"] {{
        background-color: {p['danger']};
        color: #FFFFFF;
        border: 1px solid {p['danger']};
        font-weight: bold;
    }}
    QPushButton[danger="true"]:hover {{
        background-color: {p['danger_hover']};
        border-color: {p['danger_hover']};
    }}
    QPushButton[danger="true"]:pressed {{
        background-color: {p['danger_pressed']};
        border-color: {p['danger_pressed']};
        padding-top: 7px;
        padding-bottom: 5px;
    }}
    QPushButton[danger="true"]:disabled {{
        background-color: {p['panel']};
        color: {p['disabled_text']};
        border: 1px solid {p['border_subtle']};
    }}
    QPushButton[ghost_danger="true"] {{
        background-color: {p['danger_soft']};
        color: {p['danger_text']};
        border: 1px solid {p['danger_border']};
        font-weight: 500;
    }}
    QPushButton[ghost_danger="true"]:hover {{
        background-color: {p['danger']};
        color: #FFFFFF;
        border-color: {p['danger']};
    }}
    QPushButton[ghost_danger="true"]:pressed {{
        background-color: {p['danger_pressed']};
        color: #FFFFFF;
        border-color: {p['danger_pressed']};
        padding-top: 7px;
        padding-bottom: 5px;
    }}
    QPushButton[ghost_danger="true"]:disabled {{
        background-color: {p['panel']};
        color: {p['disabled_text']};
        border: 1px solid {p['border_subtle']};
    }}
    QPushButton[running="true"], QPushButton[running="true"]:disabled {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['accent']};
        font-weight: bold;
    }}
    QPushButton[compact="true"] {{
        padding: 3px 10px;
        min-height: 22px;
        border-radius: 5px;
        font-size: 12px;
    }}
    QPushButton[compact="true"]:pressed {{
        padding-top: 4px;
        padding-bottom: 2px;
    }}
    QPushButton[row_btn="true"] {{
        padding: 2px 5px;
        min-height: 22px;
        max-height: 26px;
        border-radius: 5px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton[row_btn="true"]:pressed {{
        padding-top: 3px;
        padding-bottom: 1px;
    }}
    QPushButton[row_btn="true"][ref_bound="true"] {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['accent_border_soft']};
        font-weight: 600;
    }}
    QPushButton[row_btn="true"][ref_bound="true"]:hover {{
        background-color: {p['hover']};
        border-color: {p['accent']};
    }}
    QPushButton[audition="true"] {{
        padding: 0px;
        min-width: 34px;
        max-width: 34px;
        min-height: 24px;
        max-height: 24px;
        border-radius: 5px;
        font-size: 13px;
    }}
    QPushButton[audition="true"]:pressed {{
        padding: 0px;
    }}
    QPushButton[audition="true"][playing="true"] {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['accent']};
        font-weight: bold;
    }}
    QPushButton[audition="true"][playing="true"]:hover {{
        background-color: {p['hover']};
        border-color: {p['accent_hover']};
    }}
    QPushButton[stepper="true"] {{
        background-color: {p['stepper_bg']};
        color: {p['stepper_text']};
        border: 1px solid {p['stepper_border']};
        border-radius: 4px;
        padding: 0px;
        font-size: 15px;
        font-weight: bold;
        min-width: 24px;
        max-width: 24px;
        min-height: 24px;
        max-height: 24px;
    }}
    QPushButton[stepper="true"]:hover {{
        background-color: {p['stepper_hover']};
        border-color: {p['accent']};
        color: {p['accent']};
    }}
    QPushButton[stepper="true"]:pressed {{
        background-color: {p['accent']};
        color: {p['accent_text']};
        border-color: {p['accent']};
        padding: 0px;
    }}

    /* ---- Inputs, Combos, Spinboxes ---- */
    QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
        background-color: {field_surf};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 5px 8px;
        selection-background-color: {p['accent']};
        selection-color: {p['accent_text']};
    }}
    QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
        border-color: {p['scroll_hover']};
    }}
    QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
        border: 1px solid {p['accent']};
        background-color: {p['panel']};
    }}
    QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        background-color: {p['panel']};
        color: {p['disabled_text']};
        border-color: {p['border_subtle']};
    }}
    QComboBox {{
        padding-right: 24px;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 22px;
        border-left: 1px solid {p['border_subtle']};
        border-top-right-radius: 6px;
        border-bottom-right-radius: 6px;
        background-color: {p['card']};
    }}
    QComboBox::drop-down:hover {{
        background-color: {p['hover']};
    }}
    QComboBox::down-arrow {{
        {down_arrow_qss}
    }}
    QComboBox::down-arrow:hover {{
        {down_arrow_hover_qss}
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['panel']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 4px;
        outline: 0;
        selection-background-color: {p['accent_soft']};
        selection-color: {p['accent']};
    }}
    QDoubleSpinBox[stepper_input="true"], QSpinBox[stepper_input="true"] {{
        background-color: {p['bg']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 4px;
        padding: 1px 2px;
        font-weight: bold;
    }}

    /* ---- Plain Text / Terminal Logs ---- */
    QPlainTextEdit {{
        background-color: {field_surf};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        padding: 6px 8px;
        selection-background-color: {p['accent']};
        selection-color: {p['accent_text']};
    }}
    QPlainTextEdit[terminal="true"] {{
        font-family: "Cascadia Mono", Consolas, "Microsoft YaHei UI", monospace;
        font-size: 12px;
        color: {p['text_secondary']};
        background-color: {field_surf};
        border: 1px solid {p['border_subtle']};
        border-radius: 6px;
    }}

    /* ---- Trees & Tables ---- */
    QTreeWidget, QTableWidget {{
        background-color: {field_surf};
        alternate-background-color: {card_alt_surf};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 6px;
        gridline-color: {p['border_subtle']};
        outline: 0;
        padding: 2px;
    }}
    QTreeWidget::item {{
        padding: 4px 4px;
        border-radius: 4px;
        min-height: 22px;
    }}
    QTreeWidget::item:hover, QTableWidget::item:hover {{
        background-color: {p['hover']};
    }}
    QTreeWidget::item:selected, QTableWidget::item:selected {{
        background-color: {p['accent_soft']};
        color: {p['text']};
    }}
    QTableWidget::item {{
        padding: 3px 6px;
    }}
    QTableCornerButton::section {{
        background-color: {panel_surf};
        border: none;
        border-bottom: 1px solid {p['border']};
    }}
    QHeaderView::section {{
        background-color: {panel_surf};
        color: {p['text_secondary']};
        font-weight: 600;
        font-size: 12px;
        border: none;
        border-right: 1px solid {p['border_subtle']};
        border-bottom: 1px solid {p['border']};
        padding: 6px 8px;
    }}
    QHeaderView::section:last {{
        border-right: none;
    }}

    /* ---- Splitter & Sliders & Progress ---- */
    QSplitter::handle {{
        background-color: {p['border_subtle']};
        border-radius: 2px;
        margin: 4px 2px;
    }}
    QSplitter::handle:horizontal {{
        width: 3px;
    }}
    QSplitter::handle:hover {{
        background-color: {p['accent']};
    }}
    QProgressBar {{
        border: 1px solid {p['border']};
        border-radius: 4px;
        text-align: center;
        background-color: {p['bg']};
        color: {p['text']};
        font-size: 11px;
        max-height: 9px;
        min-height: 9px;
    }}
    QProgressBar::chunk {{
        background-color: {p['accent']};
        border-radius: 3px;
    }}
    QSlider::groove:horizontal {{
        height: 6px;
        background: {p['bg']};
        border: 1px solid {p['border']};
        border-radius: 3px;
    }}
    QSlider::sub-page:horizontal {{
        background: {p['accent']};
        border-radius: 3px;
    }}
    QSlider::handle:horizontal {{
        background: {p['text']};
        border: 2px solid {p['accent']};
        width: 14px;
        height: 14px;
        margin: -5px 0;
        border-radius: 8px;
    }}
    QSlider::handle:horizontal:hover {{
        background: {p['accent_hover']};
    }}

    /* ---- Cards, Radios, Checkboxes ---- */
    QFrame[card="true"] {{
        background-color: {card_surf};
        border: 1px solid {p['border']};
        border-radius: 8px;
    }}
    QFrame[card="true"]:hover {{
        border-color: {p['scroll_hover']};
    }}
    QFrame[card="true"][selected="true"] {{
        background-color: {card_surf};
        border: 1px solid {p['accent']};
        border-left: 4px solid {p['accent']};
        border-top-left-radius: 3px;
        border-bottom-left-radius: 3px;
        border-top-right-radius: 8px;
        border-bottom-right-radius: 8px;
    }}
    QFrame[card="true"] QLabel, QFrame[card="true"] QRadioButton {{
        background-color: transparent;
    }}
    QRadioButton {{
        spacing: 8px;
        font-weight: bold;
        color: {p['text']};
    }}
    QRadioButton::indicator {{
        width: 16px;
        height: 16px;
        border-radius: 9px;
        border: 2px solid {p['muted']};
        background-color: {p['bg']};
    }}
    QRadioButton::indicator:hover {{
        border-color: {p['accent']};
    }}
    QRadioButton::indicator:checked {{
        border: 2px solid {p['accent']};
        background-color: {p['accent']};
    }}
    QCheckBox {{
        spacing: 6px;
    }}
    QCheckBox::indicator, QTreeWidget::indicator, QTableWidget::indicator {{
        width: 15px;
        height: 15px;
        border-radius: 3px;
        border: 1px solid {p['stepper_border']};
        background-color: {p['bg']};
    }}
    QCheckBox::indicator:hover, QTreeWidget::indicator:hover, QTableWidget::indicator:hover {{
        border-color: {p['accent']};
    }}
    QCheckBox::indicator:checked, QTreeWidget::indicator:checked, QTableWidget::indicator:checked {{
        border-color: {p['accent']};
        background-color: {p['accent']};
    }}
    QTreeWidget::indicator:indeterminate {{
        border-color: {p['accent']};
        background-color: {p['stepper_bg']};
    }}

    /* ---- Context Menus ---- */
    QMenu {{
        background-color: {p['panel']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 7px;
        padding: 5px;
    }}
    QMenu::item {{
        padding: 6px 20px;
        border-radius: 5px;
    }}
    QMenu::item:selected {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
    }}
    QMenu::item:disabled {{
        color: {p['disabled_text']};
    }}
    QMenu::separator {{
        height: 1px;
        background: {p['border_subtle']};
        margin: 5px 8px;
    }}

    {scroll_qss}
    """


def build_drawer_stylesheet(theme_name: str) -> str:
    """Dedicated stylesheet for the translucent foreground ReviewDrawer."""
    resolved = resolve_theme_name(theme_name)
    p = THEMES[resolved]
    card_surf = p.get("card_surface", p["card"])
    scroll_qss = _build_scrollbar_qss(p)
    chev_muted = _ensure_chevron_svg(p["muted"], f"{resolved}_muted")
    drawer_arrow_qss = (
        f"image: url({chev_muted}); width: 12px; height: 12px;"
        if chev_muted
        else f"width: 0px; height: 0px; border-left: 4px solid transparent; border-right: 4px solid transparent; border-top: 5px solid {p['muted']};"
    )
    return f"""
    #drawerFrame {{
        background-color: {p['drawer_bg']};
        border: 1px solid {p['accent_border_soft']};
        border-top: 2px solid {p['accent']};
        border-radius: 10px;
    }}
    QLabel {{
        color: {p['text']};
        background: transparent;
        font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
    }}
    QLabel[review_speaker="true"] {{
        color: {p['accent']};
        font-weight: bold;
        font-size: 12px;
        border: none;
    }}
    QLabel[review_body="true"] {{
        color: {p['text']};
        font-size: 12px;
        border: none;
    }}
    QPushButton {{
        background-color: {p['card']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 5px;
        padding: 4px 10px;
        font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
        font-size: 12px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        background-color: {p['hover']};
        border-color: {p['accent']};
    }}
    QPushButton[primary="true"] {{
        background-color: {p['accent']};
        color: {p['accent_text']};
        border-color: {p['accent']};
        font-weight: bold;
    }}
    QPushButton[primary="true"]:hover {{
        background-color: {p['accent_hover']};
        border-color: {p['accent_hover']};
    }}
    QPushButton[active="true"] {{
        background-color: {p['danger_soft']};
        color: {p['danger_text']};
        border-color: {p['danger_border']};
        font-weight: bold;
    }}
    QPushButton[active="true"]:hover {{
        background-color: {p['danger']};
        color: #FFFFFF;
        border-color: {p['danger']};
    }}
    QPushButton[replay="true"] {{
        background-color: {p['accent_soft']};
        color: {p['accent']};
        border: 1px solid {p['accent_border_soft']};
        border-radius: 14px;
        padding: 0px;
        font-size: 12px;
    }}
    QPushButton[replay="true"]:hover {{
        background-color: {p['accent']};
        color: {p['accent_text']};
        border-color: {p['accent']};
    }}
    QPushButton[replay="true"]:disabled {{
        background-color: {p['panel']};
        color: {p['disabled_text']};
        border-color: {p['border_subtle']};
    }}
    QComboBox {{
        background-color: {p['card']};
        color: {p['text']};
        border: 1px solid {p['border']};
        border-radius: 5px;
        padding: 4px 22px 4px 8px;
        font-family: "Microsoft YaHei UI", "Segoe UI", sans-serif;
        font-size: 12px;
    }}
    QComboBox:hover {{
        border-color: {p['accent_border_soft']};
    }}
    QComboBox::drop-down {{
        border: none;
        width: 20px;
    }}
    QComboBox::down-arrow {{
        {drawer_arrow_qss}
    }}
    QComboBox QAbstractItemView {{
        background-color: {p['panel']};
        color: {p['text']};
        border: 1px solid {p['border']};
        selection-background-color: {p['accent_soft']};
        selection-color: {p['accent']};
    }}
    QScrollArea, QScrollArea > QWidget > QWidget {{
        background: transparent;
    }}
    QFrame[review_card="true"] {{
        background-color: {card_surf};
        border: 1px solid {p['border_subtle']};
        border-left: 3px solid {p['accent_border_soft']};
        border-top-left-radius: 2px;
        border-bottom-left-radius: 2px;
        border-top-right-radius: 6px;
        border-bottom-right-radius: 6px;
    }}
    QFrame[review_card="true"]:hover {{
        border-color: {p['border']};
        border-left: 3px solid {p['accent']};
        background-color: {p['hover']};
    }}
    {scroll_qss}
    """
