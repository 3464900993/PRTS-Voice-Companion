"""Screen/window capture, 16:9 black-bar cropping, and video replay source (Spec §5.1, Appendix B.1)."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import sys
from typing import Iterator

import cv2
import numpy as np


def extract_content_16_9(frame_bgr: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Return (16:9 cropped BGR frame, (x0, y0, w, h)) without clipping dark dialogue gradients.

    Verified empirically in Appendix B.1:
    - PC 1920x1080 / 1918x1078 (|aspect - 16/9| <= 0.025): keep full frame.
    - Mobile/ultrawide (aspect > 16/9, e.g. 3200x1440): center-crop pillarbox to 16:9 (2560x1440).
    - Taller monitors (aspect < 16/9, e.g. 16:10 / 4:3): center-crop letterbox to 16:9.
    """
    h, w = frame_bgr.shape[:2]
    if h <= 0 or w <= 0:
        return frame_bgr, (0, 0, w, h)
    aspect = w / float(h)
    target = 16.0 / 9.0
    if abs(aspect - target) <= 0.025:
        return frame_bgr, (0, 0, w, h)
    if aspect > target:
        cw = int(round(h * target))
        x0 = max(0, (w - cw) // 2)
        return frame_bgr[:, x0 : x0 + cw], (x0, 0, cw, h)
    ch = int(round(w / target))
    y0 = max(0, (h - ch) // 2)
    return frame_bgr[y0 : y0 + ch, :], (0, y0, w, ch)


def imread_unicode(path: Path | str) -> np.ndarray:
    """Read image from Unicode/Chinese path on Windows reliably."""
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Failed to read image: {path}")
    return img


_EXCLUDED_WINDOW_CLASSES = frozenset({
    "chrome_widgetwin_1",
    "chrome_widgetwin_0",
    "mozillawindowclass",
    "cabinetwclass",
    "explorewclass",
    "progman",
    "workerw",
    "shell_traywnd",
    "notepad",
    "consolewindowclass",
    "cascadia_hosting_window_class",
    "applicationframewindow",
})

_EXACT_GAME_TITLES = frozenset({"明日方舟", "arknights"})
_EMULATOR_KEYWORDS = ("mumu", "雷电", "bluestacks", "夜神", "scrcpy")
_GAME_EXE_NAMES = frozenset({
    "arknights.exe",
    "mumuplayer.exe",
    "mumunxmain.exe",
    "dnplayer.exe",
    "hd-player.exe",
    "nox.exe",
    "scrcpy.exe",
})


def _get_window_pid(hwnd: int) -> int:
    pid = wintypes.DWORD(0)
    ctypes.windll.user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def _get_window_class(hwnd: int) -> str:
    buf = ctypes.create_unicode_buffer(256)
    ctypes.windll.user32.GetClassNameW(hwnd, buf, 256)
    return buf.value.strip().lower()


def _get_process_exe_name(pid: int) -> str:
    if pid <= 0 or sys.platform != "win32":
        return ""
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.QueryFullProcessImageNameW.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        wintypes.LPWSTR,
        ctypes.POINTER(wintypes.DWORD),
    ]
    kernel32.QueryFullProcessImageNameW.restype = wintypes.BOOL
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ""
    try:
        buf = ctypes.create_unicode_buffer(1024)
        size = wintypes.DWORD(1024)
        if kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
            return Path(buf.value).name.lower()
        return ""
    finally:
        kernel32.CloseHandle(handle)


def _is_game_window_in_foreground(game_hwnd: int, own_pid: int) -> bool:
    """Return True only if game_hwnd is foreground, or our overlay is focused directly over it."""
    user32 = ctypes.windll.user32
    fg_hwnd = user32.GetForegroundWindow()
    if not fg_hwnd:
        return False
    if fg_hwnd == game_hwnd:
        return True
    # Also allow child/owned windows of the game process (e.g. emulator render child hwnd)
    if _get_window_pid(fg_hwnd) == _get_window_pid(game_hwnd):
        return True
    # If the user clicked our own floating orb / review drawer (same PID as this app),
    # allow ONLY when game_hwnd is still visible immediately beneath non-our-app topmost windows.
    if _get_window_pid(fg_hwnd) == own_pid:
        GW_HWNDNEXT = 2
        GWL_EXSTYLE = -20
        WS_EX_TOPMOST = 0x00000008
        cur = user32.GetTopWindow(0)
        while cur:
            if cur == game_hwnd:
                return True
            if user32.IsWindowVisible(cur) and not user32.IsIconic(cur):
                pid = _get_window_pid(cur)
                ex_style = user32.GetWindowLongW(cur, GWL_EXSTYLE)
                # Ignore our own windows and tiny/topmost overlay tools; any normal app covering game stops capture
                if pid != own_pid and not (ex_style & WS_EX_TOPMOST):
                    rect = wintypes.RECT()
                    if user32.GetClientRect(cur, ctypes.byref(rect)):
                        if (rect.right - rect.left) >= 320 and (rect.bottom - rect.top) >= 240:
                            return False
            cur = user32.GetWindow(cur, GW_HWNDNEXT)
    return False


def find_game_window_rect(require_foreground: bool = True) -> dict[str, int] | None:
    """Find visible, non-minimized Arknights / emulator window rect on Windows (zero injection).

    Strictly excludes browsers, Explorer, terminals, and this app's own windows.
    When require_foreground=True, returns None if the game is closed, minimized, or behind other apps.
    """
    if sys.platform != "win32":
        return None
    user32 = ctypes.windll.user32
    own_pid = os.getpid()
    found: list[tuple[int, dict[str, int]]] = []

    EnumWindowsProc = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
            return True
        pid = _get_window_pid(hwnd)
        if pid == own_pid:
            return True
        cls_name = _get_window_class(hwnd)
        if cls_name in _EXCLUDED_WINDOW_CLASSES:
            return True

        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        title_l = title.lower()

        is_exact_arknights = title_l in _EXACT_GAME_TITLES
        is_emulator_title = any(kw in title_l for kw in _EMULATOR_KEYWORDS)
        exe_name = _get_process_exe_name(pid) if (is_exact_arknights or is_emulator_title or "明日方舟" in title_l) else ""
        is_known_exe = exe_name in _GAME_EXE_NAMES

        if not (is_exact_arknights or is_known_exe or is_emulator_title):
            return True

        rect = wintypes.RECT()
        if user32.GetClientRect(hwnd, ctypes.byref(rect)):
            w = rect.right - rect.left
            h = rect.bottom - rect.top
            if w >= 640 and h >= 360:
                pt = wintypes.POINT(0, 0)
                user32.ClientToScreen(hwnd, ctypes.byref(pt))
                found.append((hwnd, {"left": pt.x, "top": pt.y, "width": w, "height": h}))
                return False
        return True

    user32.EnumWindows(EnumWindowsProc(_callback), 0)
    if not found:
        return None
    hwnd, region = found[0]
    if require_foreground and not _is_game_window_in_foreground(hwnd, own_pid):
        return None
    return region


def get_cursor_pos_screen() -> tuple[int, int] | None:
    """Read-only Windows GetCursorPos query (NOT a mouse hook; zero anti-cheat intrusion)."""
    if sys.platform != "win32":
        return None
    pt = wintypes.POINT()
    if ctypes.windll.user32.GetCursorPos(ctypes.byref(pt)):
        return int(pt.x), int(pt.y)
    return None


def map_screen_point_to_content_norm(
    screen_xy: tuple[int, int] | None,
    window_region: dict[str, int] | None,
    content_box: tuple[int, int, int, int],
) -> tuple[float, float] | None:
    """Map desktop screen coordinates into normalized [0, 1] x [0, 1] 16:9 content coordinates."""
    if screen_xy is None or window_region is None:
        return None
    cx, cy = screen_xy
    x0, y0, cw, ch = content_box
    if cw <= 0 or ch <= 0:
        return None
    rx = cx - window_region["left"] - x0
    ry = cy - window_region["top"] - y0
    if 0 <= rx <= cw and 0 <= ry <= ch:
        return rx / float(cw), ry / float(ch)
    return None


class ScreenCapturer:
    """Standard OS game-window capturer via mss (non-invasive, NEVER falls back to desktop)."""

    def __init__(
        self,
        monitor_index: int = 1,
        auto_find_game_window: bool = True,
        require_foreground: bool = True,
    ) -> None:
        self.monitor_index = monitor_index
        self.auto_find_game_window = auto_find_game_window
        self.require_foreground = require_foreground
        self.last_region: dict[str, int] | None = None
        self._sct = None

    def _ensure_sct(self):
        if self._sct is None:
            import mss

            self._sct = mss.mss()
        return self._sct

    def grab_with_region(self) -> tuple[np.ndarray, dict[str, int]] | None:
        """Capture foreground Arknights game window and return (bgr_frame, screen_region)."""
        if self.auto_find_game_window:
            region = find_game_window_rect(require_foreground=self.require_foreground)
            if region is None:
                self.last_region = None
                return None
        else:
            sct = self._ensure_sct()
            monitors = sct.monitors
            idx = self.monitor_index if 0 <= self.monitor_index < len(monitors) else 1
            mon = monitors[idx]
            region = {"left": mon["left"], "top": mon["top"], "width": mon["width"], "height": mon["height"]}

        self.last_region = region
        sct = self._ensure_sct()
        raw = np.asarray(sct.grab(region), dtype=np.uint8)
        return raw[:, :, :3].copy(), region

    def grab(self) -> np.ndarray | None:
        """Capture foreground Arknights game window as BGR array, or return None if unavailable.

        CRITICAL: Never falls back to full desktop monitor when the game exits or is unfocused.
        """
        pair = self.grab_with_region()
        return pair[0] if pair is not None else None

    def close(self) -> None:
        if self._sct is not None:
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = None


class VideoFrameSource:
    """Offline video replay source yielding (timestamp_s, bgr_frame) for automated regression."""

    def __init__(self, video_path: Path | str) -> None:
        self.video_path = Path(video_path)

    def iter_frames(
        self,
        start_s: float = 0.0,
        end_s: float | None = None,
        stride: int = 1,
    ) -> Iterator[tuple[float, np.ndarray]]:
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {self.video_path}")
        try:
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                t = idx / fps
                if end_s is not None and t > end_s:
                    break
                if t >= start_s and (idx % max(1, stride) == 0):
                    yield t, frame
                idx += 1
        finally:
            cap.release()
