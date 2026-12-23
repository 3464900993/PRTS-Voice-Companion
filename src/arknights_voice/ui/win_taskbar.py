"""Windows taskbar JumpList / Relaunch identity helper (Win32 SHGetPropertyStoreForWindow).

Sets PKEY_AppUserModel_ID, RelaunchDisplayNameResource, RelaunchIconResource, and
RelaunchCommand on the main window HWND so Windows 10/11 taskbar right-click menus
and 'Pin to taskbar' display 'PRTS 语音伴随引擎' and our custom icon instead of 'Python'.
"""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from pathlib import Path
import sys


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [
        ("fmtid", _GUID),
        ("pid", wintypes.DWORD),
    ]


class _PROPVARIANT_WSTR(ctypes.Structure):
    """PROPVARIANT layout for VT_LPWSTR (24 bytes on 64-bit, 16 bytes on 32-bit)."""

    _fields_ = [
        ("vt", wintypes.WORD),
        ("wReserved1", wintypes.WORD),
        ("wReserved2", wintypes.WORD),
        ("wReserved3", wintypes.WORD),
        ("pwszVal", ctypes.c_wchar_p),
        ("_pad", ctypes.c_void_p),
    ]


_VT_LPWSTR = 31

# IID_IPropertyStore = {886D8EEB-8CF2-4446-8D02-CDBA1DBDCF99}
_IID_IPROPERTYSTORE = _GUID(
    0x886D8EEB,
    0x8CF2,
    0x4446,
    (ctypes.c_ubyte * 8)(0x8D, 0x02, 0xCD, 0xBA, 0x1D, 0xBD, 0xCF, 0x99),
)

# FMTID_AppUserModel = {9F4C2855-9F79-4B39-A8D0-E1D42DE1D5F3}
_FMTID_APPUSERMODEL = _GUID(
    0x9F4C2855,
    0x9F79,
    0x4B39,
    (ctypes.c_ubyte * 8)(0xA8, 0xD0, 0xE1, 0xD4, 0x2D, 0xE1, 0xD5, 0xF3),
)

_PKEY_RELAUNCH_COMMAND = _PROPERTYKEY(_FMTID_APPUSERMODEL, 2)
_PKEY_RELAUNCH_ICON = _PROPERTYKEY(_FMTID_APPUSERMODEL, 3)
_PKEY_RELAUNCH_DISPLAY_NAME = _PROPERTYKEY(_FMTID_APPUSERMODEL, 4)
_PKEY_APPUSERMODEL_ID = _PROPERTYKEY(_FMTID_APPUSERMODEL, 5)


def set_process_app_user_model_id(app_id: str = "PRTS.ArknightsVoiceCompanion") -> bool:
    """Register an explicit process AppUserModelID before creating Qt windows."""
    if sys.platform != "win32":
        return False
    try:
        fn = ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID
        fn.argtypes = [ctypes.c_wchar_p]
        fn.restype = ctypes.c_long
        hr = fn(app_id)
        return hr >= 0
    except Exception:
        return False


def build_relaunch_command(workbench_dir: Path) -> str:
    """Build the relaunch command line pointing to pythonw.exe + run_app.py (fallback to sys.executable)."""
    run_app = (workbench_dir / "run_app.py").resolve()
    pyw = (workbench_dir / ".venv-main" / "Scripts" / "pythonw.exe").resolve()
    exe = pyw if pyw.is_file() else Path(sys.executable).resolve()
    if run_app.is_file():
        return f'"{exe}" "{run_app}"'
    return f'"{exe}"'


def apply_window_taskbar_identity(
    hwnd: int,
    *,
    app_id: str = "PRTS.ArknightsVoiceCompanion",
    display_name: str = "PRTS 语音伴随引擎",
    icon_path: Path | None = None,
    relaunch_command: str = "",
) -> bool:
    """Apply Windows Shell AppUserModel relaunch properties directly onto a window HWND."""
    if sys.platform != "win32" or not hwnd:
        return False
    try:
        shell32 = ctypes.windll.shell32
        get_store = shell32.SHGetPropertyStoreForWindow
        get_store.argtypes = [wintypes.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
        get_store.restype = ctypes.c_long

        store_ptr = ctypes.c_void_p()
        hr = get_store(wintypes.HWND(hwnd), ctypes.byref(_IID_IPROPERTYSTORE), ctypes.byref(store_ptr))
        if hr < 0 or not store_ptr.value:
            return False

        # IPropertyStore vtable: [0]=QI, [1]=AddRef, [2]=Release, [6]=SetValue, [7]=Commit
        vtable = ctypes.cast(store_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
        release_fn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vtable[2])
        set_value_fn = ctypes.WINFUNCTYPE(
            ctypes.c_long,
            ctypes.c_void_p,
            ctypes.POINTER(_PROPERTYKEY),
            ctypes.POINTER(_PROPVARIANT_WSTR),
        )(vtable[6])
        commit_fn = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p)(vtable[7])

        try:
            props: list[tuple[_PROPERTYKEY, str]] = [
                (_PKEY_APPUSERMODEL_ID, app_id),
                (_PKEY_RELAUNCH_DISPLAY_NAME, display_name),
            ]
            if icon_path is not None and icon_path.is_file():
                props.append((_PKEY_RELAUNCH_ICON, f"{icon_path.resolve()},0"))
            if relaunch_command:
                props.append((_PKEY_RELAUNCH_COMMAND, relaunch_command))

            for pkey, val in props:
                pv = _PROPVARIANT_WSTR(vt=_VT_LPWSTR, pwszVal=val)
                res = set_value_fn(store_ptr, ctypes.byref(pkey), ctypes.byref(pv))
                if res < 0:
                    return False
            commit_fn(store_ptr)
            return True
        finally:
            release_fn(store_ptr)
    except Exception:
        return False
