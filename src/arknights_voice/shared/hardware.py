"""Automatic GPU hardware probe (Windows DXGI + nvidia-smi) and compute backend selector (Spec §10.2)."""
from __future__ import annotations

import ctypes
from ctypes import wintypes
from dataclasses import asdict, dataclass, field
import re
import subprocess
import sys


_VENDOR_MAP = {
    0x10DE: "nvidia",
    0x1002: "amd",
    0x1022: "amd",
    0x8086: "intel",
    0x1414: "microsoft",
}


@dataclass(slots=True)
class GpuAdapterInfo:
    name: str
    vendor: str  # "nvidia" | "amd" | "intel" | "other"
    vendor_id: int = 0
    vram_total_mb: int = 0
    vram_free_mb: int = 0
    driver_version: str = ""
    cuda_version: str = ""
    is_discrete: bool = False


@dataclass(slots=True)
class HardwareProfile:
    gpus: list[GpuAdapterInfo] = field(default_factory=list)
    primary_gpu: GpuAdapterInfo | None = None
    recommended_device: str = "cpu"  # "cuda" | "directml" | "cpu"
    recommended_cuda_tag: str = ""   # e.g. "cu126", "cu118", ""
    summary: str = "CPU 模式（未检测到独立显卡）"

    def to_dict(self) -> dict:
        return {
            "gpus": [asdict(g) for g in self.gpus],
            "primary_gpu": asdict(self.primary_gpu) if self.primary_gpu else None,
            "recommended_device": self.recommended_device,
            "recommended_cuda_tag": self.recommended_cuda_tag,
            "summary": self.summary,
        }


# ---------------- Windows DXGI Native Enumeration ----------------

class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wintypes.DWORD),
        ("Data2", wintypes.WORD),
        ("Data3", wintypes.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _LUID(ctypes.Structure):
    _fields_ = [
        ("LowPart", wintypes.DWORD),
        ("HighPart", wintypes.LONG),
    ]


class _DXGI_ADAPTER_DESC1(ctypes.Structure):
    _fields_ = [
        ("Description", ctypes.c_wchar * 128),
        ("VendorId", ctypes.c_uint),
        ("DeviceId", ctypes.c_uint),
        ("SubSysId", ctypes.c_uint),
        ("Revision", ctypes.c_uint),
        ("DedicatedVideoMemory", ctypes.c_size_t),
        ("DedicatedSystemMemory", ctypes.c_size_t),
        ("SharedSystemMemory", ctypes.c_size_t),
        ("AdapterLuid", _LUID),
        ("Flags", ctypes.c_uint),
    ]


def _enum_dxgi_gpus() -> list[GpuAdapterInfo]:
    """Enumerate all hardware GPUs via native Windows dxgi.dll (zero WMI/subprocess dependency)."""
    if sys.platform != "win32":
        return []
    try:
        dxgi = ctypes.windll.dxgi
        # IID_IDXGIFactory1 = {770aae78-f26f-4dba-a829-253c83d1b387}
        iid = _GUID(
            0x770AAE78,
            0xF26F,
            0x4DBA,
            (ctypes.c_ubyte * 8)(0xA8, 0x29, 0x25, 0x3C, 0x83, 0xD1, 0xB3, 0x87),
        )
        factory_ptr = ctypes.c_void_p()
        hr = dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(factory_ptr))
        if hr != 0 or not factory_ptr.value:
            return []

        # COM vtable helpers:
        # IUnknown: [0]=QueryInterface, [1]=AddRef, [2]=Release
        # IDXGIFactory1: [12]=EnumAdapters1(this, idx, &adapter)
        # IDXGIAdapter1: [10]=GetDesc1(this, &desc1)
        def _vtable(obj_ptr: ctypes.c_void_p):
            return ctypes.cast(
                ctypes.cast(obj_ptr, ctypes.POINTER(ctypes.c_void_p)).contents.value,
                ctypes.POINTER(ctypes.c_void_p),
            )

        ReleaseFn = ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)
        EnumAdapters1Fn = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)
        )
        GetDesc1Fn = ctypes.WINFUNCTYPE(
            ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(_DXGI_ADAPTER_DESC1)
        )

        f_vt = _vtable(factory_ptr)
        enum_adapters1 = EnumAdapters1Fn(f_vt[12])
        release_factory = ReleaseFn(f_vt[2])

        DXGI_ADAPTER_FLAG_SOFTWARE = 0x2
        adapters: list[GpuAdapterInfo] = []
        seen_names: set[tuple[str, int]] = set()
        idx = 0
        try:
            while idx < 16:
                adapter_ptr = ctypes.c_void_p()
                res = enum_adapters1(factory_ptr, idx, ctypes.byref(adapter_ptr))
                if res != 0 or not adapter_ptr.value:
                    break
                a_vt = _vtable(adapter_ptr)
                get_desc1 = GetDesc1Fn(a_vt[10])
                release_adapter = ReleaseFn(a_vt[2])
                try:
                    desc = _DXGI_ADAPTER_DESC1()
                    if get_desc1(adapter_ptr, ctypes.byref(desc)) == 0:
                        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE:
                            idx += 1
                            continue
                        name = desc.Description.strip()
                        vendor = _VENDOR_MAP.get(desc.VendorId, "other")
                        if vendor == "microsoft" or "basic render" in name.lower():
                            idx += 1
                            continue
                        vram_mb = int(desc.DedicatedVideoMemory // (1024 * 1024))
                        key = (name, vram_mb)
                        if key not in seen_names:
                            seen_names.add(key)
                            adapters.append(
                                GpuAdapterInfo(
                                    name=name,
                                    vendor=vendor,
                                    vendor_id=int(desc.VendorId),
                                    vram_total_mb=vram_mb,
                                    is_discrete=(vram_mb >= 1024 and vendor in ("nvidia", "amd", "intel")),
                                )
                            )
                finally:
                    release_adapter(adapter_ptr)
                idx += 1
        finally:
            release_factory(factory_ptr)
        return adapters
    except Exception:
        return []


def _query_nvidia_smi() -> list[GpuAdapterInfo]:
    """Query nvidia-smi for exact NVIDIA GPU name, driver, CUDA version, and free/total VRAM."""
    creationflags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=creationflags,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
    except Exception:
        return []

    cuda_ver = ""
    try:
        hdr = subprocess.run(
            ["nvidia-smi"],
            capture_output=True,
            text=True,
            timeout=4.0,
            creationflags=creationflags,
        )
        m = re.search(r"CUDA(?:\s+UMD)?\s+Version:\s*([0-9]+\.[0-9]+)", hdr.stdout)
        if m:
            cuda_ver = m.group(1)
    except Exception:
        pass

    results: list[GpuAdapterInfo] = []
    for line in proc.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 4:
            continue
        name = parts[0]
        driver = parts[1]
        try:
            total_mb = int(float(parts[2]))
            free_mb = int(float(parts[3]))
        except ValueError:
            total_mb, free_mb = 0, 0
        results.append(
            GpuAdapterInfo(
                name=name,
                vendor="nvidia",
                vendor_id=0x10DE,
                vram_total_mb=total_mb,
                vram_free_mb=free_mb,
                driver_version=driver,
                cuda_version=cuda_ver,
                is_discrete=True,
            )
        )
    return results


def _parse_version_tuple(ver: str) -> tuple[int, int]:
    try:
        parts = ver.strip().split(".")
        return int(parts[0]), int(parts[1]) if len(parts) > 1 else 0
    except Exception:
        return (0, 0)


def probe_hardware() -> HardwareProfile:
    """Detect all installed GPUs and choose optimal compute backend with graceful fallback rules."""
    dxgi_gpus = _enum_dxgi_gpus()
    nv_gpus = _query_nvidia_smi()

    # Merge NVIDIA-SMI rich metrics into DXGI list (or use NV list directly if DXGI unavailable)
    merged: list[GpuAdapterInfo] = []
    used_nv: set[int] = set()
    for g in dxgi_gpus:
        if g.vendor == "nvidia" and nv_gpus:
            matched_idx = None
            for idx, nv in enumerate(nv_gpus):
                if idx not in used_nv and (nv.name.lower() in g.name.lower() or g.name.lower() in nv.name.lower()):
                    matched_idx = idx
                    break
            if matched_idx is None:
                for idx in range(len(nv_gpus)):
                    if idx not in used_nv:
                        matched_idx = idx
                        break
            if matched_idx is not None:
                nv = nv_gpus[matched_idx]
                used_nv.add(matched_idx)
                g.name = nv.name
                g.vram_total_mb = nv.vram_total_mb or g.vram_total_mb
                g.vram_free_mb = nv.vram_free_mb
                g.driver_version = nv.driver_version
                g.cuda_version = nv.cuda_version
                g.is_discrete = True
        merged.append(g)

    for idx, nv in enumerate(nv_gpus):
        if idx not in used_nv:
            merged.append(nv)

    # Sort best GPU first: discrete NVIDIA -> other discrete -> highest VRAM
    def _rank(gpu: GpuAdapterInfo) -> tuple[int, int, int]:
        vendor_score = 3 if gpu.vendor == "nvidia" else (2 if gpu.vendor in ("amd", "intel") and gpu.is_discrete else 1)
        return (1 if gpu.is_discrete else 0, vendor_score, gpu.vram_total_mb)

    merged.sort(key=_rank, reverse=True)
    primary = merged[0] if merged else None

    if primary is None:
        return HardwareProfile(
            gpus=[],
            primary_gpu=None,
            recommended_device="cpu",
            recommended_cuda_tag="",
            summary="未检测到独立显卡 · 自动使用 CPU 模式",
        )

    if primary.vendor == "nvidia" and primary.vram_total_mb >= 1536:
        cuda_ver = _parse_version_tuple(primary.cuda_version)
        if cuda_ver >= (12, 1) or cuda_ver == (0, 0):
            cuda_tag = "cu126"
        elif cuda_ver >= (11, 8):
            cuda_tag = "cu118"
        else:
            cuda_tag = ""

        if cuda_tag:
            vram_gb = primary.vram_total_mb / 1024.0
            cuda_txt = f"CUDA {primary.cuda_version}" if primary.cuda_version else "CUDA"
            return HardwareProfile(
                gpus=merged,
                primary_gpu=primary,
                recommended_device="cuda",
                recommended_cuda_tag=cuda_tag,
                summary=f"检测到显卡: {primary.name} ({vram_gb:.1f}GB, 驱动 {primary.driver_version or '未知'}, {cuda_txt}) · 自动启用 GPU 加速",
            )

    if primary.is_discrete and primary.vendor in ("amd", "intel") and primary.vram_total_mb >= 2048:
        vram_gb = primary.vram_total_mb / 1024.0
        return HardwareProfile(
            gpus=merged,
            primary_gpu=primary,
            recommended_device="directml",
            recommended_cuda_tag="",
            summary=f"检测到显卡: {primary.name} ({vram_gb:.1f}GB, {primary.vendor.upper()}) · 非 CUDA 显卡，优先 DirectML/回退 CPU",
        )

    vram_gb = primary.vram_total_mb / 1024.0
    return HardwareProfile(
        gpus=merged,
        primary_gpu=primary,
        recommended_device="cpu",
        recommended_cuda_tag="",
        summary=f"检测到显卡: {primary.name} ({vram_gb:.1f}GB 核显/低显存) · 自动使用 CPU 模式",
    )
