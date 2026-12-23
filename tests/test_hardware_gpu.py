"""Unit tests for GPU hardware probe, auto device selection, and graceful CPU fallback."""
from __future__ import annotations

from unittest.mock import patch

from arknights_voice.shared.hardware import GpuAdapterInfo, probe_hardware


def test_probe_hardware_real_machine() -> None:
    profile = probe_hardware()
    # On this RTX 2060 6GB host, probe MUST find NVIDIA discrete GPU and recommend CUDA
    assert profile.primary_gpu is not None
    assert profile.primary_gpu.vendor == "nvidia"
    assert profile.primary_gpu.vram_total_mb >= 4096
    assert profile.recommended_device == "cuda"
    assert profile.recommended_cuda_tag in ("cu126", "cu118")


def test_probe_hardware_no_gpu_fallback_cpu() -> None:
    with (
        patch("arknights_voice.shared.hardware._enum_dxgi_gpus", return_value=[]),
        patch("arknights_voice.shared.hardware._query_nvidia_smi", return_value=[]),
    ):
        prof = probe_hardware()
        assert prof.primary_gpu is None
        assert prof.recommended_device == "cpu"


def test_probe_hardware_amd_discrete_and_intel_igpu() -> None:
    amd = GpuAdapterInfo(name="AMD Radeon RX 7800 XT", vendor="amd", vram_total_mb=16384, is_discrete=True)
    with (
        patch("arknights_voice.shared.hardware._enum_dxgi_gpus", return_value=[amd]),
        patch("arknights_voice.shared.hardware._query_nvidia_smi", return_value=[]),
    ):
        prof = probe_hardware()
        assert prof.recommended_device == "directml"
        assert "AMD Radeon RX 7800 XT" in prof.summary

    igpu = GpuAdapterInfo(name="Intel(R) UHD Graphics 630", vendor="intel", vram_total_mb=128, is_discrete=False)
    with (
        patch("arknights_voice.shared.hardware._enum_dxgi_gpus", return_value=[igpu]),
        patch("arknights_voice.shared.hardware._query_nvidia_smi", return_value=[]),
    ):
        prof = probe_hardware()
        assert prof.recommended_device == "cpu"
