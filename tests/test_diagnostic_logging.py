"""Unit tests for structured rotating diagnostic logging and troubleshooting bundle export."""
from __future__ import annotations

import logging
from pathlib import Path

from arknights_voice.shared.logging_setup import DiagnosticLogManager, get_logger


def test_diagnostic_log_manager_file_memory_and_export(tmp_path: Path) -> None:
    log_dir = tmp_path / "logs"
    mgr = DiagnosticLogManager(log_dir)
    mgr.install(level=logging.DEBUG)

    received: list[tuple[int, str]] = []
    mgr.memory_handler.add_listener(lambda lvl, msg: received.append((lvl, msg)))

    try:
        log_comp = get_logger("companion")
        log_ocr = get_logger("ocr")
        log_comp.debug("场景切换: unknown -> normal_dialog")
        log_comp.info("实时兜底播放 speaker=星熊 text='哟，还在值班呢？'")
        log_ocr.warning("模拟 GPU 降级告警")

        # Write a synthetic backend log line as tts_backend.server would
        mgr.backend_log_path.write_text(
            "INFO: Uvicorn running on http://127.0.0.1:18765\nKokoro CUDA ready\n",
            encoding="utf-8",
        )

        # Memory ring buffer + level filtering
        assert len(received) >= 3
        all_lines = mgr.memory_handler.get_records(logging.DEBUG)
        warn_lines = mgr.memory_handler.get_records(logging.WARNING)
        assert any("场景切换" in ln for ln in all_lines)
        assert any("星熊" in ln for ln in all_lines)
        assert len(warn_lines) == 1 and "模拟 GPU 降级告警" in warn_lines[0]

        # Disk rotating app.log persisted in UTF-8
        mgr.flush()
        assert mgr.app_log_path.is_file()
        disk_tail = mgr.read_app_log_tail(max_lines=50)
        assert "星熊" in disk_tail

        # Export full troubleshooting report (must include hardware, app log, backend log, masked secrets)
        report_path = mgr.export_diagnostic_report(
            tmp_path / "diag_report.txt",
            hardware_summary="NVIDIA GeForce RTX 2060 6GB",
            backend_status="在线 (CUDA)",
            ocr_device="gpu:0",
            config_summary={"tts_tier": "L1", "api_key": "sk-......9f2A"},
        )
        text = report_path.read_text(encoding="utf-8")
        assert "PRTS 语音伴随引擎 · 诊断日志报告" in text
        assert "NVIDIA GeForce RTX 2060 6GB" in text
        assert "gpu:0" in text
        assert "sk-......9f2A" in text
        assert "星熊" in text
        assert "Kokoro CUDA ready" in text
    finally:
        mgr.close()
