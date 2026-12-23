"""Thread-safe Qt Signals/Slots event bus shared between dual UI modes and worker threads (Spec §6)."""
from __future__ import annotations

from PySide6.QtCore import QObject, Signal


class AppEventBus(QObject):
    """Strict Qt signal bus so background threads never manipulate QWidgets directly."""

    # (generated, skipped, failed, total, log_message)
    batch_progress = Signal(int, int, int, int, str)
    batch_stages_queued = Signal(list)                  # list[str] stage_ids entering voice synthesis
    stage_voice_progress = Signal(str, str)             # (stage_id, event_kind: synthesizing|generated|skipped|failed)
    batch_finished = Signal(int, int, int, int)

    # Online ArknightsGameData catalog & on-demand stage script fetch
    remote_catalog_fetched = Signal(bool, str, object)  # (ok, status_msg, RemoteStoryCatalog | None)
    stage_download_progress = Signal(int, int, str)     # (done, total, log_msg)
    stage_download_state = Signal(str, str, int)        # (stage_id, state, script_line_count)
    script_download_finished = Signal(int, int, int, int)  # (downloaded, skipped, failed, total_lines)

    # Story & cache integrity verification
    integrity_progress = Signal(int, int, str)          # (done, total, msg)
    integrity_finished = Signal(object)                 # IntegrityAuditReport

    # Track 2 visual AFK status
    visual_afk_update = Signal(int, int, int, str, str)  # captured, synth, failed, state, message

    # Real-time companion events
    review_item_added = Signal(object)  # ReviewItem
    stage_lock_changed = Signal(str)    # stage_id or ""
    companion_status = Signal(str)

    # Global notifications & theme updates
    log_message = Signal(str)
    diagnostic_log = Signal(int, str)  # (logging_level, formatted_line)
    backend_health_updated = Signal(bool, str)  # (is_online, status_detail)
    connection_test_finished = Signal(bool, str)  # (ok, result_message)
    mirror_test_finished = Signal(bool, str)      # (ok, result_message)
    ref_source_test_finished = Signal(bool, str)  # (ok, result_message)
    prts_metadata_synced = Signal(bool, str)  # (ok, summary_message)
    voiced_operators_imported = Signal(bool, str)  # (ok, summary_message)
    minimax_clone_progress = Signal(int, int, str)  # (done, total, status_message)
    minimax_clone_finished = Signal(int, int, str)  # (ok_count, fail_count, summary_message)
    ref_audio_fetch_progress = Signal(str)          # status_message
    ref_audio_fetch_finished = Signal(bool, str, str, list)  # (ok, message, display_name, archived_paths_str)
    theme_changed = Signal(str)
    opacity_changed = Signal(float)
    cache_stats_changed = Signal()
    stage_aliases_changed = Signal()
    registry_changed = Signal()
