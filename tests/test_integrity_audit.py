"""Comprehensive tests for story & cache integrity verification and one-click repair."""
from __future__ import annotations

import io
from pathlib import Path
import time

import httpx
import numpy as np
import soundfile as sf

from arknights_voice.afk.batch_worker import BatchAfkWorker
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.script_parser.loader import StageScriptInfo, load_stage_lines
from arknights_voice.script_parser.remote_catalog import ArknightsGameDataFetcher
from arknights_voice.shared.models import CacheStatus
from arknights_voice.storage.cache_store import CacheStore
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.integrity import audit_stages_integrity, is_valid_ogg_file
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.tts_client.client import TtsHttpClient


def _make_ogg_bytes(duration_s: float = 0.25, sr: int = 24000) -> bytes:
    buf = io.BytesIO()
    t = np.linspace(0, duration_s, int(sr * duration_s), dtype=np.float32)
    audio = 0.1 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32)
    sf.write(buf, audio, sr, format="OGG", subtype="VORBIS")
    return buf.getvalue()


def _make_mock_tts() -> tuple[TtsHttpClient, list[str]]:
    ogg = _make_ogg_bytes()
    synth_texts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/v1/synthesize":
            import json

            body = json.loads(request.content.decode("utf-8"))
            synth_texts.append(body["text"])
            return httpx.Response(
                200,
                content=ogg,
                headers={
                    "Content-Type": "audio/ogg",
                    "X-Task-Id": body["task_id"],
                    "X-Audio-Duration-Ms": "250",
                    "X-Sample-Rate": "24000",
                },
            )
        return httpx.Response(200, json={"status": "ok"})

    client = TtsHttpClient(
        base_url="http://127.0.0.1:18765",
        timeout_s=5.0,
        transport=httpx.MockTransport(handler),
    )
    return client, synth_texts


def test_integrity_audit_detects_missing_corrupt_stale_orphan_and_repairs(tmp_path: Path) -> None:
    db = DatabaseManager(tmp_path / "int.db")
    repo = VoiceRegistryRepository(db)
    store = CacheStore(db, tmp_path / "cache")
    router = VoiceRouter(repo)
    client, synth_texts = _make_mock_tts()

    script_path = tmp_path / "scripts" / "ch1" / "st_01.txt"
    script_path.parent.mkdir(parents=True, exist_ok=True)
    script_path.write_text(
        '[charslot(slot="m", name="avg_char_002_amiya")]\n'
        '[name="阿米娅"]第一句完好台词。\n'
        '[name="阿米娅"]第二句将被删除磁盘文件。\n'
        '[charslot(slot="m", name="avg_npc_012")]\n'
        '[name="莱托中校"]第三句将被写成坏文件。\n'
        '[name="莱托中校"]第四句将因为改音色而过期。\n'
        '[name="莱托中校"]第五句将被热更删掉成为孤儿。\n',
        encoding="utf-8",
    )
    st_info = StageScriptInfo(chapter_id="ch1", stage_id="st_01", path=script_path, fmt="txt", display_name="1-1")

    # 1. Render all 5 lines cleanly -> audit MUST report 100% healthy!
    worker = BatchAfkWorker(db, store, router, client, concurrency=2)
    lines = load_stage_lines(st_info)
    assert len(lines) == 5
    prog = worker.run(lines)
    assert prog.generated == 5 and prog.failed == 0

    rep_ok = audit_stages_integrity([st_info], store, repo)
    assert not rep_ok.has_issues
    assert rep_ok.complete_stages == 1
    assert rep_ok.valid_lines == 5
    assert rep_ok.lines_needing_repair == []

    # 2. Inject real-world failures:
    # - Line 1 (idx 1): physically delete .ogg from disk!
    rec1 = store.get_by_uuid("st_01__00001")
    assert rec1 is not None
    ogg1 = store.resolve_audio_path(rec1.audio_path)
    assert is_valid_ogg_file(ogg1) is True
    ogg1.unlink()

    # - Line 2 (idx 2): corrupt .ogg with truncated garbage bytes!
    rec2 = store.get_by_uuid("st_01__00002")
    assert rec2 is not None
    ogg2 = store.resolve_audio_path(rec2.audio_path)
    ogg2.write_bytes(b"NOT_AN_OGG_FILE_CORRUPTED" * 4)
    assert is_valid_ogg_file(ogg2) is False

    # - Line 3 (idx 3): user changes 莱托中校 speed in registry without re-rendering yet!
    repo.set_user_lock("莱托中校", "avg_npc_012", "zm_091", speed_ratio=1.25, pitch_offset=0.0)

    # - Official hotfix edits script: removes line 4 (orphan in DB), edits line 0? Keep line 0 intact,
    #   and instead edit line 3 text too & append a brand new line? Let's remove line 4 (creating 1 orphan DB row)
    #   Wait: if we edit line 4 to disappear, valid_uuids are 0..3 -> line 4 becomes orphan_db_lines=1!
    #   And let's also add a second stage missing its script file (remote) to verify script_missing_stages!
    script_path.write_text(
        '[charslot(slot="m", name="avg_char_002_amiya")]\n'
        '[name="阿米娅"]第一句完好台词。\n'
        '[name="阿米娅"]第二句将被删除磁盘文件。\n'
        '[charslot(slot="m", name="avg_npc_012")]\n'
        '[name="莱托中校"]第三句将被写成坏文件。\n'
        '[name="莱托中校"]第四句将因为改音色而过期。\n',
        encoding="utf-8",
    )
    remote_missing = StageScriptInfo(
        chapter_id="ch1",
        stage_id="st_02",
        path=tmp_path / "remote_scripts" / "obt" / "main" / "st_02.txt",
        fmt="txt",
        display_name="1-2",
        remote_story_txt="obt/main/st_02",
    )

    rep_bad = audit_stages_integrity([st_info, remote_missing], store, repo, fix_db_status=True)
    assert rep_bad.has_issues is True
    assert rep_bad.has_repairable_work is True
    assert rep_bad.checked_stages == 2
    assert rep_bad.complete_stages == 0
    assert rep_bad.incomplete_stages == 2
    assert rep_bad.script_missing_stages == 1
    assert len(rep_bad.stages_needing_script_download) == 1
    assert rep_bad.valid_lines == 1          # Only line 0 remained valid!
    assert rep_bad.corrupt_audio_lines == 2  # Deleted line 1 + corrupted line 2!
    assert rep_bad.stale_hash_lines == 1     # Speed-changed line 3!
    assert rep_bad.orphan_db_lines == 1      # Removed line 4 deleted from DB!
    assert len(rep_bad.lines_needing_repair) == 3

    # Verify DB statuses were honestly reset so chapter tree no longer claims DONE!
    assert store.get_by_uuid("st_01__00001").status == CacheStatus.PENDING
    assert store.get_by_uuid("st_01__00002").status == CacheStatus.PENDING
    assert store.get_by_uuid("st_01__00003").status == CacheStatus.PENDING
    assert store.get_by_uuid("st_01__00004") is None  # Orphan cleaned!

    # 3. Repair ONLY the 3 flagged lines -> zero wasted work on healthy line 0!
    synth_before = len(synth_texts)
    rep_prog = worker.run(rep_bad.lines_needing_repair)
    assert rep_prog.generated == 3 and rep_prog.failed == 0
    assert len(synth_texts) - synth_before == 3

    # 4. Re-audit st_01 -> MUST now pass 100%!
    rep_after = audit_stages_integrity([st_info], store, repo)
    assert not rep_after.has_issues
    assert rep_after.valid_lines == 4
    assert rep_after.complete_stages == 1

    # 5. Global DB-only audit (empty stages list) catches an unlinked file cleanly!
    rec0 = store.get_by_uuid("st_01__00000")
    assert rec0 is not None
    store.resolve_audio_path(rec0.audio_path).unlink()
    rep_db = audit_stages_integrity([], store, repo, fix_db_status=True)
    assert rep_db.db_only_checked == 4
    assert rep_db.db_only_corrupt == 1
    assert store.get_by_uuid("st_01__00000").status == CacheStatus.PENDING

    client.close()
    db.close()


def test_remote_fetcher_force_refresh_overwrites_stale_local_script(tmp_path: Path) -> None:
    version = {"text": '[name="阿米娅"]旧版本台词。\n'}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text=version["text"])

    fetcher = ArknightsGameDataFetcher(
        mirrors=("https://mock.local",),
        transport=httpx.MockTransport(handler),
    )
    dest = tmp_path / "remote_scripts"
    p1, dl1 = fetcher.download_story_txt("obt/main/level_test", dest, force=False)
    assert dl1 is True
    assert "旧版本台词" in p1.read_text(encoding="utf-8")

    # Upstream hotfix updates text!
    version["text"] = '[name="阿米娅"]热更后的新台词。\n'
    # Without force=True -> skips download
    p2, dl2 = fetcher.download_story_txt("obt/main/level_test", dest, force=False)
    assert dl2 is False
    assert "旧版本台词" in p2.read_text(encoding="utf-8")

    # With force=True -> overwrites local script cleanly!
    p3, dl3 = fetcher.download_story_txt("obt/main/level_test", dest, force=True)
    assert dl3 is True
    assert "热更后的新台词" in p3.read_text(encoding="utf-8")
