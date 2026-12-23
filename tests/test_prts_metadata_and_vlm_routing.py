"""Tests for PRTS Wiki read-only metadata sync (operator gender + on-demand RAM-only NPC sprite VLM)."""
from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import httpx
import numpy as np
from PySide6.QtWidgets import QApplication

from arknights_voice.routing.operator_presets import MYSTERY_VOICE
from arknights_voice.routing.prts_metadata import (
    PrtsMetadataClient,
    PrtsMetadataStore,
    decode_sprite_png_to_bgr,
    extract_char_id_stem,
    normalize_prts_sex,
    normalize_sprite_base_key,
    parse_cargo_operators,
    parse_data_char_csv,
    parse_voiced_operator_pages,
)
from arknights_voice.routing.router import VoiceRouter
from arknights_voice.routing.vlm_stub import VlmAnalyzerStub, VlmSpriteAttributes
from arknights_voice.shared.config import AppConfig
from arknights_voice.shared.models import SceneKind
from arknights_voice.storage.database import DatabaseManager
from arknights_voice.storage.registry_repo import VoiceRegistryRepository
from arknights_voice.ui import dialogs
from arknights_voice.ui.main_app import ArknightsVoiceApp


def _make_transparent_png_bytes() -> bytes:
    # 32x32 BGRA: center opaque red-ish square, border fully transparent (alpha=0)
    img = np.zeros((32, 32, 4), dtype=np.uint8)
    img[8:24, 8:24] = (40, 80, 200, 255)
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


class _SpyVlm(VlmAnalyzerStub):
    def __init__(self, result: VlmSpriteAttributes | None) -> None:
        self.enabled = True
        self._result = result
        self.calls: list[tuple[str, bool, tuple[int, ...]]] = []

    def analyze_sprite(self, image_bgr, display_name: str = "", pre_cropped: bool = False) -> VlmSpriteAttributes | None:
        self.calls.append((display_name, pre_cropped, tuple(image_bgr.shape)))
        return self._result


def test_prts_sex_and_cargo_and_data_char_parsing() -> None:
    assert normalize_prts_sex("女") == "female"
    assert normalize_prts_sex("女士") == "female"
    assert normalize_prts_sex("自称雌性") == "female"
    assert normalize_prts_sex("男") == "male"
    assert normalize_prts_sex("未知") == "unknown"
    assert normalize_prts_sex("未公开") == "unknown"
    assert normalize_prts_sex("断罪") == "unknown"
    assert normalize_prts_sex("") == "unknown"

    assert extract_char_id_stem("char_002_amiya") == "002_amiya"
    assert extract_char_id_stem("avgnew_112_siege_1#2") == "112_siege"
    assert normalize_sprite_base_key("avg_npc_396_1-12$2") == "avg_npc_396_1"
    assert normalize_sprite_base_key("avg_npc_048") == "avg_npc_048"

    rows = [
        {"title": {"page": "推进之王", "charId": "char_112_siege", "cn": "推进之王", "en": "Siege", "sex": "女"}},
        {"title": {"page": "隐现", "charId": "char_4019_ncdeer", "cn": "九色鹿", "en": "Nine-Colored Deer", "sex": "女"}},
        {"title": {"page": "棘刺", "charId": "char_293_thorns", "cn": "棘刺", "en": "Thorns", "sex": "男"}},
        {"title": {"page": "断罪者", "charId": "char_159_peacok", "cn": "断罪者", "en": "Conviction", "sex": "断罪"}},
    ]
    names, cids, cid_to_cn = parse_cargo_operators(rows)
    assert names["棘刺"] == "male"
    assert names["thorns"] == "male"
    assert names["九色鹿"] == "female"
    assert "断罪者" not in names
    assert cids["char_112_siege"] == "female"
    assert cids["112_siege"] == "female"
    assert cid_to_cn["char_293_thorns"] == "棘刺"
    assert cid_to_cn["293_thorns"] == "棘刺"
    assert cid_to_cn["thorns"] == "棘刺"

    csv_text = (
        "avg_npc_396_1-10$1,https://media.prts.wiki/e/eb/Avg_avg_npc_396_1-10$1.png\n"
        "avg_npc_396_1-1$1,https://media.prts.wiki/d/dd/Avg_avg_npc_396_1-1$1.png\n"
        "avg_npc_048,https://media.prts.wiki/0/09/Avg_avg_npc_048.png\n"
        "invalid_line_no_url,not_a_url\n"
    )
    idx = parse_data_char_csv(csv_text)
    assert idx["avg_npc_396_1"] == "https://media.prts.wiki/d/dd/Avg_avg_npc_396_1-1$1.png"
    assert idx["avg_npc_048"] == "https://media.prts.wiki/0/09/Avg_avg_npc_048.png"

    # Transparent PNG compositing produces neutral light-gray backdrop (235, 235, 235), not pitch black
    bgr = decode_sprite_png_to_bgr(_make_transparent_png_bytes())
    assert bgr is not None and bgr.shape == (32, 32, 3)
    assert tuple(int(x) for x in bgr[0, 0]) == (235, 235, 235)
    assert tuple(int(x) for x in bgr[12, 12]) == (40, 80, 200)


def test_prts_client_mock_sync_and_unlocked_registry_autocorrect(tmp_path: Path) -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("action") == "cargoquery":
            return httpx.Response(
                200,
                json={
                    "cargoquery": [
                        {"title": {"page": "棘刺", "charId": "char_293_thorns", "cn": "棘刺", "en": "Thorns", "sex": "男"}},
                        {"title": {"page": "泥岩", "charId": "char_311_mudrok", "cn": "泥岩", "en": "Mudrock", "sex": "女"}},
                        {"title": {"page": "GALLUS²", "charId": "char_4227_gallus", "cn": "GALLUS²", "en": "GALLUS²", "sex": "自称雌性"}},
                    ]
                },
            )
        if params.get("titles") == "Widget:Data_Char":
            return httpx.Response(
                200,
                json={
                    "query": {
                        "pages": {
                            "123": {
                                "revisions": [
                                    {
                                        "slots": {
                                            "main": {
                                                "*": (
                                                    "avg_npc_888_1-1$1,https://media.prts.wiki/a/aa/Avg_avg_npc_888_1-1$1.png\n"
                                                    "avgnew_311_mudrok_1-1$1,https://media.prts.wiki/b/bb/Avg_avgnew_311_mudrok_1-1$1.png\n"
                                                )
                                            }
                                        }
                                    }
                                ]
                            }
                        }
                    }
                },
            )
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    store = PrtsMetadataStore(tmp_path / "prts_metadata_cache.json")
    client = PrtsMetadataClient(http_client=http_client)
    try:
        res = client.sync_into_store(store, include_sprites=True)
        assert res.operator_rows == 3
        assert res.resolved_operators == 3
        assert res.sprite_index_entries == 2

        # Reload store from disk and verify exact lookup by name AND char_id stem
        reloaded = PrtsMetadataStore(tmp_path / "prts_metadata_cache.json")
        assert reloaded.lookup_operator_gender("棘刺") == "male"
        assert reloaded.lookup_operator_gender("未知代号", sprite_id="avgnew_311_mudrok_1") == "female"
        assert reloaded.lookup_sprite_url("avg_npc_888_1") == (
            "avg_npc_888_1",
            "https://media.prts.wiki/a/aa/Avg_avg_npc_888_1-1$1.png",
        )

        # Verify auto-correction of unlocked registry entries while strictly preserving user_locked entries
        db = DatabaseManager(tmp_path / "reg.db")
        try:
            reg = VoiceRegistryRepository(db)
            # Unlocked wrong-gender entry for 棘刺 (assigned zf_001 female by mistake)
            reg.resolve_or_register("棘刺", "avg_293_thorns_1", lambda: VoiceRouter(reg).assigner.allocate_voice("棘刺", gender_hint="female")[0], source="script_exact")
            # User-locked custom entry for 泥岩 (must NEVER be overwritten!)
            reg.set_user_lock("泥岩", "avg_311_mudrok_1", "zm_010", speed_ratio=0.95)

            router = VoiceRouter(reg, prts_metadata=reloaded)
            fixed = router.apply_prts_operator_genders_to_unlocked_registry()
            assert fixed == 1

            thorns_entry = reg.get("棘刺", "avg_293_thorns_1")
            assert thorns_entry is not None and thorns_entry.base_voice_id.startswith("zm_")
            mudrock_entry = reg.get("泥岩", "avg_311_mudrok_1")
            assert mudrock_entry is not None and mudrock_entry.base_voice_id == "zm_010"
            assert mudrock_entry.source == "user_locked"
        finally:
            db.close()
    finally:
        http_client.close()


def test_on_demand_prts_npc_sprite_vlm_ram_only_and_cached(tmp_path: Path) -> None:
    png_bytes = _make_transparent_png_bytes()
    fetched_urls: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        fetched_urls.append(str(request.url))
        return httpx.Response(200, content=png_bytes, headers={"Content-Type": "image/png"})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    store = PrtsMetadataStore(tmp_path / "prts_meta.json")
    store.update_synced_data(
        operator_genders={},
        char_id_genders={},
        sprite_urls={
            "avg_npc_999_1": "https://media.prts.wiki/9/99/Avg_avg_npc_999_1-1$1.png",
            "avg_npc_shadow": "https://media.prts.wiki/s/sh/Avg_avg_npc_shadow.png",
        },
    )
    client = PrtsMetadataClient(http_client=http_client)
    db = DatabaseManager(tmp_path / "vlm_prts.db")
    try:
        reg = VoiceRegistryRepository(db)
        vlm = _SpyVlm(VlmSpriteAttributes(gender="female", masked_or_silhouette=False))
        router = VoiceRouter(
            reg,
            vlm_analyzer=vlm,
            prts_metadata=store,
            prts_client=client,
            prts_npc_vlm_enabled=True,
        )

        # 1. Unknown NPC with indexed sprite_id -> fetches once in RAM, invokes VLM with pre_cropped=True
        dec = router.route("克莱门莎", sprite_id="avg_npc_999_1", scene_kind=SceneKind.NORMAL_DIALOG)
        assert dec.voice_params.base_voice_id.startswith("zf_")
        assert len(fetched_urls) == 1
        assert len(vlm.calls) == 1
        assert vlm.calls[0][1] is True  # pre_cropped=True

        # Strictly ZERO official PNG images persisted anywhere under tmp_path
        assert list(tmp_path.rglob("*.png")) == []

        # 2. Second unknown name sharing the same sprite_id hits persisted VLM cache -> 0 HTTP & 0 VLM calls
        store2 = PrtsMetadataStore(tmp_path / "prts_meta.json")
        router2 = VoiceRouter(
            reg,
            vlm_analyzer=vlm,
            prts_metadata=store2,
            prts_client=client,
            prts_npc_vlm_enabled=True,
        )
        dec2 = router2.route("神秘贵客", sprite_id="avg_npc_999_1", scene_kind=SceneKind.NORMAL_DIALOG)
        assert dec2.voice_params.base_voice_id.startswith("zf_")
        assert len(fetched_urls) == 1
        assert len(vlm.calls) == 1

        # 3. Masked/silhouette sprite routes to MYSTERY_VOICE and caches "masked"
        vlm_mask = _SpyVlm(VlmSpriteAttributes(gender="unknown", masked_or_silhouette=True))
        router_mask = VoiceRouter(
            reg,
            vlm_analyzer=vlm_mask,
            prts_metadata=store2,
            prts_client=client,
            prts_npc_vlm_enabled=True,
        )
        dec_mask = router_mask.route("黑影", sprite_id="avg_npc_shadow", scene_kind=SceneKind.NORMAL_DIALOG)
        assert dec_mask.voice_params.base_voice_id == MYSTERY_VOICE.base_voice_id
        assert store2.get_vlm_sprite_gender("avg_npc_shadow") == "masked"

        # 4. When prts_npc_vlm_enabled=False -> zero HTTP/VLM calls even for uncached sprite
        store2.sprite_urls["avg_npc_disabled"] = "https://media.prts.wiki/d/di/Avg_avg_npc_disabled.png"
        router_off = VoiceRouter(
            reg,
            vlm_analyzer=vlm,
            prts_metadata=store2,
            prts_client=client,
            prts_npc_vlm_enabled=False,
        )
        prev_fetches = len(fetched_urls)
        router_off.route("路人甲乙", sprite_id="avg_npc_disabled", scene_kind=SceneKind.NORMAL_DIALOG)
        assert len(fetched_urls) == prev_fetches
    finally:
        db.close()
        http_client.close()


def test_console_prts_sync_ui_and_settings_toggle(tmp_path: Path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(
        data_dir=str(wb / "data"),
        auto_start_local_tts=False,
        l1_warning_acknowledged=True,
    )
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)

    def _handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("action") == "cargoquery":
            return httpx.Response(
                200,
                json={
                    "cargoquery": [
                        {"title": {"page": "灵知", "charId": "char_206_gnosis", "cn": "灵知", "en": "Gnosis", "sex": "男"}},
                    ]
                },
            )
        return httpx.Response(
            200,
            json={
                "query": {
                    "pages": {
                        "1": {
                            "revisions": [
                                {"slots": {"main": {"*": "avg_npc_100,https://media.prts.wiki/1/10/Avg_avg_npc_100.png\n"}}}
                            ]
                        }
                    }
                }
            },
        )

    mock_http = httpx.Client(transport=httpx.MockTransport(_handler))
    ctrl.prts_client.close()
    ctrl.prts_client = PrtsMetadataClient(http_client=mock_http)
    ctrl.router.prts_client = ctrl.prts_client

    info_msgs: list[str] = []
    monkeypatch.setattr(dialogs, "show_info", lambda _p, _t, text: info_msgs.append(text))

    try:
        ctrl.console.tabs.setCurrentIndex(1)
        ctrl.console.resize(980, 660)
        ctrl.console.show()
        app.processEvents()

        ctrl.console.btn_sync_prts.click()
        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline and not info_msgs:
            app.processEvents()
            time.sleep(0.02)

        assert info_msgs and "1 名干员" in info_msgs[0]
        assert "1 干员" in ctrl.console.prts_meta_status_lbl.text()
        assert ctrl.prts_metadata.lookup_operator_gender("灵知") == "male"

        # Settings checkbox persists prts_npc_vlm_enabled and propagates to VoiceRouter
        ctrl.console.prts_npc_vlm_chk.setChecked(False)
        ctrl.console._handle_save_settings()
        assert ctrl.router.prts_npc_vlm_enabled is False
        reloaded_cfg = AppConfig.load(wb / "data" / "config.json")
        assert reloaded_cfg.prts_npc_vlm_enabled is False
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        mock_http.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_local_voice_folder_batch_scan_bind_and_gpt_sovits_v2_protocol(tmp_path: Path) -> None:
    import io
    import soundfile as sf
    from arknights_voice.shared.models import SpeakerMeta, SynthesisRequest, VoiceParams
    from arknights_voice.shared.normalize import compute_content_hash
    from arknights_voice.tts_client.client import (
        TtsClientError,
        TtsHttpClient,
        is_cloud_protocol,
        resolve_endpoint_url,
    )

    def _write_tone(path: Path, dur_s: float, fmt: str = "WAV") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        sr = 16000
        t = np.linspace(0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        wave = 0.1 * np.sin(2 * np.pi * 440.0 * t)
        if fmt == "OGG":
            sf.write(str(path), wave, sr, format="OGG", subtype="VORBIS")
        else:
            sf.write(str(path), wave, sr, format="WAV", subtype="PCM_16")

    # Build a multi-format local voice archive (char_xxx + folder-name + paired .wav/.txt)
    voice_root = tmp_path / "my_voice_pack"
    # 1. char_xxx style char_293_thorns (short CN, ideal 6.5s CN+txt, and 7.0s JP)
    _write_tone(voice_root / "voice_cn" / "char_293_thorns" / "CN_001.wav", 1.2)
    best_thorns = voice_root / "voice_cn" / "char_293_thorns" / "CN_002.wav"
    _write_tone(best_thorns, 6.5)
    best_thorns.with_suffix(".txt").write_text("这就是伊比利亚的剑术。", encoding="utf-8")
    _write_tone(voice_root / "voice_jp" / "char_293_thorns" / "JP_001.wav", 7.0)

    # 2. Folder-name style for 阿米娅 (.ogg)
    amiya_ogg = voice_root / "阿米娅" / "amiya_talk1.ogg"
    _write_tone(amiya_ogg, 5.5, fmt="OGG")

    # 3. Custom NPC paired {角色名}_{编号}.wav + .txt
    custom_wav = voice_root / "克莱门莎_01.wav"
    _write_tone(custom_wav, 6.0)
    custom_wav.with_suffix(".txt").write_text("欢迎来到拉特兰。", encoding="utf-8")

    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        # Seed synced PRTS charId -> CN mapping for 棘刺
        ctrl.prts_metadata.update_synced_data(
            operator_genders={"棘刺": "male"},
            char_id_genders={"char_293_thorns": "male", "293_thorns": "male"},
            char_id_to_cn={"char_293_thorns": "棘刺", "293_thorns": "棘刺", "thorns": "棘刺"},
        )
        # Pre-lock 阿米娅 manually to verify overwrite_locked=False protects existing lock
        ctrl.registry_repo.set_user_lock("阿米娅", "", "zf_001", ref_audio_path="D:/keep_existing.wav", ref_text="原锁定")

        report, bound, skipped = ctrl.console.scan_and_bind_local_voice_folder(voice_root, overwrite_locked=False)
        assert report.scanned_audio_files == 5
        assert len(report.matches) == 3
        assert bound == 2  # 棘刺 & 克莱门莎 bound; 阿米娅 skipped due to existing user_locked
        assert skipped == 1

        thorns = ctrl.registry_repo.get("棘刺", "")
        assert thorns is not None
        assert thorns.ref_audio_path == str(best_thorns)
        assert thorns.ref_text == "这就是伊比利亚的剑术。"
        assert thorns.base_voice_id.startswith("zm_")

        # Routing with a real script sprite_id seamlessly inherits character-wide user_locked ref_audio_path!
        dec = ctrl.router.route("棘刺", sprite_id="avg_293_thorns_1", scene_kind=SceneKind.NORMAL_DIALOG)
        assert dec.voice_params.ref_audio_path == str(best_thorns)
        assert dec.voice_params.ref_text == "这就是伊比利亚的剑术。"

        # Content hash changes when ref_audio_path is bound (invalidating non-cloned cache automatically)
        h_plain = compute_content_hash("你好", "zm_009", 0.0, 1.0)
        h_ref = compute_content_hash("你好", "zm_009", 0.0, 1.0, ref_audio_path=str(best_thorns))
        assert h_plain != h_ref

        # Registry table shows 参考音 indicator and JSON export/import preserves ref_audio_path & ref_text
        col5_texts = [ctrl.console.reg_table.item(r, 5).text() for r in range(ctrl.console.reg_table.rowCount())]
        assert any("参考音" in t for t in col5_texts)

        exp_path = tmp_path / "Voice_Registry_export.json"
        ctrl.registry_repo.export_json(exp_path)
        exported_data = json.loads(exp_path.read_text(encoding="utf-8"))
        thorns_json = next(e for e in exported_data["entries"] if e["display_name"] == "棘刺")
        assert thorns_json["ref_audio_path"] == str(best_thorns)
        assert thorns_json["ref_text"] == "这就是伊比利亚的剑术。"

        # Test native L2 GPT-SoVITS v2 protocol client
        assert is_cloud_protocol("gpt_sovits_v2") is False
        assert resolve_endpoint_url("http://127.0.0.1:9880", "gpt_sovits_v2") == "http://127.0.0.1:9880/tts"

        wav_buf = io.BytesIO()
        sf.write(wav_buf, np.zeros(4000, dtype=np.float32), 16000, format="WAV", subtype="PCM_16")
        sample_wav_bytes = wav_buf.getvalue()
        captured_payloads: list[dict] = []

        def _gsv_handler(request: httpx.Request) -> httpx.Response:
            if request.method == "GET" and request.url.path == "/tts":
                return httpx.Response(400, json={"message": "text is required"})
            if request.method == "POST" and request.url.path == "/tts":
                captured_payloads.append(json.loads(request.content.decode("utf-8")))
                return httpx.Response(200, content=sample_wav_bytes, headers={"Content-Type": "audio/wav"})
            return httpx.Response(404)

        gsv_client = TtsHttpClient(
            base_url="http://127.0.0.1:9880",
            protocol="gpt_sovits_v2",
            transport=httpx.MockTransport(_gsv_handler),
        )
        try:
            ok_conn, msg_conn = gsv_client.test_connection(is_cloud=False)
            assert ok_conn is True and "GPT-SoVITS" in msg_conn

            # Synthesis with bound ref_audio_path succeeds and transcodes WAV -> OGG Vorbis
            syn_res = gsv_client.synthesize(
                SynthesisRequest(
                    task_id="gsv_1",
                    text="交给我吧。",
                    speaker_meta=SpeakerMeta(display_name="棘刺"),
                    voice_params=dec.voice_params,
                ),
                priority=True,
            )
            assert syn_res.audio_bytes[:4] == b"OggS"
            assert captured_payloads and captured_payloads[0]["ref_audio_path"] == str(best_thorns)
            assert captured_payloads[0]["prompt_text"] == "这就是伊比利亚的剑术。"

            # Missing ref_audio_path raises actionable MISSING_REF_AUDIO error
            try:
                gsv_client.synthesize(
                    SynthesisRequest(
                        task_id="gsv_missing",
                        text="测试",
                        speaker_meta=SpeakerMeta(display_name="未知路人"),
                        voice_params=VoiceParams(base_voice_id="zm_010"),
                    ),
                    priority=True,
                )
                assert False, "Expected TtsClientError for missing ref_audio_path"
            except TtsClientError as exc:
                assert exc.code == "MISSING_REF_AUDIO"
        finally:
            gsv_client.close()
    finally:
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_ref_audio_archive_recent_downloads_library_autoclaim_and_custom_remote_source(
    tmp_path: Path, monkeypatch
) -> None:
    import io
    import soundfile as sf
    from PySide6.QtWidgets import QPushButton
    from arknights_voice.routing.local_voice_scanner import (
        archive_reference_clips,
        scan_recent_downloads,
    )
    from arknights_voice.routing.remote_ref_audio import RemoteRefAudioFetcher
    from arknights_voice.tts_client.client import gather_sibling_clips_for_minimax

    def _make_wav_bytes(dur_s: float, freq: float = 440.0, sr: int = 16000) -> bytes:
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        wave = 0.15 * np.sin(2.0 * np.pi * freq * t)
        buf = io.BytesIO()
        sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    def _write_wav(path: Path, dur_s: float, freq: float = 440.0) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(_make_wav_bytes(dur_s, freq))
        return path

    # 1. Per-character isolated archive prevents identically-named `交谈1.wav` collisions & enables MiniMax stitching
    dl_dir = tmp_path / "Downloads"
    amiya_dl_1 = _write_wav(dl_dir / "交谈1.wav", 6.0, 440.0)
    amiya_dl_2 = _write_wav(dl_dir / "交谈2.wav", 6.2, 480.0)
    recent = scan_recent_downloads(downloads_dir=dl_dir, max_age_minutes=60.0)
    assert len(recent) == 2 and all(r.duration_s >= 5.9 for r in recent)

    archive_root = tmp_path / "data" / "ref_audio"
    archived_amiya = archive_reference_clips(archive_root, "阿米娅", [amiya_dl_1, amiya_dl_2], sprite_id="char_002_amiya")
    assert len(archived_amiya) == 2
    assert archived_amiya[0].parent.name == "char_002_amiya"
    # Overwrite Downloads/交谈1.wav with Kal'tsit's voice -> archives cleanly into char_003_kalts without affecting Amiya
    kalts_dl_1 = _write_wav(dl_dir / "交谈1.wav", 6.5, 320.0)
    archived_kalts = archive_reference_clips(archive_root, "凯尔希", [kalts_dl_1], sprite_id="char_003_kalts")
    assert archived_kalts[0].parent.name == "char_003_kalts"
    assert archived_amiya[0].read_bytes() != archived_kalts[0].read_bytes()

    # Sibling stitching inside data/ref_audio/<slug>/ gathers both 6s clips automatically to satisfy >=10s
    stitched = gather_sibling_clips_for_minimax(archived_amiya[0])
    assert len(stitched) == 2

    # 2. Large voice pack scan with only_existing=True & remember_library=True: never floods voice_registry + auto-claims new operators
    pack_dir = tmp_path / "big_pack"
    _write_wav(pack_dir / "voice_cn" / "char_002_amiya" / "CN_001.wav", 6.0)
    _write_wav(pack_dir / "voice_cn" / "char_002_amiya" / "CN_002.wav", 6.5)
    thorns_clip = _write_wav(pack_dir / "voice_cn" / "char_293_thorns" / "CN_001.wav", 7.0)
    thorns_clip.with_suffix(".txt").write_text("交给我来解决。", encoding="utf-8")
    _write_wav(pack_dir / "voice_cn" / "char_311_mudrok" / "CN_001.wav", 7.0)

    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb_ref"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True)
    assert cfg.custom_ref_audio_source_url == ""  # Strictly zero hardcoded official audio URLs
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        ctrl.prts_metadata.update_synced_data(
            operator_genders={"阿米娅": "female", "棘刺": "male", "泥岩": "female"},
            char_id_genders={"char_002_amiya": "female", "char_293_thorns": "male", "char_311_mudrok": "female"},
            char_id_to_cn={
                "char_002_amiya": "阿米娅",
                "char_293_thorns": "棘刺",
                "char_311_mudrok": "泥岩",
            },
        )
        # Only 阿米娅 is in the active story cast so far
        ctrl.router.route("阿米娅", sprite_id="char_002_amiya_1")
        assert len(ctrl.registry_repo.list_all()) == 1

        report, bound, skipped = ctrl.console.scan_and_bind_local_voice_folder(
            pack_dir,
            overwrite_locked=False,
            only_existing=True,
            remember_library=True,
        )
        amiya_match = next(m for m in report.matches if m.display_name == "阿米娅")
        assert amiya_match.total_duration_s >= 12.0  # Cumulative duration reflects both clips!
        assert bound == 1 and skipped == 2
        assert len(ctrl.registry_repo.list_all()) == 1  # Table NOT flooded by unseen 棘刺/泥岩!
        assert ctrl.config.local_voice_library_dir == str(pack_dir)

        # Later when 棘刺 enters a new story stage -> auto-claimed on-demand from remembered library!
        dec_thorns = ctrl.router.route("棘刺", sprite_id="avg_293_thorns_1")
        assert dec_thorns.voice_params.ref_audio_path == str(thorns_clip)
        assert dec_thorns.voice_params.ref_text == "交给我来解决。"
        # 泥岩 still not inserted into voice_registry!
        assert ctrl.registry_repo.get_preferred_by_name("泥岩") is None

        # Verify PRTS operator voice page URL & per-row visible 参考音 button
        ctrl.console.reload_registry_table()
        assert ctrl.console._build_prts_voice_page_url("阿米娅").endswith("/%E8%AF%AD%E9%9F%B3%E8%AE%B0%E5%BD%95")
        assert ctrl.console._build_prts_voice_page_url().endswith("/%E5%B9%B2%E5%91%98%E4%B8%80%E8%A7%88")
        cell_w = ctrl.console.reg_table.cellWidget(0, 6)
        assert cell_w is not None
        assert any("参考音" in b.text() for b in cell_w.findChildren(QPushButton))

        # 3. Custom user-configured remote reference audio source: template, JSON manifest, and GitHub repo API
        wav_a = _make_wav_bytes(6.5, 440.0)
        wav_b = _make_wav_bytes(6.5, 520.0)

        def _remote_handler(request: httpx.Request) -> httpx.Response:
            u = str(request.url)
            if u == "https://user-host.example/voices/char_002_amiya/sample.wav":
                return httpx.Response(200, content=_make_wav_bytes(11.5))
            if u == "https://user-host.example/manifest/index.json":
                return httpx.Response(
                    200,
                    json={
                        "characters": {
                            "char_293_thorns": {
                                "text": "伊比利亚的剑术。",
                                "files": ["clips/t1.wav", "clips/t2.wav"],
                            }
                        }
                    },
                )
            if u == "https://user-host.example/manifest/clips/t1.wav":
                return httpx.Response(200, content=wav_a)
            if u == "https://user-host.example/manifest/clips/t2.wav":
                return httpx.Response(200, content=wav_b)
            if u.startswith("https://api.github.com/repos/myuser/myvoices/contents/voice_cn/char_311_mudrok"):
                return httpx.Response(
                    200,
                    json=[
                        {
                            "type": "file",
                            "name": "CN_001.wav",
                            "download_url": "https://raw.githubusercontent.com/myuser/myvoices/main/voice_cn/char_311_mudrok/CN_001.wav",
                        },
                        {
                            "type": "file",
                            "name": "CN_002.wav",
                            "download_url": "https://raw.githubusercontent.com/myuser/myvoices/main/voice_cn/char_311_mudrok/CN_002.wav",
                        },
                    ],
                )
            if u.endswith("/voice_cn/char_311_mudrok/CN_001.wav"):
                return httpx.Response(200, content=wav_a)
            if u.endswith("/voice_cn/char_311_mudrok/CN_002.wav"):
                return httpx.Response(200, content=wav_b)
            return httpx.Response(404)

        mock_transport = httpx.MockTransport(_remote_handler)

        # 3a. URL template mode
        with httpx.Client(transport=mock_transport) as hc:
            f_tpl = RemoteRefAudioFetcher("https://user-host.example/voices/{char_id}/sample.wav", http_client=hc)
            r_tpl = f_tpl.fetch_for_character("阿米娅", tmp_path / "dl_tpl", prts_metadata=ctrl.prts_metadata)
            assert len(r_tpl.archived_paths) == 1 and r_tpl.total_duration_s >= 11.0

            # 3b. JSON manifest mode (stitches 2 clips to exceed 11.5s & preserves ref_text)
            f_json = RemoteRefAudioFetcher("https://user-host.example/manifest/index.json", http_client=hc)
            r_json = f_json.fetch_for_character("棘刺", tmp_path / "dl_json", prts_metadata=ctrl.prts_metadata)
            assert len(r_json.archived_paths) == 2 and r_json.ref_text == "伊比利亚的剑术。" and r_json.total_duration_s >= 12.5

            # 3c. User-supplied GitHub repo URL via standard Contents API
            f_gh = RemoteRefAudioFetcher("https://github.com/myuser/myvoices", http_client=hc)
            r_gh = f_gh.fetch_for_character("泥岩", tmp_path / "dl_gh", prts_metadata=ctrl.prts_metadata)
            assert len(r_gh.archived_paths) == 2 and r_gh.total_duration_s >= 12.5

        # 4. End-to-end App settings persistence & async Signal-driven remote fetch
        ctrl.console.custom_ref_source_edit.setText("https://github.com/myuser/myvoices")
        monkeypatch.setattr(dialogs, "show_info", lambda *a, **k: None)
        ctrl.console._handle_save_settings()
        reloaded_cfg = AppConfig.load(wb / "data" / "config.json")
        assert reloaded_cfg.custom_ref_audio_source_url == "https://github.com/myuser/myvoices"

        ctrl.router.route("泥岩", sprite_id="avg_311_mudrok_1")
        ctrl.registry_repo.clear_reference_audio("泥岩", "char_311_mudrok")
        ctrl._ref_audio_http_transport = mock_transport
        fetched_events: list[tuple[bool, str, str, list]] = []
        ctrl.console._ref_audio_fetch_listener = lambda ok, msg, nm, ps: fetched_events.append((ok, msg, nm, ps))

        assert ctrl.fetch_remote_ref_audio_for_character("泥岩", "char_311_mudrok") is True
        deadline = time.perf_counter() + 4.0
        while time.perf_counter() < deadline and not fetched_events:
            app.processEvents()
            time.sleep(0.02)
        assert fetched_events and fetched_events[0][0] is True and len(fetched_events[0][3]) == 2
        mud_entry = ctrl.registry_repo.get_preferred_by_name("泥岩")
        assert mud_entry is not None and Path(mud_entry.ref_audio_path).is_file()
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_audio_drop_dialog_and_custom_source_error_prompt(tmp_path: Path, monkeypatch) -> None:
    import io
    import soundfile as sf
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent
    from PySide6.QtWidgets import QDialog, QLineEdit, QPushButton
    from arknights_voice.ui.console_window import HamsterConsoleWindow, _AudioDropDialog

    def _write_wav(path: Path, dur_s: float = 5.5) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        sr = 16000
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        wave = 0.15 * np.sin(2.0 * np.pi * 440.0 * t)
        buf = io.BytesIO()
        sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
        path.write_bytes(buf.getvalue())
        return path

    app = QApplication.instance() or QApplication([])

    # 1. URL validation catches empty, malformed, whitespace, and non-http URLs cleanly
    assert HamsterConsoleWindow._validate_custom_ref_source_url("")[0] is False
    assert HamsterConsoleWindow._validate_custom_ref_source_url("not_a_url")[0] is False
    assert HamsterConsoleWindow._validate_custom_ref_source_url("ftp://example.com/a.wav")[0] is False
    assert HamsterConsoleWindow._validate_custom_ref_source_url("https://bad host/a.wav")[0] is False
    assert HamsterConsoleWindow._validate_custom_ref_source_url("http://localhost:8000/index.json")[0] is True
    assert HamsterConsoleWindow._validate_custom_ref_source_url("https://github.com/user/repo")[0] is True

    # 2. _AudioDropDialog accepts real Qt QDropEvent for audio files & folders, rejects non-audio files
    ext_wav = _write_wav(tmp_path / "ext" / "交谈1.wav", 6.0)
    bad_txt = tmp_path / "ext" / "readme.txt"
    bad_txt.write_text("not audio", encoding="utf-8")

    dropped_batches: list[list[Path]] = []
    invalid_drops: list[bool] = []
    drop_dlg = _AudioDropDialog(
        on_audio_dropped=lambda ps: dropped_batches.append(ps),
        on_invalid_drop=lambda: invalid_drops.append(True),
    )
    try:
        mime_ok = QMimeData()
        mime_ok.setUrls([QUrl.fromLocalFile(str(ext_wav))])
        ev_ok = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            mime_ok,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        drop_dlg.dropEvent(ev_ok)
        assert ev_ok.isAccepted() is True
        assert dropped_batches == [[ext_wav.resolve()]]

        # Drop a folder containing audio + txt -> extracts only the audio file
        mime_dir = QMimeData()
        mime_dir.setUrls([QUrl.fromLocalFile(str(tmp_path / "ext"))])
        ev_dir = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            mime_dir,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        drop_dlg.dropEvent(ev_dir)
        assert len(dropped_batches) == 2 and dropped_batches[1] == [ext_wav.resolve()]

        # Drop unsupported non-audio file -> triggers invalid_drop callback
        mime_bad = QMimeData()
        mime_bad.setUrls([QUrl.fromLocalFile(str(bad_txt))])
        ev_bad = QDropEvent(
            QPointF(10, 10),
            Qt.DropAction.CopyAction,
            mime_bad,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        drop_dlg.dropEvent(ev_bad)
        assert ev_bad.isAccepted() is False and len(invalid_drops) == 1
    finally:
        drop_dlg.close()

    # 3. Claim dialog ingests dropped audio, auto-checks it, and returns it; custom source prompt saves valid URL
    wb = tmp_path / "wb_drop_prompt"
    (wb / "data").mkdir(parents=True)
    AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True).save(
        wb / "data" / "config.json"
    )
    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()

        # Test claim dialog with dropped external audio file (no Downloads dependency)
        from arknights_voice.ui import console_window as _cw

        monkeypatch.setattr(_cw, "scan_recent_downloads", lambda **kwargs: [])

        def _fake_claim_exec(self_dlg: _AudioDropDialog) -> int:
            assert self_dlg.acceptDrops() is True
            assert self_dlg.ingest_dropped_paths([ext_wav]) == 1
            return int(QDialog.DialogCode.Accepted)

        monkeypatch.setattr(_AudioDropDialog, "exec", _fake_claim_exec)
        claimed = ctrl.console._open_claim_recent_downloads_dialog(ctrl.console, "阿米娅")
        assert claimed == [ext_wav.resolve()]

        # Test custom source error-prompt dialog: rejects bad URL inline, accepts valid URL and persists to config
        def _fake_prompt_exec(self_dlg: QDialog) -> int:
            line_edits = self_dlg.findChildren(QLineEdit)
            assert len(line_edits) == 1
            save_btns = [b for b in self_dlg.findChildren(QPushButton) if "保存" in b.text()]
            assert len(save_btns) == 1
            # First try invalid URL -> dialog must NOT accept
            line_edits[0].setText("invalid-url-without-scheme")
            save_btns[0].click()
            assert self_dlg.result() != int(QDialog.DialogCode.Accepted)
            # Then fill valid URL -> dialog accepts cleanly
            line_edits[0].setText("https://my-custom.example/voices/{char_id}/sample.wav")
            save_btns[0].click()
            return self_dlg.result()

        monkeypatch.setattr(QDialog, "exec", _fake_prompt_exec)
        saved_url = ctrl.console._prompt_custom_ref_source_dialog(
            ctrl.console,
            error_reason="尚未配置自定义远程参考音频源 URL。",
            current_url="",
        )
        assert saved_url == "https://my-custom.example/voices/{char_id}/sample.wav"
        assert ctrl.config.custom_ref_audio_source_url == saved_url
        assert ctrl.console.custom_ref_source_edit.text() == saved_url
        assert AppConfig.load(wb / "data" / "config.json").custom_ref_audio_source_url == saved_url
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_functional_mirror_and_ref_source_probes_registry_delete_and_delay_parser(tmp_path: Path) -> None:
    import io
    import soundfile as sf
    from arknights_voice.routing.remote_ref_audio import RemoteRefAudioFetcher
    from arknights_voice.script_parser.avg_txt_parser import parse_avg_txt
    from arknights_voice.script_parser.remote_catalog import ArknightsGameDataFetcher

    # 1. [delay=0.5] / [delay=1] bare directives must NOT be ingested as narration
    script_txt = (
        '[name="模糊的声音"]……抱歉……\n'
        '[delay=0.5]\n'
        '[delay=1]\n'
        '[name="？？？"]博士……\n'
    )
    parsed = parse_avg_txt(script_txt, stage_id="0_welcome_to_guide", chapter_id="main_0")
    assert len(parsed) == 2
    assert all("delay" not in ln.text.lower() for ln in parsed)

    def _make_wav_bytes(dur_s: float = 2.0, sr: int = 24000) -> bytes:
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        wave = 0.2 * np.sin(2.0 * np.pi * 440.0 * t)
        buf = io.BytesIO()
        sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
        return buf.getvalue()

    wav_sample = _make_wav_bytes(2.5)
    valid_story_table = {
        "main_0": {
            "id": "main_0",
            "name": "序章",
            "entryType": "MAINLINE",
            "infoUnlockDatas": [
                {
                    "storyId": "main_0_1",
                    "storyCode": "0-1",
                    "storyName": "坍塌",
                    "avgTag": "行动前",
                    "storyTxt": "obt/main/level_main_00-01_beg",
                }
            ],
        }
    }

    def _probe_handler(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u in (
            "https://good-story.example/repo/zh_CN/gamedata/excel/story_review_table.json",
            "https://good-proxy.example/https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master/zh_CN/gamedata/excel/story_review_table.json",
        ):
            return httpx.Response(200, json=valid_story_table)
        if u == "https://html-site.example/repo/zh_CN/gamedata/excel/story_review_table.json":
            return httpx.Response(200, content=b"<!DOCTYPE html><html><body>Hello</body></html>")
        if u == "https://wrong-json.example/repo/zh_CN/gamedata/excel/story_review_table.json":
            return httpx.Response(200, json={"characters": {"char_002_amiya": "a.wav"}})
        if u == "https://audio-tpl.example/voice_cn/char_002_amiya.wav":
            return httpx.Response(200, content=wav_sample)
        if u == "https://audio-html.example/voice_cn/char_002_amiya.wav":
            return httpx.Response(200, content=b"<html><body>Not audio</body></html>")
        if u == "https://audio-json.example/index.json":
            return httpx.Response(200, json={"char_002_amiya": "https://audio-tpl.example/voice_cn/char_002_amiya.wav"})
        if u == "https://story-as-audio.example/story_review_table.json":
            return httpx.Response(200, json=valid_story_table)
        return httpx.Response(404)

    transport = httpx.MockTransport(_probe_handler)

    # 2. Functional story mirror test_mirror_url (both full repo mirror & bare proxy origin!)
    fetcher = ArknightsGameDataFetcher(transport=transport)
    ok_s, msg_s = fetcher.test_mirror_url("https://good-story.example/repo")
    assert ok_s is True and "1 章 / 1 关" in msg_s
    ok_px, msg_px = fetcher.test_mirror_url("https://good-proxy.example")
    assert ok_px is True and "1 章 / 1 关" in msg_px
    ok_html, msg_html = fetcher.test_mirror_url("https://html-site.example/repo")
    assert ok_html is False and "HTML" in msg_html
    ok_wj, msg_wj = fetcher.test_mirror_url("https://wrong-json.example/repo")
    assert ok_wj is False and "infoUnlockDatas" in msg_wj
    ok_404, msg_404 = fetcher.test_mirror_url("https://missing-404.example/repo")
    assert ok_404 is False and "404" in msg_404

    # 3. Functional remote reference audio probe (RAM-only, zero disk writes)
    with httpx.Client(transport=transport) as hc:
        ok_a, msg_a = RemoteRefAudioFetcher("https://audio-tpl.example/voice_cn/{char_id}.wav", http_client=hc).test_source_connection()
        assert ok_a is True and "24000Hz" in msg_a

        ok_aj, msg_aj = RemoteRefAudioFetcher("https://audio-json.example/index.json", http_client=hc).test_source_connection()
        assert ok_aj is True and "JSON 音频清单" in msg_aj

        ok_ah, msg_ah = RemoteRefAudioFetcher("https://audio-html.example/voice_cn/{char_id}.wav", http_client=hc).test_source_connection()
        assert ok_ah is False and "HTML" in msg_ah

        ok_sa, msg_sa = RemoteRefAudioFetcher("https://story-as-audio.example/story_review_table.json", http_client=hc).test_source_connection()
        assert ok_sa is False and "剧情目录 JSON" in msg_sa

    # 4. Settings UI async test buttons & Voice Registry deletion (preserving story .ogg cache)
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb_probe_del"
    (wb / "data").mkdir(parents=True)
    AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True).save(
        wb / "data" / "config.json"
    )
    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        ctrl.remote_fetcher._transport = transport
        ctrl._ref_audio_http_transport = transport

        # Settings button: test story mirror
        ctrl.console.mirror_edit.setText("https://good-story.example/repo")
        ctrl.console._handle_test_story_mirror()
        t0 = time.perf_counter()
        while not ctrl.console.btn_test_mirror.isEnabled() and (time.perf_counter() - t0) < 3.0:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert ctrl.console.btn_test_mirror.isEnabled() is True
        assert "校验通过" in ctrl.console.mirror_test_lbl.text()

        # Settings button: test remote ref audio source (functional mismatch caught!)
        ctrl.console.custom_ref_source_edit.setText("https://story-as-audio.example/story_review_table.json")
        ctrl.console._handle_test_ref_source()
        t0 = time.perf_counter()
        while not ctrl.console.btn_test_ref_source.isEnabled() and (time.perf_counter() - t0) < 3.0:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert ctrl.console.btn_test_ref_source.isEnabled() is True
        assert "剧情目录 JSON" in ctrl.console.ref_source_test_lbl.text()

        # Registry deletion: deletes voice_registry rows WITHOUT touching story .ogg cache; optional archive cleanup
        ctrl.router.route("阿米娅", sprite_id="char_002_amiya")
        ctrl.router.route("模糊的声音", sprite_id="")
        archived_dir = ctrl.config.ref_audio_dir / "char_002_amiya"
        archived_dir.mkdir(parents=True, exist_ok=True)
        (archived_dir / "sample.wav").write_bytes(wav_sample)

        ogg_buf = io.BytesIO()
        sf.write(ogg_buf, np.zeros(2400, dtype=np.float32), 24000, format="OGG", subtype="VORBIS")
        ctrl.cache_store.save_synthesized_audio(
            line_uuid="st_keep__00000",
            stage_id="st_keep",
            chapter_id="ch_keep",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="博士。",
            content_hash="h1",
            audio_bytes=ogg_buf.getvalue(),
        )

        # Delete 模糊的声音 without touching archive or story cache
        del_cnt, rem_dirs = ctrl.console.delete_registry_rows_direct([("模糊的声音", "")], also_delete_archived_ref=False)
        assert del_cnt == 1 and rem_dirs == 0
        assert ctrl.registry_repo.get("模糊的声音", "") is None
        assert archived_dir.is_dir()

        # Delete 阿米娅 with also_delete_archived_ref=True -> removes ref archive, keeps story .ogg intact!
        del_cnt2, rem_dirs2 = ctrl.console.delete_registry_rows_direct(
            [("阿米娅", "char_002_amiya")],
            also_delete_archived_ref=True,
        )
        assert del_cnt2 == 1 and rem_dirs2 == 1
        assert not archived_dir.exists()
        kept_rec = ctrl.cache_store.get_by_uuid("st_keep__00000")
        assert kept_rec is not None and ctrl.cache_store.resolve_audio_path(kept_rec.audio_path).is_file()
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_one_click_prts_voiced_operators_import_and_gender_pairing(tmp_path: Path, monkeypatch) -> None:
    # 1. Pure parser tests: strip /语音记录, collapse promotion forms (阿米娅近卫/医疗), keep alters, drop temp units
    raw_titles = [
        "阿米娅/语音记录",
        "阿米娅(近卫)/语音记录",
        "阿米娅(医疗)/语音记录",
        "阿米娅（近卫）/语音记录",
        "耀骑士临光/语音记录",
        "假日威龙陈/语音记录",
        "棘刺/语音记录",
        "泥岩/语音记录",
        "暮落/语音记录",
        "断罪者/语音记录",
        "Sharp(卫戍协议)/语音记录",
        "Template:干员语音/语音记录",
        "干员一览",
        "阿米娅/语音记录/子页",
    ]
    parsed = parse_voiced_operator_pages(raw_titles, merge_promotion_forms=True)
    assert parsed == ["假日威龙陈", "断罪者", "暮落", "棘刺", "泥岩", "耀骑士临光", "阿米娅"]

    # 2. End-to-end paginated PRTS Category:干员语音 + auto gender sync + non-destructive one-click UI import
    app = QApplication.instance() or QApplication([])
    modal_calls: list[tuple[str, str]] = []
    monkeypatch.setattr(dialogs, "show_info", lambda _p, t, m: modal_calls.append(("info", f"{t}:{m}")))
    monkeypatch.setattr(dialogs, "show_warning", lambda _p, t, m: modal_calls.append(("warn", f"{t}:{m}")))

    # Prepare a local voice library containing a clip for 泥岩 (char_311_mudrok)
    import soundfile as sf

    voice_lib = tmp_path / "voice_lib"
    mudrock_dir = voice_lib / "char_311_mudrok"
    mudrock_dir.mkdir(parents=True, exist_ok=True)
    sf.write(str(mudrock_dir / "交谈1.wav"), np.zeros(16000 * 3, dtype=np.float32), 16000)

    wb = tmp_path / "wb_voiced"
    wb.mkdir()
    cfg = AppConfig(
        data_dir=str(wb / "data"),
        auto_start_local_tts=False,
        l1_warning_acknowledged=True,
        local_voice_library_dir=str(voice_lib),
    )
    cfg.save(wb / "data" / "config.json")

    def _prts_handler(request: httpx.Request) -> httpx.Response:
        params = dict(request.url.params)
        if params.get("action") == "cargoquery":
            return httpx.Response(
                200,
                json={
                    "cargoquery": [
                        {"title": {"page": "阿米娅", "charId": "char_002_amiya", "cn": "阿米娅", "en": "Amiya", "sex": "女"}},
                        {"title": {"page": "阿米娅(近卫)", "charId": "char_1001_amiya2", "cn": "阿米娅(近卫)", "en": "Amiya", "sex": "女"}},
                        {"title": {"page": "棘刺", "charId": "char_293_thorns", "cn": "棘刺", "en": "Thorns", "sex": "男"}},
                        {"title": {"page": "泥岩", "charId": "char_311_mudrok", "cn": "泥岩", "en": "Mudrock", "sex": "女"}},
                        {"title": {"page": "耀骑士临光", "charId": "char_1014_nearl2", "cn": "耀骑士临光", "en": "Nearl the Radiant Knight", "sex": "女"}},
                        # Duplicate CN name 暮落: genderless temp char_512_aprot vs real male char_4025_aprot2
                        {"title": {"page": "暮落(肉鸽)", "charId": "char_512_aprot", "cn": "暮落", "en": "Shalem", "sex": ""}},
                        {"title": {"page": "暮落", "charId": "char_4025_aprot2", "cn": "暮落", "en": "Shalem", "sex": "男"}},
                        {"title": {"page": "断罪者", "charId": "char_159_peacok", "cn": "断罪者", "en": "Conviction", "sex": "断罪"}},
                    ]
                },
            )
        if params.get("list") == "categorymembers" and params.get("cmtitle") == "Category:干员语音":
            if not params.get("cmcontinue"):
                return httpx.Response(
                    200,
                    json={
                        "continue": {"cmcontinue": "page|2"},
                        "query": {
                            "categorymembers": [
                                {"title": "阿米娅/语音记录"},
                                {"title": "阿米娅(近卫)/语音记录"},
                                {"title": "阿米娅(医疗)/语音记录"},
                                {"title": "棘刺/语音记录"},
                                {"title": "Sharp(卫戍协议)/语音记录"},
                            ]
                        },
                    },
                )
            return httpx.Response(
                200,
                json={
                    "query": {
                        "categorymembers": [
                            {"title": "泥岩/语音记录"},
                            {"title": "耀骑士临光/语音记录"},
                            {"title": "暮落/语音记录"},
                            {"title": "断罪者/语音记录"},
                        ]
                    }
                },
            )
        if params.get("titles") == "Widget:Data_Char":
            return httpx.Response(200, json={"query": {"pages": {"1": {"revisions": [{"slots": {"main": {"*": ""}}}]}}}})
        return httpx.Response(404, text="not found")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    mock_http = httpx.Client(transport=httpx.MockTransport(_prts_handler))
    try:
        ctrl.prts_client.close()
        ctrl.prts_client = PrtsMetadataClient(http_client=mock_http)
        ctrl.router.prts_client = ctrl.prts_client

        # Seed two pre-existing rows:
        # 1) Locked MiniMax 阿米娅 with custom voice_id & ref_audio
        ctrl.registry_repo.set_user_lock(
            "阿米娅",
            "char_002_amiya",
            "prts_op_amiya_custom",
            speed_ratio=1.08,
            ref_audio_path=str(tmp_path / "amiya_custom.wav"),
            ref_text="博士，您还有许多事情需要处理。",
        )
        # 2) Unlocked 棘刺 with user-edited voice/speed that MUST also stay untouched on import
        ctrl.registry_repo.resolve_or_register(
            "棘刺",
            "char_293_thorns",
            lambda: ctrl.router.assigner.allocate_voice("棘刺", "char_293_thorns", "male")[0],
            source="script_exact",
        )
        ctrl.registry_repo.update_unlocked_voice("棘刺", "char_293_thorns", "zm_099", speed_ratio=1.11)

        # Click one-click voiced operator import button (NO preview or completion modal!)
        ctrl.console.tabs.setCurrentIndex(1)
        ctrl.console.resize(980, 660)
        ctrl.console.show()
        app.processEvents()
        ctrl.console.btn_import_voiced_ops.click()
        t0 = time.perf_counter()
        while (not ctrl.console.btn_import_voiced_ops.isEnabled() or ctrl._importing_voiced_ops) and (time.perf_counter() - t0) < 5.0:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

        assert modal_calls == []
        assert ctrl.console.btn_import_voiced_ops.isEnabled() is True
        assert ctrl.console.reg_import_status_lbl.isVisible() is True
        assert "新增入表 4 名" in ctrl.console.reg_import_status_lbl.text()
        assert "原样保留已有 2 名" in ctrl.console.reg_import_status_lbl.text()

        # Verify total table rows == 6 (阿米娅, 棘刺, 泥岩, 耀骑士临光, 暮落, 断罪者 — NO 阿米娅(近卫) duplicate!)
        all_rows = ctrl.registry_repo.list_all()
        by_name = {e.display_name: e for e in all_rows}
        assert set(by_name.keys()) == {"阿米娅", "棘刺", "泥岩", "耀骑士临光", "暮落", "断罪者"}
        assert len(all_rows) == 6
        assert ctrl.console.reg_table.rowCount() == 6

        # Existing rows MUST be 100% preserved
        assert by_name["阿米娅"].base_voice_id == "prts_op_amiya_custom"
        assert by_name["阿米娅"].source == "user_locked"
        assert by_name["阿米娅"].speed_ratio == 1.08
        assert by_name["阿米娅"].ref_audio_path.endswith("amiya_custom.wav")
        assert by_name["棘刺"].base_voice_id == "zm_099"
        assert by_name["棘刺"].speed_ratio == 1.11
        assert by_name["棘刺"].source == "script_exact"

        # Newly imported operators paired with PRTS gender index + canonical playable char_id
        assert by_name["泥岩"].sprite_id == "char_311_mudrok"
        assert by_name["泥岩"].base_voice_id.startswith("zf_")
        assert by_name["泥岩"].ref_audio_path.endswith("交谈1.wav")  # auto-claimed from local voice library!
        assert by_name["耀骑士临光"].sprite_id == "char_1014_nearl2"
        assert by_name["耀骑士临光"].base_voice_id.startswith("zf_")
        assert by_name["暮落"].sprite_id == "char_4025_aprot2"  # preferred playable ID over char_512_aprot!
        assert by_name["暮落"].base_voice_id.startswith("zm_")
        assert by_name["断罪者"].sprite_id == "char_159_peacok"
        assert ctrl.console._build_prts_voice_page_url("断罪者").endswith("/%E8%AF%AD%E9%9F%B3%E8%AE%B0%E5%BD%95")

        # Persisted voiced_operators survives reload
        reloaded_meta = PrtsMetadataStore(wb / "data" / "prts_metadata_cache.json")
        assert set(reloaded_meta.voiced_operators) == {"阿米娅", "棘刺", "泥岩", "耀骑士临光", "暮落", "断罪者"}
        assert reloaded_meta.resolve_operator_char_id("暮落") == "char_4025_aprot2"

        # Second click is fully idempotent: 0 newly added, 6 preserved, still 6 rows total
        ctrl.console.btn_import_voiced_ops.click()
        t1 = time.perf_counter()
        while (not ctrl.console.btn_import_voiced_ops.isEnabled() or ctrl._importing_voiced_ops) and (time.perf_counter() - t1) < 5.0:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()
        assert len(ctrl.registry_repo.list_all()) == 6
        assert "新增入表 0 名" in ctrl.console.reg_import_status_lbl.text()
        assert modal_calls == []
    finally:
        mock_http.close()
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()
