"""Tests for multi-protocol cloud TTS adapters (MiniMax / Qwen / OpenAI), China-direct mirrors, and taskbar identity."""
from __future__ import annotations

import io
import json
from pathlib import Path

import httpx
import numpy as np
from PySide6.QtWidgets import QApplication
import soundfile as sf

from arknights_voice.script_parser.remote_catalog import (
    DEFAULT_MIRRORS,
    ArknightsGameDataFetcher,
    build_mirrors_with_custom,
)
from arknights_voice.shared.config import AppConfig
from arknights_voice.shared.models import SpeakerMeta, SynthesisRequest, VoiceParams
from arknights_voice.tts_client.client import (
    TtsClientError,
    TtsHttpClient,
    resolve_cloud_voice_id,
    resolve_endpoint_url,
    transcode_to_ogg_vorbis,
)
from arknights_voice.ui.main_app import ArknightsVoiceApp


def _make_audio_bytes(fmt: str = "WAV") -> bytes:
    sr = 24000
    t = np.linspace(0, 0.2, int(sr * 0.2), endpoint=False, dtype=np.float32)
    wave = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    if fmt == "OGG":
        sf.write(buf, wave, sr, format="OGG", subtype="VORBIS")
    else:
        sf.write(buf, wave, sr, format=fmt)
    return buf.getvalue()


def test_endpoint_normalization_and_voice_mapping() -> None:
    assert resolve_endpoint_url("https://api.minimaxi.com", "minimax") == "https://api.minimaxi.com/v1/t2a_v2"
    assert resolve_endpoint_url("https://api.minimaxi.com/v1", "minimax") == "https://api.minimaxi.com/v1/t2a_v2"
    assert resolve_endpoint_url("https://api.minimax.io/v1/t2a_v2", "minimax") == "https://api.minimax.io/v1/t2a_v2"

    assert (
        resolve_endpoint_url("https://dashscope.aliyuncs.com", "qwen_dashscope")
        == "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
    )
    assert resolve_endpoint_url("https://api.openai.com", "openai") == "https://api.openai.com/v1/audio/speech"
    assert resolve_endpoint_url("https://api.siliconflow.cn/v1", "openai") == "https://api.siliconflow.cn/v1/audio/speech"

    # Internal Kokoro IDs map deterministically by gender, while custom/cloned vendor voice_ids pass through verbatim
    mm_f = resolve_cloud_voice_id("zf_001", "minimax", "阿米娅")
    mm_m = resolve_cloud_voice_id("zm_010", "minimax", "银灰")
    assert mm_f != mm_m and not mm_f.startswith("zf_") and not mm_m.startswith("zm_")
    assert resolve_cloud_voice_id("my_cloned_amiya_2026", "minimax", "阿米娅") == "my_cloned_amiya_2026"
    assert resolve_cloud_voice_id("qwen_custom_voice_99", "qwen_dashscope", "凯尔希") == "qwen_custom_voice_99"
    assert resolve_cloud_voice_id("cosyvoice_custom_01", "openai", "博士") == "cosyvoice_custom_01"

    # Audio transcoding from WAV, MP3, FLAC, streaming unknown-length FLAC, & OGG produces valid OGG Vorbis
    for fmt in ("WAV", "MP3", "FLAC", "OGG"):
        ogg, dur_ms, sr = transcode_to_ogg_vorbis(_make_audio_bytes(fmt))
        assert ogg[:4] == b"OggS"
        assert dur_ms >= 150 and sr == 24000

    # Streaming FLAC with total_samples == 0 (MiniMax-style header that previously crashed sf.read with 'array is too big')
    streaming_flac = bytearray(_make_audio_bytes("FLAC"))
    streaming_flac[21:26] = bytes([streaming_flac[21] & 0xF0, 0, 0, 0, 0])
    ogg_sf, dur_sf, sr_sf = transcode_to_ogg_vorbis(bytes(streaming_flac))
    assert ogg_sf[:4] == b"OggS"
    assert dur_sf >= 150 and sr_sf == 24000


def test_minimax_t2a_v2_protocol_hex_decode_retry_and_clone_passthrough() -> None:
    flac_bytes = _make_audio_bytes("FLAC")
    seen_payloads: list[dict] = []
    seen_auth: list[str] = []
    attempt_state = {"n": 0}

    def _handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.minimaxi.com/v1/t2a_v2"
        seen_auth.append(request.headers.get("Authorization", ""))
        body = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(body)
        if body["text"] == "__AUTH_FAIL__":
            return httpx.Response(200, json={"base_resp": {"status_code": 1004, "status_msg": "invalid api key"}})
        if body["text"] == "__RATE_LIMIT__":
            attempt_state["n"] += 1
            if attempt_state["n"] == 1:
                return httpx.Response(200, json={"base_resp": {"status_code": 1002, "status_msg": "rate limit"}})
        return httpx.Response(
            200,
            json={
                "base_resp": {"status_code": 0, "status_msg": "success"},
                "data": {"audio": flac_bytes.hex()},
                "extra_info": {"audio_length": 200},
            },
        )

    client = TtsHttpClient(
        base_url="https://api.minimaxi.com",
        api_key="mm-test-secret",
        protocol="minimax",
        model="speech-2.8-hd",
        transport=httpx.MockTransport(_handler),
    )
    client.RETRY_BACKOFFS = (0.01, 0.01)
    try:
        # 1. Cloned voice_id passes through verbatim and FLAC hex converts to OGG Vorbis
        res = client.synthesize(
            SynthesisRequest(
                task_id="mm_1",
                text="博士，欢迎回到罗德岛。",
                speaker_meta=SpeakerMeta(display_name="阿米娅"),
                voice_params=VoiceParams(base_voice_id="cloned_amiya_v2", speed_ratio=1.08),
            )
        )
        assert res.audio_bytes[:4] == b"OggS"
        assert res.duration_ms >= 150
        assert seen_auth[-1] == "Bearer mm-test-secret"
        assert seen_payloads[-1]["model"] == "speech-2.8-hd"
        assert seen_payloads[-1]["voice_setting"]["voice_id"] == "cloned_amiya_v2"
        assert seen_payloads[-1]["voice_setting"]["speed"] == 1.08

        # 2. Retryable business error 1002 retries and succeeds
        res_rl = client.synthesize(
            SynthesisRequest(
                task_id="mm_rl",
                text="__RATE_LIMIT__",
                speaker_meta=SpeakerMeta(display_name="测试"),
                voice_params=VoiceParams(base_voice_id="zf_001", speed_ratio=1.0),
            )
        )
        assert res_rl.audio_bytes[:4] == b"OggS"
        assert attempt_state["n"] == 2

        # 3. Auth error 1004 MUST NOT retry
        before_cnt = len(seen_payloads)
        try:
            client.synthesize(
                SynthesisRequest(
                    task_id="mm_auth",
                    text="__AUTH_FAIL__",
                    speaker_meta=SpeakerMeta(display_name="测试"),
                    voice_params=VoiceParams(base_voice_id="zf_001", speed_ratio=1.0),
                )
            )
            raise AssertionError("Expected auth failure")
        except TtsClientError as exc:
            assert exc.code == "1004"
        assert len(seen_payloads) == before_cnt + 1

        # 4. test_connection succeeds with short cloud probe
        ok, msg = client.test_connection(is_cloud=True)
        assert ok is True and "minimax" in msg and "speech-2.8-hd" in msg
    finally:
        client.close()


def test_qwen_dashscope_and_openai_protocols() -> None:
    wav_bytes = _make_audio_bytes("WAV")
    oss_auth_headers: list[str | None] = []
    qwen_payloads: list[dict] = []

    def _qwen_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            assert str(request.url) == "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
            assert request.headers.get("Authorization") == "Bearer sk-dash-test"
            qwen_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"output": {"audio": {"url": "https://dashscope-oss.example.com/temp/out.wav?sig=abc"}}},
            )
        # Signed OSS download MUST NOT receive DashScope Authorization header!
        oss_auth_headers.append(request.headers.get("Authorization"))
        return httpx.Response(200, content=wav_bytes)

    q_client = TtsHttpClient(
        base_url="https://dashscope.aliyuncs.com",
        api_key="sk-dash-test",
        protocol="qwen_dashscope",
        model="qwen3-tts-flash",
        transport=httpx.MockTransport(_qwen_handler),
    )
    try:
        res = q_client.synthesize(
            SynthesisRequest(
                task_id="qw_1",
                text="通义千问测试。",
                speaker_meta=SpeakerMeta(display_name="凯尔希"),
                voice_params=VoiceParams(base_voice_id="qwen_clone_kaltsit", speed_ratio=1.0),
            )
        )
        assert res.audio_bytes[:4] == b"OggS"
        assert qwen_payloads[0]["model"] == "qwen3-tts-flash"
        assert qwen_payloads[0]["input"]["voice"] == "qwen_clone_kaltsit"
        assert oss_auth_headers == [None]
    finally:
        q_client.close()

    # OpenAI compatible TTS
    oai_payloads: list[dict] = []

    def _oai_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "https://api.siliconflow.cn/v1/audio/speech"
        oai_payloads.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, content=wav_bytes)

    o_client = TtsHttpClient(
        base_url="https://api.siliconflow.cn/v1",
        api_key="sk-sf-test",
        protocol="openai",
        model="FunAudioLLM/CosyVoice2-0.5B",
        transport=httpx.MockTransport(_oai_handler),
    )
    try:
        res_o = o_client.synthesize(
            SynthesisRequest(
                task_id="oai_1",
                text="硅基流动测试。",
                speaker_meta=SpeakerMeta(display_name="银灰"),
                voice_params=VoiceParams(base_voice_id="zm_005", speed_ratio=0.95),
            )
        )
        assert res_o.audio_bytes[:4] == b"OggS"
        assert oai_payloads[0]["model"] == "FunAudioLLM/CosyVoice2-0.5B"
        assert oai_payloads[0]["voice"] in {"onyx", "echo", "ash", "fable"}
        assert oai_payloads[0]["speed"] == 0.95
    finally:
        o_client.close()


def test_china_direct_mirrors_custom_override_and_settings_ui(tmp_path: Path) -> None:
    # 1. Default mirrors prioritize verified China-direct hosts over raw GitHub
    assert "hk.gh-proxy.com" in DEFAULT_MIRRORS[0]
    assert any("jsd.onmicrosoft.cn" in m for m in DEFAULT_MIRRORS[:3])
    assert "raw.githubusercontent.com" in DEFAULT_MIRRORS[-1]

    # 2. Custom mirror prefix auto-prepends and supports bare proxy host
    custom_bare = build_mirrors_with_custom("https://my-fast-mirror.cn")
    assert custom_bare[0] == "https://my-fast-mirror.cn/https://raw.githubusercontent.com/Kengxxiao/ArknightsGameData/master"
    assert len(custom_bare) == len(DEFAULT_MIRRORS) + 1

    fetcher = ArknightsGameDataFetcher(custom_mirror="https://custom.cn/repo")
    assert fetcher.mirrors[0] == "https://custom.cn/repo"
    fetcher.set_custom_mirror("")
    assert fetcher.mirrors == DEFAULT_MIRRORS

    # 3. Settings UI presets, model combo, custom mirror persistence & cloud health check
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    AppConfig(data_dir=str(wb / "data"), auto_start_local_tts=False, l1_warning_acknowledged=True).save(
        wb / "data" / "config.json"
    )
    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    try:
        ctrl.console._health_timer.stop()
        # Apply MiniMax preset via UI helper
        ctrl.console._apply_tts_preset("L3", "minimax", "https://api.minimaxi.com/v1/t2a_v2", "speech-2.8-hd")
        assert ctrl.console.tier_combo.currentData() == "L3"
        assert ctrl.console.protocol_combo.currentData() == "minimax"
        assert ctrl.console.model_combo.currentText() == "speech-2.8-hd"
        assert ctrl.console.endpoint_edit.text() == "https://api.minimaxi.com/v1/t2a_v2"

        # Enter custom model & custom mirror & API key and save config (without popup)
        ctrl.console.model_combo.setCurrentText("speech-2.6-turbo")
        ctrl.console.mirror_edit.setText("https://my-mirror.cn")
        ctrl.console.api_key_edit.setText("sk-minimax-demo-key")
        from arknights_voice.ui import dialogs as _dlg
        orig_info = _dlg.show_info
        _dlg.show_info = lambda *a, **k: None
        try:
            ctrl.console._handle_save_settings()
        finally:
            _dlg.show_info = orig_info

        assert ctrl.tts_client.protocol == "minimax"
        assert ctrl.tts_client.model == "speech-2.6-turbo"
        assert ctrl.remote_fetcher.mirrors[0].startswith("https://my-mirror.cn/")
        ok_health, health_msg = ctrl.check_backend_health()
        assert ok_health is True and "minimax" in health_msg and "speech-2.6-turbo" in health_msg

        # 4. Clicking '测试连接' MUST deliver worker-thread result back to UI thread and re-enable button
        import time
        from arknights_voice.ui import console_window as _cw

        class _FakeProbeClient:
            def __init__(self, *a, **k) -> None:
                self.model = k.get("model", "")
                self.protocol = k.get("protocol", "")

            def test_connection(self, is_cloud: bool = False) -> tuple[bool, str]:
                return True, f"连接成功 ({self.protocol} / {self.model})"

            def close(self) -> None:
                pass

        orig_cls = _cw.TtsHttpClient
        _cw.TtsHttpClient = _FakeProbeClient  # type: ignore[assignment]
        try:
            ctrl.console._handle_test_connection()
            t0 = time.perf_counter()
            while not ctrl.console.btn_test_conn.isEnabled() and (time.perf_counter() - t0) < 3.0:
                app.processEvents()
                time.sleep(0.02)
            app.processEvents()
            assert ctrl.console.btn_test_conn.isEnabled() is True
            assert "连接成功" in ctrl.console.conn_result_lbl.text()
            assert "speech-2.6-turbo" in ctrl.console.conn_result_lbl.text()
        finally:
            _cw.TtsHttpClient = orig_cls
        app.processEvents()
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_minimax_voice_clone_audio_prep_client_and_app_workflow(tmp_path: Path, monkeypatch) -> None:
    import time
    import numpy as np
    import soundfile as sf
    from arknights_voice.tts_client.client import (
        TtsClientError,
        TtsHttpClient,
        gather_sibling_clips_for_minimax,
        generate_minimax_voice_id,
        prepare_minimax_clone_wav_bytes,
        resolve_minimax_api_origin,
        validate_minimax_voice_id,
    )
    from arknights_voice.ui import dialogs

    def _write_audio(path: Path, dur_s: float, fmt: str = "WAV", sr: int = 24000) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        t = np.linspace(0.0, dur_s, int(sr * dur_s), endpoint=False, dtype=np.float32)
        wave = 0.15 * np.sin(2.0 * np.pi * 330.0 * t)
        if fmt == "OGG":
            sf.write(str(path), wave, sr, format="OGG", subtype="VORBIS")
        else:
            sf.write(str(path), wave, sr, format="WAV", subtype="PCM_16")
        return path

    # 1. voice_id validation & generation rules
    assert validate_minimax_voice_id("prts_amiya_01")[0] is True
    assert validate_minimax_voice_id("short12")[0] is False  # < 8 chars
    assert validate_minimax_voice_id("1starts_digit")[0] is False
    assert validate_minimax_voice_id("prts_bad_end_")[0] is False
    assert validate_minimax_voice_id("prts_中文_001")[0] is False
    gen_id = generate_minimax_voice_id("阿米娅", "avg_002")
    assert validate_minimax_voice_id(gen_id)[0] is True
    assert resolve_minimax_api_origin("https://api.minimaxi.com/v1/t2a_v2") == "https://api.minimaxi.com"

    # 2. Audio preparation: OGG auto-transcode, multi-clip concat, and <10s rejection
    ogg_11s = _write_audio(tmp_path / "amiya_11s.ogg", 11.0, fmt="OGG")
    raw_b, fname, ctype, dur_s = prepare_minimax_clone_wav_bytes([ogg_11s])
    assert fname.endswith(".wav") and ctype == "audio/wav" and dur_s >= 10.5 and raw_b[:4] == b"RIFF"

    short_a = _write_audio(tmp_path / "short_a.wav", 6.0)
    short_b = _write_audio(tmp_path / "short_b.wav", 6.0)
    merged_b, _, _, merged_dur = prepare_minimax_clone_wav_bytes([short_a, short_b])
    assert merged_b[:4] == b"RIFF" and 12.0 <= merged_dur <= 12.6

    try:
        prepare_minimax_clone_wav_bytes([short_a])
        assert False, "Expected AUDIO_TOO_SHORT for 6s single clip"
    except TtsClientError as exc:
        assert exc.code == "AUDIO_TOO_SHORT"

    # 3. Safe sibling clip gathering: char folder gathers siblings; flat folder strictly filters by prefix
    char_dir = tmp_path / "char_002_amiya"
    c1 = _write_audio(char_dir / "cn_001.wav", 5.5)
    c2 = _write_audio(char_dir / "cn_002.wav", 6.5)
    gathered_char = gather_sibling_clips_for_minimax(c1)
    assert c1 in gathered_char and c2 in gathered_char

    flat_dir = tmp_path / "voices"
    f_a1 = _write_audio(flat_dir / "阿米娅_01.wav", 5.5)
    f_a2 = _write_audio(flat_dir / "阿米娅_02.wav", 6.5)
    f_k1 = _write_audio(flat_dir / "凯尔希_01.wav", 8.0)
    gathered_flat = gather_sibling_clips_for_minimax(f_a1)
    assert f_a1 in gathered_flat and f_a2 in gathered_flat and f_k1 not in gathered_flat

    # 4. Client upload + voice_clone HTTP contract & error translation
    upload_purposes: list[str] = []
    clone_payloads: list[dict] = []

    def _clone_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/files/upload":
            body_text = request.content.decode("latin-1", errors="ignore")
            purpose = "prompt_audio" if "prompt_audio" in body_text else "voice_clone"
            upload_purposes.append(purpose)
            fid = 90002 if purpose == "prompt_audio" else 90001
            return httpx.Response(
                200,
                json={
                    "file": {"file_id": fid, "filename": "clone_sample.wav", "purpose": purpose},
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                },
            )
        if request.url.path == "/v1/voice_clone":
            payload = json.loads(request.content.decode("utf-8"))
            clone_payloads.append(payload)
            if payload.get("voice_id") == "prts_unverified_01":
                return httpx.Response(200, json={"base_resp": {"status_code": 2038, "status_msg": "no permission"}})
            return httpx.Response(
                200,
                json={
                    "input_sensitive": False,
                    "demo_audio": "",
                    "base_resp": {"status_code": 0, "status_msg": "success"},
                },
            )
        return httpx.Response(404)

    prompt_5s = _write_audio(tmp_path / "prompt_5s.wav", 5.0)
    mm_client = TtsHttpClient(
        base_url="https://api.minimaxi.com/v1/t2a_v2",
        api_key="sk-test-minimax",
        protocol="minimax",
        model="speech-2.8-hd",
        transport=httpx.MockTransport(_clone_handler),
    )
    try:
        res = mm_client.clone_minimax_from_local_files(
            audio_paths=[c1, c2],
            voice_id="prts_amiya_clone01",
            prompt_audio_path=prompt_5s,
            prompt_text="博士，你还有好多事情需要处理呢",
        )
        assert res["voice_id"] == "prts_amiya_clone01"
        assert res["file_id"] == 90001
        assert upload_purposes == ["voice_clone", "prompt_audio"]
        assert clone_payloads[0]["clone_prompt"]["prompt_audio"] == 90002
        assert clone_payloads[0]["clone_prompt"]["prompt_text"].endswith("。")

        # Error code 2038 translates to friendly real-name verification hint
        try:
            mm_client.clone_minimax_voice(90001, "prts_unverified_01")
            assert False, "Expected 2038 TtsClientError"
        except TtsClientError as exc:
            assert exc.code == "2038" and "实名认证" in str(exc)
    finally:
        mm_client.close()

    # 5. End-to-end App background batch clone: locks primary + unlocked sibling sprite & invalidates old audio
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb_clone"
    (wb / "data").mkdir(parents=True)
    cfg = AppConfig(
        data_dir=str(wb / "data"),
        tts_tier="L3",
        tts_protocol="minimax",
        tts_endpoint="https://api.minimaxi.com/v1/t2a_v2",
        tts_model="speech-2.8-hd",
        auto_start_local_tts=False,
        l1_warning_acknowledged=True,
    )
    cfg.set_api_key("sk-test-minimax")
    cfg.save(wb / "data" / "config.json")

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    ctrl.tts_client._transport = httpx.MockTransport(_clone_handler)
    done_msgs: list[str] = []
    monkeypatch.setattr(dialogs, "show_info", lambda _p, _t, txt: done_msgs.append(txt))
    monkeypatch.setattr(dialogs, "show_warning", lambda _p, _t, txt: done_msgs.append(txt))

    try:
        ctrl.console._health_timer.stop()
        # Seed two unlocked sprite variants of 阿米娅 + one old cached .ogg line
        ctrl.registry_repo.resolve_or_register("阿米娅", "avg_char_002_amiya", lambda: VoiceParams("zf_001"), source="script_exact")
        ctrl.registry_repo.resolve_or_register("阿米娅", "char_002_amiya_1", lambda: VoiceParams("zf_001"), source="script_exact")
        ctrl.cache_store.save_synthesized_audio(
            line_uuid="st1__00000",
            stage_id="st1",
            chapter_id="main_1",
            line_index=0,
            speaker_norm="阿米娅",
            text_norm="博士，醒醒。",
            content_hash="old_hash",
            audio_bytes=ogg_11s.read_bytes(),
        )

        started = ctrl.start_minimax_voice_clone_batch(
            [
                {
                    "display_name": "阿米娅",
                    "sprite_id": "avg_char_002_amiya",
                    "voice_id": "prts_amiya_live01",
                    "speed_ratio": 1.0,
                    "audio_paths": [str(ogg_11s)],
                }
            ]
        )
        assert started is True
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline and not done_msgs:
            app.processEvents()
            time.sleep(0.02)

        assert done_msgs and "成功 1 个" in done_msgs[0]
        e1 = ctrl.registry_repo.get("阿米娅", "avg_char_002_amiya")
        e2 = ctrl.registry_repo.get("阿米娅", "char_002_amiya_1")
        assert e1 is not None and e1.base_voice_id == "prts_amiya_live01" and e1.source == "user_locked"
        assert e2 is not None and e2.base_voice_id == "prts_amiya_live01" and e2.source == "user_locked"
        # Old cached line invalidated so next AFK re-synthesizes with cloned voice
        old_line = ctrl.cache_store.get_by_uuid("st1__00000")
        assert old_line is not None and old_line.status.value == 0
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()


def test_universal_seven_provider_synthesis_cloning_and_ui_switching(tmp_path: Path, monkeypatch) -> None:
    import base64
    import io
    import time

    import numpy as np
    import pytest
    import soundfile as sf
    from PySide6.QtWidgets import QApplication

    from arknights_voice.shared.config import AppConfig
    from arknights_voice.tts_client.voice_cloner import (
        clone_voice_for_protocol,
        get_voice_clone_spec,
        resolve_clone_protocol,
    )
    from arknights_voice.ui import dialogs
    from arknights_voice.ui.main_app import ArknightsVoiceApp

    # Prepare a 6-second clean mono WAV sample for cloning & synthesis mock replies
    sr = 24000
    t = np.linspace(0.0, 6.0, int(sr * 6.0), endpoint=False, dtype=np.float32)
    wave = 0.12 * np.sin(2.0 * np.pi * 440.0 * t)
    sample_wav = tmp_path / "amiya_6s.wav"
    sf.write(str(sample_wav), wave, sr, format="WAV", subtype="PCM_16")
    wav_reply_buf = io.BytesIO()
    sf.write(wav_reply_buf, wave[: sr // 2], sr, format="WAV", subtype="PCM_16")
    wav_reply = wav_reply_buf.getvalue()

    # Auto-detection: OpenAI protocol pointed at siliconflow.cn resolves to siliconflow cloner
    assert resolve_clone_protocol("openai", "https://api.siliconflow.cn/v1/audio/speech") == "siliconflow"
    assert get_voice_clone_spec("qwen_dashscope").mode == "cloud_clone"
    assert get_voice_clone_spec("gpt_sovits_v2").mode == "local_zero_shot"
    assert get_voice_clone_spec("prts").mode == "unsupported"

    captured: list[tuple[str, str, dict]] = []

    def _multi_vendor_handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        hdrs = dict(request.headers)
        captured.append((request.method, url, hdrs))

        # 1. Qwen DashScope voice enrollment
        if url.endswith("/api/v1/services/audio/tts/customization"):
            body = json.loads(request.content.decode("utf-8"))
            assert body["model"] == "qwen-voice-enrollment"
            assert body["input"]["action"] == "create"
            assert body["input"]["audio"]["data"].startswith("data:audio/")
            return httpx.Response(200, json={"output": {"voice": "qwen_cloned_amiya_01"}})

        # 2. SiliconFlow upload + speech
        if url.endswith("/v1/uploads/audio/voice"):
            raw_txt = request.content.decode("utf-8", errors="ignore")
            assert "博士，请下达指令" in raw_txt
            return httpx.Response(200, json={"uri": "speech:sf_amiya:abc123"})
        if "siliconflow.cn" in url and url.endswith("/v1/audio/speech"):
            return httpx.Response(200, content=wav_reply, headers={"content-type": "audio/wav"})

        # 3. Volcengine Doubao clone + synthesis
        if url.endswith("/api/v1/mega_tts/audio/upload"):
            assert hdrs.get("authorization") == "Bearer;volc-tok-123"
            assert hdrs.get("resource-id") == "volc.megatts.voiceclone"
            body = json.loads(request.content.decode("utf-8"))
            assert body["appid"] == "app_999" and body["speaker_id"] == "S_amiya_01"
            assert body["audios"] and body["audios"][0]["audio_bytes"]
            return httpx.Response(200, json={"BaseResp": {"StatusCode": 0, "StatusMessage": "ok"}, "speaker_id": "S_amiya_01"})
        if url.endswith("/api/v1/tts"):
            assert hdrs.get("authorization") == "Bearer;volc-tok-123"
            body = json.loads(request.content.decode("utf-8"))
            assert body["app"]["appid"] == "app_999"
            if body["audio"]["voice_type"].startswith("S_"):
                assert body["app"]["cluster"] == "volcano_icl"
            return httpx.Response(
                200,
                json={"code": 3000, "message": "Success", "data": base64.b64encode(wav_reply).decode("ascii")},
            )

        # 4. Fish Audio clone + synthesis
        if url.endswith("/model"):
            assert hdrs.get("authorization") == "Bearer fish-key-1"
            return httpx.Response(200, json={"_id": "fish_model_abc123"})
        if "fish.audio" in url and url.endswith("/v1/tts"):
            assert hdrs.get("model") == "s1"
            body = json.loads(request.content.decode("utf-8"))
            assert body["reference_id"] == "fish_model_abc123"
            return httpx.Response(200, content=wav_reply, headers={"content-type": "audio/wav"})

        # 5. ElevenLabs IVC clone + synthesis
        if url.endswith("/v1/voices/add"):
            assert hdrs.get("xi-api-key") == "el-key-1"
            return httpx.Response(200, json={"voice_id": "el_voice_xyz789"})
        if "/v1/text-to-speech/el_voice_xyz789" in url:
            assert hdrs.get("xi-api-key") == "el-key-1"
            return httpx.Response(200, content=wav_reply, headers={"content-type": "audio/wav"})

        return httpx.Response(404, text=f"unmatched {url}")

    transport = httpx.MockTransport(_multi_vendor_handler)

    # A) Qwen DashScope clone
    c_qwen = TtsHttpClient(protocol="qwen_dashscope", api_key="qwen-k", model="qwen3-tts-vc", transport=transport)
    r_qwen = clone_voice_for_protocol(c_qwen, display_name="阿米娅", audio_paths=[sample_wav], seed_hint="char_002_amiya")
    assert r_qwen.voice_id == "qwen_cloned_amiya_01"
    c_qwen.close()

    # B) SiliconFlow clone (requires ref_text!) + synthesis
    c_sf = TtsHttpClient(protocol="siliconflow", api_key="sf-k", transport=transport)
    with pytest.raises(TtsClientError) as exc_sf:
        clone_voice_for_protocol(c_sf, display_name="阿米娅", audio_paths=[sample_wav], prompt_text="")
    assert exc_sf.value.code == "MISSING_REF_TEXT"
    r_sf = clone_voice_for_protocol(c_sf, display_name="阿米娅", audio_paths=[sample_wav], prompt_text="博士，请下达指令。")
    assert r_sf.voice_id == "speech:sf_amiya:abc123"
    s_sf = c_sf.synthesize(
        SynthesisRequest(
            task_id="sf1",
            text="你好",
            speaker_meta=SpeakerMeta("阿米娅"),
            voice_params=VoiceParams(r_sf.voice_id),
        )
    )
    assert s_sf.audio_bytes[:4] == b"OggS"
    c_sf.close()

    # C) Volcengine Doubao clone + synthesis
    c_volc = TtsHttpClient(
        protocol="volcengine_doubao",
        api_key="volc-tok-123",
        app_id="app_999",
        transport=transport,
    )
    r_volc = clone_voice_for_protocol(c_volc, display_name="阿米娅", audio_paths=[sample_wav], voice_id="S_amiya_01")
    assert r_volc.voice_id == "S_amiya_01"
    s_volc = c_volc.synthesize(
        SynthesisRequest(
            task_id="v1",
            text="你好",
            speaker_meta=SpeakerMeta("阿米娅"),
            voice_params=VoiceParams("S_amiya_01"),
        )
    )
    assert s_volc.audio_bytes[:4] == b"OggS"
    c_volc.close()

    # D) Fish Audio clone + synthesis
    c_fish = TtsHttpClient(protocol="fish_audio", api_key="fish-key-1", model="s1", transport=transport)
    r_fish = clone_voice_for_protocol(c_fish, display_name="阿米娅", audio_paths=[sample_wav])
    assert r_fish.voice_id == "fish_model_abc123"
    s_fish = c_fish.synthesize(
        SynthesisRequest(
            task_id="f1",
            text="你好",
            speaker_meta=SpeakerMeta("阿米娅"),
            voice_params=VoiceParams(r_fish.voice_id),
        )
    )
    assert s_fish.audio_bytes[:4] == b"OggS"
    c_fish.close()

    # E) ElevenLabs clone + synthesis
    c_el = TtsHttpClient(protocol="elevenlabs", api_key="el-key-1", transport=transport)
    r_el = clone_voice_for_protocol(c_el, display_name="阿米娅", audio_paths=[sample_wav], need_noise_reduction=True)
    assert r_el.voice_id == "el_voice_xyz789"
    s_el = c_el.synthesize(
        SynthesisRequest(
            task_id="e1",
            text="你好",
            speaker_meta=SpeakerMeta("阿米娅"),
            voice_params=VoiceParams(r_el.voice_id),
        )
    )
    assert s_el.audio_bytes[:4] == b"OggS"
    c_el.close()

    # F) Local GPT-SoVITS v2 zero-shot direct bind (no API key, no HTTP calls)
    c_gsv = TtsHttpClient(protocol="gpt_sovits_v2", transport=transport)
    r_gsv = clone_voice_for_protocol(c_gsv, display_name="阿米娅", audio_paths=[sample_wav], existing_voice_id="zf_001")
    assert r_gsv.voice_id == "zf_001" and r_gsv.duration_s >= 5.5
    c_gsv.close()

    # G) End-to-end UI protocol switching (Doubao AppID field toggle) & universal start_voice_clone_batch
    app = QApplication.instance() or QApplication([])
    wb = tmp_path / "wb_universal_clone"
    (wb / "data").mkdir(parents=True, exist_ok=True)
    cfg = AppConfig(
        data_dir=str(wb / "data"),
        tts_tier="L3",
        tts_protocol="fish_audio",
        tts_endpoint="https://api.fish.audio/v1/tts",
        tts_model="s1",
        auto_start_local_tts=False,
        l1_warning_acknowledged=True,
    )
    cfg.set_api_key("fish-key-1")
    cfg.save(wb / "data" / "config.json")

    done_msgs: list[str] = []
    monkeypatch.setattr(dialogs, "show_info", lambda _p, _t, txt: done_msgs.append(txt))
    monkeypatch.setattr(dialogs, "show_warning", lambda _p, _t, txt: done_msgs.append(txt))

    ctrl = ArknightsVoiceApp(workbench_dir=wb, headless_audio=True)
    ctrl.tts_client._transport = transport
    try:
        ctrl.console._health_timer.stop()
        # Verify AppID input is hidden for fish_audio, visible for volcengine_doubao
        assert ctrl.console.app_id_edit.isHidden() is True
        idx_volc = ctrl.console.protocol_combo.findData("volcengine_doubao")
        ctrl.console.protocol_combo.setCurrentIndex(idx_volc)
        assert ctrl.console.app_id_edit.isHidden() is False
        idx_fish = ctrl.console.protocol_combo.findData("fish_audio")
        ctrl.console.protocol_combo.setCurrentIndex(idx_fish)
        assert ctrl.console.app_id_edit.isHidden() is True
        assert "Fish Audio" in ctrl.console.btn_minimax_batch_clone.toolTip()

        ctrl.registry_repo.resolve_or_register("阿米娅", "char_002_amiya", lambda: VoiceParams("zf_001"), source="script_exact")
        started = ctrl.start_voice_clone_batch(
            [
                {
                    "display_name": "阿米娅",
                    "sprite_id": "char_002_amiya",
                    "voice_id": "",
                    "speed_ratio": 1.0,
                    "audio_paths": [str(sample_wav)],
                }
            ]
        )
        assert started is True
        deadline = time.perf_counter() + 5.0
        while time.perf_counter() < deadline and not done_msgs:
            app.processEvents()
            time.sleep(0.02)
        assert done_msgs and "Fish Audio" in done_msgs[0] and "成功 1 个" in done_msgs[0]
        locked = ctrl.registry_repo.get("阿米娅", "char_002_amiya")
        assert locked is not None and locked.base_voice_id == "fish_model_abc123" and locked.source == "user_locked"

        # GPT-SoVITS local zero-shot batch succeeds even with empty API key!
        done_msgs.clear()
        ctrl.config.tts_protocol = "gpt_sovits_v2"
        ctrl.config.set_api_key("")
        ctrl.registry_repo.resolve_or_register("银灰", "char_172_svrash", lambda: VoiceParams("zm_025"), source="script_exact")
        started_gsv = ctrl.start_voice_clone_batch(
            [
                {
                    "display_name": "银灰",
                    "sprite_id": "char_172_svrash",
                    "voice_id": "",
                    "speed_ratio": 0.96,
                    "audio_paths": [str(sample_wav)],
                    "prompt_text": "博士，局势已定。",
                }
            ]
        )
        assert started_gsv is True
        deadline2 = time.perf_counter() + 5.0
        while time.perf_counter() < deadline2 and not done_msgs:
            app.processEvents()
            time.sleep(0.02)
        assert done_msgs and "GPT-SoVITS" in done_msgs[0] and "成功 1 个" in done_msgs[0]
        gsv_row = ctrl.registry_repo.get("银灰", "char_172_svrash")
        assert gsv_row is not None and gsv_row.source == "user_locked" and gsv_row.ref_audio_path.endswith("amiya_6s.wav")
        assert gsv_row.ref_text == "博士，局势已定。"
    finally:
        ctrl.console._force_close = True
        ctrl.console.close()
        ctrl.orb.close()
        ctrl.drawer.close()
        ctrl.tts_client.close()
        ctrl.prts_client.close()
        ctrl.db.close()
        ctrl.log_manager.close()
