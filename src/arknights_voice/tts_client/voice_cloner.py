"""Unified multi-provider voice cloning adapters (MiniMax / Qwen / SiliconFlow / GPT-SoVITS / Doubao / Fish Audio / ElevenLabs)."""
from __future__ import annotations

import base64
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import re
from urllib.parse import urlparse

from arknights_voice.tts_client.client import (
    TTS_PROTOCOL_SPECS,
    TtsClientError,
    TtsHttpClient,
    _probe_audio_duration_s,
    normalize_protocol,
    parse_volcengine_credentials,
    prepare_clone_wav_bytes,
)


_SAFE_ASCII_RE = re.compile(r"[^A-Za-z0-9]+")


@dataclass(frozen=True, slots=True)
class VoiceCloneSpec:
    protocol: str
    provider_name: str
    mode: str  # "cloud_clone" | "local_zero_shot" | "unsupported"
    needs_custom_voice_id: bool
    voice_id_label: str
    voice_id_placeholder: str
    needs_ref_text: bool
    supports_ref_text: bool
    supports_noise_reduction: bool
    supports_volume_normalization: bool
    supports_preview_text: bool
    supports_batch_clone: bool
    min_duration_s: float
    max_duration_s: float
    max_bytes: int
    summary_hint: str


@dataclass(slots=True)
class VoiceCloneResult:
    voice_id: str
    duration_s: float
    provider_name: str
    protocol: str
    note: str = ""
    raw: dict = field(default_factory=dict)


VOICE_CLONE_SPECS: dict[str, VoiceCloneSpec] = {
    "minimax": VoiceCloneSpec(
        protocol="minimax",
        provider_name="MiniMax",
        mode="cloud_clone",
        needs_custom_voice_id=True,
        voice_id_label="自定义 voice_id",
        voice_id_placeholder="8~256 位英文字母开头，如 prts_op_amiya_01",
        needs_ref_text=False,
        supports_ref_text=True,
        supports_noise_reduction=True,
        supports_volume_normalization=True,
        supports_preview_text=True,
        supports_batch_clone=True,
        min_duration_s=10.0,
        max_duration_s=295.0,
        max_bytes=20 * 1024 * 1024,
        summary_hint="MiniMax 快速复刻：自动将多段参考音频拼接至 ≥10 秒上传，注册你指定的 voice_id 并锁定。",
    ),
    "qwen_dashscope": VoiceCloneSpec(
        protocol="qwen_dashscope",
        provider_name="阿里云百炼 Qwen",
        mode="cloud_clone",
        needs_custom_voice_id=False,
        voice_id_label="云端自动生成",
        voice_id_placeholder="复刻成功后由阿里云百炼自动生成 voice_id 并回填锁定",
        needs_ref_text=False,
        supports_ref_text=False,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=True,
        min_duration_s=5.0,
        max_duration_s=55.0,
        max_bytes=7 * 1024 * 1024,
        summary_hint="阿里云百炼声音复刻（qwen-voice-enrollment）：上传 5~55s 清晰人声（Data URI），由云端生成 voice_id 并绑定当前目标模型。",
    ),
    "siliconflow": VoiceCloneSpec(
        protocol="siliconflow",
        provider_name="硅基流动 SiliconFlow",
        mode="cloud_clone",
        needs_custom_voice_id=False,
        voice_id_label="云端自动生成 URI",
        voice_id_placeholder="复刻成功后由硅基流动返回 speech:... URI 并回填锁定",
        needs_ref_text=True,
        supports_ref_text=True,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=True,
        min_duration_s=3.0,
        max_duration_s=28.0,
        max_bytes=15 * 1024 * 1024,
        summary_hint="硅基流动语音复刻（/v1/uploads/audio/voice）：需提供 3~28s 参考音频及对应的「参考台词」，返回 speech:... URI 自动锁定。",
    ),
    "gpt_sovits_v2": VoiceCloneSpec(
        protocol="gpt_sovits_v2",
        provider_name="本地 GPT-SoVITS v2",
        mode="local_zero_shot",
        needs_custom_voice_id=False,
        voice_id_label="本地零样本直绑",
        voice_id_placeholder="无需云端 voice_id，合成时自动透传本地参考音频与参考台词",
        needs_ref_text=False,
        supports_ref_text=True,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=True,
        min_duration_s=1.0,
        max_duration_s=30.0,
        max_bytes=50 * 1024 * 1024,
        summary_hint="本地 GPT-SoVITS v2 零样本克隆：无需上传云端，一键归档并锁定本地参考音频与参考台词即可直接合成。",
    ),
    "volcengine_doubao": VoiceCloneSpec(
        protocol="volcengine_doubao",
        provider_name="火山引擎豆包",
        mode="cloud_clone",
        needs_custom_voice_id=True,
        voice_id_label="豆包 speaker_id",
        voice_id_placeholder="填写火山引擎控制台分配的音色 ID（如 S_xxxxxxxx）",
        needs_ref_text=False,
        supports_ref_text=False,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=False,
        min_duration_s=5.0,
        max_duration_s=180.0,
        max_bytes=10 * 1024 * 1024,
        summary_hint="火山引擎豆包声音复刻（MegaTTS ICL）：需先在设置中填写 AppID 与 Token，并填入火山控制台分配的 speaker_id（S_...）上传训练。",
    ),
    "fish_audio": VoiceCloneSpec(
        protocol="fish_audio",
        provider_name="Fish Audio",
        mode="cloud_clone",
        needs_custom_voice_id=False,
        voice_id_label="云端自动生成模型 ID",
        voice_id_placeholder="复刻成功后由 Fish Audio 返回模型 reference_id 并回填锁定",
        needs_ref_text=False,
        supports_ref_text=True,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=True,
        min_duration_s=3.0,
        max_duration_s=180.0,
        max_bytes=20 * 1024 * 1024,
        summary_hint="Fish Audio 极速复刻（POST /model, train_mode=fast）：上传 3~180s 清晰人声，秒级返回模型 reference_id 并自动锁定。",
    ),
    "elevenlabs": VoiceCloneSpec(
        protocol="elevenlabs",
        provider_name="ElevenLabs",
        mode="cloud_clone",
        needs_custom_voice_id=False,
        voice_id_label="云端自动生成 voice_id",
        voice_id_placeholder="复刻成功后由 ElevenLabs 返回 voice_id 并回填锁定",
        needs_ref_text=False,
        supports_ref_text=False,
        supports_noise_reduction=True,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=True,
        min_duration_s=3.0,
        max_duration_s=180.0,
        max_bytes=10 * 1024 * 1024,
        summary_hint="ElevenLabs 即时复刻（POST /v1/voices/add）：上传参考样本（支持可选背景降噪），自动获取并锁定 voice_id。",
    ),
    "openai": VoiceCloneSpec(
        protocol="openai",
        provider_name="OpenAI 兼容",
        mode="unsupported",
        needs_custom_voice_id=False,
        voice_id_label="不支持在线复刻",
        voice_id_placeholder="OpenAI 官方协议不含在线复刻接口（硅基流动域名会自动切换至硅基流动复刻）",
        needs_ref_text=False,
        supports_ref_text=True,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=False,
        min_duration_s=1.0,
        max_duration_s=180.0,
        max_bytes=20 * 1024 * 1024,
        summary_hint="OpenAI 官方协议不开放音色复刻接口；如需复刻，请在设置中切换到硅基流动 / MiniMax / 阿里云百炼 / 火山豆包 / Fish Audio / ElevenLabs / L2 GPT-SoVITS。",
    ),
    "prts": VoiceCloneSpec(
        protocol="prts",
        provider_name="本地 L1 Kokoro",
        mode="unsupported",
        needs_custom_voice_id=False,
        voice_id_label="本地 L1 仅内置音色",
        voice_id_placeholder="L1 Kokoro-82M 不支持声线克隆，仅可归档绑定参考音频备用",
        needs_ref_text=False,
        supports_ref_text=True,
        supports_noise_reduction=False,
        supports_volume_normalization=False,
        supports_preview_text=False,
        supports_batch_clone=False,
        min_duration_s=1.0,
        max_duration_s=180.0,
        max_bytes=20 * 1024 * 1024,
        summary_hint="当前为 L1 本地 Kokoro-82M（仅内置 100 音色，不支持克隆）；可先归档保存参考音频，切换到 L2 GPT-SoVITS 或 L3 云端厂商即可直接复刻。",
    ),
}


def resolve_clone_protocol(protocol: str | None, endpoint: str = "") -> str:
    """Resolve effective voice-cloning protocol (auto-detects SiliconFlow under OpenAI-compatible URLs)."""
    proto = normalize_protocol(protocol)
    if proto == "openai" and "siliconflow" in (endpoint or "").lower():
        return "siliconflow"
    return proto


def get_voice_clone_spec(protocol: str | None, endpoint: str = "") -> VoiceCloneSpec:
    eff = resolve_clone_protocol(protocol, endpoint)
    return VOICE_CLONE_SPECS.get(eff, VOICE_CLONE_SPECS["prts"])


def _resolve_origin(base_url: str, default_url: str) -> str:
    raw = (base_url or "").strip() or default_url
    parsed = urlparse(raw)
    if parsed.scheme in ("http", "https") and parsed.netloc:
        return f"{parsed.scheme}://{parsed.netloc}"
    dp = urlparse(default_url)
    return f"{dp.scheme}://{dp.netloc}"


def _make_safe_ascii_name(display_name: str, seed_hint: str = "", prefix: str = "op") -> str:
    part = _SAFE_ASCII_RE.sub("", (display_name or "")).lower()[:10]
    digest = hashlib.blake2b(f"{display_name}|{seed_hint}".encode("utf-8"), digest_size=3).hexdigest()
    if part and part[0].isalpha():
        return f"{prefix}_{part}_{digest}"[:16]
    return f"{prefix}_{digest}"[:16]


def _clone_qwen_dashscope(
    client: TtsHttpClient,
    *,
    display_name: str,
    audio_paths: list[Path],
    model: str = "",
    seed_hint: str = "",
) -> VoiceCloneResult:
    if not client.api_key:
        raise TtsClientError("请先在「引擎与环境设置」配置阿里云百炼 API Key", status_code=401, code="NO_API_KEY")
    spec = VOICE_CLONE_SPECS["qwen_dashscope"]
    raw_bytes, _fname, ctype, dur_s = prepare_clone_wav_bytes(
        audio_paths,
        min_duration_s=spec.min_duration_s,
        max_duration_s=spec.max_duration_s,
        max_bytes=spec.max_bytes,
        target_sr=24000,
        provider_label=spec.provider_name,
        direct_exts={".wav", ".mp3", ".m4a"},
    )
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    data_uri = f"data:{ctype};base64,{b64}"
    origin = _resolve_origin(client.base_url, TTS_PROTOCOL_SPECS["qwen_dashscope"]["default_endpoint"])
    url = f"{origin}/api/v1/services/audio/tts/customization"
    target_model = (model or client.model or "qwen3-tts-vc").strip()
    preferred_name = _make_safe_ascii_name(display_name, seed_hint=seed_hint, prefix="ak")
    payload = {
        "model": "qwen-voice-enrollment",
        "input": {
            "action": "create",
            "target_model": target_model,
            "preferred_name": preferred_name,
            "audio": {"data": data_uri},
        },
    }
    resp = client._post_with_retry(url, payload, task_id=f"qwen_clone_{preferred_name}")
    try:
        body = resp.json()
    except Exception as exc:
        raise TtsClientError(f"阿里云百炼复刻返回非 JSON 响应: {resp.text[:200]}") from exc
    if body.get("code"):
        raise TtsClientError(
            f"阿里云百炼复刻失败 ({body.get('code')}): {body.get('message') or ''}",
            status_code=200,
            code=str(body.get("code")),
        )
    out = body.get("output") or {}
    voice_id = str(out.get("voice") or out.get("voice_id") or "").strip()
    if not voice_id:
        raise TtsClientError("阿里云百炼复刻响应缺少 output.voice 字段")
    return VoiceCloneResult(
        voice_id=voice_id,
        duration_s=round(dur_s, 2),
        provider_name=spec.provider_name,
        protocol="qwen_dashscope",
        note=f"已绑定模型 {target_model}",
        raw=body,
    )


def _clone_siliconflow(
    client: TtsHttpClient,
    *,
    display_name: str,
    audio_paths: list[Path],
    prompt_text: str = "",
    model: str = "",
    seed_hint: str = "",
) -> VoiceCloneResult:
    if not client.api_key:
        raise TtsClientError("请先在「引擎与环境设置」配置硅基流动 API Key", status_code=401, code="NO_API_KEY")
    ref_text = (prompt_text or "").strip()
    if not ref_text:
        raise TtsClientError(
            "硅基流动音色复刻必须填写「参考台词」（需与参考音频内容一致），请在弹窗或同目录 .txt 中提供。",
            status_code=400,
            code="MISSING_REF_TEXT",
        )
    spec = VOICE_CLONE_SPECS["siliconflow"]
    raw_bytes, fname, ctype, dur_s = prepare_clone_wav_bytes(
        audio_paths,
        min_duration_s=spec.min_duration_s,
        max_duration_s=spec.max_duration_s,
        max_bytes=spec.max_bytes,
        target_sr=24000,
        provider_label=spec.provider_name,
        direct_exts={".wav", ".mp3", ".ogg", ".flac"},
    )
    origin = _resolve_origin(client.base_url, TTS_PROTOCOL_SPECS["siliconflow"]["default_endpoint"])
    url = f"{origin}/v1/uploads/audio/voice"
    target_model = (model or client.model or TTS_PROTOCOL_SPECS["siliconflow"]["default_model"]).strip()
    custom_name = _make_safe_ascii_name(display_name, seed_hint=seed_hint, prefix="sf")
    resp = client._client.post(
        url,
        data={
            "model": target_model,
            "customName": custom_name,
            "text": ref_text,
        },
        files={"file": (fname, raw_bytes, ctype)},
        timeout=max(30.0, float(client.timeout_s)),
    )
    if resp.status_code != 200:
        code, msg = client._extract_http_error(resp)
        raise TtsClientError(
            f"硅基流动音色复刻失败 (HTTP {resp.status_code} {code}): {msg}",
            status_code=resp.status_code,
            code=code,
        )
    try:
        body = resp.json()
    except Exception as exc:
        raise TtsClientError(f"硅基流动复刻返回非 JSON 响应: {resp.text[:200]}") from exc
    uri = str(body.get("uri") or body.get("voice") or "").strip()
    if not uri:
        raise TtsClientError("硅基流动复刻响应缺少 uri 字段")
    return VoiceCloneResult(
        voice_id=uri,
        duration_s=round(dur_s, 2),
        provider_name=spec.provider_name,
        protocol="siliconflow",
        note=f"模型 {target_model}",
        raw=body,
    )


def _clone_volcengine_doubao(
    client: TtsHttpClient,
    *,
    audio_paths: list[Path],
    voice_id: str,
) -> VoiceCloneResult:
    appid, token = parse_volcengine_credentials(client.app_id, client.api_key)
    if not appid or not token:
        raise TtsClientError(
            "火山引擎豆包声音复刻需要同时配置 AppID 与 Access Token（请在「引擎与环境设置」中填写）。",
            status_code=401,
            code="NO_VOLC_CREDS",
        )
    speaker_id = (voice_id or "").strip()
    if not speaker_id:
        raise TtsClientError(
            "火山引擎豆包复刻必须填写控制台分配的 speaker_id（如 S_xxxxxxxx）。",
            status_code=400,
            code="MISSING_SPEAKER_ID",
        )
    spec = VOICE_CLONE_SPECS["volcengine_doubao"]
    raw_bytes, fname, _ctype, dur_s = prepare_clone_wav_bytes(
        audio_paths,
        min_duration_s=spec.min_duration_s,
        max_duration_s=spec.max_duration_s,
        max_bytes=spec.max_bytes,
        target_sr=24000,
        provider_label=spec.provider_name,
        direct_exts={".wav", ".mp3", ".m4a", ".ogg"},
    )
    fmt = Path(fname).suffix.lstrip(".").lower() or "wav"
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    origin = _resolve_origin(client.base_url, TTS_PROTOCOL_SPECS["volcengine_doubao"]["default_endpoint"])
    url = f"{origin}/api/v1/mega_tts/audio/upload"
    payload = {
        "appid": appid,
        "speaker_id": speaker_id,
        "source": 2,
        "language": 0,
        "model_type": 1,
        "audios": [
            {
                "audio_bytes": b64,
                "audio_format": fmt,
            }
        ],
    }
    resp = client._post_with_retry(
        url,
        payload,
        task_id=f"doubao_clone_{speaker_id}",
        extra_headers={
            "Authorization": f"Bearer;{token}",
            "Resource-Id": "volc.megatts.voiceclone",
            "X-Api-App-Key": appid,
        },
    )
    try:
        body = resp.json()
    except Exception as exc:
        raise TtsClientError(f"火山引擎豆包复刻返回非 JSON 响应: {resp.text[:200]}") from exc
    base_resp = body.get("BaseResp") or body.get("base_resp") or {}
    st_code = int(base_resp.get("StatusCode") or base_resp.get("status_code") or body.get("code") or 0)
    if st_code not in (0, 3000):
        st_msg = str(
            base_resp.get("StatusMessage")
            or base_resp.get("status_msg")
            or body.get("message")
            or "复刻训练提交失败"
        )
        raise TtsClientError(f"火山引擎豆包复刻失败 ({st_code}): {st_msg}", status_code=200, code=str(st_code))
    returned_sid = str(body.get("speaker_id") or speaker_id).strip()
    return VoiceCloneResult(
        voice_id=returned_sid,
        duration_s=round(dur_s, 2),
        provider_name=spec.provider_name,
        protocol="volcengine_doubao",
        note="已提交火山 ICL 声音复刻并绑定 speaker_id",
        raw=body,
    )


def _clone_fish_audio(
    client: TtsHttpClient,
    *,
    display_name: str,
    audio_paths: list[Path],
    prompt_text: str = "",
) -> VoiceCloneResult:
    if not client.api_key:
        raise TtsClientError("请先在「引擎与环境设置」配置 Fish Audio API Key", status_code=401, code="NO_API_KEY")
    spec = VOICE_CLONE_SPECS["fish_audio"]
    raw_bytes, fname, ctype, dur_s = prepare_clone_wav_bytes(
        audio_paths,
        min_duration_s=spec.min_duration_s,
        max_duration_s=spec.max_duration_s,
        max_bytes=spec.max_bytes,
        target_sr=32000,
        provider_label=spec.provider_name,
        direct_exts={".wav", ".mp3", ".flac"},
    )
    origin = _resolve_origin(client.base_url, TTS_PROTOCOL_SPECS["fish_audio"]["default_endpoint"])
    url = f"{origin}/model"
    data: dict[str, str] = {
        "type": "tts",
        "train_mode": "fast",
        "title": f"PRTS-{display_name}".strip()[:64],
        "visibility": "private",
    }
    if (prompt_text or "").strip():
        data["texts"] = prompt_text.strip()
    resp = client._client.post(
        url,
        data=data,
        files=[("voices", (fname, raw_bytes, ctype))],
        timeout=max(30.0, float(client.timeout_s)),
    )
    if resp.status_code not in (200, 201):
        code, msg = client._extract_http_error(resp)
        raise TtsClientError(
            f"Fish Audio 复刻失败 (HTTP {resp.status_code} {code}): {msg}",
            status_code=resp.status_code,
            code=code,
        )
    try:
        body = resp.json()
    except Exception as exc:
        raise TtsClientError(f"Fish Audio 复刻返回非 JSON 响应: {resp.text[:200]}") from exc
    model_id = str(body.get("_id") or body.get("id") or "").strip()
    if not model_id:
        raise TtsClientError("Fish Audio 复刻响应缺少 _id / id 字段")
    return VoiceCloneResult(
        voice_id=model_id,
        duration_s=round(dur_s, 2),
        provider_name=spec.provider_name,
        protocol="fish_audio",
        note="train_mode=fast 极速模型已就绪",
        raw=body,
    )


def _clone_elevenlabs(
    client: TtsHttpClient,
    *,
    display_name: str,
    audio_paths: list[Path],
    need_noise_reduction: bool = False,
) -> VoiceCloneResult:
    if not client.api_key:
        raise TtsClientError("请先在「引擎与环境设置」配置 ElevenLabs API Key", status_code=401, code="NO_API_KEY")
    spec = VOICE_CLONE_SPECS["elevenlabs"]
    raw_bytes, fname, ctype, dur_s = prepare_clone_wav_bytes(
        audio_paths,
        min_duration_s=spec.min_duration_s,
        max_duration_s=spec.max_duration_s,
        max_bytes=spec.max_bytes,
        target_sr=32000,
        provider_label=spec.provider_name,
        direct_exts={".wav", ".mp3", ".m4a"},
    )
    origin = _resolve_origin(client.base_url, TTS_PROTOCOL_SPECS["elevenlabs"]["default_endpoint"])
    url = f"{origin}/v1/voices/add"
    resp = client._client.post(
        url,
        data={
            "name": f"PRTS-{display_name}".strip()[:64],
            "remove_background_noise": "true" if need_noise_reduction else "false",
        },
        files=[("files", (fname, raw_bytes, ctype))],
        timeout=max(30.0, float(client.timeout_s)),
    )
    if resp.status_code not in (200, 201):
        code, msg = client._extract_http_error(resp)
        raise TtsClientError(
            f"ElevenLabs 复刻失败 (HTTP {resp.status_code} {code}): {msg}",
            status_code=resp.status_code,
            code=code,
        )
    try:
        body = resp.json()
    except Exception as exc:
        raise TtsClientError(f"ElevenLabs 复刻返回非 JSON 响应: {resp.text[:200]}") from exc
    vid = str(body.get("voice_id") or "").strip()
    if not vid:
        raise TtsClientError("ElevenLabs 复刻响应缺少 voice_id 字段")
    return VoiceCloneResult(
        voice_id=vid,
        duration_s=round(dur_s, 2),
        provider_name=spec.provider_name,
        protocol="elevenlabs",
        note="IVC 即时复刻音色已创建",
        raw=body,
    )


def _clone_gpt_sovits_local(
    *,
    audio_paths: list[Path],
    existing_voice_id: str = "",
) -> VoiceCloneResult:
    valid_paths = [Path(p) for p in audio_paths if Path(p).is_file()]
    if not valid_paths:
        raise TtsClientError("未找到有效的本地参考音频文件", status_code=400, code="NO_AUDIO_FILE")
    dur_s = sum(_probe_audio_duration_s(p) for p in valid_paths)
    spec = VOICE_CLONE_SPECS["gpt_sovits_v2"]
    keep_vid = (existing_voice_id or "").strip() or "zf_001"
    return VoiceCloneResult(
        voice_id=keep_vid,
        duration_s=round(dur_s, 2),
        provider_name=spec.provider_name,
        protocol="gpt_sovits_v2",
        note="本地零样本参考音频已绑定锁定，合成时自动透传",
    )


def clone_voice_for_protocol(
    client: TtsHttpClient,
    *,
    display_name: str,
    audio_paths: list[Path],
    voice_id: str = "",
    existing_voice_id: str = "",
    prompt_audio_path: Path | None = None,
    prompt_text: str = "",
    preview_text: str = "",
    model: str = "",
    need_noise_reduction: bool = True,
    need_volume_normalization: bool = True,
    seed_hint: str = "",
) -> VoiceCloneResult:
    """Unified multi-provider voice clone entry point dispatched by active TTS protocol."""
    eff_proto = resolve_clone_protocol(client.protocol, client.base_url)

    if eff_proto == "minimax":
        res = client.clone_minimax_from_local_files(
            audio_paths=audio_paths,
            voice_id=voice_id,
            prompt_audio_path=prompt_audio_path,
            prompt_text=prompt_text,
            preview_text=preview_text,
            model=model,
            language_boost="Chinese",
            need_noise_reduction=need_noise_reduction,
            need_volume_normalization=need_volume_normalization,
        )
        return VoiceCloneResult(
            voice_id=str(res["voice_id"]),
            duration_s=float(res.get("duration_s", 0.0) or 0.0),
            provider_name="MiniMax",
            protocol="minimax",
            raw=res,
        )

    if eff_proto == "qwen_dashscope":
        return _clone_qwen_dashscope(
            client,
            display_name=display_name,
            audio_paths=audio_paths,
            model=model,
            seed_hint=seed_hint,
        )

    if eff_proto == "siliconflow":
        return _clone_siliconflow(
            client,
            display_name=display_name,
            audio_paths=audio_paths,
            prompt_text=prompt_text,
            model=model,
            seed_hint=seed_hint,
        )

    if eff_proto == "gpt_sovits_v2":
        return _clone_gpt_sovits_local(
            audio_paths=audio_paths,
            existing_voice_id=existing_voice_id or voice_id,
        )

    if eff_proto == "volcengine_doubao":
        return _clone_volcengine_doubao(
            client,
            audio_paths=audio_paths,
            voice_id=voice_id,
        )

    if eff_proto == "fish_audio":
        return _clone_fish_audio(
            client,
            display_name=display_name,
            audio_paths=audio_paths,
            prompt_text=prompt_text,
        )

    if eff_proto == "elevenlabs":
        return _clone_elevenlabs(
            client,
            display_name=display_name,
            audio_paths=audio_paths,
            need_noise_reduction=need_noise_reduction,
        )

    spec = get_voice_clone_spec(eff_proto, client.base_url)
    raise TtsClientError(spec.summary_hint, status_code=400, code="CLONE_UNSUPPORTED")
