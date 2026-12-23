"""Offline Kokoro-82M v1.1-zh adapter with automatic GPU (CUDA) detection, OOM fallback, and VRAM unload."""
from __future__ import annotations

import io
from pathlib import Path
import threading
from typing import Protocol

import numpy as np
import soundfile as sf


class TtsAdapter(Protocol):
    engine_name: str
    device: str

    def list_voices(self) -> list[dict[str, str]]: ...
    def synthesize_ogg(self, text: str, base_voice_id: str, speed_ratio: float = 1.0) -> tuple[bytes, int, int]: ...
    def unload(self) -> None: ...


class KokoroAdapter:
    """Offline Kokoro-82M v1.1-zh synthesizer with auto GPU/CPU scheduling and safe OOM downgrade."""

    SAMPLE_RATE = 24000
    REPO_ID = "hexgrad/Kokoro-82M-v1.1-zh"

    def __init__(
        self,
        model_dir: Path | str,
        device_mode: str = "auto",
        cpu_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.voices_dir = self.model_dir / "voices"
        self.engine_name = "kokoro-82m-v1.1-zh"
        self.device_mode = (device_mode or "auto").strip().lower()
        self.device = "cpu"
        self.gpu_name = ""
        self.cuda_available = False
        self.cuda_wheel_missing = False
        self.fallback_reason = ""

        self._lock = threading.Lock()
        self._voice_cache_cpu: dict[str, object] = {}
        self._cpu_threads = cpu_threads
        self._model = None
        self._pipeline = None
        self._unloaded_to_cpu = False
        self._available_voices = self._scan_voices()

        self._detect_initial_device()

    def _detect_initial_device(self) -> None:
        """Probe GPU hardware and verify PyTorch CUDA usability (with Turing sm_75 sanity test)."""
        hw_recommended = "cpu"
        hw_gpu_name = ""
        try:
            from arknights_voice.shared.hardware import probe_hardware

            hw = probe_hardware()
            hw_recommended = hw.recommended_device
            if hw.primary_gpu is not None:
                hw_gpu_name = hw.primary_gpu.name
        except Exception:
            pass

        self.gpu_name = hw_gpu_name

        if self.device_mode == "cpu":
            self.device = "cpu"
            self.fallback_reason = "用户指定 CPU 模式"
            return

        try:
            import torch

            if torch.cuda.is_available():
                # Verify actual kernel execution on this GPU (catches driver / compute capability mismatch)
                probe_t = torch.zeros(4, device="cuda")
                _ = float((probe_t + 1.0).sum().item())
                self.cuda_available = True
                self.gpu_name = torch.cuda.get_device_name(0)
                self.device = "cuda"
                self.cuda_wheel_missing = False
                self.fallback_reason = ""
                return
            else:
                if hw_recommended == "cuda":
                    self.cuda_wheel_missing = True
                    self.fallback_reason = "检测到 NVIDIA 显卡但当前 PyTorch 为纯 CPU 版，已自动降级 CPU"
        except Exception as exc:
            self.fallback_reason = f"CUDA 初始化异常，已自动降级 CPU: {exc}"

        # Optional DirectML fallback for AMD/Intel discrete GPUs if torch-directml is installed
        if self.device_mode == "auto" and hw_recommended == "directml":
            try:
                import torch_directml  # type: ignore

                self.device = str(torch_directml.device())
                self.fallback_reason = ""
                return
            except Exception:
                self.fallback_reason = "非 CUDA 显卡且未安装 DirectML 扩展，已自动使用 CPU"

        self.device = "cpu"

    def get_vram_mb(self) -> int:
        if not self.device.startswith("cuda"):
            return 0
        try:
            import torch

            return int(torch.cuda.memory_allocated() // (1024 * 1024))
        except Exception:
            return 0

    def get_health_info(self) -> dict:
        return {
            "status": "ok",
            "engine": self.engine_name,
            "tier": "L1",
            "device": self.device,
            "device_mode": self.device_mode,
            "gpu_name": self.gpu_name,
            "vram_mb": self.get_vram_mb(),
            "cuda_available": self.cuda_available,
            "cuda_wheel_missing": self.cuda_wheel_missing,
            "fallback_reason": self.fallback_reason,
            "voices_count": len(self._available_voices),
        }

    def _scan_voices(self) -> list[dict[str, str]]:
        voices: list[dict[str, str]] = []
        if not self.voices_dir.is_dir():
            return voices
        for p in sorted(self.voices_dir.glob("*.pt")):
            vid = p.stem
            if vid.startswith("zf_"):
                gender, lang = "female", "zh"
            elif vid.startswith("zm_"):
                gender, lang = "male", "zh"
            elif vid.startswith("af_") or vid.startswith("bf_"):
                gender, lang = "female", "en"
            else:
                gender, lang = "unknown", "unknown"
            voices.append({"id": vid, "gender": gender, "lang": lang})
        return voices

    def list_voices(self) -> list[dict[str, str]]:
        return list(self._available_voices)

    def _ensure_loaded(self) -> None:
        if self._pipeline is not None:
            # Reload back onto GPU if previously unloaded via /api/v1/unload
            if self._unloaded_to_cpu and self.device.startswith("cuda") and self._model is not None:
                self._model.to(self.device)
                self._unloaded_to_cpu = False
            return

        import torch
        from kokoro import KModel, KPipeline

        if self._cpu_threads is not None and self._cpu_threads > 0:
            torch.set_num_threads(self._cpu_threads)

        config_path = self.model_dir / "config.json"
        weights_path = self.model_dir / "kokoro-v1_1-zh.pth"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"Kokoro model files missing under {self.model_dir}")

        try:
            self._model = KModel(
                repo_id=self.REPO_ID,
                config=str(config_path),
                model=str(weights_path),
            ).to(self.device).eval()
        except Exception as exc:
            if self.device != "cpu":
                self.fallback_reason = f"模型加载到 {self.device} 失败，已自动降级 CPU: {exc}"
                self.device = "cpu"
                self._model = KModel(
                    repo_id=self.REPO_ID,
                    config=str(config_path),
                    model=str(weights_path),
                ).to("cpu").eval()
            else:
                raise

        # Pure-Python offline English phonetic fallback (NEVER instantiate KPipeline('a'),
        # because espeakng-loader aborts the C process on Windows when espeak-ng-data is absent).
        _LETTER_PHONEMES = {
            "A": "ˈA", "B": "bˈi", "C": "sˈi", "D": "dˈi", "E": "ˈi", "F": "ˈɛf",
            "G": "ʤˈi", "H": "ˈAʧ", "I": "ˈI", "J": "ʤˈA", "K": "kˈA", "L": "ˈɛl",
            "M": "ˈɛm", "N": "ˈɛn", "O": "ˈO", "P": "pˈi", "Q": "kjˈu", "R": "ˈɑɹ",
            "S": "ˈɛs", "T": "tˈi", "U": "jˈu", "V": "vˈi", "W": "dˈʌbəljˌu",
            "X": "ˈɛks", "Y": "wˈI", "Z": "zˈi",
        }
        _WORD_PHONEMES = {
            "PRTS": "pˈi ˈɑɹ tˈi ˈɛs",
            "LOGOS": "lˈOɡOs",
            "ACE": "ˈAs",
            "DOCTOR": "dˈɑktəɹ",
            "RHODES": "ɹˈOdz",
        }

        def _offline_en_callable(word: str) -> str:
            up = word.strip().upper()
            if up in _WORD_PHONEMES:
                return _WORD_PHONEMES[up]
            return " ".join(_LETTER_PHONEMES.get(ch, "") for ch in up if ch in _LETTER_PHONEMES)

        self._pipeline = KPipeline(
            lang_code="z",
            repo_id=self.REPO_ID,
            model=self._model,
            en_callable=_offline_en_callable,
        )

    def warmup(self) -> None:
        """Pre-load weights and G2P/CUDA caches at server startup so first HTTP request is instant."""
        with self._lock:
            self._ensure_loaded()
            if self._available_voices:
                v0 = self._load_voice_tensor(self._available_voices[0]["id"])
                _ = list(self._pipeline("预热。", voice=v0, speed=1.0))

    def _load_voice_tensor(self, voice_spec: str):
        """Load single voice ('zf_001') or weighted blend ('zf_001:0.70+zf_002:0.30') on CPU."""
        import torch

        spec = (voice_spec or "").strip()
        if not spec:
            raise ValueError("Empty base_voice_id")
        if spec in self._voice_cache_cpu:
            return self._voice_cache_cpu[spec]

        parts = [p.strip() for p in spec.split("+") if p.strip()]
        weighted: list[tuple[str, float]] = []
        for part in parts:
            if ":" in part:
                vid, w_str = part.split(":", 1)
                weight = float(w_str)
            else:
                vid, weight = part, 1.0
            vid = vid.strip()
            vpath = self.voices_dir / f"{vid}.pt"
            if not vpath.is_file():
                raise ValueError(f"Unknown voice id: {vid}")
            weighted.append((vid, weight))

        total_w = sum(w for _, w in weighted)
        if total_w <= 0:
            raise ValueError(f"Invalid voice blend weights: {spec}")

        blended = None
        for vid, w in weighted:
            if vid not in self._voice_cache_cpu:
                self._voice_cache_cpu[vid] = torch.load(
                    self.voices_dir / f"{vid}.pt",
                    map_location="cpu",
                    weights_only=True,
                )
            tensor = self._voice_cache_cpu[vid] * (w / total_w)
            blended = tensor if blended is None else (blended + tensor)

        self._voice_cache_cpu[spec] = blended
        return blended

    def _run_pipeline(self, clean_text: str, voice_tensor, clamped_speed: float) -> list[np.ndarray]:
        import torch

        # Mitigate long-sentence rushing per Kokoro v1.1-zh make_zh.py guidance
        def _speed_fn(len_ps: int) -> float:
            base = 1.0
            if len_ps > 183:
                base = 0.85
            elif len_ps > 83:
                base = 1.0 - (len_ps - 83) / 650.0
            return max(0.5, min(2.0, base * clamped_speed))

        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for res in self._pipeline(clean_text, voice=voice_tensor, speed=_speed_fn):
                if res.audio is not None:
                    arr = (
                        res.audio.detach().cpu().numpy()
                        if isinstance(res.audio, torch.Tensor)
                        else np.asarray(res.audio, dtype=np.float32)
                    )
                    if arr.size > 0:
                        chunks.append(arr.astype(np.float32, copy=False))
        return chunks

    def synthesize_ogg(
        self,
        text: str,
        base_voice_id: str,
        speed_ratio: float = 1.0,
    ) -> tuple[bytes, int, int]:
        """Synthesize text to Ogg Vorbis bytes. Automatically falls back to CPU on CUDA OOM."""
        clean_text = (text or "").strip()
        if not clean_text:
            raise ValueError("Text must not be empty")

        clamped_speed = float(max(0.5, min(2.0, speed_ratio)))

        with self._lock:
            self._ensure_loaded()
            voice_tensor = self._load_voice_tensor(base_voice_id)
            try:
                chunks = self._run_pipeline(clean_text, voice_tensor, clamped_speed)
            except Exception as exc:
                # Graceful OOM / CUDA runtime fallback to CPU (Spec §2 fault isolation)
                if self.device.startswith("cuda"):
                    import torch

                    self.fallback_reason = f"GPU 推理异常/显存不足，已自动降级 CPU: {exc}"
                    self.device = "cpu"
                    if self._model is not None:
                        self._model.to("cpu")
                    try:
                        torch.cuda.empty_cache()
                    except Exception:
                        pass
                    chunks = self._run_pipeline(clean_text, voice_tensor, clamped_speed)
                else:
                    raise

        if not chunks:
            audio = np.zeros(int(self.SAMPLE_RATE * 0.15), dtype=np.float32)
        else:
            audio = np.concatenate(chunks)

        duration_ms = int(round(len(audio) * 1000.0 / self.SAMPLE_RATE))
        buf = io.BytesIO()
        sf.write(buf, audio, self.SAMPLE_RATE, format="OGG", subtype="VORBIS")
        return buf.getvalue(), duration_ms, self.SAMPLE_RATE

    def unload(self) -> None:
        """Release GPU VRAM back to the game when entering sleep/idle mode (Spec §2 & §9.1)."""
        with self._lock:
            if self.device.startswith("cuda") and self._model is not None:
                import gc
                import torch

                self._model.to("cpu")
                self._unloaded_to_cpu = True
                gc.collect()
                torch.cuda.empty_cache()
