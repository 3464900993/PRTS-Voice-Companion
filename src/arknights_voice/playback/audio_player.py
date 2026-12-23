"""Single-channel exclusive low-latency .ogg audio player (Spec §5.2)."""
from __future__ import annotations

import io
from pathlib import Path
import threading
import time
from typing import Callable

import numpy as np
import soundfile as sf

from arknights_voice.shared.audio_lock import SNDFILE_LOCK


class SingleChannelAudioPlayer:
    """Exclusive single-track audio player with sub-30ms stop() interruption.

    Uses sounddevice + soundfile (libsndfile) with zero external ffmpeg dependency.
    Set headless=True in automated tests without an audio output device.
    """

    def __init__(self, headless: bool = False) -> None:
        self.headless = headless
        self._lock = threading.RLock()
        self._playing = False
        self._current_source: str = ""
        self._play_token: int = 0
        self._last_stop_ms: float = 0.0
        self._volume: float = 1.0

    @property
    def is_playing(self) -> bool:
        with self._lock:
            return self._playing

    @property
    def current_source(self) -> str:
        with self._lock:
            return self._current_source

    def set_volume(self, volume: float) -> None:
        with self._lock:
            self._volume = max(0.0, min(1.5, float(volume)))

    def stop(self) -> float:
        """Immediately abort active audio playback. Returns elapsed stop latency in ms."""
        t0 = time.perf_counter()
        with self._lock:
            self._play_token += 1
            was_playing = self._playing
            self._playing = False
            self._current_source = ""
            if not self.headless and was_playing:
                try:
                    import sounddevice as sd

                    sd.stop()
                except Exception:
                    pass
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self._last_stop_ms = elapsed_ms
        return elapsed_ms

    def play_file(
        self,
        ogg_path: Path | str,
        on_finished: Callable[[], None] | None = None,
    ) -> float:
        """Stop any previous track and play an .ogg file. Returns startup latency in ms."""
        t0 = time.perf_counter()
        path = Path(ogg_path)
        with SNDFILE_LOCK:
            data, samplerate = sf.read(str(path), dtype="float32", always_2d=False)
        return self._play_array(
            data,
            int(samplerate),
            source=str(path),
            t_start=t0,
            on_finished=on_finished,
        )

    def play_bytes(
        self,
        ogg_bytes: bytes,
        source: str = "<memory>",
        on_finished: Callable[[], None] | None = None,
    ) -> float:
        """Stop any previous track and play in-memory .ogg bytes. Returns startup latency in ms."""
        t0 = time.perf_counter()
        with SNDFILE_LOCK:
            data, samplerate = sf.read(io.BytesIO(ogg_bytes), dtype="float32", always_2d=False)
        return self._play_array(
            data,
            int(samplerate),
            source=source,
            t_start=t0,
            on_finished=on_finished,
        )

    def _play_array(
        self,
        data: np.ndarray,
        samplerate: int,
        source: str,
        t_start: float,
        on_finished: Callable[[], None] | None = None,
    ) -> float:
        with self._lock:
            self._play_token += 1
            token = self._play_token
            if not self.headless:
                try:
                    import sounddevice as sd

                    sd.stop()
                    scaled = data * self._volume if self._volume != 1.0 else data
                    sd.play(scaled, samplerate=samplerate, blocking=False)
                except Exception:
                    self._playing = False
                    raise
            self._playing = True
            self._current_source = source
            dur_s = len(data) / max(1, samplerate)

        # Schedule clean completion state transition (and optional handoff callback) without blocking caller
        def _mark_done_later(expected_token: int, delay_s: float) -> None:
            time.sleep(delay_s)
            fire_callback = False
            with self._lock:
                if self._play_token == expected_token:
                    self._playing = False
                    fire_callback = on_finished is not None
            if fire_callback and on_finished is not None:
                try:
                    on_finished()
                except Exception:
                    pass

        t = threading.Thread(target=_mark_done_later, args=(token, dur_s), daemon=True)
        t.start()
        return (time.perf_counter() - t_start) * 1000.0
