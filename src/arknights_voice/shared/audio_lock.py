"""Process-wide thread lock serializing native libsndfile (soundfile) CFFI calls.

libsndfile (in particular libmpg123 MP3 decoding & CFFI virtual I/O callbacks on Windows)
is not guaranteed thread-safe under concurrent multi-threaded decode/encode + playback.
Each audio transcode takes only ~1-3 ms, so serializing native libsndfile access avoids
heap corruption crashes without impacting network concurrency.
"""
from __future__ import annotations

import threading

SNDFILE_LOCK = threading.RLock()
