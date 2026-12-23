"""Standalone entry point for L1 Kokoro TTS backend (run with .venv-tts\\Scripts\\python.exe)."""
from __future__ import annotations

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from tts_backend.server import main

if __name__ == "__main__":
    main()
