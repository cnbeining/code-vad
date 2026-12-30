"""code-vad: streaming 16 kHz voice activity detector in pure C99 DSP."""
from ._core import (FRAME_BYTES, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, CodeVad, Vad,
                    state_size)
from .utils import (VADIterator, collect_chunks, drop_chunks, get_speech_timestamps,
                    read_audio)

__version__ = "0.1.0"
__all__ = ["Vad", "CodeVad", "VADIterator", "get_speech_timestamps", "read_audio",
           "collect_chunks", "drop_chunks", "state_size", "SAMPLE_RATE", "FRAME_SAMPLES",
           "FRAME_MS", "FRAME_BYTES", "__version__"]
