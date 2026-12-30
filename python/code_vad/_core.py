"""ctypes binding to the pure-C99 shared library, and the low-level Vad."""
import ctypes
import sys
from array import array
from pathlib import Path
from typing import Any, Optional, Tuple

SAMPLE_RATE = 16000
FRAME_SAMPLES = 160
FRAME_MS = 10
FRAME_BYTES = 2 * FRAME_SAMPLES

_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")
_lib = ctypes.CDLL(str(Path(__file__).with_name("_libcode_vad" + _EXT)))
_P, _N = ctypes.c_void_p, ctypes.c_size_t
for _name, _res, _args in (("state_size", _N, []), ("create", _P, []), ("destroy", None, [_P]),
                           ("reset", None, [_P]), ("score_i16", None, [_P, _P, _N, _P, _P]),
                           ("score_f32", None, [_P, _P, _N, _P, _P])):
    _f = getattr(_lib, "code_vad_" + _name)
    _f.restype, _f.argtypes = _res, _args


def state_size() -> int:
    """Bytes of C state per detector."""
    return int(_lib.code_vad_state_size())


def _check_rate(sample_rate: int) -> None:
    if sample_rate != SAMPLE_RATE:
        raise ValueError(f"code_vad needs 16000 Hz audio, got {sample_rate}; resample first")


def _view(audio: Any) -> memoryview:
    """A 1-D 'h' (int16) or 'f' (float32) view of audio, without copying.

    bytes-like input is read as native-endian (little-endian) PCM16."""
    mv = audio if isinstance(audio, memoryview) else memoryview(audio)
    fmt = mv.format.lstrip("@=<")
    if mv.ndim != 1 or not mv.c_contiguous:
        raise ValueError("audio must be 1-D and contiguous (mono)")
    if fmt in ("B", "b", "c"):
        if mv.nbytes % 2:
            raise ValueError("PCM16 byte buffer has an odd length")
        return mv.cast("B").cast("h")
    if fmt not in ("h", "f"):
        raise TypeError(f"audio must be PCM16 bytes, int16 or float32, not format {mv.format!r}")
    return mv.cast("B").cast(fmt)


def _addr(mv: memoryview) -> Any:
    """What ctypes passes as a pointer to mv's data (a copy if it is read-only)."""
    raw = mv.cast("B")
    return bytes(raw) if raw.readonly else (ctypes.c_char * raw.nbytes).from_buffer(raw)


class Vad:
    """Streaming detector over 10 ms frames of 16 kHz mono audio.

    threshold=None uses the detector's own decision (hysteresis on the smoothed
    probability); a float decides each frame as prob >= threshold."""

    def __init__(self, threshold: Optional[float] = None) -> None:
        self.threshold = threshold
        self._h = _lib.code_vad_create()
        if not self._h:
            raise MemoryError("code_vad_create failed")

    def _score(self, mv: memoryview, n_frames: int) -> Tuple[array, bytearray]:
        if not self._h:
            raise ValueError("Vad is closed")
        probs, flags = array("f", bytes(4 * n_frames)), bytearray(n_frames)
        if n_frames:
            fn = _lib.code_vad_score_f32 if mv.format == "f" else _lib.code_vad_score_i16
            fn(self._h, _addr(mv), n_frames, probs.buffer_info()[0],
               (ctypes.c_char * n_frames).from_buffer(flags))
        if self.threshold is not None:
            flags = bytearray(p >= self.threshold for p in probs)
        return probs, flags

    def push_frame(self, frame: Any) -> Tuple[float, bool]:
        """Score one 10 ms frame (160 samples): (probability, is_speech)."""
        mv = _view(frame)
        if len(mv) != FRAME_SAMPLES:
            raise ValueError(f"a frame is {FRAME_SAMPLES} samples, got {len(mv)}")
        probs, flags = self._score(mv, 1)
        return probs[0], bool(flags[0])

    def frame_prob(self, frame: Any) -> float:
        return self.push_frame(frame)[0]

    def is_speech(self, buf: Any, sample_rate: int = SAMPLE_RATE) -> bool:
        """webrtcvad-style: 10, 20 or 30 ms of audio; True if any 10 ms part is speech."""
        _check_rate(sample_rate)
        mv = _view(buf)
        if len(mv) not in (160, 320, 480):
            raise ValueError("is_speech takes 10, 20 or 30 ms (160, 320 or 480 samples)")
        return any(self._score(mv, len(mv) // FRAME_SAMPLES)[1])

    def frame_probs(self, audio: Any, sample_rate: int = SAMPLE_RATE, *,
                    pad_last: bool = False) -> array:
        """One probability per 10 ms frame, scored in a single C call.

        A trailing partial frame is dropped, or zero-padded if pad_last."""
        return self._frames(audio, sample_rate, pad_last)[0]

    def _frames(self, audio: Any, sample_rate: int, pad_last: bool) -> Tuple[array, bytearray]:
        _check_rate(sample_rate)
        mv = _view(audio)
        n, rest = divmod(len(mv), FRAME_SAMPLES)
        if pad_last and rest:
            padded = array(mv.format, mv.tobytes())
            padded.extend([0] * (FRAME_SAMPLES - rest))
            mv, n = memoryview(padded), n + 1
        return self._score(mv, n)

    def reset(self) -> None:
        """Forget all signal history."""
        if self._h:
            _lib.code_vad_reset(self._h)

    def close(self, _destroy: Any = _lib.code_vad_destroy) -> None:
        h, self._h = getattr(self, "_h", None), None
        if h:
            _destroy(h)

    def __enter__(self) -> "Vad":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


CodeVad = Vad
