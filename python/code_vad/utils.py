"""silero-vad-style helpers: speech timestamps, a streaming iterator, WAV I/O."""
import sys
import wave
from array import array
from collections import deque
from typing import Any, Dict, List, Optional, Union

from ._core import FRAME_SAMPLES, SAMPLE_RATE, Vad, _check_rate, _view

Timestamp = Dict[str, Union[int, float]]


def _neg(threshold: Optional[float], neg_threshold: Optional[float]) -> Optional[float]:
    if threshold is None or neg_threshold is not None:
        return neg_threshold
    return max(threshold - 0.15, 0.01)


def _speaking(prob: float, flag: int, speaking: bool, threshold: Optional[float],
              neg_threshold: Optional[float]) -> bool:
    """threshold=None: the detector's own decision. Else silero's two thresholds."""
    if threshold is None:
        return bool(flag)
    return prob >= threshold if not speaking else prob >= neg_threshold


def get_speech_timestamps(audio: Any, *, threshold: Optional[float] = None,
                          sampling_rate: int = SAMPLE_RATE,
                          min_speech_duration_ms: int = 250,
                          max_speech_duration_s: float = float("inf"),
                          min_silence_duration_ms: int = 100, speech_pad_ms: int = 30,
                          return_seconds: bool = False,
                          neg_threshold: Optional[float] = None) -> List[Timestamp]:
    """Speech segments as [{'start': s, 'end': e}] in samples (or seconds).

    threshold=None uses the detector's own decision; a float uses silero-vad's
    rule, with neg_threshold defaulting to max(threshold - 0.15, 0.01)."""
    _check_rate(sampling_rate)
    n_samples = len(_view(audio))
    with Vad() as vad:
        probs, flags = vad._frames(audio, sampling_rate, True)
    neg = _neg(threshold, neg_threshold)
    ms = sampling_rate // 1000
    min_speech, min_silence = min_speech_duration_ms * ms, min_silence_duration_ms * ms
    max_speech = max_speech_duration_s * sampling_rate - 2 * speech_pad_ms * ms

    segs: List[List[int]] = []
    start: Optional[int] = None
    silence_at: Optional[int] = None
    for i, (p, f) in enumerate(zip(probs, flags)):
        t = i * FRAME_SAMPLES
        speaking = _speaking(p, f, start is not None and silence_at is None, threshold, neg)
        if start is None:
            if speaking:
                start = t
            continue
        if speaking:
            silence_at = None
        elif silence_at is None:
            silence_at = t
        if silence_at is not None and t + FRAME_SAMPLES - silence_at >= min_silence:
            segs.append([start, silence_at])
            start = silence_at = None
        elif t + FRAME_SAMPLES - start > max_speech:
            end = silence_at if silence_at is not None else t + FRAME_SAMPLES
            segs.append([start, end])
            start = silence_at = None
    if start is not None:
        segs.append([start, silence_at if silence_at is not None else n_samples])
    segs = [s for s in segs if s[1] - s[0] >= min_speech]

    pad = speech_pad_ms * ms
    for i, s in enumerate(segs):  # pad, but never past the middle of a gap
        lo = 0 if i == 0 else (segs[i - 1][1] + s[0] + 1) // 2
        hi = n_samples if i == len(segs) - 1 else (s[1] + segs[i + 1][0]) // 2
        s[0], s[1] = max(lo, s[0] - pad), min(hi, s[1] + pad)
    if return_seconds:
        return [{"start": round(a / sampling_rate, 3), "end": round(b / sampling_rate, 3)}
                for a, b in segs]
    return [{"start": a, "end": b} for a, b in segs]


class VADIterator:
    """Streaming segmenter: feed chunks of any size, get {'start'} / {'end'} events."""

    def __init__(self, threshold: Optional[float] = None, sampling_rate: int = SAMPLE_RATE,
                 min_silence_duration_ms: int = 100, speech_pad_ms: int = 30,
                 neg_threshold: Optional[float] = None) -> None:
        _check_rate(sampling_rate)
        self.threshold, self.sampling_rate = threshold, sampling_rate
        self.neg_threshold = _neg(threshold, neg_threshold)
        self.min_silence = min_silence_duration_ms * sampling_rate // 1000
        self.pad = speech_pad_ms * sampling_rate // 1000
        self._vad = Vad()
        self.reset_states()

    def reset_states(self) -> None:
        self._vad.reset()
        self._rest: Optional[array] = None
        self.triggered = False
        self.current_sample = 0  # samples scored so far
        self._silence_at: Optional[int] = None
        self._events: deque = deque()

    reset = reset_states

    def _out(self, key: str, sample: int, seconds: bool) -> Timestamp:
        return {key: round(sample / self.sampling_rate, 3) if seconds else sample}

    def __call__(self, chunk: Any, return_seconds: bool = False) -> Optional[Timestamp]:
        """Push audio; returns the next event, or None.

        A chunk long enough to yield several events returns the rest on the
        next calls, or from flush()."""
        mv = _view(chunk)
        if self._rest is not None and self._rest.typecode != mv.format:
            raise TypeError("do not mix int16 and float32 chunks in one stream")
        buf = (self._rest or array(mv.format)) + array(mv.format, mv.tobytes())
        n = len(buf) // FRAME_SAMPLES * FRAME_SAMPLES
        self._rest = buf[n:]
        probs, flags = self._vad._score(memoryview(buf[:n]), n // FRAME_SAMPLES)
        for p, f in zip(probs, flags):
            t = self.current_sample
            self.current_sample += FRAME_SAMPLES
            speaking = _speaking(p, f, self.triggered and self._silence_at is None,
                                 self.threshold, self.neg_threshold)
            if speaking:
                self._silence_at = None
                if not self.triggered:
                    self.triggered = True
                    self._events.append(self._out("start", max(0, t - self.pad), return_seconds))
            elif self.triggered:
                if self._silence_at is None:
                    self._silence_at = t
                if self.current_sample - self._silence_at >= self.min_silence:
                    self.triggered, end = False, self._silence_at + self.pad
                    self._silence_at = None
                    self._events.append(self._out("end", end, return_seconds))
        return self._events.popleft() if self._events else None

    def flush(self, return_seconds: bool = False) -> Optional[Timestamp]:
        """End of stream: a queued event, else the end of an open segment, else None."""
        if self._events:
            return self._events.popleft()
        if not self.triggered:
            return None
        end = self._silence_at
        if end is None:
            end = self.current_sample + len(self._rest or ())
        self.triggered, self._silence_at = False, None
        return self._out("end", end, return_seconds)


def read_audio(path: str, sampling_rate: int = SAMPLE_RATE) -> bytes:
    """PCM16 bytes of a 16 kHz mono 16-bit WAV file."""
    with wave.open(str(path), "rb") as w:
        got = (w.getframerate(), w.getnchannels(), w.getsampwidth())
        if got != (sampling_rate, 1, 2) or sampling_rate != SAMPLE_RATE:
            raise ValueError(
                f"{path}: need 16000 Hz mono 16-bit WAV, got {got[0]} Hz, {got[1]} ch, "
                f"{8 * got[2]}-bit; convert with: "
                f"ffmpeg -i {path} -ac 1 -ar 16000 -c:a pcm_s16le out.wav")
        return w.readframes(w.getnframes())


def _join(parts: List[Any], audio: Any) -> Any:
    if isinstance(audio, (bytes, bytearray)):
        return type(audio)(b"".join(parts))
    if isinstance(audio, array):
        return sum(parts, array(audio.typecode))
    if type(audio).__module__ == "numpy":  # only loaded if the caller uses it
        return sys.modules["numpy"].concatenate([audio[:0]] + parts)
    raise TypeError("audio must be bytes, bytearray, array.array or a numpy array")


def collect_chunks(timestamps: List[Timestamp], audio: Any) -> Any:
    """The speech parts of audio, joined. Timestamps in samples."""
    k = 2 if isinstance(audio, (bytes, bytearray)) else 1  # bytes per sample
    return _join([audio[int(t["start"]) * k:int(t["end"]) * k] for t in timestamps], audio)


def drop_chunks(timestamps: List[Timestamp], audio: Any) -> Any:
    """audio without its speech parts. Timestamps in samples."""
    k, at, parts = 2 if isinstance(audio, (bytes, bytearray)) else 1, 0, []
    for t in timestamps:
        parts.append(audio[at:int(t["start"]) * k])
        at = int(t["end"]) * k
    parts.append(audio[at:])
    return _join(parts, audio)
