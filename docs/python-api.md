# Python API

Package `code-vad`, imported as `code_vad`. Version 0.2.0, Python 3.9 or newer,
no runtime dependencies.

The package is a ctypes binding to a pure C99 shared library shipped inside it
(`code_vad/_libcode_vad.so`, `.dylib` or `.dll`). The library does not use
`Python.h`. One wheel per OS and architecture, tagged `py3-none-<platform>`,
serves every CPython 3.9+ (tested so far: CPython 3.13 on Linux x86_64; PyPy should work through its ctypes but is untested). The sdist builds with any C99
`cc`; Python development headers are not needed.

- [Installing](#installing)
- [Audio input](#audio-input)
- [Constants](#constants)
- [Vad](#vad): low-level, frame by frame
- [get_speech_timestamps](#get_speech_timestamps): segments of a whole buffer
- [VADIterator](#vaditerator): streaming segment events
- [read_audio, collect_chunks, drop_chunks](#helpers)
- [Command line](#command-line)
- [Threading](#threading)
- [Migrating from webrtcvad](#migrating-from-webrtcvad)
- [Migrating from silero-vad](#migrating-from-silero-vad)
- [Building and releasing](#building-and-releasing)

## Installing

The package is not on PyPI yet. From a source checkout:

```sh
python -m pip install .
```

Once published, `pip install code-vad` will install a prebuilt wheel where one
exists for your platform and otherwise build the sdist with your C compiler.

## Audio input

Every function that takes audio accepts:

| Type | Meaning |
|------|---------|
| `bytes`, `bytearray`, `memoryview` of bytes | PCM16, little-endian, 2 bytes per sample |
| `array.array('h')` | int16 samples |
| `array.array('f')` | float samples in [-1, 1]; clamped and rounded to int16 in C (NaN becomes 0) |
| numpy `int16` or `float32` array | 1-D and C-contiguous |

The package never imports numpy; it reads numpy arrays through the buffer
protocol. A byte buffer of odd length or a multi-dimensional array raises
`ValueError`; any other element type raises `TypeError`.

Audio must be 16 kHz mono. Every `sample_rate` / `sampling_rate` argument
accepts only `16000` and raises `ValueError` for anything else. Resample first,
for example:

```sh
ffmpeg -i in.mp3 -ac 1 -ar 16000 -c:a pcm_s16le out.wav
```

## Constants

| Name | Value |
|------|-------|
| `SAMPLE_RATE` | 16000 |
| `FRAME_SAMPLES` | 160 |
| `FRAME_MS` | 10 |
| `FRAME_BYTES` | 320 |
| `__version__` | `"0.2.0"` |

`state_size() -> int` returns the bytes of C state per detector (about 19 KiB; 19720 on Linux
x86_64).

## Vad

```python
code_vad.Vad(threshold: float | None = None)
```

`CodeVad` is an alias. A `Vad` wraps one streaming detector. It is causal:
each call continues from the state left by the previous one, so feed one
stream's audio in order and call `reset()` before starting a new stream.

`threshold` selects how the per-frame decision is made:

- `None` (default): the detector's built-in decision. It applies hysteresis to
  the smoothed speech log-odds: on at `>= 0.4043`, off below `-0.575`, that
  is at a probability of about 0.600 and below about 0.360. In clear speech
  the probability is typically above 0.9; in silence and room tone it is
  about 0.03.
- a float: the decision is `prob >= threshold` for each frame, with no
  hysteresis.

The threshold only changes the decision; the probabilities are the same either
way.

### Methods

`push_frame(frame) -> tuple[float, bool]`
: Score exactly one 10 ms frame (160 samples). Returns the probability and the
  decision. Any other length raises `ValueError`.

`frame_prob(frame) -> float`
: Same as `push_frame(frame)[0]`.

`is_speech(buf, sample_rate=16000) -> bool`
: webrtcvad-compatible signature. `buf` holds 10, 20 or 30 ms (160, 320 or 480
  samples). Each 10 ms sub-frame is pushed in order; returns `True` if any of
  them is speech. Other lengths raise `ValueError`.

`frame_probs(audio, sample_rate=16000, *, pad_last=False) -> array.array('f')`
: One probability per 10 ms frame for the whole buffer, scored in a single C
  call. A trailing partial frame is dropped, unless `pad_last=True`, which
  zero-pads it to a full frame. State carries over between calls, so a long
  stream can be scored in consecutive pieces whose lengths are multiples of
  160 samples.

`reset()`
: Forget all signal history.

`close()`
: Free the C state. Afterwards scoring raises `ValueError`. Calling it twice is
  safe. `Vad` is also a context manager (`with code_vad.Vad() as vad:`) and
  frees its state when garbage-collected.

The `threshold` attribute can be changed between calls.

### Example

```python
import code_vad

audio = code_vad.read_audio("speech.wav")
with code_vad.Vad() as vad:
    for i in range(0, len(audio) - code_vad.FRAME_BYTES + 1, code_vad.FRAME_BYTES):
        prob, speech = vad.push_frame(audio[i:i + code_vad.FRAME_BYTES])
        print(f"{i // code_vad.FRAME_BYTES * 0.01:.2f} {prob:.3f} {int(speech)}")
```

To avoid one Python call per frame, score a whole buffer in one call:

```python
probs = code_vad.Vad().frame_probs(audio)       # len(probs) == number of whole frames
```

## get_speech_timestamps

```python
code_vad.get_speech_timestamps(
    audio, *, threshold=None, sampling_rate=16000,
    min_speech_duration_ms=250, max_speech_duration_s=float("inf"),
    min_silence_duration_ms=100, speech_pad_ms=30,
    return_seconds=False, neg_threshold=None,
) -> list[dict]
```

Speech segments in the style of silero-vad: a list of
`{"start": int, "end": int}` in samples, or in seconds rounded to 3 decimals
with `return_seconds=True`. Each call uses a fresh detector, so calls are
independent.

- `threshold=None` (recommended) uses the built-in decision.
- A float uses silero-vad's rule: speech starts at `prob >= threshold` and
  continues while `prob >= neg_threshold`, which defaults to
  `max(threshold - 0.15, 0.01)`.
- A segment ends after `min_silence_duration_ms` of non-speech. Segments
  shorter than `min_speech_duration_ms` are dropped. Segments are split once
  longer than `max_speech_duration_s`.
- Each segment is padded by `speech_pad_ms` on both sides, never past the
  middle of the gap to its neighbour or past the ends of the audio.

```python
ts = code_vad.get_speech_timestamps(audio, return_seconds=True)
# [{'start': 0.51, 'end': 2.37}, ...]
```

## VADIterator

```python
code_vad.VADIterator(threshold=None, sampling_rate=16000,
                     min_silence_duration_ms=100, speech_pad_ms=30,
                     neg_threshold=None)
```

Streaming segmentation. Call the iterator with consecutive chunks of audio:

`it(chunk, return_seconds=False) -> dict | None`
: Returns `{"start": n}` when speech begins, `{"end": n}` when it ends, or
  `None`. Positions count from the start of the stream, in samples (or
  seconds with `return_seconds=True`). Chunks may be of any size: the iterator
  keeps the samples that do not fill a 10 ms frame and scores them with the
  next chunk, so 512-sample chunks as used with silero-vad work. If a single
  chunk produces more than one event, the first is returned and the rest are
  queued: each later call (or `flush()`) returns the next one, so no event is
  lost. Do not mix int16 and float chunks in one stream (`TypeError`).

`flush(return_seconds=False) -> dict | None`
: At end of stream: returns the next queued event if there is one, else a
  closing `{"end": n}` if speech is still open, else `None`. Call it until it
  returns `None`.

`reset_states()` (alias `reset()`)
: Start a new stream.

`threshold` and `neg_threshold` mean the same as for `get_speech_timestamps`.

```python
it = code_vad.VADIterator()
for chunk in chunks:
    event = it(chunk, return_seconds=True)
    if event:
        print(event)
while (event := it.flush(return_seconds=True)) is not None:
    print(event)
```

## Helpers

`read_audio(path, sampling_rate=16000) -> bytes`
: Reads a WAV file with the stdlib `wave` module and returns its PCM16 bytes.
  Only 16 kHz mono 16-bit WAV is accepted; anything else raises `ValueError`
  with the ffmpeg command to convert it.

`collect_chunks(timestamps, audio)`
: The speech parts of `audio`, concatenated.

`drop_chunks(timestamps, audio)`
: `audio` with the speech parts removed.

Both take timestamps in samples (the default of `get_speech_timestamps`) and
return the same type as `audio`: `bytes`, `bytearray`, `array.array` or numpy
array.

```python
ts = code_vad.get_speech_timestamps(audio)
speech_only = code_vad.collect_chunks(ts, audio)
```

## Command line

```sh
code-vad file.wav [options]
python -m code_vad file.wav [options]
```

Prints one `start end` line per segment, in samples, or in seconds with
`--seconds`. The input must be a 16 kHz mono 16-bit WAV.

| Option | Default | Meaning |
|--------|---------|---------|
| `--threshold FLOAT` | built-in decision | probability threshold |
| `--min-speech-ms N` | 250 | drop shorter segments |
| `--min-silence-ms N` | 100 | silence that ends a segment |
| `--speech-pad-ms N` | 30 | padding on each side |
| `--seconds` | off | times in seconds |
| `--json` | off | print the list of segments as JSON |
| `--srt` | off | print SRT subtitles, one cue per segment |

## Threading

ctypes releases the GIL during each C call, and batch scoring
(`frame_probs`, `get_speech_timestamps`, `VADIterator`, multi-frame
`is_speech`) loops over the frames in C. Detectors are independent, so
separate `Vad` objects can score in parallel threads. A single `Vad` holds one
stream's state and must not be used from two threads at once: use one `Vad`
(or `VADIterator`) per stream and per thread.

## Migrating from webrtcvad

```python
# webrtcvad
import webrtcvad
vad = webrtcvad.Vad(2)
speech = vad.is_speech(frame, 16000)

# code_vad
import code_vad
vad = code_vad.Vad()
speech = vad.is_speech(frame, 16000)
```

- `frame` may be 10, 20 or 30 ms of PCM16 bytes, as in webrtcvad.
- There are no aggressiveness modes. To trade misses against false alarms,
  pass a probability threshold, `code_vad.Vad(threshold=...)`, instead of a
  mode. The default (`None`) is the built-in decision.
- Only 16 kHz is accepted; webrtcvad also takes 8, 32 and 48 kHz.
- A `code_vad.Vad` is a streaming detector with memory: feed frames in order,
  one object per stream, and `reset()` between streams.

## Migrating from silero-vad

```python
# silero-vad
from silero_vad import load_silero_vad, read_audio, get_speech_timestamps, VADIterator
model = load_silero_vad()
wav = read_audio("speech.wav")
ts = get_speech_timestamps(wav, model, return_seconds=True)
it = VADIterator(model)

# code_vad
import code_vad
audio = code_vad.read_audio("speech.wav")
ts = code_vad.get_speech_timestamps(audio, return_seconds=True)
it = code_vad.VADIterator()
```

- No model argument: drop `model` from `get_speech_timestamps` and
  `VADIterator`.
- The probability scale differs. silero-vad's default threshold of 0.5 does
  not carry over: the built-in decision here switches on at a probability of
  about 0.600 and off below about 0.360. Leave `threshold=None` unless you
  have measured a better value on your own data.
- silero-vad's `read_audio` returns a float torch tensor and resamples;
  `code_vad.read_audio` returns PCM16 bytes and accepts only 16 kHz mono
  16-bit WAV. Both `get_speech_timestamps` functions take their own
  `read_audio` output directly. A float32 numpy array (for example
  `tensor.numpy()`) is also accepted.
- Only 16 kHz is supported.
- `VADIterator` accepts chunks of any size, including silero's 512 samples,
  and adds `flush()` for the end of a stream.

## Building and releasing

The package is not published. These are the steps to build distributable
artifacts.

Wheel for the current platform:

```sh
python -m pip wheel . --no-deps -w dist
# or, with the 'build' package installed:
python -m build
```

`python -m build` produces both the sdist and the wheel. Building an sdist
with `python setup.py sdist` is not recommended.

The wheel contains no Python extension module, only a plain shared library
loaded with ctypes, so it is tagged `py3-none-<platform>` and one wheel per
OS and architecture serves every CPython 3.9+ (and, untested, PyPy).

Platform notes:

- **Linux**: `setup.py` tags the wheel `manylinux_2_<n>_<arch>` itself. The
  library links only `libc.so.6` and `libm.so.6`, and `<n>` is the newest
  glibc symbol version it needs. That is the tag `auditwheel show` reports;
  run that once on a release wheel to confirm it. On glibc 2.27 or newer,
  `expf` and `logf` bind to their `GLIBC_2.27` versions, so a wheel built
  there is `manylinux_2_27`. To support older systems, build in an older
  manylinux container, for example with cibuildwheel. Against musl, or with
  any other dependency, the wheel keeps the local `linux_<arch>` tag, which
  PyPI rejects; use cibuildwheel (musllinux) there.
- **Library size**: the library is stripped, and exports only the
  `code_vad_*` functions: a GNU linker version script on Linux,
  `-exported_symbols_list` on macOS. On Linux it also links with
  `-z noseparate-code` (one R+X load segment; RELRO kept). If the linker
  rejects these options, the build drops them, that one first, down to a
  plain link. On Linux x86_64 with gcc the library is
  22,464 bytes and the wheel about 22 KB. The library is larger than the
  Makefile's 18,344 bytes because the wrapper's two batch functions push the
  code past a page boundary, and the linker pads the file to the next page.
- **macOS**: the library is built as `_libcode_vad.dylib` with the system
  `cc`. Build on each architecture you ship (or with cibuildwheel).
- **Windows**: the library is built as `_libcode_vad.dll` with MSVC through
  setuptools. This path is untested so far.

The C compiler is taken from `CC` (default `cc`) on non-MSVC platforms.

Before uploading, check the metadata:

```sh
twine check dist/*
```
