# code-vad

A streaming voice activity detector for 16 kHz mono PCM16 audio, written in
pure C99 DSP. It has no neural network and no runtime dependency other than
libm. It reads audio in 10 ms frames (160 samples), is causal, and returns
a speech probability and a 0/1 decision for each frame.

- Stripped `libcode_vad.so` is about 21.2 KiB (21688 bytes, Linux x86_64, gcc).
- The detector state is about 19 KiB (19720 bytes on Linux x86_64, gcc). Query
  `code_vad_state_size()` at run time for the exact size.
- About 530x faster than real time on one core (pure-C real-time factor
  0.00188, AMD Ryzen 5 PRO 3400G).
- `code_vad_push_frame` never allocates. `code_vad_init` builds the detector
  in memory you provide, with no heap use at all.
- Output does not depend on input level from about -10 down to -55 dBFS RMS.
- Python bindings (`import code_vad`) use ctypes over the same C library, with
  no runtime dependencies and no `Python.h`.

Neural VADs (Silero, TEN) and WebRTC VAD are used only as comparators during
development. None of them is part of the library.

## Python quickstart

The package is not on PyPI yet. Install it from a source checkout (needs a C99
compiler, no Python headers):

```sh
python -m pip install .
```

Once published, `pip install code-vad` will install a prebuilt wheel.

Input must be 16 kHz mono. Convert other files first:

```sh
ffmpeg -i in.mp3 -ac 1 -ar 16000 -c:a pcm_s16le out.wav
```

Speech segments of a file:

```python
import code_vad

audio = code_vad.read_audio("out.wav")          # bytes, PCM16 little-endian
for seg in code_vad.get_speech_timestamps(audio, return_seconds=True):
    print(seg["start"], seg["end"])
```

Frame by frame (each frame is exactly 160 samples):

```python
vad = code_vad.Vad()
prob, speech = vad.push_frame(frame)            # bytes, array('h'), numpy int16/float32, ...
probs = vad.frame_probs(audio)                  # array('f'), one value per 10 ms
```

Streaming with chunks of any size (silero-style events):

```python
it = code_vad.VADIterator()
for chunk in chunks:                            # e.g. 512 samples each
    event = it(chunk, return_seconds=True)      # {'start': t}, {'end': t} or None
    if event:
        print(event)
while (event := it.flush()) is not None:        # queued events, then the end of an open segment
    print(event)
```

Command line:

```sh
code-vad out.wav --seconds          # one "start end" line per segment
python -m code_vad out.wav --json
```

Full reference, input types, and migration from `webrtcvad` and `silero-vad`:
[docs/python-api.md](https://github.com/cnbeining/code-vad/blob/main/docs/python-api.md).

## C99 quickstart

The whole API is six functions in [`include/code_vad.h`](https://github.com/cnbeining/code-vad/blob/main/include/code_vad.h).

Zero heap, detector in caller memory:

```c
#include "code_vad.h"

static union { long double ld; long long ll; void *p; unsigned char b[32768]; } mem;

code_vad *vad = (code_vad_state_size() <= sizeof(mem))
                    ? code_vad_init(&mem, sizeof(mem)) : NULL;   /* NULL on failure */
int speech;
float prob = code_vad_push_frame(vad, frame /* int16_t[160] */, &speech);
```

Heap convenience:

```c
code_vad *vad = code_vad_create();
/* ... code_vad_push_frame(vad, frame, &speech) ... */
code_vad_destroy(vad);              /* never on a detector from code_vad_init */
```

Build and link:

```sh
make                                # build/libcode_vad.a and build/libcode_vad.so
cc -std=c99 -O2 -Iinclude app.c build/libcode_vad.a -lm
```

A complete streaming example that reads a WAV file is in
[examples/stream_wav.c](https://github.com/cnbeining/code-vad/blob/main/examples/stream_wav.c). The embedding guide is
[docs/c-api.md](https://github.com/cnbeining/code-vad/blob/main/docs/c-api.md).

## Probability and decision

The probability is the logistic of a smoothed speech log-odds: it rises at
once, and falls slowly only while there is sound. The built-in decision applies
hysteresis to that log-odds: it turns on at 0.4043 and off below -0.575, that
is when the probability reaches about 0.600 and when it falls below about
0.360. In clear speech the probability is typically above 0.9; in silence and
room tone it is about 0.03.

Use the built-in decision unless you have a reason not to. In Python,
`threshold=None` (the default everywhere) selects it; passing a float replaces
it with a plain `prob >= threshold` test per frame.

## Architecture

The source is a strict lower-triangular layer DAG, `L0 -> L1 -> ... -> L6`. A
file includes only its own header and lower layers, never a sibling in the same
layer. `make check-dsm` enforces this.

| Layer | Directory | Role |
|-------|-----------|------|
| L0 | `src/l0` | types, FFT, math, generated head tables (`model.c`) |
| L1 | `src/l1` | front-end |
| L2 | `src/l2` | independent features: pitch, shape, spectral, spectro-temporal modulation (STM) |
| L3 | `src/l3` | adaptive state: noise_floor, activity, context, texture, causal views (0.1/0.5/1.5 s), head logit context |
| L4 | `src/l4` | pure frame scorers: activity, and the head (M2 subclass log-sum-exp, M5 logit-context combiner, U3 singing/laughter veto) |
| L5 | `src/l5` | activity-gated, non-saturating smoothing of the head log-odds + hysteresis |
| L6 | `src/l6` | C ABI (`include/code_vad.h`), U3 onset ramp |

No layer contains a neural network. Benchmark results for each build are in
[LEDGER.md](https://github.com/cnbeining/code-vad/blob/main/LEDGER.md).

## Build and test

```sh
make                                # static and shared library in build/
make check                          # invariants: streaming parity, finite outputs,
                                    # zero heap in push_frame, ASan/UBSan, DSM
python -m pip install .             # Python package
```

Wheel building and release notes are in
[docs/python-api.md](https://github.com/cnbeining/code-vad/blob/main/docs/python-api.md#building-and-releasing).

## License

MIT. See [LICENSE](https://github.com/cnbeining/code-vad/blob/main/LICENSE).
