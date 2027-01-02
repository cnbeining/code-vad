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

## Benchmarks

Held-out evaluation of the frozen `libcode_vad.so` binary against neural and
classical comparators on 16 kHz audio:

| Detector | AVA-Speech (55 movies) | `vad-bench` (73 clips) | Deployed size (artifact + runtime) | Stream state | Speed (Ryzen 5 PRO 3400G) |
|---|---|---|---|---|---|
| **`code-vad`** | **0.9159** AUC (77.3% recall @ 9.0% FPR) | 0.9786 AUC (7.0% FA / 7.3% miss) | **21.2 KiB** (0 B runtime; 0.98% of Silero v6 ONNX) | 19.3 KiB | **531× RT** pure C (1.88 ms/s); 0.00255 Python RTF |
| **Silero VAD v6** | 0.9135 AUC (`[-0.0048, +0.0099]` CI) | **0.9809** AUC (`[-0.0120, +0.0078]` CI) | 35.3 MiB (2.10 MiB ONNX + 33.21 MiB ORT) | 1.25 KiB\* | 0.00886 Python RTF (3.5× slower than `code-vad`) |
| **Silero VAD v5** | 0.9049 AUC | 0.9780 AUC | 35.4 MiB (2.22 MiB ONNX + 33.21 MiB ORT) | 1.25 KiB\* | 0.01553 Python RTF (6.1× slower) |
| **TEN VAD (10 ms)** | 0.8948 AUC | 0.9182 AUC | 1.58 MiB (305.9 KiB `.so` + 1.28 MiB `libc++`) | n/r | 0.01050 Python RTF (4.1× slower) |
| **WebRTC VAD (mode 3)** | 71.7% recall @ 32.0% FPR (binary) | 48.5% FA / 9.7% miss (binary) | 50.7 KiB extension (0 B runtime) | **736 B** | **0.00024** Python RTF (10.6× faster) |

<sub>Paired 95% bootstrap CIs are for `code-vad` minus Silero VAD v6 ROC-AUC. \*Silero API state only, excluding the ONNX Runtime arena.</sub>

Silero VAD v6 leads at strict 3.16% FPR on AVA-Speech (68.3% vs. 66.0% recall) and on `vad-bench` without singing (0.9869 vs. 0.9792 AUC).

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

## Companion Voice Suite

`code-vad` is part of a six-library suite of standalone pure-C99 voice processing systems with no neural runtime:

| Repository | Task | Size & Single-Core CPU | Performance vs. Neural Rival |
| --- | --- | --- | --- |
| **[`code-vad`](https://github.com/cnbeining/code-vad)** *(this repo)* | Streaming 16 kHz voice activity detection | 21.2 KiB, 531x real time | Matches **Silero VAD v6** ROC-AUC (0.9159 vs. 0.9135 AVA-Speech; 0.9786 vs. 0.9809 `vad-bench`) |
| [`code-plc`](https://github.com/cnbeining/code-plc) | Opus packet loss concealment (20 ms) | 772 KB, 3.81 ms/s | Ahead of **Opus Deep PLC** (3.308 vs. 3.243 PLCMOS, 2.647 vs. 2.629 PESQ on PLC Challenge 2022; 8/8 sealed LibriSpeech cells) |
| [`code-derev`](https://github.com/cnbeining/code-derev) | Streaming 16 kHz single-channel dereverberation | 1.32 MB, 104.6 ms/s | Ahead of **DeepFilterNet3** in real rooms (+0.432/+0.350 vs. +0.330/+0.264 PESQ gain on RealMAN; rooms only, not a denoiser) |
| [`code-aec`](https://github.com/cnbeining/code-aec) | Streaming 16 kHz acoustic echo cancellation | 506 KB, 63.6 ms/s (207 KB fast: 17.0 ms/s) | Ahead of **Microsoft DEC** on far-end ERLE (75.71 vs. 71.49 dB; fresh 77.27 vs. 72.33 dB), behind on double-talk quality (3.15 vs. 3.58) |
| [`code-noise`](https://github.com/cnbeining/code-noise) | Streaming 16 kHz single-channel noise reduction | 580 KB, 70.1 ms/s | Close to **GTCRN** (ahead of GTCRN general on VoiceBank+DEMAND 2.713 vs. 2.534 PESQ; behind on sealed unseen noise 1.995 vs. 2.166) |
| [`code-eot`](https://github.com/cnbeining/code-eot) | End-of-turn detection (up to 8 s pause) | 11.5 MB, 4.9 ms/decision (22x faster) | Close to **Smart-Turn v3** (87.85% C / 89.40% lab mix vs. v3.0 88.97% and v3.2 INT8 91.64% on Pipecat v3.2) |

## Papers

- **Paper 1 (`code-vad`):** Jiasheng Zhuang, Yuanhang Zhang, and Xinghan Chen, *`code-vad`: A 21 KiB Pure-C Causal Voice Activity Detector Without Neural Networks*, [arXiv:2612.49265](https://arxiv.org/abs/2612.49265) (2026).
- **Paper 2 (Six-Task Suite):** Jiasheng Zhuang, Xinghan Chen, and Yuanhang Zhang, *What Do Neural Networks Buy in Real-Time Speech? Replacing Six Small Neural Voice Models with Pure C99*, preprint (arXiv link forthcoming).

## Authors

Developed at [ACI Chinese Fansub Group](https://chineseaci.com/).

- **David Zhuang (Beining)** — [cnbeining.com](https://www.cnbeining.com/) · GitHub [@cnbeining](https://github.com/cnbeining)
- **Xinghan Chen (Kirito)** — GitHub [@KiritoMiao](https://github.com/KiritoMiao)
- **Yuanhang Zhang (sailordiary)** — GitHub [@sailordiary](https://github.com/sailordiary)

## License

MIT. See [LICENSE](https://github.com/cnbeining/code-vad/blob/main/LICENSE).
