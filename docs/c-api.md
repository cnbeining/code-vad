# C API

code-vad is a streaming voice activity detector in pure C99. The public API is
six functions in [`include/code_vad.h`](../include/code_vad.h). Besides the C
standard library it needs only libm.

- Input: 16 kHz mono PCM16, in frames of 10 ms (160 `int16_t` samples).
- Output per frame: a smoothed speech probability in [0, 1] and a 0/1
  decision.
- Causal: each result depends only on the current frame and earlier ones.

## Contents

- [Constants and types](#constants-and-types)
- [Functions](#functions)
- [Memory](#memory)
- [Streaming and reset](#streaming-and-reset)
- [Probability and decision](#probability-and-decision)
- [Input level](#input-level)
- [Threading](#threading)
- [Building and linking](#building-and-linking)
- [Compiling the sources into your project](#compiling-the-sources-into-your-project)
- [Batch functions in the Python wheel's library](#batch-functions-in-the-python-wheels-library)

## Constants and types

```c
#define CODE_VAD_SAMPLE_RATE 16000
#define CODE_VAD_FRAME_SAMPLES 160 /* 10 ms */

typedef struct code_vad code_vad;   /* opaque */
```

## Functions

### `size_t code_vad_state_size(void)`

Bytes needed for a caller-provided state buffer. About 19 KiB (19720 bytes on
a Linux x86_64 gcc build); the exact value depends on the platform and
compiler, so query it at run time rather than hard-coding it.

### `code_vad *code_vad_init(void *mem, size_t mem_size)`

Builds a detector in caller memory. No heap use. Returns `mem` as a
`code_vad *`, or `NULL` if `mem` is `NULL`, is not aligned as for `malloc`, or
`mem_size < code_vad_state_size()`.

The memory belongs to the caller and must stay valid while the detector is in
use. To discard the detector, just stop using it (and free or reuse the
memory as you like). Never pass it to `code_vad_destroy`. Calling
`code_vad_init` again on the same memory gives a fresh detector.

### `code_vad *code_vad_create(void)`

Heap convenience: allocates `code_vad_state_size()` bytes with `malloc` and
initialises them as `code_vad_init` does. Returns `NULL` if allocation fails.

### `void code_vad_destroy(code_vad *vad)`

Frees a detector made by `code_vad_create`. Only for those: never for one made
by `code_vad_init`.

### `void code_vad_reset(code_vad *vad)`

Forgets all signal history. The detector is then in the same state as right
after `code_vad_init` or `code_vad_create`.

### `float code_vad_push_frame(code_vad *vad, const int16_t frame[160], int *is_speech)`

Consumes one 10 ms frame and returns the speech probability in [0, 1]. If
`is_speech` is not `NULL`, stores the 0/1 decision there. It never allocates.

`frame` must point to `CODE_VAD_FRAME_SAMPLES` readable samples. The detector
does not keep the pointer.

## Memory

| | `code_vad_init` | `code_vad_create` |
|-|-----------------|-------------------|
| Who owns the memory | caller | library (`malloc`) |
| Heap use | none | one allocation |
| Release | caller's business | `code_vad_destroy` |

After setup, `code_vad_push_frame` and `code_vad_reset` never touch the heap,
whichever way the detector was made.

**Alignment.** `code_vad_init` needs memory aligned as `malloc` would align it:
suitable for `long long`, `long double` and pointers. Memory from `malloc`,
`calloc` or an arena with that alignment works. For static or stack storage,
C99 has no `max_align_t`, so use a union:

```c
#include "code_vad.h"

#define VAD_STATE_BYTES 32768   /* generous; checked below */

static union {
    long double ld;
    long long ll;
    void *p;
    unsigned char bytes[VAD_STATE_BYTES];
} vad_mem;

code_vad *vad_open(void)
{
    if (code_vad_state_size() > sizeof(vad_mem))
        return NULL;
    return code_vad_init(&vad_mem, sizeof(vad_mem));
}
```

With C11 you can use `_Alignas(max_align_t) unsigned char buf[N];` instead.

For several detectors, allocate `n * code_vad_state_size()` rounded so each
slot starts on a malloc-aligned boundary, or give each its own union.

## Streaming and reset

A detector holds the history of one audio stream. Push that stream's frames
in order, without gaps or overlap; results for a frame depend on all earlier
frames. Splitting a stream into frames is the caller's job: the API has no
internal buffering, so keep a remainder of fewer than 160 samples yourself if
your audio arrives in other block sizes.

Start a new, unrelated stream with `code_vad_reset` (or a fresh detector). The
detector adapts to the background noise of a stream as it runs, so carrying
state from one recording into another is usually not what you want.

## Probability and decision

The probability is the logistic of a smoothed speech log-odds `s`: `s` rises
at once, and falls slowly only while there is sound. The decision written to
`*is_speech` applies hysteresis to `s`:

- it turns on when `s >= 0.4043` (probability about 0.600);
- it turns off when `s < -0.575` (probability about 0.360).

Do not compare the probability to 0.5 expecting the same result. In clear
speech the probability is typically above 0.9; in silence and room tone it is
about 0.03.

Use the built-in decision unless you have measured a better rule for your
data. If you apply your own threshold to the probability, you also replace the
hysteresis.

Segment boundaries are the frames where the decision changes. Frame `n`
(counting from 0 since the last reset) covers
`[n * 160, (n + 1) * 160)` samples, that is `n * 0.01` seconds onward.

## Input level

The header states: results do not depend on input level (RMS) from about -10
down to -55 dBFS. Quieter than that, int16 rounding noise comes close enough to
the signal to change them; speech is still found at -72 dBFS. No gain
normalisation is needed within that range.

## Threading

The library has no mutable global state. Detectors are independent, so
different detectors can be used from different threads at the same time
without locking. A single detector is not safe to use from two threads at
once. Use one detector per stream and per thread.

## Building and linking

```sh
make            # build/libcode_vad.a and build/libcode_vad.so
make check      # invariants: streaming parity, finite outputs,
                # zero heap in push_frame, ASan/UBSan, DSM
```

Your code needs only `include/code_vad.h`.

Static:

```sh
cc -std=c99 -O2 -Iinclude app.c build/libcode_vad.a -lm
```

Shared:

```sh
cc -std=c99 -O2 -Iinclude app.c -Lbuild -lcode_vad -lm
# at run time the loader must find libcode_vad.so, e.g. LD_LIBRARY_PATH=build
```

Always link `-lm`.

The stripped shared library is about 21.2 KiB (21688 bytes measured on Linux
x86_64 with gcc). One core processes audio about 530x faster than real time
(pure-C real-time factor 0.00188, AMD Ryzen 5 PRO 3400G).

A complete example that streams a WAV file through the detector is
[`examples/stream_wav.c`](../examples/stream_wav.c):

```sh
make lib
cc -std=c99 -Wall -Wextra -Werror -O2 -Iinclude -Isrc \
   examples/stream_wav.c build/libcode_vad.a -lm -o stream_wav
./stream_wav speech.wav       # speech segments: start end (seconds)
./stream_wav -f speech.wav    # per frame: time prob decision
```

## Compiling the sources into your project

The library is plain C99 with no configuration step. Compile every
`src/l*/*.c` file with `-Iinclude -Isrc` and link with `-lm`:

```sh
cc -std=c99 -O2 -Iinclude -Isrc -c src/l*/*.c
```

The Makefile compiles `src/l0/fft.c` (the per-bin work) with `-O2` and
everything else with `-Oz` (GCC 12 or later), all with `-flto` and section
garbage collection, to keep the library small. Compiling everything with one
level also works, and gives the same outputs.

Internal functions are named with a `cv_` prefix and have external linkage.
If your project already uses that prefix, check for clashes. (The shared
libraries of the Makefile and of the Python wheel export only the
`code_vad_*` functions; the static library does not hide them.)

### Source layout

The sources form a strict lower-triangular layer DAG, `L0 -> L1 -> ... -> L6`.
A file includes only its own header and lower layers, never a sibling in the
same layer. `make check-dsm` enforces this.

| Layer | Directory | Role |
|-------|-----------|------|
| L0 | `src/l0` | types, FFT, math, generated head tables (`model.c`) |
| L1 | `src/l1` | front-end |
| L2 | `src/l2` | independent features: pitch, shape, spectral, spectro-temporal modulation (STM) |
| L3 | `src/l3` | adaptive state: noise_floor, activity, context, texture, causal views (0.1/0.5/1.5 s), head logit context |
| L4 | `src/l4` | pure frame scorers: activity, and the head (M2 subclass log-sum-exp, M5 logit-context combiner, U3 singing/laughter veto) |
| L5 | `src/l5` | activity-gated, non-saturating smoothing of the head log-odds + hysteresis |
| L6 | `src/l6` | C ABI, the only file that includes `code_vad.h`; U3 onset ramp |

## Batch functions in the Python wheel's library

The shared library inside the Python package (`code_vad/_libcode_vad.so`,
`.dylib` or `.dll`) is built from the same sources plus
`python/code_vad/_bridge.c`, which exports two more functions. They are not
declared in `code_vad.h` and are not in `build/libcode_vad.*`; declare them
yourself if you load that library from another language:

```c
void code_vad_score_i16(code_vad *vad, const int16_t *pcm, size_t n_frames,
                        float *out_probs, uint8_t *out_flags);
void code_vad_score_f32(code_vad *vad, const float *pcm, size_t n_frames,
                        float *out_probs, uint8_t *out_flags);
```

Both push `n_frames` consecutive frames (`n_frames * 160` samples from `pcm`)
through `code_vad_push_frame` and write one probability to
`out_probs[i]` and one 0/1 decision to `out_flags[i]` per frame. The
detector's state carries over, exactly as with repeated `code_vad_push_frame`
calls.

`code_vad_score_f32` takes float samples in [-1, 1]: each is clamped to that
range (NaN becomes 0), scaled by 32767 and rounded to int16 before scoring.
