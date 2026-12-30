/* The hard invariants, nothing else.
 *   default build (ASan+UBSan): 1 causal streaming parity, 2 finite outputs,
 *                               4 clean sanitizer run
 *   -DCV_ALLOC_CHECK (no ASan): 3 no heap use in code_vad_push_frame
 *   5 (DSM include graph) lives in `make check-dsm` / `check-dsm-negative`. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "code_vad.h"
#ifndef CV_ALLOC_CHECK
#include "synth_speech.h"
#endif

#define FR CODE_VAD_FRAME_SAMPLES
#define NF 400
#define NS (NF * FR)
#define NKINDS 7

#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

typedef struct {
    float prob;
    int speech;
} out_t;

static uint32_t next(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s;
}

static int16_t noise(uint32_t *s, int amp)
{
    return (int16_t)((int)(next(s) % (uint32_t)(2 * amp)) - amp);
}

/* Edge inputs: zeros, +DC, -DC, square, impulse, PRNG noise, alternating. */
static void edge(int kind, int16_t *x, size_t n)
{
    uint32_t s = 1;
    size_t i;
    for (i = 0; i < n; i++) {
        switch (kind) {
        case 1: x[i] = 32767; break;
        case 2: x[i] = -32767; break;
        case 3: x[i] = (i / 40) % 2 ? -32767 : 32767; break;
        case 4: x[i] = i == n / 2 ? 32767 : 0; break;
        case 5: x[i] = noise(&s, 32768); break;
        case 6: x[i] = i % 2 ? INT16_MAX : INT16_MIN; break;
        default: x[i] = 0; break;
        }
    }
}

static void push(code_vad *v, const int16_t *frame, out_t *o)
{
    o->prob = code_vad_push_frame(v, frame, &o->speech);
}

#ifndef CV_ALLOC_CHECK
/* Alternating 0.5 s of faint noise and of speech, so the decision goes both ways
 * (loud noise will not do: the detector does not take it for speech). */
static void make_stream(int16_t *x)
{
    static float speech[NS];
    uint32_t s = 2;
    size_t i;
    synth_speech(speech, NS);
    for (i = 0; i < NS; i++)
        x[i] = (int16_t)(noise(&s, 30) +
                         ((i / (50 * FR)) % 2 ? (int)(3000.0f * speech[i]) : 0));
}

static void run(code_vad *v, const int16_t *x, out_t *o)
{
    size_t i;
    for (i = 0; i < NF; i++)
        push(v, x + i * FR, &o[i]);
}

/* Deliver x in chunks (1 = sample by sample, 0 = random sizes), re-frame,
 * scribble over the frame after each call, and run an unrelated instance in
 * between: catches retained input pointers and hidden shared state. */
static void run_chunked(code_vad *v, code_vad *other, const int16_t *x,
                        size_t fixed, out_t *o)
{
    int16_t acc[FR];
    size_t pos = 0, fill = 0, n = 0;
    uint32_t s = 3;
    out_t ignored;

    while (pos < NS) {
        size_t chunk = fixed ? fixed : 1 + next(&s) % 700;
        if (chunk > NS - pos)
            chunk = NS - pos;
        while (chunk) {
            size_t take = chunk < FR - fill ? chunk : FR - fill;
            memcpy(acc + fill, x + pos, take * sizeof(*acc));
            fill += take;
            pos += take;
            chunk -= take;
            if (fill == FR) {
                push(v, acc, &o[n++]);
                memset(acc, 0x5A, sizeof(acc));
                push(other, acc, &ignored);
                fill = 0;
            }
        }
    }
    CHECK(n == NF);
}

static void causal_streaming_parity(void)
{
    static int16_t x[NS], y[NS];
    static out_t ref[NF], got[NF];
    static const size_t chunks[] = {1, 7, FR, 512, 0};
    static const size_t cuts[] = {0, 1, 57, 199, 300};
    code_vad *a = code_vad_create(), *other = code_vad_create();
    void *mem = malloc(code_vad_state_size()); /* exact size: ASan guards it */
    code_vad *b;
    size_t i, k, on = 0;

    CHECK(a && other && mem);
    memset(mem, 0xA5, code_vad_state_size()); /* expose unreset state */
    b = code_vad_init(mem, code_vad_state_size());
    CHECK(b);

    make_stream(x);
    run(a, x, ref);
    for (i = 0; i < NF; i++)
        on += (size_t)ref[i].speech;
    CHECK(on > 0 && on < NF); /* otherwise the comparisons prove little */

    run(b, x, got);
    CHECK(!memcmp(ref, got, sizeof(ref)));

    for (k = 0; k < sizeof(chunks) / sizeof(*chunks); k++) {
        code_vad_reset(b); /* b is dirty: this also checks reset */
        run_chunked(b, other, x, chunks[k], got);
        CHECK(!memcmp(ref, got, sizeof(ref)));
    }

    /* Changing anything after frame t must not change outputs up to t. */
    for (k = 0; k < sizeof(cuts) / sizeof(*cuts); k++) {
        size_t t = cuts[k];
        uint32_t s = 4;
        memcpy(y, x, sizeof(y));
        for (i = (t + 1) * FR; i < NS; i++)
            y[i] = noise(&s, 32768);
        code_vad_reset(b);
        run(b, y, got);
        CHECK(!memcmp(ref, got, (t + 1) * sizeof(*ref)));
        CHECK(memcmp(ref, got, sizeof(ref))); /* the change was visible */
    }

    free(mem);
    code_vad_destroy(other);
    code_vad_destroy(a);
}

static void finite_outputs(void)
{
    static int16_t x[NS];
    code_vad *v = code_vad_create();
    int kind, pass;
    size_t i;
    out_t o;

    CHECK(v);
    /* pass 0: fresh state per input; pass 1: all inputs back to back */
    for (pass = 0; pass < 2; pass++) {
        code_vad_reset(v);
        for (kind = 0; kind < NKINDS; kind++) {
            if (pass == 0)
                code_vad_reset(v);
            edge(kind, x, NS);
            for (i = 0; i < NF; i++) {
                push(v, x + i * FR, &o);
                CHECK(isfinite(o.prob) && o.prob >= 0.0f && o.prob <= 1.0f);
                CHECK(o.speech == 0 || o.speech == 1);
            }
        }
    }
    code_vad_destroy(v);
}

int main(void)
{
    causal_streaming_parity();
    puts("PASS 1 causal streaming parity");
    finite_outputs();
    puts("PASS 2 finite outputs on edge inputs");
    puts("PASS 4 ASan+UBSan clean");
    return 0;
}

#else /* CV_ALLOC_CHECK: interpose the glibc allocator for the whole process */

/* Scope of invariant 3. Counted: malloc, calloc, realloc, memalign,
 * aligned_alloc and posix_memalign, from any code in this process.
 * NOT counted: valloc, pvalloc, reallocarray, direct mmap/sbrk, stack
 * allocation, and anything on a libc other than glibc. Only the code paths the
 * edge inputs below reach are exercised. Passing therefore means "no call to
 * those six on these inputs", not a proof that nothing can allocate. */
void *__libc_malloc(size_t);
void *__libc_calloc(size_t, size_t);
void *__libc_realloc(void *, size_t);
void *__libc_memalign(size_t, size_t);

static volatile unsigned long allocs;

void *malloc(size_t n) { allocs++; return __libc_malloc(n); }
void *calloc(size_t n, size_t m) { allocs++; return __libc_calloc(n, m); }
void *realloc(void *p, size_t n) { allocs++; return __libc_realloc(p, n); }
void *memalign(size_t a, size_t n) { allocs++; return __libc_memalign(a, n); }
void *aligned_alloc(size_t a, size_t n) { allocs++; return __libc_memalign(a, n); }
int posix_memalign(void **p, size_t a, size_t n)
{
    allocs++;
    *p = __libc_memalign(a, n);
    return *p ? 0 : 12; /* ENOMEM */
}

int main(void)
{
    static int16_t x[NS];
    void *volatile p;
    unsigned long before;
    code_vad *v;
    int kind;
    size_t i;
    out_t o;

    /* positive control: the counter sees us and the library */
    before = allocs;
    p = malloc(8);
    p = realloc(p, 64);
    free(p);
    p = calloc(2, 8);
    free(p);
    CHECK(allocs - before == 3);
    before = allocs;
    v = code_vad_create();
    CHECK(v && allocs - before == 1);

    for (kind = 0; kind < NKINDS; kind++) {
        edge(kind, x, NS);
        before = allocs;
        for (i = 0; i < NF; i++)
            push(v, x + i * FR, &o);
        CHECK(allocs == before);
    }
    code_vad_destroy(v);
    puts("PASS 3 zero heap allocations in code_vad_push_frame");
    return 0;
}
#endif
