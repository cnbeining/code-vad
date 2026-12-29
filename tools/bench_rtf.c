/* Pure-C real-time factor of code_vad_push_frame, linked against the release
 * libcode_vad.a.
 *
 * Usage: bench_rtf [--seconds N] [--passes N] [--pcm16-stdin | PATH...]
 * PATH is a 16 kHz mono PCM16 WAV or a directory searched for *.wav.
 * --pcm16-stdin reads audio the caller has already verified, as records of a
 * uint32 LE sample count followed by that many PCM16LE samples, one per clip.
 * With no audio given, N seconds (default 60) of deterministic synthetic PCM16
 * are used. Audio is loaded first; only the frame loop is timed, state is reset
 * per clip, and c_rtf is the median pass over the audio duration. */
#define _POSIX_C_SOURCE 200809L

#include <dirent.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>

#include "code_vad.h"

#ifndef CV_CODE_RODATA_BYTES
#error "build with make bench-rtf, which passes CV_CODE_RODATA_BYTES"
#endif

#define FR CODE_VAD_FRAME_SAMPLES
#define MAX_CLIP_SAMPLES (1u << 28) /* over 4 hours */

typedef struct {
    int16_t *x;
    size_t frames;
} clip;

static clip *clips;
static size_t n_clips, cap_clips;

static void die(const char *what, const char *why)
{
    fprintf(stderr, "bench_rtf: %s: %s\n", what, why);
    exit(1);
}

static void *grow(void *p, size_t n)
{
    p = realloc(p, n ? n : 1);
    if (!p)
        die("memory", "out of memory");
    return p;
}

static void add_clip(int16_t *x, size_t samples)
{
    if (n_clips == cap_clips) {
        cap_clips = cap_clips ? 2 * cap_clips : 64;
        clips = grow(clips, cap_clips * sizeof(*clips));
    }
    clips[n_clips].x = x;
    clips[n_clips++].frames = samples / FR;
}

static uint32_t le32(const unsigned char *p)
{
    return p[0] | (uint32_t)p[1] << 8 | (uint32_t)p[2] << 16 | (uint32_t)p[3] << 24;
}

static unsigned le16(const unsigned char *p)
{
    return p[0] | (unsigned)p[1] << 8;
}

static int16_t *read_pcm16(FILE *f, size_t n, const char *what)
{
    unsigned char *raw = grow(NULL, 2 * n);
    int16_t *x = grow(NULL, n * sizeof(*x));
    size_t i;

    if (fread(raw, 1, 2 * n, f) != 2 * n)
        die(what, "truncated audio data");
    for (i = 0; i < n; i++)
        x[i] = (int16_t)le16(raw + 2 * i);
    free(raw);
    return x;
}

static void load_stdin(void)
{
    unsigned char h[4];
    size_t got;

    while ((got = fread(h, 1, 4, stdin)) == 4) {
        uint32_t n = le32(h);
        if (n > MAX_CLIP_SAMPLES)
            die("stdin", "clip too long");
        add_clip(read_pcm16(stdin, n, "stdin"), n);
    }
    if (got || ferror(stdin))
        die("stdin", "truncated record");
}

static void load_wav(const char *path)
{
    unsigned char h[16];
    int have_fmt = 0;
    FILE *f = fopen(path, "rb");

    if (!f)
        die(path, "cannot open");
    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4))
        die(path, "not a RIFF/WAVE file");
    while (fread(h, 1, 8, f) == 8) {
        uint32_t size = le32(h + 4);
        if (!memcmp(h, "data", 4)) {
            size_t n = size / 2;
            int16_t *x;
            if (!have_fmt)
                die(path, "data chunk before fmt chunk");
            if (n > MAX_CLIP_SAMPLES)
                die(path, "clip too long");
            x = read_pcm16(f, n, path);
            fclose(f);
            add_clip(x, n);
            return;
        }
        if (!memcmp(h, "fmt ", 4)) {
            unsigned format;
            if (size < 16 || fread(h, 1, 16, f) != 16)
                die(path, "bad fmt chunk");
            format = le16(h);
            if ((format != 1 && format != 0xFFFE) || le16(h + 2) != 1 ||
                le32(h + 4) != CODE_VAD_SAMPLE_RATE || le16(h + 14) != 16)
                die(path, "need 16 kHz mono PCM16");
            have_fmt = 1;
            size -= 16;
        }
        if (fseek(f, (long)(size + (size & 1)), SEEK_CUR)) /* chunks are even */
            die(path, "bad chunk size");
    }
    die(path, "no data chunk");
}

static int by_name(const void *a, const void *b)
{
    return strcmp(*(char *const *)a, *(char *const *)b);
}

static void load_path(const char *path);

/* Sorted, so the file order (and the work) does not depend on the filesystem. */
static void load_dir(const char *path)
{
    char **names = NULL;
    size_t n = 0, cap = 0, i;
    struct dirent *e;
    struct stat st;
    DIR *d = opendir(path);

    if (!d)
        die(path, "cannot open directory");
    while ((e = readdir(d)) != NULL) {
        size_t len;
        char *full;
        if (e->d_name[0] == '.')
            continue;
        len = strlen(path) + strlen(e->d_name) + 2;
        full = grow(NULL, len);
        snprintf(full, len, "%s/%s", path, e->d_name);
        if (n == cap) {
            cap = cap ? 2 * cap : 64;
            names = grow(names, cap * sizeof(*names));
        }
        names[n++] = full;
    }
    closedir(d);
    qsort(names, n, sizeof(*names), by_name);
    for (i = 0; i < n; i++) {
        size_t len = strlen(names[i]);
        int is_dir = !stat(names[i], &st) && S_ISDIR(st.st_mode);
        if (is_dir || (len > 4 && !strcmp(names[i] + len - 4, ".wav")))
            load_path(names[i]);
        free(names[i]);
    }
    free(names);
}

static void load_path(const char *path)
{
    struct stat st;
    if (stat(path, &st))
        die(path, "no such file or directory");
    if (S_ISDIR(st.st_mode))
        load_dir(path);
    else
        load_wav(path);
}

/* Noise floor with a 0.5 s loud square-ish burst every second (xorshift32). */
static void synthesize(size_t seconds)
{
    size_t i, n = seconds * CODE_VAD_SAMPLE_RATE;
    int16_t *x = grow(NULL, n * sizeof(*x));
    uint32_t s = 1;

    for (i = 0; i < n; i++) {
        int burst = (i / (CODE_VAD_SAMPLE_RATE / 2)) % 2;
        int v;
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        v = (int)(s % 61u) - 30;
        if (burst)
            v = v * 100 + ((i / 40) % 2 ? -8000 : 8000);
        x[i] = (int16_t)v;
    }
    add_clip(x, n);
}

static double now(void)
{
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        die("clock_gettime", "CLOCK_MONOTONIC unavailable");
    return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static volatile float sink;

static double one_pass(code_vad *v)
{
    double start = now();
    size_t c, i;
    float sum = 0.0f;
    int speech;

    for (c = 0; c < n_clips; c++) {
        code_vad_reset(v);
        for (i = 0; i < clips[c].frames; i++)
            sum += code_vad_push_frame(v, clips[c].x + i * FR, &speech) + (float)speech;
    }
    sink = sum;
    return now() - start;
}

static int by_value(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static size_t positive(const char *opt, const char *text)
{
    char *end;
    long n = text ? strtol(text, &end, 10) : 0;
    if (n <= 0 || n > 36000 || *end)
        die(opt, "needs a whole number from 1 to 36000");
    return (size_t)n;
}

int main(int argc, char **argv)
{
    size_t seconds = 60, passes = 21, frames = 0, p, c;
    double *wall, audio, median;
    int i, gave_paths = 0, from_stdin = 0;
    code_vad *v;

    for (i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--seconds")) {
            seconds = positive(argv[i], argv[i + 1]);
            i++;
        } else if (!strcmp(argv[i], "--passes")) {
            passes = positive(argv[i], argv[i + 1]);
            i++;
        } else if (!strcmp(argv[i], "--pcm16-stdin")) {
            from_stdin = 1;
        } else if (argv[i][0] == '-') {
            die(argv[i], "unknown option");
        } else {
            load_path(argv[i]);
            gave_paths = 1;
        }
    }
    if (from_stdin && gave_paths)
        die("--pcm16-stdin", "cannot be combined with paths");
    if (from_stdin)
        load_stdin();
    else if (!gave_paths)
        synthesize(seconds);
    for (c = 0; c < n_clips; c++)
        frames += clips[c].frames;
    if (!frames)
        die("input", "no whole 10 ms frame of audio");

    v = code_vad_create();
    if (!v)
        die("memory", "out of memory");
    wall = grow(NULL, passes * sizeof(*wall));
    one_pass(v); /* warm-up */
    for (p = 0; p < passes; p++)
        wall[p] = one_pass(v);
    qsort(wall, passes, sizeof(*wall), by_value);
    median = (wall[(passes - 1) / 2] + wall[passes / 2]) / 2;
    audio = (double)frames * FR / CODE_VAD_SAMPLE_RATE;

    printf("source=%s\n", from_stdin ? "stdin" : gave_paths ? "wav" : "synthetic");
    printf("files=%lu\n", (unsigned long)n_clips);
    printf("audio_seconds=%.2f\n", audio);
    printf("passes=%lu\n", (unsigned long)passes);
    printf("median_pass_seconds=%.9f\n", median);
    printf("ns_per_frame=%.1f\n", 1e9 * median / (double)frames);
    printf("c_rtf=%.9f\n", median / audio);
    printf("text_rodata_bytes=%d\n", CV_CODE_RODATA_BYTES);
    printf("text_rodata_kib=%.2f\n", CV_CODE_RODATA_BYTES / 1024.0);

    free(wall);
    code_vad_destroy(v);
    for (c = 0; c < n_clips; c++)
        free(clips[c].x);
    free(clips);
    return 0;
}
