/* Stream a 16 kHz mono PCM16 WAV file through code-vad, 10 ms at a time.
 *
 *   make lib
 *   cc -std=c99 -Wall -Wextra -Werror -O2 -Iinclude -Isrc \
 *      examples/stream_wav.c build/libcode_vad.a -lm -o stream_wav
 *   ./stream_wav speech.wav        speech segments, start/end in seconds
 *   ./stream_wav -f speech.wav     one "time prob decision" line per frame
 *
 * The detector lives in a static buffer: code_vad_init uses no heap. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "code_vad.h"

/* Generous upper bound on code_vad_state_size(); checked at run time. */
#define STATE_BYTES 32768

/* Aligned as for malloc (C99 has no max_align_t). */
static union {
    long double ld;
    long long ll;
    void *p;
    unsigned char bytes[STATE_BYTES];
} state;

static uint32_t le32(const unsigned char *b)
{
    return (uint32_t)b[0] | (uint32_t)b[1] << 8 | (uint32_t)b[2] << 16 |
           (uint32_t)b[3] << 24;
}

static unsigned le16(const unsigned char *b)
{
    return (unsigned)b[0] | (unsigned)b[1] << 8;
}

/* Walk the RIFF chunks; leave f at the start of the samples. Returns the size
 * of the data chunk in bytes, or -1 if this is not 16 kHz mono PCM16. */
static long open_data(FILE *f)
{
    unsigned char h[16];
    int fmt_ok = 0;

    if (fread(h, 1, 12, f) != 12 || memcmp(h, "RIFF", 4) || memcmp(h + 8, "WAVE", 4))
        return -1;
    while (fread(h, 1, 8, f) == 8) {
        uint32_t size = le32(h + 4);
        if (!memcmp(h, "data", 4))
            return fmt_ok ? (long)size : -1;
        if (!memcmp(h, "fmt ", 4) && size >= 16) {
            if (fread(h, 1, 16, f) != 16)
                return -1;
            fmt_ok = le16(h) == 1 && le16(h + 2) == 1 &&
                     le32(h + 4) == CODE_VAD_SAMPLE_RATE && le16(h + 14) == 16;
            if (!fmt_ok)
                return -1;
            size -= 16;
        }
        /* Skip the rest of the chunk and its pad byte. */
        if (fseek(f, (long)size + (long)(size & 1u), SEEK_CUR) != 0)
            return -1;
    }
    return -1;
}

int main(int argc, char **argv)
{
    unsigned char raw[2 * CODE_VAD_FRAME_SAMPLES];
    int16_t frame[CODE_VAD_FRAME_SAMPLES];
    int per_frame = argc == 3 && !strcmp(argv[1], "-f");
    const char *path = argv[argc - 1];
    long data_bytes, n = 0, start = 0;
    int i, speech, was_speech = 0;
    code_vad *vad;
    FILE *f;

    if (argc != 2 && !per_frame) {
        fprintf(stderr, "usage: %s [-f] file.wav  (16 kHz mono PCM16)\n", argv[0]);
        return 2;
    }
    if (code_vad_state_size() > sizeof(state)) {
        fprintf(stderr, "STATE_BYTES too small: need %lu\n",
                (unsigned long)code_vad_state_size());
        return 1;
    }
    vad = code_vad_init(&state, sizeof(state));
    if (!vad)
        return 1;

    f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 1;
    }
    data_bytes = open_data(f);
    if (data_bytes < 0) {
        fprintf(stderr, "%s: need a 16 kHz mono 16-bit PCM WAV\n", path);
        fclose(f);
        return 1;
    }

    /* A trailing partial frame is dropped. */
    while (data_bytes >= (long)sizeof(raw) && fread(raw, 1, sizeof(raw), f) == sizeof(raw)) {
        float prob;
        data_bytes -= (long)sizeof(raw);
        for (i = 0; i < CODE_VAD_FRAME_SAMPLES; i++) { /* little-endian, any host */
            long u = (long)le16(raw + 2 * i);
            frame[i] = (int16_t)(u >= 32768 ? u - 65536 : u);
        }
        prob = code_vad_push_frame(vad, frame, &speech);
        if (per_frame)
            printf("%.2f %.4f %d\n", n * 0.01, prob, speech);
        else if (speech && !was_speech)
            start = n;
        else if (!speech && was_speech)
            printf("%.2f %.2f\n", start * 0.01, n * 0.01);
        was_speech = speech;
        n++;
    }
    if (!per_frame && was_speech) /* speech still open at end of file */
        printf("%.2f %.2f\n", start * 0.01, n * 0.01);
    fclose(f);
    return 0;
}
