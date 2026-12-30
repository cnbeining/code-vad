/* Regression tests for failures actually observed in Phase 1:
 *   A  a stream that starts inside speech was learned as noise
 *   B  quiet frames pulled the sound context below its neutral prior
 *   C  absolute floors, then int16 rounding residue in empty bins, made the
 *      result depend on the input level
 * The signals are synthetic and deterministic. Speech-like means a gliding,
 * slightly jittered pulse train through two moving formants, in 4 Hz
 * syllables: a constant-pitch tone is rejected by design. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "code_vad.h"
#include "l3/context.h"
#include "l3/texture.h"

#define FR CODE_VAD_FRAME_SAMPLES
#define SR CODE_VAD_SAMPLE_RATE
#define PI 3.14159265358979323846
#define SEC(s) ((int)((s) * 100)) /* seconds to frames */
#define MAXF SEC(32)

#define CHECK(c)                                                         \
    do {                                                                 \
        if (!(c)) {                                                      \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); \
            exit(1);                                                     \
        }                                                                \
    } while (0)

static float speech[MAXF * FR], noise[MAXF * FR];
static int16_t pcm[MAXF * FR];

typedef struct {
    float prob[MAXF];
    int dec[MAXF];
} trace;

/* Uniform in [-1, 1) (xorshift32). */
static double uniform(uint32_t *s)
{
    *s ^= *s << 13;
    *s ^= *s >> 17;
    *s ^= *s << 5;
    return *s / 2147483648.0 - 1.0;
}

static void unit_rms(float *x, size_t n)
{
    double sum = 0.0;
    size_t i;
    for (i = 0; i < n; i++)
        sum += (double)x[i] * x[i];
    for (i = 0; i < n; i++)
        x[i] = (float)(x[i] / sqrt(sum / (double)n));
}

static double resonate(double in, double hz, double y[2])
{
    double r = 0.97, out;
    out = in + 2.0 * r * cos(2.0 * PI * hz / SR) * y[0] - r * r * y[1];
    y[1] = y[0];
    y[0] = out;
    return out;
}

/* Both sources at unit RMS; the speech starts at the top of a syllable. */
static void make_sources(void)
{
    double phase = 0.0, f0 = 130.0, tilt = 0.0, pink = 0.0;
    double f1[2] = {0.0, 0.0}, f2[2] = {0.0, 0.0};
    uint32_t s = 7, q = 11;
    size_t i;

    for (i = 0; i < MAXF * FR; i++) {
        double t = (double)i / SR, pulse = 0.0, env, a, b;
        phase += f0 / SR;
        if (phase >= 1.0) {
            phase -= 1.0;
            pulse = 1.0;
            f0 = (130.0 + 30.0 * sin(2.0 * PI * 0.7 * t)) *
                 (1.0 + 0.017 * uniform(&s));
        }
        tilt = 0.9 * tilt + pulse;
        a = resonate(tilt, 550.0 + 200.0 * sin(2.0 * PI * 1.7 * t), f1);
        b = resonate(tilt, 1500.0 + 500.0 * sin(2.0 * PI * 1.1 * t), f2);
        env = 0.15 + 0.85 * cos(PI * 4.0 * t) * cos(PI * 4.0 * t);
        speech[i] = (float)((a + 0.5 * b) * env);
        pink = 0.9 * pink + uniform(&q);
        noise[i] = (float)pink;
    }
    unit_rms(speech, MAXF * FR);
    unit_rms(noise, MAXF * FR);
}

/* int16 audio: speech from frame `from` to `to` (starting at its own t = 0)
 * over noise, both given as RMS in int16 units; 0 noise is digital silence.
 * The noise is anchored to `from` too, so the samples from the speech onset on
 * do not change with the length of the lead-in. */
static void mix(int frames, int from, int to, double speech_rms,
                double noise_rms)
{
    size_t i;
    for (i = 0; i < (size_t)frames * FR; i++) {
        size_t n = (i + (size_t)(MAXF - from) * FR) % ((size_t)MAXF * FR);
        double v = noise_rms * noise[n];
        if (i >= (size_t)from * FR && i < (size_t)to * FR)
            v += speech_rms * speech[i - (size_t)from * FR];
        v = v > 32767.0 ? 32767.0 : v < -32768.0 ? -32768.0 : v;
        pcm[i] = (int16_t)lrint(v);
    }
}

static void run(int frames, trace *t)
{
    code_vad *v = code_vad_create();
    int k;
    CHECK(v);
    for (k = 0; k < frames; k++) {
        t->prob[k] = code_vad_push_frame(v, pcm + (size_t)k * FR, &t->dec[k]);
        CHECK(isfinite(t->prob[k]) && t->prob[k] >= 0.0f && t->prob[k] <= 1.0f);
    }
    code_vad_destroy(v);
}

static double share(const trace *t, int from, int to)
{
    int k, n = 0;
    for (k = from; k < to; k++)
        n += t->dec[k];
    return (double)n / (to - from);
}

/* Frames from `from`, the speech onset, until the first decision; `frames` if
 * none. The decision must be off just before the onset: a detector that was
 * already on would otherwise read as no delay at all. */
static int delay(const trace *t, int from, int frames)
{
    int k;
    CHECK(from == 0 || !t->dec[from - 1]);
    for (k = from; k < frames; k++)
        if (t->dec[k])
            return k - from;
    return frames;
}

/* int16 RMS of a level in dB re full scale. */
static double rms(double dbfs)
{
    return 32768.0 * pow(10.0, dbfs / 20.0);
}

/* A: the first second of speech must be found whether the stream starts in it
 * or two seconds before it. Clean (about -84 dBFS hiss) and at 10 dB SNR. */
static void mid_speech_start(void)
{
    static const double noise_db[] = {-84.0, -36.0};
    static trace at_start, after;
    int k;

    for (k = 0; k < 2; k++) {
        mix(SEC(3), 0, SEC(3), rms(-26.0), rms(noise_db[k]));
        run(SEC(3), &at_start);
        mix(SEC(5), SEC(2), SEC(5), rms(-26.0), rms(noise_db[k]));
        run(SEC(5), &after);
        printf("  A noise %.0f dBFS: decided share of first 1 s %.2f at t=0, "
               "%.2f after 2 s; first decision after %d and %d frames\n",
               noise_db[k], share(&at_start, 0, SEC(1)),
               share(&after, SEC(2), SEC(3)), delay(&at_start, 0, SEC(3)),
               delay(&after, SEC(2), SEC(5)));
        CHECK(delay(&at_start, 0, SEC(3)) <= 10);
        CHECK(share(&at_start, 0, SEC(1)) >= 0.8);
        CHECK(share(&after, SEC(2), SEC(3)) >= 0.8);
    }
}

/* B, at the source: sustained quiet leaves a fresh context untouched and
 * brings a used one back to the fresh values. */
static void quiet_context_unit(void)
{
    cv_context fresh, c;
    cv_pitch silent = {0}, voiced = {.voicing = 0.9f, .glide = 1};
    cv_spectral still = {0.0f, 0.0f}, moving = {5.0f, 3.0f};
    cv_texture fresh_t, t;
    cv_shape none = {.speed = 0.0f}, some = {.cep = {9.0f}, .centroid = 7.0f, .speed = 3.0f};
    int i, k;

    cv_context_reset(&fresh);
    cv_context_reset(&c);
    cv_texture_reset(&fresh_t);
    cv_texture_reset(&t);
    for (k = 0; k < SEC(20); k++) {
        cv_context_update(&c, k % 2 ? -0.5f : 0.0f, &silent, &still);
        cv_texture_update(&t, k % 2 ? -0.5f : 0.0f, &silent, &none, &still);
    }
    CHECK(!memcmp(&c, &fresh, sizeof(c)));
    CHECK(!memcmp(&t, &fresh_t, sizeof(t)));

    for (k = 0; k < SEC(3); k++) {
        cv_context_update(&c, 10.0f, &voiced, &moving);
        cv_texture_update(&t, 10.0f, &voiced, &some, &moving);
    }
    CHECK(c.glide > 0.9f && t.fast[0] > 8.5f); /* they did move away */
    for (k = 0; k < SEC(40); k++) {
        cv_context_update(&c, 0.0f, &silent, &still);
        cv_texture_update(&t, 0.0f, &silent, &none, &still);
    }
    CHECK(fabsf(c.glide - fresh.glide) < 1e-3f);
    CHECK(fabsf(c.concentration - fresh.concentration) < 1e-3f);
    for (i = 0; i < CV_TX_SIGNALS; i++)
        CHECK(fabsf(t.mean[i] - fresh_t.mean[i]) < 1e-2f);
}

/* B, through the ABI: the first utterance must not be found later, or less,
 * after 30 s of quiet than after 0.5 s. Digital zeros, then speech 10 dB above
 * a steady background. Over a background, a few percent of the share is the
 * noise tracker settling in its first second or two (its startup estimate reads
 * about 1 dB low), so only digital silence is held to 0.02. */
static void quiet_duration(void)
{
    static const double speech_db[] = {-26.0, -26.0, -40.0};
    static const double floor_db[] = {-999.0, -36.0, -50.0};
    static const double slack[] = {0.02, 0.06, 0.06};
    static trace brief, waited;
    int k;

    for (k = 0; k < 3; k++) {
        double floor = floor_db[k] < -900.0 ? 0.0 : rms(floor_db[k]);
        int first, late;
        mix(SEC(2.5), SEC(0.5), SEC(2.5), rms(speech_db[k]), floor);
        run(SEC(2.5), &brief);
        mix(SEC(32), SEC(30), SEC(32), rms(speech_db[k]), floor);
        run(SEC(32), &waited);
        first = delay(&brief, SEC(0.5), SEC(2.5));
        late = delay(&waited, SEC(30), SEC(32));
        printf("  B speech %.0f dBFS, floor %.0f: after 0.5 s / 30 s of quiet, "
               "first decision after %d / %d frames, decided share %.2f / %.2f\n",
               speech_db[k], floor_db[k], first, late,
               share(&brief, SEC(0.5), SEC(2.5)),
               share(&waited, SEC(30), SEC(32)));
        CHECK(late <= first + 1);
        CHECK(share(&waited, SEC(30), SEC(32)) >=
              share(&brief, SEC(0.5), SEC(2.5)) - slack[k]);
        CHECK(share(&brief, SEC(0.5), SEC(2.5)) >= 0.8);
    }
}

/* C: speech at -32 dBFS over noise 10 dB below, then the same 20 and 40 dB
 * quieter. Decisions and the release after speech must hold. */
static void level_invariance(void)
{
    static const double gain_db[] = {0.0, -20.0, -40.0};
    static trace t[3];
    int k, i, release[3];

    for (k = 0; k < 3; k++) {
        int same = 0;
        mix(SEC(10), SEC(2), SEC(5), rms(-32.0 + gain_db[k]),
            rms(-42.0 + gain_db[k]));
        run(SEC(10), &t[k]);
        for (release[k] = 0; SEC(5) + release[k] < SEC(10); release[k]++)
            if (!t[k].dec[SEC(5) + release[k]])
                break;
        for (i = 0; i < SEC(10); i++)
            same += t[k].dec[i] == t[0].dec[i];
        printf("  C %+.0f dB: decided share in speech %.2f, in noise after %.2f,"
               " release %d frames, agreement with 0 dB %.3f\n",
               gain_db[k], share(&t[k], SEC(2), SEC(5)),
               share(&t[k], SEC(6), SEC(10)), release[k],
               (double)same / SEC(10));
        CHECK(share(&t[k], SEC(2), SEC(5)) >= 0.8);
        CHECK(share(&t[k], SEC(6), SEC(10)) <= 0.05);
        CHECK(release[k] <= release[0] + 10);
        CHECK((double)same / SEC(10) >= 0.97);
    }
}

/* A clean modulated harmonic tone, 3 s at `dbfs` RMS, into pcm. */
static void tone(double f0, double glide, int harmonics, int rolloff,
                 double am_hz, double depth, double dbfs)
{
    static double x[SEC(3) * FR];
    double phase = 0.0, sum = 0.0;
    size_t i, n = (size_t)SEC(3) * FR;
    int h;

    for (i = 0; i < n; i++) {
        double t = (double)i / SR, v = 0.0;
        phase += 2.0 * PI * f0 * (1.0 + glide * sin(2.0 * PI * 0.7 * t)) / SR;
        for (h = 1; h <= harmonics; h++)
            v += sin(h * phase) / (rolloff ? h : 1);
        x[i] = v * (1.0 - depth * (0.5 + 0.5 * cos(2.0 * PI * am_hz * t + PI)));
        sum += x[i] * x[i];
    }
    for (i = 0; i < n; i++)
        pcm[i] = (int16_t)lrint(x[i] / sqrt(sum / (double)n) * rms(dbfs));
}

/* C on clean signals, where most bins hold nothing but rounding residue: the
 * same decisions at -23.27 and -43.27 dBFS. Harmonic tones (the failing cases
 * from the audit, mostly rejected as tones) and speech with no background,
 * which must also be found. */
static void level_invariance_clean(void)
{
    static const double tones[][6] = {
        {150, 0.05, 5, 1, 5, 0.8},
        {150, 0.0, 5, 1, 4, 1.0},
        {100, 0.1, 5, 0, 5, 0.8},
    };
    static trace hi, lo;
    int k, i;

    for (k = 0; k < 4; k++) {
        int n = k < 3 ? SEC(3) : SEC(5), same = 0;
        if (k < 3)
            tone(tones[k][0], tones[k][1], (int)tones[k][2], (int)tones[k][3],
                 tones[k][4], tones[k][5], -23.27);
        else
            mix(n, SEC(2), n, rms(-23.27), 0.0);
        run(n, &hi);
        if (k < 3)
            tone(tones[k][0], tones[k][1], (int)tones[k][2], (int)tones[k][3],
                 tones[k][4], tones[k][5], -43.27);
        else
            mix(n, SEC(2), n, rms(-43.27), 0.0);
        run(n, &lo);
        for (i = 0; i < n; i++)
            same += hi.dec[i] == lo.dec[i];
        printf("  C clean %s %d: decided share %.3f at -23 dBFS, %.3f at -43, "
               "agreement %.3f\n", k < 3 ? "tone" : "speech", k < 3 ? k + 1 : 1,
               share(&hi, 0, n), share(&lo, 0, n), (double)same / n);
        CHECK((double)same / n >= 0.98);
        CHECK(fabs(share(&hi, 0, n) - share(&lo, 0, n)) <= 0.02);
        if (k == 3)
            CHECK(share(&lo, SEC(2), n) >= 0.8);
    }
}

int main(void)
{
    make_sources();
    mid_speech_start();
    puts("PASS A speech at stream start is detected");
    quiet_context_unit();
    quiet_duration();
    puts("PASS B quiet leaves the context at its neutral prior");
    level_invariance();
    level_invariance_clean();
    puts("PASS C detection holds from 0 to -40 dB input level");
    return 0;
}
