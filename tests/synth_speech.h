/* Speech-like test signal, deterministic: syllables at the pace of talking (4 to
 * 5 a second), each a stop, fricative, nasal or glide and then a vowel whose
 * formants move, on a pitch that falls through each phrase, with breath noise,
 * jitter and shimmer. Matched to clean read speech: 19 of 20 bands of its
 * long-term spectrum lie within the 5th to 95th percentile over talkers, and its
 * rates of spectral change within the 2nd to 98th over frames. (The spectrum was
 * matched after a first version, 10 to 17 dB short from 600 to 2300 Hz, had failed
 * regression A at 10 dB SNR.)
 *
 * It stands in for the voice these tests had up to e26a948: a jittered pulse
 * train through two slowly drifting formants, without consonants. That voice is
 * not an invalid one. On the clips of regressions A to C Silero v5 gives it a
 * median probability of 0.98 to 0.99, Silero v6 0.82 to 0.99 and TEN VAD 0.54 to
 * 0.76 (real clean voices: 1.00, 1.00, 0.94; white noise: 0.00, 0.00, 0.13). This
 * detector decides only 4 to 15 % of it when it is clean, and 97 to 99 % at 10 dB
 * SNR: a known gap in recall. Its spectrum changes about four times slower than
 * that of read speech, and the cues that measure this account for most of the
 * gap. eval/m2/stimulus.py makes these measurements. */
#ifndef CV_TESTS_SYNTH_SPEECH_H
#define CV_TESTS_SYNTH_SPEECH_H

#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "code_vad.h"

#define SR CODE_VAD_SAMPLE_RATE
#define PI 3.14159265358979323846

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

static double resonate(double in, double hz, double r, double y[2])
{
    double out = in + 2.0 * r * cos(2.0 * PI * hz / SR) * y[0] - r * r * y[1];
    y[1] = y[0];
    y[0] = out;
    return out;
}

/* n samples at unit RMS, starting at the top of a vowel. */
static void synth_speech(float *speech, size_t n)
{
    static const double vowel[6][3] = { /* Peterson and Barney 1952, Hz */
        {730, 1090, 2440}, {390, 1990, 2550}, {490, 1350, 1690},  /* hot hid bird */
        {660, 1720, 2410}, {640, 1190, 2390}, {530, 1840, 2480}}; /* had hut head */
    static const double r[3] = {0.984, 0.980, 0.972}; /* 80 to 145 Hz wide */
    enum { STOP, FRICATIVE, NASAL, GLIDE };
    static const int onset[7] = {GLIDE, STOP, FRICATIVE, NASAL, STOP, FRICATIVE, STOP};
    double phase = 0.0, f0 = 130.0, tilt = 0.0, wobble = 1.0;
    double f[3] = {730, 1090, 2440}, y[3][2] = {{0.0}}, h[2] = {0.0, 0.0};
    double voice = 1.0, hiss = 0.0;
    uint32_t s = 7;
    size_t i, start = 0, length = SR / 5;
    int count = 0, kind = GLIDE, v = 0, j;

    for (i = 0; i < n; i++) {
        double t, pulse = 0.0, buzz, sum = 0.0, to_voice, to_hiss = 0.0, move;
        if (i - start >= length) { /* the next syllable, 190 to 260 ms */
            start = i;
            length = (size_t)(SR * (0.225 + 0.035 * uniform(&s)));
            kind = onset[++count % 7];
            v = (v + 1 + (int)(2.5 + 2.4 * uniform(&s))) % 6;
        }
        t = (double)(i - start) / SR;
        /* Consonant for the first 60 to 90 ms, but not at the very start. */
        to_voice = 1.0;
        if (count && kind == STOP && t < 0.075) {
            to_voice = 0.03;
            to_hiss = t > 0.055 ? 0.9 : 0.0; /* closure, then the burst */
        } else if (count && kind == FRICATIVE && t < 0.090) {
            to_voice = 0.0;
            to_hiss = 0.45;
        } else if (count && kind == NASAL && t < 0.060) {
            to_voice = 0.35;
        }
        voice += (to_voice - voice) / (0.004 * SR);
        hiss += (to_hiss - hiss) / (0.003 * SR);
        move = 1.0 / (0.022 * SR);
        for (j = 0; j < 3; j++) {
            double goal = kind == NASAL && count && t < 0.060 ? 250.0 + 1000.0 * j : vowel[v][j];
            f[j] += (goal - f[j]) * move;
        }

        phase += f0 / SR;
        if (phase >= 1.0) {
            double phrase = fmod((double)i / SR, 1.7) / 1.7;
            phase -= 1.0;
            pulse = 1.0 + 0.15 * uniform(&s); /* shimmer */
            wobble = 1.0 + 0.017 * uniform(&s);
            f0 = (150.0 - 45.0 * phrase +
                  14.0 * sin(2.0 * PI * 2.3 * (double)i / SR)) * wobble;
        }
        tilt = 0.6 * tilt + pulse;
        buzz = voice * (tilt + 0.1 * uniform(&s)); /* and breath */
        for (j = 0; j < 3; j++)
            sum += resonate(buzz, f[j], r[j], y[j]) * (j == 0 ? 1.0 : j == 1 ? 1.4 : 1.1);
        sum += 3.5 * resonate(hiss * uniform(&s), 4300.0, 0.80, h);
        speech[i] = (float)(sum * (0.75 + 0.25 * cos(2.0 * PI * (t / 0.225 - 0.45))));
    }
    unit_rms(speech, n);
}

#endif
