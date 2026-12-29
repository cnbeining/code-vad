#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "l2/pitch.h"

/* CV_LAG_* and these are tunable. The 1e-20 below only guards 0/0: it must stay
 * far under any real bin power so that whitening does not depend on level. */
#define BIN_LO 2            /* 62.5 Hz */
#define BIN_HI CV_BIN(3000) /* exclusive */
#define ENV_HALF 8          /* envelope half width, +-250 Hz */
#define GLIDE_MAX 0.08f     /* largest relative lag step that is one voice */
#define GLIDE_VOICING 0.35f
#define HELD_VOICING 0.5f
/* Fixed design constants, not swept on dev. */
#define HOLD_MAX 30       /* frames */
#define HOLD_DRIFT 0.02f  /* a third of a semitone from where the note began */

void cv_pitch_reset(cv_pitch_state *s)
{
    memset(s, 0, sizeof(*s));
}

/* Each bin against the mean of its neighbourhood, mirrored to 512 points. */
static void whiten(const float power[CV_BINS], float sym[CV_WIN])
{
    int i, k;

    for (i = 0; i < CV_WIN; i++)
        sym[i] = 0.0f;
    for (k = BIN_LO; k < BIN_HI; k++) {
        float env = 0.0f;
        int lo = k > ENV_HALF ? k - ENV_HALF : 0, hi = k + ENV_HALF;
        for (i = lo; i <= hi; i++)
            env += power[i];
        sym[k] = sym[CV_WIN - k] =
            power[k] / (env / (float)(hi - lo + 1) + 1e-20f);
    }
}

static int median3(const int v[3])
{
    int lo = v[0] < v[1] ? v[0] : v[1], hi = v[0] < v[1] ? v[1] : v[0];
    return v[2] < lo ? lo : v[2] > hi ? hi : v[2];
}

static void follow(cv_pitch_state *s, int lag, cv_pitch *out)
{
    float step = (float)abs(lag - median3(s->lags)) / (float)lag;
    int i, same = 0;

    out->drift = out->voicing * (step < GLIDE_MAX ? step : GLIDE_MAX);
    s->lags[s->lag_at] = lag;
    s->lag_at = (s->lag_at + 1) % 3;

    s->turns[s->turn_at] = (signed char)((lag > s->prev_lag) - (lag < s->prev_lag));
    s->turn_at = (s->turn_at + 1) % (2 * CV_TURN_LAG);
    for (i = 0; i < CV_TURN_LAG; i++)
        same += s->turns[i] * s->turns[i + CV_TURN_LAG];
    out->vibrato = -(float)same / CV_TURN_LAG;

    if (out->voicing <= HELD_VOICING) {
        s->run = 0;
    } else if (s->run &&
               (float)abs(lag - s->anchor) <= 1.0f + HOLD_DRIFT * (float)lag) {
        s->run += s->run < HOLD_MAX;
    } else {
        s->anchor = lag;
        s->run = 1;
    }
    out->hold = logf(1.0f + (float)s->run);
}

void cv_pitch_run(cv_pitch_state *s, const cv_fft *fft,
                  const float power[CV_BINS], cv_pitch *out)
{
    float sym[CV_WIN], r[CV_BINS], im[CV_BINS];
    float best = 0.0f;
    int i, step, lag = CV_LAG_MIN;

    whiten(power, sym);
    /* The DFT of a real even spectrum is its (circular) autocorrelation. */
    cv_fft_real(fft, sym, r, im);

    for (i = CV_LAG_MIN; i <= CV_LAG_MAX; i++) {
        /* Undo the taper of the Hann window's own autocorrelation. */
        float c = r[i] / (2.0f / 3.0f + fft->cos_t[i] / 3.0f);
        if (c > best && r[i] >= r[i - 1] && r[i] >= r[i + 1]) {
            best = c;
            lag = i;
        }
    }
    best = r[0] > 0.0f ? best / r[0] : 0.0f;
    out->voicing = best > 1.0f ? 1.0f : best;

    step = abs(lag - s->prev_lag);
    out->glide = step >= 1 && (float)step <= GLIDE_MAX * (float)lag &&
                 out->voicing > GLIDE_VOICING;
    out->held = step <= 1 && out->voicing > HELD_VOICING;
    follow(s, lag, out);
    s->prev_lag = lag;
}
