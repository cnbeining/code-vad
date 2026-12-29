#include <math.h>
#include <string.h>

#include "l0/mathx.h"
#include "l3/noise_floor.h"

#define WARMUP 2           /* frames while the analysis window is mostly empty */
#define BOOTSTRAP 20       /* frames averaged into the first noise estimate */
#define NOISE_MIN 3e-9f    /* about -85 dBFS per band */
#define SMOOTHING 0.5f     /* of band power, before the minimum search */
#define NOISE_KEEP 0.98f   /* noise recursion when speech is absent */
#define MIN_BIAS 1.5f      /* mean / minimum of the smoothed noise power */
#define DD_KEEP 0.92f      /* decision-directed weight on the last frame */
#define XI_MIN 0.03f
#define GAMMA_MAX 1000.0f
#define LLR_MAX 20.0f
#define PRESENT_LLR 0.5f   /* a band this likely to hold speech stops adapting */

void cv_noise_floor_reset(cv_noise_floor *nf)
{
    memset(nf, 0, sizeof(*nf));
}

/* Lowest smoothed power of band b over the last 1.28 s. */
static float window_minimum(const cv_noise_floor *nf, int b)
{
    float m = nf->current[b];
    int i;
    for (i = 0; i < nf->filled; i++)
        m = nf->minimum[i][b] < m ? nf->minimum[i][b] : m;
    return m;
}

/* One band: its log likelihood ratio, then the noise update. */
static float update_band(cv_noise_floor *nf, int b, float p, int k)
{
    float gamma, xi, gain, llr, keep, low;

    if (k == 0)
        nf->smooth[b] = nf->current[b] = nf->noise[b] = p;
    nf->smooth[b] = SMOOTHING * nf->smooth[b] + (1.0f - SMOOTHING) * p;
    if (nf->smooth[b] < nf->current[b])
        nf->current[b] = nf->smooth[b];
    if (k < BOOTSTRAP)
        nf->noise[b] += (p - nf->noise[b]) / (float)(k + 1);
    if (nf->noise[b] < NOISE_MIN)
        nf->noise[b] = NOISE_MIN;

    gamma = p / nf->noise[b];
    gamma = gamma > GAMMA_MAX ? GAMMA_MAX : gamma;
    xi = DD_KEEP * nf->clean[b] +
         (1.0f - DD_KEEP) * (gamma > 1.0f ? gamma - 1.0f : 0.0f);
    xi = xi < XI_MIN ? XI_MIN : xi;
    gain = xi / (1.0f + xi);
    llr = gamma * gain - logf(1.0f + xi);
    llr = llr > LLR_MAX ? LLR_MAX : llr;
    nf->clean[b] = gamma * gain * gain;

    if (k >= BOOTSTRAP) {
        /* Adapt where speech is improbable. */
        keep = NOISE_KEEP + (1.0f - NOISE_KEEP) *
                                cv_logistic(2.0f * (llr - PRESENT_LLR));
        nf->noise[b] = keep * nf->noise[b] + (1.0f - keep) * p;
        /* The floor cannot sit below what the last 1.28 s never went under:
         * that means the noise itself rose. */
        if (nf->filled == CV_MIN_SUBWINDOWS) {
            low = window_minimum(nf, b) * MIN_BIAS;
            if (nf->noise[b] < low)
                nf->noise[b] = low;
        }
    }
    return llr;
}

float cv_noise_floor_update(cv_noise_floor *nf, const float band[CV_BANDS])
{
    float sum = 0.0f;
    int b, k = nf->frames - WARMUP;

    if (nf->frames < WARMUP + BOOTSTRAP)
        nf->frames++;
    if (k < 0)
        return 0.0f;

    for (b = 0; b < CV_BANDS; b++) {
        float llr = update_band(nf, b, band[b], k);
        if (b >= CV_LLR_BAND_LO && b < CV_LLR_BAND_HI)
            sum += llr;
    }

    if (++nf->phase == CV_MIN_SUBFRAMES) {
        nf->phase = 0;
        memcpy(nf->minimum[nf->slot], nf->current, sizeof(nf->current));
        memcpy(nf->current, nf->smooth, sizeof(nf->current));
        nf->slot = (nf->slot + 1) % CV_MIN_SUBWINDOWS;
        if (nf->filled < CV_MIN_SUBWINDOWS)
            nf->filled++;
    }
    return sum / (CV_LLR_BAND_HI - CV_LLR_BAND_LO);
}
