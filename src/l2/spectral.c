#include <math.h>
#include <string.h>

#include "l0/mathx.h"
#include "l2/spectral.h"

/* Tunable. */
#define BLOCK 16     /* 500 Hz */
#define FLUX_LAG 1   /* frames */
#define KEEP_LAG 11  /* frames */

void cv_spectral_reset(cv_spectral_state *s)
{
    memset(s, 0, sizeof(*s));
}

/* Correlation of the two spectra's fine structure: each block's own mean is
 * removed, so level and envelope do not count. Whole blocks only: the last
 * quarter block of the range is left out. */
static float fine_correlation(const float a[CV_SP_N], const float b[CV_SP_N])
{
    float ab = 0.0f, aa = 0.0f, bb = 0.0f;
    int i, k;

    for (i = 0; i + BLOCK <= CV_SP_N; i += BLOCK) {
        float ma = 0.0f, mb = 0.0f;
        for (k = i; k < i + BLOCK; k++) {
            ma += a[k];
            mb += b[k];
        }
        ma /= BLOCK;
        mb /= BLOCK;
        for (k = i; k < i + BLOCK; k++) {
            ab += (a[k] - ma) * (b[k] - mb);
            aa += (a[k] - ma) * (a[k] - ma);
            bb += (b[k] - mb) * (b[k] - mb);
        }
    }
    return ab / sqrtf(aa * bb + 1e-12f);
}

/* The spectrum from `age` frames ago, 1 <= age <= CV_SP_PAST. */
static const float *past(const cv_spectral_state *s, int age)
{
    return s->db[(s->head + CV_SP_PAST - age) % CV_SP_PAST];
}

/* How far the band powers are from even: 0 if all equal, large when a few
 * formants hold the energy. The input level cancels. */
static float concentration(const float band[CV_BANDS],
                           const float logband[CV_BANDS])
{
    float sum = 0.0f, logs = 0.0f;
    int i;

    for (i = CV_CONC_LO; i < CV_CONC_HI; i++) {
        sum += band[i] + 1e-20f;
        logs += logband[i];
    }
    return logf(sum / (CV_CONC_HI - CV_CONC_LO)) -
           logs / (CV_CONC_HI - CV_CONC_LO);
}

void cv_spectral_run(cv_spectral_state *s, const float power[CV_BINS],
                     const float band[CV_BANDS],
                     const float logband[CV_BANDS], cv_spectral *out)
{
    float db[CV_SP_N];
    float flux = 0.0f;
    int i;

    for (i = 0; i < CV_SP_N; i++)
        db[i] = cv_power_db(power[CV_SP_LO + i]);

    if (s->seen >= FLUX_LAG) {
        const float *old = past(s, FLUX_LAG);
        for (i = 0; i < CV_SP_N; i++)
            flux += db[i] > old[i] ? db[i] - old[i] : 0.0f;
    }
    out->flux_db = flux / CV_SP_N;
    out->concentration = concentration(band, logband);
    out->persistence =
        s->seen >= KEEP_LAG ? fine_correlation(db, past(s, KEEP_LAG)) : 0.0f;

    memcpy(s->db[s->head], db, sizeof(db));
    s->head = (s->head + 1) % CV_SP_PAST;
    if (s->seen < CV_SP_PAST)
        s->seen++;
}
