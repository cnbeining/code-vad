#include <math.h>
#include <string.h>

#include "l0/mathx.h"
#include "l2/spectral.h"

void cv_spectral_reset(cv_spectral_state *s)
{
    memset(s, 0, sizeof(*s));
}

/* How far the band powers are from even: 0 if all equal, large when a few
 * formants hold the energy. The input level cancels. */
static float concentration(const float band[CV_BANDS])
{
    float sum = 0.0f, logs = 0.0f;
    int i;

    for (i = CV_CONC_LO; i < CV_CONC_HI; i++) {
        sum += band[i] + 1e-20f;
        logs += logf(band[i] + 1e-20f);
    }
    return logf(sum / (CV_CONC_HI - CV_CONC_LO)) -
           logs / (CV_CONC_HI - CV_CONC_LO);
}

void cv_spectral_run(cv_spectral_state *s, const float power[CV_BINS],
                     const float band[CV_BANDS], cv_spectral *out)
{
    float flux = 0.0f;
    int i;

    for (i = 0; i < CV_SP_N; i++) {
        float db = cv_power_db(power[CV_SP_LO + i]);
        flux += s->seen && db > s->db[i] ? db - s->db[i] : 0.0f;
        s->db[i] = db;
    }
    s->seen = 1;
    out->flux_db = flux / CV_SP_N;
    out->concentration = concentration(band);
}
