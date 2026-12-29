#include <math.h>

#include "l0/mathx.h"
#include "l4/scorer.h"

/* Log-odds per unit of each cue. Positive argues for speech. All tunable:
 * chosen with the dev split in Phase 1. */
#define W_EVIDENCE 0.9f   /* log likelihood ratio over the noise */
#define W_GLIDE 11.0f     /* recent pitch keeps moving */
#define W_VARIATION 14.0f /* recent voicing comes and goes */
#define W_FLUX 0.8f       /* recent spectrum keeps changing */
#define W_PERSIST 6.0f    /* recent spectral peaks stay put (music) */
#define W_HELD 3.0f       /* recent pitch stays put (music) */
#define W_SPREAD 1.0f     /* recent energy is spread over all bands; Phase 2 */
#define BIAS 9.0f
#define LOGIT_MIN (-4.0f)
#define LOGIT_MAX 6.0f

float cv_score(float llr, const cv_context *ctx)
{
    float spread = ctx->concentration < CV_CONC_KNEE
                       ? CV_CONC_KNEE - ctx->concentration
                       : 0.0f;
    float z = W_EVIDENCE * cv_evidence(llr) + W_GLIDE * ctx->glide +
              W_VARIATION * sqrtf(ctx->voicing_var > 0.0f ? ctx->voicing_var
                                                          : 0.0f) +
              W_FLUX * ctx->flux_db -
              W_SPREAD * spread - W_PERSIST * ctx->persistence -
              W_HELD * ctx->held - BIAS;

    z = z < LOGIT_MIN ? LOGIT_MIN : z;
    z = z > LOGIT_MAX ? LOGIT_MAX : z;
    return cv_logistic(z);
}
