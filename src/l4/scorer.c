#include "l4/scorer.h"

/* Log-odds per unit of each cue. Positive argues for speech. All tunable:
 * chosen with the dev split in Phase 1, W_SPREAD in Phase 2. */
#define W_EVIDENCE 0.9f
#define W_GLIDE 11.0f
#define W_VARIATION 14.0f
#define W_FLUX 0.8f
#define W_PERSIST 6.0f
#define W_HELD 3.0f
#define W_SPREAD 1.0f
#define BIAS 9.0f

float cv_logit(const float cue[CV_CUES])
{
    return W_EVIDENCE * cue[CV_CUE_EVIDENCE] + W_GLIDE * cue[CV_CUE_GLIDE] +
           W_VARIATION * cue[CV_CUE_VARIATION] + W_FLUX * cue[CV_CUE_FLUX] -
           W_SPREAD * cue[CV_CUE_SPREAD] - W_PERSIST * cue[CV_CUE_PERSIST] -
           W_HELD * cue[CV_CUE_HELD] - BIAS;
}
