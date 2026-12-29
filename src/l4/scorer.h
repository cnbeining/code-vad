/* Pure frame scorer: how speech-like is the sound, and how far does this
 * frame stand above the noise? A weighted sum of named cues through a logistic.
 * The weights are round values picked after sweeps and a random search on the
 * dev split. No state. */
#ifndef CV_L4_SCORER_H
#define CV_L4_SCORER_H

#include "l3/context.h"

float cv_score(float llr, const cv_context *ctx);

#endif
