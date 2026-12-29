#include <string.h>

#include "l0/mathx.h"
#include "l5/temporal.h"

/* Every constant here is tunable: chosen with the dev split in Phase 1. */
/* Envelope of the evidence: instant rise, hold, then exponential release. */
#define ENV_SLOPE 4.0f
#define ENV_MID 0.6f
#define ENV_HOLD 5        /* frames */
#define ENV_RELEASE 0.65f /* per frame */
#define ENV_FLOOR 0.03f   /* keeps the ranking of quiet frames */
/* One-pole smoothing of the probability. It lowers a lone click's peak but
 * does not keep the click out of the decision. */
#define ATTACK 0.7f
#define RELEASE 0.8f
/* Decision hysteresis. */
#define ON 0.2f
#define OFF 0.1f
#define HANG_FRAMES 3

void cv_temporal_reset(cv_temporal *t)
{
    memset(t, 0, sizeof(*t));
}

float cv_temporal_update(cv_temporal *t, float score, float llr, int *decision)
{
    float level = cv_logistic(ENV_SLOPE * (cv_evidence(llr) - ENV_MID));
    float p;

    if (level >= t->envelope) {
        t->envelope = level;
        t->quiet = 0;
    } else if (++t->quiet > ENV_HOLD) {
        t->quiet = ENV_HOLD; /* stays saturated */
        t->envelope *= ENV_RELEASE;
        if (t->envelope < level)
            t->envelope = level;
    }

    p = score * (ENV_FLOOR + (1.0f - ENV_FLOOR) * t->envelope);
    t->prob += (p > t->prob ? ATTACK : RELEASE) * (p - t->prob);

    if (t->prob >= ON || (t->active && t->prob >= OFF)) {
        t->active = 1;
        t->hang = HANG_FRAMES;
    } else if (t->hang > 0) {
        t->hang--;
    } else {
        t->active = 0;
    }
    *decision = t->active;
    return t->prob;
}
