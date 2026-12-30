#include <math.h>
#include <string.h>

#include "l0/mathx.h"
#include "l5/temporal.h"

/* Every constant here is tunable: chosen with the dev split and the probes. */
/* Neighbouring frames share most of their signal, so each counts for little;
 * the first ones of a new sound are news and count up to four times as much. */
#define FRAME_WORTH 0.06f
#define FRESH_BONUS 3.0f
#define FRESH_USED 0.15f  /* per sounding frame */
#define FRESH_BACK 0.02f  /* per quiet frame */
#define EVIDENCE_MAX 8.0f
#define DEAD 0.05f        /* with less evidence of any sound, no vote */
/* Chance per frame that talking starts, or stops. */
#define START 0.0035f
#define STOP 0.012f
/* Log-odds of talking before anything was heard: lower than after a quiet spell,
 * so that a stream which opens on a hum or a crowd is heard out first. */
#define COLD -2.0f
#define ATTACK 0.7f
#define RELEASE 0.95f
/* Decision hysteresis. */
#define ON 0.0570383f
#define OFF 0.0515457f

void cv_temporal_reset(cv_temporal *t)
{
    memset(t, 0, sizeof(*t));
    t->talking = COLD;
    t->fresh = 1.0f;
}

float cv_temporal_update(cv_temporal *t, float kind, float active,
                         float evidence, int *decision)
{
    float now = cv_logistic(active), odds = expf(t->talking), p;

    kind *= FRAME_WORTH * (1.0f + FRESH_BONUS * t->fresh);
    kind = kind > EVIDENCE_MAX ? EVIDENCE_MAX : kind;
    kind = kind < -EVIDENCE_MAX ? -EVIDENCE_MAX : kind;
    kind *= now * (evidence < DEAD ? evidence / DEAD : 1.0f);
    t->fresh = t->fresh * (1.0f - FRESH_USED * now) +
               FRESH_BACK * (1.0f - now) * (1.0f - t->fresh);
    t->talking = kind + logf(((1.0f - STOP) * odds + START) /
                             (STOP * odds + 1.0f - START));

    p = cv_logistic(t->talking) * now;
    t->prob += (p > t->prob ? ATTACK : RELEASE) * (p - t->prob);
    t->active = t->prob >= (t->active ? OFF : ON);
    *decision = t->active;
    return t->prob;
}
