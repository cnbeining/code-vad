#include <string.h>

#include "l0/mathx.h"
#include "l3/context.h"

/* The presence curve, rates and limit are tunable: chosen with the dev split in
 * Phase 1. The priors further down are not. */
/* Sound is "present" once the evidence passes about 0.5; none at all, none. */
#define PRESENCE_SLOPE 3.0f
#define PRESENCE_MID 0.5f
/* Per-frame rates at full presence. */
#define RISE 0.12f   /* glide going up: react fast to speech */
#define FALL 0.02f   /* glide going down: remember it across pauses */
#define VOICING 0.075f
#define FLUX 0.15f
#define PERSIST 0.06f
#define HELD 0.045f
#define RELAX 0.005f /* rate towards the prior at zero presence */
#define FLUX_MAX 5.0f

/* Neutral priors, a fixed design choice: about what these statistics read on
 * stationary noise (synthetic, rounded). Persistence and hold start at 0. A
 * frame scored on the priors alone stays far below the decision threshold. */
#define PRIOR_GLIDE 0.15f
#define PRIOR_VOICING 0.30f
#define PRIOR_VOICING_VAR 0.01f
#define PRIOR_FLUX 2.5f

/* The short averages: 200 ms, whose input in quiet is this neutral value, half
 * way between synthetic whispered syllables and synthetic steps, clicks and
 * chords. Not swept on dev. */
#define RECENT 0.05f
static const float neutral[CV_RECENTS] = {3.6f, 3.6f, 0.5f, 0.8f, 0.018f, 0.0f, 0.25f};

void cv_context_reset(cv_context *c)
{
    c->glide = PRIOR_GLIDE;
    c->voicing = PRIOR_VOICING;
    c->voicing_var = PRIOR_VOICING_VAR;
    c->flux_db = PRIOR_FLUX;
    c->persistence = 0.0f;
    c->held = 0.0f;
    c->concentration = CV_CONC_KNEE;
    memcpy(c->recent, neutral, sizeof(neutral));
}

/* A logistic in the evidence, shifted and rescaled so that it is exactly 0 at
 * llr <= 0: quiet frames must not teach the context anything. */
static float presence(float llr)
{
    float evidence = cv_evidence(llr), none, q;
    if (evidence <= 0.0f)
        return 0.0f;
    none = cv_logistic(-PRESENCE_SLOPE * PRESENCE_MID);
    q = cv_logistic(PRESENCE_SLOPE * (evidence - PRESENCE_MID));
    return q > none ? (q - none) / (1.0f - none) : 0.0f;
}

void cv_context_update(cv_context *c, float llr, const cv_pitch *pitch,
                       const cv_spectral *spectral, const cv_shape *shape)
{
    const float now[CV_RECENTS] = {
        shape->prominence, shape->velocity, shape->repeat, shape->async,
        pitch->drift,      pitch->vibrato,  pitch->hold};
    float q = presence(llr);
    float relax = RELAX * (1.0f - q);
    float glide = pitch->glide ? 1.0f : 0.0f;
    float flux = spectral->flux_db < FLUX_MAX ? spectral->flux_db : FLUX_MAX;
    float d = pitch->voicing - c->voicing;
    int i;

    c->glide += (glide > c->glide ? RISE : FALL) * q * (glide - c->glide) +
                relax * (PRIOR_GLIDE - c->glide);
    c->voicing += VOICING * q * d + relax * (PRIOR_VOICING - c->voicing);
    c->voicing_var += VOICING * q * (d * d - c->voicing_var) +
                      relax * (PRIOR_VOICING_VAR - c->voicing_var);
    c->flux_db += FLUX * q * (flux - c->flux_db) +
                  relax * (PRIOR_FLUX - c->flux_db);
    c->concentration += FLUX * q * (spectral->concentration - c->concentration) +
                        relax * (CV_CONC_KNEE - c->concentration);
    c->persistence += PERSIST * q * (spectral->persistence - c->persistence) -
                      relax * c->persistence;
    c->held += HELD * q * ((pitch->held ? 1.0f : 0.0f) - c->held) -
               relax * c->held;
    for (i = 0; i < CV_RECENTS; i++)
        c->recent[i] += RECENT * (q * (now[i] - neutral[i]) -
                                  (c->recent[i] - neutral[i]));
}
