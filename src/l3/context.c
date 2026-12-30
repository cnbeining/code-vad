#include "l0/mathx.h"
#include "l3/context.h"

/* Per-frame rates at full presence; chosen with the dev split in Phase 1. */
#define RISE 0.12f   /* glide going up: react fast to speech */
#define FALL 0.02f   /* glide going down: remember it across pauses */
#define SPREAD 0.15f
#define RELAX 0.005f /* rate towards the prior at zero presence */
#define PRIOR_GLIDE 0.45f /* neutral, for the reason given in texture.c */

void cv_context_reset(cv_context *c)
{
    c->glide = PRIOR_GLIDE;
    c->concentration = CV_CONC_KNEE;
}

void cv_context_update(cv_context *c, float llr, const cv_pitch *pitch,
                       const cv_spectral *spectral)
{
    float q = cv_presence(llr);
    float relax = RELAX * (1.0f - q);
    float glide = pitch->glide ? 1.0f : 0.0f;

    c->glide += (glide > c->glide ? RISE : FALL) * q * (glide - c->glide) +
                relax * (PRIOR_GLIDE - c->glide);
    c->concentration += SPREAD * q * (spectral->concentration - c->concentration) +
                        relax * (CV_CONC_KNEE - c->concentration);
}
