/* What kind of sound has been present lately. Recursive statistics of the
 * pitch and spectral cues that learn only while there is sound above the noise,
 * and drift back to a neutral prior in quiet: silence is no evidence either
 * way, so the first word after a pause is not held back. */
#ifndef CV_L3_CONTEXT_H
#define CV_L3_CONTEXT_H

#include "l2/pitch.h"
#include "l2/shape.h"
#include "l2/spectral.h"

/* Band concentration below this counts against speech; the quiet-time prior is
 * the same value, so that silence is not held against the next word. Picked on
 * dev; stationary noise reads about 0.4 (synthetic). */
#define CV_CONC_KNEE 1.0f

/* Cues averaged over the last 200 ms of sound, in the order of the scorer's. */
enum {
    CV_RECENT_FORMANTS,
    CV_RECENT_ARTICULATION,
    CV_RECENT_REPEAT,
    CV_RECENT_ASYNC,
    CV_RECENT_DRIFT,
    CV_RECENT_VIBRATO,
    CV_RECENT_HOLD,
    CV_RECENTS
};

typedef struct {
    float glide;                   /* share of frames with a gliding pitch */
    float voicing, voicing_var;    /* mean and variance of voicing */
    float flux_db;                 /* mean spectral flux */
    float persistence;             /* mean spectral persistence */
    float held;                    /* share of frames holding one pitch */
    float concentration;           /* mean band concentration */
    float recent[CV_RECENTS];
} cv_context;

void cv_context_reset(cv_context *c);
void cv_context_update(cv_context *c, float llr, const cv_pitch *pitch,
                       const cv_spectral *spectral, const cv_shape *shape);

#endif
