/* The shape of the spectral envelope and how it moves: cepstra of the
 * front-end's log band powers. A common gain only moves C0, which is not used,
 * so nothing here depends on the level or reacts to an even step in it. */
#ifndef CV_L2_SHAPE_H
#define CV_L2_SHAPE_H

#include "l1/frontend.h"

#define CV_CEPS 6        /* C1..C6 */
#define CV_SHAPE_PAST 24 /* frames of history */

typedef struct {
    float ceps[CV_SHAPE_PAST][CV_CEPS];     /* rings */
    float logband[CV_SHAPE_PAST][CV_BANDS];
    float prominence;
    int head, seen;
} cv_shape_state;

typedef struct {
    float prominence; /* size of C2..C5, 50 ms average: how deep the formants */
    float velocity;   /* how far C1..C6 moved in 100 ms */
    float repeat;     /* likeness to 170-230 ms ago, -1..1: "ha-ha", held vowels */
    float async;      /* how differently the bands moved in 50 ms */
} cv_shape;

void cv_shape_reset(cv_shape_state *s);
void cv_shape_run(cv_shape_state *s, const float logband[CV_BANDS],
                  cv_shape *out);

#endif
