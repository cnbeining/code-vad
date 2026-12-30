/* Temporal stage. "What kind of sound is this" changes slowly and is a two-state
 * hidden Markov model, filtered forward only: a frame's evidence counts by how
 * surely it is sounding, since silence says nothing about the kind. "Is it
 * sounding" is taken frame by frame. The product of the two is smoothed into the
 * probability, and hysteresis turns that into the decision. */
#ifndef CV_L5_TEMPORAL_H
#define CV_L5_TEMPORAL_H

typedef struct {
    float talking; /* filtered log-odds of the talking state */
    float fresh;   /* 1 in quiet, falling to 0 as a sound goes on */
    float prob;
    int active;
} cv_temporal;

void cv_temporal_reset(cv_temporal *t);
/* `kind` and `active` are log-odds; `evidence` >= 0 is that of any sound at all.
 * Returns the speech probability and stores the 0/1
 * decision. */
float cv_temporal_update(cv_temporal *t, float kind, float active,
                         float evidence, int *decision);

#endif
