/* Temporal stage. The frame score says what kind of sound this is; an envelope
 * of the likelihood ratio, held briefly across weak frames, says whether it is
 * sounding now. Their product is smoothed into the probability, and hysteresis
 * with a hangover turns that into the decision. */
#ifndef CV_L5_TEMPORAL_H
#define CV_L5_TEMPORAL_H

typedef struct {
    float envelope; /* 0..1 */
    float prob;
    int quiet;      /* frames since the envelope was last raised */
    int active, hang;
} cv_temporal;

void cv_temporal_reset(cv_temporal *t);
/* Returns the speech probability and stores the 0/1 decision. */
float cv_temporal_update(cv_temporal *t, float score, float llr,
                         int *decision);

#endif
