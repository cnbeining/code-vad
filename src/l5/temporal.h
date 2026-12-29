/* Temporal state machine: hysteresis plus hangover. */
#ifndef CV_L5_TEMPORAL_H
#define CV_L5_TEMPORAL_H

typedef struct {
    int active;
    int hang;
} cv_temporal;

void cv_temporal_reset(cv_temporal *t);
int cv_temporal_update(cv_temporal *t, float prob);

#endif
