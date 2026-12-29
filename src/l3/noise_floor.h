/* Adaptive noise floor. Phase 0 stub: instant fall, slow linear rise. */
#ifndef CV_L3_NOISE_FLOOR_H
#define CV_L3_NOISE_FLOOR_H

typedef struct {
    float floor_db;
    int primed;
} cv_noise_floor;

void cv_noise_floor_reset(cv_noise_floor *nf);
float cv_noise_floor_update(cv_noise_floor *nf, float energy_db);

#endif
