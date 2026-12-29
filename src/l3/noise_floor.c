#include "l3/noise_floor.h"

void cv_noise_floor_reset(cv_noise_floor *nf)
{
    nf->floor_db = 0.0f;
    nf->primed = 0;
}

float cv_noise_floor_update(cv_noise_floor *nf, float energy_db)
{
    if (!nf->primed || energy_db < nf->floor_db)
        nf->floor_db = energy_db;
    else
        nf->floor_db += 0.05f; /* dB per frame */
    nf->primed = 1;
    return nf->floor_db;
}
