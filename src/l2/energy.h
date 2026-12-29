#ifndef CV_L2_ENERGY_H
#define CV_L2_ENERGY_H

#include "l0/types.h"

/* Frame energy in dB relative to full scale. */
float cv_energy_db(const float x[CV_FRAME]);

#endif
