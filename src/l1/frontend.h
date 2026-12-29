/* Front-end. Phase 0: DC block only. Pre-emphasis, window, FFT and filterbank
 * arrive in Phase 1. */
#ifndef CV_L1_FRONTEND_H
#define CV_L1_FRONTEND_H

#include <stdint.h>

#include "l0/types.h"

typedef struct {
    float x1, y1;
} cv_frontend;

void cv_frontend_reset(cv_frontend *fe);
void cv_frontend_run(cv_frontend *fe, const int16_t in[CV_FRAME],
                     float out[CV_FRAME]);

#endif
