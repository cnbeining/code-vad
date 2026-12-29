#include "l1/frontend.h"

void cv_frontend_reset(cv_frontend *fe)
{
    fe->x1 = 0.0f;
    fe->y1 = 0.0f;
}

void cv_frontend_run(cv_frontend *fe, const int16_t in[CV_FRAME],
                     float out[CV_FRAME])
{
    int i;
    for (i = 0; i < CV_FRAME; i++) {
        float x = (float)in[i] / 32768.0f;
        float y = x - fe->x1 + 0.995f * fe->y1;
        fe->x1 = x;
        fe->y1 = y;
        out[i] = y;
    }
}
