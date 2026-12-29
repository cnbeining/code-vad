#include "l0/mathx.h"
#include "l2/energy.h"

float cv_energy_db(const float x[CV_FRAME])
{
    float sum = 0.0f;
    int i;
    for (i = 0; i < CV_FRAME; i++)
        sum += x[i] * x[i];
    return cv_power_db(sum / CV_FRAME);
}
