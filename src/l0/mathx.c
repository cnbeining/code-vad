#include <math.h>

#include "l0/mathx.h"

float cv_power_db(float power)
{
    return 10.0f * log10f(power + 1e-15f);
}

float cv_logistic(float x)
{
    return 1.0f / (1.0f + expf(-x));
}

float cv_evidence(float llr)
{
    return llr > 0.0f ? logf(1.0f + llr) : 0.0f;
}
