#include "l0/mathx.h"
#include "l4/scorer.h"

float cv_score(float energy_db, float floor_db)
{
    return cv_logistic(0.5f * (energy_db - floor_db - 10.0f));
}
