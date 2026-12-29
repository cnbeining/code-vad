#include "l5/temporal.h"

#define CV_ON 0.6f
#define CV_OFF 0.4f
#define CV_HANG_FRAMES 10

void cv_temporal_reset(cv_temporal *t)
{
    t->active = 0;
    t->hang = 0;
}

int cv_temporal_update(cv_temporal *t, float prob)
{
    if (prob >= CV_ON || (t->active && prob >= CV_OFF)) {
        t->active = 1;
        t->hang = CV_HANG_FRAMES;
    } else if (t->hang > 0) {
        t->hang--;
    } else {
        t->active = 0;
    }
    return t->active;
}
