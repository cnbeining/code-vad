#ifndef CV_L0_MATHX_H
#define CV_L0_MATHX_H

/* Power to dB, floored at -100 dB so silence stays finite. */
float cv_power_db(float power);
float cv_logistic(float x);

#endif
