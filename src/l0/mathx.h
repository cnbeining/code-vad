#ifndef CV_L0_MATHX_H
#define CV_L0_MATHX_H

/* Power to dB, floored at -100 dB so silence stays finite. */
float cv_power_db(float power);
float cv_logistic(float x);
/* log(1 + max(llr, 0)): a likelihood ratio compressed to roughly 0..3. */
float cv_evidence(float llr);

#endif
