/* Causal context of the head's stage-1 logit stream (EMAs, smoothed speech
 * share, 250 ms max/min), kept here so that l4 stays stateless. */
#ifndef CV_L3_LOGIT_CTX_H
#define CV_L3_LOGIT_CTX_H
#include "l0/model.h"

#define CV_LC_RING 25
#define CV_LC_N 9

typedef struct {
    float e[4], p2, decay, mx[CV_LC_RING];
    unsigned t;
} cv_logit_ctx;

void cv_logit_ctx_reset(cv_logit_ctx *c);
void cv_logit_ctx_update(cv_logit_ctx *c, float l, float out[CV_LC_N]);
#endif
