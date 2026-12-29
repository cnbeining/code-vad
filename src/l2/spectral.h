/* How the speech-band spectrum moves. Speech changes shape quickly (high flux)
 * and keeps little of its fine structure for long; sustained notes and tonal
 * noise keep the same peaks. */
#ifndef CV_L2_SPECTRAL_H
#define CV_L2_SPECTRAL_H

#include "l0/types.h"

#define CV_SP_LO CV_BIN(250)
#define CV_SP_HI CV_BIN(3500) /* exclusive */
#define CV_SP_N (CV_SP_HI - CV_SP_LO)
#define CV_SP_PAST 16 /* frames of history */

typedef struct {
    float db[CV_SP_PAST][CV_SP_N]; /* past log spectra, a ring */
    int head, seen;
} cv_spectral_state;

typedef struct {
    float flux_db;     /* mean rise per bin over 10 ms, dB */
    float persistence; /* fine-structure correlation over 110 ms, -1..1 */
} cv_spectral;

void cv_spectral_reset(cv_spectral_state *s);
void cv_spectral_run(cv_spectral_state *s, const float power[CV_BINS],
                     cv_spectral *out);

#endif
