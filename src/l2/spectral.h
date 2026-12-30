/* How fast the speech-band spectrum rises, and how unevenly its energy is spread.
 * Speech changes shape quickly and holds its energy in a few formants. */
#ifndef CV_L2_SPECTRAL_H
#define CV_L2_SPECTRAL_H

#include "l0/types.h"

#define CV_SP_LO CV_BIN(250)
#define CV_SP_HI CV_BIN(3500) /* exclusive */
#define CV_SP_N (CV_SP_HI - CV_SP_LO)
/* Front-end bands whose concentration is measured: about 220-3900 Hz. */
#define CV_CONC_LO 2
#define CV_CONC_HI 17 /* exclusive */

typedef struct {
    float db[CV_SP_N]; /* last log spectrum */
    int seen;
} cv_spectral_state;

typedef struct {
    float flux_db;       /* mean rise per bin over 10 ms, dB */
    float concentration; /* log arithmetic over geometric mean band power */
} cv_spectral;

void cv_spectral_reset(cv_spectral_state *s);
void cv_spectral_run(cv_spectral_state *s, const float power[CV_BINS],
                     const float band[CV_BANDS], cv_spectral *out);

#endif
