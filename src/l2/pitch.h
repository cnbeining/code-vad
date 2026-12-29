/* Voicing from the normalised autocorrelation of the whitened power spectrum,
 * searched over 75-420 Hz. Whitening divides out the spectral envelope, so the
 * peak measures harmonic structure rather than colour or level. The frame's
 * pitch is also compared with the last one: speech pitch keeps moving, a held
 * note stays put, noise jumps at random. */
#ifndef CV_L2_PITCH_H
#define CV_L2_PITCH_H

#include "l0/fft.h"
#include "l0/types.h"

#define CV_LAG_MIN 38  /* 421 Hz */
#define CV_LAG_MAX 213 /* 75 Hz */

typedef struct {
    int prev_lag;
} cv_pitch_state;

typedef struct {
    float voicing; /* peak normalised autocorrelation, 0..1 */
    int glide;     /* voiced, and the pitch moved by a few percent */
    int held;      /* clearly voiced on the same pitch */
} cv_pitch;

void cv_pitch_reset(cv_pitch_state *s);
void cv_pitch_run(cv_pitch_state *s, const cv_fft *fft,
                  const float power[CV_BINS], cv_pitch *out);

#endif
