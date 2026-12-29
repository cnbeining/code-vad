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

#define CV_TURN_LAG 8 /* frames: half a period of 6 Hz vibrato */

typedef struct {
    int prev_lag;
    int lags[3];                         /* a ring, like turns */
    signed char turns[2 * CV_TURN_LAG];  /* signs of the lag steps */
    int lag_at, turn_at;
    int anchor, run;                     /* lag and length of the held pitch */
} cv_pitch_state;

typedef struct {
    float voicing; /* peak normalised autocorrelation, 0..1 */
    int glide;     /* voiced, and the pitch moved by a few percent */
    int held;      /* clearly voiced on the same pitch */
    float drift;   /* voicing times the relative lag step from the median of the
                      last three, at most GLIDE_MAX: a glide without a threshold */
    float vibrato; /* pitch steps that turn back every 80 ms, -1..1 */
    float hold;    /* log(1 + frames on one pitch), up to 300 ms */
} cv_pitch;

void cv_pitch_reset(cv_pitch_state *s);
void cv_pitch_run(cv_pitch_state *s, const cv_fft *fft,
                  const float power[CV_BINS], cv_pitch *out);

#endif
