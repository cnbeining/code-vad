/* Is it sounding now? Fast views of the noise-relative and of the plain level:
 * the drop from the recent peak ends a word crisply and, over other talkers,
 * tells the near voice from the ones behind it. Only level differences leave
 * this file, so the input gain cancels. */
#ifndef CV_L3_ACTIVITY_H
#define CV_L3_ACTIVITY_H

#include "l0/types.h"

#define CV_AC_PAST 20 /* frames */

typedef struct {
    float level[CV_AC_PAST], evidence[CV_AC_PAST], voicing[CV_AC_PAST];
    float drop[CV_AC_PAST]; /* rings */
    float peak, slow_peak;  /* dB, falling 15 and 5 dB/s */
    float depth, depth_var; /* of the level under the slow peak */
    float crossings, duty;
    float near;             /* 1 at a sound, fading over half a second */
    int head, low, started;
} cv_activity_state;

enum { /* cv_activity.active */
    CV_AC_GROUP,       /* mean log SNR of four band groups */
    CV_AC_EVIDENCE = CV_AC_GROUP + 4, /* log likelihood ratio, compressed */
    CV_AC_TOP60, CV_AC_MEAN40, CV_AC_MEAN120, /* the same, last frames, ms */
    CV_AC_DROP, CV_AC_DROP40, /* dB under the peak, now and at best */
    CV_AC_VOICING, CV_AC_VOICING50,
    CV_AC_RISE,        /* dB over the lowest of 200 ms */
    CV_AC_CUES
};

typedef struct {
    float active[CV_AC_CUES];
    float depth, depth_spread, crossings, duty; /* seconds-long dynamics */
} cv_activity;

void cv_activity_reset(cv_activity_state *s);
void cv_activity_update(cv_activity_state *s, float llr,
                        const float snr[CV_BANDS], float level_db,
                        float voicing, cv_activity *out);

#endif
