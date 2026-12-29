/* Pure frame scorer: how speech-like is the sound, and how far does this
 * frame stand above the noise? A weighted sum of named cues. The weights are
 * round values picked after sweeps and a random search on the dev split.
 * No state. */
#ifndef CV_L4_SCORER_H
#define CV_L4_SCORER_H

enum {
    CV_CUE_EVIDENCE,  /* log likelihood ratio over the noise, compressed */
    CV_CUE_GLIDE,     /* recent pitch keeps moving */
    CV_CUE_VARIATION, /* recent voicing comes and goes */
    CV_CUE_FLUX,      /* recent spectrum keeps changing */
    CV_CUE_PERSIST,   /* recent spectral peaks stay put (music) */
    CV_CUE_HELD,      /* recent pitch stays put (music) */
    CV_CUE_SPREAD,    /* recent energy is spread over all bands */
    CV_CUES
};

/* Log-odds of speech. */
float cv_logit(const float cue[CV_CUES]);

#endif
