/* The eval harness's frame loop: one clip through the public ABI of whichever
 * libcode_vad.so the caller loaded. Its reset and push_frame arrive as function
 * pointers, so this links against no detector. Used by eval/cv_dev.py. */
#include "code_vad.h"

typedef void reset_fn(code_vad *);
typedef float push_fn(code_vad *, const int16_t *, int *);

void cv_batch_score(reset_fn *reset, push_fn *push, code_vad *vad,
                    const int16_t *x, size_t n_frames, float *prob,
                    int *decision)
{
    int is_speech = 0;
    size_t k;

    reset(vad);
    for (k = 0; k < n_frames; k++) {
        prob[k] = push(vad, x + k * CODE_VAD_FRAME_SAMPLES, &is_speech);
        decision[k] = is_speech;
    }
}
