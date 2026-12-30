/* Batch scoring for the ctypes wrapper: one call per buffer, not per frame.
 * Pure C99, no Python.h. */
#include <math.h>
#include <stddef.h>
#include <stdint.h>

#include "code_vad.h"

#if defined(_WIN32)
#define CV_EXPORT __declspec(dllexport)
#elif defined(__GNUC__)
#define CV_EXPORT __attribute__((visibility("default")))
#else
#define CV_EXPORT
#endif

CV_EXPORT void code_vad_score_i16(code_vad *vad, const int16_t *pcm,
                                  size_t n_frames, float *out_probs,
                                  uint8_t *out_flags)
{
    size_t i;
    int flag;
    for (i = 0; i < n_frames; i++, pcm += CODE_VAD_FRAME_SAMPLES) {
        out_probs[i] = code_vad_push_frame(vad, pcm, &flag);
        out_flags[i] = (uint8_t)flag;
    }
}

/* Float samples in [-1, 1], clamped, scaled and rounded to int16. */
CV_EXPORT void code_vad_score_f32(code_vad *vad, const float *pcm,
                                  size_t n_frames, float *out_probs,
                                  uint8_t *out_flags)
{
    int16_t frame[CODE_VAD_FRAME_SAMPLES];
    size_t i;
    int j;
    for (i = 0; i < n_frames; i++, pcm += CODE_VAD_FRAME_SAMPLES) {
        for (j = 0; j < CODE_VAD_FRAME_SAMPLES; j++) {
            float x = pcm[j] != pcm[j] ? 0.0f : pcm[j]; /* NaN -> 0 */
            x = x > 1.0f ? 1.0f : x < -1.0f ? -1.0f : x;
            frame[j] = (int16_t)lrintf(x * 32767.0f);
        }
        code_vad_score_i16(vad, frame, 1, out_probs + i, out_flags + i);
    }
}
