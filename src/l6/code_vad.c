/* Public C ABI: owns the state and wires L1..L5 together. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "code_vad.h"
#include "l0/mathx.h"
#include "l0/types.h"
#include "l1/frontend.h"
#include "l2/pitch.h"
#include "l2/shape.h"
#include "l2/spectral.h"
#include "l3/context.h"
#include "l3/noise_floor.h"
#include "l4/scorer.h"
#include "l5/temporal.h"

/* Fails to compile if the public and internal frame sizes drift apart. */
typedef char cv_frame_size_check[CODE_VAD_FRAME_SAMPLES == CV_FRAME ? 1 : -1];

/* The block of cues copied from cv_context.recent has the scorer's order. */
typedef char cv_recent_order_check[
    CV_CUE_HOLD - CV_CUE_FORMANTS == CV_RECENT_HOLD - CV_RECENT_FORMANTS &&
            CV_CUE_ASYNC - CV_CUE_FORMANTS == CV_RECENT_ASYNC ? 1 : -1];

struct code_vad {
    cv_frontend frontend;
    cv_pitch_state pitch;
    cv_spectral_state spectral;
    cv_shape_state shape;
    cv_noise_floor noise;
    cv_context context;
    cv_temporal temporal;
};

/* C99 has no max_align_t; this union stands in for it. */
typedef union {
    long long ll;
    long double ld;
    void *p;
} cv_max_align;

struct cv_align_probe {
    char c;
    cv_max_align a;
};

size_t code_vad_state_size(void)
{
    return sizeof(code_vad);
}

code_vad *code_vad_init(void *mem, size_t mem_size)
{
    code_vad *vad = mem;
    if (!mem || mem_size < sizeof(*vad) ||
        (uintptr_t)mem % offsetof(struct cv_align_probe, a) != 0)
        return NULL;
    code_vad_reset(vad);
    return vad;
}

code_vad *code_vad_create(void)
{
    void *mem = malloc(sizeof(code_vad));
    return mem ? code_vad_init(mem, sizeof(code_vad)) : NULL;
}

void code_vad_destroy(code_vad *vad)
{
    free(vad);
}

void code_vad_reset(code_vad *vad)
{
    memset(vad, 0, sizeof(*vad)); /* padding too: no byte survives */
    cv_frontend_reset(&vad->frontend);
    cv_pitch_reset(&vad->pitch);
    cv_spectral_reset(&vad->spectral);
    cv_shape_reset(&vad->shape);
    cv_noise_floor_reset(&vad->noise);
    cv_context_reset(&vad->context);
    cv_temporal_reset(&vad->temporal);
}

/* L1..L3: everything the scorer (cue) and the temporal stage (gate, a log
 * likelihood ratio) see of this frame. tools/dump_cues.c calls it too, so that
 * fits are made on exactly what ships. */
static void analyse(code_vad *vad, const int16_t frame[CV_FRAME],
                    float cue[CV_CUES], float *gate)
{
    const cv_context *ctx = &vad->context;
    cv_spectrum spectrum;
    cv_pitch pitch;
    cv_spectral spectral;
    cv_shape shape;
    cv_rise rise;

    cv_frontend_run(&vad->frontend, frame, &spectrum);
    cv_pitch_run(&vad->pitch, &vad->frontend.fft, spectrum.power, &pitch);
    cv_spectral_run(&vad->spectral, spectrum.power, spectrum.band,
                    spectrum.logband, &spectral);
    cv_shape_run(&vad->shape, spectrum.logband, &shape);
    cv_noise_floor_update(&vad->noise, spectrum.band, &pitch, &rise);
    cv_context_update(&vad->context, rise.llr, &pitch, &spectral, &shape);

    cue[CV_CUE_EVIDENCE] = cv_evidence(rise.llr);
    cue[CV_CUE_GLIDE] = ctx->glide;
    cue[CV_CUE_VARIATION] =
        sqrtf(ctx->voicing_var > 0.0f ? ctx->voicing_var : 0.0f);
    cue[CV_CUE_FLUX] = ctx->flux_db;
    cue[CV_CUE_PERSIST] = ctx->persistence;
    cue[CV_CUE_HELD] = ctx->held;
    cue[CV_CUE_SPREAD] = ctx->concentration < CV_CONC_KNEE
                             ? CV_CONC_KNEE - ctx->concentration
                             : 0.0f;
    memcpy(cue + CV_CUE_FORMANTS, ctx->recent, sizeof(ctx->recent));
    cue[CV_CUE_GAP] = cv_evidence(rise.gap);
    cue[CV_CUE_RUN] = cv_evidence(rise.best_run);
    cue[CV_CUE_SUPPORT] = spectrum.click_support;
    *gate = rise.llr;
}

float code_vad_push_frame(code_vad *vad,
                          const int16_t frame[CODE_VAD_FRAME_SAMPLES],
                          int *is_speech)
{
    float cue[CV_CUES], gate, prob;
    int decision;

    analyse(vad, frame, cue, &gate);
    prob = cv_temporal_update(&vad->temporal, cv_logistic(cv_logit(cue)), gate,
                              &decision);
    if (is_speech)
        *is_speech = decision;
    return prob;
}
