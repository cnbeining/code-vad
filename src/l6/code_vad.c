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
#include "l3/activity.h"
#include "l3/context.h"
#include "l3/noise_floor.h"
#include "l3/texture.h"
#include "l4/scorer.h"
#include "l5/temporal.h"

/* Fails to compile if the public and internal frame sizes drift apart. */
typedef char cv_frame_size_check[CODE_VAD_FRAME_SAMPLES == CV_FRAME ? 1 : -1];

struct code_vad {
    cv_frontend frontend;
    cv_pitch_state pitch;
    cv_shape_state shape;
    cv_spectral_state spectral;
    cv_noise_floor noise;
    cv_activity_state activity;
    cv_context context;
    cv_texture texture;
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
    cv_shape_reset(&vad->shape);
    cv_spectral_reset(&vad->spectral);
    cv_noise_floor_reset(&vad->noise);
    cv_activity_reset(&vad->activity);
    cv_context_reset(&vad->context);
    cv_texture_reset(&vad->texture);
    cv_temporal_reset(&vad->temporal);
}

static float mean_of(const float *x, int n)
{
    float sum = 0.0f;
    int i;
    for (i = 0; i < n; i++)
        sum += x[i];
    return sum / (float)n;
}

/* L1..L3: everything the scorer sees of this frame. tools/dump_cues.c calls it
 * too, so that fits are made on exactly what ships. */
static void analyse(code_vad *vad, const int16_t frame[CV_FRAME],
                    float cue[CV_CUES])
{
    const cv_context *ctx = &vad->context;
    const cv_texture *tx = &vad->texture;
    cv_spectrum spectrum;
    cv_pitch pitch;
    cv_shape shape;
    cv_spectral spectral;
    cv_rise rise;
    cv_activity act;
    int i;

    cv_frontend_run(&vad->frontend, frame, &spectrum);
    cv_pitch_run(&vad->pitch, &vad->frontend.fft, &spectrum, &pitch);
    cv_shape_run(&vad->shape, spectrum.power, spectrum.band, &shape);
    cv_spectral_run(&vad->spectral, spectrum.power, spectrum.band, &spectral);
    cv_noise_floor_update(&vad->noise, spectrum.band, &pitch, &rise);
    cv_activity_update(&vad->activity, rise.llr, rise.snr, shape.level_db,
                       pitch.voicing, &act);
    cv_context_update(&vad->context, rise.llr, &pitch, &spectral);
    cv_texture_update(&vad->texture, rise.llr, &pitch, &shape, &spectral);

    cue[CV_CUE_EVIDENCE] = act.active[CV_AC_EVIDENCE];
    cue[CV_CUE_GLIDE] = ctx->glide;
    cue[CV_CUE_SPREAD] = ctx->concentration < CV_CONC_KNEE
                             ? CV_CONC_KNEE - ctx->concentration
                             : 0.0f;
    memcpy(cue + CV_CUE_TRACK, tx->track, sizeof(tx->track));
    memcpy(cue + CV_CUE_FAST, tx->fast, sizeof(tx->fast));
    for (i = CV_CEP; i < CV_TX_SIGNALS; i++)
        cue[CV_CUE_MEAN + i - CV_CEP] = tx->mean[i];
    for (i = 0; i < CV_TX_SIGNALS; i++)
        cue[CV_CUE_VAR + i] = 0.5f * logf(tx->var[i] + 1e-4f);
    cue[CV_CUE_DEPTH] = act.depth;
    cue[CV_CUE_DEPTH_SPREAD] = act.depth_spread;
    cue[CV_CUE_CROSSINGS] = act.crossings;
    cue[CV_CUE_DUTY] = act.duty;
    cue[CV_CUE_SNR] = mean_of(rise.snr + 3, 13);
    cue[CV_CUE_SNR_HIGH] = mean_of(rise.snr + 12, 8);
    cue[CV_CUE_SPEED] = shape.speed;
    cue[CV_CUE_VOICING] = pitch.voicing;
    cue[CV_CUE_PEAKED] = spectral.concentration;

    memcpy(cue + CV_CUE_ACTIVE, act.active, sizeof(act.active));
}

float code_vad_push_frame(code_vad *vad,
                          const int16_t frame[CODE_VAD_FRAME_SAMPLES],
                          int *is_speech)
{
    float cue[CV_CUES], prob;
    int decision;

    analyse(vad, frame, cue);
    prob = cv_temporal_update(&vad->temporal, cv_kind(cue), cv_active(cue),
                              cue[CV_CUE_EVIDENCE], &decision);
    if (is_speech)
        *is_speech = decision;
    return prob;
}
