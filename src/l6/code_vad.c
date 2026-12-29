/* Public C ABI: owns the state and wires L1..L5 together. */
#include <stdlib.h>
#include <string.h>

#include "code_vad.h"
#include "l0/types.h"
#include "l1/frontend.h"
#include "l2/pitch.h"
#include "l2/spectral.h"
#include "l3/context.h"
#include "l3/noise_floor.h"
#include "l4/scorer.h"
#include "l5/temporal.h"

/* Fails to compile if the public and internal frame sizes drift apart. */
typedef char cv_frame_size_check[CODE_VAD_FRAME_SAMPLES == CV_FRAME ? 1 : -1];

struct code_vad {
    cv_frontend frontend;
    cv_pitch_state pitch;
    cv_spectral_state spectral;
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
    cv_noise_floor_reset(&vad->noise);
    cv_context_reset(&vad->context);
    cv_temporal_reset(&vad->temporal);
}

float code_vad_push_frame(code_vad *vad,
                          const int16_t frame[CODE_VAD_FRAME_SAMPLES],
                          int *is_speech)
{
    cv_spectrum spectrum;
    cv_pitch pitch;
    cv_spectral spectral;
    float llr, score, prob;
    int decision;

    cv_frontend_run(&vad->frontend, frame, &spectrum);
    cv_pitch_run(&vad->pitch, &vad->frontend.fft, spectrum.power, &pitch);
    cv_spectral_run(&vad->spectral, spectrum.power, spectrum.band, &spectral);
    llr = cv_noise_floor_update(&vad->noise, spectrum.band, &pitch);
    cv_context_update(&vad->context, llr, &pitch, &spectral);
    score = cv_score(llr, &vad->context);
    prob = cv_temporal_update(&vad->temporal, score, llr, &decision);
    if (is_speech)
        *is_speech = decision;
    return prob;
}
