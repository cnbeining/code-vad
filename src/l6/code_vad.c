/* Public C ABI: owns the state and wires L1..L5 together. */
#include <stdlib.h>

#include "code_vad.h"
#include "l0/types.h"
#include "l1/frontend.h"
#include "l2/energy.h"
#include "l3/noise_floor.h"
#include "l4/scorer.h"
#include "l5/temporal.h"

/* Fails to compile if the public and internal frame sizes drift apart. */
typedef char cv_frame_size_check[CODE_VAD_FRAME_SAMPLES == CV_FRAME ? 1 : -1];

struct code_vad {
    cv_frontend frontend;
    cv_noise_floor noise;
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
    cv_frontend_reset(&vad->frontend);
    cv_noise_floor_reset(&vad->noise);
    cv_temporal_reset(&vad->temporal);
}

float code_vad_push_frame(code_vad *vad,
                          const int16_t frame[CODE_VAD_FRAME_SAMPLES],
                          int *is_speech)
{
    float x[CV_FRAME];
    float energy_db, floor_db, prob;
    int decision;

    cv_frontend_run(&vad->frontend, frame, x);
    energy_db = cv_energy_db(x);
    floor_db = cv_noise_floor_update(&vad->noise, energy_db);
    prob = cv_score(energy_db, floor_db);
    decision = cv_temporal_update(&vad->temporal, prob);
    if (is_speech)
        *is_speech = decision;
    return prob;
}
