#include <math.h>
#include <string.h>

#include "l2/shape.h"

/* Fixed design constants, not swept on dev. */
#define SMOOTH 0.18f    /* 50 ms */
#define MOVE_LAG 10     /* frames */
#define STEP_LAG 5      /* frames */
#define FLAT 0.25f      /* cepstra this small have no shape to compare */

/* Orthonormal DCT-II over the bands, rows C1..C6. */
static const float dct[CV_CEPS][CV_BANDS] = {
    {0.31525294f, 0.30749037f, 0.29215636f, 0.26962849f, 0.24046148f,
     0.20537351f, 0.16522855f, 0.12101513f, 0.07382191f, 0.02481094f,
     -0.02481094f, -0.07382191f, -0.12101513f, -0.16522855f, -0.20537351f,
     -0.24046148f, -0.26962849f, -0.29215636f, -0.30749037f, -0.31525294f},
    {0.31233448f, 0.28176100f, 0.22360680f, 0.14356440f, 0.04946892f,
     -0.04946892f, -0.14356440f, -0.22360680f, -0.28176100f, -0.31233448f,
     -0.31233448f, -0.28176100f, -0.22360680f, -0.14356440f, -0.04946892f,
     0.04946892f, 0.14356440f, 0.22360680f, 0.28176100f, 0.31233448f},
    {0.30749037f, 0.24046148f, 0.12101513f, -0.02481094f, -0.16522855f,
     -0.26962849f, -0.31525294f, -0.29215636f, -0.20537351f, -0.07382191f,
     0.07382191f, 0.20537351f, 0.29215636f, 0.31525294f, 0.26962849f,
     0.16522855f, 0.02481094f, -0.12101513f, -0.24046148f, -0.30749037f},
    {0.30075048f, 0.18587402f, 0.00000000f, -0.18587402f, -0.30075048f,
     -0.30075048f, -0.18587402f, -0.00000000f, 0.18587402f, 0.30075048f,
     0.30075048f, 0.18587402f, 0.00000000f, -0.18587402f, -0.30075048f,
     -0.30075048f, -0.18587402f, -0.00000000f, 0.18587402f, 0.30075048f},
    {0.29215636f, 0.12101513f, -0.12101513f, -0.29215636f, -0.29215636f,
     -0.12101513f, 0.12101513f, 0.29215636f, 0.29215636f, 0.12101513f,
     -0.12101513f, -0.29215636f, -0.29215636f, -0.12101513f, 0.12101513f,
     0.29215636f, 0.29215636f, 0.12101513f, -0.12101513f, -0.29215636f},
    {0.28176100f, 0.04946892f, -0.22360680f, -0.31233448f, -0.14356440f,
     0.14356440f, 0.31233448f, 0.22360680f, -0.04946892f, -0.28176100f,
     -0.28176100f, -0.04946892f, 0.22360680f, 0.31233448f, 0.14356440f,
     -0.14356440f, -0.31233448f, -0.22360680f, 0.04946892f, 0.28176100f},
};

void cv_shape_reset(cv_shape_state *s)
{
    memset(s, 0, sizeof(*s));
}

/* Ring slot of `age` frames ago, 1 <= age <= CV_SHAPE_PAST. */
static int slot(const cv_shape_state *s, int age)
{
    return (s->head + CV_SHAPE_PAST - age) % CV_SHAPE_PAST;
}

/* Inner product over C2..C6. */
static float dot(const float *a, const float *b)
{
    float sum = 0.0f;
    int i;
    for (i = 1; i < CV_CEPS; i++)
        sum += a[i] * b[i];
    return sum;
}

/* Best match of C2..C6 with 170, 200 and 230 ms ago. */
static float repeat(const cv_shape_state *s, const float *c)
{
    static const unsigned char lag[3] = {17, 20, 23};
    float best = -1.0f, size = sqrtf(dot(c, c)) + FLAT;
    int i;

    if (s->seen < lag[2])
        return 0.0f;
    for (i = 0; i < 3; i++) {
        const float *old = s->ceps[slot(s, lag[i])];
        float match = dot(c, old) / (size * (sqrtf(dot(old, old)) + FLAT));
        best = match > best ? match : best;
    }
    return best;
}

/* Mean distance of each speech band's 50 ms change from their common change. */
static float async(const float now[CV_BANDS], const float old[CV_BANDS])
{
    const float n = CV_LLR_BAND_HI - CV_LLR_BAND_LO;
    float mean = 0.0f, sum = 0.0f;
    int b;

    for (b = CV_LLR_BAND_LO; b < CV_LLR_BAND_HI; b++)
        mean += (now[b] - old[b]) / n;
    for (b = CV_LLR_BAND_LO; b < CV_LLR_BAND_HI; b++)
        sum += fabsf(now[b] - old[b] - mean);
    return sum / n;
}

void cv_shape_run(cv_shape_state *s, const float logband[CV_BANDS],
                  cv_shape *out)
{
    float c[CV_CEPS];
    float size = 0.0f, moved = 0.0f;
    int n, b;

    for (n = 0; n < CV_CEPS; n++) {
        c[n] = 0.0f;
        for (b = 0; b < CV_BANDS; b++)
            c[n] += dct[n][b] * logband[b];
    }
    for (n = 1; n <= 4; n++) /* C2..C5 */
        size += c[n] * c[n];
    s->prominence += SMOOTH * (sqrtf(size) - s->prominence);
    out->prominence = s->prominence;

    if (s->seen >= MOVE_LAG) {
        const float *old = s->ceps[slot(s, MOVE_LAG)];
        for (n = 0; n < CV_CEPS; n++)
            moved += (c[n] - old[n]) * (c[n] - old[n]);
    }
    out->velocity = sqrtf(moved);
    out->repeat = repeat(s, c);
    out->async = s->seen >= STEP_LAG
                     ? async(logband, s->logband[slot(s, STEP_LAG)])
                     : 0.0f;

    memcpy(s->ceps[s->head], c, sizeof(c));
    memcpy(s->logband[s->head], logband, sizeof(s->logband[0]));
    s->head = (s->head + 1) % CV_SHAPE_PAST;
    if (s->seen < CV_SHAPE_PAST)
        s->seen++;
}
