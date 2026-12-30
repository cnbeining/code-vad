/* Packed, independent streams. The double path follows fit.temporal literally.
 * For sweeps, equal-length rows of 32 streams let the compiler vectorize time
 * steps across clips. Padding is trailing and has zero statistical weight. */
#include <math.h>
#include <stdint.h>
#include <omp.h>

enum { WORTH, BONUS, USED, BACK, LIMIT, START, STOP, COLD, ATTACK, RELEASE };
enum { LANES = 32 };

static double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-fmax(-60.0, fmin(60.0, x))));
}

void temporal(int clips, const int64_t *ends, const double *kind,
              const double *active, const double *vote, const double *c,
              double *out)
{
    #pragma omp parallel for schedule(dynamic, 8) num_threads(8)
    for (int i = 0; i < clips; ++i) {
        double L = c[COLD], p = 0.0, fresh = 1.0;
        for (int64_t t = ends[i]; t < ends[i + 1]; ++t) {
            double now = sigmoid(active[t]);
            double e = exp(L);
            double k = c[WORTH] * (1.0 + c[BONUS] * fresh) * kind[t];
            k = fmax(-c[LIMIT], fmin(c[LIMIT], k)) * now * vote[t];
            fresh = fresh * (1.0 - c[USED] * now)
                  + c[BACK] * (1.0 - now) * (1.0 - fresh);
            L = k + log(((1.0 - c[STOP]) * e + c[START]) /
                        (c[STOP] * e + 1.0 - c[START]));
            double v = sigmoid(L) * now;
            p += (v > p ? c[ATTACK] : c[RELEASE]) * (v - p);
            out[t] = p;
        }
    }
}

/* Within each side of the likelihood ratio the cached class probabilities
 * sum to one. Reweighting them needs only two dot products and one log. */
void reweight(int rows, int classes, int talk, const float *restrict prob,
              const float *restrict prior, const float *restrict base,
              float *restrict kind)
{
    #pragma omp parallel for num_threads(8)
    for (int row = 0; row < rows; ++row) {
        int t = row * LANES;
        float pos[LANES] = {0}, neg[LANES] = {0};
        for (int c = 0; c < classes; ++c) {
            float *sum = c < talk ? pos : neg;
            const float *p = prob + (row * classes + c) * LANES;
            #pragma omp simd
            for (int i = 0; i < LANES; ++i)
                sum[i] += prior[c] * p[i];
        }
        #pragma omp simd
        for (int i = 0; i < LANES; ++i)
            kind[t+i] = base[t+i] + logf(pos[i] / neg[i]);
    }
}

/* exp(L) is the odds. Multiplying by exp(k) avoids a log/exp round trip. */
void sweep(int blocks, const int64_t *ends, const float *restrict kind,
           const float *restrict now, const float *restrict vote,
           const float *restrict c, float *restrict out)
{
    #pragma omp parallel for schedule(dynamic) num_threads(8)
    for (int b = 0; b < blocks; ++b) {
        float odds[LANES], p[LANES] = {0}, fresh[LANES];
        for (int i = 0; i < LANES; ++i) {
            odds[i] = expf(c[COLD]);
            fresh[i] = 1.0f;
        }
        for (int64_t t = ends[b]; t < ends[b+1]; t += LANES) {
            #pragma omp simd
            for (int i = 0; i < LANES; ++i) {
                float a = now[t+i];
                float k = c[WORTH] * (1.0f + c[BONUS] * fresh[i]) * kind[t+i];
                k = fmaxf(-c[LIMIT], fminf(c[LIMIT], k)) * a * vote[t+i];
                fresh[i] = fresh[i] * (1.0f - c[USED] * a)
                         + c[BACK] * (1.0f - a) * (1.0f - fresh[i]);
                float e = odds[i];
                e = expf(k) * (((1.0f - c[STOP]) * e + c[START]) /
                               (c[STOP] * e + 1.0f - c[START]));
                odds[i] = e;
                float v = a * e / (1.0f + e);
                float change = v - p[i];
                p[i] += c[ATTACK] * fmaxf(change, 0.0f)
                      + c[RELEASE] * fminf(change, 0.0f);
                out[t+i] = p[i];
            }
        }
    }
}


/* Bin sqrt(score) for finer resolution around the low miss thresholds.
 * type = 0 training speech, 1 test speech, 2 test background, 3 ignored. */
void histogram(int n, int bins, const float *score, const float *weight,
               const uint8_t *type, double *hist)
{
    #pragma omp parallel num_threads(8)
    {
        double *local = hist + omp_get_thread_num() * 3 * bins;
        #pragma omp for
        for (int i = 0; i < n; ++i) {
            if (type[i] == 3) continue;
            float s = fminf(1.0f, fmaxf(0.0f, score[i]));
            int j = (int)(sqrtf(s) * (bins - 1));
            local[type[i] * bins + j] += weight[i];
        }
    }
}
