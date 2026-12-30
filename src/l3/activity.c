#include <math.h>
#include <string.h>

#include "l0/mathx.h"
#include "l3/activity.h"

#define PEAK_FALL 0.15f
#define SLOW_FALL 0.05f
#define DROP_MAX 40.0f
#define DEPTH_MAX 35.0f
#define SLOW 0.01f
#define NEAR_FADE 0.98f
/* Neutral, as in texture.c. */
#define PRIOR_DEPTH 11.0f
#define PRIOR_DEPTH_VAR 50.0f
#define PRIOR_CROSSINGS 0.09f
#define PRIOR_DUTY 0.6f

static const unsigned char group_edge[5] = {1, 5, 10, 15, 20};

void cv_activity_reset(cv_activity_state *s)
{
    memset(s, 0, sizeof(*s));
    s->depth = PRIOR_DEPTH;
    s->depth_var = PRIOR_DEPTH_VAR;
    s->crossings = PRIOR_CROSSINGS;
    s->duty = PRIOR_DUTY;
}

/* Mean, or largest value, of the newest n entries. */
static float recent(const cv_activity_state *s, const float ring[CV_AC_PAST],
                    int n, int largest)
{
    float sum = 0.0f, top = ring[s->head];
    int i;
    for (i = 0; i < n; i++) {
        float v = ring[(s->head + CV_AC_PAST - i) % CV_AC_PAST];
        sum += v;
        top = v > top ? v : top;
    }
    return largest ? top : sum / (float)n;
}

static float larger(float a, float b)
{
    return a > b ? a : b;
}

void cv_activity_update(cv_activity_state *s, float llr,
                        const float snr[CV_BANDS], float level_db,
                        float voicing, cv_activity *out)
{
    float *a = out->active, d, q, rate, relax, lowest = level_db;
    int b, g, i, low;

    if (!s->started) {
        s->started = 1;
        s->peak = s->slow_peak = level_db;
        for (i = 0; i < CV_AC_PAST; i++)
            s->level[i] = level_db;
    }
    for (g = 0; g < 4; g++) {
        a[CV_AC_GROUP + g] = 0.0f;
        for (b = group_edge[g]; b < group_edge[g + 1]; b++)
            a[CV_AC_GROUP + g] += snr[b];
        a[CV_AC_GROUP + g] /= (float)(group_edge[g + 1] - group_edge[g]);
    }

    s->peak = larger(level_db, s->peak - PEAK_FALL);
    s->slow_peak = larger(level_db, s->slow_peak - SLOW_FALL);
    s->head = (s->head + 1) % CV_AC_PAST;
    s->level[s->head] = level_db;
    s->voicing[s->head] = voicing;
    s->evidence[s->head] = a[CV_AC_EVIDENCE] = cv_evidence(llr);
    s->drop[s->head] = a[CV_AC_DROP] = larger(level_db - s->peak, -DROP_MAX);
    a[CV_AC_TOP60] = recent(s, s->evidence, 6, 1);
    a[CV_AC_MEAN40] = recent(s, s->evidence, 4, 0);
    a[CV_AC_MEAN120] = recent(s, s->evidence, 12, 0);
    a[CV_AC_DROP40] = recent(s, s->drop, 4, 1);
    a[CV_AC_VOICING] = voicing;
    a[CV_AC_VOICING50] = recent(s, s->voicing, 5, 0);
    for (i = 0; i < CV_AC_PAST; i++)
        lowest = s->level[i] < lowest ? s->level[i] : lowest;
    a[CV_AC_RISE] = level_db - lowest;

    /* The dynamics are those of the sound and of the pauses next to it; long
     * steady noise is not a lack of dynamics. A pause far under the peak is
     * silence and counts less. */
    q = cv_presence(llr);
    s->near = larger(q, s->near * NEAR_FADE);
    d = s->slow_peak - level_db;
    rate = SLOW * s->near * (d < DEPTH_MAX ? 1.0f : 0.2f);
    relax = SLOW * (1.0f - s->near);
    d = d < DEPTH_MAX ? d : DEPTH_MAX;
    s->depth += rate * (d - s->depth) + relax * (PRIOR_DEPTH - s->depth);
    s->depth_var += rate * ((d - s->depth) * (d - s->depth) - s->depth_var) +
                    relax * (PRIOR_DEPTH_VAR - s->depth_var);
    low = d > s->depth;
    s->crossings += SLOW * s->near * ((float)(low != s->low) - s->crossings) +
                    relax * (PRIOR_CROSSINGS - s->crossings);
    s->low = low;
    s->duty += SLOW * s->near * (q - s->duty) + relax * (PRIOR_DUTY - s->duty);
    out->depth = s->depth;
    out->depth_spread = 0.5f * logf(s->depth_var + 1.0f);
    out->crossings = s->crossings;
    out->duty = s->duty;
}
