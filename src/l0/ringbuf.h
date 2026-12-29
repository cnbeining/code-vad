/* Fixed-capacity float history over caller storage. */
#ifndef CV_L0_RINGBUF_H
#define CV_L0_RINGBUF_H

#include <stddef.h>

typedef struct {
    float *data;
    size_t cap, head;
} cv_ringbuf;

static inline void cv_ringbuf_init(cv_ringbuf *r, float *data, size_t cap)
{
    size_t i;
    r->data = data;
    r->cap = cap;
    r->head = 0;
    for (i = 0; i < cap; i++)
        data[i] = 0.0f;
}

static inline void cv_ringbuf_push(cv_ringbuf *r, float x)
{
    r->data[r->head] = x;
    r->head = (r->head + 1) % r->cap;
}

/* age 0 is the newest sample; age must be < cap. */
static inline float cv_ringbuf_at(const cv_ringbuf *r, size_t age)
{
    return r->data[(r->head + r->cap - 1 - age) % r->cap];
}

#endif
