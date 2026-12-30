/* Research only. s16le on stdin; per 10 ms frame, float32 on stdout:
 *   re[257], im[257] of the shipped window and high-pass, then band[20],
 *   noise[20] (after the update), llr, gap, voicing, lag, glide, held, flux,
 *   persistence, concentration. */
#include <stdio.h>

#include "l6/code_vad.c"

int main(void)
{
    static code_vad v;
    int16_t in[CV_FRAME];
    static float row[2 * CV_BINS + 2 * CV_BANDS + 9];
    code_vad_reset(&v);
    while (fread(in, sizeof(*in), CV_FRAME, stdin) == CV_FRAME) {
        float buf[CV_WIN], *p = row + 2 * CV_BINS;
        cv_spectrum s;
        cv_pitch pi;
        cv_spectral sp;
        cv_rise r;
        int i;
        cv_frontend_run(&v.frontend, in, &s);
        for (i = 0; i < CV_WIN; i++)
            buf[i] = v.frontend.history[i] * v.frontend.window[i];
        cv_fft_real(&v.frontend.fft, buf, row, row + CV_BINS);
        cv_pitch_run(&v.pitch, &v.frontend.fft, s.power, &pi);
        cv_spectral_run(&v.spectral, s.power, s.band, &sp);
        cv_noise_floor_update(&v.noise, s.band, &pi, &r);
        for (i = 0; i < CV_BANDS; i++)
            *p++ = s.band[i];
        for (i = 0; i < CV_BANDS; i++)
            *p++ = v.noise.noise[i];
        *p++ = r.llr; *p++ = r.gap; *p++ = pi.voicing; *p++ = (float)v.pitch.prev_lag;
        *p++ = (float)pi.glide; *p++ = (float)pi.held; *p++ = sp.flux_db;
        *p++ = sp.persistence; *p++ = sp.concentration;
        fwrite(row, sizeof(row), 1, stdout);
    }
    return 0;
}
