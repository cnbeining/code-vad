/* Raw 16 kHz mono s16le on stdin; on stdout, per 10 ms frame, float32:
 *   CV_CUES cues, the kind and the active log-odds, the probability.
 * `dump_cues --cues` prints CV_CUES and CV_KIND_CUES. Includes l6/code_vad.c for its static
 * analyse(), so the cues are the ones the library scores. The probability comes
 * from a second instance through the public call. */
#include <stdio.h>

#include "l6/code_vad.c"

int main(int argc, char **argv)
{
    code_vad *seen = code_vad_create(), *shipped = code_vad_create();
    int16_t frame[CV_FRAME];
    float row[CV_CUES + 3];

    if (argc > 1 && !strcmp(argv[1], "--cues"))
        return printf("%d %d\n", CV_CUES, CV_KIND_CUES) < 0;
    if (!seen || !shipped)
        return 1;
    while (fread(frame, sizeof(*frame), CV_FRAME, stdin) == CV_FRAME) {
        analyse(seen, frame, row);
        row[CV_CUES] = kind_of(seen, frame, row);
        row[CV_CUES + 1] = cv_active(row);
        row[CV_CUES + 2] = code_vad_push_frame(shipped, frame, NULL);
        if (fwrite(row, sizeof(row), 1, stdout) != 1)
            return 1;
    }
    code_vad_destroy(seen);
    code_vad_destroy(shipped);
    return 0;
}
