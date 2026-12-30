"""code-vad FILE.wav: print the speech segments of a 16 kHz mono PCM16 WAV."""
import argparse
import json
import sys
from typing import List, Optional

from . import get_speech_timestamps, read_audio


def _srt_time(s: float) -> str:
    ms = int(round(s * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="code-vad", description=__doc__)
    ap.add_argument("wav")
    ap.add_argument("--threshold", type=float, default=None,
                    help="probability threshold (default: the detector's own decision)")
    ap.add_argument("--min-speech-ms", type=int, default=250)
    ap.add_argument("--min-silence-ms", type=int, default=100)
    ap.add_argument("--speech-pad-ms", type=int, default=30)
    ap.add_argument("--seconds", action="store_true", help="times in seconds, not samples")
    out = ap.add_mutually_exclusive_group()
    out.add_argument("--json", action="store_true")
    out.add_argument("--srt", action="store_true")
    a = ap.parse_args(argv)
    try:
        audio = read_audio(a.wav)
    except (OSError, ValueError) as e:
        print(f"code-vad: {e}", file=sys.stderr)
        return 2
    ts = get_speech_timestamps(audio, threshold=a.threshold,
                               min_speech_duration_ms=a.min_speech_ms,
                               min_silence_duration_ms=a.min_silence_ms,
                               speech_pad_ms=a.speech_pad_ms,
                               return_seconds=a.seconds or a.srt)
    if a.json:
        print(json.dumps(ts))
    elif a.srt:
        for i, t in enumerate(ts, 1):
            print(f"{i}\n{_srt_time(t['start'])} --> {_srt_time(t['end'])}\nspeech\n")
    else:
        for t in ts:
            print(t["start"], t["end"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
