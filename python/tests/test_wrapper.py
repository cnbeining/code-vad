"""Tests for the installed code_vad package (stdlib unittest; numpy optional).

Run: python -m unittest discover -s python/tests -v
CODE_VAD_REF_LIB points at the Makefile's build/libcode_vad.so for the parity test."""
import ctypes
import json
import math
import os
import random
import subprocess
import sys
import tempfile
import threading
import unittest
import wave
from array import array
from pathlib import Path

import code_vad

REF_LIB = Path(os.environ.get("CODE_VAD_REF_LIB",
                              Path(__file__).resolve().parents[2] / "build" / "libcode_vad.so"))
SR = 16000


def speechlike(seed=1, sil=1.0, talk=3.0):
    """Silence, `talk` s of formant-filtered voiced syllables, silence; light noise."""
    rnd, y, phase, out = random.Random(seed), [[0.0, 0.0] for _ in range(3)], 0.0, []
    vowels = [(730, 1090, 2440), (390, 1990, 2550), (660, 1720, 2410), (530, 1840, 2480)]
    for i in range(int((2 * sil + talk) * SR)):
        t, x = i / SR - sil, 0.0
        if 0 <= t < talk:
            env = math.sin(math.pi * ((t * 4.5) % 1)) ** 2
            phase += (140 - 30 * (t % 1.5) + 3 * math.sin(2 * math.pi * 5 * t)) / SR
            src = (1.0 if phase >= 1 else 0.0) + 0.05 * rnd.uniform(-1, 1)
            phase -= int(phase)
            for k, (hz, r) in enumerate(zip(vowels[int(t * 4.5) % 4], (0.984, 0.98, 0.972))):
                yk = src + 2 * r * math.cos(2 * math.pi * hz / SR) * y[k][0] - r * r * y[k][1]
                y[k] = [yk, y[k][0]]
                x += yk * (0.3 if k else 1.0)
            x *= 0.02 * env
        x += 0.01 * rnd.uniform(-1, 1)
        out.append(max(-32768, min(32767, round(x * 32767))))
    return array("h", out)


AUDIO = speechlike()  # speech from sample 16000 to 64000, 80000 samples


def write_wav(path, pcm, rate=SR, channels=1):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


class LowLevel(unittest.TestCase):
    def test_constants(self):
        self.assertEqual((code_vad.SAMPLE_RATE, code_vad.FRAME_SAMPLES, code_vad.FRAME_MS,
                          code_vad.FRAME_BYTES), (16000, 160, 10, 320))
        self.assertGreater(code_vad.state_size(), 0)
        self.assertIs(code_vad.CodeVad, code_vad.Vad)

    @unittest.skipUnless(REF_LIB.exists(), f"no reference library at {REF_LIB}")
    def test_bit_exact_vs_makefile_library(self):
        ref = ctypes.CDLL(str(REF_LIB))
        ref.code_vad_create.restype = ctypes.c_void_p
        ref.code_vad_destroy.argtypes = [ctypes.c_void_p]
        ref.code_vad_push_frame.restype = ctypes.c_float
        ref.code_vad_push_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                            ctypes.POINTER(ctypes.c_int)]
        ref.code_vad_state_size.restype = ctypes.c_size_t
        self.assertEqual(ref.code_vad_state_size(), code_vad.state_size())
        h, flag, base = ref.code_vad_create(), ctypes.c_int(), AUDIO.buffer_info()[0]
        want_p, want_f = array("f"), bytearray()
        for i in range(len(AUDIO) // 160):
            want_p.append(ref.code_vad_push_frame(h, base + 320 * i, ctypes.byref(flag)))
            want_f.append(flag.value)
        ref.code_vad_destroy(h)
        with code_vad.Vad() as vad:
            probs, flags = vad._frames(AUDIO, SR, False)
        self.assertEqual(probs.tobytes(), want_p.tobytes())  # bit for bit
        self.assertEqual(flags, want_f)
        self.assertTrue(any(flags) and not all(flags))

    def test_streaming_equals_batch(self):
        batch = code_vad.Vad().frame_probs(AUDIO)
        vad, stream = code_vad.Vad(), array("f")
        for i in range(0, len(AUDIO) - 159, 160):
            stream.append(vad.push_frame(AUDIO[i:i + 160])[0])
        self.assertEqual(stream.tobytes(), batch.tobytes())
        vad.reset()
        pieces = array("f")
        for a, b in ((0, 4800), (4800, 4960), (4960, len(AUDIO))):
            pieces += vad.frame_probs(AUDIO[a:b])
        self.assertEqual(pieces.tobytes(), batch.tobytes())

    def test_input_types_agree(self):
        want = code_vad.Vad().frame_probs(AUDIO).tobytes()
        raw = AUDIO.tobytes()
        floats = array("f", [s / 32767 for s in AUDIO])
        for audio in (raw, bytearray(raw), memoryview(raw), floats):
            self.assertEqual(code_vad.Vad().frame_probs(audio).tobytes(), want, type(audio))

    def test_frame_api(self):
        vad = code_vad.Vad()
        p, s = vad.push_frame(AUDIO[:160])
        self.assertIsInstance(p, float)
        self.assertIsInstance(s, bool)
        self.assertTrue(0.0 <= vad.frame_prob(AUDIO[160:320].tobytes()) <= 1.0)
        with self.assertRaises(ValueError):
            vad.push_frame(AUDIO[:159])
        with self.assertRaises(ValueError):
            vad.frame_probs(AUDIO, 8000)
        with self.assertRaises(TypeError):
            vad.push_frame(array("d", [0.0] * 160))
        self.assertEqual(len(vad.frame_probs(AUDIO[:250])), 1)
        self.assertEqual(len(vad.frame_probs(AUDIO[:250], pad_last=True)), 2)
        vad.close()
        vad.close()
        with self.assertRaises(ValueError):
            vad.push_frame(AUDIO[:160])

    def test_threshold(self):
        probs = code_vad.Vad().frame_probs(AUDIO)
        vad = code_vad.Vad(threshold=0.5)
        got = [vad.push_frame(AUDIO[i:i + 160])[1] for i in range(0, len(AUDIO), 160)]
        self.assertEqual(got, [p >= 0.5 for p in probs])

    def test_is_speech(self):
        for ms in (10, 20, 30):
            n = 16 * ms
            vad = code_vad.Vad()
            got = [vad.is_speech(AUDIO[i:i + n].tobytes(), 16000)
                   for i in range(0, len(AUDIO) - n + 1, n)]
            ref = code_vad.Vad()
            flags = [ref.push_frame(AUDIO[i:i + 160])[1] for i in range(0, len(got) * n, 160)]
            k = n // 160
            self.assertEqual(got, [any(flags[j:j + k]) for j in range(0, len(flags), k)])
            self.assertTrue(any(got) and not all(got))
        with self.assertRaises(ValueError):
            code_vad.Vad().is_speech(AUDIO[:400].tobytes(), 16000)

    def test_gil_released_and_threads_agree(self):
        long = AUDIO * 20  # 100 s
        want = code_vad.Vad().frame_probs(long).tobytes()
        ticks, stop = [0], threading.Event()

        def spin():
            while not stop.is_set():
                ticks[0] += 1
        spinner = threading.Thread(target=spin)
        spinner.start()
        before = ticks[0]
        code_vad.Vad().frame_probs(long)
        during = ticks[0] - before
        stop.set()
        spinner.join()
        self.assertGreater(during, 1000, "the GIL was held during the C call")

        out = [None] * 4
        def work(i):
            out[i] = code_vad.Vad().frame_probs(long).tobytes()
        threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(out, [want] * 4)


class HighLevel(unittest.TestCase):
    def test_get_speech_timestamps(self):
        ts = code_vad.get_speech_timestamps(AUDIO)
        self.assertEqual(len(ts), 1)
        self.assertLess(abs(ts[0]["start"] - 16000), 1600)
        # Stage 4 0.5-1.5 s causal views: ~560 ms tail on this synthetic constant-noise release (dev median native offset 80 ms).
        self.assertLess(abs(ts[0]["end"] - 64000), 12000)
        secs = code_vad.get_speech_timestamps(AUDIO, return_seconds=True)
        self.assertAlmostEqual(secs[0]["start"], ts[0]["start"] / SR, places=3)
        self.assertEqual(len(code_vad.get_speech_timestamps(AUDIO, threshold=0.5)), 1)
        self.assertEqual(code_vad.get_speech_timestamps(AUDIO, min_speech_duration_ms=10000), [])
        self.assertEqual(code_vad.get_speech_timestamps(AUDIO[:16000]), [])
        split = code_vad.get_speech_timestamps(AUDIO, max_speech_duration_s=1.0)
        self.assertGreater(len(split), 1)

    def test_vad_iterator_chunk_sizes(self):
        def events(chunk):
            it, out = code_vad.VADIterator(), []
            for i in range(0, len(AUDIO), chunk):
                e = it(AUDIO[i:i + chunk])
                if e:
                    out.append(e)
            while True:
                e = it.flush()
                if not e:
                    return out
                out.append(e)
        ref = events(512)
        self.assertEqual([list(e) for e in ref], [["start"], ["end"]])
        self.assertLess(abs(ref[0]["start"] - 16000), 1600)
        for chunk in (160, 320, 480, 1000, len(AUDIO)):
            self.assertEqual(events(chunk), ref, chunk)
        it = code_vad.VADIterator()
        it(AUDIO[:40000])
        it.reset_states()
        self.assertEqual((it.current_sample, it.triggered), (0, False))

    def test_iterator_flush_open_segment(self):
        it = code_vad.VADIterator()
        self.assertEqual(list(it(AUDIO[:40100])), ["start"])  # 100 samples left over
        self.assertTrue(30000 < it.flush()["end"] <= 40100)
        self.assertIsNone(it.flush())

    def test_chunks(self):
        ts = [{"start": 100, "end": 300}, {"start": 500, "end": 600}]
        for audio in (AUDIO[:1000], AUDIO[:1000].tobytes()):
            k = 2 if isinstance(audio, bytes) else 1
            kept, dropped = code_vad.collect_chunks(ts, audio), code_vad.drop_chunks(ts, audio)
            self.assertIs(type(kept), type(audio))
            self.assertEqual((len(kept) // k, len(dropped) // k), (300, 700))
            self.assertEqual(kept[:200 * k], audio[100 * k:300 * k])

    def test_read_audio_and_cli(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "a.wav"
            write_wav(path, AUDIO)
            self.assertEqual(code_vad.read_audio(path), AUDIO.tobytes())
            bad = Path(d) / "b.wav"
            write_wav(bad, AUDIO[:8000], rate=8000)
            with self.assertRaisesRegex(ValueError, "ffmpeg"):
                code_vad.read_audio(bad)
            run = lambda *a: subprocess.run([sys.executable, "-m", "code_vad", *a],
                                            capture_output=True, text=True)
            got = run(str(path), "--json")
            self.assertEqual(got.returncode, 0, got.stderr)
            self.assertEqual(json.loads(got.stdout), code_vad.get_speech_timestamps(AUDIO))
            self.assertIn("-->", run(str(path), "--srt").stdout)
            self.assertEqual(len(run(str(path), "--seconds").stdout.split()), 2)
            self.assertEqual(run(str(bad)).returncode, 2)
            script = Path(sys.executable).with_name("code-vad")
            if script.exists():
                got = subprocess.run([str(script), str(path)], capture_output=True, text=True)
                self.assertEqual(got.returncode, 0, got.stderr)


try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Numpy(unittest.TestCase):
    def test_numpy_buffers(self):
        want = code_vad.Vad().frame_probs(AUDIO).tobytes()
        i16 = np.frombuffer(AUDIO.tobytes(), dtype=np.int16).copy()
        self.assertEqual(code_vad.Vad().frame_probs(i16).tobytes(), want)
        self.assertEqual(code_vad.Vad().frame_probs(np.frombuffer(AUDIO.tobytes(), np.int16))
                         .tobytes(), want)  # read-only array
        f32 = (i16 / 32767).astype(np.float32)
        self.assertEqual(code_vad.Vad().frame_probs(f32).tobytes(), want)
        with self.assertRaises(ValueError):
            code_vad.Vad().frame_probs(i16[::2])
        ts = code_vad.get_speech_timestamps(i16)
        self.assertEqual(ts, code_vad.get_speech_timestamps(AUDIO))
        kept = code_vad.collect_chunks(ts, i16)
        self.assertIsInstance(kept, np.ndarray)
        self.assertEqual(kept.dtype, np.int16)
        self.assertEqual(len(kept) + len(code_vad.drop_chunks(ts, i16)), len(i16))


if __name__ == "__main__":
    unittest.main()
