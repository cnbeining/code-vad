"""Streaming wrappers for code-vad and the baseline VADs, shared by
smoke_baselines.py and eval_vad.py.

Each class has `hop` (native samples per call), `reset()`, `__call__(frame) ->
score` and `step(frame) -> (score, decision or None)`; `frame` is `hop` int16
samples at 16 kHz. Neural VADs exist only here, never in src/.
"""
import os

# Set before any import: single-threaded CPU, and onnxruntime 1.32 otherwise
# sends telemetry to Microsoft.
os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                  ORT_DISABLE_TELEMETRY="1")

import ctypes
import importlib.util
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnxruntime as ort
import webrtcvad

ROOT = Path(__file__).resolve().parent.parent
SR = 16000


def pkg_dir(name):
    return Path(importlib.util.find_spec(name).origin).parent


def kib(*paths):
    return sum(p.stat().st_size for p in paths) / 1024


class DetectorError(Exception):
    """A baseline broke an assumption the harness depends on."""


class Detector:
    binary = False  # True: the score is a fixed operating point in {0, 1}
    model_kib = None  # None: weights or logic are inside the library

    def step(self, frame):
        return self(frame), None


class Silero(Detector):
    """ONNX model driven directly (no torch): 512 new + 64 context samples."""
    hop = 512

    def __init__(self, path):
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.model_kib = kib(path)
        # The C runtime a native deployment would ship, next to the model.
        [self.lib_path] = (pkg_dir("onnxruntime") / "capi").glob("libonnxruntime.so.*")
        self.lib_kib = kib(self.lib_path)
        self.reset()

    def reset(self):
        self.state = np.zeros((2, 1, 128), np.float32)
        self.context = np.zeros((1, 64), np.float32)

    def __call__(self, frame):
        x = np.concatenate([self.context, frame[None].astype(np.float32) / 32768], axis=1)
        out, self.state = self.session.run(
            None, {"input": x, "state": self.state, "sr": np.array(SR, np.int64)})
        self.context = x[:, -64:]
        return float(out[0, 0])


class Ten(Detector):
    def __init__(self, hop):
        self.runtime_paths = []  # the libc++ this venv supplies, if it has to
        for name in ("libunwind", "libc++abi", "libc++"):  # dependency order
            local = ROOT / ".venv" / "native" / f"{name}.so.1"
            if local.exists():
                ctypes.CDLL(str(local), mode=ctypes.RTLD_GLOBAL)
                self.runtime_paths.append(local.resolve())
        from ten_vad import TenVad
        self.cls, self.hop = TenVad, hop
        self.lib_path = pkg_dir("ten_vad") / "lib/Linux/x64/libten_vad.so"
        self.lib_kib = kib(self.lib_path)
        self.reset()
        get_version = self.vad.vad_library.ten_vad_get_version
        get_version.restype = ctypes.c_char_p
        self.lib_version = get_version().decode()

    def reset(self):  # the API has no reset; recreate the handle
        self.vad = self.cls(hop_size=self.hop, threshold=0.5)
        self.steps = 0

    def __call__(self, frame):
        return self.vad.process(frame)[0]

    def step(self, frame):
        # At hop 160 the library buffers into its own 256-sample chunks and
        # returns -1 on frame 0, before the first one is full: "no output yet".
        # A negative value anywhere else is a fault, not something to clamp.
        score, index = self(frame), self.steps
        self.steps += 1
        if score < 0:
            if not (self.hop == 160 and index == 0 and score == -1.0):
                raise DetectorError(f"TEN VAD (hop {self.hop}) returned {score} on frame "
                                    f"{index}; only -1 on frame 0 at hop 160 is expected")
            score = 0.0
        return score, None


class WebRTC(Detector):
    hop = 160
    binary = True

    def __init__(self, mode):
        self.mode = mode
        [self.lib_path] = Path(webrtcvad.__file__).parent.glob("_webrtcvad*.so")
        self.lib_kib = kib(self.lib_path)
        self.reset()

    def reset(self):
        self.vad = webrtcvad.Vad(self.mode)

    def __call__(self, frame):
        return float(self.vad.is_speech(frame.tobytes(), SR))

    def step(self, frame):
        score = self(frame)
        return score, int(score)


class CodeVad(Detector):
    hop = 160

    def __init__(self):
        lib = ctypes.CDLL(str(ROOT / "build/libcode_vad.so"))
        lib.code_vad_create.restype = ctypes.c_void_p
        lib.code_vad_destroy.argtypes = lib.code_vad_reset.argtypes = [ctypes.c_void_p]
        lib.code_vad_push_frame.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.code_vad_push_frame.restype = ctypes.c_float
        self.lib, self.handle = lib, lib.code_vad_create()
        self.decision = ctypes.c_int()
        self.lib_path = ROOT / "build/libcode_vad.stripped.so"
        self.lib_kib = kib(self.lib_path)

    def __del__(self):
        self.lib.code_vad_destroy(self.handle)

    def reset(self):
        self.lib.code_vad_reset(self.handle)

    def __call__(self, frame):
        return self.lib.code_vad_push_frame(self.handle, frame.ctypes.data, None)

    def step(self, frame):
        prob = self.lib.code_vad_push_frame(self.handle, frame.ctypes.data,
                                            ctypes.byref(self.decision))
        return prob, self.decision.value


def _silero_v5():
    return Silero(ROOT / ".venv/models/silero_vad_v5.onnx")


def _silero_v6():
    return Silero(pkg_dir("silero_vad") / "data/silero_vad.onnx")


# eval_vad.py names -> (version string, factory)
REGISTRY = {
    "code_vad": (lambda: "working tree", CodeVad),
    **{f"webrtc_{m}": (lambda: f"webrtcvad-wheels {version('webrtcvad-wheels')}",
                       lambda m=m: WebRTC(m)) for m in range(4)},
    "ten_10ms": (lambda: f"ten-vad {version('ten_vad')}", lambda: Ten(160)),
    "ten_16ms": (lambda: f"ten-vad {version('ten_vad')}", lambda: Ten(256)),
    "silero_v5": (lambda: "silero-vad 5.1.2 onnx", _silero_v5),
    "silero_v6": (lambda: f"silero-vad {version('silero-vad')} onnx", _silero_v6),
}


def synth(seconds=5):
    """1.5 s faint noise, 2 s speech-band harmonic+noise burst, faint noise after."""
    rng = np.random.default_rng(0)
    t = np.arange(SR * seconds) / SR
    x = 10 * rng.standard_normal(t.size)
    burst = (t >= 1.5) & (t < 3.5)
    tb = t[burst]
    voiced = sum(
        sum(1 / (1 + ((k * 120 - f) / 120) ** 2) for f in (700, 1200, 2600))
        * np.sin(2 * np.pi * k * 120 * tb)
        for k in range(3, 29))  # 360..3360 Hz
    voiced = voiced / np.abs(voiced).max() + 0.05 * rng.standard_normal(tb.size)
    x[burst] += 9000 * voiced * (0.6 - 0.4 * np.cos(2 * np.pi * 4 * tb))
    return np.clip(np.round(x), -32768, 32767).astype(np.int16)
