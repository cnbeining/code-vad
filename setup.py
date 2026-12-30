"""Builds code_vad/_libcode_vad.{so,dylib,dll}: plain C99, loaded with ctypes."""
import glob
import os
import re
import shlex
import subprocess
import sys

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

EXPORTS = ["code_vad_state_size", "code_vad_init", "code_vad_create",
           "code_vad_destroy", "code_vad_reset", "code_vad_push_frame",
           "code_vad_score_i16", "code_vad_score_f32"]
LIB_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


class BuildLib(build_ext):
    def get_ext_filename(self, name):
        return os.path.join(*name.split(".")) + LIB_EXT

    def build_extension(self, ext):
        out = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        msvc = self.compiler.compiler_type == "msvc"
        objs = []
        for src in ext.sources:  # as the Makefile: speed in l0..l2, size above
            fast = re.search(r"src[/\\]l[0-2][/\\]", src) is not None
            if msvc:
                objs += self.compiler.compile([src], self.build_temp, include_dirs=["include", "src"],
                                              extra_postargs=["/O2" if fast else "/O1"])
                continue
            obj = os.path.join(self.build_temp, re.sub(r"[/\\]", "_", src) + ".o")
            os.makedirs(self.build_temp, exist_ok=True)
            self._cc(["-std=c99", "-O2" if fast else "-Os", "-fPIC", "-Iinclude", "-Isrc",
                      "-c", src, "-o", obj])
            objs.append(obj)
        if msvc:
            self.compiler.link_shared_object(objs, out, export_symbols=EXPORTS)
        else:
            self._cc(["-shared", "-o", out] + objs + ["-lm"])

    def _cc(self, args):
        cmd = shlex.split(os.environ.get("CC", "cc")) + args
        print(" ".join(cmd))
        subprocess.check_call(cmd)


class Wheel(bdist_wheel):
    def get_tag(self):  # ctypes, no Python ABI: one wheel per platform
        return "py3", "none", super().get_tag()[2]


sources = sorted(glob.glob("src/l*/*.c")) + ["python/code_vad/_bridge.c"]
setup(ext_modules=[Extension("code_vad._libcode_vad", sources)],
      cmdclass={"build_ext": BuildLib, "bdist_wheel": Wheel})
