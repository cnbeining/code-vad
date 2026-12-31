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
MANYLINUX_ARCHS = ("x86_64", "i686", "aarch64", "ppc64le", "s390x", "armv7l")
LIB_EXT = {"win32": ".dll", "darwin": ".dylib"}.get(sys.platform, ".so")


class BuildLib(build_ext):
    def get_ext_filename(self, name):
        return os.path.join(*name.split(".")) + LIB_EXT

    def build_extension(self, ext):
        out = self.get_ext_fullpath(ext.name)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        msvc = self.compiler.compiler_type == "msvc"
        objs = []
        for src in ext.sources:  # as the Makefile, less LTO: speed in the FFT, size elsewhere
            fast = re.search(r"src[/\\]l0[/\\]fft\.c$", src) is not None
            if msvc:
                objs += self.compiler.compile([src], self.build_temp, include_dirs=["include", "src"],
                                              extra_postargs=["/O2" if fast else "/O1"])
                continue
            obj = os.path.join(self.build_temp, re.sub(r"[/\\]", "_", src) + ".o")
            os.makedirs(self.build_temp, exist_ok=True)
            self._cc(["-std=c99", "-O2" if fast else "-Os", "-fPIC", "-fno-asynchronous-unwind-tables",
                      "-Iinclude", "-Isrc", "-c", src, "-o", obj])
            objs.append(obj)
        if msvc:
            self.compiler.link_shared_object(objs, out, export_symbols=EXPORTS)
        else:
            # Stripped, exporting only code_vad_*: smaller, and no cv_* clashes; on ELF one
            # R+X load segment instead of a padded R, RX and R (RELRO kept).
            exports = os.path.join(self.build_temp, "exports")
            with open(exports, "w") as f:
                if sys.platform == "darwin":
                    f.write("_code_vad_*\n")
                else:
                    f.write("{ global: code_vad_*; local: *; };\n")
            trim = (["-Wl,-x", "-Wl,-exported_symbols_list," + exports]
                    if sys.platform == "darwin" else ["-s", "-Wl,--version-script=" + exports])
            pack = [] if sys.platform == "darwin" else ["-Wl,-z,noseparate-code"]
            link = ["-shared", "-o", out] + objs + ["-lm"]
            for extra in ([trim + pack, trim] if pack else [trim]) + [[]]:
                try:  # drop options a linker rejects, the layout ones first
                    self._cc(link + extra)
                    break
                except subprocess.CalledProcessError:
                    if not extra:
                        raise

    def _cc(self, args):
        cmd = shlex.split(os.environ.get("CC", "cc")) + args
        print(" ".join(cmd))
        subprocess.check_call(cmd)


def manylinux(plat, lib):
    """linux_<arch> -> manylinux_2_<n>_<arch>, n the newest glibc symbol version
    lib needs, if it links only libc and libm: what `auditwheel show` reports."""
    arch = plat[len("linux_"):]
    if not plat.startswith("linux_") or arch not in MANYLINUX_ARCHS:
        return plat
    with open(lib, "rb") as f:
        data = f.read()
    glibc = [int(n) for n in re.findall(rb"GLIBC_2\.(\d+)", data)]
    libs = set(re.findall(rb"lib[\w+-]+\.so\.\d+", data))
    if not glibc or not libs <= {b"libc.so.6", b"libm.so.6"}:
        return plat  # musl, or an unexpected dependency: keep the local tag
    return "manylinux_2_%d_%s" % (max(glibc), arch)


class Wheel(bdist_wheel):
    def get_tag(self):  # ctypes, no Python ABI: one wheel per platform
        lib = self.get_finalized_command("build_ext").get_ext_fullpath("code_vad._libcode_vad")
        return "py3", "none", manylinux(super().get_tag()[2], lib)


sources = sorted(glob.glob("src/l*/*.c")) + ["python/code_vad/_bridge.c"]
setup(ext_modules=[Extension("code_vad._libcode_vad", sources)],
      cmdclass={"build_ext": BuildLib, "bdist_wheel": Wheel})
