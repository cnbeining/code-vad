#!/bin/sh
# Build .venv with the baseline comparators (Debian trixie x86_64, no root).
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
venv=$root/.venv
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

[ -x "$venv/bin/python" ] || python3 -m venv "$venv"
"$venv/bin/pip" install -q --no-deps -r "$root/eval/requirements.txt"

# Silero v5 weights: the 6.x wheel ships only v6, so take the file from 5.1.2.
"$venv/bin/pip" download -q --no-deps -d "$tmp/silero5" silero-vad==5.1.2
mkdir -p "$venv/models"
"$venv/bin/python" -I -c 'import sys, zipfile
data = zipfile.ZipFile(sys.argv[1]).read("silero_vad/data/silero_vad.onnx")
open(sys.argv[2], "wb").write(data)' "$tmp"/silero5/*.whl "$venv/models/silero_vad_v5.onnx"
echo "2623a2953f6ff3d2c1e61740c6cdb7168133479b267dfef114a4a3cc5bdd788f  $venv/models/silero_vad_v5.onnx" |
    sha256sum -c --quiet -

# libten_vad.so needs libc++. Unpack it into the venv if the system lacks it.
if [ ! -e /usr/lib/x86_64-linux-gnu/libc++.so.1 ]; then
    v=1:19.1.7-3+b1
    (cd "$tmp" && apt-get download -q "libc++1-19=$v" "libc++abi1-19=$v" "libunwind-19=$v")
    for deb in "$tmp"/*.deb; do dpkg-deb -x "$deb" "$tmp/root"; done
    mkdir -p "$venv/native"
    cp -a "$tmp"/root/usr/lib/llvm-19/lib/*.so.1* "$venv/native/"
fi
