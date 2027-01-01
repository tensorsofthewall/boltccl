#!/usr/bin/env bash
# Runs INSIDE the manylinux_2_28 container: scripts/ci/linux_archive.sh <host|cuda|host-native|cuda-native> <public-version-or-empty> <out-dir>
# Builds the native archive twice from the same tree and requires identical SHA-256 (the archive is deterministic), then leaves one copy in <out-dir>.
set -euo pipefail
VARIANT=${1:?host|cuda|host-native|cuda-native}; PUBLIC=${2:-}; OUT=${3:?output directory}
SRC=$(cd "$(dirname "$0")/../.." && pwd)
git config --global --add safe.directory '*'
# The system bundle of the image still lists the emSign root revoked in October 2026 (emSign ECC Root CA - G3), and the pip of the interpreter used below must be 26.2.2 or later
bash "$SRC/scripts/ci/distrust_emsign.sh"
bash "$SRC/scripts/ci/bootstrap_pip.sh" /opt/python/cp313-cp313/bin/python
ARGS=(); [ -z "$PUBLIC" ] || ARGS+=(--public-version "$PUBLIC")
case "$VARIANT" in host|cuda|host-native|cuda-native) ;; *) echo "unknown variant $VARIANT" >&2; exit 2 ;; esac
CUDA_V=0; case "$VARIANT" in cuda|cuda-native) CUDA_V=1 ;; esac
if [ "${VARIANT%-native}" != "$VARIANT" ]; then
    # the native-enabled archive links the system Verbs library: the image needs its development files (the archive itself records the runtime need: libibverbs.so.1)
    dnf install -y -q rdma-core-devel
    ARGS+=(--native)
fi
if [ "$CUDA_V" = 1 ]; then
    dnf config-manager --add-repo https://developer.download.nvidia.com/compute/cuda/repos/rhel8/x86_64/cuda-rhel8.repo
    # CUDA 13.0, the toolkit the Linux PyTorch 2.13 wheel is built with; the packages are pinned and their installed versions are recorded
    dnf install -y -q cuda-nvcc-13-0-13.0.88-1 cuda-cudart-devel-13-0-13.0.96-1 cuda-driver-devel-13-0-13.0.96-1
    export PATH=/usr/local/cuda-13.0/bin:$PATH
    rpm -qa 'cuda*' 'libnv*' | sort > "$OUT/cuda-toolkit-packages.txt"
    ARGS+=(--cuda)
fi
mkdir -p "$OUT/a" "$OUT/b"
"$SRC/scripts/package_native.sh" "${ARGS[@]}" --out "$OUT/a"
"$SRC/scripts/package_native.sh" "${ARGS[@]}" --out "$OUT/b"
A=$(sha256sum "$OUT"/a/*.tar.gz | cut -d' ' -f1); B=$(sha256sum "$OUT"/b/*.tar.gz | cut -d' ' -f1)
echo "build 1: $A"; echo "build 2: $B"
if [ "$A" = "$B" ]; then
    echo "reproducible: bit-for-bit ($VARIANT)"
elif [ "$CUDA_V" = 1 ]; then
    # nvcc names internal symbols after a per-process temporary file (tmpxft_<pid>_<n>); with that identifier normalized every member must be identical
    /opt/python/cp313-cp313/bin/python "$SRC/tools/release_metadata.py" compare --strict --normalize-nvcc "$OUT"/a/*.tar.gz "$OUT"/b/*.tar.gz
    echo "reproducible: identical member by member except nvcc's temporary-file identifier (cuda)"
else
    echo "the archive is not reproducible: two builds of the same tree differ" >&2; exit 1
fi
cp "$OUT"/a/*.tar.gz "$OUT"/
rm -rf "$OUT/a" "$OUT/b"
