#!/usr/bin/env bash
# Build, stage, archive and verify a BoltCCL native release archive.
#   scripts/package_native.sh [--native] [--cuda] [--cuda-arch "75-real;80-real;...;120"] [--public-version 0.9.0] [--out DIR] [--jobs N]
# Writes DIR/boltccl-<public-version>-<os>-<arch>[-cuda<major>].tar.gz (+ .sha256). The tarball is deterministic for a given tree and toolchain
# (sorted names, fixed owner, mtime from SOURCE_DATE_EPOCH or the commit time). The archive is then extracted into a fresh directory and
# checked: boltccl-info runs, the out-of-tree C++ and C consumers configure/build/run against it, and no build path leaks into any file.
set -euo pipefail

SRC=$(cd "$(dirname "$0")/.." && pwd)
NATIVE=0; CUDA=0; CUDA_ARCH="75-real;80-real;86-real;89-real;90-real;100-real;120"; PUBLIC=""; OUT="$SRC/dist"; JOBS=$(nproc 2>/dev/null || sysctl -n hw.ncpu)
while [ $# -gt 0 ]; do
    case "$1" in
        --native) NATIVE=1 ;;
        --cuda) CUDA=1 ;;
        --cuda-arch) CUDA_ARCH="$2"; shift ;;
        --public-version) PUBLIC="$2"; shift ;;
        --out) OUT="$2"; shift ;;
        --jobs) JOBS="$2"; shift ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

VERSION=$(sed -n '/^project(/,/)/p' "$SRC/CMakeLists.txt" | sed -n 's/^ *VERSION *\([0-9][0-9.]*\).*/\1/p' | head -1)
[ -n "$VERSION" ] || { echo "cannot read the project version" >&2; exit 1; }
PUBLIC=${PUBLIC:-$VERSION}
case "$(uname -s)" in Linux) OS=linux ;; Darwin) OS=macos ;; *) echo "unsupported OS" >&2; exit 1 ;; esac
case "$(uname -m)" in x86_64|amd64) ARCH=x86_64 ;; arm64|aarch64) ARCH=arm64 ;; *) echo "unsupported arch" >&2; exit 1 ;; esac
EPOCH=${SOURCE_DATE_EPOCH:-$(git -C "$SRC" log -1 --format=%ct 2>/dev/null || echo 0)}

CFG=(-DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DCMAKE_INSTALL_LIBDIR=lib "-DBOLTCCL_PUBLIC_VERSION=$PUBLIC")
PFX_MAP="-ffile-prefix-map=$SRC=. -fdebug-prefix-map=$SRC=."
# Static libraries must not record the build time or the user: GNU ar/ranlib get the deterministic modifier explicitly (some binutils builds, such as the
# manylinux toolsets, do not default to it). Apple's libtool and ranlib zero the archive timestamps when ZERO_AR_DATE=1 is set.
[ "$(uname -s)" = Darwin ] && export ZERO_AR_DATE=1
DET=()
if [ "$(uname -s)" = Linux ]; then
    for L in C CXX CUDA; do
        DET+=("-DCMAKE_${L}_ARCHIVE_CREATE=<CMAKE_AR> qcD <TARGET> <LINK_FLAGS> <OBJECTS>" "-DCMAKE_${L}_ARCHIVE_APPEND=<CMAKE_AR> qD <TARGET> <LINK_FLAGS> <OBJECTS>" "-DCMAKE_${L}_ARCHIVE_FINISH=<CMAKE_RANLIB> -D <TARGET>")
    done
fi
SUFFIX=""
if [ "$CUDA" = 1 ]; then
    CUDA_MAJOR=$(nvcc --version | sed -n 's/.*release \([0-9]*\)\..*/\1/p')
    CFG+=(-DBOLTCCL_ENABLE_CUDA=ON -DBOLTCCL_CUDA_STATIC_RUNTIME=ON "-DCMAKE_CUDA_ARCHITECTURES=$CUDA_ARCH" "-DCMAKE_CUDA_FLAGS=-Xcompiler=-ffile-prefix-map=$SRC=.")
    SUFFIX="-cuda${CUDA_MAJOR}"
fi
if [ "$NATIVE" = 1 ]; then
    # The native Verbs transport (opt-in at run time; TCP stays the transport wherever no Thunderbolt-RDMA device is activated). The library then links the system
    # Verbs library (libibverbs on Linux, librdma on macOS), so a consumer must link it too: the pkg-config file and the CMake package say so. TCP-only archives have no such dependency.
    CFG+=(-DBOLTCCL_ENABLE_NATIVE_VERBS=ON)
    SUFFIX="${SUFFIX}-native"
fi
if [ "$OS" = macos ]; then CFG+=(-DBOLTCCL_ENABLE_METAL=ON "-DCMAKE_OSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-14.0}"); fi
NAME="boltccl-${PUBLIC}-${OS}-${ARCH}${SUFFIX}"

mkdir -p "$OUT"; OUT=$(cd "$OUT" && pwd)
WORK=$(mktemp -d "${TMPDIR:-/tmp}/boltccl-package.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
BUILD="$WORK/build"; STAGE="$WORK/$NAME"; mkdir -p "$OUT"

cmake -S "$SRC" -B "$BUILD" "${CFG[@]}" ${DET[@]+"${DET[@]}"} "-DCMAKE_CXX_FLAGS=$PFX_MAP" "-DCMAKE_C_FLAGS=$PFX_MAP" >/dev/null
cmake --build "$BUILD" -j "$JOBS" --target boltccl boltccl_c boltccl_info $([ "$CUDA" = 1 ] && echo boltccl_cuda) 2>&1 | tail -2
cmake --install "$BUILD" --prefix "$STAGE" >/dev/null
cp "$SRC/LICENSE" "$STAGE/LICENSE"
cp "$SRC/packaging/README-native.md" "$STAGE/README.md"
COMMIT=$(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo unknown)
mkdir -p "$STAGE/share/boltccl"
CUDA_TOOLKIT=""; [ "$CUDA" = 1 ] && CUDA_TOOLKIT=$(nvcc --version | sed -n 's/.*release [0-9.]*, V\([0-9.]*\).*/\1/p')
printf '{"public_version": "%s", "package_version": "%s", "commit": "%s", "os": "%s", "arch": "%s", "cuda": %s, "cuda_architectures": "%s", "cuda_toolkit": "%s", "native_verbs": %s}\n' \
    "$PUBLIC" "$VERSION" "$COMMIT" "$OS" "$ARCH" "$([ "$CUDA" = 1 ] && echo true || echo false)" "$([ "$CUDA" = 1 ] && echo "$CUDA_ARCH" || echo "")" "$CUDA_TOOLKIT" "$([ "$NATIVE" = 1 ] && echo true || echo false)" > "$STAGE/share/boltccl/BUILDINFO.json"

( cd "$WORK" && tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$EPOCH" --format=posix --pax-option=delete=atime,delete=ctime \
      -cf - "$NAME" | gzip -n -9 > "$OUT/$NAME.tar.gz" ) 2>/dev/null || {
    # bsdtar (macOS) has no --sort/--pax-option: use an explicit sorted file list
    # bsdtar records each file's modification time: give every staged file the fixed commit time first
    ( cd "$WORK" && find "$NAME" -exec touch -h -t "$(date -u -r "$EPOCH" +%Y%m%d%H%M.%S)" {} + \
        && find "$NAME" | LC_ALL=C sort | tar -cf - --no-recursion --uid 0 --gid 0 --numeric-owner -T - 2>/dev/null | gzip -n -9 > "$OUT/$NAME.tar.gz" )
}
( cd "$OUT" && { sha256sum "$NAME.tar.gz" 2>/dev/null || shasum -a 256 "$NAME.tar.gz"; } > "$NAME.tar.gz.sha256" )

# ---- verify the ARCHIVE, not the build tree ----
CHECK="$WORK/check"; mkdir -p "$CHECK"; tar -xzf "$OUT/$NAME.tar.gz" -C "$CHECK"
P="$CHECK/$NAME"
for f in include/boltccl/boltccl.h lib/libboltccl.a lib/libboltccl_c.a lib/cmake/BoltCCL/BoltCCLConfig.cmake lib/pkgconfig/boltccl.pc bin/boltccl-info LICENSE README.md; do
    [ -e "$P/$f" ] || { echo "archive is missing $f" >&2; exit 1; }
done
[ "$CUDA" = 0 ] || [ -e "$P/lib/libboltccl_cuda.a" ] || { echo "CUDA archive has no libboltccl_cuda.a" >&2; exit 1; }
if [ "$NATIVE" = 1 ]; then
    # the native transport really is in the archive, and the consumer-facing metadata names its system dependency
    if [ "$OS" = linux ]; then VL=ibverbs; else VL=rdma; fi
    grep -q -- "-l$VL" "$P/lib/pkgconfig/boltccl.pc" || { echo "native archive: boltccl.pc does not name -l$VL" >&2; exit 1; }
    SYMS=$(nm -C "$P/lib/libboltccl.a" 2>/dev/null || true)   # (not piped into grep -q: SIGPIPE would fail under pipefail)
    case "$SYMS" in *thunderbolt_rdma_device_published*) ;; *) echo "native archive: the native transport is not in libboltccl.a" >&2; exit 1 ;; esac
    echo "native verbs: present (consumers link -l$VL)"
else
    SYMS=$(nm -C "$P/lib/libboltccl.a" 2>/dev/null || true)
    case "$SYMS" in *ibv_open_device*) echo "TCP-only archive references the Verbs library" >&2; exit 1 ;; esac
    grep -q -E -- "-l(ibverbs|rdma)" "$P/lib/pkgconfig/boltccl.pc" && { echo "TCP-only archive names a Verbs library in boltccl.pc" >&2; exit 1; }
fi
echo "-- boltccl-info:"; "$P/bin/boltccl-info"; "$P/bin/boltccl-info" --json
if ! "$P/bin/boltccl-info" --json | grep -q "\"public_version\": \"$PUBLIC\", \"package_version\": \"$VERSION\""; then echo "boltccl-info reports a different version than $PUBLIC ($VERSION)" >&2; exit 1; fi
echo "-- layout:"
for e in "$P"/* "$P"/.[!.]*; do [ -e "$e" ] || continue; case "$(basename "$e")" in bin|include|lib|share|LICENSE|README.md) ;; *) echo "unexpected top-level entry: $(basename "$e")" >&2; exit 1 ;; esac; done
ls "$P"
echo "-- dynamic dependencies of bin/boltccl-info:"
if [ "$OS" = linux ]; then DEPS=$(ldd "$P/bin/boltccl-info" | awk '{print $1}' | grep -v '^$'); else DEPS=$(otool -L "$P/bin/boltccl-info" | tail -n +2 | awk '{print $1}'); fi
echo "$DEPS" | sed 's/^/   /'
if echo "$DEPS" | grep -q -i -E 'cudart|boltccl|/tmp/|/home/|/Users/'; then echo "boltccl-info has a forbidden dependency" >&2; exit 1; fi
if [ "$OS" = macos ] && echo "$DEPS" | grep -v -E '^(/usr/lib/|/System/Library/)' | grep -q .; then echo "boltccl-info depends on a library outside the system directories" >&2; exit 1; fi
echo "-- out-of-tree consumers against the extracted archive:"
"$SRC/scripts/check_external_consumer.sh" "$P" | tail -3
"$SRC/scripts/check_c_external_consumer.sh" "$P" | tail -3
if command -v pkg-config >/dev/null; then
    PKG_CONFIG_PATH="$P/lib/pkgconfig" pkg-config --cflags --libs boltccl
    echo 'int main(void){return 0;}' > "$WORK/pc.c"
    # shellcheck disable=SC2046
    cc "$WORK/pc.c" $(PKG_CONFIG_PATH="$P/lib/pkgconfig" pkg-config --cflags boltccl) -o "$WORK/pc" && echo "pkg-config cflags compile ok"
fi
echo "-- private-path scan:"
if grep -r -a -l -E "$SRC|$WORK|/home/|/Users/" "$P" 2>/dev/null; then echo "a build or home path leaked into the archive" >&2; exit 1; fi
echo "clean"
echo "SIZE $(wc -c < "$OUT/$NAME.tar.gz") bytes"
echo "ARCHIVE $OUT/$NAME.tar.gz"
