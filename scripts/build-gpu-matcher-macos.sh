#!/bin/zsh
# Build the Mac-Splat GPU SIFT matcher (native/macsplat-gpu-matcher) into engines/macos/arm64/gpu-matcher/.
# Needs Xcode (xcrun metal, xcrun swiftc). The pipeline uses it only when it is present and its self-test passes;
# otherwise COLMAP's CPU sequential_matcher runs as before.
set -euo pipefail
ROOT=${0:A:h:h}
SRC="$ROOT/native/macsplat-gpu-matcher"
OUT="$ROOT/engines/macos/arm64/gpu-matcher"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir -p "$OUT"
export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-15.0}
xcrun metal -O3 -std=metal3.1 -c "$SRC/match.metal" -o "$TMP/match.air"
xcrun metallib "$TMP/match.air" -o "$OUT/match.metallib"
xcrun swiftc -O -target "arm64-apple-macos$MACOSX_DEPLOYMENT_TARGET" "$SRC/main.swift" -o "$OUT/macsplat-gpu-matcher"
"$OUT/macsplat-gpu-matcher" self-test "$OUT/match.metallib"
(cd "$OUT" && shasum -a 256 macsplat-gpu-matcher match.metallib > SHA256SUMS)
cat "$OUT/SHA256SUMS"
