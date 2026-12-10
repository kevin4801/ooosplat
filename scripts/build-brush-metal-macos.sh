#!/bin/zsh
# Mac-Splat: build OOOBrush (same pinned commit as the upstream release) with native Metal (MSL) kernels and
# install it as engines/macos/arm64/bin/brush_app.
#
# Why: CubeCL then compiles kernels straight to MSL instead of WGSL -> naga -> MSL. Measured on an M5 MacBook Air
# (benchmark 2026-12-10_06): Brush 15k steps 4,487 s -> 4,013 s (-10.6%), held-out PSNR/SSIM unchanged.
# It then applies the Mac-Splat patches in scripts/patches/ooobrush/*.patch in name order (see the README there);
# 0001 renders the free-space and depth-distortion losses on the stride-4 geometry grid (benchmark #09: Brush 15k
# 4,013 s -> 3,197 s, held-out PSNR/SSIM unchanged).
# Requires an Apple7+ GPU (M1 or newer) and the Metal 3.2 compiler (macOS 15). Upstream keeps the feature opt-in
# only because CI runners have paravirtual GPUs.
#
# Run after the normal engine setup (which installs the upstream binary). The manifest's runtimeBinarySha256 pins the
# binary this script produces, so rebuilding with a different toolchain or flags requires updating that pin.
# Usage: scripts/build-brush-metal-macos.sh [--toolchain-bin <dir>]
set -euo pipefail
cd "${0:A:h:h}"
[[ "$(uname -s)/$(uname -m)" == Darwin/arm64 ]] || { echo "Apple Silicon macOS only" >&2; exit 1; }
if [[ "${1:-}" == --toolchain-bin ]]; then export PATH="$2:$PATH"; fi

COMMIT=$(node -e 'import("./scripts/brush-runtime.mjs").then(m=>console.log(m.brushCommit))')
ROOT=engines/macos/arm64
SRC=.cache/engines/ooobrush-src
[[ -x $ROOT/bin/brush_app && -f $ROOT/licenses/OOOBrush/INSTALL-INFO.json ]] \
  || { echo "Install the upstream engines first (npm run setup:engines:macos or copy from the app)" >&2; exit 1; }

if [[ ! -d $SRC/.git ]]; then
  mkdir -p "${SRC:h}"
  git clone --quiet https://github.com/ooolabdev/OOOBrush.git "$SRC"
fi
git -C "$SRC" fetch --quiet origin "$COMMIT" 2>/dev/null || true
git -C "$SRC" checkout --quiet --force --detach "$COMMIT"
[[ "$(git -C "$SRC" rev-parse HEAD)" == "$COMMIT" ]] || { echo "OOOBrush checkout is not $COMMIT" >&2; exit 1; }
# Start from the pristine commit (the clone is a build cache), then apply the Mac-Splat patches in order.
git -C "$SRC" reset --quiet --hard "$COMMIT"
for patch in scripts/patches/ooobrush/*.patch(N); do
  git -C "$SRC" apply --whitespace=nowarn "${patch:A}" || { echo "Patch failed: $patch" >&2; exit 1; }
  echo "Applied ${patch:t}"
done

# Reproducible-ish: strip the builder's home path from panic strings; target the app's minimum macOS.
export MACOSX_DEPLOYMENT_TARGET=15.0
export RUSTFLAGS="--remap-path-prefix=$HOME=/build"
(cd "$SRC" && caffeinate -i cargo build --release --locked -p brush-cli -p brush-cube --features brush-cube/metal)

BIN="$SRC/target/release/brush-cli"
[[ "$("$BIN" --version)" == "brush-cli 1.0.0" ]] || { echo "unexpected brush-cli version" >&2; exit 1; }
SHA=$(shasum -a 256 "$BIN" | cut -d' ' -f1)
install -m 0755 "$BIN" "$ROOT/bin/brush_app"

node - "$ROOT" "$SHA" <<'EOF'
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const [root, sha] = process.argv.slice(2);
const infoPath = path.join(root, "licenses/OOOBrush/INSTALL-INFO.json");
const info = JSON.parse(fs.readFileSync(infoPath, "utf8"));
info.runtimeBinarySha256 = sha;
info.note = "Mac-Splat: brush-cli rebuilt from the pinned commit with --features brush-cube/metal (native MSL kernels) "
  + "plus scripts/patches/ooobrush/*.patch, installed as bin/brush_app; binarySha256 remains the upstream release binary. Viewer excluded.";
fs.writeFileSync(infoPath, JSON.stringify(info, null, 2) + "\n");
const sums = path.join(root, "SHA256SUMS");
const hash = f => crypto.createHash("sha256").update(fs.readFileSync(path.join(root, f))).digest("hex");
const lines = fs.readFileSync(sums, "utf8").trim().split("\n").map(line => {
  const file = line.replace(/^[a-f0-9]{64}\s+\*?/i, "");
  return ["bin/brush_app", "licenses/OOOBrush/INSTALL-INFO.json"].includes(file) ? `${hash(file)}  ${file}` : line;
});
fs.writeFileSync(sums, lines.join("\n") + "\n");
EOF

MANIFEST_SHA=$(node -e 'const m=require("./engines/manifest.macos.json");console.log(m.engines.find(e=>e.name==="Brush").runtimeBinarySha256.toLowerCase())')
if [[ "$MANIFEST_SHA" != "$SHA" ]]; then
  echo "Built brush_app $SHA does not match engines/manifest.macos.json runtimeBinarySha256 $MANIFEST_SHA." >&2
  echo "If this build is intended, update the pin (and scripts/brush-runtime.test.mjs) after benchmarking it." >&2
  exit 3
fi
OOOSPLAT_ENGINE_BUILD_VERIFY=1 OOOSPLAT_MACOS_ENGINE_ARCHIVE=local node scripts/brush-runtime.mjs verify-macos-bundle macos "$ROOT"
echo "Installed native-Metal brush_app $SHA"
