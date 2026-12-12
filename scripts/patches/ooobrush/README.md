# Mac-Splat patches to OOOBrush

These patches apply on top of the pinned OOOBrush commit in `engines/manifest.macos.json` (`brushCommit`).
`scripts/build-brush-metal-macos.sh` applies every `*.patch` here in name order, on a pristine checkout. Add a patch
only after it passes the benchmark rules: back-to-back (ABAB) timing, plus a full 15k run with held-out PSNR/SSIM against the reference.

| Patch | What | Status |
|---|---|---|
| `0001-strided-geometry-renders.patch` | Free-space and depth-distortion losses render at 1/4 resolution on the stride-4 geometry grid (`strided_camera`, unit-tested pixel-centre match). `MACSPLAT_FULL_RES_DISTORTION=1` restores the full-resolution distortion render. | ADOPTED: Brush 15k −20.3% at equal PSNR/SSIM (benchmark #09) |
| `0003-alternate-geometry-losses.patch` (applies on top of 0001) | When both the depth-distortion and free-space losses are active, each step evaluates only one of them, alternating, at twice its weight. The two-step expected loss is unchanged and each step needs one geometry render instead of two. `MACSPLAT_GEOMETRY_EVERY_STEP=1` restores both on every step. Unit test `distortion_and_free_space_alternate_at_double_weight`. | ADOPTED: −15% s/step at the cap (ABAB); 15k held-out PSNR 32.829 vs 32.820, SSIM 0.93235 vs 0.93223 (benchmark #15) |
| `0005-geometry-loss-period.patch` (applies on top of 0003) | Distortion and free space each run once every 4 steps at 4× weight (phase 0 and phase 1; phases 2 and 3 render no geometry), so the expected loss is unchanged. `GEOMETRY_LOSS_PERIOD = 4`; `MACSPLAT_GEOMETRY_EVERY_STEP=1` still restores every step. Unit test `distortion_and_free_space_run_once_per_period_at_scaled_weight`. | ADOPTED (user decision 2026-12-13, pin `b5a8ae4f`). At the cap: −13.1% vs period 2 (#32), −4.1% vs period 3 (#37, same session). Quality over 3 runs: 15k PSNR mean 32.824 (period 3: 32.841 over 2 runs; old pin 32.814); floaters 0.720% vs 0.703% / 0.683%; median depth error 2.150% vs 2.096% / 2.149%, all within run-to-run noise (#36, #38). Period 3 shipped briefly as pin `99b4a5e7`; per-loss periods (D3F6/D6F3, #35) gave no gain in a one-session test (#37). |
| `rejected/0002-opacity-only-free-space-backward.patch` (applies on top of 0001; not built) | Free-space render clears `require_grad` on its detached transforms, and `project_backwards` gets an opacity-only variant that skips the transform and SH gradients. Opacity gradients are bit-identical (`tests/opacity_only.rs`). | REJECTED: −1.4% at the cap, within noise (benchmark #11) |
| `rejected/0004-alternate-orientation-loss.patch` (applies on top of 0003; not built) | Orientation loss on odd steps only at 2× weight, so even steps skip the depth and normal channels of the main render. `MACSPLAT_ORIENTATION_EVERY_STEP=1` restores every step. brush-train 16/16. | REJECTED: no speed-up at the cap (ABAB 0.1349/0.1642 every step vs 0.1453/0.1642 alternating, benchmark #19) |

`rejected/` holds patches kept for reference. The build script only reads `*.patch` in this directory, so it doesn't
apply them.

To apply a patch by hand:

```sh
git -C .cache/engines/ooobrush-src apply ../../../scripts/patches/ooobrush/0001-strided-geometry-renders.patch
```
