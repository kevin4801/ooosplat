# Mac-Splat patches to OOOBrush

These patches apply on top of the pinned OOOBrush commit in `engines/manifest.macos.json` (`brushCommit`).
`scripts/build-brush-metal-macos.sh` applies every `*.patch` here in name order, on a pristine checkout. Add a patch
only after it passes the benchmark rules: back-to-back (ABAB) timing, plus a full 15k run with held-out PSNR/SSIM against the reference.

| Patch | What | Status |
|---|---|---|
| `0001-strided-geometry-renders.patch` | Free-space and depth-distortion losses render at 1/4 resolution on the stride-4 geometry grid (`strided_camera`, unit-tested pixel-centre match). `MACSPLAT_FULL_RES_DISTORTION=1` restores the full-resolution distortion render. | ADOPTED: Brush 15k −20.3% at equal PSNR/SSIM (benchmark #09) |
| `0003-alternate-geometry-losses.patch` (applies on top of 0001) | When both the depth-distortion and free-space losses are active, each step evaluates only one of them, alternating, at twice its weight. The two-step expected loss is unchanged and each step needs one geometry render instead of two. `MACSPLAT_GEOMETRY_EVERY_STEP=1` restores both on every step. Unit test `distortion_and_free_space_alternate_at_double_weight`. | ADOPTED: −15% s/step at the cap (ABAB); 15k held-out PSNR 32.829 vs 32.820, SSIM 0.93235 vs 0.93223 (benchmark #15) |
| `0005-geometry-loss-period-3.patch` (applies on top of 0003) | Distortion and free space each run once every 3 steps at 3× weight (phase 0 and phase 1; phase 2 renders no geometry), so the expected loss is unchanged. `GEOMETRY_LOSS_PERIOD = 3`; `MACSPLAT_GEOMETRY_EVERY_STEP=1` still restores every step. Unit test `distortion_and_free_space_run_once_per_period_at_scaled_weight`. | ADOPTED: −8.4% s/step at the cap (ABAB, #32); 15k PSNR 32.853 vs 32.796/32.832, SSIM 0.93254; depth vs COLMAP points: median 2.151% (same as pin), floaters 0.690% vs 0.683% (#33). Period 4 was −13.1%. It was first rejected for +10% floaters, but #36's repeat showed that was noise; under re-evaluation in #37 (`rejected/0005-geometry-loss-period-env-experiment.patch`, env-var experiment build). |
| `rejected/0002-opacity-only-free-space-backward.patch` (applies on top of 0001; not built) | Free-space render clears `require_grad` on its detached transforms, and `project_backwards` gets an opacity-only variant that skips the transform and SH gradients. Opacity gradients are bit-identical (`tests/opacity_only.rs`). | REJECTED: −1.4% at the cap, within noise (benchmark #11) |
| `rejected/0004-alternate-orientation-loss.patch` (applies on top of 0003; not built) | Orientation loss on odd steps only at 2× weight, so even steps skip the depth and normal channels of the main render. `MACSPLAT_ORIENTATION_EVERY_STEP=1` restores every step. brush-train 16/16. | REJECTED: no speed-up at the cap (ABAB 0.1349/0.1642 every step vs 0.1453/0.1642 alternating, benchmark #19) |

`rejected/` holds patches kept for reference. The build script only reads `*.patch` in this directory, so it doesn't
apply them.

To apply a patch by hand:

```sh
git -C .cache/engines/ooobrush-src apply ../../../scripts/patches/ooobrush/0001-strided-geometry-renders.patch
```
