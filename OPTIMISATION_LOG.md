# Mac-Splat — optimisation log

One entry per meaningful performance change. Numbers are measured on the Apple M5 (10 CPU cores: 4P + 6E, 10-core GPU,
24 GB) unless marked "estimate".

## Baseline (official OOOSplat 0.9.0, `Test.mp4`, 904 frames at 1080p)
Total 9,629.9 s. COLMAP 2,903 s (30%): features 209 s, sequential matching 553 s, incremental mapper 2,080 s.
Geometry preparation 1,706 s, Brush training 4,910 s. Source: `../next-session-plan/splat_benchmark_test_mp4.md`.

## OPT-001 — COLMAP mapper: drop redundant 3D points in global BA (BA policy v6)
- **Problem:** the incremental mapper takes 2,080 s (22% of the run). Global BA dominates its late stage (~451 s for the
  final retriangulation and global BA alone).
- **Root cause (profiled):** Ceres SPARSE_SCHUR spends most of its time building the Schur complement over 222k points ×
  904 cameras. A continuous video gives very long, redundant tracks (mean track length 36).
- **Solution:** pass COLMAP 4.2.1's existing `--Mapper.ba_global_ignore_redundant_points3D 1`. Global BA then optimises
  only the points needed for coverage. No COLMAP code change.
- **Compatibility:** added as a new persisted BA policy **v6** (Cargo feature `sfm-ba-130-pruned-default`, now the
  default). v6 = the v5 ratios + the pruning flag. Saved v1–v5 tasks replay unchanged; `prunes_redundant_points()` is true
  only for v6. CUDA/Caspar routes receive the same mapper flag.
- **Files:** `src-tauri/Cargo.toml`, `src-tauri/src/pipeline/ba_policy.rs`, `src-tauri/src/engines/colmap.rs`
  (`append_ba_schedule` + unit test), `src-tauri/src/pipeline/sfm_native_replay.rs`, `src-tauri/src/tasks/tests.rs`.
- **Benchmark (measured, offline replay, same database):** mapper 1,985.5 s → 1,224.2 s (**−38.3%**). 904/904 registered,
  points 222,067 → 221,884, reprojection error 0.5275 → 0.5291 px, mean pose rotation difference 0.043°. Details:
  `../next-session-plan/benchmarks/2026-12-09_02_colmap_mapper_variants.md`.
- **Known limitations:**
  - Measured on one scene only (indoor/architectural 4K video).
  - Downstream Brush image quality with these poses is NOT VERIFIED (no side-by-side render yet).
- **Full pipeline (measured, benchmark #05):** mapper 2,080 → 1,292 s (−38%), COLMAP total 2,903 → 2,061 s; 904/904
  registered, 221,359 points, pose difference from the baseline 0.050° mean / 0.0025 centre.
- **Decision:** KEEP.

## Rejected — `global_mapper` (GLOMAP) instead of the incremental mapper
6,302 s against 1,985 s (3.2× slower) and a 17 GB peak footprint on this 904-frame sequential graph. Poses are similar
(0.036° mean). Not adopted.

## OPT-002 — Geometry: let MoGe-2 run on the GPU on macOS (worker Dawn-backend fix)
- **Problem:** MoGe-2 depth takes 1,572 s (16% of the baseline) and runs on the CPU execution provider.
- **Root cause:**
  1. Policy: the macOS bundle ships the WebGPU plugin with `autoBind: false`, so the app records
     `platform_gpu_not_validated` and never tries the GPU.
  2. A latent bug: once enabled, the worker passes `dawnBackendType=Metal`, which ORT 1.24 rejects ("Invalid Dawn
     backend type: Metal"; only D3D12/Vulkan are accepted, and Metal is the default on macOS).
- **Solution (step 1, done):** `inference-worker/src/worker/webgpu.rs` omits the `dawnBackendType` option when the
  backend is Metal. Windows (D3D12) and Linux (Vulkan) behaviour is unchanged.
- **Benchmark (measured, 20 frames):** 1.85 → 1.02 s/image (1.8×), peak RSS 6.1 → 0.96 GB, CPU time 167 s → 2 s.
  Depth and normals are equivalent (below 16-bit quantisation; normals 0.004°). Details:
  `../next-session-plan/benchmarks/2026-12-09_03_moge_cpu_vs_metal.md`.
- **Step 2 (done, commit `e6b6a48`):** `autoBind: True` for `macos-aarch64` in `scripts/inference-bundle.py`. The app's
  existing `qualify_bundled_adapter` probe keeps the CPU fallback.
- **Full pipeline (measured, benchmark #05):** `backendVerified` WebGPU on Apple M5. MoGe 1,572 → 627 s (2.5×); geometry
  total 1,706 → 714 s (−58%). Free-space (53 s) and votes (10 s) still run on the CPU (`adapter_unconfirmed`).
- **Decision:** KEEP.

## Rejected — mapper thread count (4) and ITERATIVE_SCHUR global BA
On top of v6: 4 threads took 1,481 s against 1,224 s (+21%). ITERATIVE_SCHUR (dev build patch) was aborted after 55 min
at 641/904 images. The dev source build matches the official build within 4% (1,277 s). See benchmark #04.

## Full-pipeline result (benchmark #05, source `38706cb`)
Total 9,629.9 → 7,400.6 s (−23%, `elapsedMs`). COLMAP −842 s and geometry −992 s. Brush is **not comparable**: upstream
commit `978dc13` (after 0.9.0) changed the splat budget to v3 (k 0.3, cap 1M), giving 841,726 splats instead of 1,124,504.
A fair Brush baseline (a source build without OPT-001/002, or the v2 budget forced) is needed before Brush work.

## OPT-003 — Keep the Mac awake while a generation runs
- **Problem:** long runs pause whenever macOS idle-sleeps. The 0.9.0 baseline took 11,634 s of wall clock for 9,630 s of
  work (about 2,000 s asleep). A later Brush-only run lost 1,136 s to Idle Sleep (`pmset -g log`).
- **Solution:** `src-tauri/src/process/keep_awake.rs`. While a task executes (`tasks/mod.rs`, the single spawn path used
  by the app and the CLI) it holds `/usr/bin/caffeinate -i -s -w <pid>`. That blocks idle sleep, plus system and
  maintenance sleep on AC. It is released on any exit path, and `-w` ends it if the app dies. The display may still
  sleep, and closing the lid still sleeps the Mac.
- **Verified:** unit test (the assertion appears in `pmset -g assertions` and is gone after drop). During the E2E run,
  `caffeinate -i -s -w <splatstudio pid>` held both PreventUserIdleSystemSleep and PreventSystemSleep.
- **Decision:** KEEP. It saves real wall-clock time, not compute time.

## OPT-004 — Brush with native Metal (MSL) kernels
- **Problem:** Brush training is about 60% of the run. The shipped OOOBrush compiles kernels WGSL → naga → MSL.
- **Solution:** rebuild the same pinned OOOBrush commit with `--features brush-cube/metal` (CubeCL emits MSL directly).
  `scripts/build-brush-metal-macos.sh` builds, installs and verifies it. The manifest `runtimeBinarySha256` is pinned to
  it, and the inference bundle was re-prepared because it records the Brush digest.
- **Benchmark (#06, fanless M5 Air, heat-soaked, interleaved):** 3k-step screens 790.0 → 693.2 s (−12.3%, n=3 each,
  spread ≤1.2 s). Full 15k with 113 held-out views: 4,487 → 4,013 s (**−10.6%**), PSNR 32.788 → 32.798, SSIM
  0.93213 → 0.93212, identical splat count and PLY size, peak memory +0.6 GB.
- **Limitation:** requires an Apple7+ GPU (M1 or later) and macOS 15 (Metal 3.2). No fallback binary is shipped.
- **Decision:** KEEP.

## Measurement notes (2026-12-10)
- The benchmark Mac is a **fanless MacBook Air**. The same binary took 540 s cool vs 790 s heat-soaked for 3k steps
  (+46%). Compare variants only interleaved and in the same thermal state.
- Fair Brush baseline: the source pipeline with the v2 budget took 4,827 s vs 4,901 s for the 0.9.0 app. The #05 Brush
  gain came from upstream's splat budget v3, not from Mac-Splat.

## Full pipeline with OPT-001..004 (benchmark #07, 2026-12-10)
- Total `elapsedMs`: 9,629.9 s (official 0.9.0) → 7,400.6 s (#05) → **6,313.8 s** (−34.4% vs official).
- Wall clock: 11,634 → 7,803 → **6,321 s** (−45.7%). Only 7 s fall outside `elapsedMs`, so the keep-awake guard works.
- Brush stage: 4,519.5 → 3,559.8 s. Only about 11% of that is attributable to native Metal (#06, ABAB). The rest is
  thermal variance and is not claimed.
- 904/904 registered, 221,857 points, 840,996 splats, 198.5 MB PLY (same as #05).

## EXP — Shorter Brush schedule (benchmark #08, 2026-12-10)
- 12k steps: −27.7% Brush time, −0.25 dB PSNR, −0.0035 SSIM. 10k steps: −39.2%, −0.37 dB, −0.0058.
- **Decision:** NOT ADOPTED as a default. This is a quality trade-off, already exposed by the Fast/Balanced/High
  presets. Next Brush gains must come from lowering per-step cost (~0.31 s/step at the cap).
- Found during the run: on battery, a user- or lid-initiated sleep still pauses runs, and `caffeinate -s` only applies
  on AC. This is documented as an OPT-003 limitation.

## OPT-005 — Cheaper Brush geometry supervision (benchmark #09)
- **Problem (measured at the splat cap):** the MoGe-2 geometry losses make each Brush step about 2.7× more expensive
  (≈0.35 vs ≈0.13 s/step). Approximate cost per loss: depth distortion ≈0.14 s, free space ≈0.10 s, orientation
  ≈0.07 s. Depth distortion and free space each do an extra full-resolution forward and backward render. Free space
  reads only every 4th pixel of its render.
- **Change:** `scripts/patches/ooobrush/0001-strided-geometry-renders.patch`.
  - Free space renders at 1/4 resolution, sampling exactly the same pixel centres.
  - Depth distortion averages over the same stride-4 grid by default. This approximates the original full-pixel mean;
    `MACSPLAT_FULL_RES_DISTORTION=1` restores the full-resolution render.
  - `build-brush-metal-macos.sh` applies the patch. The runtime pin is `39d5be5f…`.
- **Tools:** `next-session-plan/benchmarks/run_brush_atcap.sh` (a minutes-long steady-state run at the cap) and
  `cubecl_profile_summary.py` (per-kernel GPU time from `CUBECL_DEBUG_OPTION=profile`).
- **Benchmark (per step at the cap, ABAB):** 0.345 s → 0.276 s with free space strided → **0.213 s** with both
  strided (−38%).
- **Benchmark (full 15k, 113 held-out views):** 4,013 s → **3,197 s (−20.3%)**. PSNR 32.798 → 32.820, SSIM
  0.93212 → 0.93223. Splat count and PLY size are identical. With free space strided only: 3,670 s, 32.810.
- **Decision:** KEEP both.
- **End to end (#10):** 6,313.8 s → **5,413.5 s (−14.3%)** against #07, and −43.8% against official 0.9.0 (wall
  clock −53.4%). Brush 3,559.8 → 2,431.3 s. 904/904 registered, 841,301 splats. COLMAP feature extraction and
  matching ran 35–44% slower in this run although the patch doesn't touch them. The likely causes are heat and the
  viewer being open; neither is verified.

## EXP — Opacity-only free-space backward (benchmark #11): REJECTED
- **Finding:** burn's `detach()` keeps `require_grad`, so the free-space render computed and then discarded transform
  and SH gradients on every step.
- **Change:** `rejected/0002` turns that off and adds an opacity-only `project_backwards` variant. Opacity gradients
  are bit-identical (new test).
- **Result:** ABAB against the shipped pin gave 0.2000 → 0.1971 s/step (−1.4%), within noise. Not adopted.
- **Context:** with geometry on, the two strided renders still cost ≈0.078 s of a ≈0.200 s step at the cap (free
  space 0.035, distortion 0.043). The next options are merging them into one pass, or running geometry every other
  step; both need quality checks.

## EXP — Run MoGe-2 on raw frames during COLMAP (benchmark #12): NOT IMPLEMENTED
- **Idea:** start MoGe-2 while COLMAP runs, to hide its ≈690 s.
- **Blocker:** MoGe's input is the undistorted image, which depends on the mapper's distortion estimate. Maps from raw
  frames warped afterwards differ by 0.81% depth and 2.9° median normals. That is 6–9× the noise floor (0.09%, 0.45°).
- **Decision:** not adopted without a training-quality check.

## OPT-006 — Metal GPU SIFT matcher (benchmarks #13, #14)
- **Problem:** COLMAP 4.2.1 on macOS has no GPU matching. `sequential_matcher` took 706.5 s in #10. Of its busy CPU
  time, 73% went to descriptor nearest-neighbour search (faiss + BLAS) and 20% to geometric verification.
- **Change:** `native/macsplat-gpu-matcher`, a Swift and Metal tool.
  - It reproduces COLMAP's sequential pairs exactly: quadratic overlap plus vocab-tree loop detection, via
    `colmap vocab_tree_retriever`.
  - It matches on the GPU with exact COLMAP brute-force semantics. The fp16 inputs are exact and the fp32 sums exact.
  - Then `colmap geometric_verifier` runs.
  - It's wired in `engines/gpu_matcher.rs` with a self-test gate, an opt-out (`MACSPLAT_GPU_MATCHER=0`), and a CPU
    fallback that clears partial output first.
- **Kernel:** v3 holds Aᵀ in registers and streams B untransposed, with fully unrolled loops; 18.5 ms per pair. The
  v1 tile kernel took 33.6 ms; v2 spilled registers at 76.7 ms.
- **Benchmark (#13, the #10 project):** retrieval 59 s + GPU match 221 s + verify 72 s = 352 s, against 706.5 s
  (−50%).
  - 904/904 registered, points 222,834 vs 222,247.
  - Rotation difference: median 0.004°, max 0.011°. Position difference: max 0.013% of scene extent.
- **E2E (#14, in the app, on battery):** matching 715.8 → 355.2 s (−50.4%), total 5,413.5 → 5,037.6 s (−6.9%;
  −47.7% vs official). 904/904 registered, points 222,859; poses within 0.026° and 0.029% of extent of #10.
- **Decision:** KEEP.

## OPT-006b — GPU matcher: single-pass cross-check and retrieval overlap (benchmark #16)
- **Single pass:** `top2_rows_cols_v4` + `reduce_cols` give both match directions from one A·Bᵀ pass. Per-simdgroup
  column partials are merged by a small reduce kernel. GPU matching 216.6 → 137.7 s (−36%).
- **Overlap:** `vocab_tree_retriever` runs while the GPU matches the sequential pairs (`match ... --wait`, marker
  files). Retrieval + matching 278 → 155 s wall.
- **Check:** `matches` blobs are byte-identical to #14 for all 11,393 pairs, in both modes. The self-test covers
  both directions.
- **Decision:** KEEP.

## EXP — Stream feature extraction into the GPU matcher (benchmark #16 C): REJECTED
- 8 extraction chunks with the matcher loading each one as it finishes: extraction + matching 342 → 374 s (slower).
  CPU SIFT ran 40% slower while the GPU was busy; the likely cause is the shared power budget of this fanless M5.
  Chunking also changes image IDs.
  Code kept outside the repo in `bench-work/rejected-streaming-extraction/`.

## OPT-007 — Alternate the two Brush geometry losses (benchmark #15)
- **Change:** `scripts/patches/ooobrush/0003-alternate-geometry-losses.patch`. Depth distortion runs on even steps
  and free space on odd steps, each at 2× weight. The expected loss is unchanged and each step needs one geometry
  render instead of two. `MACSPLAT_GEOMETRY_EVERY_STEP=1` restores the old behaviour.
- **Speed (ABAB at the cap):** 0.2093 → 0.1782 s/step (−14.9%).
- **Quality (15k, 113 held-out views):** PSNR 32.820 → 32.829, SSIM 0.93223 → 0.93235.
- **Decision:** KEEP.

## OPT-008 — Mapper BA policy v7: fewer global BAs and refinements (benchmark #17)
- **Problem:** in #14, 735 of the mapper's 1,213 s went to 24 global BAs, mostly the last five (430+ frames).
- **Change:** BA policy v7 (`sfm-ba-150-pruned-fast-default`):
  - global BA growth ratios 1.30 → 1.50;
  - `--Mapper.ba_global_max_refinements 2` (was the default 5);
  - redundant-point pruning kept from v6.
  - Saved v1–v6 tasks keep their own settings.
- **Replay on #14's database:** 1,286 → 864 s (−32.8%). 904/904 registered, 224,121 vs 222,859 points, reprojection
  error 0.5317 → 0.5305 px, pose difference max 0.143° / 0.20% of scene extent.
  - 2 refinements alone: −24.3%, max 0.050° / 0.067%.
  - Ratio 1.50 alone: −15.7%.
- **E2E (#18):** mapper stage 1,229.9 → 897.6 s in the app; poses within 0.067° of #14.
- **PSNR gate (#18):** 15k held-out PSNR 32.809 (v6 dataset) vs 32.787 (v7 dataset), −0.022 dB; SSIM 0.93226 vs
  0.93211. Inside the preset 0.03 dB gate.
- **Decision:** KEEP.

## OPT-009 — Free-space and vote kernels on all CPU cores (benchmark #19 A)
- **Problem:** on macOS the geometry-compute GPU path is gated off (Windows/Vulkan only), so free-space maps run on
  the single-threaded CPU reference: 52.5 s in #18.
- **Change:** `inference-worker/src/geometry_schedule.rs`. `Cpu::free` (per pixel) and `Cpu::vote` (per Gaussian) run
  in 4,096-item chunks on all cores through a `par_chunks` helper. Each item does exactly the same work in the same
  order.
- **Check:** new ignored replay test `replay_cpu_free_space_and_votes` on #18's project. ABAB: free space
  62.4 → 35.0 s (−44%). All 904 maps and `votes.bin` were byte-identical in every run. Votes did not change (their time is
  elsewhere). `cargo test --lib` 1215 passed.
- **Decision:** KEEP.

## EXP — Pipeline the MoGe-2 worker (benchmark #19 B): REJECTED
- Prefetch/decode, inference and write/publish on three threads. Maps byte-identical (150/150).
- No gain (96.5 vs 96.2 s per 150 images): only about 35 ms per image is outside inference. One pipelined run
  stalled 942 s with no cause found. The code was reverted; the diff is in `bench-work/rejected-moge-pipeline/`.

## EXP — Brush orientation loss on alternate steps (benchmark #19 C, patch 0004): REJECTED
- ABAB at the cap: 0.1349 / 0.1642 s/step every step vs 0.1453 / 0.1642 alternating. No speed-up, so no quality run.
  The patch is kept in `scripts/patches/ooobrush/rejected/`.

## OPT-010 — One local-BA refinement pass per image (BA policy v8, benchmark #21)
- **Problem:** after v7 the mapper still took about 880 s. Only 395 s was global BA; the rest was per-image registration,
  triangulation and local BA, which COLMAP repeats up to twice while observations keep changing.
- **Change:** `pipeline/ba_policy.rs` `VERSION` 8 with `local_max_refinements(Some(8)) = "1"`; `engines/colmap.rs` appends
  `--Mapper.ba_local_max_refinements 1`; default feature `sfm-ba-150-pruned-fast-local-default`. Saved v1–v7 tasks keep
  their own flags. `cargo test --lib` 1215 passed.
- **Replay (#21):** mapper 864.1 → 650.9 s (−24.7%); 904/904; reprojection error 0.5305 → 0.5290 px; poses within 0.022°.
  Rejected in the same round: multithreading threshold 5000 (+4.8%, identical output) and global ratio 2.0 (+131%).
- **E2E (#21):** mapper 898.6 → 664.9 s; total 4,293.0 → 4,078.4 s (−5.0%); poses within 0.050° of #20.
- **PSNR gate:** 15k held-out PSNR 32.831 (v8) vs 32.787 (v7) and 32.809 (v6); SSIM 0.93249.
- **Decision:** KEEP.

## EXP — Brush per-step cost at the cap; selective Adam upper bound (benchmark #22): NO CHANGE
- 78% of Brush time in E2E #21 is spent at the splat cap (~0.161 s/step from step ~4,500).
- The CubeCL profile lumps neighbouring kernels on Metal (also with `CUBECL_WGPU_MAX_TASKS=1`), and `xctrace` only
  times command buffers, so there is no trustworthy per-kernel breakdown.
- Skipping the whole SH Adam step (debug build): 0.1819 → 0.1931 s/step, no gain. Selective Adam is rejected unbuilt.
- The rasteriser already has opacity-aware extents, the StopThePop tile test and per-splat atomics.
- Remaining levers (splat budget, steps, resolution) trade quality and need a user decision.

## EXP — Brush splat budget vs time and quality (benchmark #23): NOT ADOPTED (user decision)
- 15k steps, res 1873, held-out eval every 8th image, #21 dataset, shipped pin.
- Results per cap:

  | Cap | Brush time | 15k PSNR |
  |---|---:|---:|
  | 844,255 (app) | 2,170 s | 32.392 |
  | 633,191 | 1,940 s | 31.893 |
  | 422,128 | 1,704 s | 31.049 |

- About −11% Brush time per −25% of the cap, at a cost of ~0.5 dB. No change; a quality trade-off is for the user to decide.

## EXP — MoGe-2 static/fp16/CoreML (benchmark #24): NOT ADOPTED
- **Static shapes + Slice/Concat pad rewrite:** output-identical in the worker; about −2.5% speed, within noise.
- **CoreML EP:** fp32 runs on the CPU (~1 s/image); fp16 on the ANE takes 931 ms/image (slower than WebGPU). REJECTED.
- **WebGPU fp16:** 425–434 vs 586–630 ms/image.
  - With all ops in fp16, depth differs by 0.54% median and 17% p99, normals by 1.1°.
  - Keeping LayerNorm/Softmax/Exp/Erf in fp32 (`make_fp16m.py`), at the same speed: depth 0.53% median / 2.0% p99,
    normals 0.45° (noise floor).
  - The residual comes from the encoder matmuls.
- Mixed fp16 would cut MoGe time by about 27% (~−150 s per project); it needs the user's decision and a PSNR gate.

## OPT-011 — MoGe-2 mixed-precision (fp16) graph on macOS (benchmarks #24, #25)
- **Problem:** MoGe-2 took ~600 s (15%) per 904-image project on WebGPU/Metal in fp32.
- **Change:**
  - `inference-bundle.py prepare` converts the official graph with `scripts/moge2-mixed-fp16.py` in a throwaway venv
    built only from hash-pinned wheels (`--no-index`). The output is byte-deterministic and pinned at `23a70bd4…`
    (212 MB) under `conversions.macos-aarch64` in `engines/inference-runtime.json`.
  - `MOGE2_SHA256` is per target. Windows and Linux keep the official graph.
  - The image data path runs in fp16. Shape arithmetic, the LayerNorm parts, Softmax/Exp/Erf and the mask tail stay fp32.
  - The script works around three onnxconverter-common 1.16 defects: subgraph outer-scope renames, cast ordering, and
    output retyping.
- **Worker ABAB (150 images, AC):** 576/632 → 462/508 ms/image (−20%).
- **Maps vs the official graph:** depth 0.53% median (p99 2.1%), normals 0.449° (noise floor 0.45°).
- **E2E (#25):**
  - MoGe stage 617.3 → 557.9 s and prediction median 641 → 542 ms, on a hot, charging machine. The unchanged stages
    ran 8–29% slower than in #21, so the total (4,523 s) is not comparable.
  - 15k PSNR 32.841 vs 32.831 (#21). **PASS.**
- **Decision:** KEEP. The user approved the trade-off subject to the PSNR gate.

## OPT-012 — MoGe-2 on raw frames beside the COLMAP mapper (benchmarks #26, #27, #28)
- **Idea:** MoGe-2 needs the undistorted images, so it waited for the mapper while the GPU sat idle. It now runs on the
  raw frames during mapping (`Moge2Raw`, cache `work/moge-prefetch`). The geometry stage then recovers each depth shift
  with the raw SIMPLE_RADIAL camera and resamples the maps into the undistorted grid (`rawSource`).
- **Applies only when:**
  - there is a single SIMPLE_RADIAL camera with |k| ≤ 0.05;
  - there is no ERP and no alpha, and depth is enabled;
  - the raw frames have the camera's size, the focal length is unchanged, and the images were undistorted.
- Anything else keeps the original path, and a failed prefetch only means the stage computes the maps itself.
- **Quality (#26, #27):**
  - Maps: depth 0.76%, normals 2.9° vs the undistorted-input maps.
  - 15k PSNR: 32.829 (offline) and 32.832 (shipped, #27) vs 32.841. **PASS.**
- **Placement (#27 → #28):**
  - During SIFT extraction (CPU), feature extraction ran 2.8× slower (213 → 594 s). The worker uses ≈ 1.6 cores, on a
    fanless machine.
  - Starting when the mapper starts instead: extraction 206 s; prefetch 904 frames in 494 s; mapper 922 s vs 857 s
    (#25, ≈ +65 s, within run variance).
- **E2E (#28):**
  - MoGe + calibration + free space 635 → 134 s.
  - Wall 4,532 → 3,690 s. About 430 s of that is attributable; Brush also ran 380 s faster because the machine was
    cooler (thermal, not this change).
- **Decision:** KEEP. The user chose this option; the PSNR gate passed.
- **Correction (#30, clean overnight ABAB, 2026-12-12):** the measured saving is **−93 s wall (−2.3%)**, not −430 s.
  - Geometry before Brush: 554 → 135 s (−419 s).
  - The mapper slows down while the prefetch runs: 718 → 963 s (+245 s, the same in both pairs). #28's "≤ 65 s"
    compared runs across sessions.
  - Still KEEP.
  - #31: background QoS for the prefetch is NOT ADOPTED. The mapper ran 699 s alone, 932 s with the prefetch and
    899 s with the prefetch at background QoS, and the prefetch took 480 → 666 s. The slowdown comes from shared SoC
    power and bandwidth, not CPU scheduling.

## OPT-013 — Brush geometry losses once every 3 steps (patch 0005; benchmarks #32, #33)
- **Idea:** generalise patch 0003's alternation to a period. Distortion runs on step%3 == 0 and free space on
  step%3 == 1, each at 3× weight; steps with step%3 == 2 render no geometry. The expected loss is unchanged.
- **Speed (#32, ABAB at the cap):**
  - Pin 0.1730 s/step; P3 0.1585 (−8.4%); P4 0.1503 (−13.1%).
  - The new shipped pin `99b4a5e7…` measured 0.1592.
- **Quality (#33):**
  - 15k held-out PSNR: P3 32.853, P4 32.816, pin 32.796 (today) / 32.832 (#27).
  - New geometry gate (`next-session-plan/benchmarks/depth_vs_sparse.py`): Brush `export-depth` vs the COLMAP sparse
    points. Pin: median 2.151 / 2.147%, floaters (>10% in front) 0.683 / 0.682%. P3: 2.151%, 0.690%. P4: 2.177%,
    0.749%.
- **Decision:** ADOPT P3. P4 was first rejected for ~10% more floaters.
- **Correction (#36):** the P4 repeat gave 0.680% floaters, the same as the pin, so the first result was noise (±0.035
  points run to run). P3, P4, D3F6 and D6F3 are all equal in quality, and the choice is made by speed (#37). The geometry
  gate now needs ≥ 2 runs per arm.
- **Expected E2E:** ≈ −150 s; NOT VERIFIED until the next E2E.
- **Update (2026-12-13, user decision): period 4 shipped** (pin `b5a8ae4f…`).
  - #37 (a one-session interleaved test): P4 −4.1% vs P3 at the cap. Per-loss periods D3F6/D6F3 gave no gain;
    #35's −14.7% was a cross-session artefact.
  - #38 adds P3 run 2 and P4 run 3. Means: PSNR P4 32.824 (3 runs) vs P3 32.841 (2) vs old pin 32.814 (2); floaters
    0.720 / 0.703 / 0.683%; median depth error 2.150 / 2.096 / 2.149%. All are within run-to-run noise (±0.035–0.06
    points per run).

