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
  - Downstream Brush quality with these poses is NOT VERIFIED (needs a full source-build run).
  - The end-to-end saving of ~761 s is an estimate from this stage alone.
- **Decision:** KEEP, pending the full-pipeline run.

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
- **Step 2 (pending):** set `autoBind: True` for `macos-aarch64` in `scripts/inference-bundle.py`, rebuild the inference
  bundle and run the full pipeline. The app's existing `qualify_bundled_adapter` probe keeps the CPU fallback.
- **Decision:** KEEP the worker fix. Turn on auto-bind after the full-pipeline run.

## Rejected — mapper thread count (4) and ITERATIVE_SCHUR global BA
On top of v6: 4 threads took 1,481 s against 1,224 s (+21%). ITERATIVE_SCHUR (dev build patch) was aborted after 55 min
at 641/904 images. The dev source build matches the official build within 4% (1,277 s). See benchmark #04.
