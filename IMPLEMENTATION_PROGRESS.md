# Mac-Splat — implementation progress

Unofficial, modified fork of OOOSplat 0.9.0 (Apache-2.0, ooolabdev). Working branch `macsplat/work`, based on upstream commit `978dc13`.
Plan: `../next-session-plan/` (outside this repo). Benchmarks: `../next-session-plan/benchmarks/`.

Statuses: NOT STARTED · IN PROGRESS · PASS · FAIL · BLOCKED · NOT VERIFIED

## Decisions (user, 2026-12-09)
- Bundle id `studio.ooo.splat` is kept for now. Only the names users see get rebranded; any migration is a later, separate change.
- Telemetry and diagnostics endpoints will be disabled during the rebrand (both currently point to `https://www.ooolab.cn/api/telemetry/event`).
- Icon: a self-generated placeholder "MS" icon. The trademark policy does not allow reusing the OOOSplat logo or icons.
- Session 1 scope: repository audit and COLMAP tuning. The rebrand is deferred.

## Tasks
| ID | Task | Status | Files Changed | Tests | Result |
|---|---|---|---|---|---|
| 001 | Repository audit (COLMAP path) | IN PROGRESS | — | — | See "Audit notes" |
| 002 | Baseline testing | IN PROGRESS | — | see below | E2E baseline run done in official app (2 h 40 m); unit tests pending |
| 003 | Rebranding: application UI | NOT STARTED | | | deferred (user) |
| 004 | Rebranding: metadata | NOT STARTED | | | |
| 005 | Rebranding: documentation | NOT STARTED | | | |
| 006 | Backward compatibility | NOT STARTED | | | |
| 007 | COLMAP CPU optimisation | PASS | Cargo.toml, ba_policy.rs, colmap.rs, sfm_native_replay.rs, tasks/tests.rs | cargo test --lib: 1212 pass / 0 fail / 62 ignored | OPT-001 v6: mapper −38%. Rejected: global_mapper (3.2× slower), 4 threads (+21%), ITERATIVE_SCHUR (aborted). Full pipeline PASS (#05): mapper 1,292 s, 904/904, 0.050° vs baseline |
| 008 | COLMAP Metal investigation | IN PROGRESS | — | — | Desk review of byplay-io/colmap-metal done (see below); build and quality test NOT VERIFIED |
| 009 | COLMAP Metal implementation | NOT STARTED | | | |
| 010 | Brush Metal optimisation | PASS | scripts/build-brush-metal-macos.sh, engines/manifest.macos.json, scripts/brush-runtime.test.mjs, src-tauri/src/engines/brush.rs | brush-runtime tests 18/18; cargo test --lib 1213/0/62 | OPT-004 native-Metal Brush −10.6% at equal PSNR/SSIM (#06). Full pipeline #07 PASS: 6,313.8 s total (−34.4% vs official), Brush stage 3,559.8 s |
| 011 | Unified memory optimisation | NOT STARTED | | | |
| 020 | Keep Mac awake during generation | PASS | src-tauri/src/process/keep_awake.rs, process/mod.rs, tasks/mod.rs | keep_awake unit test; assertion seen live during E2E | OPT-003: removes idle-sleep pauses (~1,100–2,000 s of wall clock per run measured) |
| 021 | Cheaper Brush geometry supervision (OPT-005) | PASS | scripts/patches/ooobrush/0001-strided-geometry-renders.patch, scripts/build-brush-metal-macos.sh, engines/manifest.macos.json, scripts/brush-runtime.test.mjs, src-tauri/src/engines/brush.rs | brush-train 14/14; brush-runtime 18/18; cargo --lib 1213/0; health ready | Brush 15k −20.3% at equal PSNR/SSIM (#09). Full pipeline #10: 5,413.5 s, −14.3% vs #07, −43.8% vs official; Brush −31.7% |
| 022 | Metal GPU SIFT matcher for sequential matching (OPT-006) | PASS (stage #13 and full pipeline #14) | native/macsplat-gpu-matcher/, scripts/build-gpu-matcher-macos.sh, src-tauri/src/engines/gpu_matcher.rs, src-tauri/src/engines/colmap.rs, src-tauri/tauri.macos.conf.json, package.json | self-test exact vs CPU; identical pairs (11,393/11,393); cargo --lib 1215/0; verify:bundle-resources OK | Matching 706.5 → 352 s (−50%), poses within 0.011° (#13); E2E 5,037.6 s, −6.9% vs #10 (#14) |
| 023 | GPU matcher single-pass cross-check + retrieval overlap (OPT-006b) | PASS (stage) | native/macsplat-gpu-matcher/, src-tauri/src/engines/gpu_matcher.rs | self-test both directions; matches byte-identical 11,393/11,393 | retrieval+matching 278 → 155 s (#16) |
| 024 | Brush: alternate depth-distortion and free-space losses (OPT-007) | PASS | scripts/patches/ooobrush/0003-alternate-geometry-losses.patch, README | brush-train 15/15; ABAB at cap; 15k eval | −14.9% s/step at cap; PSNR 32.829 vs 32.820 (#15) |
| 025 | Mapper BA policy v7: ratio 1.50 + 2 global refinements (OPT-008) | PASS (replay, E2E #18, PSNR gate) | src-tauri/src/pipeline/ba_policy.rs, engines/colmap.rs, Cargo.toml, tasks/tests.rs, pipeline/sfm_native_replay.rs | ba_policy unit test; cargo --lib 1215/0 | mapper 1,286 → 864 s on replay (#17); in app 1,230 → 898 s, PSNR −0.022 dB (#18) |
| 026 | E2E with OPT-006b + OPT-007 + OPT-008 (benchmark #18) | PASS | — | 904/904, poses within 0.067° of #14; 15k PSNR 32.787 vs 32.809 | total 5,037.6 → 4,283.6 s (−15.0%; −55.5% vs official) |
| 027 | Free-space and vote CPU kernels on all cores (OPT-009); MoGe pipelining and orientation alternation rejected | PASS | src-tauri/inference-worker/src/geometry_schedule.rs, src-tauri/src/pipeline/geometry_compute.rs (replay test), scripts/patches/ooobrush/rejected/0004 | replay outputs byte-identical (ABAB); cargo --lib 1215/0 | free space 62.4 → 35.0 s on replay (#19) |
| 028 | Mapper BA policy v8: one local-BA refinement pass (OPT-010, benchmark #21) | PASS | src-tauri/src/pipeline/ba_policy.rs, src-tauri/src/engines/colmap.rs, src-tauri/Cargo.toml, src-tauri/src/pipeline/sfm_native_replay.rs, src-tauri/src/tasks/tests.rs | cargo --lib 1215/0; E2E 904/904, poses within 0.050° of #20; 15k PSNR 32.831 vs 32.787 (v7) | mapper 898.6 → 664.9 s; total 4,078.4 s (−5.0% vs #20; −57.6% vs official) |
| 029 | MoGe-2 on macOS: pinned mixed-fp16 conversion of the official graph, made at bundle time (OPT-011, benchmarks #24/#25) | PASS | scripts/moge2-mixed-fp16.py, scripts/inference-bundle.py, engines/inference-runtime.json, src-tauri/inference-worker/src/lib.rs, scripts/geometry-dev.mjs | bundle prepare/verify OK; conversion byte-deterministic in clean pinned venv; cargo --lib 1215/0, worker 18/0; maps vs official: depth 0.53% median, normals 0.45°; E2E 904/904; 15k PSNR 32.841 vs 32.831 | MoGe ABAB 576/632 → 462/508 ms/image; in E2E 617.3 → 557.9 s while other stages ran 8–29% slower (hot, charging) |
| 030 | MoGe-2 on raw frames beside the COLMAP mapper, warped into the undistorted grid (OPT-012, benchmarks #26/#27/#28) | PASS | src-tauri/inference-worker/src/{lib.rs,worker.rs,worker/moge2.rs}, src-tauri/src/pipeline/{moge_prefetch.rs,geometry_supervision.rs,geometry_runner.rs,runner.rs,inputs_runner.rs,moge_fallback.rs} | cargo --lib 1215/0, worker 19/0; Rust warp = #26 reference (0 depth px differ, normals ±1); E2E 904/904 with 0 network runs in the stage; cache removed; 15k PSNR 32.832 vs 32.841 | stage MoGe+prep 635 → 134 s; wall 4,532 → 3,690 s (#28, cross-session); **clean ABAB #30: −93 s wall (−2.3%)**, geometry −419 s but mapper +245 s from contention |
| 031 | Brush geometry losses once per 3 steps (patch 0005, OPT-013, benchmarks #32/#33) | PASS | scripts/patches/ooobrush/0005-geometry-loss-period-3.patch, engines/manifest.macos.json, scripts/brush-runtime.test.mjs, src-tauri/src/engines/brush.rs | brush-train geometry 7/7, brush-runtime 18/18, cargo --lib 1215/0, bundle verify OK; 15k PSNR 32.853 (pin 32.796/32.832); depth vs COLMAP points unchanged (median 2.151%) | at the cap 0.1730 → 0.1585 s/step (−8.4%); new pin 99b4a5e7 0.1592 |
| 032 | Brush geometry-loss period 3 → 4 (patch 0005, OPT-013 update; benchmarks #35–#38) | PASS | scripts/patches/ooobrush/0005-geometry-loss-period.patch, engines/manifest.macos.json, scripts/brush-runtime.test.mjs, src-tauri/src/engines/brush.rs | brush-train geometry 7/7, brush-runtime 18/18, cargo --lib 1215/0, bundle verify OK; 3-run quality gate within noise of period 3 and the old pin | at the cap −4.1% vs period 3 (one session, #37); new pin b5a8ae4f |
| 012 | FFmpeg optimisation | NOT STARTED | | | |
| 013 | Intelligent frame selection | NOT STARTED | | | |
| 014 | Hardware detection | NOT STARTED | | | |
| 015 | Regression testing | NOT STARTED | | | |
| 016 | Benchmark comparison | IN PROGRESS | — | E2E #05 | Total −23% (9,630 → 7,401 s). Brush not comparable (upstream splat budget v3); fair Brush baseline pending |
| 017 | Final packaging verification | NOT STARTED | | | |
| 018 | Headless agent mode (Phase 8) | NOT STARTED | | | after rebrand + optimisation |
| 019 | Geometry: MoGe-2 on Metal (WebGPU) | PASS | inference-worker/src/worker/webgpu.rs, scripts/inference-bundle.py, scripts/test_inference_bundle.py | worker crate 18 pass; bundle policy tests 3 pass; 20-frame CPU vs GPU | OPT-002: 1.8×/image, equivalent maps; macOS autoBind on. Full pipeline PASS (#05): MoGe 627 s on WebGPU (was 1,572 s CPU) |

## Audit notes (verified by reading code/logs)
- User data does **not** live under the bundle id. Projects are in `~/Documents/SplatStudio/Projects/` and app state is in
  `~/Library/Application Support/SplatStudio/` (`src-tauri/src/project/catalog.rs:337,353`). Changing the bundle id would mostly
  affect WebView storage and Tauri plugin paths, not projects. That still needs checking before any id change.
- Bundled COLMAP: 4.2.1 (commit bd1fcf6), built "without GPU support". It links Accelerate and libomp. It ships `mapper`,
  `global_mapper`, `hierarchical_mapper`, `pose_prior_mapper` and `vocab_tree_matcher`.
- Baseline COLMAP calls (from the project's `logs/colmap.log`):
  - `feature_extractor`: SIMPLE_RADIAL, single camera, `use_gpu 0`, `max_image_size 1600`, `max_num_features 8192`.
  - `sequential_matcher`: `overlap 10`, loop detection (period 10, 50 images, faiss vocab tree), `use_gpu 0`.
  - `mapper`: `ba_global_{frames,points}_ratio 1.30`, Ceres local and global BA.
- The mapper's BA schedule is a **persisted, versioned policy** (`src-tauri/src/pipeline/ba_policy.rs`, Cargo features `sfm-ba-*`;
  the shipping default is v5). Saved tasks replay with the version they were created with. Any mapper change must be a **new
  policy version** so that old projects reproduce exactly.

## Mapper profile (macOS `sample`, 30 s during the M0 replay's global BA, 2026-12-09)
- Ceres SPARSE_SCHUR. Building the Schur complement dominates: `SchurEliminator<2,3,-1>::ChunkOuterProduct` had ~33.5k
  samples, against ~2.4k for residual and Jacobian evaluation and ~1.7k for diagonal/gradient.
- Lock contention is heavy: `psynch_mutexwait` ~17k, lock/unlock ~10k, and `BlockRandomAccessSparseMatrix::GetCell` ~5k
  (per-cell mutexes).
- The F-block size is dynamic (`-1`), so Ceres's fixed-size template fast paths are not used.
- COLMAP picks SPARSE_SCHUR because 904 images is below `max_num_images_direct_sparse_cpu_solver` (default 1000). That
  threshold is **not exposed** on the `mapper` CLI, so trying ITERATIVE_SCHUR needs a source build or a small patch.
- The binary contains ACCELERATE_SPARSE, SUITE_SPARSE and EIGEN_SPARSE paths. Which one factorises the reduced camera
  system is NOT VERIFIED. The factorisation did not show up as a hotspot.
- Implication for Metal BA: the expensive part, Schur complement assembly, is massively parallel small dense work and a
  good GPU fit. But Metal has **no fp64**, and Ceres is fp64 throughout; Ceres's CUDA backend only moves the linear algebra.
  A Metal BA would be a custom fp32/mixed-precision solver (implicit-Schur PCG on GPU, fp64 refinement on CPU).

## Geometry: MoGe-2 runs on the CPU on macOS, by policy (verified 2026-12-09 from the baseline project)
- The baseline request `work/geometry-inference/request-*.json` has `"device": {"kind": "cpu"}`. The project state records
  `brushTraining.geometry.reason = platform_gpu_not_validated`.
- Cause: `scripts/inference-bundle.py:47-51` ships the macOS WebGPU plugin (Dawn, `dawnBackend: Metal`,
  `libonnxruntime_providers_webgpu.dylib`) with `autoBind: False`. Only Windows (D3D12) has `autoBind: True`.
  `src-tauri/src/pipeline/geometry_supervision.rs:1026-1030` then picks CPU on purpose ("deliberately CPU-only platform
  policy").
- So `Device::Cpu` means the plain ONNX Runtime CPU execution provider (`inference-worker/src/worker.rs:98`): no Metal,
  no Core ML. The baseline was ~1.2–1.3 s/image steady state and 1,572 s for 904 views.
- Free-space maps and votes also ran on the CPU (`backend=cpu reason=adapter_unconfirmed` in `logs/geometry.log`): 54 s
  plus 12 s.
- Next step (task 011/geometry): run the bundled worker on a few baseline frames with `device: webgpu` (Dawn/Metal) against
  CPU. Measure time per image, and check that the depth and normal maps match within tolerance. If they do, enable
  `autoBind` for macOS through the existing adapter-qualification path, which keeps the CPU fallback.

## 008 — byplay-io/colmap-metal desk review (2026-12-09, from reading the code only, nothing built)
- A single commit on top of upstream COLMAP `47f9196` (2026-04-02). That base is **199 commits older** than the bundled
  4.2.1 (`bd1fcf6`), so it would need rebasing. The diff is small: `sift.cc` (+107), CMake files, and vendored SIFTMetal
  (MIT, by Luke Van In).
- It accelerates **SIFT extraction only**. Matching stays on the CPU (FAISS). The mapper and bundle adjustment are unchanged.
- It passes the main SIFT options through (`max_num_features`, octaves, peak/edge thresholds, upright) and supports L2 or
  L1-root normalisation. Features come from a different SIFT implementation than VLFeat, so keypoints and descriptors will
  differ.
- Upper bound on the benefit for our baseline: feature extraction is 209 s of 9,630 s (2.2%). The README's ~6× speedup
  (estimate, not ours) would save about 170 s, or ~1.8% of the total. The ~11 GB to ~150 MB peak-RAM claim matters for
  unified memory.
- Risks:
  - Mixing Metal and CPU descriptors in one database. The app re-extracts incrementally for reshoots and added inputs, so
    this would need a persisted, versioned feature policy, like the BA policy.
  - An unmaintained fork (11 stars, no activity since April).
  - Registration quality is unverified.
- Verdict: **worth one time-boxed experiment, not a priority.** Build the fork in `bench-work/` and re-extract the 904
  baseline frames. Then run the same matcher and mapper and compare registered images, points, reprojection error and
  poses against the baseline. Adopt it only if quality matches; if adopted, rebase onto `bd1fcf6`, put it behind a new
  feature-policy version, and keep the CPU fallback. The mapper (2,080 s) and matching (553 s) are much bigger targets.
