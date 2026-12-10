# macsplat-gpu-matcher

This is a Metal GPU SIFT matcher for macOS, where COLMAP 4.2.1 has no GPU matching. The pipeline uses it in place
of the descriptor matching inside `colmap sequential_matcher`. COLMAP still does geometric verification
(`colmap geometric_verifier`).

- **Pairs:** exactly COLMAP's `sequential_matcher` pairs.
  - Quadratic overlap: image i with i + 2^k, k < 10, in name order.
  - Loop detection: every 10th image queries `colmap vocab_tree_retriever` for its top 50, itself excluded.
  - Reproduced pair-for-pair on the #10 project: 11,393 of 11,393.
- **Matching:** COLMAP brute-force semantics.
  - Angle = acos(dot/512²), ratio test 0.8 on angles, max distance 0.7, cross-check.
  - Descriptors are half (uint8/512 is exact) with fp32 accumulation, so the dot products are exact.
  - `self-test` checks the GPU against an exact CPU brute force.
- **Build:** `npm run build:gpu-matcher` (`scripts/build-gpu-matcher-macos.sh`) writes to
  `engines/macos/arm64/gpu-matcher/`. It is part of `npm run build:bundle`.
- **Runtime:** `src-tauri/src/engines/gpu_matcher.rs`. The GPU path runs only when:
  - the tool is present;
  - its self-test passes;
  - COLMAP has no GPU;
  - the database has no matches yet.

  On any other failure it clears the tables and the CPU matcher runs. Set `MACSPLAT_GPU_MATCHER=0` to disable it.
- **Results:** matching stage 706.5 s → 352 s on Test.mp4 (904 frames), with poses within 0.011° (mac-splat
  benchmark #13). The full-pipeline result is benchmark #14.
