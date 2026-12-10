//! Mac-Splat: Metal GPU SIFT matching for `sequential_matcher` on macOS.
//!
//! COLMAP 4.2.1 on macOS has no GPU matcher. `native/macsplat-gpu-matcher` reproduces COLMAP's sequential pairs
//! (quadratic overlap plus vocab-tree loop detection) and does the descriptor matching on the GPU with COLMAP's
//! brute-force semantics. Geometric verification stays in COLMAP (`geometric_verifier`). Built by
//! `scripts/build-gpu-matcher-macos.sh` into `engines/macos/arm64/gpu-matcher/`.
//!
//! Benchmark #13 (mac-splat repo): the matching stage went 706.5 s → 352 s, with identical pairs and poses within 0.011°.
//!
//! The path is used only when the tool is present, its self-test passes, COLMAP runs without a GPU, and the
//! database has no matches yet. Otherwise, or after any non-cancellation failure (the tables are cleared first),
//! the caller runs COLMAP's CPU `sequential_matcher`. Set `MACSPLAT_GPU_MATCHER=0` to disable.

use std::{
    ffi::OsString,
    path::{Path, PathBuf},
};

use crate::{
    error::{Result, SplatError},
    process::{ProcessManager, ProcessObserver, ProcessSpec},
};

/// Values the CPU path passes to `sequential_matcher` (see `sequential_matching_args`).
pub(crate) const OVERLAP: u32 = 10;
pub(crate) const LOOP_PERIOD: u32 = 10;
pub(crate) const LOOP_NUM_IMAGES: u32 = 50;

#[derive(Debug, Clone)]
pub(crate) struct Tool {
    pub binary: PathBuf,
    pub metallib: PathBuf,
}

/// `<engines>/macos/arm64/colmap/bin/colmap` → `<engines>/macos/arm64/gpu-matcher/`.
pub(crate) fn locate(colmap: &Path) -> Option<Tool> {
    if !cfg!(target_os = "macos") || std::env::var_os("MACSPLAT_GPU_MATCHER").is_some_and(|v| v == "0") {
        return None;
    }
    let dir = colmap.parent()?.parent()?.parent()?.join("gpu-matcher");
    let tool = Tool {
        binary: dir.join("macsplat-gpu-matcher"),
        metallib: dir.join("match.metallib"),
    };
    (tool.binary.is_file() && tool.metallib.is_file()).then_some(tool)
}

static SELF_TEST: tokio::sync::OnceCell<bool> = tokio::sync::OnceCell::const_new();

async fn self_test(tool: &Tool, manager: &ProcessManager, log: &Path) -> bool {
    *SELF_TEST
        .get_or_init(|| async {
            let output = manager
                .run(ProcessSpec {
                    executable: tool.binary.clone(),
                    args: vec!["self-test".into(), tool.metallib.clone().into()],
                    working_directory: None,
                    log_path: Some(log.to_path_buf()),
                    observer: None,
                })
                .await;
            let passed = matches!(&output, Ok(o) if o.success);
            if !passed {
                tracing::warn!(?output, "Mac-Splat GPU matcher self-test failed; using the CPU matcher");
            }
            passed
        })
        .await
}

/// True when the database has no matches or verified pairs, so the GPU path will not overwrite earlier work.
async fn database_is_unmatched(database: &Path) -> bool {
    let database = database.to_path_buf();
    crate::presets::spawn_pipeline_blocking(move || -> rusqlite::Result<bool> {
        let db = rusqlite::Connection::open(database)?;
        let count = |table: &str| -> rusqlite::Result<i64> {
            db.query_row(&format!("SELECT count(*) FROM {table}"), [], |r| r.get(0))
        };
        Ok(count("matches")? == 0 && count("two_view_geometries")? == 0)
    })
    .await
    .ok()
    .and_then(|r| r.ok())
    .unwrap_or(false)
}

/// Remove partial GPU-path output so the CPU matcher starts from the same state as before.
pub(crate) async fn clear_matches(database: &Path) -> Result<()> {
    let database = database.to_path_buf();
    crate::presets::spawn_pipeline_blocking(move || -> rusqlite::Result<()> {
        rusqlite::Connection::open(database)?
            .execute_batch("DELETE FROM matches; DELETE FROM two_view_geometries;")
    })
    .await
    .map_err(|e| SplatError::Process(format!("GPU matcher cleanup failed: {e}")))?
    .map_err(|e| SplatError::Process(format!("GPU matcher cleanup failed: {e}")))
}

async fn run(
    manager: &ProcessManager,
    executable: &Path,
    args: Vec<OsString>,
    working_directory: &Path,
    log: &Path,
    observer: Option<ProcessObserver>,
    what: &str,
) -> Result<()> {
    let output = manager
        .run(ProcessSpec {
            executable: executable.to_path_buf(),
            args,
            working_directory: Some(working_directory.to_path_buf()),
            log_path: Some(log.to_path_buf()),
            observer,
        })
        .await?;
    if output.success {
        Ok(())
    } else {
        Err(SplatError::Process(format!(
            "{what} failed (exit {:?}): {}",
            output.exit_code,
            output.stderr.lines().last().unwrap_or_default()
        )))
    }
}

/// Returns Ok(true) if the GPU path completed, Ok(false) if it was not applicable (caller runs the CPU matcher).
/// A non-cancellation failure clears the tables and returns Ok(false).
pub(crate) async fn try_match_sequential(
    colmap: &Path,
    database: &Path,
    log: &Path,
    manager: &ProcessManager,
    observer: Option<ProcessObserver>,
    vocab_tree: Option<&Path>,
) -> Result<bool> {
    let Some(tool) = locate(colmap) else {
        return Ok(false);
    };
    if !database_is_unmatched(database).await || !self_test(&tool, manager, log).await {
        return Ok(false);
    }
    let work = database.parent().unwrap_or(Path::new(".")).to_path_buf();
    let result = run_gpu_path(&tool, colmap, database, &work, log, manager, observer, vocab_tree).await;
    match result {
        Ok(()) => Ok(true),
        Err(SplatError::Cancelled) => Err(SplatError::Cancelled),
        Err(error) => {
            tracing::warn!(%error, "Mac-Splat GPU matcher failed; falling back to the CPU matcher");
            clear_matches(database).await?;
            Ok(false)
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_gpu_path(
    tool: &Tool,
    colmap: &Path,
    database: &Path,
    work: &Path,
    log: &Path,
    manager: &ProcessManager,
    observer: Option<ProcessObserver>,
    vocab_tree: Option<&Path>,
) -> Result<()> {
    let mut match_args: Vec<OsString> = vec![
        "match".into(),
        database.into(),
        tool.metallib.clone().into(),
        OVERLAP.to_string().into(),
    ];
    if let Some(vocab_tree) = vocab_tree {
        let queries = work.join("macsplat-loop-queries.txt");
        let retrieval_log = work.join("macsplat-loop-retrieval.log");
        let marker = |suffix: &str| {
            let mut path = retrieval_log.clone().into_os_string();
            path.push(suffix);
            PathBuf::from(path)
        };
        let (done, failed) = (marker(".done"), marker(".failed"));
        for stale in [&retrieval_log, &done, &failed] {
            let _ = tokio::fs::remove_file(stale).await;
        }
        run(
            manager,
            &tool.binary,
            vec!["queries".into(), database.into(), LOOP_PERIOD.to_string().into(), queries.clone().into()],
            work,
            log,
            None,
            "GPU matcher loop queries",
        )
        .await?;
        // Same retrieval as sequential_matcher's loop detection (its defaults: 1 nearest neighbour, 64 checks).
        // It runs on the CPU while the GPU matches the sequential pairs (`--wait`); the matcher reads the log once
        // the `.done` marker appears, and exits on `.failed`.
        let retrieval = async {
            let result = run(
                manager,
                colmap,
                vec![
                    "vocab_tree_retriever".into(),
                    "--database_path".into(),
                    database.into(),
                    "--vocab_tree_path".into(),
                    vocab_tree.into(),
                    "--query_image_list_path".into(),
                    queries.clone().into(),
                    "--num_images".into(),
                    LOOP_NUM_IMAGES.to_string().into(),
                    "--num_neighbors".into(),
                    "1".into(),
                    "--num_checks".into(),
                    "64".into(),
                ],
                work,
                &retrieval_log,
                // No observer: its "Indexing image [k/N]" lines would interleave with the matcher's progress.
                None,
                "COLMAP vocab_tree_retriever",
            )
            .await;
            let marker = if result.is_ok() { &done } else { &failed };
            // If the marker cannot be written, the matcher gives up after its own timeout.
            if let Err(error) = tokio::fs::write(marker, b"").await {
                return Err(SplatError::Process(format!("cannot write retrieval marker: {error}")));
            }
            result
        };
        match_args.extend([
            retrieval_log.clone().into(),
            LOOP_NUM_IMAGES.to_string().into(),
            "--wait".into(),
            LOOP_PERIOD.to_string().into(),
        ]);
        let matching = run(manager, &tool.binary, match_args, work, log, observer.clone(), "GPU matcher");
        let (retrieved, matched) = tokio::join!(retrieval, matching);
        // Report the retrieval failure first: it is the cause when both fail.
        retrieved?;
        matched?;
    } else {
        run(manager, &tool.binary, match_args, work, log, observer.clone(), "GPU matcher").await?;
    }
    run(
        manager,
        colmap,
        vec!["geometric_verifier".into(), "--database_path".into(), database.into()],
        work,
        log,
        observer,
        "COLMAP geometric_verifier",
    )
    .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn locates_tool_next_to_colmap_runtime() {
        let root = tempfile::tempdir().unwrap();
        let colmap = root.path().join("macos/arm64/colmap/bin/colmap");
        let dir = root.path().join("macos/arm64/gpu-matcher");
        std::fs::create_dir_all(colmap.parent().unwrap()).unwrap();
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&colmap, b"").unwrap();
        assert!(locate(&colmap).is_none(), "missing tool must not be used");
        std::fs::write(dir.join("macsplat-gpu-matcher"), b"").unwrap();
        std::fs::write(dir.join("match.metallib"), b"").unwrap();
        if cfg!(target_os = "macos") && std::env::var_os("MACSPLAT_GPU_MATCHER").is_none() {
            assert_eq!(locate(&colmap).unwrap().binary, dir.join("macsplat-gpu-matcher"));
        }
    }

    #[test]
    fn matches_cpu_sequential_settings() {
        let args = super::super::colmap::sequential_matching_args_for_test(Path::new("db"));
        let value = |flag: &str| {
            args.iter()
                .position(|a| a == flag)
                .and_then(|i| args.get(i + 1))
                .map(|v| v.to_string_lossy().into_owned())
        };
        assert_eq!(value("--SequentialMatching.overlap").as_deref(), Some(OVERLAP.to_string().as_str()));
        assert_eq!(
            value("--SequentialMatching.loop_detection_period").as_deref(),
            Some(LOOP_PERIOD.to_string().as_str())
        );
        assert_eq!(
            value("--SequentialMatching.loop_detection_num_images").as_deref(),
            Some(LOOP_NUM_IMAGES.to_string().as_str())
        );
    }
}
