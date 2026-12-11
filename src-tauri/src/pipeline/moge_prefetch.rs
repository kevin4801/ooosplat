//! Mac-Splat (benchmarks #26, #27): MoGe-2 on the raw frames while COLMAP uses the CPU.
//!
//! The training images are undistorted with the lens model the mapper estimates, so MoGe-2 normally waits for the
//! mapper while the GPU sits idle. Here the network runs on the raw frames during feature extraction, matching and
//! mapping (`Moge2Raw`). The geometry stage then hands the worker an `inference::RawSource`: it recovers each depth
//! shift with the raw camera and resamples the maps into the undistorted grid. It reuses the prefetched network
//! outputs and runs the network itself only for frames that are missing.
//!
//! Benchmark #26 (k = 0.0425): maps within 0.76% depth / 2.9° normals of the undistorted-input maps, and 15k PSNR
//! −0.012 dB (inside the 0.03 dB gate). Everything here is best effort. A failed or skipped prefetch only means the
//! stage computes the maps itself; any lens outside the validated range keeps the original path.
use super::geometry_supervision::{self as supervision, capability::Route};
use crate::{
    error::Result,
    process::{ProcessManager, ProcessSpec},
    reconstruction::geometry,
};
use ooo_splat_inference as inference;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
};
use tokio_util::sync::CancellationToken;

/// Prefetched network outputs, deleted once the geometry stage has installed its maps. Kept apart from
/// `work/geometry-inference`, whose contents the MoGe recovery paths inspect.
pub(crate) const CACHE: &str = "work/moge-prefetch";
/// Largest |k| of a SIMPLE_RADIAL lens for which the raw-frame path was validated (#26: k = 0.0425).
pub(crate) const MAX_RADIAL_K: f64 = 0.05;
const COLMAP_SIMPLE_RADIAL: i32 = 2;

/// The lens model the training images were undistorted with, when the raw-frame path applies.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RawPlan {
    pub frames: PathBuf,
    pub camera: inference::SimpleRadial,
}

/// Single SIMPLE_RADIAL camera with mild distortion and no panorama faces; otherwise None (original path).
pub(crate) fn plan(authority: &Path, frames: &Path, has_erp: bool) -> Result<Option<RawPlan>> {
    if has_erp {
        return Ok(None);
    }
    let model = crate::reconstruction::direct_input::read_model(authority)?;
    let [camera] = model.cameras.as_slice() else {
        return Ok(None);
    };
    let (Ok(width), Ok(height)) = (u32::try_from(camera.width), u32::try_from(camera.height)) else {
        return Ok(None);
    };
    let &[f, cx, cy, k] = camera.params.as_slice() else {
        return Ok(None);
    };
    let camera = inference::SimpleRadial { width, height, f, cx, cy, k };
    if model.cameras[0].model_id != COLMAP_SIMPLE_RADIAL || !camera.valid() || k.abs() > MAX_RADIAL_K {
        return Ok(None);
    }
    Ok(Some(RawPlan { frames: frames.to_owned(), camera }))
}

/// Raw frames of the training views. None when any frame is missing, has another size, or is byte-identical to its
/// training image (then the images were not undistorted and the normal path already sees the raw frame).
pub(crate) async fn raw_source(
    plan: &RawPlan,
    images: &[inference::ImageInput],
    project: &Path,
    cancel: &CancellationToken,
) -> Result<Option<inference::RawSource>> {
    let mut frames = BTreeMap::new();
    for image in images {
        // COLMAP's undistorter keeps the focal length; a mismatch means another lens model made these images.
        let close = |v: f64| (v - plan.camera.f).abs() <= 1e-9 * plan.camera.f;
        if !close(image.camera.fx) || !close(image.camera.fy) {
            return Ok(None);
        }
        let path = crate::reconstruction::direct_input::image_path(&plan.frames, &image.name)?;
        if !path.is_file() {
            return Ok(None);
        }
        let probe = path.clone();
        let size = supervision::blocking(move || {
            image::image_dimensions(&probe).map_err(|e| geometry::invalid(&e.to_string()))
        })
        .await?;
        if size != (plan.camera.width, plan.camera.height) {
            return Ok(None);
        }
        let sha256 = supervision::hash(&path, cancel).await?;
        if sha256 == image.sha256 {
            return Ok(None);
        }
        frames.insert(image.name.clone(), inference::RawFrame { name: image.name.clone(), sha256 });
    }
    Ok(Some(inference::RawSource {
        input_root: plan.frames.clone(),
        cache_root: supervision::owned(project, Path::new(CACHE))?,
        camera: plan.camera,
        frames,
    }))
}

/// Run `Moge2Raw` over every extracted frame on the GPU the geometry stage will use: the admitted route, or (as the
/// stage does without one) the bundled adapter qualified for the resolved hardware. CPU inference is skipped because it
/// would compete with COLMAP. The worker runs under its own process manager so that COLMAP's exclusive-engine checks
/// do not see it, and it is cancelled with the task. Returns why it did nothing, if it did nothing.
pub(crate) async fn run(
    route: Option<Route>,
    hardware: Option<crate::engines::gpu_selection::ResolvedHardwarePlan>,
    brush: PathBuf,
    project: PathBuf,
    frames: PathBuf,
    logs: PathBuf,
    cancel: CancellationToken,
) -> Result<Option<&'static str>> {
    let started = std::time::Instant::now();
    let manifest = supervision::local_manifest(&brush)
        .ok_or_else(|| geometry::invalid("MoGe-2 resources not configured"))?
        .canonicalize()?;
    let resource_sha256 = supervision::hash(&manifest, &cancel).await?;
    let process = ProcessManager::new().with_output_capture_limit(64 * 1024);
    let watcher = {
        let (process, cancel) = (process.clone(), cancel.clone());
        tokio::spawn(async move {
            cancel.cancelled().await;
            process.cancel();
        })
    };
    let _watcher = AbortOnDrop(watcher);
    let (device, expected_adapter) = match route {
        Some(route) => {
            if route.resource_sha256 != resource_sha256 {
                return Err(geometry::invalid("MoGe-2 resources changed since admission"));
            }
            (route.device, route.expected_adapter)
        }
        None => {
            let Some(hardware) = hardware.filter(|h| {
                h.selection_confidence != crate::engines::gpu_selection::SelectionConfidence::Ordered
            }) else {
                return Ok(Some("no confirmed GPU"));
            };
            let resources = supervision::read_resource_manifest(&manifest).map_err(supervision::inference_error)?;
            if !resources.bundled || !resources.webgpu.as_ref().is_some_and(|p| p.auto_bind) {
                return Ok(Some("no bundled WebGPU pack"));
            }
            match supervision::qualify_bundled_adapter(&manifest, &resources, &hardware.device_name, &process, &logs)
                .await?
            {
                supervision::ProbeResult::Qualified(index) => {
                    (inference::Device::WebGpu { index }, Some(hardware.device_name))
                }
                _ => return Ok(Some("GPU not qualified")),
            }
        }
    };
    if !matches!(device, inference::Device::WebGpu { .. }) {
        return Ok(Some("CPU inference"));
    }
    let (worker, runtime, plugin_dir, bundled) = supervision::worker_runtime(&manifest).await?;
    let dir = frames.clone();
    let names = supervision::blocking(move || {
        let mut names = vec![];
        for entry in std::fs::read_dir(&dir)? {
            let entry = entry?;
            let name = entry.file_name().to_string_lossy().into_owned();
            let lower = name.to_ascii_lowercase();
            if entry.file_type()?.is_file()
                && [".jpg", ".jpeg", ".png"].iter().any(|ext| lower.ends_with(ext))
            {
                names.push(name);
            }
        }
        names.sort();
        let first = names.first().ok_or_else(|| geometry::invalid("No raw frames"))?;
        let size = image::image_dimensions(dir.join(first)).map_err(|e| geometry::invalid(&e.to_string()))?;
        for name in &names {
            if image::image_dimensions(dir.join(name)).map_err(|e| geometry::invalid(&e.to_string()))? != size {
                return Err(geometry::invalid("Raw frames differ in size"));
            }
        }
        Ok((names, size))
    })
    .await?;
    let (names, (width, height)) = names;
    let mut list = Vec::with_capacity(names.len());
    for name in names {
        let sha256 = supervision::hash(&frames.join(&name), &cancel).await?;
        list.push(inference::RawFrame { name, sha256 });
    }
    let cache = supervision::owned(&project, Path::new(CACHE))?;
    tokio::fs::create_dir_all(&cache).await?;
    let request = inference::Request {
        version: inference::PROTOCOL_VERSION,
        job_id: uuid::Uuid::new_v4().to_string(),
        resource_manifest: manifest,
        resource_sha256,
        model_id: inference::MOGE2_MODEL_ID.into(),
        device,
        expected_adapter,
        input_root: frames,
        output_root: cache.clone(),
        model: inference::ModelRequest::Moge2Raw { frames: list, width, height },
        raw_source: None,
    };
    let count = match &request.model {
        inference::ModelRequest::Moge2Raw { frames, .. } => frames.len(),
        _ => 0,
    };
    let job = cache.join(format!("request-{}.json", request.job_id));
    crate::project::manager::atomic_write_json(&job, &request).await?;
    let environment = supervision::inference_environment(&runtime, plugin_dir, bundled)?;
    let output = process
        .run_with_environment(
            ProcessSpec {
                executable: worker,
                args: vec!["--request".into(), job.into_os_string()],
                working_directory: if bundled {
                    runtime.parent().map(Path::to_owned)
                } else {
                    Some(cache)
                },
                log_path: Some(logs.join("moge-prefetch.log")),
                observer: None,
            },
            &environment,
        )
        .await;
    let output = output?;
    supervision::log(
        &logs.join("geometry.log"),
        format!(
            "MoGe-2 raw-frame prefetch {} frames={count} elapsed_ms={}",
            if output.success { "complete" } else { "failed" },
            started.elapsed().as_millis()
        ),
    );
    if !output.success {
        return Err(geometry::invalid("MoGe-2 raw-frame prefetch failed"));
    }
    Ok(None)
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}
