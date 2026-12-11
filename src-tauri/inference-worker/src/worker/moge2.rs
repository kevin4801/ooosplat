//! MoGe-2 model-specific preprocessing, affine point-map recovery and encoding.
use crate::*;
use image::{imageops::FilterType, ImageBuffer, Luma, RgbImage};
use ort::{session::Session, value::Tensor};

pub struct Maps {
    pub depth: ImageBuffer<Luma<u16>, Vec<u16>>,
    pub normal: Option<RgbImage>,
}

pub struct Moge2 {
    pub(super) session: Session,
}

impl Moge2 {
    pub fn new(runtime: &super::Runtime, graph: &Path) -> Result<Self> {
        Ok(Self {
            session: runtime.session(graph)?,
        })
    }

    pub fn predict(
        &mut self,
        source: &Path,
        camera: Pinhole,
        normals: bool,
        trace: &super::NativeTrace,
    ) -> Result<Maps> {
        let image = image::ImageReader::open(source)?
            .with_guessed_format()?
            .decode()?;
        if (image.width(), image.height()) != (camera.width, camera.height) {
            return Err(error("Inference image/camera size mismatch"));
        }
        trace.call(NativeStage::Prediction, || {
            self.predict_image(image, camera, normals)
        })
    }

    fn predict_image(
        &mut self,
        image: image::DynamicImage,
        camera: Pinhole,
        normals: bool,
    ) -> Result<Maps> {
        let out = self.infer(&image, camera.width, camera.height, normals)?;
        let sx = out.width as f64 / camera.width as f64;
        let sy = out.height as f64 / camera.height as f64;
        let camera = Pinhole {
            width: out.width,
            height: out.height,
            fx: camera.fx * sx,
            fy: camera.fy * sy,
            cx: camera.cx * sx,
            cy: camera.cy * sy,
        };
        encode_maps(camera, &out.points, &out.valid, out.normal.as_deref())
    }

    /// Mac-Splat (benchmark #26): the network output of a raw frame, kept unencoded because the lens model that the
    /// depth shift needs is not known yet.
    pub fn predict_raw(
        &mut self,
        source: &Path,
        width: u32,
        height: u32,
        trace: &super::NativeTrace,
    ) -> Result<RawMaps> {
        let image = image::ImageReader::open(source)?
            .with_guessed_format()?
            .decode()?;
        if (image.width(), image.height()) != (width, height) {
            return Err(error("Raw frame size mismatch"));
        }
        let out = trace.call(NativeStage::Prediction, || {
            self.infer(&image, width, height, true)
        })?;
        Ok(RawMaps::from_network(&out))
    }

    fn infer(
        &mut self,
        image: &image::DynamicImage,
        width: u32,
        height: u32,
        normals: bool,
    ) -> Result<Network> {
        let (w, h) = model_grid(width, height);
        let rgba = image::imageops::resize(&image.to_rgba8(), w, h, FilterType::Triangle);
        let n = (w as usize) * (h as usize);
        let mut rgb = vec![0.0f32; n * 3];
        for (i, p) in rgba.pixels().enumerate() {
            for c in 0..3 {
                rgb[c * n + i] = p[c] as f32 / 255.0;
            }
        }
        let image = Tensor::from_array(([1usize, 3, h as usize, w as usize], rgb))?;
        let tokens = Tensor::from_array(((), vec![MOGE2_TOKENS]))?;
        let outputs = self
            .session
            .run(ort::inputs!["image" => image, "num_tokens" => tokens])?;
        let (ps, points) = outputs
            .get("points")
            .ok_or_else(|| error("Missing MoGe points"))?
            .try_extract_tensor::<f32>()?;
        let (ms, mask) = outputs
            .get("mask")
            .ok_or_else(|| error("Missing MoGe mask"))?
            .try_extract_tensor::<f32>()?;
        if ps.as_ref() != [1, i64::from(h), i64::from(w), 3]
            || ms.as_ref() != [1, i64::from(h), i64::from(w)]
        {
            return Err(error("Unexpected MoGe output dimensions"));
        }
        let normal = if normals {
            let (shape, values) = outputs
                .get("normal")
                .ok_or_else(|| error("Missing MoGe normals"))?
                .try_extract_tensor::<f32>()?;
            if shape.as_ref() != [1, i64::from(h), i64::from(w), 3] {
                return Err(error("Unexpected MoGe normal dimensions"));
            }
            Some(values.to_vec())
        } else {
            None
        };
        let valid = mask
            .iter()
            .zip(rgba.pixels())
            .enumerate()
            .map(|(i, (&mask, p))| {
                mask.is_finite()
                    && mask > 0.5
                    && p[3] != 0
                    && points[i * 3..i * 3 + 3].iter().all(|v| v.is_finite())
            })
            .collect::<Vec<_>>();
        Ok(Network {
            width: w,
            height: h,
            points: points.to_vec(),
            valid,
            normal,
        })
    }
}

/// Network grid for an input of this size (the long edge is limited to `MOGE2_MAX_EDGE`).
pub fn model_grid(width: u32, height: u32) -> (u32, u32) {
    let scale = (MOGE2_MAX_EDGE as f64 / width.max(height) as f64).min(1.0);
    (
        (width as f64 * scale).round().max(1.0) as u32,
        (height as f64 * scale).round().max(1.0) as u32,
    )
}

struct Network {
    width: u32,
    height: u32,
    points: Vec<f32>,
    valid: Vec<bool>,
    normal: Option<Vec<f32>>,
}

/// Shift-recovery sample positions of `recover_shift` on a w x h grid, in its iteration order.
fn sample_positions(w: usize, h: usize) -> impl Iterator<Item = usize> {
    (0..h)
        .step_by(h.div_ceil(64).max(1))
        .flat_map(move |y| (0..w).step_by(w.div_ceil(64).max(1)).map(move |x| y * w + x))
}

fn encode_normal(v: [f32; 3]) -> Option<[u8; 3]> {
    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    if !length.is_finite() || length <= 0.0 {
        return None;
    }
    Some(v.map(|c| ((c / length + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8))
}

/// Mac-Splat (benchmark #26): what a raw frame's map needs once the lens model is known. Everything that does not
/// depend on the camera is final; z and the sampled x/y feed `recover_shift` and `encode_maps` unchanged.
pub struct RawMaps {
    pub width: u32,
    pub height: u32,
    /// Point-map z, NaN where invalid.
    pub z: Vec<f32>,
    /// Point-map x/y at `sample_positions`.
    pub xy: Vec<[f32; 2]>,
    /// Encoded normals; `encode_maps` clears them where the depth is invalid.
    pub normal: Vec<u8>,
}

const RAW_MAGIC: &[u8; 8] = b"MOGERAW1";

impl RawMaps {
    fn from_network(out: &Network) -> Self {
        let (w, h) = (out.width as usize, out.height as usize);
        let n = w * h;
        let z = (0..n)
            .map(|i| if out.valid[i] { out.points[i * 3 + 2] } else { f32::NAN })
            .collect();
        let xy = sample_positions(w, h)
            .map(|i| [out.points[i * 3], out.points[i * 3 + 1]])
            .collect();
        let normal = out.normal.as_ref().map_or(vec![0; n * 3], |nrm| {
            (0..n)
                .flat_map(|i| {
                    encode_normal([nrm[i * 3], nrm[i * 3 + 1], nrm[i * 3 + 2]]).unwrap_or([0; 3])
                })
                .collect()
        });
        Self { width: out.width, height: out.height, z, xy, normal }
    }

    pub fn write(&self, path: &Path) -> Result<()> {
        let mut bytes = Vec::with_capacity(16 + self.z.len() * 7 + self.xy.len() * 8);
        bytes.extend_from_slice(RAW_MAGIC);
        bytes.extend_from_slice(&self.width.to_le_bytes());
        bytes.extend_from_slice(&self.height.to_le_bytes());
        self.z.iter().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
        self.xy.iter().flatten().for_each(|v| bytes.extend_from_slice(&v.to_le_bytes()));
        bytes.extend_from_slice(&self.normal);
        let mut file = std::fs::OpenOptions::new().write(true).create_new(true).open(path)?;
        std::io::Write::write_all(&mut file, &bytes)?;
        file.sync_all()?;
        Ok(())
    }

    pub fn read(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        if bytes.len() < 16 || &bytes[..8] != RAW_MAGIC {
            return Err(error("Invalid raw MoGe map"));
        }
        let (width, height) = (u32_at(8), u32_at(12));
        let (w, h) = (width as usize, height as usize);
        if width == 0 || height == 0 || width.max(height) > MOGE2_MAX_EDGE {
            return Err(error("Invalid raw MoGe map size"));
        }
        let n = w * h;
        let samples = sample_positions(w, h).count();
        if bytes.len() != 16 + n * 4 + samples * 8 + n * 3 {
            return Err(error("Invalid raw MoGe map length"));
        }
        let f32_at = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let z = (0..n).map(|i| f32_at(16 + i * 4)).collect();
        let base = 16 + n * 4;
        let xy = (0..samples)
            .map(|i| [f32_at(base + i * 8), f32_at(base + i * 8 + 4)])
            .collect();
        let normal = bytes[base + samples * 8..].to_vec();
        Ok(Self { width, height, z, xy, normal })
    }

    /// Encode on the raw grid with the raw camera (as a direct run would), then resample into `target`'s model grid.
    pub fn finalize(&self, camera: SimpleRadial, target: Pinhole, normals: bool) -> Result<Maps> {
        let (w, h) = (self.width as usize, self.height as usize);
        let n = w * h;
        let (sx, sy) = (
            self.width as f64 / camera.width as f64,
            self.height as f64 / camera.height as f64,
        );
        let raw_camera = Pinhole {
            width: self.width,
            height: self.height,
            fx: camera.f * sx,
            fy: camera.f * sy,
            cx: camera.cx * sx,
            cy: camera.cy * sy,
        };
        let mut points = vec![0.0f32; n * 3];
        for (i, z) in self.z.iter().enumerate() {
            points[i * 3 + 2] = *z;
        }
        for (i, xy) in sample_positions(w, h).zip(&self.xy) {
            points[i * 3] = xy[0];
            points[i * 3 + 1] = xy[1];
        }
        let valid = self.z.iter().map(|z| z.is_finite()).collect::<Vec<_>>();
        let raw = encode_maps(raw_camera, &points, &valid, None)?;
        let (tw, th) = model_grid(target.width, target.height);
        let mut depth = vec![0u16; tw as usize * th as usize];
        let mut normal = vec![0u8; depth.len() * 3];
        let src = raw.depth.as_raw();
        // Bilinear lookup as in benchmark #26's warp (numpy reference): clamp to the last full cell.
        let cell = |u: f64, max: usize| {
            let i0 = (u.floor() as i64).clamp(0, max as i64 - 2) as usize;
            (i0, (u - i0 as f64).clamp(0.0, 1.0))
        };
        for ty in 0..th as usize {
            for tx in 0..tw as usize {
                let x = ((tx as f64 + 0.5) * target.width as f64 / tw as f64 - target.cx) / target.fx;
                let y = ((ty as f64 + 0.5) * target.height as f64 / th as f64 - target.cy) / target.fy;
                let (xr, yr) = camera.distort(x, y);
                let u = xr * w as f64 / camera.width as f64 - 0.5;
                let v = yr * h as f64 / camera.height as f64 - 0.5;
                if !(u >= 0.0 && u <= (w - 1) as f64 && v >= 0.0 && v <= (h - 1) as f64) {
                    continue;
                }
                let ((u0, a), (v0, b)) = (cell(u, w), cell(v, h));
                let taps = [
                    (v0 * w + u0, (1.0 - a) * (1.0 - b)),
                    (v0 * w + u0 + 1, a * (1.0 - b)),
                    ((v0 + 1) * w + u0, (1.0 - a) * b),
                    ((v0 + 1) * w + u0 + 1, a * b),
                ];
                let coverage: f64 = taps.iter().filter(|(i, _)| src[*i] > 0).map(|(_, wt)| wt).sum();
                if coverage <= 0.999 {
                    continue;
                }
                let t = ty * tw as usize + tx;
                let d: f64 = taps.iter().map(|(i, wt)| f64::from(src[*i]) * wt).sum();
                depth[t] = d.round_ties_even().clamp(1.0, 65535.0) as u16;
                if normals {
                    let mut v = [0.0f64; 3];
                    for (i, wt) in taps {
                        for c in 0..3 {
                            v[c] += (f64::from(self.normal[i * 3 + c]) / 127.5 - 1.0) * wt;
                        }
                    }
                    let length = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt() + 1e-12;
                    for c in 0..3 {
                        normal[t * 3 + c] =
                            ((v[c] / length + 1.0) * 127.5).round_ties_even().clamp(0.0, 255.0) as u8;
                    }
                }
            }
        }
        Ok(Maps {
            depth: ImageBuffer::from_raw(tw, th, depth).ok_or_else(|| error("Invalid depth map size"))?,
            normal: if normals {
                Some(RgbImage::from_raw(tw, th, normal).ok_or_else(|| error("Invalid RGB normal size"))?)
            } else {
                None
            },
        })
    }
}

/// Fit the unknown translation of the affine point map with fixed intrinsics.
/// The objective is pixel reprojection, not an independent focal calibration.
/// Depth remains relative; subsequent SfM calibration determines world scale.
fn recover_shift(camera: Pinhole, points: &[f32], valid: &[bool]) -> Option<f64> {
    let w = camera.width as usize;
    let h = camera.height as usize;
    let mut samples = Vec::new();
    let mut a = 0.0;
    let mut b = 0.0;
    let mut min_z = f64::INFINITY;
    for y in (0..h).step_by(h.div_ceil(64).max(1)) {
        for x in (0..w).step_by(w.div_ceil(64).max(1)) {
            let i = y * w + x;
            if !valid[i] {
                continue;
            }
            let p = &points[i * 3..i * 3 + 3];
            let z = f64::from(p[2]);
            let u = (x as f64 + 0.5 - camera.cx) / camera.fx;
            let v = (y as f64 + 0.5 - camera.cy) / camera.fy;
            let (px, py) = (f64::from(p[0]), f64::from(p[1]));
            a += u * u + v * v;
            b += u * (px - u * z) + v * (py - v * z);
            min_z = min_z.min(z);
            samples.push((px, py, z, u, v));
        }
    }
    if samples.len() < 2 || a <= f64::EPSILON {
        return None;
    }
    let bound = -min_z + 1e-6;
    let mut shift = (b / a).max(bound);
    let evaluate = |s: f64| -> (f64, f64, f64) {
        samples
            .iter()
            .fold((0.0, 0.0, 0.0), |(cost, grad, hess), &(px, py, z, u, v)| {
                let inv = 1.0 / (z + s);
                let (rx, ry) = (px * inv - u, py * inv - v);
                let (jx, jy) = (-px * inv * inv, -py * inv * inv);
                (
                    cost + rx * rx + ry * ry,
                    grad + rx * jx + ry * jy,
                    hess + jx * jx + jy * jy,
                )
            })
    };
    for _ in 0..64 {
        let (cost, grad, hess) = evaluate(shift);
        if !cost.is_finite() || !grad.is_finite() || hess <= f64::EPSILON {
            break;
        }
        let mut step = -grad / hess;
        let mut accepted = false;
        for _ in 0..24 {
            let trial = (shift + step).max(bound);
            if evaluate(trial).0 < cost {
                shift = trial;
                accepted = true;
                break;
            }
            step *= 0.5;
        }
        if !accepted || step.abs() < 1e-9 * (shift.abs() + 1.0) {
            break;
        }
    }
    shift.is_finite().then_some(shift)
}

fn percentile_999(values: &mut [f64]) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable_by(f64::total_cmp);
    let at = (values.len() - 1) as f64 * 0.999;
    let lo = at.floor() as usize;
    let hi = at.ceil() as usize;
    Some(values[lo] + (values[hi] - values[lo]) * (at - lo as f64))
}

fn encode_maps(
    camera: Pinhole,
    points: &[f32],
    valid: &[bool],
    normals: Option<&[f32]>,
) -> Result<Maps> {
    let n = camera.width as usize * camera.height as usize;
    if points.len() != n * 3 || valid.len() != n || normals.is_some_and(|nrm| nrm.len() != n * 3) {
        return Err(error("Invalid MoGe map payload"));
    }
    let shift = recover_shift(camera, points, valid);
    let depth = |i: usize| {
        shift
            .map(|s| f64::from(points[i * 3 + 2]) + s)
            .filter(|d| valid[i] && d.is_finite() && *d > 0.0)
    };
    let mut positive = (0..n).filter_map(depth).collect::<Vec<_>>();
    let range = percentile_999(&mut positive).unwrap_or(1.0);
    let depths = (0..n)
        .map(|i| {
            depth(i).map_or(0, |d| {
                (d / range * 65535.0).round().clamp(1.0, 65535.0) as u16
            })
        })
        .collect::<Vec<_>>();
    let normal = if let Some(normals) = normals {
        let mut rgb = vec![0u8; n * 3];
        for i in 0..n {
            if depths[i] == 0 {
                continue;
            }
            let [x, y, z] = [normals[i * 3], normals[i * 3 + 1], normals[i * 3 + 2]];
            let length = (x * x + y * y + z * z).sqrt();
            if !length.is_finite() || length <= 0.0 {
                continue;
            }
            for (c, v) in [x, y, z].into_iter().enumerate() {
                rgb[i * 3 + c] = ((v / length + 1.0) * 127.5).round().clamp(0.0, 255.0) as u8;
            }
        }
        Some(
            RgbImage::from_raw(camera.width, camera.height, rgb)
                .ok_or_else(|| error("Invalid RGB normal size"))?,
        )
    } else {
        None
    };
    Ok(Maps {
        depth: ImageBuffer::from_raw(camera.width, camera.height, depths)
            .ok_or_else(|| error("Invalid depth map size"))?,
        normal,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn affine_depth_shift_is_recovered_in_camera_coordinates() {
        let camera = Pinhole {
            width: 8,
            height: 8,
            fx: 8.0,
            fy: 9.0,
            cx: 4.0,
            cy: 4.0,
        };
        let mut points = vec![];
        for y in 0..8 {
            for x in 0..8 {
                let z = 2.0 + x as f64 / 8.0;
                points.extend([
                    ((x as f64 + 0.5 - camera.cx) / camera.fx * z) as f32,
                    ((y as f64 + 0.5 - camera.cy) / camera.fy * z) as f32,
                    (z - 1.5) as f32,
                ]);
            }
        }
        let valid = vec![true; 64];
        assert!((recover_shift(camera, &points, &valid).unwrap() - 1.5).abs() < 1e-6);
        let maps = encode_maps(camera, &points, &valid, None).unwrap();
        assert!(maps.depth.get_pixel(0, 0)[0] > 0);
        assert_eq!(maps.depth.get_pixel(7, 0)[0], 65535);
    }

    /// Without distortion and with identical grids, the raw-frame path must reproduce the direct encoding exactly.
    #[test]
    fn raw_frame_path_matches_direct_encoding_without_distortion() {
        let (w, h) = (96u32, 54u32);
        let camera = Pinhole { width: w, height: h, fx: 70.0, fy: 70.0, cx: 48.0, cy: 27.0 };
        let n = (w * h) as usize;
        let (mut points, mut normal) = (vec![0f32; n * 3], vec![0f32; n * 3]);
        for i in 0..n {
            let (x, y) = ((i % w as usize) as f64, (i / w as usize) as f64);
            let z = 3.0 + 0.02 * x + 0.01 * y;
            points[i * 3] = ((x + 0.5 - camera.cx) / camera.fx * z) as f32;
            points[i * 3 + 1] = ((y + 0.5 - camera.cy) / camera.fy * z) as f32;
            points[i * 3 + 2] = (z - 0.7) as f32;
            normal[i * 3..i * 3 + 3].copy_from_slice(&[0.1, -0.2 + 0.001 * x as f32, -1.0]);
        }
        let valid = (0..n).map(|i| i % 17 != 0).collect::<Vec<_>>();
        let direct = encode_maps(camera, &points, &valid, Some(&normal)).unwrap();
        let raw = RawMaps::from_network(&Network {
            width: w,
            height: h,
            points,
            valid,
            normal: Some(normal),
        });
        let path = tempfile::tempdir().unwrap();
        raw.write(&path.path().join("raw.bin")).unwrap();
        let raw = RawMaps::read(&path.path().join("raw.bin")).unwrap();
        let lens = SimpleRadial { width: w, height: h, f: 70.0, cx: 48.0, cy: 27.0, k: 0.0 };
        let warped = raw.finalize(lens, camera, true).unwrap();
        // Depth of every pixel whose bilinear taps are all valid must match bit for bit.
        let (dd, wd) = (direct.depth.as_raw(), warped.depth.as_raw());
        let (dn, wn) = (direct.normal.unwrap().into_raw(), warped.normal.unwrap().into_raw());
        let mut compared = 0;
        for i in 0..n {
            if wd[i] != 0 {
                assert_eq!(wd[i], dd[i], "depth at {i}");
                // Normals are decoded, renormalised and re-encoded (as in #26's reference warp): one level of slack.
                for c in 0..3 {
                    assert!(wn[i * 3 + c].abs_diff(dn[i * 3 + c]) <= 1, "normal at {i}");
                }
                compared += 1;
            }
        }
        assert!(compared > n * 8 / 10, "{compared} of {n}");
    }
}
