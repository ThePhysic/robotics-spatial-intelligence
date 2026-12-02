use crate::{
    spatial::Scene,
    store::{Header, Reader},
};
use anyhow::{ensure, Result};
use glam::{Mat4, Quat, Vec3};
use image::{DynamicImage, ImageReader, RgbaImage};
use serde_json::Value;
use std::io::Cursor;

pub const EST: [u8; 4] = [65, 220, 173, 255];
pub const REF: [u8; 4] = [248, 176, 83, 255];
pub const KEY: [u8; 4] = [213, 120, 244, 255];
const CLOUD: [u8; 4] = [85, 157, 219, 255];
pub fn pose(v: &Value) -> Option<Mat4> {
    let a = v.as_array()?;
    if a.len() != 7 {
        return None;
    }
    let mut f = [0f32; 7];
    for (dst, x) in f.iter_mut().zip(a) {
        *dst = x.as_f64()? as f32;
    }
    let q = Quat::from_xyzw(f[3], f[4], f[5], f[6]);
    if !q.is_finite() || q.length_squared() < 1e-9 {
        return None;
    }
    let t = Vec3::new(f[0], f[1], f[2]);
    if !t.is_finite() {
        return None;
    }
    Some(Mat4::from_rotation_translation(q.normalize(), t))
}
fn load_json(r: &Reader, h: Header) -> Result<Value> {
    if h.missing {
        return Ok(Value::Null);
    }
    Ok(serde_json::from_slice(&r.read(h)?)?)
}
fn reference_alignment(r: &Reader, estimate: &str, t: i64) -> Result<Option<Mat4>> {
    let Some((t0, before, after)) = r.first_bracket(estimate, "reference/pose", t, 50_000_000)?
    else {
        return Ok(None);
    };
    let Some(m) = r.json(estimate, t0)?.as_ref().and_then(pose) else {
        return Ok(None);
    };
    let Some(mut world) = r.json("reference/pose", before)?.as_ref().and_then(pose) else {
        return Ok(None);
    };
    if before != after {
        let Some(next) = r.json("reference/pose", after)?.as_ref().and_then(pose) else {
            return Ok(None);
        };
        let weight = (t0 - before) as f32 / (after - before) as f32;
        let (_, qa, pa) = world.to_scale_rotation_translation();
        let (_, qb, pb) = next.to_scale_rotation_translation();
        world = Mat4::from_rotation_translation(qa.slerp(qb, weight), pa.lerp(pb, weight));
    }
    Ok(Some(m * world.inverse()))
}
pub fn sample_headers(
    r: &Reader,
    path: &str,
    start: i64,
    end: i64,
    n: usize,
) -> Result<Vec<Header>> {
    r.sampled(path, start, end, n)
}
pub fn image(r: &Reader, h: Header, depth: bool) -> Result<RgbaImage> {
    let data = r.read(h)?;
    let decoder = ImageReader::new(Cursor::new(&data)).with_guessed_format()?;
    let (w, height) = decoder.into_dimensions()?;
    ensure!(
        w > 0 && height > 0 && w as u64 * height as u64 <= 4_194_304,
        "image exceeds viewer pixel budget"
    );
    let img = image::load_from_memory(&data)?;
    let img = if depth {
        let raw = img.to_luma16();
        let scl = r
            .json("camera/calibration", h.capture_ns)?
            .and_then(|v| v["depth_scale"].as_f64())
            .unwrap_or(1000.) as f32;
        DynamicImage::ImageRgb8(image::RgbImage::from_fn(w, height, |x, y| {
            let d = raw.get_pixel(x, y)[0];
            if d == 0 {
                return image::Rgb([0, 0, 0]);
            }
            let t = (d as f32 / scl / 8.).clamp(0., 1.);
            image::Rgb([
                (255. * (1. - t)) as u8,
                (140. * (1. - (2. * t - 1.).abs())) as u8,
                (255. * t) as u8,
            ])
        }))
    } else {
        img
    };
    if w > 960 || height > 720 {
        Ok(img.thumbnail(960, 720).into_rgba8())
    } else {
        Ok(img.into_rgba8())
    }
}
pub struct Snapshot {
    pub t: i64,
    pub scene: Scene,
    pub image: Option<RgbaImage>,
    pub frame: Option<Header>,
    pub state: Value,
    pub tracks: Vec<[f32; 2]>,
    pub latency: Vec<(i64, f32)>,
    pub accel: Vec<(i64, f32)>,
    pub latest_event: Value,
    pub next_event: Option<i64>,
    pub previous_event: Option<i64>,
    pub diag_ms: f64,
}
#[derive(Clone, Copy, PartialEq)]
pub struct Layers {
    pub depth: bool,
    pub map: bool,
    pub reference: bool,
    pub online: bool,
}
pub fn snapshot(r: &Reader, t: i64, l: Layers) -> Result<Snapshot> {
    r.consistent(|r| read_snapshot(r, t, l))
}
/// The benchmark also exercises this reader in autocommit mode for comparison.
pub fn read_snapshot(r: &Reader, t: i64, l: Layers) -> Result<Snapshot> {
    let start = std::time::Instant::now();
    let (lo, last) = r.bounds()?.unwrap_or((t, t));
    let frame = r.latest(
        if l.depth {
            "camera/depth"
        } else {
            "camera/rgb"
        },
        t,
    )?;
    let raster = frame
        .filter(|f| !f.missing)
        .map(|h| image(r, h, l.depth))
        .transpose()?;
    let mut tracks = Vec::new();
    if let Some(h) = frame.filter(|h| !h.missing && !l.depth) {
        let cal = r
            .json("camera/calibration", h.capture_ns)?
            .unwrap_or_default();
        let (w, hgt) = (
            cal["width"].as_f64().unwrap_or_default() as f32,
            cal["height"].as_f64().unwrap_or_default() as f32,
        );
        if w > 0. && hgt > 0. {
            for row in r.range("slam/tracks", h.capture_ns, h.capture_ns, 16)? {
                let data = load_json(r, row)?;
                if let Some(arr) = data.as_array() {
                    for v in arr.iter().take(4096) {
                        if let (Some(u), Some(y)) = (v[0].as_f64(), v[1].as_f64()) {
                            tracks.push([u as f32 / w, y as f32 / hgt]);
                        }
                    }
                }
            }
        }
    }
    let mut scene = Scene::default();
    let estimate = if l.online && r.latest("slam/online", last)?.is_some() {
        "slam/online"
    } else {
        "slam/pose"
    };
    let anchor = if l.reference {
        reference_alignment(r, estimate, t)?
    } else {
        None
    };
    for (name, color) in [
        ("reference/pose", REF),
        (estimate, EST),
        ("slam/keyframe", KEY),
    ] {
        if name == "reference/pose" && (!l.reference || anchor.is_none()) {
            continue;
        }
        let basis = if name == "reference/pose" {
            anchor.unwrap()
        } else {
            Mat4::IDENTITY
        };
        let mut prev = None;
        for h in sample_headers(r, name, lo, t, 192)? {
            if h.missing {
                prev = None;
                continue;
            }
            let Some(p) = pose(&load_json(r, h)?) else {
                continue;
            };
            let p = basis * p;
            let pos = p.transform_point3(Vec3::ZERO);
            // Poses are displayed as measured samples. Segments are only drawn for the continuous reference stream.
            scene.point(pos, color);
            if name == "reference/pose" {
                if let Some((a, prev_time)) = prev {
                    if !r.missing_between(name, prev_time, h.capture_ns)? {
                        scene.segment(a, pos, color);
                    }
                }
                prev = Some((pos, h.capture_ns));
            }
            if name == "slam/keyframe" {
                for corner in [
                    Vec3::new(-0.05, -0.04, 0.09),
                    Vec3::new(0.05, -0.04, 0.09),
                    Vec3::new(0.05, 0.04, 0.09),
                    Vec3::new(-0.05, 0.04, 0.09),
                ] {
                    scene.segment(pos, p.transform_point3(corner), color);
                }
            }
        }
    }
    for h in sample_headers(r, "slam/loops", lo, t, 64)? {
        let v = load_json(r, h)?;
        if let Some(mt) = v["matched_ns"].as_i64() {
            let a = r.json("slam/pose", mt)?.as_ref().and_then(pose);
            let b = r.json("slam/pose", h.capture_ns)?.as_ref().and_then(pose);
            if let (Some(a), Some(b)) = (a, b) {
                scene.segment(
                    a.w_axis.truncate(),
                    b.w_axis.truncate(),
                    [255, 74, 109, 255],
                );
            }
        }
    }
    if l.map {
        // This layer explicitly displays a postprocessed map, including during earlier playback.
        if let Some(latest) = r.latest("slam/final_map", last)? {
            for h in r.range("slam/final_map", latest.capture_ns, latest.capture_ns, 32)? {
                let v = load_json(r, h)?;
                if let Some(a) = v.as_array() {
                    for p in a.iter().take(4096) {
                        if let (Some(x), Some(y), Some(z)) =
                            (p[0].as_f64(), p[1].as_f64(), p[2].as_f64())
                        {
                            scene.point(Vec3::new(x as f32, y as f32, z as f32), CLOUD);
                        }
                    }
                }
            }
        }
    }
    let state = r.json("slam/state", t)?.unwrap_or_default();
    let since = t.saturating_sub(5_000_000_000).max(lo);
    let mut latency = Vec::new();
    let mut accel = Vec::new();
    for h in sample_headers(r, "slam/state", since, t, 72)? {
        if let Some(ms) = load_json(r, h)?["processing_ms"].as_f64() {
            latency.push((h.capture_ns, ms as f32));
        }
    }
    for h in sample_headers(r, "robot/imu", since, t, 72)? {
        if let Some(x) = load_json(r, h)?[0].as_f64() {
            accel.push((h.capture_ns, x as f32));
        }
    }
    let latest_event = r.json("diagnostics/markers", t)?.unwrap_or_default();
    let previous_event = match t.checked_sub(1) {
        Some(before) => r
            .latest("diagnostics/markers", before)?
            .map(|h| h.capture_ns),
        None => None,
    };
    let next_event = match t.checked_add(1) {
        Some(after) => r
            .range("diagnostics/markers", after, i64::MAX, 1)?
            .first()
            .map(|h| h.capture_ns),
        None => None,
    };
    Ok(Snapshot {
        t,
        scene,
        image: raster,
        frame,
        state,
        tracks,
        latency,
        accel,
        latest_event,
        next_event,
        previous_event,
        diag_ms: start.elapsed().as_secs_f64() * 1000.,
    })
}
