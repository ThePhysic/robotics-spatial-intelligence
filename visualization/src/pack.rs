use super::store::{Entity, Kind, Writer, MAX_SAMPLE};
use anyhow::{ensure, Context, Result};
use csv::StringRecord;
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};

struct Row<'a> {
    names: &'a StringRecord,
    data: &'a StringRecord,
}
impl Row<'_> {
    fn get(&self, name: &str) -> Result<&str> {
        let i = self
            .names
            .iter()
            .position(|s| s == name)
            .with_context(|| format!("missing column {name}"))?;
        self.data.get(i).context("short CSV row")
    }
    fn time(&self, name: &str) -> Result<i64> {
        Ok(self.get(name)?.parse()?)
    }
    fn num(&self, name: &str) -> Result<f64> {
        let x: f64 = self.get(name)?.parse()?;
        ensure!(x.is_finite(), "nonfinite {name}");
        Ok(x)
    }
    fn nums(&self, cols: &[&str]) -> Result<Vec<f64>> {
        cols.iter().map(|c| self.num(c)).collect()
    }
}
fn rows(path: PathBuf, optional: bool, mut f: impl FnMut(Row<'_>) -> Result<()>) -> Result<()> {
    if optional && !path.exists() {
        return Ok(());
    }
    let mut r = csv::Reader::from_path(&path)?;
    let headers = r.headers()?.clone();
    for (i, row) in r.records().enumerate() {
        f(Row {
            names: &headers,
            data: &row?,
        })
        .with_context(|| format!("{} row {}", path.display(), i + 2))?;
    }
    Ok(())
}
fn register(w: &Writer, path: &str, kind: Kind, frame: &str) -> Result<i64> {
    w.register(&Entity {
        path: path.into(),
        kind,
        frame: frame.into(),
    })
}
fn append(w: &mut Writer, id: i64, t: i64, v: Value) -> Result<()> {
    w.append(id, t, t, Some(&serde_json::to_vec(&v)?))
}
fn image_bytes(obs: &Path, rel: &str) -> Result<Option<Vec<u8>>> {
    if rel.is_empty() {
        return Ok(None);
    }
    let path = obs.join(rel).canonicalize()?;
    ensure!(path.starts_with(obs), "image outside observation directory");
    ensure!(
        fs::metadata(&path)?.len() <= MAX_SAMPLE as u64,
        "image exceeds sample budget"
    );
    Ok(Some(fs::read(path)?))
}
fn check_source_finalized(root: &Path) -> Result<()> {
    for relative in [
        "INCOMPLETE",
        "observations/INCOMPLETE",
        "estimate/INCOMPLETE",
    ] {
        let marker = root.join(relative);
        ensure!(
            !marker
                .try_exists()
                .with_context(|| format!("check {}", marker.display()))?,
            "source recording is incomplete: {}",
            marker.display()
        );
    }
    Ok(())
}

pub fn pack(root: &Path, out: &Path) -> Result<()> {
    check_source_finalized(root)?;
    let obs = root.join("observations").canonicalize()?;
    let mut w = Writer::create(out)?;
    let rgb = register(&w, "camera/rgb", Kind::Color, "camera_optical")?;
    let depth = register(&w, "camera/depth", Kind::Depth, "camera_optical")?;
    let mut first = i64::MAX;
    let mut last = i64::MIN;
    rows(obs.join("frames.csv"), false, |r| {
        let t = r.time("capture_ns")?;
        let d = r.time("delivery_ns")?;
        for (id, col) in [(rgb, "rgb"), (depth, "depth")] {
            w.append(id, t, d, image_bytes(&obs, r.get(col)?)?.as_deref())?;
        }
        first = first.min(t);
        last = last.max(t);
        Ok(())
    })?;
    ensure!(first <= last, "session has no camera frames");
    let cal = register(
        &w,
        "camera/calibration",
        Kind::Calibration,
        "camera_optical",
    )?;
    append(
        &mut w,
        cal,
        first,
        serde_json::from_slice(&fs::read(obs.join("calibration.json"))?)?,
    )?;
    let imu = register(&w, "robot/imu", Kind::Vector, "imu")?;
    rows(obs.join("imu.csv"), true, |r| {
        w.append(
            imu,
            r.time("capture_ns")?,
            r.time("delivery_ns")?,
            Some(&serde_json::to_vec(
                &r.nums(&["ax", "ay", "az", "gx", "gy", "gz"])?,
            )?),
        )
    })?;
    for (file, entity, frame) in [
        ("reference/trajectory.csv", "reference/pose", "world"),
        ("estimate/trajectory.csv", "slam/pose", "map"),
        ("estimate/online.csv", "slam/online", "map"),
        ("estimate/keyframes.csv", "slam/keyframe", "map"),
    ] {
        if !root.join(file).exists() {
            continue;
        }
        let id = register(&w, entity, Kind::Pose, frame)?;
        rows(root.join(file), false, |r| {
            append(
                &mut w,
                id,
                r.time("capture_ns")?,
                json!(r.nums(&["tx", "ty", "tz", "qx", "qy", "qz", "qw"])?),
            )
        })?;
    }
    let state = register(&w, "slam/state", Kind::State, "")?;
    let markers = register(&w, "diagnostics/markers", Kind::Event, "")?;
    let mut previous_state = String::new();
    rows(root.join("estimate/states.csv"), true, |r| {
        let current = r.get("state")?;
        if current != previous_state {
            append(
                &mut w,
                markers,
                r.time("capture_ns")?,
                json!({"kind":"tracking","detail":current}),
            )?;
            previous_state = current.into();
        }
        let mut fields = serde_json::Map::new();
        fields.insert("state".into(), r.get("state")?.into());
        for name in [
            "features",
            "matches",
            "inliers",
            "keyframes",
            "landmarks",
            "reprojection_px",
            "processing_ms",
        ] {
            let v = r
                .get(name)?
                .parse::<f64>()
                .ok()
                .filter(|x| x.is_finite())
                .map_or(Value::Null, Value::from);
            fields.insert(name.into(), v);
        }
        append(&mut w, state, r.time("capture_ns")?, fields.into())
    })?;
    let event = register(&w, "simulation/events", Kind::Event, "")?;
    rows(root.join("events.csv"), true, |r| {
        let kind = r.get("kind")?;
        let t = r.time("capture_ns")?;
        let v = json!({"kind":kind,"detail":r.get("detail")?});
        if !matches!(
            kind,
            "imu_capture" | "imu_delivery" | "camera_capture" | "camera_delivery"
        ) {
            append(&mut w, markers, t, v.clone())?;
        }
        append(&mut w, event, t, v)
    })?;
    let loops = register(&w, "slam/loops", Kind::Loop, "map")?;
    rows(root.join("estimate/loops.csv"), true, |r| {
        let t = r.time("capture_ns")?;
        let matched = r.time("matched_ns")?;
        append(
            &mut w,
            markers,
            t,
            json!({"kind":"verified loop","detail":format!("Matched {matched} ns")}),
        )?;
        append(
            &mut w,
            loops,
            t,
            json!({"matched_ns":matched,"inliers":r.time("inliers")?,"reprojection_px":r.num("reprojection_px")?}),
        )
    })?;
    let tracks = register(&w, "slam/tracks", Kind::Tracks, "camera_optical")?;
    let mut stamp = None;
    let mut values = Vec::new();
    rows(root.join("estimate/tracks.csv"), true, |r| {
        let t = r.time("capture_ns")?;
        if stamp.is_some_and(|old| old != t) || values.len() == 4096 {
            append(&mut w, tracks, stamp.unwrap(), json!(values))?;
            values.clear();
        }
        values.push(json!([r.num("u")?, r.num("v")?, r.time("landmark_id")?]));
        stamp = Some(t);
        Ok(())
    })?;
    if let Some(t) = stamp {
        append(&mut w, tracks, t, json!(values))?;
    }
    let map = register(&w, "slam/final_map", Kind::Points, "map")?;
    let mut points = Vec::new();
    rows(root.join("estimate/landmarks.csv"), true, |r| {
        points.push(r.nums(&["x", "y", "z"])?);
        if points.len() == 4096 {
            append(&mut w, map, last, json!(points))?;
            points.clear();
        }
        Ok(())
    })?;
    if !points.is_empty() {
        append(&mut w, map, last, json!(points))?;
    }
    check_source_finalized(root)?;
    w.finish()
}
