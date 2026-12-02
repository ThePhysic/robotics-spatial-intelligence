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

/// Both adapters write a sidecar row for each successfully associated depth image,
/// in frame-manifest order. Consume it in lockstep without retaining a session in memory.
struct PairTimes {
    records: csv::StringRecordsIntoIter<fs::File>,
    columns: StringRecord,
    ros: bool,
}
impl PairTimes {
    fn open(obs: &Path) -> Result<Option<Self>> {
        let public = obs.join("association.csv");
        let live = obs.join("timing.csv");
        let ros = live.try_exists()?;
        ensure!(
            !(ros && public.try_exists()?),
            "ambiguous depth timing sources"
        );
        let path = if ros { live } else { public };
        if !path.try_exists()? {
            return Ok(None);
        }
        let mut input = csv::Reader::from_path(path)?;
        let columns = input.headers()?.clone();
        Ok(Some(Self {
            records: input.into_records(),
            columns,
            ros,
        }))
    }
    fn next(&mut self, rgb: i64, delivery: i64) -> Result<(i64, i64)> {
        let data = self.records.next().context("missing depth timing row")??;
        let row = Row {
            names: &self.columns,
            data: &data,
        };
        let (color, depth, offset) = if self.ros {
            ensure!(
                row.time("pair_receipt_ns")? == delivery,
                "inconsistent ROS receipt time"
            );
            ("rgb_capture_ns", "depth_capture_ns", "pair_offset_ns")
        } else {
            ("capture_ns", "depth_ns", "offset_ns")
        };
        let depth = row.time(depth)?;
        ensure!(
            row.time(color)? == rgb && depth.checked_sub(rgb) == Some(row.time(offset)?),
            "inconsistent depth association"
        );
        if self.ros {
            ensure!(
                delivery >= rgb.max(depth),
                "pair received before acquisition"
            );
        }
        // Public datasets record exposures, not device receipt. Legacy imports used RGB time.
        Ok((depth, delivery.max(rgb).max(depth)))
    }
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
    let mut times = PairTimes::open(&obs)?;
    let session = obs.join("session.json");
    let meta: Value = if session.try_exists()? {
        serde_json::from_reader(fs::File::open(session)?)?
    } else {
        Value::Null
    };
    let optical = match meta.get("optical_frame") {
        Some(frame) => frame
            .as_str()
            .filter(|s| !s.is_empty())
            .context("invalid optical_frame")?,
        None => "camera_optical",
    };
    let mut w = Writer::create(out)?;
    let rgb = register(&w, "camera/rgb", Kind::Color, optical)?;
    let depth = register(&w, "camera/depth", Kind::Depth, optical)?;
    let pair = times
        .as_ref()
        .map(|_| register(&w, "camera/pair", Kind::Event, optical))
        .transpose()?;
    let mut first = i64::MAX;
    let mut last = i64::MIN;
    rows(obs.join("frames.csv"), false, |r| {
        let t = r.time("capture_ns")?;
        let d = r.time("delivery_ns")?;
        let depth_file = r.get("depth")?;
        let (depth_t, available) = match (&mut times, pair) {
            (Some(sidecar), Some(id)) if !depth_file.is_empty() => {
                let (depth_t, available) = sidecar.next(t, d)?;
                w.append(id, t, available, Some(&serde_json::to_vec(&json!({
                    "kind":"depth association","detail":format!("Depth acquired at {depth_t} ns"),
                    "rgb_capture_ns":t,"depth_capture_ns":depth_t
                }))?))?;
                (depth_t, available)
            }
            _ => (t, d),
        };
        w.append(
            rgb,
            t,
            available,
            image_bytes(&obs, r.get("rgb")?)?.as_deref(),
        )?;
        w.append(
            depth,
            depth_t,
            available,
            image_bytes(&obs, depth_file)?.as_deref(),
        )?;
        first = first.min(t).min(depth_t);
        last = last.max(t);
        Ok(())
    })?;
    ensure!(
        times.as_mut().is_none_or(|s| s.records.next().is_none()),
        "unmatched depth timing row"
    );
    ensure!(first <= last, "session has no camera frames");
    let cal = register(&w, "camera/calibration", Kind::Calibration, optical)?;
    append(
        &mut w,
        cal,
        first,
        serde_json::from_slice(&fs::read(obs.join("calibration.json"))?)?,
    )?;
    let mut imu = None;
    rows(obs.join("imu.csv"), true, |r| {
        let frame = if r.names.iter().any(|s| s == "frame_id") {
            r.get("frame_id")?
        } else {
            "imu"
        };
        ensure!(!frame.is_empty(), "empty IMU frame");
        let (id, registered_frame) = match &imu {
            Some(entry) => entry,
            None => imu.insert((
                register(&w, "robot/imu", Kind::Vector, frame)?,
                frame.to_owned(),
            )),
        };
        ensure!(
            registered_frame == frame,
            "IMU frame changed within recording"
        );
        w.append(
            *id,
            r.time("capture_ns")?,
            r.time("delivery_ns")?,
            Some(&serde_json::to_vec(
                &r.nums(&["ax", "ay", "az", "gx", "gy", "gz"])?,
            )?),
        )
    })?;
    let dataset = root.join("dataset.json");
    let marker_reference = dataset.try_exists()?
        && serde_json::from_reader::<_, Value>(fs::File::open(dataset)?)?["family"] == "bonn";
    let reference = if marker_reference {
        "reference/marker_pose"
    } else {
        "reference/pose"
    };
    let mut estimate_ids = Vec::new();
    for (file, entity, frame) in [
        ("reference/trajectory.csv", reference, "world"),
        ("estimate/trajectory.csv", "slam/pose", "map"),
        ("estimate/online.csv", "slam/online", "map"),
        ("estimate/keyframes.csv", "slam/keyframe", "map"),
    ] {
        if !root.join(file).exists() {
            continue;
        }
        let id = register(&w, entity, Kind::Pose, frame)?;
        if matches!(entity, "slam/online" | "slam/pose") {
            estimate_ids.push(id);
        }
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
    let tracks = register(&w, "slam/tracks", Kind::Tracks, optical)?;
    let markers = register(&w, "diagnostics/markers", Kind::Event, "")?;
    let mut previous_state = String::new();
    rows(root.join("estimate/states.csv"), true, |r| {
        let current = r.get("state")?;
        let t = r.time("capture_ns")?;
        if !matches!(current, "tracking" | "degraded" | "relocalized") {
            for id in &estimate_ids {
                w.append(*id, t, t, None)?;
            }
            w.append(tracks, t, t, None)?;
        } else if r.time("matches")? == 0 {
            w.append(tracks, t, t, None)?;
        }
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
