use anyhow::Result;
use p4_telemetry::{
    session::{snapshot, Layers},
    store::{Entity, Kind, Reader, Writer},
};
use tempfile::tempdir;
fn entity(w: &Writer, path: &str, kind: Kind, frame: &str) -> Result<i64> {
    w.register(&Entity {
        path: path.into(),
        kind,
        frame: frame.into(),
    })
}

#[test]
fn blackout_recovery_exact_overlays_and_late_delivery() -> Result<()> {
    let tmp = tempdir()?;
    let path = tmp.path().join("live.p4db");
    let mut w = Writer::create(&path)?;
    let rgb = entity(&w, "camera/rgb", Kind::Color, "camera_optical")?;
    let tracks = entity(&w, "slam/tracks", Kind::Tracks, "camera_optical")?;
    let cal = entity(
        &w,
        "camera/calibration",
        Kind::Calibration,
        "camera_optical",
    )?;
    let points = entity(&w, "slam/final_map", Kind::Points, "map")?;
    let raster = b"P6\n2 1\n255\n\xff\x00\x00\x00\xff\x00";
    w.append(
        cal,
        0,
        0,
        Some(br#"{"width":2,"height":1,"depth_scale":1000}"#),
    )?;
    w.append(rgb, 0, 1, Some(raster))?;
    w.append(tracks, 0, 1, Some(b"[[1,0,12]]"))?;
    w.append(rgb, 4, 6, Some(raster))?;
    w.append(points, 4, 4, Some(b"[[0,1,2]]"))?;
    w.flush()?;
    let r = Reader::open(&path)?;
    let revision = r.revision()?;
    let layers = Layers {
        depth: false,
        map: false,
        reference: false,
        online: true,
    };
    let s = snapshot(&r, 2, layers)?;
    assert_eq!(s.image.unwrap().dimensions(), (2, 1));
    assert_eq!(s.tracks, vec![[0.5, 0.]]);
    w.append(rgb, 2, 9, None)?;
    w.flush()?;
    assert_ne!(revision, r.revision()?);
    let gap = snapshot(&r, 3, layers)?;
    assert!(gap.image.is_none() && gap.frame.unwrap().missing && gap.tracks.is_empty());
    let resumed = snapshot(&r, 4, layers)?;
    assert!(resumed.image.is_some() && resumed.tracks.is_empty());
    assert!(resumed.scene.points.is_empty());
    let postprocessed = snapshot(
        &r,
        0,
        Layers {
            map: true,
            ..layers
        },
    )?;
    assert_eq!(postprocessed.scene.points[0].p, [0., 1., 2.]);
    Ok(())
}

#[test]
fn missing_diagnostics_and_asynchronous_reference_at_epoch_scale() -> Result<()> {
    use p4_telemetry::{sdk::Observation, session::REF};
    let temp = tempdir()?;
    let path = temp.path().join("reference.p4db");
    let mut w = Writer::create(&path)?;
    let t = 1_614_323_001_000_000_001;
    for (name, kind) in [
        ("slam/state", Kind::State),
        ("robot/imu", Kind::Vector),
        ("slam/loops", Kind::Loop),
        ("slam/final_map", Kind::Points),
    ] {
        w.log(name, "", t, t, Observation::Missing(kind))?;
    }
    for (dt, x) in [(0, 10.), (2, 12.), (4, 14.), (2000, 16.)] {
        w.log(
            "reference/pose",
            "world",
            t + dt,
            t + dt,
            Observation::Pose([x, 0., 0., 0., 0., 0., 1.]),
        )?;
    }
    w.log(
        "reference/pose",
        "world",
        t + 3,
        t + 3,
        Observation::Missing(Kind::Pose),
    )?;
    w.log(
        "slam/pose",
        "map",
        t + 1,
        t + 1,
        Observation::Pose([0., 0., 0., 0., 0., 0., 1.]),
    )?;
    w.finish()?;
    let r = Reader::open(&path)?;
    let layers = Layers {
        depth: false,
        map: true,
        reference: true,
        online: false,
    };
    let first = snapshot(&r, t, layers)?;
    assert!(first.scene.points.is_empty());
    let s = snapshot(&r, t + 2000, layers)?;
    assert!(s.latency.is_empty() && s.accel.is_empty() && s.state.is_null());
    let points: Vec<_> = s
        .scene
        .points
        .iter()
        .filter(|v| v.color == REF)
        .map(|v| v.p[0])
        .collect();
    assert_eq!(points, vec![-1., 3., 5.]);
    assert_eq!(
        s.scene.lines.len(),
        2,
        "decimation must retain the explicit reference gap"
    );
    Ok(())
}
