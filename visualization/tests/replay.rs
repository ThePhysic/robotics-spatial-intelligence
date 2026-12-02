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
