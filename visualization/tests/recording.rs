use anyhow::Result;
use p4_telemetry::{
    sdk::Observation,
    session::pose,
    store::{Entity, Kind, Reader, Writer, CHUNK},
};
use serde_json::json;
use tempfile::tempdir;

#[test]
fn recovery_live_visibility_order_and_chunks() -> Result<()> {
    let tmp = tempdir()?;
    let path = tmp.path().join("test.p4db");
    let mut w = Writer::create(&path)?;
    let id = w.register(&Entity {
        path: "camera/rgb".into(),
        kind: Kind::Color,
        frame: "camera".into(),
    })?;
    let same = Reader::open(&path)?;
    assert!(!same.complete()?);
    let bytes = vec![17; CHUNK * 2 + 9];
    w.append(id, 21, 24, Some(&bytes))?;
    w.append(id, -4, 2, Some(b"first"))?;
    w.append(id, 21, 23, None)?;
    assert!(same.bounds()?.is_none());
    w.flush()?;
    assert_eq!(same.bounds()?, Some((-4, 21)));
    let records = same.range("camera/rgb", -5, 22, 20)?;
    assert_eq!(records.len(), 3);
    assert_eq!(same.read(records[1])?, bytes);
    assert!(same.latest("camera/rgb", 21)?.unwrap().missing);
    assert_eq!(
        same.page("camera/rgb", (21, records[1].seq), 21, 5)?[0].seq,
        records[2].seq
    );
    let sampled = same.sampled("camera/rgb", -4, 21, 4)?;
    assert_eq!(
        sampled.iter().map(|h| h.seq).collect::<Vec<_>>(),
        vec![records[0].seq, records[2].seq]
    );
    w.append(id, 30, 30, Some(b"uncommitted"))?;
    drop(w);
    assert!(!same.complete()?);
    assert_eq!(same.bounds()?, Some((-4, 21)));
    Ok(())
}
#[test]
fn registration_validation_and_anchor() -> Result<()> {
    let tmp = tempdir()?;
    let path = tmp.path().join("test.p4db");
    let mut w = Writer::create(&path)?;
    w.log(
        "reference/pose",
        "world",
        1,
        1,
        Observation::Pose([5., 2., 7., 0., 0., 0., 1.]),
    )?;
    w.log(
        "reference/pose",
        "world",
        3,
        3,
        Observation::Pose([6., 2., 7., 0., 0., 0., 1.]),
    )?;
    w.log("slam/pose", "map", 2, 2, Observation::Missing(Kind::Pose))?;
    w.log(
        "slam/pose",
        "map",
        3,
        3,
        Observation::Pose([1., 0., 0., 0., 0., 0., 1.]),
    )?;
    assert!(w
        .log("slam/pose", "body", 4, 4, Observation::Scalar(1.))
        .is_err());
    assert!(w
        .log("bad", "map", 5, 5, Observation::Pose([0.; 7]))
        .is_err());
    w.finish()?;
    let r = Reader::open(&path)?;
    assert!(r.complete()?);
    assert_eq!(r.first_common("slam/pose", "reference/pose")?, Some(3));
    assert!(pose(&json!([2, 3, 4, 0, 0, 0, 0])).is_none());
    assert!(Writer::create(&path).is_err());
    Ok(())
}
#[test]
fn storage_corruption_is_reported() -> Result<()> {
    let tmp = tempdir()?;
    let path = tmp.path().join("test.p4db");
    let mut w = Writer::create(&path)?;
    w.log("imu/x", "imu", 1, 2, Observation::Scalar(3.))?;
    w.finish()?;
    rusqlite::Connection::open(&path)?.execute("DELETE FROM chunks", [])?;
    let r = Reader::open(&path)?;
    assert!(r.json("imu/x", 1).is_err());
    Ok(())
}
