use anyhow::Result;
use p4_telemetry::store::Reader;
use std::{fs, path::Path, process::Command};
use tempfile::tempdir;

fn session(root: &Path) -> Result<()> {
    let observations = root.join("observations");
    fs::create_dir(&observations)?;
    fs::create_dir(root.join("estimate"))?;
    fs::write(
        observations.join("frames.csv"),
        "capture_ns,delivery_ns,rgb,depth\n4,6,,\n",
    )?;
    fs::write(
        observations.join("calibration.json"),
        r#"{"width":2,"height":1,"depth_scale":1000}"#,
    )?;
    Ok(())
}

#[test]
fn pack_refuses_each_incomplete_source_before_creating_output() -> Result<()> {
    let tmp = tempdir()?;
    session(tmp.path())?;
    let output = tmp.path().join("recording.p4db");
    for relative in [
        "INCOMPLETE",
        "observations/INCOMPLETE",
        "estimate/INCOMPLETE",
    ] {
        let marker = tmp.path().join(relative);
        fs::write(&marker, "interrupted\n")?;
        let attempt = Command::new(env!("CARGO_BIN_EXE_p4"))
            .arg("pack")
            .arg(tmp.path())
            .arg(&output)
            .output()?;
        assert!(!attempt.status.success(), "{relative} accepted");
        assert!(String::from_utf8_lossy(&attempt.stderr).contains("source recording is incomplete"));
        assert!(!output.exists());
        fs::remove_file(marker)?;
    }
    let complete = Command::new(env!("CARGO_BIN_EXE_p4"))
        .arg("pack")
        .arg(tmp.path())
        .arg(&output)
        .status()?;
    assert!(complete.success());
    let reader = Reader::open(&output)?;
    assert!(reader.complete()?);
    let frame = reader.latest("camera/rgb", 4)?.unwrap();
    assert!(frame.missing);
    assert_eq!(frame.delivery_ns, 6);
    Ok(())
}

#[test]
fn public_and_ros_depth_associations_keep_sensor_timestamps() -> Result<()> {
    for ros in [false, true] {
        let tmp = tempdir()?;
        session(tmp.path())?;
        let obs = tmp.path().join("observations");
        let t = 1_614_323_001_000_000_001_i64;
        let delivery = if ros { t + 12 } else { t };
        fs::write(
            obs.join("frames.csv"),
            format!("capture_ns,delivery_ns,rgb,depth\n{t},{delivery},rgb.ppm,d.pgm\n"),
        )?;
        fs::write(
            obs.join("session.json"),
            r#"{"optical_frame":"robot/front_optical"}"#,
        )?;
        fs::write(obs.join("imu.csv"), format!("capture_ns,delivery_ns,ax,ay,az,gx,gy,gz,frame_id\n{t},{delivery},0,0,1,0,0,0,front_imu\n"))?;
        fs::write(obs.join("rgb.ppm"), b"P6\n1 1\n255\n\xff\x00\x00")?;
        fs::write(obs.join("d.pgm"), b"P5\n1 1\n255\n\x01")?;
        if ros {
            fs::write(obs.join("timing.csv"),format!("rgb_capture_ns,depth_capture_ns,pair_receipt_ns,pair_offset_ns\n{t},{},{delivery},7\n", t+7))?;
        } else {
            fs::write(
                obs.join("association.csv"),
                format!("capture_ns,depth_ns,offset_ns\n{t},{},7\n", t + 7),
            )?;
        }
        let out = tmp.path().join("recording.p4db");
        p4_telemetry::pack::pack(tmp.path(), &out)?;
        let r = Reader::open(&out)?;
        assert!(r.latest("camera/depth", t)?.is_none());
        let depth = r.latest("camera/depth", t + 7)?.unwrap();
        assert_eq!(depth.capture_ns, t + 7);
        assert_eq!(depth.delivery_ns, delivery.max(t + 7));
        assert_eq!(
            r.latest("camera/rgb", t)?.unwrap().delivery_ns,
            depth.delivery_ns
        );
        assert_eq!(
            r.json("camera/pair", t)?.unwrap()["depth_capture_ns"],
            t + 7
        );
        for e in r.entities()? {
            if e.path.starts_with("camera/") || e.path == "slam/tracks" {
                assert_eq!(e.frame, "robot/front_optical");
            }
            if e.path == "robot/imu" {
                assert_eq!(e.frame, "front_imu");
            }
        }
    }
    Ok(())
}

#[test]
fn loss_clears_held_poses_and_feature_tracks() -> Result<()> {
    let tmp = tempdir()?;
    session(tmp.path())?;
    let estimate = tmp.path().join("estimate");
    for name in ["trajectory.csv", "online.csv"] {
        fs::write(
            estimate.join(name),
            "capture_ns,tx,ty,tz,qx,qy,qz,qw\n3,0,0,0,0,0,0,1\n",
        )?;
    }
    fs::write(estimate.join("states.csv"),"capture_ns,state,features,matches,inliers,keyframes,landmarks,reprojection_px,processing_ms\n3,tracking,4,4,3,1,1,1,1\n4,lost,0,0,0,1,1,,1\n")?;
    fs::write(
        estimate.join("tracks.csv"),
        "capture_ns,u,v,landmark_id\n3,0,0,1\n",
    )?;
    let out = tmp.path().join("recording.p4db");
    p4_telemetry::pack::pack(tmp.path(), &out)?;
    let r = Reader::open(&out)?;
    for stream in ["slam/pose", "slam/online", "slam/tracks"] {
        assert!(!r.latest(stream, 3)?.unwrap().missing);
        assert!(r.latest(stream, 4)?.unwrap().missing);
    }
    Ok(())
}
