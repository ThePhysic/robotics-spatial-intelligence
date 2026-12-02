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
