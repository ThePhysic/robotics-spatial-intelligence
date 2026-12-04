use crate::{
    session::{image, sample_headers},
    store::Reader,
};
use anyhow::{ensure, Context, Result};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Cursor, Read, Write},
    net::{TcpListener, TcpStream},
    path::Path,
    time::Duration,
};

fn content(db: &Reader, target: &str) -> Result<(&'static str, Vec<u8>)> {
    if target == "/" {
        return Ok((
            "text/html; charset=utf-8",
            include_bytes!("../web/index.html").to_vec(),
        ));
    }
    if target == "/replay.css" {
        return Ok((
            "text/css; charset=utf-8",
            include_bytes!("../web/replay.css").to_vec(),
        ));
    }
    if target == "/replay.js" {
        return Ok((
            "text/javascript; charset=utf-8",
            include_bytes!("../web/replay.js").to_vec(),
        ));
    }
    if target == "/info" {
        let (a, b) = db.bounds()?.unwrap_or((0, 0));
        return Ok((
            "application/json",
            serde_json::to_vec(
                &json!({"start":a.to_string(),"end":b.to_string(),"complete":db.complete()?}),
            )?,
        ));
    }
    let (route, query) = target.split_once('?').context("expected a query")?;
    let (key, value) = query.split_once('=').context("expected a query value")?;
    let t = value.parse::<i64>()?;
    match route {
        "/image" => {
            let h = match key {
                "t" => db.latest("camera/rgb", t)?,
                "seq" => db.by_seq("camera/rgb", t)?,
                _ => anyhow::bail!("unknown image query"),
            }
            .filter(|v| !v.missing)
            .context("image missing")?;
            let mut bytes = Cursor::new(Vec::new());
            image(db, h, false)?.write_to(&mut bytes, image::ImageFormat::Png)?;
            Ok(("image/png", bytes.into_inner()))
        }
        "/state" => {
            ensure!(key == "t", "expected timestamp");
            let lo = db.bounds()?.map_or(t, |v| v.0);
            let frame = db.latest("camera/rgb", t)?;
            let mut trajectory = Vec::new();
            for h in sample_headers(db, "slam/pose", lo, t, 128)? {
                if !h.missing {
                    let p: Value = serde_json::from_slice(&db.read(h)?)?;
                    trajectory.push(json!([p[0], p[2]]));
                }
            }
            Ok((
                "application/json",
                serde_json::to_vec(
                    &json!({"capture":frame.map(|v|v.capture_ns.to_string()),"image_seq":frame.map(|v|v.seq.to_string()),"missing":frame.is_none_or(|v|v.missing),"state":db.json("slam/state",t)?,"marker":db.json("diagnostics/markers",t)?,"trajectory":trajectory}),
                )?,
            ))
        }
        _ => anyhow::bail!("unknown resource"),
    }
}
fn handle(db: &Reader, mut stream: TcpStream) -> Result<()> {
    stream.set_read_timeout(Some(Duration::from_secs(2)))?;
    stream.set_write_timeout(Some(Duration::from_secs(5)))?;
    let mut req = String::new();
    BufReader::new(&stream).take(2048).read_line(&mut req)?;
    let mut fields = req.split_ascii_whitespace();
    ensure!(fields.next() == Some("GET"), "GET required");
    let target = fields.next().unwrap_or("");
    let (status, mime, body) = match db.consistent(|db| content(db, target)) {
        Ok((m, d)) => ("200 OK", m, d),
        Err(_) => (
            "404 Not Found",
            "text/plain",
            b"Missing resource or observation".to_vec(),
        ),
    };
    write!(stream,"HTTP/1.1 {status}\r\nContent-Type: {mime}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",body.len())?;
    stream.write_all(&body)?;
    Ok(())
}
pub fn serve(path: &Path, port: u16) -> Result<()> {
    let db = Reader::open(path)?;
    let listener = TcpListener::bind(("127.0.0.1", port))?;
    println!("P4 browser replay at http://{}", listener.local_addr()?);
    for socket in listener.incoming() {
        if let Err(err) = handle(&db, socket?) {
            eprintln!("request: {err}");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{sdk::Observation, store::Writer};

    #[test]
    fn browser_keeps_exact_exposure_while_a_live_writer_revises_it() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let path = temp.path().join("live.p4db");
        let t = 1_614_323_001_000_000_001;
        let mut writer = Writer::create(&path)?;
        writer.log(
            "camera/rgb",
            "camera",
            t,
            t,
            Observation::Rgb(b"P6\n1 1\n255\n\xff\0\0"),
        )?;
        writer.flush()?;
        let r = Reader::open(&path)?;
        let state: Value = serde_json::from_slice(&content(&r, &format!("/state?t={t}"))?.1)?;
        assert_eq!(state["capture"], t.to_string());
        writer.log(
            "camera/rgb",
            "camera",
            t,
            t + 1,
            Observation::Missing(crate::store::Kind::Color),
        )?;
        writer.flush()?;
        assert!(content(&r, &format!("/image?t={t}")).is_err());
        let bytes = content(
            &r,
            &format!("/image?seq={}", state["image_seq"].as_str().unwrap()),
        )?
        .1;
        assert_eq!(
            ::image::load_from_memory(&bytes)?
                .to_rgb8()
                .get_pixel(0, 0)
                .0,
            [255, 0, 0]
        );
        Ok(())
    }
}
