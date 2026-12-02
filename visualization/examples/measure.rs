use anyhow::{ensure, Context, Result};
use p4_telemetry::{
    sdk::Observation,
    session::{read_snapshot, snapshot, Layers},
    spatial::{Orbit, Renderer, Scene},
    store::{Reader, Writer},
};
use serde_json::json;
use std::{path::Path, time::Instant};
fn quant(mut xs: Vec<f64>) -> serde_json::Value {
    xs.sort_by(f64::total_cmp);
    json!({"n":xs.len(),"median":xs[(xs.len()-1)/2],"p95":xs[((xs.len()-1)*95).div_ceil(100)]})
}
fn ram() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find(|l| l.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}
fn large(path: &Path) -> Result<()> {
    let mut writer = Writer::create(path)?;
    // An uncompressed 512×512 RGB camera, 1,024 frames. Generating once isolates access cost.
    let mut frame = b"P6\n512 512\n255\n".to_vec();
    frame.extend((0..512 * 512 * 3u32).map(|n| n.wrapping_mul(2654435761).rotate_left(7) as u8));
    for i in 0..1024 {
        writer.log(
            "camera/rgb",
            "camera_optical",
            i * 33333333,
            i * 33333333 + 1000000,
            Observation::Rgb(&frame),
        )?;
    }
    writer.finish()
}
fn large_seeks(path: &Path) -> Result<()> {
    let r = Reader::open(path)?;
    let mut samples = Vec::new();
    let mut seed = 4788u64;
    for _ in 0..80 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let t = (seed % 1024) as i64 * 33333333;
        let now = Instant::now();
        let h = r.latest("camera/rgb", t)?.context("missing header")?;
        let data = p4_telemetry::session::image(&r, h, false)?;
        ensure!(data.dimensions() == (512, 512) && h.capture_ns == t);
        samples.push(now.elapsed().as_secs_f64() * 1000.);
    }
    println!(
        "{}",
        json!({"workload":"selective image load and decode","file_bytes":std::fs::metadata(path)?.len(),"peak_rss_kib":ram(),"random_seek_ms":quant(samples)})
    );
    Ok(())
}
fn seeks(path: &Path, n: usize) -> Result<()> {
    let r = Reader::open(path)?;
    let (lo, hi) = r.bounds()?.context("empty")?;
    let layers = Layers {
        depth: false,
        map: true,
        reference: true,
        online: false,
    };
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut seed = 4788u64;
    for i in 0..=n {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        let t = lo + (seed % ((hi - lo) as u64 + 1)) as i64;
        let mut identity = None;
        for grouped in [i % 2 == 0, i % 2 != 0] {
            let start = Instant::now();
            let s = if grouped {
                snapshot(&r, t, layers)?
            } else {
                read_snapshot(&r, t, layers)?
            };
            let ms = start.elapsed().as_secs_f64() * 1000.;
            let id = (
                s.frame.map(|h| h.seq),
                s.tracks.len(),
                s.state,
                s.scene.points.len(),
                s.image.map(|v| v.into_raw()),
            );
            if let Some(ref other) = identity {
                ensure!(&id == other, "snapshot mismatch");
            } else {
                identity = Some(id);
            }
            if i > 0 {
                if grouped {
                    b.push(ms);
                } else {
                    a.push(ms);
                }
            }
        }
    }
    println!(
        "{}",
        json!({"workload":"matched full viewer snapshots","file_bytes":std::fs::metadata(path)?.len(),"autocommit_ms":quant(a),"single_transaction_ms":quant(b),"peak_rss_kib":ram(),"seed":4788})
    );
    Ok(())
}
fn pixels(renderer: &Renderer, d: &wgpu::Device, q: &wgpu::Queue) -> Result<Vec<u8>> {
    let pitch = renderer.width * 4;
    ensure!(pitch % 256 == 0);
    let buf = d.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (pitch * renderer.height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut e = d.create_command_encoder(&Default::default());
    e.copy_texture_to_buffer(
        renderer.texture.as_image_copy(),
        wgpu::ImageCopyBuffer {
            buffer: &buf,
            layout: wgpu::ImageDataLayout {
                offset: 0,
                bytes_per_row: Some(pitch),
                rows_per_image: None,
            },
        },
        wgpu::Extent3d {
            width: renderer.width,
            height: renderer.height,
            depth_or_array_layers: 1,
        },
    );
    q.submit(Some(e.finish()));
    let (tx, rx) = std::sync::mpsc::channel();
    buf.slice(..).map_async(wgpu::MapMode::Read, move |s| {
        tx.send(s).ok();
    });
    d.poll(wgpu::Maintain::Wait);
    rx.recv()??;
    let result = buf.slice(..).get_mapped_range().to_vec();
    Ok(result)
}
async fn gpu() -> Result<()> {
    let inst = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: p4_telemetry::native_backends(),
        ..Default::default()
    });
    let adapter = inst
        .request_adapter(&wgpu::RequestAdapterOptions::default())
        .await
        .context("no adapter")?;
    let (d, q) = adapter.request_device(&Default::default(), None).await?;
    let mut scene = Scene::default();
    for i in 0..40000 {
        let x = i % 200;
        let y = i / 200;
        scene.point(
            glam::Vec3::new(
                x as f32 * 0.018 - 1.8,
                (x as f32 * 0.07).sin() * 0.26,
                y as f32 * 0.018 - 1.8,
            ),
            [64, 212, 170, 255],
        );
    }
    let mut renderer = Renderer::new(&d, 640, 480);
    renderer.upload(&d, &q, &scene)?;
    let mut a = Vec::new();
    let mut b = Vec::new();
    for rep in 0..6 {
        let mut baseline = None;
        for retained in [rep % 2 == 0, rep % 2 != 0] {
            let begin = Instant::now();
            for i in 0..20 {
                // Four camera changes across twenty UI frames, remaining input updates controls only.
                let orbit = Orbit {
                    yaw: 0.6 + (i / 5) as f32 * 0.1,
                    ..Default::default()
                };
                if !retained || i % 5 == 0 {
                    renderer.draw(&d, &q, &orbit);
                }
                d.poll(wgpu::Maintain::Wait);
            }
            let ms = begin.elapsed().as_secs_f64() * 1000. / 20.;
            if rep != 0 {
                if retained {
                    b.push(ms);
                } else {
                    a.push(ms);
                }
            }
            let img = pixels(&renderer, &d, &q)?;
            ensure!(
                img.as_chunks::<4>()
                    .0
                    .iter()
                    .filter(|px| px[1] > 150)
                    .count()
                    > 40,
                "empty geometry"
            );
            if let Some(ref original) = baseline {
                ensure!(&img == original, "pixel mismatch");
            } else {
                baseline = Some(img);
            }
        }
    }
    println!(
        "{}",
        json!({"workload":"spatial rendering cost per UI update, four orbits per twenty updates","adapter":format!("{:?}",adapter.get_info()),"resolution":[640,480],"points":40000,"redraw_every_update_ms":quant(a),"retain_static_viewport_ms":quant(b),"identical_pixels":true})
    );
    Ok(())
}
fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("gpu") => pollster::block_on(gpu()),
        Some("large") => large(Path::new(args.get(1).context("new recording path")?)),
        Some("large-seeks") => large_seeks(Path::new(args.get(1).context("large recording")?)),
        Some("seeks") => seeks(
            Path::new(args.get(1).context("recording")?),
            args.get(2).map_or(Ok(10), |v| v.parse())?,
        ),
        _ => anyhow::bail!("expected gpu, large PATH, large-seeks PATH or seeks PATH [count]"),
    }
}
