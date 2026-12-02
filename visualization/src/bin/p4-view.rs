use anyhow::{Context, Result};
use eframe::{
    egui::{self, Color32, Pos2, Stroke, Vec2},
    egui_wgpu::RenderState,
};
use p4_telemetry::{
    session::{snapshot, Layers, Snapshot},
    spatial::{Orbit, Renderer},
    store::Reader,
};
use std::{
    path::PathBuf,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
    time::{Duration, Instant},
};

type Request = (i64, Layers, i64);
struct App {
    read: Reader,
    render: Renderer,
    rs: RenderState,
    spatial: egui::TextureId,
    camera: Option<egui::TextureHandle>,
    orbit: Orbit,
    tx: SyncSender<Request>,
    rx: Receiver<(Request, Result<Snapshot>)>,
    pending: bool,
    last: Option<Request>,
    display: Option<Snapshot>,
    layers: Layers,
    lo: i64,
    hi: i64,
    t: i64,
    playing: bool,
    speed: f32,
    clock: Instant,
    refresh: Instant,
    complete: bool,
    follow: bool,
    show_tracks: bool,
    error: String,
    smoke: bool,
    selected: Option<[f32; 3]>,
    last_draw: Option<glam::Mat4>,
    capture: Option<PathBuf>,
    capture_requested: bool,
    revision: i64,
    trim: Option<(i64, i64)>,
    inspected: Option<String>,
    catalog: Vec<p4_telemetry::store::Entity>,
}
impl App {
    fn new(
        ctx: &eframe::CreationContext<'_>,
        read: Reader,
        path: PathBuf,
        smoke: bool,
        t: Option<i64>,
        capture: Option<PathBuf>,
    ) -> Self {
        let rs = ctx
            .wgpu_render_state
            .clone()
            .expect("wgpu renderer requested");
        let render = Renderer::new(&rs.device, 720, 480);
        let spatial = rs.renderer.write().register_native_texture(
            &rs.device,
            &render.view,
            wgpu::FilterMode::Linear,
        );
        let (tx, jobs) = sync_channel::<Request>(1);
        let (out, rx) = sync_channel(1);
        let egui = ctx.egui_ctx.clone();
        std::thread::spawn(move || {
            let db = Reader::open(&path);
            while let Ok(req) = jobs.recv() {
                let result = match &db {
                    Ok(r) => snapshot(r, req.0, req.1),
                    Err(e) => Err(anyhow::anyhow!("{e}")),
                };
                if out.send((req, result)).is_err() {
                    break;
                }
                egui.request_repaint();
            }
        });
        let ((lo, hi), complete, revision) = read
            .consistent(|r| Ok((r.bounds()?.unwrap_or((0, 0)), r.complete()?, r.revision()?)))
            .unwrap_or_default();
        let catalog = read.entities().unwrap_or_default();
        Self {
            read,
            render,
            rs,
            spatial,
            camera: None,
            orbit: Orbit::default(),
            tx,
            rx,
            pending: false,
            last: None,
            display: None,
            layers: Layers {
                depth: false,
                map: true,
                reference: true,
                online: true,
            },
            lo,
            hi,
            t: t.unwrap_or(lo).clamp(lo, hi),
            playing: false,
            speed: 1.,
            clock: Instant::now(),
            refresh: Instant::now(),
            complete,
            follow: !complete,
            show_tracks: true,
            error: String::new(),
            smoke,
            selected: None,
            last_draw: None,
            capture,
            capture_requested: false,
            revision,
            trim: None,
            inspected: None,
            catalog,
        }
    }
    fn advance(&mut self, ctx: &egui::Context) {
        let now = Instant::now();
        if self.refresh.elapsed() > Duration::from_millis(500) && !self.complete {
            if let Ok((bounds, complete, version)) = self
                .read
                .consistent(|r| Ok((r.bounds()?, r.complete()?, r.revision()?)))
            {
                if let Some((lo, hi)) = bounds {
                    self.lo = lo;
                    self.hi = hi;
                    if self.follow {
                        self.t = hi;
                    }
                }
                self.complete = complete;
                if version != self.revision {
                    self.revision = version;
                    self.last = None;
                    self.catalog = self.read.entities().unwrap_or_default();
                }
            }
            self.refresh = now;
        }
        if self.playing {
            let end = self.trim.map_or(self.hi, |r| r.1);
            self.t = self
                .t
                .saturating_add(((now - self.clock).as_secs_f64() * self.speed as f64 * 1e9) as i64)
                .min(end);
            if self.t >= end {
                self.playing = false;
            }
        }
        self.clock = now;
        if let Ok((req, result)) = self.rx.try_recv() {
            self.pending = false;
            self.last = Some(req);
            self.last_draw = None;
            match result {
                Ok(mut s) => {
                    self.error.clear();
                    self.camera = s.image.take().map(|p| {
                        ctx.load_texture(
                            "camera",
                            egui::ColorImage::from_rgba_unmultiplied(
                                [p.width() as usize, p.height() as usize],
                                p.as_raw(),
                            ),
                            egui::TextureOptions::LINEAR,
                        )
                    });
                    if let Err(e) = self
                        .render
                        .upload(&self.rs.device, &self.rs.queue, &s.scene)
                    {
                        self.error = e.to_string();
                    }
                    self.display = Some(s);
                    self.selected = None;
                }
                Err(e) => {
                    self.error = format!("{e:#}");
                    self.display = None;
                    self.camera = None;
                    let _ =
                        self.render
                            .upload(&self.rs.device, &self.rs.queue, &Default::default());
                }
            }
        }
        let target = (self.t, self.layers, self.revision);
        if self.last != Some(target) && !self.pending && self.tx.try_send(target).is_ok() {
            self.pending = true;
        }
    }
}
fn graph(ui: &mut egui::Ui, title: &str, v: &[(i64, f32)], col: Color32) {
    ui.label(title);
    let (rect, _) =
        ui.allocate_exact_size(Vec2::new(ui.available_width(), 55.), egui::Sense::hover());
    ui.painter()
        .rect_filled(rect, 3., Color32::from_rgb(19, 26, 34));
    if v.is_empty() {
        return;
    }
    let lo = v.iter().map(|p| p.1).fold(f32::INFINITY, f32::min);
    let hi = v.iter().map(|p| p.1).fold(f32::NEG_INFINITY, f32::max);
    let t0 = v[0].0;
    let duration = (v.last().unwrap().0 as i128 - t0 as i128).max(1) as f32;
    for (t, y) in v {
        let point = Pos2::new(
            rect.left() + rect.width() * (*t as i128 - t0 as i128) as f32 / duration,
            rect.bottom() - 3. - (rect.height() - 6.) * (y - lo) / (hi - lo).max(0.001),
        );
        ui.painter().circle_filled(point, 1.5, col);
    }
    ui.small(format!("{lo:.2} … {hi:.2}"));
}
impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _: &mut eframe::Frame) {
        self.advance(ctx);
        egui::TopBottomPanel::top("timeline").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Robotics replay");
                ui.separator();
                if ui
                    .button(if self.playing { "Pause" } else { "Play" })
                    .clicked()
                {
                    let (a, b) = self.trim.unwrap_or((self.lo, self.hi));
                    if self.t >= b || self.t < a {
                        self.t = a;
                    }
                    self.playing = !self.playing;
                    self.follow = false;
                }
                egui::ComboBox::from_id_source("speed")
                    .selected_text(format!("{}×", self.speed))
                    .show_ui(ui, |ui| {
                        for v in [0.25, 0.5, 1., 2., 4.] {
                            ui.selectable_value(&mut self.speed, v, format!("{v}×"));
                        }
                    });
                if !self.complete {
                    ui.checkbox(&mut self.follow, "Follow live");
                }
                let mut ss = (self.t as i128 - self.lo as i128) as f64 / 1e9;
                let span = (self.hi as i128 - self.lo as i128) as f64 / 1e9;
                if ui
                    .add(egui::Slider::new(&mut ss, 0.0..=span.max(0.)).suffix(" s"))
                    .changed()
                {
                    self.t = (self.lo as i128 + (ss * 1e9).round() as i128)
                        .clamp(self.lo as i128, self.hi as i128)
                        as i64;
                    self.follow = false;
                    self.playing = false;
                }
                if let Some(s) = &self.display {
                    for (button, t) in [
                        ("Previous event", s.previous_event),
                        ("Next event", s.next_event),
                    ] {
                        if ui
                            .add_enabled(t.is_some(), egui::Button::new(button))
                            .clicked()
                        {
                            self.t = t.unwrap();
                            self.playing = false;
                            self.follow = false;
                        }
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.monospace(format!("Requested {} ns", self.t));
                if let Some(s) = &self.display {
                    ui.label(format!("Showing {} ns", s.t));
                }
                if self.pending {
                    ui.spinner();
                }
                if !self.complete {
                    ui.label("Open or interrupted recording");
                }
            });
            ui.horizontal(|ui| {
                let (a, b) = self.trim.unwrap_or((self.lo, self.hi));
                if ui.button("Set range start").clicked() {
                    self.trim = Some((self.t, b.max(self.t)));
                }
                if ui.button("Set range end").clicked() {
                    self.trim = Some((a.min(self.t), self.t));
                }
                if let Some((a, b)) = self.trim {
                    ui.small(format!("{a} … {b} ns"));
                    if ui.button("Clear range").clicked() {
                        self.trim = None;
                    }
                }
            });
        });
        egui::SidePanel::right("signals")
            .min_width(225.)
            .default_width(255.)
            .show(ctx, |ui| {
                ui.heading("Diagnostics");
                if let Some(s) = &self.display {
                    let state = s.state["state"].as_str().unwrap_or("no estimate");
                    ui.strong(state);
                    ui.monospace(format!(
                        "Inliers {}   Features {}",
                        s.state["inliers"], s.state["features"]
                    ));
                    ui.label(format!("Reprojection {} px", s.state["reprojection_px"]));
                    ui.separator();
                    graph(
                        ui,
                        "Processing latency (ms)",
                        &s.latency,
                        Color32::LIGHT_GREEN,
                    );
                    graph(
                        ui,
                        "IMU acceleration x (m/s²)",
                        &s.accel,
                        Color32::LIGHT_BLUE,
                    );
                    ui.separator();
                    ui.label("Latest diagnostic marker");
                    ui.strong(s.latest_event["kind"].as_str().unwrap_or("None"));
                    ui.label(s.latest_event["detail"].as_str().unwrap_or(""));
                    ui.separator();
                    ui.small(format!("Seek and decode {:.1} ms", s.diag_ms));
                    if let Some(h) = s.frame {
                        ui.small(format!(
                            "Capture {} ns\nDelivery {} ns",
                            h.capture_ns, h.delivery_ns
                        ));
                    }
                    if let Some(p) = self.selected {
                        ui.monospace(format!(
                            "Selected [{:.3}, {:.3}, {:.3}] m",
                            p[0], p[1], p[2]
                        ));
                    }
                }
                if !self.error.is_empty() {
                    ui.colored_label(Color32::LIGHT_RED, &self.error);
                }
                ui.separator();
                egui::ComboBox::from_label("Entity")
                    .selected_text(self.inspected.as_deref().unwrap_or("Inspect stream"))
                    .show_ui(ui, |ui| {
                        ui.selectable_value(&mut self.inspected, None, "Inspect stream");
                        for entity in self.catalog.iter() {
                            ui.selectable_value(
                                &mut self.inspected,
                                Some(entity.path.clone()),
                                &entity.path,
                            );
                        }
                    });
                if let Some(name) = &self.inspected {
                    let ns = self.display.as_ref().map_or(self.t, |s| s.t);
                    match self.read.latest(name, ns) {
                        Ok(Some(h)) => {
                            ui.small(format!("{} ns · {} bytes", h.capture_ns, h.nbytes));
                            if h.missing {
                                ui.label("Missing");
                            } else if h.nbytes <= 2048 {
                                if let Ok(Some(v)) = self.read.json(name, ns) {
                                    ui.small(v.to_string());
                                }
                            }
                        }
                        Ok(None) => {
                            ui.small("No sample yet");
                        }
                        Err(e) => {
                            ui.small(e.to_string());
                        }
                    }
                }
            });
        egui::CentralPanel::default().show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.checkbox(&mut self.layers.map, "Final map");
                ui.checkbox(&mut self.layers.reference, "Reference");
                ui.checkbox(&mut self.layers.depth, "Depth");
                ui.checkbox(&mut self.show_tracks, "Feature overlay");
                ui.checkbox(&mut self.layers.online, "Online estimates");
            });
            ui.columns(2, |cols| {
                cols[0].heading("Camera");
                if let Some(tex) = &self.camera {
                    let sz = tex.size_vec2();
                    let sz = sz * (cols[0].available_width() / sz.x);
                    let resp = cols[0].add(egui::Image::new((tex.id(), sz)));
                    if self.show_tracks {
                        if let Some(s) = &self.display {
                            for p in &s.tracks {
                                cols[0].painter_at(resp.rect).circle_stroke(
                                    resp.rect.min + Vec2::new(p[0] * sz.x, p[1] * sz.y),
                                    2.,
                                    Stroke::new(1_f32, Color32::LIGHT_GREEN),
                                );
                            }
                        }
                    }
                } else {
                    cols[0].label(if self.display.is_some() {
                        "Camera observation missing"
                    } else {
                        "Loading camera…"
                    });
                }
                cols[1].heading("Map frame");
                let w = cols[1].available_width();
                let response = cols[1].add(
                    egui::Image::new((self.spatial, Vec2::new(w, w * 2. / 3.)))
                        .sense(egui::Sense::click_and_drag()),
                );
                if response.dragged() {
                    let d = ctx.input(|i| i.pointer.delta());
                    self.orbit.yaw += d.x * 0.012;
                    self.orbit.pitch = (self.orbit.pitch + d.y * 0.012).clamp(-1.54, 1.54);
                }
                if response.hovered() {
                    let zoom = ctx.input(|i| i.smooth_scroll_delta.y);
                    self.orbit.distance =
                        (self.orbit.distance * (-zoom * 0.002).exp()).clamp(0.12, 1500.);
                }
                if response.clicked() {
                    if let (Some(s), Some(pos)) = (&self.display, response.interact_pointer_pos()) {
                        let mat = self.orbit.matrix(720, 480);
                        self.selected = s
                            .scene
                            .points
                            .iter()
                            .filter_map(|p| {
                                let v = mat * glam::Vec3::from(p.p).extend(1.);
                                if v.w <= 0. {
                                    return None;
                                }
                                let xy = response.rect.center()
                                    + Vec2::new(
                                        v.x / v.w * response.rect.width() / 2.,
                                        -v.y / v.w * response.rect.height() / 2.,
                                    );
                                let d = pos.distance(xy);
                                (d < 10.).then_some((d, p.p))
                            })
                            .min_by(|a, b| a.0.total_cmp(&b.0))
                            .map(|p| p.1);
                    }
                }
                cols[1].horizontal(|ui| {
                    ui.colored_label(Color32::LIGHT_GREEN, "Estimate");
                    ui.colored_label(Color32::GOLD, "Reference");
                    ui.colored_label(Color32::from_rgb(213, 120, 244), "Keyframes");
                });
                cols[1].small("Drag to orbit · Scroll to zoom · Click a point to inspect");
                cols[1].small("Reference aligned at the first associated camera pose");
                if let Some(p) = self.selected {
                    if cols[1].button("Center selected point").clicked() {
                        self.orbit.target = glam::Vec3::from(p);
                    }
                }
            });
        });
        let vp = self.orbit.matrix(self.render.width, self.render.height);
        if self.last_draw != Some(vp) {
            self.render
                .draw(&self.rs.device, &self.rs.queue, &self.orbit);
            self.last_draw = Some(vp);
        }
        if let Some(path) = &self.capture {
            if let Some(img) = ctx.input(|i| {
                i.events.iter().find_map(|v| match v {
                    egui::Event::Screenshot { image, .. } => Some(image.clone()),
                    _ => None,
                })
            }) {
                let pixels: Vec<u8> = img.pixels.iter().flat_map(|p| p.to_array()).collect();
                if let Err(e) = image::save_buffer(
                    path,
                    &pixels,
                    img.width() as u32,
                    img.height() as u32,
                    image::ColorType::Rgba8,
                ) {
                    eprintln!("{e}");
                    std::process::exit(1);
                }
                println!("Captured desktop via {:?}", self.rs.adapter.get_info());
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            } else if self.display.is_some() && !self.capture_requested {
                self.capture_requested = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
                ctx.request_repaint();
            }
            if !self.error.is_empty() {
                eprintln!("{}", self.error);
                std::process::exit(1);
            }
        }
        if self.smoke && (self.display.is_some() || !self.error.is_empty()) {
            if !self.error.is_empty() {
                eprintln!("{}", self.error);
                std::process::exit(1);
            }
            self.rs.device.poll(wgpu::Maintain::Wait);
            println!(
                "desktop frame rendered at {} ns via {:?}",
                self.display.as_ref().unwrap().t,
                self.rs.adapter.get_info()
            );
            ctx.send_viewport_cmd(egui::ViewportCommand::Close);
        }
        if self.playing || self.pending || !self.complete {
            ctx.request_repaint_after(Duration::from_millis(20));
        }
    }
}
fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let path = PathBuf::from(args.next().context("usage: p4-view RECORDING [--smoke]")?);
    let read = Reader::open(&path)?;
    let mut smoke = false;
    let mut t = None;
    let mut capture = None;
    while let Some(a) = args.next() {
        if a == "--smoke" {
            smoke = true;
        } else if a == "--time" {
            t = Some(
                args.next()
                    .context("timestamp ns")?
                    .to_string_lossy()
                    .parse()?,
            );
        } else if a == "--capture" {
            capture = Some(PathBuf::from(args.next().context("screenshot path")?));
        } else {
            anyhow::bail!("unknown argument {a:?}");
        }
    }
    let opt = eframe::NativeOptions {
        renderer: eframe::Renderer::Wgpu,
        wgpu_options: eframe::egui_wgpu::WgpuConfiguration {
            supported_backends: p4_telemetry::native_backends(),
            ..Default::default()
        },
        viewport: egui::ViewportBuilder::default().with_inner_size([1280., 680.]),
        ..Default::default()
    };
    eframe::run_native(
        "P4 Robotics Replay",
        opt,
        Box::new(move |ctx| Box::new(App::new(ctx, read, path, smoke, t, capture))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}
