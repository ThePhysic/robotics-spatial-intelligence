use anyhow::{ensure, Result};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3};
use wgpu::util::DeviceExt;

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub p: [f32; 3],
    pub color: [u8; 4],
}
#[derive(Default)]
pub struct Scene {
    pub points: Vec<Vertex>,
    pub lines: Vec<Vertex>,
}
impl Scene {
    pub fn point(&mut self, p: Vec3, color: [u8; 4]) {
        if p.is_finite() {
            self.points.push(Vertex {
                p: p.to_array(),
                color,
            });
        }
    }
    pub fn segment(&mut self, a: Vec3, b: Vec3, color: [u8; 4]) {
        if a.is_finite() && b.is_finite() {
            self.lines.extend([a, b].map(|p| Vertex {
                p: p.to_array(),
                color,
            }));
        }
    }
}
pub struct Orbit {
    pub target: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
}
impl Default for Orbit {
    fn default() -> Self {
        Self {
            target: Vec3::ZERO,
            yaw: 0.65,
            pitch: 0.62,
            distance: 8.0,
        }
    }
}
impl Orbit {
    pub fn matrix(&self, w: u32, h: u32) -> Mat4 {
        let eye = self.target
            + self.distance
                * Vec3::new(
                    self.yaw.sin() * self.pitch.cos(),
                    -self.pitch.sin(),
                    -self.yaw.cos() * self.pitch.cos(),
                );
        Mat4::perspective_rh(0.8, w as f32 / h as f32, 0.015, 2000.)
            * Mat4::look_at_rh(eye, self.target, Vec3::NEG_Y)
    }
}
struct Geometry {
    buf: wgpu::Buffer,
    bytes: usize,
    count: u32,
}
impl Geometry {
    fn new(device: &wgpu::Device) -> Self {
        Self {
            buf: Self::alloc(device, 16),
            bytes: 16,
            count: 0,
        }
    }
    fn alloc(d: &wgpu::Device, n: usize) -> wgpu::Buffer {
        d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("scene geometry"),
            size: n as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }
    fn upload(&mut self, d: &wgpu::Device, q: &wgpu::Queue, data: &[Vertex]) {
        let bytes = bytemuck::cast_slice(data);
        if bytes.len() > self.bytes {
            self.bytes = bytes.len().next_power_of_two();
            self.buf = Self::alloc(d, self.bytes);
        }
        if !bytes.is_empty() {
            q.write_buffer(&self.buf, 0, bytes);
        }
        self.count = data.len() as u32;
    }
}
pub const COLOR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub struct Renderer {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
    depth: wgpu::TextureView,
    points: Geometry,
    lines: Geometry,
    point_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    camera: wgpu::Buffer,
    bindings: wgpu::BindGroup,
    pub width: u32,
    pub height: u32,
}
impl Renderer {
    pub fn new(d: &wgpu::Device, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let tex = |format, usage| {
            d.create_texture(&wgpu::TextureDescriptor {
                label: Some("spatial viewport"),
                size,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage,
                view_formats: &[],
            })
        };
        let texture = tex(
            COLOR,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let view = texture.create_view(&Default::default());
        let depth = tex(
            wgpu::TextureFormat::Depth32Float,
            wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
        .create_view(&Default::default());
        let camera = d.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("spatial camera"),
            contents: &[0; 80],
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let bindings = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera.as_entire_binding(),
            }],
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("p4 spatial shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene.wgsl").into()),
        });
        let pipeline_layout = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let make = |name, step, topology| {
            d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(name),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: name,
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: 16,
                        step_mode: step,
                        attributes: &wgpu::vertex_attr_array![0=>Float32x3,1=>Unorm8x4],
                    }],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: "color",
                    targets: &[Some(wgpu::ColorTargetState {
                        format: COLOR,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: wgpu::PrimitiveState {
                    topology,
                    ..Default::default()
                },
                depth_stencil: Some(wgpu::DepthStencilState {
                    format: wgpu::TextureFormat::Depth32Float,
                    depth_write_enabled: true,
                    depth_compare: wgpu::CompareFunction::LessEqual,
                    stencil: Default::default(),
                    bias: Default::default(),
                }),
                multisample: Default::default(),
                multiview: None,
            })
        };
        let point_pipeline = make(
            "point",
            wgpu::VertexStepMode::Instance,
            wgpu::PrimitiveTopology::TriangleList,
        );
        let line_pipeline = make(
            "line",
            wgpu::VertexStepMode::Vertex,
            wgpu::PrimitiveTopology::LineList,
        );
        Self {
            texture,
            view,
            depth,
            points: Geometry::new(d),
            lines: Geometry::new(d),
            camera,
            bindings,
            point_pipeline,
            line_pipeline,
            width,
            height,
        }
    }
    pub fn upload(&mut self, d: &wgpu::Device, q: &wgpu::Queue, scene: &Scene) -> Result<()> {
        ensure!(
            scene.points.len() <= 200_000 && scene.lines.len() <= 200_000,
            "scene exceeds display budget"
        );
        self.points.upload(d, q, &scene.points);
        self.lines.upload(d, q, &scene.lines);
        Ok(())
    }
    pub fn draw(&self, d: &wgpu::Device, q: &wgpu::Queue, orbit: &Orbit) {
        let mut u = [0f32; 20];
        u[..16].copy_from_slice(&orbit.matrix(self.width, self.height).to_cols_array());
        u[16] = 2. / self.width as f32;
        u[17] = 2. / self.height as f32;
        q.write_buffer(&self.camera, 0, bytemuck::cast_slice(&u));
        let mut enc = d.create_command_encoder(&Default::default());
        {
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("spatial scene"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.025,
                            g: 0.042,
                            b: 0.06,
                            a: 1.,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.),
                        store: wgpu::StoreOp::Discard,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_bind_group(0, &self.bindings, &[]);
            pass.set_pipeline(&self.line_pipeline);
            pass.set_vertex_buffer(0, self.lines.buf.slice(..));
            pass.draw(0..self.lines.count, 0..1);
            pass.set_pipeline(&self.point_pipeline);
            pass.set_vertex_buffer(0, self.points.buf.slice(..));
            pass.draw(0..6, 0..self.points.count);
        }
        q.submit(Some(enc.finish()));
    }
}
