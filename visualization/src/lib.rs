pub mod pack;
pub mod sdk;
pub mod session;
pub mod spatial;
pub mod store;
pub mod web;

/// Avoid initializing unrelated Windows graphics drivers when drawing with Direct3D.
/// WGPU_BACKEND can select another installed backend for a particular run.
pub fn native_backends() -> wgpu::Backends {
    wgpu::util::backend_bits_from_env().unwrap_or(if cfg!(target_os = "windows") {
        wgpu::Backends::DX12
    } else {
        wgpu::Backends::PRIMARY | wgpu::Backends::GL
    })
}
