//! Platform graphics backend, picked at compile time: Metal on macOS and iOS, Vulkan elsewhere.
//!
//! No runtime dispatch: both backends expose the same calls. Shaders: one `zsl!` via [`shader`].

use zengpu_hal::{BackendPreference, ShaderDesc};
use zengpu_shader::ZslShader;

#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub use zengpu_metal::{
    DepthTarget as NativeDepthTarget, MetalAdapter as NativeAdapter,
    MetalCommandList as NativeCommandList, MetalDevice as NativeDevice, MetalFrame as NativeFrame,
    MetalInstance as NativeInstance, MetalSurface as NativeSurface,
    OffscreenTarget as NativeOffscreenTarget,
};

/// The backend the aliases stand for.
#[cfg(all(any(target_os = "macos", target_os = "ios"), feature = "metal"))]
pub const BACKEND: BackendPreference = BackendPreference::Metal;

#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "vulkan"
))]
pub use zengpu_vulkan::{
    DepthTarget as NativeDepthTarget, OffscreenTarget as NativeOffscreenTarget,
    VulkanAdapter as NativeAdapter, VulkanCommandList as NativeCommandList,
    VulkanDevice as NativeDevice, VulkanFrame as NativeFrame, VulkanInstance as NativeInstance,
    VulkanSurface as NativeSurface,
};

/// The backend the aliases stand for.
#[cfg(all(
    not(all(any(target_os = "macos", target_os = "ios"), feature = "metal")),
    feature = "vulkan"
))]
pub const BACKEND: BackendPreference = BackendPreference::Vulkan;

/// Shader descriptor in the native format: MSL on Metal, SPIR-V on Vulkan.
///
/// # Errors
///
/// Returns the backend's diagnostic if the shader has no code for this backend.
pub fn shader(shader: &ZslShader) -> zengpu_hal::Result<ShaderDesc<'_>> {
    shader.for_backend(BACKEND).map(|(desc, _)| desc)
}

#[cfg(all(test, windows, feature = "vulkan"))]
mod tests {
    use std::process;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use winit::dpi::PhysicalSize;
    use winit::event_loop::EventLoop;
    use winit::platform::windows::EventLoopBuilderExtWindows;
    use winit::window::Window;
    use zen_window_handle as z;

    use super::NativeInstance;
    use crate::{
        DeviceRequest, Format, GraphicsDevice, PresentMode, Surface, SurfaceConfig, WindowHandles,
    };

    #[test]
    #[ignore = "opens a window and needs a GPU; run with --ignored"]
    fn a_dropped_frame_does_not_stall_the_next() {
        let (done, finished) = mpsc::channel::<()>();
        thread::spawn(move || {
            if finished.recv_timeout(Duration::from_secs(30))
                == Err(mpsc::RecvTimeoutError::Timeout)
            {
                eprintln!("acquire stalled after a dropped frame");
                process::abort();
            }
        });
        let event_loop = EventLoop::builder()
            .with_any_thread(true)
            .build()
            .expect("event loop");
        #[allow(deprecated)]
        let window = event_loop
            .create_window(
                Window::default_attributes()
                    .with_visible(false)
                    .with_inner_size(PhysicalSize::new(64, 64)),
            )
            .expect("window");
        let RawWindowHandle::Win32(raw) = window.window_handle().expect("handle").as_raw() else {
            unreachable!("windows gives win32 handles");
        };
        let handles = WindowHandles {
            window: z::WindowHandle::Win32(z::Win32WindowHandle {
                hwnd: raw.hwnd,
                hinstance: raw.hinstance,
            }),
            display: z::DisplayHandle::Windows,
        };
        let Some(adapter) = NativeInstance::new_with_surface()
            .ok()
            .and_then(|instance| instance.request_graphics_adapter())
        else {
            eprintln!("skipping: no graphics adapter");
            return;
        };
        let device = adapter
            .open_graphics(DeviceRequest::default())
            .expect("device");
        let config = SurfaceConfig {
            format: Format::Bgra8Unorm,
            width: 64,
            height: 64,
            present_mode: PresentMode::Fifo,
        };
        let surface = device.create_surface(&handles, config).expect("surface");
        // more drops than frames in flight, each must give its slot back
        for _ in 0..8 {
            let _ = surface.acquire().expect("acquire");
        }
        surface
            .resize(80, 80)
            .expect("resize after a dropped frame");
        drop(surface);
        done.send(()).expect("watchdog");
    }
}
