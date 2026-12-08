//! Presentable surface over [`Swapchain`]. Callers use only `configure`, `resize`, `acquire` and
//! `present`, never `vk::SwapchainKHR` or framebuffers.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use ash::vk;
use zengpu_hal::{
    Acquire, Frame, GpuError, Result, SlotMap, Surface, SurfaceConfig, SurfaceError,
    TargetHandle, UsageError, WindowHandles, marker,
};

use crate::command_list::{COLOR_SUBRESOURCE, CmdListPool, VulkanCommandList};
use crate::device::{VulkanDevice, VulkanDeviceInner, VulkanRenderTarget};
use crate::swapchain::{BeginFrame, Swapchain};

/// Frames in flight. Three slots absorb one slow frame and bound the latency.
const FRAMES_IN_FLIGHT: usize = 3;

/// Swapchain image acquired for rendering, with its render-target handle.
pub struct VulkanFrame {
    state: BeginFrame,
    target: TargetHandle,
    token: FrameToken,
}

/// Identity of one acquire: surface, swapchain build, acquire serial.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct FrameToken {
    surface: u64,
    generation: u64,
    acquisition: u64,
}

static NEXT_SURFACE_ID: AtomicU64 = AtomicU64::new(1);

impl Frame for VulkanFrame {
    fn target(&self) -> TargetHandle {
        self.target
    }
}

/// Presentable surface over [`Swapchain`]. Drop before its `VulkanDevice`.
pub struct VulkanSurface {
    inner: Arc<VulkanDeviceInner>,
    swapchain: Swapchain,
    render_targets: Arc<Mutex<SlotMap<marker::RenderTarget, VulkanRenderTarget>>>,
    cmd_list_pool: Arc<CmdListPool>,
    /// One render-target handle per swapchain image, rebuilt on resize/recreate.
    targets: Mutex<Vec<TargetHandle>>,
    /// Command buffer for in-flight slot `current`. Returned to the pool once that slot's
    /// fence signals.
    pending_cmd: Mutex<Vec<[Option<vk::CommandBuffer>; 2]>>,
    /// The frame handed out and not yet presented: `(current, index, token)`.
    outstanding: Mutex<Option<(usize, u32, FrameToken)>>,
    id: u64,
    /// Bumped whenever the swapchain is rebuilt.
    generation: AtomicU64,
    acquisitions: AtomicU64,
}

impl VulkanSurface {
    pub(crate) fn new(
        device: &VulkanDevice,
        handles: &WindowHandles,
        config: SurfaceConfig,
    ) -> Result<Self> {
        let swapchain = Swapchain::new(device, handles, config, FRAMES_IN_FLIGHT)?;
        let surface = Self {
            inner: Arc::clone(&device.inner),
            swapchain,
            render_targets: Arc::clone(&device.render_targets),
            cmd_list_pool: Arc::clone(&device.cmd_list_pool),
            targets: Mutex::new(Vec::new()),
            pending_cmd: Mutex::new(vec![[None; 2]; FRAMES_IN_FLIGHT]),
            outstanding: Mutex::new(None),
            id: NEXT_SURFACE_ID.fetch_add(1, Ordering::Relaxed),
            generation: AtomicU64::new(0),
            acquisitions: AtomicU64::new(0),
        };
        surface.rebuild_targets();
        Ok(surface)
    }

    /// Re-register the swapchain's images as render targets, dropping the old ones. Called on
    /// creation and on any recreation reported by `begin_frame`/`end_frame`.
    fn rebuild_targets(&self) {
        self.generation.fetch_add(1, Ordering::AcqRel);
        let images = self.swapchain.images();
        let image_views = self.swapchain.image_views();
        let format = self.swapchain.raw_format();
        let extent = self.swapchain.raw_extent();

        let mut render_targets = self.render_targets.lock().unwrap();
        let mut targets = self.targets.lock().unwrap();
        for handle in targets.drain(..) {
            render_targets.remove(handle);
        }
        for (&image, &view) in images.iter().zip(&image_views) {
            targets.push(render_targets.insert(VulkanRenderTarget {
                image,
                view,
                format,
                extent,
                layout: vk::ImageLayout::UNDEFINED,
                resting: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                texture: None,
            }));
        }
    }

    /// Barrier `target` to `PRESENT_SRC_KHR` if needed. Dynamic rendering makes no automatic
    /// transitions: do this before presenting.
    /// Presents a frame that was acquired and then dropped, so its image, semaphore and slot come
    /// back. What it shows is undefined; the next frame draws over it.
    fn recover_dropped(&self) -> Result<()> {
        let Some((current, index, _)) = self.outstanding.lock().unwrap().take() else {
            return Ok(());
        };
        let target = self.targets.lock().unwrap()[index as usize];
        let cmd = self.cmd_list_pool.acquire()?;
        if let Some(rt) = self.render_targets.lock().unwrap().get_mut(target) {
            // the dropped recording never ran, so whatever layout it noted is not the image's
            let barrier = vk::ImageMemoryBarrier {
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::PRESENT_SRC_KHR,
                image: rt.image,
                subresource_range: COLOR_SUBRESOURCE,
                src_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                dst_queue_family_index: vk::QUEUE_FAMILY_IGNORED,
                ..Default::default()
            };
            rt.layout = vk::ImageLayout::PRESENT_SRC_KHR;
            unsafe {
                self.inner.device.cmd_pipeline_barrier(
                    cmd,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                );
            }
        }
        unsafe {
            self.inner
                .device
                .end_command_buffer(cmd)
                .map_err(|e| GpuError::Backend(format!("end_command_buffer: {e}")))?;
        }
        let recreated = self
            .swapchain
            .end_frame(&BeginFrame::Image { current, index }, cmd)?;
        self.pending_cmd.lock().unwrap()[current] = [Some(cmd), None];
        if recreated {
            self.rebuild_targets();
        }
        Ok(())
    }
}

impl Surface for VulkanSurface {
    type Frame = VulkanFrame;
    type CommandList = VulkanCommandList;

    fn configure(&self, config: SurfaceConfig) -> Result<()> {
        self.recover_dropped()?;
        self.swapchain.configure(config)?;
        self.rebuild_targets();
        Ok(())
    }

    fn resize(&self, width: u32, height: u32) -> Result<()> {
        self.recover_dropped()?;
        self.swapchain.resize(width, height)?;
        self.rebuild_targets();
        Ok(())
    }

    fn size(&self) -> (u32, u32) {
        self.swapchain.extent()
    }

    fn format(&self) -> zengpu_hal::Format {
        self.swapchain.format()
    }

    fn acquire(&self) -> Result<Acquire<VulkanFrame>> {
        if self.inner.lost.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        self.recover_dropped()?;
        match self.swapchain.begin_frame()? {
            BeginFrame::Skip => Ok(Acquire::Skip),
            BeginFrame::Recreated => {
                self.rebuild_targets();
                Ok(Acquire::Skip)
            }
            BeginFrame::Image { current, index } => {
                for cmd in self.pending_cmd.lock().unwrap()[current]
                    .iter_mut()
                    .filter_map(Option::take)
                {
                    self.cmd_list_pool.release(cmd);
                }
                let target = self.targets.lock().unwrap()[index as usize];
                let token = FrameToken {
                    surface: self.id,
                    generation: self.generation.load(Ordering::Acquire),
                    acquisition: self.acquisitions.fetch_add(1, Ordering::Relaxed),
                };
                *self.outstanding.lock().unwrap() = Some((current, index, token));
                Ok(Acquire::Frame(VulkanFrame {
                    state: BeginFrame::Image { current, index },
                    target,
                    token,
                }))
            }
        }
    }

    fn present(&self, frame: VulkanFrame, mut list: VulkanCommandList) -> Result<()> {
        // a stale or foreign token never reaches the swapchain; the list just drops
        if frame.token.surface != self.id {
            return Err(GpuError::InvalidUsage(UsageError::BindingMismatch(
                "frame belongs to another surface".to_string(),
            )));
        }
        let current_token = self.outstanding.lock().unwrap().map(|(_, _, token)| token);
        if current_token != Some(frame.token) {
            return Err(GpuError::Surface(SurfaceError::Outdated));
        }
        // the frame still goes out so its slot comes back, then the error is returned
        let recorded = list.take_error();
        if self.inner.lost.load(Ordering::Acquire) {
            return Err(GpuError::DeviceLost);
        }
        let BeginFrame::Image { current, .. } = frame.state else {
            return Err(GpuError::Backend(
                "VulkanSurface::present called with a non-Image frame".to_string(),
            ));
        };

        let uses = list.used_buffers();
        list.transition_to_present(frame.target);
        let cmd = list.raw();
        unsafe {
            self.inner
                .device
                .end_command_buffer(cmd)
                .map_err(|e| GpuError::Backend(format!("end_command_buffer: {e}")))?;
        }

        // from here the frame is submitted or failed for good; either way not dropped
        let cmd = list.take_cmd();
        self.outstanding.lock().unwrap().take();
        let locks = match list.lock_targets() {
            Ok(locks) => locks,
            Err(error) => {
                self.cmd_list_pool.release(cmd);
                return Err(error);
            }
        };
        let pre = locks.fixup;
        let mut submitted = false;
        let result = self
            .swapchain
            .end_frame_using(&frame.state, pre, cmd, &uses, &mut submitted);
        if submitted {
            locks.commit();
            self.pending_cmd.lock().unwrap()[current] = [Some(cmd), pre];
        } else {
            locks.abort();
            self.cmd_list_pool.release(cmd);
        }
        let recreated = result?;
        if recreated {
            self.rebuild_targets();
        }
        recorded.map_or(Ok(()), Err)
    }
}

impl Drop for VulkanSurface {
    fn drop(&mut self) {
        // a dropped frame still holds an image and a signaled semaphore
        let _ = self.recover_dropped();
        if self.swapchain.wait_idle().is_ok() {
            for cmd in self
                .pending_cmd
                .get_mut()
                .unwrap()
                .iter_mut()
                .flatten()
                .filter_map(Option::take)
            {
                self.cmd_list_pool.release(cmd);
            }
        }
        let mut render_targets = self.render_targets.lock().unwrap();
        for handle in self.targets.lock().unwrap().drain(..) {
            render_targets.remove(handle);
        }
    }
}

#[cfg(all(test, target_os = "windows"))]
mod tests {
    use super::*;
    use crate::instance::VulkanInstance;
    use std::{collections::HashSet, ffi::c_void, num::NonZeroIsize, ptr};
    use zen_window_handle::{DisplayHandle, Win32WindowHandle, WindowHandle};
    use zengpu_hal::{
        ColorAttachment, DeviceRequest, GraphicsDevice, LoadOp, RenderCommands, RenderPassDesc,
    };

    #[link(name = "user32")]
    unsafe extern "system" {
        fn CreateWindowExW(
            ex: u32,
            class: *const u16,
            title: *const u16,
            style: u32,
            x: i32,
            y: i32,
            width: i32,
            height: i32,
            parent: *mut c_void,
            menu: *mut c_void,
            instance: *mut c_void,
            param: *mut c_void,
        ) -> *mut c_void;
        fn DestroyWindow(window: *mut c_void) -> i32;
    }

    struct Window(*mut c_void);
    impl Drop for Window {
        fn drop(&mut self) {
            unsafe {
                DestroyWindow(self.0);
            }
        }
    }

    #[test]
    #[ignore = "requires a Windows desktop and Vulkan presentation device"]
    fn closing_surfaces_reuses_their_in_flight_command_buffers() {
        let _guard = crate::test_gpu_lock();
        let instance = VulkanInstance::new_with_surface().expect("Vulkan instance");
        let adapter = instance.request_graphics_adapter().expect("adapter");
        let device = adapter
            .open_graphics(DeviceRequest::default())
            .expect("device");
        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let window = Window(unsafe {
            CreateWindowExW(
                0,
                class.as_ptr(),
                class.as_ptr(),
                0,
                0,
                0,
                64,
                64,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
        let handles = WindowHandles::from_raw(
            WindowHandle::Win32(Win32WindowHandle {
                hwnd: NonZeroIsize::new(window.0 as isize).expect("window"),
                hinstance: None,
            }),
            DisplayHandle::Windows,
        );
        let mut commands = HashSet::new();
        for _ in 0..3 {
            let surface = device
                .create_surface(
                    &handles,
                    SurfaceConfig {
                        width: 64,
                        height: 64,
                        format: zengpu_hal::Format::Bgra8Unorm,
                        present_mode: zengpu_hal::PresentMode::Fifo,
                    },
                )
                .expect("surface");
            for _ in 0..FRAMES_IN_FLIGHT {
                let frame = (0..10)
                    .find_map(|_| match surface.acquire().expect("acquire") {
                        Acquire::Frame(frame) => Some(frame),
                        Acquire::Skip => None,
                    })
                    .expect("drawable surface");
                let mut list = device.create_command_list().expect("command list");
                commands.insert(list.raw());
                list.begin_render_pass(&RenderPassDesc {
                    color: &[ColorAttachment {
                        target: frame.target(),
                        load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                        store: true,
                        sample_after: false,
                    }],
                    depth: None,
                });
                list.end_render_pass();
                surface.present(frame, list).expect("present");
            }
            drop(surface);
            assert_eq!(
                commands.len(),
                FRAMES_IN_FLIGHT,
                "opening another surface must reuse completed command buffers"
            );
        }

        let surface = device
            .create_surface(
                &handles,
                SurfaceConfig {
                    width: 64,
                    height: 64,
                    format: zengpu_hal::Format::Bgra8Unorm,
                    present_mode: zengpu_hal::PresentMode::Fifo,
                },
            )
            .expect("surface");
        surface
            .configure(SurfaceConfig {
                width: 64,
                height: 64,
                format: zengpu_hal::Format::Rgba8Unorm,
                present_mode: zengpu_hal::PresentMode::Immediate,
            })
            .expect("configure");
        let frame = (0..10)
            .find_map(|_| match surface.acquire().expect("acquire") {
                Acquire::Frame(frame) => Some(frame),
                Acquire::Skip => None,
            })
            .expect("drawable surface");
        let mut list = device.create_command_list().expect("command list");
        list.begin_render_pass(&RenderPassDesc {
            color: &[ColorAttachment {
                target: frame.target(),
                load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                store: true,
                sample_after: false,
            }],
            depth: None,
        });
        list.end_render_pass();
        surface.present(frame, list).expect("present");
    }

    #[test]
    #[ignore = "requires a Windows desktop and Vulkan presentation device"]
    fn stale_frame_token_is_rejected() {
        let _guard = crate::test_gpu_lock();
        let instance = VulkanInstance::new_with_surface().expect("Vulkan instance");
        let adapter = instance.request_graphics_adapter().expect("adapter");
        let device = adapter
            .open_graphics(DeviceRequest::default())
            .expect("device");
        let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
        let window = Window(unsafe {
            CreateWindowExW(
                0,
                class.as_ptr(),
                class.as_ptr(),
                0,
                0,
                0,
                64,
                64,
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
                ptr::null_mut(),
            )
        });
        let handles = WindowHandles::from_raw(
            WindowHandle::Win32(Win32WindowHandle {
                hwnd: NonZeroIsize::new(window.0 as isize).expect("window"),
                hinstance: None,
            }),
            DisplayHandle::Windows,
        );
        let config = SurfaceConfig {
            width: 64,
            height: 64,
            format: zengpu_hal::Format::Bgra8Unorm,
            present_mode: zengpu_hal::PresentMode::Fifo,
        };
        let surface = device.create_surface(&handles, config).expect("surface");
        let acquire = |surface: &VulkanSurface| {
            (0..10)
                .find_map(|_| match surface.acquire().expect("acquire") {
                    Acquire::Frame(frame) => Some(frame),
                    Acquire::Skip => None,
                })
                .expect("drawable surface")
        };
        let draw = |frame: &VulkanFrame| {
            let mut list = device.create_command_list().expect("command list");
            list.begin_render_pass(&RenderPassDesc {
                color: &[ColorAttachment {
                    target: frame.target(),
                    load: LoadOp::Clear([0.0, 0.0, 0.0, 1.0]),
                    store: true,
                    sample_after: false,
                }],
                depth: None,
            });
            list.end_render_pass();
            list
        };

        let first = acquire(&surface);
        let first_list = draw(&first);
        let second = acquire(&surface);
        assert!(surface.present(first, first_list).is_err());
        let second_list = draw(&second);
        surface.present(second, second_list).expect("present");

        // a token from another surface is rejected too
        let other = device.create_surface(&handles, config);
        if let Ok(other) = other {
            let foreign = acquire(&other);
            let current = acquire(&surface);
            let list = draw(&current);
            assert!(surface.present(foreign, list).is_err());
        }
    }
}
