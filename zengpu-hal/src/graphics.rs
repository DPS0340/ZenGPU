//! Backend-neutral graphics contract. There are no backend types here, so passes and draws are
//! recorded without naming `vk::*`. Associated types are used instead of `Box<dyn>`, so recording
//! does not allocate. Only graphics-capable backends implement it.

use core::ops::Range;

use crate::command::{Bindings, CheckedBindings};
use crate::desc::{GraphicsPipelineDesc, SurfaceConfig};
use crate::error::Result;
use crate::handle::{BufferHandle, PipelineHandle, QueryPoolHandle, TargetHandle};
use crate::surface::WindowHandles;
use crate::types::{Format, IndexFormat, Rect, Viewport};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LoadOp {
    /// Clear to the given RGBA value for color, or to the depth in component 0 for depth.
    Clear([f32; 4]),
    Load,
    /// Contents are undefined, and the pass overwrites them.
    DontCare,
}

impl LoadOp {
    pub const fn clear_rgb(r: f32, g: f32, b: f32) -> Self {
        LoadOp::Clear([r, g, b, 1.0])
    }

    pub const fn clear_depth(depth: f32) -> Self {
        LoadOp::Clear([depth, 0.0, 0.0, 0.0])
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ColorAttachment {
    /// The swapchain `Frame::target` or an offscreen target. The backend resolves it.
    pub target: TargetHandle,
    pub load: LoadOp,
    /// `false` means a DONT_CARE store.
    pub store: bool,
    /// `true` transitions to shader-readable at pass end, for a later bindless sample. This covers
    /// same-device, same-queue ordering only. External queues, other devices, and out-of-order
    /// submissions need caller sync.
    pub sample_after: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct DepthAttachment {
    pub target: TargetHandle,
    pub load: LoadOp,
    pub store: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct RenderPassDesc<'a> {
    pub color: &'a [ColorAttachment],
    pub depth: Option<DepthAttachment>,
}

/// `None` means the whole viewport. The scissor doubles as a damage rect.
#[derive(Debug, Clone, Copy)]
pub struct ViewportScissor {
    pub viewport: Viewport,
    pub scissor: Option<Rect>,
}

/// Implemented by graphics backends only.
pub trait GraphicsDevice: crate::GpuDevice {
    type Surface: Surface;
    /// Pooled, so recording allocates nothing in steady state.
    type CommandList: RenderCommands;

    fn create_surface(
        &self,
        window: &WindowHandles,
        config: SurfaceConfig,
    ) -> Result<Self::Surface>;

    fn create_graphics_pipeline(&self, desc: GraphicsPipelineDesc) -> Result<PipelineHandle>;

    /// Pooled list that records straight into the backend command buffer.
    fn create_command_list(&self) -> Result<Self::CommandList>;

    fn create_query_pool(&self, count: u32) -> Result<QueryPoolHandle>;

    /// Frees `pool` once the GPU is done with lists that wrote to it. Stale handles are ignored.
    fn destroy_query_pool(&self, pool: QueryPoolHandle);

    /// Every timestamp in `pool` in ticks, or `None` while the GPU has not written them all.
    /// Never waits. Multiply by `timestamp_period_ns` for nanoseconds.
    fn read_timestamps(&self, pool: QueryPoolHandle) -> Result<Option<Vec<u64>>>;

    /// `dualSrcBlend` support. Text falls back to `AlphaBlend` when `false`.
    fn supports_dual_source_blending(&self) -> bool;

    /// `fillModeNonSolid` support. Pipeline creation fails for a non-solid fill when `false`.
    fn supports_non_solid_fill(&self) -> bool;

    /// Whether command lists record compute dispatches between render passes. Without it
    /// [`RenderCommands::dispatch`] and [`RenderCommands::dispatch_indirect`] record nothing.
    fn compute_in_command_lists(&self) -> bool {
        false
    }
}

pub enum Acquire<F> {
    Frame(F),
    /// Draw nothing: the window is minimized, or the surface was recreated.
    Skip,
}

/// Owns the swapchain and rebuilds it on resize or loss.
pub trait Surface {
    type Frame: Frame;
    type CommandList: RenderCommands;

    /// Applies `config`, as near as the surface allows. Read `format` afterwards, since pipelines
    /// made for another format no longer fit.
    fn configure(&self, config: SurfaceConfig) -> Result<()>;

    fn resize(&self, width: u32, height: u32) -> Result<()>;

    /// Current backbuffer size in pixels.
    fn size(&self) -> (u32, u32);

    /// Backbuffer format, which pipelines must target. May differ from the one requested.
    fn format(&self) -> Format;

    fn acquire(&self) -> Result<Acquire<Self::Frame>>;

    /// The windowed path owns its synchronization. There is no public fence.
    fn present(&self, frame: Self::Frame, list: Self::CommandList) -> Result<()>;
}

/// Per-frame token. The rest of its state is internal to the backend.
pub trait Frame {
    fn target(&self) -> TargetHandle;
}

/// Command list. Methods append in order, and `&mut self` is the only synchronization needed.
///
/// Separate lists can record on any thread.
pub trait RenderCommands {
    fn push_debug_group(&mut self, label: &str);

    fn pop_debug_group(&mut self);

    fn insert_debug_label(&mut self, label: &str);

    fn write_timestamp(&mut self, pool: QueryPoolHandle, index: u32);

    /// Clears `count` queries from `first` so they can be written again. Outside a render pass.
    fn reset_queries(&mut self, pool: QueryPoolHandle, first: u32, count: u32);

    fn begin_render_pass(&mut self, desc: &RenderPassDesc<'_>);

    fn set_pipeline(&mut self, pipeline: PipelineHandle);

    fn set_viewport_scissor(&mut self, vs: ViewportScissor);

    fn bind(&mut self, bindings: Bindings<'_>);

    /// [`Self::bind`] for handles. Each one is checked against this list's device, and again when
    /// the list is submitted. A failure fails the list like any other bad command: later binds and
    /// draws are skipped and the submit returns the error.
    ///
    /// The default binds the slots unchecked, for lists outside ZenGPU that can't check. ZenGPU's
    /// own lists check.
    fn bind_checked(&mut self, bindings: &CheckedBindings) {
        self.bind(bindings.unchecked());
    }

    /// Vertex data for `slot` starts `offset` bytes into `buffer`.
    fn set_vertex_buffer(&mut self, slot: u32, buffer: BufferHandle, offset: u64);

    /// Indices start `offset` bytes into `buffer`, `format` wide each.
    fn set_index_buffer(&mut self, buffer: BufferHandle, offset: u64, format: IndexFormat);

    fn draw(&mut self, vertices: Range<u32>, instances: Range<u32>);

    /// `base_vertex` is added to every index before the vertex is read, so many meshes can
    /// share one vertex and one index buffer.
    fn draw_indexed(&mut self, indices: Range<u32>, base_vertex: i32, instances: Range<u32>);

    /// Layout of `VkDrawIndirectCommand`: four `u32`s, [vertex_count, instance_count, first_vertex,
    /// first_instance]. 16 bytes. `stride` 0 means tightly packed. Without
    /// [`Features::MULTI_DRAW_INDIRECT`](crate::Features::MULTI_DRAW_INDIRECT) the draws are
    /// issued one by one, and a first instance other than 0 is not honoured.
    fn draw_indirect(&mut self, buffer: BufferHandle, offset: u64, draw_count: u32, stride: u32);

    /// Layout of `VkDrawIndexedIndirectCommand`: `u32` index_count, instance_count, first_index,
    /// `i32` vertex_offset, `u32` first_instance. 20 bytes. `stride` 0 means tightly packed.
    fn draw_indexed_indirect(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        draw_count: u32,
        stride: u32,
    );

    /// [`Self::draw_indirect`] with the number of draws read on the gpu from the `u32` at
    /// `count_offset` in `count_buffer`, never more than `max_draws`. Needs
    /// [`Features::DRAW_INDIRECT_COUNT`](crate::Features::DRAW_INDIRECT_COUNT), records nothing
    /// without it.
    fn draw_indirect_count(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        count_buffer: BufferHandle,
        count_offset: u64,
        max_draws: u32,
        stride: u32,
    );

    /// [`Self::draw_indexed_indirect`] with the count read on the gpu, as
    /// [`Self::draw_indirect_count`].
    fn draw_indexed_indirect_count(
        &mut self,
        buffer: BufferHandle,
        offset: u64,
        count_buffer: BufferHandle,
        count_offset: u64,
        max_draws: u32,
        stride: u32,
    );

    fn end_render_pass(&mut self);

    /// A compute dispatch between render passes, never inside one. Earlier commands' writes are
    /// seen, later draws, dispatches and indirect reads see its writes. Records nothing where
    /// the device has no `compute_in_command_lists`.
    fn dispatch(&mut self, _pipeline: PipelineHandle, _bindings: Bindings<'_>, _grid: [u32; 3]) {}

    /// As [`Self::dispatch`], with group counts as three `u32` at `offset` in `args`, a buffer
    /// with `INDIRECT` usage.
    fn dispatch_indirect(
        &mut self,
        _pipeline: PipelineHandle,
        _bindings: Bindings<'_>,
        _args: BufferHandle,
        _offset: u64,
    ) {
    }
}
