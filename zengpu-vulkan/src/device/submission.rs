use super::*;

pub(super) struct FencePool {
    inner: Arc<VulkanDeviceInner>,
    free: Mutex<Vec<vk::Fence>>,
    /// Lock order: `waits`, then `free`.
    waits: Mutex<FenceWaits>,
}

#[derive(Default)]
struct FenceWaits {
    waiters: usize,
    parked: Vec<vk::Fence>,
}

pub(super) struct VulkanSubmissionState {
    pub(super) fence: Option<vk::Fence>,
    pub(super) cmd: Option<vk::CommandBuffer>,
    pub(super) retained: Option<Arc<buffer_transfer::AsyncBuffer>>,
}

impl VulkanSubmissionState {
    const DONE: Self = Self {
        fence: None,
        cmd: None,
        retained: None,
    };
}

/// Submissions dropped while their work still ran. `reap_orphans` recycles their fence, command
/// buffer and deferred frees once the work finishes.
pub(super) type Orphans = Arc<Mutex<Vec<VulkanSubmission>>>;

#[cfg(test)]
pub(super) static FORCED_FENCE_STATUS_ERROR: Mutex<Option<vk::Result>> = Mutex::new(None);

pub(super) enum DeferredVulkanResource {
    Buffer(u32, VulkanBuffer),
    Texture(u32, VulkanTexture),
    Sampler(u32, vk::Sampler),
    Pipeline(u32, VulkanPipeline),
    QueryPool(vk::QueryPool),
}

/// Which queue work goes to. `Async` is the compute family when the GPU has one, else the main
/// queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lane {
    Main,
    Async,
}

/// Compute queue behind `submit_compute_async`, with the timeline its tickets name.
pub(crate) struct AsyncLane {
    pub family: u32,
    pub queue: vk::Queue,
    /// Own lock when `dedicated`. Otherwise the main queue's lock is used.
    pub lock: Mutex<()>,
    pub dedicated: bool,
    pub timeline: vk::Semaphore,
    /// Last value signalled. Advanced under the lane's lock, so values follow queue order.
    pub signalled: AtomicU64,
}

/// Queue work, numbered in submission order. Serial `n` is finished once every serial up to `n`
/// is.
///
/// Main-queue work finishes in order, so observing one serial finished covers the earlier main
/// serials. Async work can finish out of order, so an open async serial holds back the count.
#[derive(Default)]
pub(crate) struct QueueSerials {
    submitted: AtomicU64,
    completed: AtomicU64,
    open: Mutex<OpenSerials>,
}

#[derive(Default)]
pub(super) struct OpenSerials {
    main: BTreeSet<u64>,
    asynchronous: BTreeSet<u64>,
}

impl QueueSerials {
    /// Numbers a main-queue submission that reached the queue. Call with the queue lock held,
    /// right after the submit, so numbers follow queue order.
    pub(crate) fn next(&self) -> u64 {
        self.number(Lane::Main)
    }

    /// Numbers an async submission that reached its queue.
    pub(crate) fn next_async(&self) -> u64 {
        self.number(Lane::Async)
    }

    fn number(&self, lane: Lane) -> u64 {
        let mut open = self.open.lock().unwrap();
        let serial = self.submitted.load(Ordering::Acquire) + 1;
        self.submitted.store(serial, Ordering::Release);
        match lane {
            Lane::Main => open.main.insert(serial),
            Lane::Async => open.asynchronous.insert(serial),
        };
        serial
    }

    /// A main-queue serial finished. Everything earlier on the main queue did too.
    pub(crate) fn complete(&self, serial: u64) {
        let mut open = self.open.lock().unwrap();
        open.main = open.main.split_off(&(serial + 1));
        self.publish(&open);
    }

    /// An async serial finished. Only it is cleared: async work can finish out of order.
    pub(crate) fn complete_async(&self, serial: u64) {
        let mut open = self.open.lock().unwrap();
        open.asynchronous.remove(&serial);
        self.publish(&open);
    }

    /// Everything numbered up to `serial` is finished. Only for after a full device idle.
    pub(crate) fn complete_all(&self, serial: u64) {
        let mut open = self.open.lock().unwrap();
        open.main = open.main.split_off(&(serial + 1));
        open.asynchronous = open.asynchronous.split_off(&(serial + 1));
        self.publish(&open);
    }

    fn publish(&self, open: &OpenSerials) {
        let first_open = [open.main.first(), open.asynchronous.first()]
            .into_iter()
            .flatten()
            .min();
        let done = match first_open {
            Some(&first) => first - 1,
            None => self.submitted.load(Ordering::Acquire),
        };
        self.completed.fetch_max(done, Ordering::AcqRel);
    }

    pub(crate) fn submitted(&self) -> u64 {
        self.submitted.load(Ordering::Acquire)
    }

    pub(crate) fn completed(&self) -> u64 {
        self.completed.load(Ordering::Acquire)
    }

    pub(crate) fn idle(&self) -> bool {
        self.completed() >= self.submitted()
    }
}

/// A resource an open command list recorded against, by slot index.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ListRef {
    Buffer(u32),
    Texture(u32),
    Pipeline(u32),
    QueryPool(u32),
}

/// Lock order: resource tables, then this. A list takes it while resolving a handle, so a
/// destroy sees the reference or the list sees the stale handle.
#[derive(Default)]
pub(crate) struct VulkanLifetimeState {
    /// Destroyed while work pending: freed when that work finishes.
    pub(super) deferred: Vec<(u64, DeferredVulkanResource)>,
    /// Last submission per buffer (by bindless index).
    pub(super) buffer_use: HashMap<u32, u64>,
    /// Open lists recording against each resource.
    pub(super) open: HashMap<ListRef, u32>,
    /// Destroyed while an open list references them: native object kept until the last list lets
    /// go.
    pub(super) held: Vec<(ListRef, DeferredVulkanResource)>,
}

impl VulkanLifetimeState {
    /// One more open list references `key`.
    pub(crate) fn hold(&mut self, key: ListRef) {
        *self.open.entry(key).or_insert(0) += 1;
    }

    pub(super) fn is_open(&self, key: ListRef) -> bool {
        self.open.contains_key(&key)
    }

    /// Keeps a destroyed resource's native object for the open lists that reference it.
    pub(super) fn park(&mut self, key: ListRef, resource: DeferredVulkanResource) {
        self.held.push((key, resource));
    }

    /// A list lets go of `keys`. Held resources nobody references anymore are freed by the next
    /// garbage collection, once everything submitted so far is done.
    pub(crate) fn release(&mut self, keys: impl IntoIterator<Item = ListRef>, submitted: u64) {
        for key in keys {
            let Some(count) = self.open.get_mut(&key) else {
                continue;
            };
            *count -= 1;
            if *count > 0 {
                continue;
            }
            self.open.remove(&key);
            let (free, keep): (Vec<_>, Vec<_>) = mem::take(&mut self.held)
                .into_iter()
                .partition(|(held, _)| *held == key);
            self.held = keep;
            self.deferred
                .extend(free.into_iter().map(|(_, resource)| (submitted, resource)));
        }
    }

    pub(super) fn buffer_busy(&self, index: u32, completed: u64) -> bool {
        self.buffer_use
            .get(&index)
            .is_some_and(|serial| *serial > completed)
    }

    /// Keeps the latest serial: lanes number submissions and record them in either order.
    pub(crate) fn mark_used(&mut self, indices: &[u32], serial: u64) {
        for &index in indices {
            let last = self.buffer_use.entry(index).or_insert(serial);
            *last = (*last).max(serial);
        }
    }

    pub(super) fn take_ready(&mut self, completed: u64) -> Vec<DeferredVulkanResource> {
        self.buffer_use.retain(|_, serial| *serial > completed);
        let (ready, waiting): (Vec<_>, Vec<_>) = mem::take(&mut self.deferred)
            .into_iter()
            .partition(|(serial, _)| *serial <= completed);
        self.deferred = waiting;
        ready.into_iter().map(|(_, resource)| resource).collect()
    }
}

/// Fence-backed submission. Completion releases its fence and command buffer once. After a
/// timed-out wait this handle still owns both, so a later poll or wait is safe.
pub(super) struct VulkanSubmission {
    pub(super) cycle_id: u64,
    pub(super) serial: u64,
    pub(super) lane: Lane,
    pub(super) inner: Arc<VulkanDeviceInner>,
    pub(super) fence_pool: Arc<FencePool>,
    pub(super) cmd_pool: Arc<CmdListPool>,
    pub(super) buffers: Arc<Mutex<SlotMap<marker::Buffer, VulkanBuffer>>>,
    pub(super) textures: Arc<Mutex<SlotMap<marker::Texture, VulkanTexture>>>,
    pub(super) samplers: Arc<Mutex<SlotMap<marker::Sampler, vk::Sampler>>>,
    pub(super) pipelines: Arc<Mutex<SlotMap<marker::Pipeline, VulkanPipeline>>>,
    pub(super) level_slots: Arc<Mutex<LevelSlots>>,
    pub(super) lifetime: Arc<Mutex<VulkanLifetimeState>>,
    pub(super) orphans: Orphans,
    pub(super) state: Mutex<VulkanSubmissionState>,
}

impl VulkanSubmission {
    fn fence_status(&self, fence: vk::Fence) -> StdResult<bool, vk::Result> {
        #[cfg(test)]
        if let Some(error) = FORCED_FENCE_STATUS_ERROR.lock().unwrap().take() {
            return Err(error);
        }
        unsafe { self.inner.device.get_fence_status(fence) }
    }
    fn complete_locked(&self, state: &mut VulkanSubmissionState) {
        if let Some(fence) = state.fence.take() {
            self.fence_pool.release(fence);
        }
        if let Some(cmd) = state.cmd.take() {
            self.cmd_pool.release(cmd);
        }
        self.release_in_flight();
        state.retained = None;
    }

    pub(super) fn timeout_ns(timeout: Duration) -> u64 {
        timeout.as_nanos().min(u128::from(u64::MAX)) as u64
    }

    fn release_in_flight(&self) {
        match self.lane {
            Lane::Main => self.inner.serials.complete(self.serial),
            Lane::Async => self.inner.serials.complete_async(self.serial),
        }
        let deferred = self
            .lifetime
            .lock()
            .unwrap()
            .take_ready(self.inner.serials.completed());
        destroy_deferred_vulkan(
            &self.inner,
            &self.buffers,
            &self.textures,
            &self.samplers,
            &self.pipelines,
            &self.level_slots,
            deferred,
        );
    }
}

impl GpuSubmission for VulkanSubmission {
    fn cycle_id(&self) -> u64 {
        self.cycle_id
    }

    fn poll(&self) -> Result<SubmissionStatus> {
        let mut state = self.state.lock().unwrap();
        let Some(fence) = state.fence else {
            return Ok(SubmissionStatus::Complete);
        };
        if self.inner.serials.completed() >= self.serial {
            self.complete_locked(&mut state);
            return Ok(SubmissionStatus::Complete);
        }
        let signaled = self
            .fence_status(fence)
            .map_err(|e| map_vk_err("vkGetFenceStatus", e))?;
        if signaled {
            self.complete_locked(&mut state);
            Ok(SubmissionStatus::Complete)
        } else {
            Ok(SubmissionStatus::Pending)
        }
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let Some(fence) = state.fence else {
            return Ok(());
        };
        if self.inner.serials.completed() >= self.serial {
            self.complete_locked(&mut state);
            return Ok(());
        }
        let result = unsafe {
            self.inner
                .device
                .wait_for_fences(&[fence], true, Self::timeout_ns(timeout))
        };
        match result {
            Ok(()) => {
                self.complete_locked(&mut state);
                Ok(())
            }
            Err(vk::Result::TIMEOUT) => Err(GpuError::Timeout),
            Err(e) => Err(map_vk_err("vkWaitForFences", e)),
        }
    }
}

impl Drop for VulkanSubmission {
    fn drop(&mut self) {
        let mut state = mem::replace(self.state.get_mut().unwrap(), VulkanSubmissionState::DONE);
        let Some(fence) = state.fence else {
            return;
        };
        let status = if self.inner.serials.completed() >= self.serial {
            Ok(true)
        } else {
            self.fence_status(fence)
        };
        match status {
            Ok(true) => self.complete_locked(&mut state),
            Err(vk::Result::ERROR_DEVICE_LOST) => {
                unsafe { self.inner.device.destroy_fence(fence, None) };
                self.release_in_flight();
            }
            // A host/device allocation error while querying a fence does not
            // prove completion. Keep resources until a later query or idle wait.
            Ok(false) | Err(_) => {
                let orphan = self.orphan(state);
                self.orphans.lock().unwrap().push(orphan);
            }
        }
    }
}

impl VulkanSubmission {
    /// Copy of this submission holding `state`, outlives the original.
    fn orphan(&self, state: VulkanSubmissionState) -> Self {
        Self {
            cycle_id: self.cycle_id,
            serial: self.serial,
            lane: self.lane,
            inner: Arc::clone(&self.inner),
            fence_pool: Arc::clone(&self.fence_pool),
            cmd_pool: Arc::clone(&self.cmd_pool),
            buffers: Arc::clone(&self.buffers),
            textures: Arc::clone(&self.textures),
            samplers: Arc::clone(&self.samplers),
            pipelines: Arc::clone(&self.pipelines),
            level_slots: Arc::clone(&self.level_slots),
            lifetime: Arc::clone(&self.lifetime),
            orphans: Arc::clone(&self.orphans),
            state: Mutex::new(state),
        }
    }
}

impl FencePool {
    pub(super) fn new(inner: Arc<VulkanDeviceInner>) -> Self {
        Self {
            inner,
            free: Mutex::new(Vec::new()),
            waits: Mutex::new(FenceWaits::default()),
        }
    }

    pub(super) fn acquire(&self) -> Result<vk::Fence> {
        let fence = self.free.lock().unwrap().pop();
        match fence {
            Some(fence) => {
                unsafe {
                    self.inner
                        .device
                        .reset_fences(&[fence])
                        .map_err(|e| GpuError::Backend(format!("vkResetFences: {e}")))?;
                }
                Ok(fence)
            }
            None => unsafe {
                self.inner
                    .device
                    .create_fence(&vk::FenceCreateInfo::default(), None)
                    .map_err(|e| GpuError::Backend(format!("vkCreateFence: {e}")))
            },
        }
    }

    /// Parked while any waiter is registered, so a fence a waiter holds is never reset or reused.
    pub(super) fn release(&self, fence: vk::Fence) {
        let mut waits = self.waits.lock().unwrap();
        if waits.waiters > 0 {
            waits.parked.push(fence);
        } else {
            self.free.lock().unwrap().push(fence);
        }
    }

    /// Register before copying fences out from under the lock that guards their release.
    pub(super) fn begin_wait(&self) {
        self.waits.lock().unwrap().waiters += 1;
    }

    /// The last waiter out returns the parked fences.
    pub(super) fn end_wait(&self) {
        let mut waits = self.waits.lock().unwrap();
        waits.waiters -= 1;
        if waits.waiters == 0 {
            self.free.lock().unwrap().append(&mut waits.parked);
        }
    }

    #[cfg(test)]
    pub(super) fn parked_count(&self) -> usize {
        self.waits.lock().unwrap().parked.len()
    }
}

impl Drop for FencePool {
    fn drop(&mut self) {
        let mut free = self.free.lock().unwrap();
        free.append(&mut self.waits.lock().unwrap().parked);
        for fence in free.drain(..) {
            unsafe {
                self.inner.device.destroy_fence(fence, None);
            }
        }
    }
}

pub(super) fn destroy_deferred_vulkan(
    inner: &VulkanDeviceInner,
    buffers: &Mutex<SlotMap<marker::Buffer, VulkanBuffer>>,
    textures: &Mutex<SlotMap<marker::Texture, VulkanTexture>>,
    samplers: &Mutex<SlotMap<marker::Sampler, vk::Sampler>>,
    pipelines: &Mutex<SlotMap<marker::Pipeline, VulkanPipeline>>,
    level_slots: &Mutex<LevelSlots>,
    deferred: Vec<DeferredVulkanResource>,
) {
    for resource in deferred {
        match resource {
            DeferredVulkanResource::Buffer(index, buffer) => {
                unsafe {
                    if !buffer.mapped.is_null() {
                        inner.device.unmap_memory(buffer.memory);
                    }
                    inner.device.destroy_buffer(buffer.buffer, None);
                    inner.device.free_memory(buffer.memory, None);
                }
                buffers.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::Texture(index, texture) => {
                {
                    let mut slots = level_slots.lock().unwrap();
                    for level in &texture.level_views {
                        slots.release(level.slot);
                    }
                }
                unsafe { texture.destroy(&inner.device) };
                textures.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::Sampler(index, sampler) => {
                unsafe { inner.device.destroy_sampler(sampler, None) };
                samplers.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::Pipeline(index, pipeline) => {
                let (pipeline, layout) = pipeline.handles();
                unsafe {
                    inner.device.destroy_pipeline(pipeline, None);
                    inner.device.destroy_pipeline_layout(layout, None);
                }
                pipelines.lock().unwrap().release_retired(index);
            }
            DeferredVulkanResource::QueryPool(pool) => {
                unsafe { inner.device.destroy_query_pool(pool, None) };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Submissions race on the lifetime lock, so a smaller serial can land after a larger one.
    #[test]
    fn last_use_keeps_the_latest_serial() {
        let mut state = VulkanLifetimeState::default();
        state.mark_used(&[7], 6);
        state.mark_used(&[7], 5);
        assert!(state.buffer_busy(7, 5), "serial 6 still pending at 5");
    }
}
