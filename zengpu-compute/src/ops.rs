//! Recorded kernel launches that run together.
//!
//! One-at-a-time launches wait for the GPU after each op (~29 µs on HIP, ~50 µs on Vulkan, even for
//! tiny ops). An [`OpList`] records launches and submits them as one batch: each op sees the
//! previous one's writes, and the list waits once.
//!
//! A list can run repeatedly with the same arrays (e.g. once per token). Scratch arrays (split-K
//! workspaces etc.) are held by the list and returned to the pool on clear or drop, after its
//! submissions finish.

use std::mem::take;
use std::ptr::addr_eq;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use zengpu_hal::{
    Bindings, BufferHandle, DType, DispatchOp, GpuDevice, GpuSubmission, PipelineHandle, Result,
    Scalar, Submission, SubmissionStatus, UsageError,
};

use crate::pool::{Checkout, Lease, Leases};
use crate::{BufferPool, DeviceArray};

/// One recorded launch, owning the args [`DispatchOp`] borrows.
#[derive(Debug, Clone)]
struct Recorded {
    pipeline: PipelineHandle,
    buffers: Vec<u32>,
    scalars: Vec<Scalar>,
    grid: [u32; 3],
}

/// A buffer the list's launches read or write, and the pool checkout it belongs to.
struct Required {
    buffer: BufferHandle,
    bytes: u64,
    checkout: Option<Checkout>,
}

/// Launches recorded for one submission, with their scratch arrays.
pub struct OpList<'p> {
    pool: &'p BufferPool,
    ops: Vec<Recorded>,
    temporaries: Vec<DeviceArray>,
    required_buffers: Vec<Required>,
    /// Submissions that may still use the scratch, waited for before it goes back to the pool.
    /// Each holds the pool leases that keep its arrays out of reuse until it completes.
    pending: Mutex<Vec<(Arc<Submission>, Arc<Leases>)>>,
}

/// The caller's handle to a submission the list also keeps.
struct Shared(Arc<Submission>, Arc<Leases>);

impl GpuSubmission for Shared {
    fn cycle_id(&self) -> u64 {
        self.0.cycle_id()
    }

    fn poll(&self) -> Result<SubmissionStatus> {
        let status = self.0.poll()?;
        if matches!(status, SubmissionStatus::Complete) {
            self.1.release();
        }
        Ok(status)
    }

    fn wait(&self, timeout: Duration) -> Result<()> {
        self.0.wait(timeout)?;
        self.1.release();
        Ok(())
    }
}

impl<'p> OpList<'p> {
    /// Empty list. Scratch arrays come from and return to `pool`.
    pub fn new(pool: &'p BufferPool) -> Self {
        Self {
            pool,
            ops: Vec::new(),
            temporaries: Vec::new(),
            required_buffers: Vec::new(),
            pending: Mutex::new(Vec::new()),
        }
    }

    pub fn pool(&self) -> &'p BufferPool {
        self.pool
    }

    /// Record a launch of `pipeline` over `grid` workgroups. `buffers` are bindless
    /// slots ([`zengpu_hal::Handle::index`]).
    pub fn dispatch(
        &mut self,
        pipeline: PipelineHandle,
        buffers: &[u32],
        scalars: &[Scalar],
        grid: [u32; 3],
    ) {
        self.ops.push(Recorded {
            pipeline,
            buffers: buffers.to_vec(),
            scalars: scalars.to_vec(),
            grid,
        });
    }

    /// Keep this handle and byte capacity valid until the list runs. Raw bindless slots carry
    /// no lifetime.
    pub fn require_buffer(&mut self, buffer: BufferHandle, bytes: u64) {
        self.required_buffers.push(Required {
            buffer,
            bytes,
            checkout: None,
        });
    }

    /// As [`Self::require_buffer`] for an array, whose pool checkout must also still be live.
    pub(crate) fn require_array(&mut self, array: &DeviceArray) {
        self.required_buffers.push(Required {
            buffer: array.buffer,
            bytes: array.size_bytes(),
            checkout: array.pool_allocation.clone(),
        });
    }

    /// Validates `array` immediately and keeps its full handle and pool checkout, so `submit` can
    /// re-check them before slot indices reach the GPU.
    pub fn validate_array(&mut self, array: &DeviceArray) -> Result<u32> {
        let len = array.validate_contiguous(self.pool.device())?;
        self.require_array(array);
        Ok(len)
    }

    /// Keeps `array` alive until the list is cleared or dropped. Use this for scratch that the ops
    /// need only while they run.
    pub fn keep(&mut self, array: DeviceArray) {
        self.required_buffers.push(Required {
            buffer: array.buffer,
            bytes: array.allocation_size_bytes(),
            checkout: array.pool_allocation.clone(),
        });
        self.temporaries.push(array);
    }

    pub fn scratch(&mut self, shape: Vec<u32>, dtype: DType) -> Result<u32> {
        let array = self.pool.alloc(shape, dtype)?;
        let slot = array.buffer.index();
        self.keep(array);
        Ok(slot)
    }

    pub fn len(&self) -> usize {
        self.ops.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Appends a recording atomically. On error, discards this attempt's launches and requirements,
    /// and returns its scratch arrays to the pool.
    ///
    /// The closure must only record. It must not clear or run the list.
    pub fn transaction<T>(&mut self, record: impl FnOnce(&mut Self) -> Result<T>) -> Result<T> {
        let checkpoint = (
            self.ops.len(),
            self.temporaries.len(),
            self.required_buffers.len(),
        );
        let result = record(self);
        if result.is_err() {
            self.ops.truncate(checkpoint.0);
            self.required_buffers.truncate(checkpoint.2);
            for array in self.temporaries.drain(checkpoint.1..) {
                self.pool.free(array);
            }
        }
        result
    }

    fn with_ops<T>(&self, run: impl FnOnce(&[DispatchOp<'_>]) -> T) -> T {
        let ops: Vec<DispatchOp<'_>> = self
            .ops
            .iter()
            .map(|op| DispatchOp {
                pipeline: op.pipeline,
                bindings: Bindings {
                    buffers: &op.buffers,
                    textures: &[],
                    images: &[],
                    scalars: &op.scalars,
                },
                grid: op.grid,
            })
            .collect();
        run(&ops)
    }

    /// Run all launches as one batch and wait. The list keeps its launches and scratch, so it can
    /// run again.
    pub fn run(&self, device: &dyn GpuDevice) -> Result<()> {
        let _leases = self.validate_and_lease(device)?;
        if self.ops.is_empty() {
            return Ok(());
        }
        self.with_ops(|ops| device.dispatch_batch(ops))
    }

    /// Submit as one batch without waiting. The list keeps the submission too, so a clear or drop
    /// waits for it before scratch goes back to the pool. Pooled arrays stay out of reuse, even if
    /// freed meanwhile, until the submission completes.
    pub fn submit(&self, device: &dyn GpuDevice, cycle_id: u64) -> Result<Submission> {
        let leases = Arc::new(Leases::new(self.validate_and_lease(device)?));
        let submission = Arc::new(self.with_ops(|ops| device.submit_batch(cycle_id, ops))?);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        // finished ones let go, so a list submitted every frame stays small
        pending.retain(|(s, held)| {
            let done = matches!(s.poll(), Ok(SubmissionStatus::Complete) | Err(_));
            if done {
                held.release();
            }
            !done
        });
        pending.push((Arc::clone(&submission), Arc::clone(&leases)));
        Ok(Box::new(Shared(submission, leases)))
    }

    /// Checks the device and sizes, and leases every pooled array in one pass. A free racing this
    /// either lands first, so the lease fails, or sees the lease and retires the buffer.
    fn validate_and_lease(&self, device: &dyn GpuDevice) -> Result<Vec<Lease>> {
        if !addr_eq(device.as_any(), self.pool.device().as_any()) {
            return Err(UsageError::BindingMismatch(
                "operation list must run on its pool device".into(),
            )
            .into());
        }
        let mut leases = Vec::new();
        for required in &self.required_buffers {
            if let Some(checkout) = &required.checkout {
                let Some(lease) = checkout.try_lease() else {
                    return Err(UsageError::BindingMismatch(
                        "recorded array was returned to its pool".into(),
                    )
                    .into());
                };
                leases.push(lease);
            }
            if device.buffer_size(required.buffer)? < required.bytes {
                return Err(
                    UsageError::BindingMismatch("recorded buffer is too small".into()).into(),
                );
            }
        }
        Ok(leases)
    }

    /// Forget the launches and return scratch arrays to the pool, once the list's submissions
    /// finish.
    pub fn clear(&mut self) {
        let pending = take(self.pending.get_mut().unwrap_or_else(|e| e.into_inner()));
        for (submission, leases) in pending {
            // an error, like a lost device, means the work is not running either
            let _ = submission.wait(Duration::MAX);
            leases.release();
        }
        self.ops.clear();
        self.required_buffers.clear();
        for array in take(&mut self.temporaries) {
            self.pool.free(array);
        }
    }
}

impl Drop for OpList<'_> {
    fn drop(&mut self) {
        self.clear();
    }
}
