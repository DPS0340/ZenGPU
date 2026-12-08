//! Pooled buffer allocation for [`crate::DeviceArray`].
//!
//! Size-classed free list, so repeated elementwise/BLAS ops skip the device allocator.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::collections::HashMap;
use std::mem::take;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use zengpu_hal::{
    BufferDesc, BufferHandle, BufferUsage, DType, GpuDevice, MemoryUsage, Result, UsageError,
};

use crate::DeviceArray;

/// Top bit: allocation was freed. Low bits: in-flight lease count.
const FREED: u64 = 1 << 63;

/// One pool allocation, shared by an array's clones. Freeing any of them ends it for all.
#[derive(Debug, Clone)]
pub(crate) struct Checkout {
    id: u64,
    state: Arc<AtomicU64>,
}

impl Checkout {
    pub(crate) fn is_live(&self) -> bool {
        self.state.load(Ordering::Acquire) & FREED == 0
    }

    /// Takes a lease unless freed. Validation and lease are one step, so a free either
    /// comes first (this fails) or sees the lease.
    pub(crate) fn try_lease(&self) -> Option<Lease> {
        let mut s = self.state.load(Ordering::Acquire);
        loop {
            if s & FREED != 0 {
                return None;
            }
            match self.state.compare_exchange_weak(
                s,
                s + 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => return Some(Lease(Arc::clone(&self.state))),
                Err(now) => s = now,
            }
        }
    }
}

/// Keeps a freed buffer out of the free list while GPU work may still use it.
#[derive(Debug)]
pub(crate) struct Lease(Arc<AtomicU64>);

impl Drop for Lease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// Leases one submission holds. Released once it completes, or when dropped.
#[derive(Debug, Default)]
pub(crate) struct Leases(Mutex<Vec<Lease>>);

impl Leases {
    pub(crate) fn new(leases: Vec<Lease>) -> Self {
        Self(Mutex::new(leases))
    }

    pub(crate) fn release(&self) {
        drop(take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner())));
    }
}

/// A freed allocation that a submission still holds a lease on.
struct Retired {
    state: Arc<AtomicU64>,
    buffer: BufferHandle,
    size: u64,
}

/// Pooled [`DeviceArray`] allocator. Freed buffers return to a free list keyed by size class.
pub struct BufferPool {
    device: Arc<dyn GpuDevice>,
    state: Mutex<PoolState>,
}

/// Buffer capacities tracked by a pool, not driver allocation sizes. Live buffers
/// are never evicted. Cached buffers are rebuildable and subject to the limit.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct BufferPoolStats {
    pub live_bytes: u64,
    pub live_allocations: usize,
    pub cached_bytes: u64,
    pub cached_buffers: usize,
    pub cache_limit: u64,
}

#[derive(Default)]
struct PoolState {
    free: HashMap<u64, Vec<BufferHandle>>,
    live: HashMap<u64, (BufferHandle, u64)>,
    /// Freed but still leased; back in `free` once the lease count is zero.
    retired: Vec<Retired>,
    live_bytes: u64,
    cached_bytes: u64,
    cached_buffers: usize,
    cache_limit: u64,
}

impl PoolState {
    /// Caches `buffer` if the limit allows. Otherwise hands it back to destroy.
    fn cache(&mut self, buffer: BufferHandle, size: u64) -> Option<BufferHandle> {
        match self
            .cached_bytes
            .checked_add(size)
            .filter(|&total| total <= self.cache_limit)
        {
            Some(total) => {
                self.free.entry(size).or_default().push(buffer);
                self.cached_bytes = total;
                self.cached_buffers += 1;
                None
            }
            None => Some(buffer),
        }
    }

    /// Moves retired buffers with no lease left into the cache. Returns those to destroy.
    fn sweep(&mut self) -> Vec<(BufferHandle, u64)> {
        let mut destroy = Vec::new();
        let mut i = 0;
        while i < self.retired.len() {
            if self.retired[i].state.load(Ordering::Acquire) & !FREED == 0 {
                let r = self.retired.swap_remove(i);
                destroy.extend(self.cache(r.buffer, r.size).map(|b| (b, r.size)));
            } else {
                i += 1;
            }
        }
        destroy
    }

    fn trim(&mut self, keep: u64) -> Vec<(BufferHandle, u64)> {
        self.free.retain(|_, list| !list.is_empty());
        let mut removed = Vec::new();
        while self.cached_bytes > keep {
            let Some(size) = self.free.keys().copied().max() else {
                break;
            };
            let list = self.free.get_mut(&size).expect("size class exists");
            if let Some(buffer) = list.pop() {
                self.cached_bytes -= size;
                self.cached_buffers -= 1;
                removed.push((buffer, size));
            }
            if list.is_empty() {
                self.free.remove(&size);
            }
        }
        removed
    }
}

impl BufferPool {
    pub fn new(device: Arc<dyn GpuDevice>) -> Self {
        Self::with_cache_limit(device, u64::MAX)
    }

    /// Creates a pool with a byte limit on unused buffers. Zero disables buffer
    /// retention; live allocations are unaffected. `new` retains its existing
    /// unlimited-cache behaviour for callers that manage pressure themselves.
    pub fn with_cache_limit(device: Arc<dyn GpuDevice>, max_cached_bytes: u64) -> Self {
        Self {
            device,
            state: Mutex::new(PoolState {
                cache_limit: max_cached_bytes,
                ..Default::default()
            }),
        }
    }

    /// Reads capacity accounting without a device query or GPU synchronization.
    pub fn stats(&self) -> BufferPoolStats {
        let state = self.state.lock().unwrap();
        BufferPoolStats {
            live_bytes: state.live_bytes,
            live_allocations: state.live.len(),
            cached_bytes: state.cached_bytes,
            cached_buffers: state.cached_buffers,
            cache_limit: state.cache_limit,
        }
    }

    /// Changes the retained-byte limit and releases excess unused buffers,
    /// largest size classes first. Returns the buffer capacities released.
    pub fn set_cache_limit(&self, max_cached_bytes: u64) -> u64 {
        let removed = {
            let mut state = self.state.lock().unwrap();
            state.cache_limit = max_cached_bytes;
            let mut removed = state.sweep();
            removed.extend(state.trim(max_cached_bytes));
            removed
        };
        self.destroy_unused(removed)
    }

    /// Releases unused buffers until at most `keep` bytes remain. Does not change
    /// the configured limit. Destruction happens outside the pool lock; backend
    /// resource lifetime rules still apply to work already in flight.
    pub fn trim_unused(&self, keep: u64) -> u64 {
        let removed = {
            let mut state = self.state.lock().unwrap();
            let mut removed = state.sweep();
            removed.extend(state.trim(keep));
            removed
        };
        self.destroy_unused(removed)
    }

    fn destroy_unused(&self, removed: Vec<(BufferHandle, u64)>) -> u64 {
        let mut bytes = 0u64;
        for (buffer, size) in removed {
            bytes = bytes.saturating_add(size);
            self.device.destroy_buffer(buffer);
        }
        bytes
    }

    pub fn device(&self) -> &dyn GpuDevice {
        &*self.device
    }

    /// Allocate a [`DeviceArray`], reusing a free buffer of the same size class. Contents are
    /// unspecified, even on reuse.
    pub fn alloc(&self, shape: Vec<u32>, dtype: DType) -> Result<DeviceArray> {
        let len = checked_len(&shape)?;
        let requested = len as u64 * dtype.size_bytes() as u64;
        let allocation_size = size_class(requested);
        static NEXT_ALLOCATION: AtomicU64 = AtomicU64::new(1);
        #[allow(deprecated)]
        let identity = NEXT_ALLOCATION
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |next| {
                next.checked_add(1)
            })
            .map_err(|_| {
                UsageError::BindingMismatch("pool allocation identities exhausted".into())
            })?;

        let (buffer, swept) = {
            let mut state = self.state.lock().unwrap();
            let swept = state.sweep();
            let reused = state.free.get_mut(&allocation_size).and_then(Vec::pop);
            if reused.is_some() {
                state.cached_bytes -= allocation_size;
                state.cached_buffers -= 1;
            }
            (reused, swept)
        };
        self.destroy_unused(swept);
        let buffer = match buffer {
            Some(b) => b,
            None => self.device.create_buffer(BufferDesc {
                size: allocation_size,
                usage: BufferUsage::STORAGE
                    | BufferUsage::READBACK
                    | BufferUsage::TRANSFER_SRC
                    | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::GpuOnly,
            })?,
        };

        {
            let mut state = self.state.lock().unwrap();
            state.live.insert(identity, (buffer, allocation_size));
            state.live_bytes = state.live_bytes.saturating_add(allocation_size);
        }
        let mut array = DeviceArray::with_allocation_size(buffer, shape, dtype, allocation_size);
        array.pool_allocation = Some(Checkout {
            id: identity,
            state: Arc::new(AtomicU64::new(0)),
        });
        Ok(array)
    }

    /// Return `array`'s buffer to its size class while the cache limit allows it;
    /// excess buffers are destroyed. Returning one clone
    /// ends the allocation for every alias. Duplicate, stale and foreign returns are ignored; see
    /// [`Self::try_free`] to diagnose them.
    pub fn free(&self, array: DeviceArray) {
        let _ = self.try_free(array);
    }

    /// Frees only a live allocation from this pool. The checkout identity stops an old clone from
    /// freeing a reused buffer.
    ///
    /// # Errors
    ///
    /// Returns an error for a duplicate, stale, or foreign array.
    pub fn try_free(&self, array: DeviceArray) -> Result<()> {
        let mut state = self.state.lock().unwrap();
        let checkout = array.pool_allocation.ok_or_else(|| {
            UsageError::BindingMismatch("array was not allocated by this pool".into())
        })?;
        let Some(&(buffer, size)) = state
            .live
            .get(&checkout.id)
            .filter(|(buffer, _)| *buffer == array.buffer)
        else {
            return Err(UsageError::BindingMismatch(
                "array allocation is not live in this pool".into(),
            )
            .into());
        };
        state.live.remove(&checkout.id);
        state.live_bytes -= size;
        // no new lease after this; an old one keeps the buffer retired
        let leased = checkout.state.fetch_or(FREED, Ordering::AcqRel) != 0;
        let mut destroy = state.sweep();
        if leased {
            state.retired.push(Retired {
                state: checkout.state,
                buffer,
                size,
            });
        } else {
            destroy.extend(state.cache(buffer, size).map(|b| (b, size)));
        }
        drop(state);
        self.destroy_unused(destroy);
        Ok(())
    }
}

pub(crate) fn checked_len(shape: &[u32]) -> Result<u32> {
    let multiply = |len: u32, &dim: &u32| -> Result<u32> {
        len.checked_mul(dim).ok_or_else(|| {
            UsageError::BindingMismatch("array shape exceeds u32 element or stride capacity".into())
                .into()
        })
    };
    let len = shape.iter().try_fold(1u32, multiply)?;
    shape.iter().rev().try_fold(1u32, multiply)?;
    Ok(len)
}

/// Buffer size for `size` bytes: powers of two up to 1 MiB, then steps of 1/8 of the power. Waste
/// stays under 12.5% for large arrays.
fn size_class(size: u64) -> u64 {
    const MIN_CLASS: u64 = 256;
    const FINE_FROM: u64 = 1 << 20;
    let pow2 = size.max(1).next_power_of_two().max(MIN_CLASS);
    if pow2 <= FINE_FROM {
        return pow2;
    }
    let step = pow2 / 16;
    size.div_ceil(step) * step
}

impl Drop for BufferPool {
    fn drop(&mut self) {
        let mut state = self.state.lock().unwrap();
        for buffers in state.free.values_mut() {
            for buffer in buffers.drain(..) {
                self.device.destroy_buffer(buffer);
            }
        }
        for retired in state.retired.drain(..) {
            self.device.destroy_buffer(retired.buffer);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use zengpu_cpu::CpuDevice;
    use zengpu_hal::DType;

    use super::{BufferPool, checked_len, size_class};
    use crate::OpList;

    fn pool() -> BufferPool {
        BufferPool::new(Arc::new(CpuDevice::new()))
    }

    #[test]
    fn leased_free_is_not_reused_until_lease_drops() {
        let pool = pool();
        let a = pool.alloc(vec![8], DType::F32).unwrap();
        let buffer = a.buffer;
        let lease = a.pool_allocation.as_ref().unwrap().try_lease().unwrap();
        pool.try_free(a).unwrap();
        assert_eq!(pool.stats().cached_buffers, 0);

        let b = pool.alloc(vec![8], DType::F32).unwrap();
        assert_ne!(b.buffer, buffer);
        pool.free(b);

        drop(lease);
        // swept in ahead of b's cached buffer, so it pops first
        let c = pool.alloc(vec![8], DType::F32).unwrap();
        assert_eq!(c.buffer, buffer);
    }

    #[test]
    fn freed_allocation_cannot_be_leased() {
        let pool = pool();
        let a = pool.alloc(vec![8], DType::F32).unwrap();
        let checkout = a.pool_allocation.clone().unwrap();
        pool.free(a);
        assert!(checkout.try_lease().is_none());
    }

    #[test]
    fn unleased_free_is_reused_at_once() {
        let pool = pool();
        let a = pool.alloc(vec![8], DType::F32).unwrap();
        let buffer = a.buffer;
        pool.free(a);
        assert_eq!(pool.alloc(vec![8], DType::F32).unwrap().buffer, buffer);
    }

    #[test]
    fn submit_rejects_array_freed_before_it() {
        let pool = pool();
        let mut ops = OpList::new(&pool);
        let a = pool.alloc(vec![8], DType::F32).unwrap();
        ops.validate_array(&a).unwrap();
        let stale = a.clone();
        pool.free(a);
        assert!(ops.submit(pool.device(), 1).is_err());
        assert!(ops.run(pool.device()).is_err());
        drop(stale);
    }

    #[test]
    fn submitted_array_freed_early_stays_out_of_reuse_until_complete() {
        let pool = pool();
        let mut ops = OpList::new(&pool);
        let a = pool.alloc(vec![8], DType::F32).unwrap();
        let buffer = a.buffer;
        ops.validate_array(&a).unwrap();
        let submission = ops.submit(pool.device(), 1).unwrap();
        pool.free(a);

        let b = pool.alloc(vec![8], DType::F32).unwrap();
        assert_ne!(b.buffer, buffer);

        // wait observed completion, so the lease is gone
        submission.wait(Duration::MAX).unwrap();
        let c = pool.alloc(vec![8], DType::F32).unwrap();
        assert_eq!(c.buffer, buffer);
    }

    #[test]
    fn rejects_overflowing_shapes_and_strides() {
        assert!(checked_len(&[65536, 65536]).is_err());
        assert!(checked_len(&[0, 65536, 65536]).is_err());
        assert!(checked_len(&[65536, 65536, 0]).is_err());
        assert_eq!(checked_len(&[2, 3, 4]).unwrap(), 24);
        assert_eq!(checked_len(&[2, 0, 4]).unwrap(), 0);
        assert_eq!(checked_len(&[]).unwrap(), 1);
    }

    #[test]
    fn size_classes_are_power_of_two_with_minimum_and_bounded_waste() {
        assert_eq!(size_class(0), 256);
        assert_eq!(size_class(1), 256);
        assert_eq!(size_class(255), 256);
        assert_eq!(size_class(256), 256);
        assert_eq!(size_class(257), 512);
        assert_eq!(size_class(4097), 8192);
        assert_eq!(size_class(1 << 20), 1 << 20);

        let weight = 4096 * 11008 * 4;
        assert_eq!(size_class(weight), 176 << 20);
        assert_eq!(size_class((1 << 20) + 1), (1 << 20) + (1 << 17));
        for size in [(1u64 << 20) + 1, 3 << 20, 100_000_000, 180_355_072, 5 << 30] {
            let class = size_class(size);
            assert!(class >= size, "{size}");
            assert!(class - size < size / 8, "{size} -> {class}");
            assert_eq!(size_class(class), class, "{size}");
        }
    }
}
