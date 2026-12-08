use super::*;

/// Max storage buffers per bindless SSBO table (one per element type).
pub(super) const MAX_BINDLESS_BUFFERS: u32 = 4096;

pub(super) const MAX_BINDLESS_TEXTURES: u32 = 1024;

/// Floor for probe-and-halve: stop shrinking before going below these.
pub(super) const MIN_BINDLESS_BUFFERS: u32 = 64;
pub(super) const MIN_BINDLESS_TEXTURES: u32 = 64;

/// Storage-image slots for single-level views (`storage_level`), past the texture-index range.
pub(super) const MAX_LEVEL_VIEW_SLOTS: u32 = 256;

/// Bindless SSBO table for `buffer<f32>` access. Every `STORAGE` buffer is registered here,
/// whatever its ZSL element type: buffers are untyped at the HAL.
pub(super) const SSBO_BINDING_F32: u32 = 0;

/// Combined-image-sampler table. Numbered here only because it shares the descriptor set layout.
pub(super) const SSBO_BINDING_TEXTURES: u32 = 1;

/// Bindless SSBO table for `buffer<u32>`, same slot indices as the f32 table: `uint[]` access
/// without bitcasting.
pub(super) const SSBO_BINDING_U32: u32 = 2;

/// Bindless SSBO table for `buffer<i32>`, same slot indices as the f32 table.
pub(super) const SSBO_BINDING_I32: u32 = 3;

/// Bindless SSBO table for `buffer<u64>`, same slot indices as the f32 table. Only in the layout
/// when `ATOMIC_U64` is on.
pub(super) const SSBO_BINDING_U64: u32 = 5;

/// Storage-image table: each `STORAGE` texture's mip 0, in `GENERAL` layout, at its own slot.
/// Level views take slots above the texture-index range.
pub(super) const STORAGE_IMAGE_BINDING: u32 = 4;

/// SSBO tables sharing the storage-buffer budget: `f32`/`u32`/`i32`, plus `u64` when
/// `ATOMIC_U64` is on. Append-only: new tables take new binding numbers, no renumbering.
pub(super) fn typed_table_count(atomic_u64: bool) -> u32 {
    3 + u32::from(atomic_u64)
}

pub(super) struct BindlessState {
    pub(super) layout: vk::DescriptorSetLayout,
    pub(super) pool: vk::DescriptorPool,
    pub(super) set: vk::DescriptorSet,
    pub(super) buffer_capacity: u32,
    pub(super) texture_capacity: u32,
    /// Storage-image table slots; 0 if compute cannot store to images.
    pub(super) storage_capacity: u32,
    /// Slots past `storage_capacity` for level views; 0 if there is no storage table.
    pub(super) level_view_capacity: u32,
    /// Whether the `u64` SSBO table at `SSBO_BINDING_U64` exists in the layout.
    pub(super) u64_table: bool,
    pub(super) level_slots: Arc<Mutex<LevelSlots>>,
    pub(super) bound_textures: Mutex<Vec<bool>>,
}

/// Free list for the level-view slots above the texture-index range.
pub(super) struct LevelSlots {
    base: u32,
    pub(super) free: Vec<u32>,
    /// Texture slot index that owns each level slot, `None` when free.
    owners: Vec<Option<u32>>,
}

impl LevelSlots {
    fn new(base: u32, count: u32) -> Self {
        Self {
            base,
            free: (base..base + count).rev().collect(),
            owners: vec![None; count as usize],
        }
    }

    pub(super) fn alloc(&mut self, owner: u32) -> Option<u32> {
        let slot = self.free.pop()?;
        self.owners[(slot - self.base) as usize] = Some(owner);
        Some(slot)
    }

    pub(super) fn release(&mut self, slot: u32) {
        let Some(index) = slot.checked_sub(self.base) else {
            return;
        };
        if let Some(owner) = self.owners.get_mut(index as usize) {
            *owner = None;
            self.free.push(slot);
        }
    }

    pub(super) fn owner(&self, slot: u32) -> Option<u32> {
        self.owners
            .get(slot.checked_sub(self.base)? as usize)
            .copied()
            .flatten()
    }
}

// SAFETY: handles are u64 values, lifetimes controlled through `VulkanDevice`.
unsafe impl Send for BindlessState {}
unsafe impl Sync for BindlessState {}

pub(super) fn bindless_capacities(limits: DeviceLimits, tables: u32) -> Result<(u32, u32, u32)> {
    let total = limits.max_update_after_bind_descriptors;
    let buffer_capacity = MAX_BINDLESS_BUFFERS
        .min(limits.max_storage_buffers / tables)
        .min(total.saturating_sub(1) / tables);
    let texture_capacity = MAX_BINDLESS_TEXTURES
        .min(limits.max_sampled_textures)
        .min(total.saturating_sub(buffer_capacity * tables));
    if buffer_capacity == 0 || texture_capacity == 0 {
        return Err(GpuError::Unsupported(format!(
            "bindless descriptor limits are too small: storage={}, textures={}, total={total}",
            limits.max_storage_buffers, limits.max_sampled_textures
        )));
    }
    let storage_capacity = MAX_BINDLESS_TEXTURES
        .min(limits.max_storage_textures)
        .min(total - buffer_capacity * tables - texture_capacity);
    Ok((buffer_capacity, texture_capacity, storage_capacity))
}

/// Level-view slots after the texture-index range, within the same storage-image budget.
pub(super) fn level_view_capacity(limits: DeviceLimits, used: u32, storage_capacity: u32) -> u32 {
    if storage_capacity == 0 {
        return 0;
    }
    MAX_LEVEL_VIEW_SLOTS
        .min(limits.max_storage_textures - storage_capacity)
        .min(limits.max_update_after_bind_descriptors - used - storage_capacity)
}

pub(super) fn create_bindless_layout(
    dev: &ash::Device,
    buffer_capacity: u32,
    texture_capacity: u32,
    storage_capacity: u32,
    lv_cap: u32,
    u64_table: bool,
) -> Result<vk::DescriptorSetLayout> {
    let storage_table = storage_capacity + lv_cap;
    let mut bindings = vec![
        vk::DescriptorSetLayoutBinding {
            binding: SSBO_BINDING_F32,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: buffer_capacity,
            stage_flags: vk::ShaderStageFlags::ALL,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: SSBO_BINDING_TEXTURES,
            descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: texture_capacity,
            stage_flags: vk::ShaderStageFlags::ALL,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: SSBO_BINDING_U32,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: buffer_capacity,
            stage_flags: vk::ShaderStageFlags::ALL,
            ..Default::default()
        },
        vk::DescriptorSetLayoutBinding {
            binding: SSBO_BINDING_I32,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: buffer_capacity,
            stage_flags: vk::ShaderStageFlags::ALL,
            ..Default::default()
        },
    ];
    if u64_table {
        bindings.push(vk::DescriptorSetLayoutBinding {
            binding: SSBO_BINDING_U64,
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: buffer_capacity,
            stage_flags: vk::ShaderStageFlags::ALL,
            ..Default::default()
        });
    }
    if storage_capacity != 0 {
        bindings.push(vk::DescriptorSetLayoutBinding {
            binding: STORAGE_IMAGE_BINDING,
            descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: storage_table,
            stage_flags: vk::ShaderStageFlags::ALL,
            ..Default::default()
        });
    }
    let binding_flags = vec![
        vk::DescriptorBindingFlags::PARTIALLY_BOUND
            | vk::DescriptorBindingFlags::UPDATE_AFTER_BIND;
        bindings.len()
    ];
    let mut flags_info = vk::DescriptorSetLayoutBindingFlagsCreateInfo {
        binding_count: binding_flags.len() as u32,
        p_binding_flags: binding_flags.as_ptr(),
        ..Default::default()
    };
    unsafe {
        dev.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo {
                flags: vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL,
                binding_count: bindings.len() as u32,
                p_bindings: bindings.as_ptr(),
                p_next: &mut flags_info as *mut _ as *mut c_void,
                ..Default::default()
            },
            None,
        )
        .map_err(|e| GpuError::Backend(format!("bindless layout: {e}")))
    }
}

pub(super) fn create_bindless(
    dev: &ash::Device,
    limits: DeviceLimits,
    atomic_u64: bool,
) -> Result<BindlessState> {
    let tables = typed_table_count(atomic_u64);
    let (mut buf_cap, mut tex_cap, mut stor_cap) = bindless_capacities(limits, tables)?;

    // Some drivers (e.g. Qualcomm Adreno X1-45) report enormous descriptor limits but return
    // VK_ERROR_OUT_OF_HOST_MEMORY when vkCreatePipelineLayout references a layout that actually
    // uses them.  Probe with a throw-away pipeline layout and halve capacities on each failure.
    let layout = loop {
        let lv_cap = level_view_capacity(limits, buf_cap * tables + tex_cap, stor_cap);
        let layout = create_bindless_layout(dev, buf_cap, tex_cap, stor_cap, lv_cap, atomic_u64)?;

        let push_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::ALL,
            offset: 0,
            size: 256,
        };
        let probe = unsafe {
            dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo {
                    set_layout_count: 1,
                    p_set_layouts: &layout,
                    push_constant_range_count: 1,
                    p_push_constant_ranges: &push_range,
                    ..Default::default()
                },
                None,
            )
        };

        match probe {
            Ok(test_layout) => {
                unsafe { dev.destroy_pipeline_layout(test_layout, None) };
                break layout;
            }
            Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY) => {
                unsafe { dev.destroy_descriptor_set_layout(layout, None) };
                let next_buf = buf_cap / 2;
                let next_tex = tex_cap / 2;
                if next_buf < MIN_BINDLESS_BUFFERS || next_tex < MIN_BINDLESS_TEXTURES {
                    return Err(GpuError::Unsupported(format!(
                        "vkCreatePipelineLayout OOM even with minimal bindless sizes \
                         ({buf_cap} buffers, {tex_cap} textures)"
                    )));
                }
                log::warn!(
                    "bindless probe: vkCreatePipelineLayout OOM at {buf_cap} buffers / \
                     {tex_cap} textures; retrying at {next_buf} / {next_tex}"
                );
                buf_cap = next_buf;
                tex_cap = next_tex;
                stor_cap /= 2;
            }
            Err(e) => {
                unsafe { dev.destroy_descriptor_set_layout(layout, None) };
                return Err(GpuError::Backend(format!(
                    "vkCreatePipelineLayout probe: {e}"
                )));
            }
        }
    };

    let lv_cap = level_view_capacity(limits, buf_cap * tables + tex_cap, stor_cap);
    let storage_table = stor_cap + lv_cap;

    let mut pool_sizes = vec![
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: buf_cap * tables,
        },
        vk::DescriptorPoolSize {
            ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
            descriptor_count: tex_cap,
        },
    ];
    if stor_cap != 0 {
        pool_sizes.push(vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_IMAGE,
            descriptor_count: storage_table,
        });
    }
    let pool = unsafe {
        dev.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo {
                flags: vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND,
                max_sets: 1,
                pool_size_count: pool_sizes.len() as u32,
                p_pool_sizes: pool_sizes.as_ptr(),
                ..Default::default()
            },
            None,
        )
        .map_err(|e| {
            dev.destroy_descriptor_set_layout(layout, None);
            GpuError::Backend(format!("bindless pool: {e}"))
        })?
    };

    let set = unsafe {
        dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo {
            descriptor_pool: pool,
            descriptor_set_count: 1,
            p_set_layouts: &layout,
            ..Default::default()
        })
        .map_err(|e| {
            dev.destroy_descriptor_pool(pool, None);
            dev.destroy_descriptor_set_layout(layout, None);
            GpuError::Backend(format!("bindless set alloc: {e}"))
        })?[0]
    };

    Ok(BindlessState {
        layout,
        pool,
        set,
        buffer_capacity: buf_cap,
        texture_capacity: tex_cap,
        storage_capacity: stor_cap,
        level_view_capacity: lv_cap,
        u64_table: atomic_u64,
        level_slots: Arc::new(Mutex::new(LevelSlots::new(stor_cap, lv_cap))),
        bound_textures: Mutex::new(vec![false; tex_cap as usize]),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bindless_capacities_respect_each_device_limit() {
        let limits = DeviceLimits {
            max_storage_buffers: 16,
            max_sampled_textures: 8,
            max_update_after_bind_descriptors: 12,
            ..Default::default()
        };
        // Without ATOMIC_U64: three typed tables, as before u64.
        assert_eq!(bindless_capacities(limits, 3).unwrap(), (3, 3, 0));
        let roomy = DeviceLimits {
            max_storage_textures: 64,
            max_update_after_bind_descriptors: 1000,
            ..limits
        };
        assert_eq!(bindless_capacities(roomy, 3).unwrap(), (5, 8, 64));
        // With ATOMIC_U64: four typed tables share the same storage-buffer budget.
        assert_eq!(bindless_capacities(limits, 4).unwrap(), (2, 4, 0));
        assert_eq!(bindless_capacities(roomy, 4).unwrap(), (4, 8, 64));
        assert!(
            bindless_capacities(
                DeviceLimits {
                    max_storage_buffers: 1,
                    max_sampled_textures: 1,
                    max_update_after_bind_descriptors: 1,
                    ..Default::default()
                },
                3
            )
            .is_err()
        );
    }
}
