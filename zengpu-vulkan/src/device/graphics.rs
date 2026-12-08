use super::*;

impl VulkanDevice {
    /// Graphics pipeline for `VK_KHR_dynamic_rendering`: no `vk::RenderPass` or `vk::Framebuffer`.
    pub(crate) fn create_graphics_pipeline_impl(
        &self,
        desc: GraphicsPipelineDesc<'_>,
    ) -> Result<PipelineHandle> {
        if desc.raster.polygon != PolygonMode::Fill && !self.inner.fill_mode_non_solid {
            return Err(GpuError::PipelineCreation(
                "PolygonMode::Line/Point requires fillModeNonSolid, which this device does not support".to_string(),
            ));
        }
        log::debug!("[zengpu-vulkan] create_graphics_pipeline: resolve shaders");
        let ((vert_module, vert_push), (frag_module, frag_push)) = {
            let shaders = self.shaders.lock().unwrap();
            let vert = shaders
                .get(desc.vertex_shader)
                .map(|s| (s.0, s.2))
                .ok_or_else(|| {
                    GpuError::PipelineCreation("stale vertex shader handle".to_string())
                })?;
            let frag = shaders
                .get(desc.fragment_shader)
                .map(|s| (s.0, s.2))
                .ok_or_else(|| {
                    GpuError::PipelineCreation("stale fragment shader handle".to_string())
                })?;
            (vert, frag)
        };
        log::debug!("[zengpu-vulkan] create_graphics_pipeline: build stages");
        let entry = CString::new("main").unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::VERTEX,
                module: vert_module,
                p_name: entry.as_ptr(),
                ..Default::default()
            },
            vk::PipelineShaderStageCreateInfo {
                stage: vk::ShaderStageFlags::FRAGMENT,
                module: frag_module,
                p_name: entry.as_ptr(),
                ..Default::default()
            },
        ];

        let bindings: Vec<vk::VertexInputBindingDescription> = desc
            .vertex_layouts
            .iter()
            .enumerate()
            .map(|(i, layout)| vk::VertexInputBindingDescription {
                binding: i as u32,
                stride: layout.stride,
                input_rate: step_mode_to_vk(layout.step_mode),
            })
            .collect();
        let attributes: Vec<vk::VertexInputAttributeDescription> = desc
            .vertex_layouts
            .iter()
            .enumerate()
            .flat_map(|(i, layout)| {
                layout
                    .attributes
                    .iter()
                    .map(move |a| vk::VertexInputAttributeDescription {
                        location: a.location,
                        binding: i as u32,
                        format: vertex_format_to_vk(a.format),
                        offset: a.offset,
                    })
            })
            .collect();
        let vertex_input = vk::PipelineVertexInputStateCreateInfo {
            vertex_binding_description_count: bindings.len() as u32,
            p_vertex_binding_descriptions: bindings.as_ptr(),
            vertex_attribute_description_count: attributes.len() as u32,
            p_vertex_attribute_descriptions: attributes.as_ptr(),
            ..Default::default()
        };

        let input_assembly = vk::PipelineInputAssemblyStateCreateInfo {
            topology: topology_to_vk(desc.topology),
            ..Default::default()
        };

        let viewport_state = vk::PipelineViewportStateCreateInfo {
            viewport_count: 1,
            scissor_count: 1,
            ..Default::default()
        };

        let rasterization = vk::PipelineRasterizationStateCreateInfo {
            polygon_mode: polygon_mode_to_vk(desc.raster.polygon),
            cull_mode: cull_mode_to_vk(desc.raster.cull),
            front_face: front_face_to_vk(desc.raster.front_face),
            line_width: 1.0,
            ..Default::default()
        };

        let multisample = vk::PipelineMultisampleStateCreateInfo {
            rasterization_samples: sample_count_to_vk(desc.samples),
            ..Default::default()
        };

        let stencil_face_to_vk =
            |face: zengpu_hal::StencilFaceState, read_mask, write_mask| vk::StencilOpState {
                fail_op: stencil_op_to_vk(face.fail_op),
                pass_op: stencil_op_to_vk(face.pass_op),
                depth_fail_op: stencil_op_to_vk(face.depth_fail_op),
                compare_op: compare_fn_to_vk(face.compare),
                compare_mask: read_mask,
                write_mask,
                reference: 0,
            };
        let (stencil_test_enable, front, back) = match desc.stencil {
            Some(stencil) => (
                vk::TRUE,
                stencil_face_to_vk(stencil.front, stencil.read_mask, stencil.write_mask),
                stencil_face_to_vk(stencil.back, stencil.read_mask, stencil.write_mask),
            ),
            None => (vk::FALSE, Default::default(), Default::default()),
        };
        let depth_stencil = vk::PipelineDepthStencilStateCreateInfo {
            depth_test_enable: if desc.depth.test { vk::TRUE } else { vk::FALSE },
            depth_write_enable: if desc.depth.write {
                vk::TRUE
            } else {
                vk::FALSE
            },
            depth_compare_op: compare_fn_to_vk(desc.depth.compare),
            stencil_test_enable,
            front,
            back,
            ..Default::default()
        };

        let color_formats: Vec<vk::Format> = desc
            .color_targets
            .iter()
            .map(|target| self.inner.vk_format(target.format))
            .collect();
        let blend_attachments: Vec<vk::PipelineColorBlendAttachmentState> = desc
            .color_targets
            .iter()
            .map(|target| match target.blend {
                Some(blend) => {
                    let (src_color, dst_color, color_op) = blend_component_to_vk(blend.color);
                    let (src_alpha, dst_alpha, alpha_op) = blend_component_to_vk(blend.alpha);
                    vk::PipelineColorBlendAttachmentState {
                        blend_enable: vk::TRUE,
                        src_color_blend_factor: src_color,
                        dst_color_blend_factor: dst_color,
                        color_blend_op: color_op,
                        src_alpha_blend_factor: src_alpha,
                        dst_alpha_blend_factor: dst_alpha,
                        alpha_blend_op: alpha_op,
                        color_write_mask: vk::ColorComponentFlags::RGBA,
                    }
                }
                None => vk::PipelineColorBlendAttachmentState {
                    blend_enable: vk::FALSE,
                    color_write_mask: vk::ColorComponentFlags::RGBA,
                    ..Default::default()
                },
            })
            .collect();
        let color_blend = vk::PipelineColorBlendStateCreateInfo {
            attachment_count: blend_attachments.len() as u32,
            p_attachments: blend_attachments.as_ptr(),
            ..Default::default()
        };

        let dynamic_states = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state = vk::PipelineDynamicStateCreateInfo {
            dynamic_state_count: dynamic_states.len() as u32,
            p_dynamic_states: dynamic_states.as_ptr(),
            ..Default::default()
        };

        let depth_format = desc
            .depth_format
            .map(|format| self.inner.vk_format(format))
            .unwrap_or(vk::Format::UNDEFINED);
        let rendering_info = vk::PipelineRenderingCreateInfo {
            color_attachment_count: color_formats.len() as u32,
            p_color_attachment_formats: color_formats.as_ptr(),
            depth_attachment_format: depth_format,
            ..Default::default()
        };

        log::debug!("[zengpu-vulkan] create_graphics_pipeline: create_pipeline_layout");
        let push_bytes = graphics_push_range(
            vert_push.max(frag_push),
            self.inner.limits.max_push_constant_size,
        )?;
        let pc_range = vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: push_bytes,
        };
        let layout = unsafe {
            self.inner
                .device
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo {
                        set_layout_count: 1,
                        p_set_layouts: &self.bindless.layout,
                        push_constant_range_count: 1,
                        p_push_constant_ranges: &pc_range,
                        ..Default::default()
                    },
                    None,
                )
                .map_err(|e| GpuError::PipelineCreation(format!("vkCreatePipelineLayout: {e}")))?
        };

        let create_info = vk::GraphicsPipelineCreateInfo {
            p_next: &rendering_info as *const _ as *const c_void,
            stage_count: stages.len() as u32,
            p_stages: stages.as_ptr(),
            p_vertex_input_state: &vertex_input,
            p_input_assembly_state: &input_assembly,
            p_viewport_state: &viewport_state,
            p_rasterization_state: &rasterization,
            p_multisample_state: &multisample,
            p_depth_stencil_state: &depth_stencil,
            p_color_blend_state: &color_blend,
            p_dynamic_state: &dynamic_state,
            layout,
            ..Default::default()
        };

        log::debug!("[zengpu-vulkan] create_graphics_pipeline: vkCreateGraphicsPipelines");
        let result = unsafe {
            self.inner
                .device
                .create_graphics_pipelines(self.pipeline_cache, &[create_info], None)
        };
        log::debug!("[zengpu-vulkan] create_graphics_pipeline: vkCreateGraphicsPipelines returned");
        match result {
            Ok(pipelines) => Ok(self
                .pipelines
                .lock()
                .unwrap()
                .insert(VulkanPipeline::Graphics {
                    layout,
                    pipeline: pipelines[0],
                    push_bytes,
                })),
            Err((_, e)) => {
                unsafe {
                    self.inner.device.destroy_pipeline_layout(layout, None);
                }
                Err(GpuError::PipelineCreation(format!(
                    "vkCreateGraphicsPipelines: {e}"
                )))
            }
        }
    }

    /// Depth buffer of `width`×`height`. Same name on every backend (see `zengpu::native`).
    pub fn create_depth_target(&self, width: u32, height: u32) -> Result<DepthTarget> {
        DepthTarget::new(&self.context(), width, height)
    }

    /// Register `depth` as a render target. After a resize, register the recreated target and
    /// `unregister_render_target` the stale handle.
    pub fn register_depth_target(&self, depth: &DepthTarget) -> TargetHandle {
        let (width, height) = depth.extent();
        self.render_targets
            .lock()
            .unwrap()
            .insert(VulkanRenderTarget {
                image: depth.image(),
                view: depth.view(),
                format: DEPTH_FORMAT,
                extent: vk::Extent2D { width, height },
                layout: vk::ImageLayout::UNDEFINED,
                resting: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                texture: None,
            })
    }

    /// Register a depth `texture` as a depth target that shaders sample after each pass draws
    /// it. It needs a depth format and `RENDER_TARGET | SAMPLED`. `None` for a stale handle or a
    /// texture that is not that. Unregister when the texture is destroyed.
    pub fn register_depth_texture(&self, texture: TextureHandle) -> Option<TargetHandle> {
        let textures = self.textures.lock().unwrap();
        let tex = textures.get(texture)?;
        let sampled = tex.resting == vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        if tex.format != DEPTH_FORMAT || !sampled {
            return None;
        }
        Some(
            self.render_targets
                .lock()
                .unwrap()
                .insert(VulkanRenderTarget {
                    image: tex.image,
                    view: tex.view,
                    format: tex.format,
                    extent: tex.extent,
                    layout: vk::ImageLayout::UNDEFINED,
                    resting: tex.resting,
                    texture: Some(texture),
                }),
        )
    }

    /// Register `texture` as a render target. It needs `TextureUsage::RENDER_TARGET`. `None` for a
    /// stale handle. Unregister when the texture is destroyed.
    pub fn register_color_target(&self, texture: TextureHandle) -> Option<TargetHandle> {
        let textures = self.textures.lock().unwrap();
        let tex = textures.get(texture)?;
        Some(
            self.render_targets
                .lock()
                .unwrap()
                .insert(VulkanRenderTarget {
                    image: tex.image,
                    view: tex.view,
                    format: tex.format,
                    extent: tex.extent,
                    layout: vk::ImageLayout::UNDEFINED,
                    resting: tex.resting,
                    texture: Some(texture),
                }),
        )
    }

    pub fn unregister_render_target(&self, handle: TargetHandle) {
        self.render_targets.lock().unwrap().remove(handle);
    }
}

impl GraphicsDevice for VulkanDevice {
    type Surface = VulkanSurface;
    type CommandList = VulkanCommandList;

    fn create_surface(
        &self,
        window: &WindowHandles,
        config: SurfaceConfig,
    ) -> Result<Self::Surface> {
        VulkanSurface::new(self, window, config)
    }

    fn create_graphics_pipeline(&self, desc: GraphicsPipelineDesc<'_>) -> Result<PipelineHandle> {
        self.create_graphics_pipeline_impl(desc)
    }

    fn create_command_list(&self) -> Result<Self::CommandList> {
        self.create_command_list_impl()
    }

    fn create_query_pool(&self, count: u32) -> Result<QueryPoolHandle> {
        if count == 0 {
            return Err(GpuError::Backend(
                "timestamp query pool count must be non-zero".to_string(),
            ));
        }
        let pool = unsafe {
            self.inner.device.create_query_pool(
                &vk::QueryPoolCreateInfo {
                    query_type: vk::QueryType::TIMESTAMP,
                    query_count: count,
                    ..Default::default()
                },
                None,
            )
        }
        .map_err(|e| GpuError::Backend(format!("vkCreateQueryPool: {e}")))?;
        if let Err(e) = self.one_shot_submit(|device, cmd| {
            unsafe { device.cmd_reset_query_pool(cmd, pool, 0, count) };
            Ok(())
        }) {
            unsafe { self.inner.device.destroy_query_pool(pool, None) };
            return Err(e);
        }
        Ok(self
            .query_pools
            .lock()
            .unwrap()
            .insert(VulkanQueryPool { pool, count }))
    }

    fn destroy_query_pool(&self, pool: QueryPoolHandle) {
        self.collect_garbage();
        let mut query_pools = self.query_pools.lock().unwrap();
        let Some(query_pool) = query_pools.remove(pool) else {
            return;
        };
        let mut lifetime = self.lifetime.lock().unwrap();
        let key = ListRef::QueryPool(pool.index());
        if lifetime.is_open(key) {
            lifetime.park(key, DeferredVulkanResource::QueryPool(query_pool.pool));
        } else if self.inner.serials.idle() {
            unsafe { self.inner.device.destroy_query_pool(query_pool.pool, None) };
        } else {
            lifetime.deferred.push((
                self.inner.serials.submitted(),
                DeferredVulkanResource::QueryPool(query_pool.pool),
            ));
        }
    }

    fn read_timestamps(&self, pool: QueryPoolHandle) -> Result<Option<Vec<u64>>> {
        let query_pools = self.query_pools.lock().unwrap();
        let query_pool = query_pools
            .get(pool)
            .ok_or_else(|| GpuError::Backend("stale query pool handle".to_string()))?;
        let mut timestamps = vec![0; query_pool.count as usize];
        let read = unsafe {
            self.inner.device.get_query_pool_results(
                query_pool.pool,
                0,
                &mut timestamps,
                vk::QueryResultFlags::TYPE_64,
            )
        };
        match read {
            Ok(()) => Ok(Some(timestamps)),
            Err(vk::Result::NOT_READY) => Ok(None),
            Err(e) => Err(GpuError::Backend(format!("vkGetQueryPoolResults: {e}"))),
        }
    }

    fn supports_dual_source_blending(&self) -> bool {
        self.inner.dual_src_blend
    }

    fn supports_non_solid_fill(&self) -> bool {
        self.inner.fill_mode_non_solid
    }

    fn compute_in_command_lists(&self) -> bool {
        true
    }
}

/// Push bytes a graphics pipeline's range covers: the 256-byte ABI, held to the device.
const GRAPHICS_PUSH_BYTES: u32 = 256;

/// Range size for a push block of `needed` bytes on a device allowing `limit`.
fn graphics_push_range(needed: u32, limit: u32) -> Result<u32> {
    let size = GRAPHICS_PUSH_BYTES.min(limit);
    if needed > size {
        return Err(GpuError::PipelineCreation(format!(
            "push block needs {needed} bytes; this device allows {limit}"
        )));
    }
    Ok(size)
}

/// Bytes the push-constant block of a SPIR-V module spans, up to the end of its last member.
pub(crate) fn push_block_bytes(words: &[u32]) -> u32 {
    use std::collections::HashMap;
    enum Ty {
        Scalar(u32),
        Vector(u32, u32),
        Matrix(u32, u32),
        Struct(Vec<u32>),
        Pointer(u32),
    }
    let (mut types, mut offsets) = (HashMap::new(), HashMap::new());
    let mut push_ptr = None;
    let mut at = 5;
    while at < words.len() {
        let count = ((words[at] >> 16) as usize).max(1);
        let Some(w) = words.get(at..at + count) else {
            break;
        };
        match w[0] & 0xffff {
            // OpTypeInt, OpTypeFloat: width in bits
            21 | 22 => {
                types.insert(w[1], Ty::Scalar(w[2] / 8));
            }
            23 => {
                types.insert(w[1], Ty::Vector(w[2], w[3]));
            }
            24 => {
                types.insert(w[1], Ty::Matrix(w[2], w[3]));
            }
            30 => {
                types.insert(w[1], Ty::Struct(w[2..].to_vec()));
            }
            32 => {
                types.insert(w[1], Ty::Pointer(w[3]));
            }
            // OpVariable in PushConstant storage
            59 if w[3] == 9 => push_ptr = Some(w[1]),
            // OpMemberDecorate Offset
            72 if w[3] == 35 => {
                offsets.insert((w[1], w[2]), w[4]);
            }
            _ => {}
        }
        at += count;
    }
    fn size(types: &HashMap<u32, Ty>, id: u32) -> u32 {
        match types.get(&id) {
            Some(Ty::Scalar(bytes)) => *bytes,
            Some(Ty::Vector(comp, n)) => size(types, *comp) * n,
            Some(Ty::Matrix(col, n)) => size(types, *col) * n,
            _ => 0,
        }
    }
    let Some(Ty::Pointer(strct)) = push_ptr.and_then(|p| types.get(&p)) else {
        return 0;
    };
    let Some(Ty::Struct(members)) = types.get(strct) else {
        return 0;
    };
    members
        .iter()
        .enumerate()
        .map(|(i, &m)| offsets.get(&(*strct, i as u32)).copied().unwrap_or(0) + size(&types, m))
        .max()
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use zengpu_shader::{ZslShader, zsl};

    #[test]
    fn push_range_is_held_to_the_device_limit() {
        assert_eq!(graphics_push_range(64, 256).unwrap(), 256);
        assert_eq!(graphics_push_range(64, 128).unwrap(), 128);
        assert_eq!(graphics_push_range(128, 128).unwrap(), 128);
        let err = graphics_push_range(200, 128).unwrap_err();
        assert!(err.to_string().contains("needs 200 bytes"), "{err}");
        assert!(err.to_string().contains("allows 128"), "{err}");
    }

    #[test]
    fn push_block_spans_its_last_member() {
        const SCALE_AND_TINT: ZslShader = zsl!(
            push P { scale: f32, tint: f32x4 }
            vertex vs(p: P) -> f32x4 {
                f32x4(p.scale, p.tint.x, p.tint.y, p.tint.z)
            }
        );
        let words = SCALE_AND_TINT.spirv_words().unwrap();
        assert_eq!(push_block_bytes(words), 32);
        const NO_PUSH: ZslShader = zsl!(
            vertex vs(@location(0) c: f32x4) -> f32x4 {
                c
            }
        );
        assert_eq!(push_block_bytes(NO_PUSH.spirv_words().unwrap()), 0);
    }
}
