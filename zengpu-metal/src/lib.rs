//! ZenGPU Apple Metal backend: graphics and compute on macOS and iOS.
//!
//! Shaders come from ZSL (`zsl!(..).msl`). Bindings follow ZSL's MSL: push constants at
//! `[[buffer(16)]]`, the bindless texture table at `[[buffer(17)]]` for graphics; buffers then push
//! constants for compute. Vertex shaders flip clip-space y, so a ZSL shader draws as on Vulkan.
//!
//! Other platforms build, find no adapters, and every call fails.

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod mac;
#[cfg(any(target_os = "macos", target_os = "ios", test))]
mod transfer;
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub use mac::{
    DepthTarget, MetalAdapter, MetalCommandList, MetalDevice, MetalFrame, MetalInstance,
    MetalSurface, OffscreenTarget,
};

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
mod unsupported;
#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub use unsupported::{MetalDevice, MetalInstance};

#[cfg(all(test, target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    use std::mem::size_of_val;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    use std::slice::from_raw_parts;
    use zengpu_hal::GpuInstance;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    use zengpu_hal::{
        AdapterRequest, BufferDesc, BufferHandle, DeviceRequest, GpuDevice, Scalar, ShaderDesc,
    };

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn open_metal() -> Option<Box<dyn GpuDevice>> {
        let inst = MetalInstance::new();
        let adapter = inst.request_adapter(AdapterRequest::default())?;
        adapter.open(DeviceRequest::default()).ok()
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn make_f32(device: &dyn GpuDevice, data: &[f32], readback: bool) -> BufferHandle {
        use zengpu_hal::{BufferUsage, MemoryUsage};
        let usage = if readback {
            BufferUsage::STORAGE | BufferUsage::READBACK
        } else {
            BufferUsage::STORAGE
        };
        let buf = device
            .create_buffer(BufferDesc {
                size: (data.len() * 4) as u64,
                usage,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        device.write_buffer(buf, 0, bytemuck_cast(data)).unwrap();
        buf
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn read_f32(device: &dyn GpuDevice, buf: BufferHandle, n: usize) -> Vec<f32> {
        let bytes = device.read_buffer(buf, 0, (n * 4) as u64).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Bindings for saxpy: two buffers and a push struct with `n` and `alpha`.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn metal_saxpy() {
        use zengpu_hal::{Bindings, ComputePipelineDesc};
        use zengpu_shader::{ZslShader, zsl};

        const SAXPY: ZslShader = zsl!(
            push P { n: u32, alpha: f32 }
            @workgroup_size(64)
            kernel saxpy(x: device buffer<f32>, y: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.n { y[i] = y[i] + p.alpha * x[i] }
            }
        );
        let Some(dev) = open_metal() else { return };
        let n = 10usize;
        let x: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let y: Vec<f32> = (0..n).map(|i| (i * 10) as f32).collect();
        let bx = make_f32(&*dev, &x, false);
        let by = make_f32(&*dev, &y, true);
        let sh = dev
            .create_shader(ShaderDesc::msl(SAXPY.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [64, 1, 1],
            })
            .unwrap();
        let groups = n.div_ceil(64) as u32;
        dev.dispatch(
            p,
            Bindings {
                buffers: &[bx.index(), by.index()],
                textures: &[],
                images: &[],
                scalars: &[Scalar::U32(n as u32), Scalar::F32(2.0)],
            },
            [groups, 1, 1],
        )
        .unwrap();
        let out = read_f32(&*dev, by, n);
        let expect: Vec<f32> = (0..n).map(|i| (i * 10) as f32 + 2.0 * i as f32).collect();
        assert_eq!(out, expect);
    }

    /// Precise math keeps what fast math may drop: a NaN seen as one, the sign of a zero sum, the
    /// order of additions, and a correctly rounded division, as the CPU gives them.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn precise_math_keeps_nan_signed_zeros_and_division() {
        use std::hint::black_box;
        use zengpu_hal::{Bindings, ComputePipelineDesc, MathMode};
        use zengpu_shader::{ZslShader, zsl};

        const EDGES: ZslShader = zsl!(
            @workgroup_size(1)
            kernel edges(x: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
                out[0] = 0.0
                if isnan(x[0]) { out[0] = 1.0 }
                out[1] = x[1] + x[2]
                out[2] = x[3] / x[4]
                out[3] = (x[5] + x[6]) - x[5]
                out[4] = x[7] / x[8]
            }
        );
        let Some(dev) = open_metal() else { return };
        let run = |math: MathMode| {
            let x = make_f32(
                &*dev,
                &[f32::NAN, -0.0, -0.0, 1.0, 3.0, 1e8, 1.0, 1e38, 3e38],
                false,
            );
            let out = make_f32(&*dev, &[9.0; 5], true);
            let (shader, entry) = EDGES.create_with_math(&*dev, math).unwrap();
            let pipeline = dev
                .create_compute_pipeline(ComputePipelineDesc {
                    shader,
                    entry,
                    block: [1, 1, 1],
                })
                .unwrap();
            dev.dispatch(
                pipeline,
                Bindings {
                    buffers: &[x.index(), out.index()],
                    ..Default::default()
                },
                [1, 1, 1],
            )
            .unwrap();
            read_f32(&*dev, out, 5)
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<u32>>()
        };
        let precise = run(MathMode::Precise);
        // the CPU's own IEEE results; fast math folds the fourth to 1 and flushes the fifth to 0
        let x = black_box([1.0f32, 3.0, 1e8, 1.0, 1e38, 3e38]);
        let want = [1.0, -0.0, x[0] / x[1], (x[2] + x[3]) - x[2], x[4] / x[5]];
        assert_eq!(
            precise,
            want.map(f32::to_bits).to_vec(),
            "nan, -0 + -0, 1 / 3, (1e8 + 1) - 1e8, 1e38 / 3e38"
        );
    }

    /// `atomic_max` of packed `(depth << 32) | id` keeps the deepest, then the highest id. Metal
    /// has 64-bit atomics from Apple8 on; before that the pipeline is refused, and nothing runs.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn u64_atomic_max_reads_back_the_packed_winner_or_is_refused() {
        use zengpu_hal::{Bindings, BufferUsage, ComputePipelineDesc, Features, MemoryUsage};
        use zengpu_shader::{ZslShader, zsl};

        const PACK: ZslShader = zsl!(
            @workgroup_size(64)
            kernel pack(best: device mut buffer<u64>, depth: device buffer<u32>, id: global_id) {
                let packed = (u64(depth[id.x]) << 32) | u64(id.x)
                atomic_max(best, 0, packed)
            }
        );
        let Some(dev) = open_metal() else { return };
        let has = dev.capabilities().features.contains(Features::ATOMIC_U64);
        let shader = dev.create_shader(ShaderDesc::msl(PACK.msl.unwrap()));
        let pipeline = shader.and_then(|shader| {
            dev.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "zsl_main",
                block: [64, 1, 1],
            })
        });
        println!(
            "ATOMIC_U64 {has}, pipeline {:?}",
            pipeline.as_ref().map(|_| ())
        );
        let Ok(pipeline) = pipeline else {
            assert!(
                !has,
                "the device says it has u64 atomics but the pipeline failed"
            );
            return;
        };
        let n: u32 = 256;
        let depth: Vec<u32> = (0..n).map(|i| (i * 73 + 11) % 251).collect();
        let depth_bytes: Vec<u8> = depth.iter().flat_map(|d| d.to_le_bytes()).collect();
        let best = dev
            .create_buffer(BufferDesc {
                size: 8,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        dev.write_buffer(best, 0, &[0; 8]).unwrap();
        let input = dev
            .create_buffer(BufferDesc {
                size: u64::from(n) * 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        dev.write_buffer(input, 0, &depth_bytes).unwrap();
        dev.dispatch(
            pipeline,
            Bindings {
                buffers: &[best.index(), input.index()],
                ..Default::default()
            },
            [n / 64, 1, 1],
        )
        .unwrap();
        let raw = dev.read_buffer(best, 0, 8).unwrap();
        let got = u64::from_le_bytes(raw.try_into().unwrap());
        let want = depth
            .iter()
            .zip(0u64..)
            .map(|(&d, i)| (u64::from(d) << 32) | i)
            .max()
            .unwrap();
        assert_eq!(got, want, "winner {got:x}, want {want:x}");
    }

    /// Timestamps around a compute dispatch: both read back, the second later, and the gap is a
    /// believable number of nanoseconds.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn compute_ops_time_their_work_with_timestamps() {
        use std::time::Duration;
        use zengpu_hal::{
            Bindings, BufferUsage, ComputeOp, ComputePipelineDesc, DispatchOp, GraphicsDevice,
            MemoryUsage,
        };
        use zengpu_shader::{ZslShader, zsl};

        const SPIN: ZslShader = zsl!(
            @workgroup_size(64)
            kernel spin(out: device mut buffer<f32>, id: global_id) {
                let x = f32(id.x)
                for i in 0..4096 {
                    x = x * 0.999 + 0.001
                }
                out[id.x] = x
            }
        );
        let Some(dev) = MetalInstance::new()
            .request_metal_adapter()
            .and_then(|adapter| adapter.open_metal(DeviceRequest::default()).ok())
        else {
            return;
        };
        let limits = dev.limits();
        assert!(
            limits.timestamp_supported,
            "the m1 samples timestamps at encoder edges"
        );
        assert!(limits.timestamp_period_ns > 0.0);
        const N: u32 = 1 << 14;
        let shader = dev
            .create_shader(ShaderDesc::msl(SPIN.msl.unwrap()))
            .unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "zsl_main",
                block: [64, 1, 1],
            })
            .unwrap();
        let out = dev
            .create_buffer(BufferDesc {
                size: u64::from(N) * 4,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        let pool = dev.create_query_pool(2).unwrap();
        assert_eq!(
            dev.read_timestamps(pool).unwrap(),
            None,
            "nothing written yet"
        );
        let buffers = [out.index()];
        let ops = [
            ComputeOp::Timestamp { pool, index: 0 },
            ComputeOp::Dispatch(DispatchOp {
                pipeline,
                bindings: Bindings {
                    buffers: &buffers,
                    ..Default::default()
                },
                grid: [N / 64, 1, 1],
            }),
            ComputeOp::Timestamp { pool, index: 1 },
        ];
        dev.submit_compute_ops(1, &ops)
            .unwrap()
            .wait(Duration::from_secs(10))
            .unwrap();
        let times = dev.read_timestamps(pool).unwrap().expect("both written");
        assert!(times[0] != 0 && times[1] > times[0], "{times:?}");
        let ns = (times[1] - times[0]) as f64 * f64::from(limits.timestamp_period_ns);
        println!("spin took {ns:.0} ns");
        assert!(ns > 0.0 && ns < 5e9, "{ns} ns");
    }

    /// A dispatch whose group counts an earlier dispatch wrote runs that many groups; arguments
    /// past the end, unaligned, or in a buffer without `INDIRECT` are refused.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn indirect_dispatch_runs_the_counts_the_gpu_wrote() {
        use std::time::Duration;
        use zengpu_hal::{
            Bindings, BufferCopyOp, BufferUsage, ComputeOp, ComputePipelineDesc, DispatchOp,
            IndirectDispatchOp, MemoryUsage,
        };
        use zengpu_shader::{ZslShader, zsl};

        const WRITE_ARGS: ZslShader = zsl!(
            @workgroup_size(64)
            kernel write_args(a: device mut buffer<u32>, id: global_id) {
                if id.x == 0 {
                    a[0] = 3
                    a[1] = 1
                    a[2] = 1
                }
            }
        );
        const COUNT: ZslShader = zsl!(
            @workgroup_size(64)
            kernel count(n: device mut buffer<u32>, id: global_id) {
                let before = atomic_add(n, 0, 1)
            }
        );
        let Some(dev) = open_metal() else { return };
        let pipeline = |zsl: &ZslShader| {
            let shader = dev
                .create_shader(ShaderDesc::msl(zsl.msl.unwrap()))
                .unwrap();
            dev.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "zsl_main",
                block: [64, 1, 1],
            })
            .unwrap()
        };
        let (write, count) = (pipeline(&WRITE_ARGS), pipeline(&COUNT));
        let buffer = |usage| {
            let b = dev
                .create_buffer(BufferDesc {
                    size: 16,
                    usage,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(b, 0, &[0; 16]).unwrap();
            b
        };
        let args = buffer(BufferUsage::STORAGE | BufferUsage::INDIRECT);
        let counter = buffer(BufferUsage::STORAGE | BufferUsage::TRANSFER_SRC);
        let readback = buffer(BufferUsage::TRANSFER_DST | BufferUsage::READBACK);
        dev.submit_compute_ops(
            7,
            &[
                ComputeOp::Dispatch(DispatchOp {
                    pipeline: write,
                    bindings: Bindings {
                        buffers: &[args.index()],
                        ..Default::default()
                    },
                    grid: [1, 1, 1],
                }),
                ComputeOp::DispatchIndirect(IndirectDispatchOp {
                    pipeline: count,
                    bindings: Bindings {
                        buffers: &[counter.index()],
                        ..Default::default()
                    },
                    args,
                    offset: 0,
                }),
                ComputeOp::CopyBuffer(BufferCopyOp {
                    src: counter,
                    src_offset: 0,
                    dst: readback,
                    dst_offset: 0,
                    len: 4,
                }),
            ],
        )
        .unwrap()
        .wait(Duration::from_secs(5))
        .unwrap();
        let counted = dev.read_buffer(readback, 0, 4).unwrap();
        assert_eq!(u32::from_le_bytes(counted.try_into().unwrap()), 3 * 64);
        let bound = [counter.index()];
        for (from, offset) in [(args, 8), (args, 2), (counter, 0)] {
            let op = ComputeOp::DispatchIndirect(IndirectDispatchOp {
                pipeline: count,
                bindings: Bindings {
                    buffers: &bound,
                    ..Default::default()
                },
                args: from,
                offset,
            });
            assert!(dev.submit_compute_ops(8, &[op]).is_err(), "{offset}");
        }
    }

    /// Metal has 31 buffer slots and the push block takes the one after the buffers: binding
    /// past that is an error, not an out-of-range `setBuffer`.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn too_many_bindings_is_an_error() {
        use zengpu_hal::{Bindings, ComputePipelineDesc};
        use zengpu_shader::{ZslShader, zsl};

        const FILL: ZslShader = zsl!(
            push P { v: f32 }
            @workgroup_size(1)
            kernel fill(y: device mut buffer<f32>, p: P) {
                y[0] = p.v
            }
        );
        let Some(dev) = open_metal() else { return };
        let y = make_f32(&*dev, &[0.0], true);
        let sh = dev
            .create_shader(ShaderDesc::msl(FILL.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [1, 1, 1],
            })
            .unwrap();
        let bind = |n: usize, scalars: &[Scalar]| {
            let slots = vec![y.index(); n];
            dev.dispatch(
                p,
                Bindings {
                    buffers: &slots,
                    textures: &[],
                    images: &[],
                    scalars,
                },
                [1, 1, 1],
            )
        };
        assert!(bind(1, &[Scalar::F32(1.0)]).is_ok());
        assert!(bind(30, &[Scalar::F32(1.0)]).is_ok());
        assert!(bind(31, &[]).is_ok());
        assert!(bind(31, &[Scalar::F32(1.0)]).is_err());
        assert!(bind(32, &[]).is_err());
        assert!(bind(1, &[Scalar::F32(0.0); 1025]).is_err());
        // An empty grid runs nothing.
        for grid in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
            let b = Bindings {
                buffers: &[y.index()],
                textures: &[],
                images: &[],
                scalars: &[Scalar::F32(5.0)],
            };
            dev.dispatch(p, b, grid).unwrap();
        }
        assert_eq!(read_f32(&*dev, y, 1), vec![1.0]);
    }

    /// Resources Metal cannot create are errors. Metal itself aborts the process on them.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn impossible_resources_are_errors() {
        use zengpu_hal::{
            BufferUsage, Format, GpuError, MemoryUsage, TexDim, TextureDesc, TextureUsage,
        };
        let Some(dev) = open_metal() else { return };
        let huge = dev.create_buffer(BufferDesc {
            size: 1 << 42,
            usage: BufferUsage::STORAGE,
            memory: MemoryUsage::GpuOnly,
        });
        assert!(matches!(huge, Err(GpuError::OutOfMemory(_))), "{huge:?}");

        let base = TextureDesc {
            width: 16,
            height: 16,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::SAMPLED,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        };
        let bad = [
            TextureDesc {
                width: 1 << 16,
                ..base
            },
            TextureDesc {
                mip_levels: 6,
                ..base
            },
            TextureDesc {
                dimension: TexDim::D3,
                depth: 4096,
                ..base
            },
            TextureDesc {
                array_layers: 4096,
                ..base
            },
            TextureDesc {
                samples: 3,
                usage: TextureUsage::RENDER_TARGET,
                ..base
            },
            TextureDesc {
                samples: 4,
                array_layers: 2,
                usage: TextureUsage::RENDER_TARGET,
                ..base
            },
            TextureDesc {
                dimension: TexDim::Cube,
                height: 8,
                array_layers: 6,
                ..base
            },
        ];
        for desc in bad {
            assert!(dev.create_texture(desc).is_err(), "{desc:?}");
        }
        let full_chain = dev.create_texture(TextureDesc {
            mip_levels: 5,
            ..base
        });
        assert!(full_chain.is_ok(), "{full_chain:?}");
        // The device still works.
        let buf = make_f32(&*dev, &[1.0, 2.0], true);
        assert_eq!(read_f32(&*dev, buf, 2), vec![1.0, 2.0]);
    }

    /// `round_even`, `fast_exp`, the integer forms of `abs`/`min`/`max`/`clamp`, i32 arithmetic
    /// with u32 literals, and integer shuffles match the host.
    /// Shift counts mask to the width, as on Vulkan, CUDA and HIP: MSL leaves a too wide count
    /// undefined.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn shift_counts_mask_to_the_width() {
        use zengpu_hal::{Bindings, BufferUsage, ComputePipelineDesc, MemoryUsage};
        use zengpu_shader::{ZslShader, zsl};

        const SHIFTS: ZslShader = zsl!(
            @workgroup_size(1)
            kernel shifts(src: device buffer<u32>, out: device mut buffer<u32>, id: global_id) {
                let x = src[0]
                let n = src[1]
                out[0] = x << 33
                out[1] = x >> 33
                out[2] = x << n
                out[3] = x >> n
            }
        );
        let Some(dev) = open_metal() else { return };
        let mk = |bytes: &[u8]| {
            let h = dev
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(h, 0, bytes).unwrap();
            h
        };
        let src = mk(&[8u32, 35]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>());
        let out = mk(&[0u8; 16]);
        let sh = dev
            .create_shader(ShaderDesc::msl(SHIFTS.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [1, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            p,
            Bindings {
                buffers: &[src.index(), out.index()],
                textures: &[],
                images: &[],
                scalars: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let got: Vec<u32> = dev
            .read_buffer(out, 0, 16)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        // 33 & 31 = 1, 35 & 31 = 3
        assert_eq!(got, [16, 4, 64, 1]);
    }

    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn integer_and_rounding_builtins_match_the_host() {
        use zengpu_hal::{Bindings, BufferUsage, ComputePipelineDesc, MemoryUsage};
        use zengpu_shader::{ZslShader, zsl};

        const OPS: ZslShader = zsl!(
            @workgroup_size(64)
            kernel ops(xs: device buffer<i32>, fs: device buffer<f32>, o: device mut buffer<u32>, id: global_id) {
                let i = id.x
                // Odd and above 2^24: an f32 round trip would change it.
                let lane3 = subgroup_shuffle(i * 2u + 16777217u, 3u)
                if i < 8 {
                    let x = xs[i]
                    let u = bitcast_u32(x)
                    let k = i * 11
                    o[k] = bitcast_u32(abs(x))
                    o[k + 1] = bitcast_u32(min(x, -3))
                    o[k + 2] = bitcast_u32(max(x, 2))
                    o[k + 3] = bitcast_u32(clamp(x, -5, 5))
                    o[k + 4] = min(u, 7u)
                    o[k + 5] = max(u, 7u)
                    o[k + 6] = bitcast_u32(round_even(fs[i]))
                    o[k + 7] = bitcast_u32(fast_exp(fs[i]))
                    o[k + 8] = select(x - 5 < 0, 1u, 0u)
                    o[k + 9] = bitcast_u32((x - 5) / 2)
                    o[k + 10] = lane3
                }
            }
        );
        let Some(dev) = open_metal() else { return };
        let xs: [i32; 8] = [0, 1, -1, 9, -9, i32::MAX, i32::MIN + 1, 4];
        let fs: [f32; 8] = [0.5, 1.5, 2.5, -0.5, -1.5, 3.4, 0.0, 1.0];
        let mk = |bytes: &[u8]| {
            let h = dev
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(h, 0, bytes).unwrap();
            h
        };
        let bx = mk(&xs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let bf = mk(&fs.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<_>>());
        let bo = mk(&[0u8; 8 * 11 * 4]);
        let sh = dev
            .create_shader(ShaderDesc::msl(OPS.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [64, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            p,
            Bindings {
                buffers: &[bx.index(), bf.index(), bo.index()],
                textures: &[],
                images: &[],
                scalars: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let out: Vec<u32> = dev
            .read_buffer(bo, 0, 8 * 11 * 4)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        for (i, (&x, &f)) in xs.iter().zip(&fs).enumerate() {
            let u = x as u32;
            let got = &out[i * 11..i * 11 + 11];
            assert_eq!(got[0] as i32, x.abs(), "abs({x})");
            assert_eq!(got[1] as i32, x.min(-3), "min({x})");
            assert_eq!(got[2] as i32, x.max(2), "max({x})");
            assert_eq!(got[3] as i32, x.clamp(-5, 5), "clamp({x})");
            assert_eq!(got[4], u.min(7), "min({u}u)");
            assert_eq!(got[5], u.max(7), "max({u}u)");
            assert_eq!(
                f32::from_bits(got[6]),
                f.round_ties_even(),
                "round_even({f})"
            );
            let e = f32::from_bits(got[7]);
            assert!((e - f.exp()).abs() <= 1e-3 * f.exp(), "fast_exp({f}) = {e}");
            // i32 with a bare literal stays signed. Overflow is undefined, so not checked.
            if let Some(d) = x.checked_sub(5) {
                assert_eq!(got[8], u32::from(d < 0), "{x} - 5 < 0");
                assert_eq!(got[9] as i32, d / 2, "({x} - 5) / 2");
            }
            assert_eq!(got[10], 16777223, "u32 shuffle");
        }
    }

    /// `frag_row`/`frag_col` name the element `frag_get` reads and `frag_set` writes, and the
    /// lanes cover all 256 elements once.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn fragment_elements_follow_their_mapping() {
        use zengpu_hal::{Bindings, BufferUsage, ComputePipelineDesc, MemoryUsage};
        use zengpu_shader::{ZslShader, zsl};

        const FRAG: ZslShader = zsl!(
            @workgroup_size(32)
            kernel frag_map(src: device buffer<f32>, out: device mut buffer<f32>, bad: device mut buffer<u32>) {
                let c: frag<f32, 16, 16, acc> = frag_load_acc(src, 0, 16)
                let miss = frag_len(c) - 8u
                for i in 0..8 {
                    let at = frag_row(c, i) * 16u + frag_col(c, i)
                    if frag_get(c, i) != f32(at) {
                        miss = miss + 1u
                    }
                    c = frag_set(c, i, f32(at) * 2.0)
                }
                bad[subgroup_local_id()] = miss
                frag_store(out, 0, 16, c)
            }
        );
        let Some(dev) = open_metal() else { return };
        if !dev.compute_caps().mma.iter().any(|m| m.m == 16) {
            return;
        }
        let src: Vec<f32> = (0..256).map(|i| i as f32).collect();
        let bs = make_f32(&*dev, &src, false);
        let bo = make_f32(&*dev, &[0.0; 256], true);
        let bb = dev
            .create_buffer(BufferDesc {
                size: 32 * 4,
                usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                memory: MemoryUsage::Upload,
            })
            .unwrap();
        let sh = dev
            .create_shader(ShaderDesc::msl(FRAG.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [32, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            p,
            Bindings {
                buffers: &[bs.index(), bo.index(), bb.index()],
                textures: &[],
                images: &[],
                scalars: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let bad = dev.read_buffer(bb, 0, 32 * 4).unwrap();
        assert!(
            bad.iter().all(|&b| b == 0),
            "lanes with misplaced elements: {bad:?}"
        );
        let out = read_f32(&*dev, bo, 256);
        let want: Vec<f32> = (0..256).map(|i| 2.0 * i as f32).collect();
        assert_eq!(out, want);
    }

    /// i8 x i8 -> i32 `mma` is exact, past the 2^24 where f32 would round.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn integer_mma_is_exact() {
        use zengpu_hal::{Bindings, BufferUsage, ComputePipelineDesc, MemoryUsage};
        use zengpu_shader::{ZslShader, zsl};

        const IMMA: ZslShader = zsl!(
            @workgroup_size(32)
            kernel imma(a: device buffer<u32>, b: device buffer<u32>, c: device buffer<i32>, out: device mut buffer<i32>, big: device mut buffer<i32>) {
                let fa: frag<i8, 16, 16, a> = frag_load_a(a, 0, 16)
                let fb: frag<i8, 16, 16, b> = frag_load_b(b, 0, 16)
                let fbt: frag<i8, 16, 16, b> = frag_load_b_t(b, 0, 16)
                let acc: frag<i32, 16, 16, acc> = frag_load_acc(c, 0, 16)
                acc = mma(fa, fb, acc)
                frag_store(out, 0, 16, acc)
                let sum: frag<i32, 16, 16, acc> = frag_zero_acc()
                for r in 0..300 {
                    sum = mma(fa, fbt, sum)
                }
                frag_store(big, 0, 16, sum)
            }
        );
        let Some(dev) = open_metal() else { return };
        if !dev.compute_caps().mma.iter().any(|m| m.m == 16) {
            return;
        }
        // Extremes, so 300 rounds pass 2^24.
        let a: Vec<i8> = (0..256)
            .map(|i| {
                if i % 3 == 0 {
                    -128
                } else {
                    127 - (i % 7) as i8
                }
            })
            .collect();
        let b: Vec<i8> = (0..256)
            .map(|i| {
                if i % 5 == 0 {
                    127
                } else {
                    -128 + (i % 11) as i8
                }
            })
            .collect();
        let c: Vec<i32> = (0..256).map(|i| i * 1000 - 77).collect();
        let mk = |bytes: Vec<u8>| {
            let h = dev
                .create_buffer(BufferDesc {
                    size: bytes.len() as u64,
                    usage: BufferUsage::STORAGE | BufferUsage::READBACK,
                    memory: MemoryUsage::Upload,
                })
                .unwrap();
            dev.write_buffer(h, 0, &bytes).unwrap();
            h
        };
        let ba = mk(a.iter().map(|&v| v as u8).collect());
        let bb = mk(b.iter().map(|&v| v as u8).collect());
        let bc = mk(c.iter().flat_map(|v| v.to_le_bytes()).collect());
        let bo = mk(vec![0; 1024]);
        let bg = mk(vec![0; 1024]);
        let sh = dev
            .create_shader(ShaderDesc::msl(IMMA.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [32, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            p,
            Bindings {
                buffers: &[ba.index(), bb.index(), bc.index(), bo.index(), bg.index()],
                textures: &[],
                images: &[],
                scalars: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let read = |h| -> Vec<i32> {
            dev.read_buffer(h, 0, 1024)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|q| i32::from_le_bytes(*q))
                .collect()
        };
        let (out, big) = (read(bo), read(bg));
        let at = |m: &[i8], r: usize, k: usize| i32::from(m[r * 16 + k]);
        for r in 0..16 {
            for col in 0..16 {
                let dot: i32 = (0..16).map(|k| at(&a, r, k) * at(&b, k, col)).sum();
                assert_eq!(
                    out[r * 16 + col],
                    dot + c[r * 16 + col],
                    "A*B+C at ({r}, {col})"
                );
                let dot_t: i32 = (0..16).map(|k| at(&a, r, k) * at(&b, col, k)).sum();
                assert_eq!(
                    big[r * 16 + col],
                    300 * dot_t,
                    "300 * A*B^T at ({r}, {col})"
                );
            }
        }
        assert!(big.iter().any(|v| v.unsigned_abs() > 1 << 24));
    }

    /// f16 fragments load from f32 shared arrays, plain and transposed.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn half_fragments_load_from_f32_shared() {
        use zengpu_hal::{Bindings, ComputePipelineDesc};
        use zengpu_shader::{ZslShader, zsl};

        const STAGED: ZslShader = zsl!(
            @workgroup_size(32)
            kernel staged(src: device buffer<f32>, out: device mut buffer<f32>, out_t: device mut buffer<f32>, id: global_id) {
                shared s: array<f32, 256>
                for k in 0..8 {
                    s[id.x * 8u + k] = src[id.x * 8u + k]
                }
                barrier()
                let fa: frag<f16, 16, 16, a> = frag_load_a(s, 0, 16)
                let fb: frag<f16, 16, 16, b> = frag_load_b(s, 0, 16)
                let fbt: frag<f16, 16, 16, b> = frag_load_b_t(s, 0, 16)
                let c: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())
                frag_store(out, 0, 16, c)
                let ct: frag<f32, 16, 16, acc> = mma(fa, fbt, frag_zero_acc())
                frag_store(out_t, 0, 16, ct)
            }
        );
        let Some(dev) = open_metal() else { return };
        if !dev.compute_caps().mma.iter().any(|m| m.m == 16) {
            return;
        }
        let m: Vec<f32> = (0..256).map(|i| ((i * 7) % 13) as f32 - 6.0).collect();
        let bs = make_f32(&*dev, &m, false);
        let bo = make_f32(&*dev, &[0.0; 256], true);
        let bt = make_f32(&*dev, &[0.0; 256], true);
        let sh = dev
            .create_shader(ShaderDesc::msl(STAGED.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [32, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            p,
            Bindings {
                buffers: &[bs.index(), bo.index(), bt.index()],
                textures: &[],
                images: &[],
                scalars: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let (out, out_t) = (read_f32(&*dev, bo, 256), read_f32(&*dev, bt, 256));
        for r in 0..16 {
            for c in 0..16 {
                let ab: f32 = (0..16).map(|k| m[r * 16 + k] * m[k * 16 + c]).sum();
                let abt: f32 = (0..16).map(|k| m[r * 16 + k] * m[c * 16 + k]).sum();
                assert_eq!(out[r * 16 + c], ab, "A*B at ({r}, {c})");
                assert_eq!(out_t[r * 16 + c], abt, "A*B^T at ({r}, {c})");
            }
        }
    }

    /// f32 fragments load from f32 buffers and shared arrays, and `mma` multiplies them in f32.
    /// The inputs are not f16-representable, so an f16 product would miss the tolerance.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn f32_fragments_multiply_in_f32() {
        use zengpu_hal::{Bindings, ComputePipelineDesc, DType};
        use zengpu_shader::{ZslShader, zsl};

        const F32_MMA: ZslShader = zsl!(
            @workgroup_size(32)
            kernel f32_mma(src: device buffer<f32>, out: device mut buffer<f32>, out_t: device mut buffer<f32>, id: global_id) {
                shared s: array<f32, 256>
                for k in 0..8 {
                    s[id.x * 8u + k] = src[id.x * 8u + k]
                }
                barrier()
                let fa: frag<f32, 16, 16, a> = frag_load_a(s, 0, 16)
                let fb: frag<f32, 16, 16, b> = frag_load_b(s, 0, 16)
                let fbt: frag<f32, 16, 16, b> = frag_load_b_t(src, 0, 16)
                let c: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())
                frag_store(out, 0, 16, c)
                let ct: frag<f32, 16, 16, acc> = mma(fa, fbt, frag_zero_acc())
                frag_store(out_t, 0, 16, ct)
            }
        );
        let Some(dev) = open_metal() else { return };
        if !dev
            .compute_caps()
            .mma
            .iter()
            .any(|s| s.m == 16 && s.a == DType::F32)
        {
            return;
        }
        let m: Vec<f32> = (0..256)
            .map(|i| (((i * 7) % 13) as f32 - 6.0) * 0.123_456_7)
            .collect();
        let bs = make_f32(&*dev, &m, false);
        let bo = make_f32(&*dev, &[0.0; 256], true);
        let bt = make_f32(&*dev, &[0.0; 256], true);
        let sh = dev
            .create_shader(ShaderDesc::msl(F32_MMA.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [32, 1, 1],
            })
            .unwrap();
        dev.dispatch(
            p,
            Bindings {
                buffers: &[bs.index(), bo.index(), bt.index()],
                textures: &[],
                images: &[],
                scalars: &[],
            },
            [1, 1, 1],
        )
        .unwrap();
        let (out, out_t) = (read_f32(&*dev, bo, 256), read_f32(&*dev, bt, 256));
        for r in 0..16 {
            for c in 0..16 {
                let ab: f64 = (0..16)
                    .map(|k| f64::from(m[r * 16 + k]) * f64::from(m[k * 16 + c]))
                    .sum();
                let abt: f64 = (0..16)
                    .map(|k| f64::from(m[r * 16 + k]) * f64::from(m[c * 16 + k]))
                    .sum();
                let tol = 1e-5 * ab.abs().max(1.0);
                assert!(
                    (f64::from(out[r * 16 + c]) - ab).abs() <= tol,
                    "A*B at ({r}, {c}): {} vs {ab}",
                    out[r * 16 + c]
                );
                let tol_t = 1e-5 * abt.abs().max(1.0);
                assert!(
                    (f64::from(out_t[r * 16 + c]) - abt).abs() <= tol_t,
                    "A*B^T at ({r}, {c}): {} vs {abt}",
                    out_t[r * 16 + c]
                );
            }
        }
    }

    /// `vec_add` over 4 threadgroups: the `i < n` guard covers the tail group.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn metal_vec_add_multi_threadgroup() {
        use zengpu_hal::{Bindings, ComputePipelineDesc};
        use zengpu_shader::{ZslShader, zsl};

        const ADD: ZslShader = zsl!(
            push P { n: u32 }
            @workgroup_size(256)
            kernel add(a: device buffer<f32>, b: device buffer<f32>, out: device mut buffer<f32>, p: P, id: global_id) {
                let i = id.x
                if i < p.n { out[i] = a[i] + b[i] }
            }
        );
        let Some(dev) = open_metal() else { return };
        let n = 1000usize;
        let a: Vec<f32> = (0..n).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..n).map(|i| (n - i) as f32).collect();
        let ba = make_f32(&*dev, &a, false);
        let bb = make_f32(&*dev, &b, false);
        let bout = make_f32(&*dev, &vec![-1.0f32; n], true);
        let sh = dev
            .create_shader(ShaderDesc::msl(ADD.msl.unwrap()))
            .unwrap();
        let p = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader: sh,
                entry: "zsl_main",
                block: [256, 1, 1],
            })
            .unwrap();
        let groups = n.div_ceil(256) as u32;
        dev.dispatch(
            p,
            Bindings {
                buffers: &[ba.index(), bb.index(), bout.index()],
                textures: &[],
                images: &[],
                scalars: &[Scalar::U32(n as u32)],
            },
            [groups, 1, 1],
        )
        .unwrap();
        let out = read_f32(&*dev, bout, n);
        assert!(
            out.iter().all(|&v| (v - n as f32).abs() < 1e-3),
            "every element should equal n={n}; got e.g. {}",
            out[0]
        );
    }

    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn enumerates_at_least_one_adapter_on_macos() {
        let inst = MetalInstance::new();
        let adapters = inst.enumerate_adapters();
        assert!(
            !adapters.is_empty(),
            "expected at least one Metal adapter on macOS"
        );
        for a in &adapters {
            assert!(!a.info().name.is_empty());
            assert!(a.capabilities().graphics);
        }
    }

    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn buffer_write_read_round_trip() {
        let Some(device) = open_metal() else {
            return;
        };

        let data: [f32; 4] = [1.0, 2.0, 3.0, 4.0];
        let bytes = bytemuck_cast(&data);
        let buf = device
            .create_buffer(BufferDesc {
                size: bytes.len() as u64,
                usage: zengpu_hal::BufferUsage::STORAGE | zengpu_hal::BufferUsage::READBACK,
                memory: zengpu_hal::MemoryUsage::Upload,
            })
            .expect("create buffer");
        device.write_buffer(buf, 0, bytes).expect("write");
        let out = device
            .read_buffer(buf, 0, bytes.len() as u64)
            .expect("read");
        assert_eq!(out, bytes);

        assert!(
            device
                .write_buffer(buf, bytes.len() as u64, &[0u8; 4])
                .is_err()
        );
        assert!(device.write_buffer(buf, u64::MAX - 1, &[0u8; 4]).is_err());
        assert!(device.read_buffer(buf, u64::MAX - 1, 4).is_err());
        device.destroy_buffer(buf);

        let storage = device
            .create_buffer(BufferDesc {
                size: 4,
                usage: zengpu_hal::BufferUsage::STORAGE,
                memory: zengpu_hal::MemoryUsage::GpuOnly,
            })
            .expect("create buffer");
        assert!(device.read_buffer(storage, 0, 4).is_err());
        device.destroy_buffer(storage);
    }

    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn bytemuck_cast(data: &[f32]) -> &[u8] {
        // SAFETY: f32 has no padding/invalid bit patterns; viewing as bytes is sound.
        unsafe { from_raw_parts(data.as_ptr() as *const u8, size_of_val(data)) }
    }

    /// A cube's six faces arrive in one upload, each at its own layer.
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    #[test]
    fn cube_uploads_land_on_their_faces() {
        use std::time::Duration;
        use zengpu_hal::{
            BufferUsage, Format, MemoryUsage, TexDim, TextureDesc, TextureRegion, TextureUsage,
        };
        let Some(dev) = open_metal() else { return };
        let tex = dev
            .create_texture(TextureDesc {
                width: 2,
                height: 2,
                depth: 1,
                format: Format::Rgba8Unorm,
                usage: TextureUsage::SAMPLED
                    | TextureUsage::TRANSFER_SRC
                    | TextureUsage::TRANSFER_DST,
                samples: 1,
                dimension: TexDim::Cube,
                mip_levels: 1,
                array_layers: 6,
            })
            .unwrap();
        let faces: Vec<u8> = (0..6u8).flat_map(|face| [face * 40 + 1; 16]).collect();
        dev.upload_texture_data(tex, &faces).unwrap();
        let buf = dev
            .create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .unwrap();
        for layer in 0..6u32 {
            let region = TextureRegion {
                layer,
                ..TextureRegion::rect(0, 0, 2, 2)
            };
            dev.copy_texture_region_to_buffer(tex, region, buf, 0, 8)
                .unwrap()
                .wait(Duration::from_secs(5))
                .unwrap();
            let mut out = [0u8; 16];
            dev.read_buffer_into(buf, 0, &mut out).unwrap();
            assert_eq!(out, [layer as u8 * 40 + 1; 16], "face {layer}");
        }
    }

    /// Each dispatch reads the one before; the final copy sees them all.
    #[test]
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    fn batched_ops_run_in_order() {
        use std::time::Duration;
        use zengpu_hal::{
            Bindings, BufferCopyOp, BufferUsage, ComputeOp, ComputePipelineDesc, DispatchOp,
            MemoryUsage, SubmissionStatus,
        };
        use zengpu_shader::{ZslShader, zsl};

        const INC: ZslShader = zsl!(
            push P { n: u32 }
            @workgroup_size(64)
            kernel inc(data: device mut buffer<u32>, p: P, id: global_id) {
                if id.x < p.n {
                    data[id.x] = data[id.x] + 1
                }
            }
        );
        let Some(dev) = open_metal() else { return };
        let shader = dev
            .create_shader(ShaderDesc::msl(INC.msl.unwrap()))
            .unwrap();
        let pipeline = dev
            .create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "zsl_main",
                block: [64, 1, 1],
            })
            .unwrap();
        let n = 1000u32;
        let desc = BufferDesc {
            size: u64::from(n) * 4,
            usage: BufferUsage::STORAGE | BufferUsage::READBACK,
            memory: MemoryUsage::GpuOnly,
        };
        let (data, copy) = (
            dev.create_buffer(desc).unwrap(),
            dev.create_buffer(desc).unwrap(),
        );
        dev.write_buffer(data, 0, &vec![0; n as usize * 4]).unwrap();
        let scalars = [Scalar::U32(n)];
        let bindings = Bindings {
            buffers: &[data.index()],
            textures: &[],
            images: &[],
            scalars: &scalars,
        };
        let dispatch = DispatchOp {
            pipeline,
            bindings,
            grid: [n.div_ceil(64), 1, 1],
        };
        dev.dispatch_batch(&[dispatch; 100]).unwrap();
        let mut ops = vec![ComputeOp::Dispatch(dispatch); 50];
        ops.push(ComputeOp::CopyBuffer(BufferCopyOp {
            src: data,
            src_offset: 0,
            dst: copy,
            dst_offset: 0,
            len: desc.size,
        }));
        let other = dev.create_buffer(desc).unwrap();
        let sub = dev.submit_compute_ops(7, &ops).unwrap();
        assert_eq!(sub.cycle_id(), 7);
        dev.write_buffer(other, 0, &[1; 4]).unwrap();
        if dev.read_buffer(copy, 0, 4).is_ok() {
            assert_eq!(sub.poll().unwrap(), SubmissionStatus::Complete);
        }
        sub.wait(Duration::from_secs(10)).unwrap();
        let words = |b| {
            dev.read_buffer(b, 0, desc.size)
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c))
                .collect::<Vec<_>>()
        };
        assert!(words(data).iter().all(|&v| v == 150));
        assert!(words(copy).iter().all(|&v| v == 150));
        dev.destroy_buffer(data);
        dev.destroy_buffer(copy);
        dev.destroy_buffer(other);
        dev.destroy_pipeline(pipeline);
        dev.destroy_shader(shader);
    }
}

#[cfg(all(test, target_os = "macos"))]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod graphics_tests {
    //! Offscreen graphics via the HAL. Output must match Vulkan for the same ZSL shader.

    use std::mem::size_of_val;
    use std::slice::from_raw_parts;

    use crate::{MetalDevice, MetalInstance};
    use zengpu_hal::{
        Bindings, BlendState, BufferDesc, BufferHandle, BufferUsage, ColorAttachment,
        ColorTargetState, CompareFn, DepthAttachment, DepthState, DeviceRequest, FilterMode,
        Format, GpuDevice, GraphicsDevice, GraphicsPipelineDesc, IndexFormat, LoadOp, MemoryUsage,
        PipelineHandle, PrimitiveTopology, RasterState, RenderCommands, RenderPassDesc,
        SamplerDesc, Scalar, ShaderDesc, StepMode, TargetHandle, TexDim, TextureDesc,
        TextureHandle, TextureUsage, VertexAttribute, VertexFormat, VertexLayout, Viewport,
        ViewportScissor,
    };
    use zengpu_shader::{ZslShader, zsl};

    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLACK: [u8; 4] = [0, 0, 0, 255];

    fn open() -> Option<MetalDevice> {
        use std::env;
        use zengpu_hal::GpuAdapter;
        let adapter = MetalInstance::new().request_metal_adapter();
        let dev = adapter.as_ref().and_then(|adapter| {
            eprintln!("Metal regression adapter: {}", adapter.info().name);
            adapter.open_metal(DeviceRequest::default()).ok()
        });
        assert!(
            env::var_os("ZENGPU_REQUIRE_METAL").is_none() || dev.is_some(),
            "GPU-required Metal tests could not open an adapter"
        );
        dev
    }

    fn bytes<T>(data: &[T]) -> &[u8] {
        // SAFETY: only plain f32/u32 arrays are viewed, which have no padding.
        unsafe { from_raw_parts(data.as_ptr().cast(), size_of_val(data)) }
    }

    fn texture(
        dev: &MetalDevice,
        format: Format,
        w: u32,
        h: u32,
        usage: TextureUsage,
    ) -> TextureHandle {
        dev.create_texture(TextureDesc {
            width: w,
            height: h,
            depth: 1,
            format,
            usage,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        })
        .expect("texture")
    }

    fn color_target(dev: &MetalDevice, w: u32, h: u32) -> (TextureHandle, TargetHandle) {
        let usage =
            TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED | TextureUsage::TRANSFER_SRC;
        let tex = texture(dev, Format::Rgba8Unorm, w, h, usage);
        let target = dev.register_color_target(tex).expect("target");
        (tex, target)
    }

    #[test]
    fn region_transfers_validate_shared_and_private_textures() {
        use std::time::Duration;
        use zengpu_hal::{TextureRegion, TextureWrite};
        let Some(dev) = open() else { return };
        for (format, storage) in [
            (Format::Rgba8Unorm, TextureUsage::SAMPLED),
            (Format::Depth32Float, TextureUsage::DEPTH_STENCIL),
        ] {
            let tex = texture(
                &dev,
                format,
                4,
                4,
                storage | TextureUsage::TRANSFER_SRC | TextureUsage::TRANSFER_DST,
            );
            let valid = TextureRegion::rect(0, 0, 4, 4);
            assert!(
                dev.write_textures(&[TextureWrite {
                    texture: tex,
                    region: valid,
                    data: &[0; 63],
                    bytes_per_row: 16
                }])
                .is_err()
            );
            for region in [
                TextureRegion {
                    mip_level: 32,
                    ..valid
                },
                TextureRegion { layer: 1, ..valid },
                TextureRegion {
                    x: u32::MAX,
                    ..valid
                },
            ] {
                assert!(
                    dev.write_textures(&[TextureWrite {
                        texture: tex,
                        region,
                        data: &[0; 64],
                        bytes_per_row: 16
                    }])
                    .is_err()
                );
            }
            for pitch in [0, 15, 17] {
                assert!(
                    dev.write_textures(&[TextureWrite {
                        texture: tex,
                        region: valid,
                        data: &[0; 64],
                        bytes_per_row: pitch
                    }])
                    .is_err()
                );
            }
            let invalid_buffer = buffer(&dev, &[0; 64], BufferUsage::STORAGE);
            assert!(
                dev.copy_buffer_to_texture(invalid_buffer, 0, 16, tex, valid)
                    .is_err()
            );
            assert!(
                dev.copy_texture_region_to_buffer(tex, valid, invalid_buffer, 0, 16)
                    .is_err()
            );
            let upload = buffer(&dev, &[0; 64], BufferUsage::TRANSFER_SRC);
            assert!(
                dev.copy_buffer_to_texture(upload, 4, 16, tex, valid)
                    .is_err()
            );
            let readback = buffer(
                &dev,
                &[0; 64],
                BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
            );
            assert!(
                dev.copy_texture_region_to_buffer(tex, valid, readback, u64::MAX - 3, 16)
                    .is_err()
            );
            for byte in 1..=16 {
                let data = [byte; 64];
                let wrote = dev
                    .write_textures(&[TextureWrite {
                        texture: tex,
                        region: valid,
                        data: &data,
                        bytes_per_row: 16,
                    }])
                    .unwrap();
                let read = dev
                    .copy_texture_region_to_buffer(tex, valid, readback, 0, 16)
                    .unwrap();
                read.wait(Duration::MAX).unwrap();
                wrote.wait(Duration::MAX).unwrap();
                assert_eq!(dev.read_buffer(readback, 0, 64).unwrap(), data);
            }
            let packed = [42; 64];
            let padded = [77; 76];
            dev.write_textures(&[
                TextureWrite {
                    texture: tex,
                    region: valid,
                    data: &packed,
                    bytes_per_row: 16,
                },
                TextureWrite {
                    texture: tex,
                    region: valid,
                    data: &padded,
                    bytes_per_row: 20,
                },
            ])
            .unwrap()
            .wait(Duration::MAX)
            .unwrap();
            assert!(
                dev.write_textures(&[
                    TextureWrite {
                        texture: tex,
                        region: valid,
                        data: &packed,
                        bytes_per_row: 16
                    },
                    TextureWrite {
                        texture: tex,
                        region: valid,
                        data: &[0; 63],
                        bytes_per_row: 16
                    },
                ])
                .is_err()
            );
            dev.copy_texture_region_to_buffer(tex, valid, readback, 0, 16)
                .unwrap()
                .wait(Duration::MAX)
                .unwrap();
            assert_eq!(dev.read_buffer(readback, 0, 64).unwrap(), [77; 64]);
        }
    }

    fn buffer(dev: &MetalDevice, data: &[u8], usage: BufferUsage) -> BufferHandle {
        let b = dev
            .create_buffer(BufferDesc {
                size: data.len() as u64,
                usage,
                memory: MemoryUsage::Upload,
            })
            .expect("buffer");
        dev.write_buffer(b, 0, data).expect("write");
        b
    }

    /// Returns every pixel of `tex`, row by row from the top.
    fn pixels(dev: &MetalDevice, tex: TextureHandle, w: u32, h: u32) -> Vec<[u8; 4]> {
        let len = u64::from(w * h * 4);
        let buf = dev
            .create_buffer(BufferDesc {
                size: len,
                usage: BufferUsage::READBACK | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Readback,
            })
            .expect("readback buffer");
        dev.copy_texture_to_buffer(tex, buf).expect("copy");
        let raw = dev.read_buffer(buf, 0, len).expect("read");
        raw.as_chunks::<4>()
            .0
            .iter()
            .map(|c| [c[0], c[1], c[2], c[3]])
            .collect()
    }

    fn pipeline(
        dev: &MetalDevice,
        vs: &ZslShader,
        fs: &ZslShader,
        layouts: &[VertexLayout<'_>],
        blend: Option<BlendState>,
        depth: Option<DepthState>,
    ) -> PipelineHandle {
        let v = dev
            .create_shader(ShaderDesc::msl(vs.msl.unwrap()))
            .expect("vertex shader");
        let f = dev
            .create_shader(ShaderDesc::msl(fs.msl.unwrap()))
            .expect("fragment shader");
        let p = dev
            .create_graphics_pipeline(GraphicsPipelineDesc {
                vertex_shader: v,
                fragment_shader: f,
                vertex_layouts: layouts,
                topology: PrimitiveTopology::TriangleList,
                color_targets: &[ColorTargetState {
                    format: Format::Rgba8Unorm,
                    blend,
                }],
                depth_format: depth.map(|_| Format::Depth32Float),
                depth: depth.unwrap_or_default(),
                stencil: None,
                raster: RasterState::default(),
                samples: 1,
            })
            .expect("pipeline");
        dev.destroy_shader(v);
        dev.destroy_shader(f);
        p
    }

    fn pass<'a>(
        target: TargetHandle,
        load: LoadOp,
        depth: Option<DepthAttachment>,
        color: &'a mut [ColorAttachment; 1],
    ) -> RenderPassDesc<'a> {
        color[0] = ColorAttachment {
            target,
            load,
            store: true,
            sample_after: false,
        };
        RenderPassDesc {
            color: &color[..],
            depth,
        }
    }

    fn viewport(w: u32, h: u32) -> ViewportScissor {
        ViewportScissor {
            viewport: Viewport {
                x: 0.0,
                y: 0.0,
                width: w as f32,
                height: h as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: None,
        }
    }

    const FULL_RED_VS: ZslShader = zsl!(
        vertex vs(vi: vertex_index) -> f32x4 {
            let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
            f32x4(corner.x * 4.0 - 1.0, corner.y * 4.0 - 1.0, 0.0, 1.0)
        }
    );

    const RED_FS: ZslShader = zsl!(
        fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 1.0) }
    );

    /// ZSL clip space has +y down, as on Vulkan: y in -1..0 is the top half.
    /// Count driven draws on the GPU: a left and a right half, the count read from a buffer.
    /// 0 draws nothing, 1 the left, 2 and anything past `max_draws` both.
    /// A timestamp before a pass and one inside it, which Apple GPUs take where the pass ends;
    /// a reset makes the pool unread again.
    #[test]
    fn list_timestamps_land_at_pass_edges_and_reset() {
        let Some(dev) = open() else { return };
        let pool = dev.create_query_pool(2).expect("pool");
        let (_tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &FULL_RED_VS, &RED_FS, &[], None, None);
        let mut cmd = dev.create_command_list().expect("list");
        cmd.write_timestamp(pool, 0);
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(4, 4));
        cmd.draw(0..3, 0..1);
        cmd.write_timestamp(pool, 1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        let times = dev
            .read_timestamps(pool)
            .expect("read")
            .expect("both written");
        assert!(times[0] != 0 && times[1] >= times[0], "{times:?}");
        let mut cmd = dev.create_command_list().expect("list");
        cmd.reset_queries(pool, 0, 2);
        assert_eq!(dev.read_timestamps(pool).expect("read"), None);
        dev.submit_and_wait(cmd).expect("submit");
    }

    #[test]
    fn indirect_count_draws_follow_the_gpu_count() {
        const POS_VS: ZslShader = zsl!(
            vertex vs(@location(0) pos: f32x2) -> f32x4 { f32x4(pos, 0.0, 1.0) }
        );
        let Some(dev) = open() else { return };
        assert!(
            dev.capabilities()
                .features
                .contains(zengpu_hal::Features::DRAW_INDIRECT_COUNT)
        );
        let attrs = [VertexAttribute {
            location: 0,
            offset: 0,
            format: VertexFormat::Float32x2,
        }];
        let layouts = [VertexLayout {
            stride: 8,
            attributes: &attrs,
            step_mode: StepMode::Vertex,
        }];
        let p = pipeline(&dev, &POS_VS, &RED_FS, &layouts, None, None);
        let half = |x0: f32, x1: f32| [x0, -1.0, x1, -1.0, x1, 1.0, x0, -1.0, x1, 1.0, x0, 1.0];
        let quads: Vec<f32> = half(-1.0, 0.0).into_iter().chain(half(0.0, 1.0)).collect();
        let vertices = buffer(&dev, bytes(&quads), BufferUsage::VERTEX);
        let indices = buffer(
            &dev,
            bytes(&(0u32..12).collect::<Vec<_>>()),
            BufferUsage::INDEX,
        );
        let draws = buffer(
            &dev,
            bytes(&[6u32, 1, 0, 0, 6, 1, 6, 0]),
            BufferUsage::INDIRECT,
        );
        let indexed = buffer(
            &dev,
            bytes(&[6u32, 1, 0, 0, 0, 6, 1, 6, 0, 0]),
            BufferUsage::INDIRECT,
        );
        let (tex, target) = color_target(&dev, 4, 4);
        for indexed_draw in [false, true] {
            for (count, left, right) in [
                (0u32, false, false),
                (1, true, false),
                (2, true, true),
                (9, true, true),
            ] {
                let counts = buffer(&dev, bytes(&[count]), BufferUsage::INDIRECT);
                let mut cmd = dev.create_command_list().expect("list");
                let mut color = [ColorAttachment {
                    target,
                    load: LoadOp::DontCare,
                    store: true,
                    sample_after: false,
                }];
                cmd.begin_render_pass(&pass(
                    target,
                    LoadOp::clear_rgb(0.0, 0.0, 0.0),
                    None,
                    &mut color,
                ));
                cmd.set_pipeline(p);
                cmd.set_viewport_scissor(viewport(4, 4));
                cmd.set_vertex_buffer(0, vertices, 0);
                if indexed_draw {
                    cmd.set_index_buffer(indices, 0, IndexFormat::U32);
                    cmd.draw_indexed_indirect_count(indexed, 0, counts, 0, 2, 0);
                } else {
                    cmd.draw_indirect_count(draws, 0, counts, 0, 2, 0);
                }
                cmd.end_render_pass();
                dev.submit_and_wait(cmd).expect("submit");
                for (i, px) in pixels(&dev, tex, 4, 4).iter().enumerate() {
                    let lit = if i % 4 < 2 { left } else { right };
                    let want = if lit { RED } else { BLACK };
                    assert_eq!(
                        *px, want,
                        "pixel {i}, count {count}, indexed {indexed_draw}"
                    );
                }
                dev.destroy_buffer(counts);
            }
        }
    }

    #[test]
    fn each_fragment_counts_once_through_an_atomic() {
        const FULL_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index, hits: device mut buffer<u32>) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner.x * 4.0 - 1.0, corner.y * 4.0 - 1.0, 0.0, 1.0)
            }
        );
        const COUNT_FS: ZslShader = zsl!(
            fragment fs(hits: device mut buffer<u32>) -> f32x4 {
                atomic_add(hits, 0u, 1u)
                f32x4(1.0, 0.0, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let (_tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &FULL_VS, &COUNT_FS, &[], None, None);
        let hits = buffer(
            &dev,
            bytes(&[0u32]),
            BufferUsage::STORAGE | BufferUsage::READBACK,
        );
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(4, 4));
        cmd.bind(Bindings {
            buffers: &[hits.index()],
            textures: &[],
            images: &[],
            scalars: &[],
        });
        cmd.draw(0..3, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        let raw = dev.read_buffer(hits, 0, 4).expect("read hits");
        assert_eq!(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]), 16);
    }

    #[test]
    fn graphics_shaders_read_and_store_buffers() {
        const FROM_BUFFER_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index, xy: device buffer<f32>, tint: device buffer<f32>, hits: device mut buffer<u32>) -> f32x4 {
                f32x4(xy[vi * 2u], xy[vi * 2u + 1u], 0.0, 1.0)
            }
        );
        const TINT_FS: ZslShader = zsl!(
            push P { slot: u32 }
            fragment fs(xy: device buffer<f32>, tint: device buffer<f32>, hits: device mut buffer<u32>, p: P) -> f32x4 {
                hits[p.slot] = 7u;
                f32x4(tint[0u], tint[1u], tint[2u], 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let (tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &FROM_BUFFER_VS, &TINT_FS, &[], None, None);
        let corners: [f32; 12] = [
            -1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, 1.0,
        ];
        let xy = buffer(&dev, bytes(&corners), BufferUsage::STORAGE);
        let tint = buffer(&dev, bytes(&[0.0f32, 1.0, 0.0]), BufferUsage::STORAGE);
        let hits = buffer(
            &dev,
            bytes(&[0u32; 4]),
            BufferUsage::STORAGE | BufferUsage::READBACK,
        );
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(4, 4));
        cmd.bind(Bindings {
            buffers: &[xy.index(), tint.index(), hits.index()],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(2)],
        });
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        for (i, px) in pixels(&dev, tex, 4, 4).iter().enumerate() {
            assert_eq!(*px, [0, 255, 0, 255], "pixel {i}");
        }
        let raw = dev.read_buffer(hits, 0, 16).expect("read hits");
        let got: Vec<u32> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect();
        assert_eq!(got, [0, 0, 7, 0]);
    }

    #[test]
    fn clip_space_y_points_down() {
        const TOP_HALF: ZslShader = zsl!(
            vertex vs(vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner.x * 2.0 - 1.0, corner.y - 1.0, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let (tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &TOP_HALF, &RED_FS, &[], None, None);
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(4, 4));
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        let px = pixels(&dev, tex, 4, 4);
        for (i, p) in px.iter().enumerate() {
            let want = if i / 4 < 2 { RED } else { BLACK };
            assert_eq!(*p, want, "pixel {i} (row {})", i / 4);
        }
    }

    /// A stale pipeline fails the submit and does not draw with the one bound before it.
    #[test]
    fn a_stale_pipeline_fails_the_submit() {
        let Some(dev) = open() else { return };
        let (tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &FULL_RED_VS, &RED_FS, &[], None, None);
        let gone = pipeline(&dev, &FULL_RED_VS, &RED_FS, &[], None, None);
        dev.destroy_pipeline(gone);
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_pipeline(gone);
        cmd.set_viewport_scissor(viewport(4, 4));
        cmd.draw(0..3, 0..1);
        cmd.end_render_pass();
        assert!(dev.submit_and_wait(cmd).is_err());
        assert!(pixels(&dev, tex, 4, 4).iter().all(|p| *p == BLACK));
    }

    /// A handle gone before the bind, or between the bind and the submit, fails the submit.
    #[test]
    fn a_stale_checked_bind_fails_the_submit() {
        use zengpu_hal::{CheckedBindings, GpuError, UsageError};

        let Some(dev) = open() else { return };
        let (_tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &FULL_RED_VS, &RED_FS, &[], None, None);
        let storage = || {
            dev.create_buffer(BufferDesc {
                size: 16,
                usage: BufferUsage::STORAGE,
                memory: MemoryUsage::Upload,
            })
            .expect("buffer")
        };
        let submit = |bindings: &CheckedBindings, after: &dyn Fn()| {
            let mut cmd = dev.create_command_list().expect("list");
            let mut color = [ColorAttachment {
                target,
                load: LoadOp::DontCare,
                store: true,
                sample_after: false,
            }];
            cmd.begin_render_pass(&pass(
                target,
                LoadOp::clear_rgb(0.0, 0.0, 0.0),
                None,
                &mut color,
            ));
            cmd.set_pipeline(p);
            cmd.set_viewport_scissor(viewport(4, 4));
            cmd.bind_checked(bindings);
            cmd.draw(0..3, 0..1);
            cmd.end_render_pass();
            after();
            dev.submit_and_wait(cmd)
        };
        let stale = |r: Result<(), GpuError>| {
            matches!(
                r,
                Err(GpuError::InvalidUsage(UsageError::StaleHandle { .. }))
            )
        };

        let buffer = storage();
        submit(&CheckedBindings::new().buffer(buffer), &|| {}).expect("live handles");
        dev.destroy_buffer(buffer);
        assert!(stale(submit(
            &CheckedBindings::new().buffer(buffer),
            &|| {}
        )));

        let buffer = storage();
        let bindings = CheckedBindings::new().buffer(buffer);
        assert!(stale(submit(&bindings, &|| dev.destroy_buffer(buffer))));
    }

    /// Texture picked by a push slot: the top-left texel lands at the top left.
    #[test]
    fn samples_the_texture_table_through_push_constants() {
        const QUAD_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, 0.0, 1.0), corner)
            }
        );
        const SAMPLE_FS: ZslShader = zsl!(
            push P { slot: u32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                tex[p.slot].sample(uv)
            }
        );
        let Some(dev) = open() else { return };
        let texels: [[u8; 4]; 4] = [
            [255, 0, 0, 255],
            [0, 255, 0, 255],
            [0, 0, 255, 255],
            [255, 255, 255, 255],
        ];
        let src = texture(
            &dev,
            Format::Rgba8Unorm,
            2,
            2,
            TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
        );
        dev.upload_texture_data(src, texels.as_flattened())
            .expect("upload");
        let sampler = dev
            .create_sampler(SamplerDesc {
                min_filter: FilterMode::Nearest,
                mag_filter: FilterMode::Nearest,
                mip_filter: FilterMode::Nearest,
                ..SamplerDesc::default()
            })
            .expect("sampler");
        let slot = dev.bind_texture(src, sampler).expect("slot");

        let (tex, target) = color_target(&dev, 2, 2);
        let p = pipeline(&dev, &QUAD_VS, &SAMPLE_FS, &[], None, None);
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(2, 2));
        cmd.bind(Bindings {
            buffers: &[],
            textures: &[],
            images: &[],
            scalars: &[Scalar::U32(slot)],
        });
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        assert_eq!(pixels(&dev, tex, 2, 2), texels.to_vec());
    }

    /// Push block packed as on Vulkan, padded to the MSL struct size.
    ///
    /// A `float2` followed by a texture slot is a 16-byte struct fed from 12 bytes.
    #[test]
    fn texture_indices_follow_scalars_in_the_push_block() {
        const QUAD_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, 0.0, 1.0), corner)
            }
        );
        const TINTED_FS: ZslShader = zsl!(
            push P { tint: f32x2, slot: u32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                tex[p.slot].sample(uv) * f32x4(p.tint.x, p.tint.y, 1.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let src = texture(
            &dev,
            Format::Rgba8Unorm,
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
        );
        dev.upload_texture_data(src, &[255, 255, 255, 255])
            .expect("upload");
        let sampler = dev.create_sampler(SamplerDesc::default()).expect("sampler");
        let slot = dev.bind_texture(src, sampler).expect("slot");
        let (tex, target) = color_target(&dev, 2, 2);
        let p = pipeline(&dev, &QUAD_VS, &TINTED_FS, &[], None, None);
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(2, 2));
        cmd.bind(Bindings {
            buffers: &[],
            textures: &[slot],
            images: &[],
            scalars: &[Scalar::F32(1.0), Scalar::F32(0.0)],
        });
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        assert!(
            pixels(&dev, tex, 2, 2)
                .iter()
                .all(|p| *p == [255, 0, 255, 255])
        );
    }

    /// Tier 1 remaps high public IDs to the draw-local resource set.
    #[test]
    fn tier1_texture_indices_follow_scalars_in_the_push_block() {
        const QUAD_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, 0.0, 1.0), corner)
            }
        );
        const TINTED_FS: ZslShader = zsl!(
            push P { tint: f32x2, slot: u32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                tex[p.slot].sample(uv) * f32x4(p.tint.x, p.tint.y, 1.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        dev.force_tier1();
        for _ in 0..24 {
            let dummy = texture(&dev, Format::Rgba8Unorm, 1, 1, TextureUsage::SAMPLED);
            // Texture handles themselves determine the table IDs.
            let _ = dummy;
        }
        let src = texture(
            &dev,
            Format::Rgba8Unorm,
            1,
            1,
            TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
        );
        dev.upload_texture_data(src, &[255, 255, 255, 255])
            .expect("upload");
        let sampler = dev.create_sampler(SamplerDesc::default()).expect("sampler");
        let slot = dev.bind_texture(src, sampler).expect("slot");
        assert!(slot >= 16);
        let (tex, target) = color_target(&dev, 2, 2);
        let p = pipeline(&dev, &QUAD_VS, &TINTED_FS, &[], None, None);
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(2, 2));
        cmd.bind(Bindings {
            buffers: &[],
            textures: &[slot],
            images: &[],
            scalars: &[Scalar::F32(1.0), Scalar::F32(0.0)],
        });
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        assert!(
            pixels(&dev, tex, 2, 2)
                .iter()
                .all(|p| *p == [255, 0, 255, 255])
        );
    }

    /// Indexed draws honour the instance range: two instances fill the target.
    #[test]
    fn indexed_draws_draw_every_instance() {
        const HALF_VS: ZslShader = zsl!(
            vertex vs(@location(0) left: f32, vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(left + corner.x, corner.y * 2.0 - 1.0, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let (tex, target) = color_target(&dev, 4, 2);
        let attrs = [VertexAttribute {
            location: 0,
            offset: 0,
            format: VertexFormat::Float32,
        }];
        let layouts = [VertexLayout {
            stride: 4,
            attributes: &attrs,
            step_mode: StepMode::Instance,
        }];
        let p = pipeline(&dev, &HALF_VS, &RED_FS, &layouts, None, None);
        let lefts = buffer(&dev, bytes(&[-1.0f32, 0.0]), BufferUsage::VERTEX);
        let indices = buffer(&dev, bytes(&[0u32, 1, 2, 3, 4, 5]), BufferUsage::INDEX);
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(4, 2));
        cmd.set_vertex_buffer(0, lefts, 0);
        cmd.set_index_buffer(indices, 0, IndexFormat::U32);
        cmd.draw_indexed(0..6, 0, 0..2);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        assert!(pixels(&dev, tex, 4, 2).iter().all(|p| *p == RED));
    }

    #[test]
    fn alpha_blends_over_the_clear_colour() {
        const FULL_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index) -> f32x4 {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                f32x4(corner * 2.0 - 1.0, 0.0, 1.0)
            }
        );
        const HALF_RED_FS: ZslShader = zsl!(
            fragment fs() -> f32x4 { f32x4(1.0, 0.0, 0.0, 0.5) }
        );
        let Some(dev) = open() else { return };
        let (tex, target) = color_target(&dev, 2, 2);
        let p = pipeline(
            &dev,
            &FULL_VS,
            &HALF_RED_FS,
            &[],
            Some(BlendState::ALPHA_BLEND),
            None,
        );
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 1.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(2, 2));
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        for p in pixels(&dev, tex, 2, 2) {
            assert!(
                p[0].abs_diff(128) <= 1 && p[1] == 0 && p[2].abs_diff(127) <= 1,
                "{p:?}"
            );
        }
    }

    #[test]
    fn depth_test_keeps_the_nearest() {
        const DEPTH_VS: ZslShader = zsl!(
            push P { z: f32, r: f32, g: f32, b: f32 }
            vertex vs(vi: vertex_index, p: P) -> (f32x4, f32x4) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, p.z, 1.0), f32x4(p.r, p.g, p.b, 1.0))
            }
        );
        const COLOR_FS: ZslShader = zsl!(
            fragment fs(@location(0) c: f32x4) -> f32x4 { c }
        );
        let Some(dev) = open() else { return };
        let (tex, target) = color_target(&dev, 2, 2);
        let depth_buffer = dev.create_depth_target(2, 2).expect("depth buffer");
        let depth_target = dev.register_depth_target(&depth_buffer);
        let depth = DepthState {
            test: true,
            write: true,
            compare: CompareFn::Less,
        };
        let p = pipeline(&dev, &DEPTH_VS, &COLOR_FS, &[], None, Some(depth));
        let mut cmd = dev.create_command_list().expect("list");
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        let depth_att = DepthAttachment {
            target: depth_target,
            load: LoadOp::clear_depth(1.0),
            store: false,
        };
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            Some(depth_att),
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(2, 2));
        for (z, rgb) in [
            (0.8, [1.0, 0.0, 0.0]),
            (0.2, [0.0, 1.0, 0.0]),
            (0.5, [0.0, 0.0, 1.0]),
        ] {
            let scalars = [
                Scalar::F32(z),
                Scalar::F32(rgb[0]),
                Scalar::F32(rgb[1]),
                Scalar::F32(rgb[2]),
            ];
            cmd.bind(Bindings {
                buffers: &[],
                textures: &[],
                images: &[],
                scalars: &scalars,
            });
            cmd.draw(0..6, 0..1);
        }
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        assert!(
            pixels(&dev, tex, 2, 2)
                .iter()
                .all(|p| *p == [0, 255, 0, 255])
        );
    }

    /// A depth texture drawn in one pass is read with `sample_compare` in the next, through the
    /// depth table. Cleared to 0.5 and compared `LessEqual`: 0.1 passes, 0.9 fails.
    #[test]
    fn depth_drawn_in_one_pass_compares_in_the_next() {
        const QUAD_VS: ZslShader = zsl!(
            vertex vs(vi: vertex_index) -> (f32x4, f32x2) {
                let corner = f32x2(f32((26 >> vi) & 1), f32((52 >> vi) & 1))
                (f32x4(corner * 2.0 - 1.0, 0.0, 1.0), corner)
            }
        );
        const COMPARE_FS: ZslShader = zsl!(
            push P { slot: u32, dref: f32 }
            fragment fs(@location(0) uv: f32x2, tex: textures, p: P) -> f32x4 {
                f32x4(tex[p.slot].sample_compare(uv, p.dref), 0.0, 0.0, 1.0)
            }
        );
        let Some(dev) = open() else { return };
        let depth = texture(
            &dev,
            Format::Depth32Float,
            4,
            4,
            TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED,
        );
        let depth_target = dev.register_depth_texture(depth).expect("depth target");
        let mut cmd = dev.create_command_list().expect("list");
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[],
            depth: Some(DepthAttachment {
                target: depth_target,
                load: LoadOp::clear_depth(0.5),
                store: true,
            }),
        });
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("depth pass");

        let sampler = dev
            .create_sampler(SamplerDesc {
                compare: Some(CompareFn::LessEqual),
                ..SamplerDesc::default()
            })
            .expect("sampler");
        let slot = dev.bind_texture(depth, sampler).expect("depth slot");
        let (tex, target) = color_target(&dev, 4, 4);
        let p = pipeline(&dev, &QUAD_VS, &COMPARE_FS, &[], None, None);
        for (dref, want) in [(0.1_f32, RED), (0.9, BLACK)] {
            let mut cmd = dev.create_command_list().expect("list");
            let mut color = [ColorAttachment {
                target,
                load: LoadOp::DontCare,
                store: true,
                sample_after: false,
            }];
            cmd.begin_render_pass(&pass(
                target,
                LoadOp::clear_rgb(0.0, 0.0, 0.0),
                None,
                &mut color,
            ));
            cmd.set_pipeline(p);
            cmd.set_viewport_scissor(viewport(4, 4));
            cmd.bind(Bindings {
                scalars: &[Scalar::U32(slot), Scalar::F32(dref)],
                ..Default::default()
            });
            cmd.draw(0..6, 0..1);
            cmd.end_render_pass();
            dev.submit_and_wait(cmd).expect("compare pass");
            for (i, px) in pixels(&dev, tex, 4, 4).iter().enumerate() {
                assert_eq!(*px, want, "pixel {i} for ref {dref}");
            }
        }
    }

    #[test]
    fn depth_texture_registers_only_when_drawable_and_sampled() {
        let Some(dev) = open() else { return };
        let both = TextureUsage::RENDER_TARGET | TextureUsage::SAMPLED;
        let depth = texture(&dev, Format::Depth32Float, 2, 2, both);
        let target = dev.register_depth_texture(depth).expect("depth target");
        let mut cmd = dev.create_command_list().expect("list");
        cmd.begin_render_pass(&RenderPassDesc {
            color: &[],
            depth: Some(DepthAttachment {
                target,
                load: LoadOp::clear_depth(0.5),
                store: true,
            }),
        });
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        let color = texture(&dev, Format::Rgba8Unorm, 2, 2, both);
        assert!(dev.register_depth_texture(color).is_none());
        let drawn = TextureUsage::RENDER_TARGET;
        let unsampled = texture(&dev, Format::Depth32Float, 2, 2, drawn);
        assert!(dev.register_depth_texture(unsampled).is_none());
        dev.destroy_texture(depth);
        assert!(dev.register_depth_texture(depth).is_none());
    }

    /// Metal twin of zengpu-vulkan's `compute_chains_texture_passes_in_one_submission`.
    #[test]
    fn compute_chains_texture_passes() {
        use zengpu_hal::{ComputeOp, ComputePipelineDesc, DispatchOp};

        const INVERT: ZslShader = zsl!(
            push P { w: u32, h: u32 }
            @workgroup_size(8, 8)
            kernel invert(src: texture, dst: image, p: P, id: global_id) {
                let x = id.x
                let y = id.y
                if x < p.w && y < p.h {
                    dst.store(x, y, 1.0 - src.load(x, y).r, 1.0 - src.load(x, y).g, 1.0 - src.load(x, y).b, src.load(x, y).a)
                }
            }
        );
        const COMBINE: ZslShader = zsl!(
            @workgroup_size(8, 8)
            kernel combine(inv: image, smooth: texture, out: image, id: global_id) {
                let x = id.x
                let y = id.y
                if x < out.width() && y < out.height() {
                    let u = (x + 0.5) / out.width()
                    let v = (y + 0.5) / out.height()
                    let r = (inv.load(x, y).r + smooth.sample(u, v).r) * 0.5
                    out.store(x, y, r, inv.load(x, y).g, smooth.sample_level(u, v, 0.0).b, 1.0)
                }
            }
        );

        let Some(dev) = open() else { return };
        let pipeline = |shader: &ZslShader| {
            let shader = dev
                .create_shader(ShaderDesc::msl(shader.msl.unwrap()))
                .unwrap();
            dev.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry: "zsl_main",
                block: [8, 8, 1],
            })
            .unwrap()
        };
        let (invert, combine) = (pipeline(&INVERT), pipeline(&COMBINE));
        let (w, h) = (5, 3);
        let src = texture(
            &dev,
            Format::Rgba8Unorm,
            w,
            h,
            TextureUsage::SAMPLED | TextureUsage::TRANSFER_DST,
        );
        let mid = texture(
            &dev,
            Format::Rgba8Unorm,
            w,
            h,
            TextureUsage::STORAGE | TextureUsage::SAMPLED,
        );
        let out = texture(
            &dev,
            Format::Rgba8Unorm,
            w,
            h,
            TextureUsage::STORAGE | TextureUsage::TRANSFER_SRC,
        );
        let texels: Vec<u8> = (0..w * h * 4).map(|i| (i * 13 % 256) as u8).collect();
        dev.upload_texture_data(src, &texels).unwrap();
        let nearest = dev.create_sampler(SamplerDesc::default()).unwrap();
        let src_slot = dev.bind_texture(src, nearest).unwrap();
        let mid_slot = dev.bind_texture(mid, nearest).unwrap();
        let src_textures = [src_slot];
        let mid_images = [mid.index()];
        let dimensions = [Scalar::U32(w), Scalar::U32(h)];
        let mid_textures = [mid_slot];
        let out_images = [mid.index(), out.index()];
        let ops = [
            ComputeOp::Dispatch(DispatchOp {
                pipeline: invert,
                bindings: Bindings {
                    buffers: &[],
                    textures: &src_textures,
                    images: &mid_images,
                    scalars: &dimensions,
                },
                grid: [1, 1, 1],
            }),
            ComputeOp::Dispatch(DispatchOp {
                pipeline: combine,
                bindings: Bindings {
                    buffers: &[],
                    textures: &mid_textures,
                    images: &out_images,
                    scalars: &[],
                },
                grid: [1, 1, 1],
            }),
        ];
        dev.submit_compute_ops(1, &ops).unwrap();
        for (i, (got, src)) in pixels(&dev, out, w, h)
            .iter()
            .zip(texels.as_chunks::<4>().0.iter())
            .enumerate()
        {
            let want = [255 - src[0], 255 - src[1], 255 - src[2], 255];
            for (g, w) in got.iter().zip(want) {
                assert!(g.abs_diff(w) <= 1, "texel {i}: {got:?} != {want:?}");
            }
        }
    }

    #[test]
    fn packed_depth_stencil_rejects_transfer_usage() {
        let Some(dev) = open() else { return };
        for usage in [TextureUsage::TRANSFER_SRC, TextureUsage::TRANSFER_DST] {
            let desc = TextureDesc {
                width: 4,
                height: 4,
                depth: 1,
                format: Format::Depth24PlusStencil8,
                usage: TextureUsage::DEPTH_STENCIL | usage,
                samples: 1,
                dimension: TexDim::D2,
                mip_levels: 1,
                array_layers: 1,
            };
            assert!(
                matches!(
                    dev.create_texture(desc),
                    Err(zengpu_hal::GpuError::InvalidUsage(_))
                ),
                "{usage:?}"
            );
        }
        let ok = TextureDesc {
            width: 4,
            height: 4,
            depth: 1,
            format: Format::Depth24PlusStencil8,
            usage: TextureUsage::DEPTH_STENCIL,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: 1,
            array_layers: 1,
        };
        let tex = dev.create_texture(ok).unwrap();
        dev.destroy_texture(tex);
    }

    /// Metal records no compute between passes. The list's compute calls are no-ops there, and
    /// a render pass after them still draws.
    #[test]
    fn compute_in_list_is_refused_and_list_still_draws() {
        const NOOP: ZslShader = zsl!(
            @workgroup_size(1)
            kernel noop(id: global_id) {
            }
        );
        let Some(dev) = open() else { return };
        assert!(
            !dev.compute_in_command_lists(),
            "metal should not record compute in command lists"
        );
        let shader = dev
            .create_shader(ShaderDesc::msl(NOOP.msl.unwrap()))
            .expect("compute shader");
        let cp = dev
            .create_compute_pipeline(zengpu_hal::ComputePipelineDesc {
                shader,
                entry: "zsl_main",
                block: [1, 1, 1],
            })
            .expect("compute pipeline");
        dev.destroy_shader(shader);
        let indirect = dev
            .create_buffer(BufferDesc {
                size: 12,
                usage: BufferUsage::INDIRECT | BufferUsage::TRANSFER_DST,
                memory: MemoryUsage::Upload,
            })
            .expect("indirect buffer");
        let none = Bindings {
            buffers: &[],
            textures: &[],
            images: &[],
            scalars: &[],
        };
        let p = pipeline(&dev, &FULL_RED_VS, &RED_FS, &[], None, None);
        let (tex, target) = color_target(&dev, 4, 4);
        let mut cmd = dev.create_command_list().expect("list");
        cmd.dispatch(cp, none, [1, 1, 1]);
        cmd.dispatch_indirect(cp, none, indirect, 0);
        let mut color = [ColorAttachment {
            target,
            load: LoadOp::DontCare,
            store: true,
            sample_after: false,
        }];
        cmd.begin_render_pass(&pass(
            target,
            LoadOp::clear_rgb(0.0, 0.0, 0.0),
            None,
            &mut color,
        ));
        cmd.set_pipeline(p);
        cmd.set_viewport_scissor(viewport(4, 4));
        cmd.draw(0..6, 0..1);
        cmd.end_render_pass();
        dev.submit_and_wait(cmd).expect("submit");
        for (i, px) in pixels(&dev, tex, 4, 4).iter().enumerate() {
            assert_eq!(*px, RED, "pixel {i}");
        }
        dev.destroy_buffer(indirect);
        dev.destroy_pipeline(cp);
    }

    /// One level view per mip above 0 of a `STORAGE` texture. Destroying the textures gives the
    /// slots back.
    #[test]
    fn level_views_for_64_full_chains_release_on_destroy() {
        const N: usize = 64;
        const SIDE: u32 = 1024;
        let Some(dev) = open() else { return };
        let levels = SIDE.ilog2() + 1;
        let desc = TextureDesc {
            width: SIDE,
            height: SIDE,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::STORAGE,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: levels,
            array_layers: 1,
        };
        let grab = |textures: &[TextureHandle]| -> Vec<u32> {
            let mut slots = Vec::new();
            for &tex in textures {
                for level in 1..levels {
                    slots.push(dev.storage_level(tex, level).expect("level slot"));
                }
            }
            slots
        };
        let mut textures: Vec<TextureHandle> = (0..N)
            .map(|_| dev.create_texture(desc).expect("texture"))
            .collect();
        let slots = grab(&textures);
        assert_eq!(slots.len(), N * (levels - 1) as usize);
        let mut unique = slots.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), slots.len(), "level slots must not repeat");
        println!(
            "{N} textures {SIDE}x{SIDE}: {levels} mips each, {} mips total, {} level views",
            N * levels as usize,
            slots.len()
        );
        for tex in textures.drain(..) {
            dev.destroy_texture(tex);
        }
        let textures: Vec<TextureHandle> = (0..N)
            .map(|_| dev.create_texture(desc).expect("texture"))
            .collect();
        assert_eq!(grab(&textures).len(), slots.len());
        for tex in textures {
            dev.destroy_texture(tex);
        }
    }

    /// Past the level-view cap, `storage_level` returns an error, not a panic. Freeing the
    /// textures makes the slots usable again.
    #[test]
    fn level_views_past_the_cap_error_cleanly() {
        const SIDE: u32 = 1024;
        let Some(dev) = open() else { return };
        let levels = SIDE.ilog2() + 1;
        let desc = TextureDesc {
            width: SIDE,
            height: SIDE,
            depth: 1,
            format: Format::Rgba8Unorm,
            usage: TextureUsage::STORAGE,
            samples: 1,
            dimension: TexDim::D2,
            mip_levels: levels,
            array_layers: 1,
        };
        let mut textures = Vec::new();
        let mut granted = 0usize;
        let mut refusal = None;
        'fill: for _ in 0..200 {
            let tex = dev.create_texture(desc).expect("texture");
            textures.push(tex);
            for level in 1..levels {
                match dev.storage_level(tex, level) {
                    Ok(_) => granted += 1,
                    Err(e) => {
                        refusal = Some(e);
                        break 'fill;
                    }
                }
            }
        }
        let err = refusal.expect("the level-view cap was never reached");
        assert!(
            matches!(err, zengpu_hal::GpuError::Unsupported(_)),
            "{err:?}"
        );
        println!("level-view cap {granted} slots; refusal: {err:?}");
        assert_eq!(
            granted, 1024,
            "measured cap differs from LEVEL_VIEW_CAPACITY"
        );
        for tex in textures {
            dev.destroy_texture(tex);
        }
        let tex = dev.create_texture(desc).expect("texture");
        assert!(dev.storage_level(tex, 1).is_ok());
        dev.destroy_texture(tex);
    }
}
