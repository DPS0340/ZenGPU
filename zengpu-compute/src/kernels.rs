//! ZSL kernels for small ops that sit between bigger kernels: packing to f16, gated linear units and
//! summing the slices of a split reduction. Each thread takes four neighbouring elements; launch
//! `ceil(n / 4)` threads in workgroups of 256.

use zengpu_shader::{ZslShader, zsl};

/// `y[i] = x[i]` rounded to f16, for `i < n`.
pub const TO_F16: ZslShader = zsl!(
    push P { n: u32 }
    @workgroup_size(256)
    kernel to_f16(x: device buffer<f32>, y: device mut buffer<f16>, p: P, id: global_id) {
        let i0 = id.x * 4u
        for e in 0..4 {
            let i = i0 + e
            if i < p.n {
                y[i] = x[i]
            }
        }
    }
);

/// `y[i] = f16(act(gate[i]) * up[i])` for `i < n`, `act` silu when `gelu` is 0, else tanh gelu.
pub const GLU_F16: ZslShader = zsl!(
    push P { n: u32, gelu: u32 }
    @workgroup_size(256)
    kernel glu_f16(gate: device buffer<f32>, up: device buffer<f32>, y: device mut buffer<f16>, p: P, id: global_id) {
        let i0 = id.x * 4u
        for e in 0..4 {
            let i = i0 + e
            if i < p.n {
                let g = gate[i]
                let a: f32 = 0.0
                if p.gelu == 0u {
                    a = g / (1.0 + exp(0.0 - g))
                } else {
                    a = 0.5 * g * (1.0 + tanh(0.7978845608 * (g + 0.044715 * g * g * g)))
                }
                y[i] = a * up[i]
            }
        }
    }
);

/// `y[i] += part[k * n + i]` over `k < parts`, in order of `k`, for `i < n`.
pub const SUM_SLICES: ZslShader = zsl!(
    push P { n: u32, parts: u32 }
    @workgroup_size(256)
    kernel sum_slices(y: device mut buffer<f32>, part: device buffer<f32>, p: P, id: global_id) {
        let i0 = id.x * 4u
        for e in 0..4 {
            let i = i0 + e
            if i < p.n {
                let s = y[i]
                for k in 0..p.parts {
                    s = s + part[k * p.n + i]
                }
                y[i] = s
            }
        }
    }
);

/// [`SUM_SLICES`] that also writes the sums to `half` as f16.
pub const SUM_SLICES_F16: ZslShader = zsl!(
    push P { n: u32, parts: u32 }
    @workgroup_size(256)
    kernel sum_slices_f16(y: device mut buffer<f32>, part: device buffer<f32>, half: device mut buffer<f16>, p: P, id: global_id) {
        let i0 = id.x * 4u
        for e in 0..4 {
            let i = i0 + e
            if i < p.n {
                let s = y[i]
                for k in 0..p.parts {
                    s = s + part[k * p.n + i]
                }
                y[i] = s
                half[i] = s
            }
        }
    }
);

#[cfg(test)]
mod tests {
    use zengpu_hal::{
        AdapterRequest, BufferDesc, BufferHandle, BufferUsage, ComputePipelineDesc, DeviceRequest,
        GpuDevice, GpuInstance, MemoryUsage, Scalar,
    };
    use zengpu_hip::HipInstance;
    use zengpu_shader::ZslShader;

    use super::{GLU_F16, SUM_SLICES, SUM_SLICES_F16, TO_F16};

    const N: usize = 1003;

    fn device() -> Option<Box<dyn GpuDevice>> {
        let adapter = HipInstance::new()
            .ok()?
            .request_adapter(AdapterRequest::default())?;
        adapter.open(DeviceRequest::default()).ok()
    }

    fn buffer(d: &dyn GpuDevice, data: &[u8]) -> BufferHandle {
        let b = d
            .create_buffer(BufferDesc {
                size: data.len() as u64,
                usage: BufferUsage::STORAGE | BufferUsage::TRANSFER_DST | BufferUsage::READBACK,
                memory: MemoryUsage::GpuOnly,
            })
            .unwrap();
        d.write_buffer(b, 0, data).unwrap();
        b
    }

    fn f32s(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn read_f32(d: &dyn GpuDevice, b: BufferHandle) -> Vec<f32> {
        let bytes = d.read_buffer(b, 0, (N * 4) as u64).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn read_f16(d: &dyn GpuDevice, b: BufferHandle) -> Vec<f32> {
        let bytes = d.read_buffer(b, 0, (N * 2) as u64).unwrap();
        bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| half(u16::from_le_bytes(*c)))
            .collect()
    }

    fn half(h: u16) -> f32 {
        let sign = if h >> 15 == 1 { -1.0 } else { 1.0 };
        let exp = i32::from((h >> 10) & 31);
        let man = f32::from(h & 1023);
        sign * match exp {
            0 => man * 2f32.powi(-24),
            _ => (1.0 + man / 1024.0) * 2f32.powi(exp - 15),
        }
    }

    fn run(d: &dyn GpuDevice, shader: &ZslShader, bufs: &[BufferHandle], scalars: &[Scalar]) {
        let (s, entry) = shader.create(d).unwrap();
        let pipeline = d
            .create_compute_pipeline(ComputePipelineDesc {
                shader: s,
                entry,
                block: [256, 1, 1],
            })
            .unwrap();
        let idx: Vec<u32> = bufs.iter().map(|b| b.index()).collect();
        d.dispatch(
            pipeline,
            zengpu_hal::Bindings {
                buffers: &idx,
                textures: &[],
                images: &[],
                scalars,
            },
            [(N as u32).div_ceil(4 * 256), 1, 1],
        )
        .unwrap();
    }

    fn close_f16(got: &[f32], want: &[f32]) {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!((g - w).abs() <= w.abs() * 1e-3 + 1e-6, "{i}: {g} vs {w}");
        }
    }

    #[test]
    fn every_backend_gets_each_kernel() {
        for k in [&TO_F16, &GLU_F16, &SUM_SLICES, &SUM_SLICES_F16] {
            assert!(k.spv.is_ok(), "{:?}", k.spv.err());
            assert!(k.hip.is_ok(), "{:?}", k.hip.err());
            assert!(k.msl.is_ok(), "{:?}", k.msl.err());
            assert!(k.cuda.is_ok(), "{:?}", k.cuda.err());
        }
    }

    #[test]
    fn small_ops_match_reference() {
        let Some(d) = device() else { return };
        let d = &*d;
        let x: Vec<f32> = (0..N).map(|i| (i as f32 * 0.37).sin() * 3.0).collect();
        let u: Vec<f32> = (0..N).map(|i| (i as f32 * 0.11).cos()).collect();
        let parts: Vec<f32> = (0..3 * N).map(|i| (i as f32 * 0.07).sin()).collect();
        let n = Scalar::U32(N as u32);

        let xb = buffer(d, &f32s(&x));
        let hb = buffer(d, &vec![0; N * 2]);
        run(d, &TO_F16, &[xb, hb], &[n]);
        close_f16(&read_f16(d, hb), &x);

        let ub = buffer(d, &f32s(&u));
        for gelu in [0, 1] {
            run(d, &GLU_F16, &[xb, ub, hb], &[n, Scalar::U32(gelu)]);
            let want: Vec<f32> = x
                .iter()
                .zip(&u)
                .map(|(&g, &u)| {
                    let a = match gelu {
                        0 => g / (1.0 + (-g).exp()),
                        _ => 0.5 * g * (1.0 + (0.797_884_6 * (g + 0.044715 * g * g * g)).tanh()),
                    };
                    a * u
                })
                .collect();
            close_f16(&read_f16(d, hb), &want);
        }

        let pb = buffer(d, &f32s(&parts));
        let want: Vec<f32> = (0..N)
            .map(|i| x[i] + parts[i] + parts[N + i] + parts[2 * N + i])
            .collect();
        let yb = buffer(d, &f32s(&x));
        run(d, &SUM_SLICES, &[yb, pb], &[n, Scalar::U32(3)]);
        assert_eq!(read_f32(d, yb), want);
        let yb = buffer(d, &f32s(&x));
        run(d, &SUM_SLICES_F16, &[yb, pb, hb], &[n, Scalar::U32(3)]);
        assert_eq!(read_f32(d, yb), want);
        close_f16(&read_f16(d, hb), &want);
    }
}
