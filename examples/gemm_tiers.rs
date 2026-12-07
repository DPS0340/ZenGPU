//! Three GEMM kernels over the same shapes: what tiling and width each buys.
//!
//! One output per thread, then sixteen, then sixteen with the inputs held at half width.
//! Shapes default to a transformer encoder: tokens x hidden @ hidden x projection.
//!
//! ```bash
//! cargo run --release --example gemm_tiers --features vulkan
//! ```
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::error::Error;
use std::mem::size_of_val;
use std::slice::from_raw_parts;
use std::time::Instant;

use zengpu::{
    AdapterRequest, BackendPreference, Bindings, BufferDesc, BufferUsage, ComputePipelineDesc,
    DeviceRequest, Instance, MemoryUsage, PowerPreference, Scalar, ZslShader, zsl,
};

/// 16x16 threads, one output each: 16x16 per workgroup.
const TILED: ZslShader = zsl!(
    push P { m: u32, n: u32, k: u32 }
    @workgroup_size(16, 16)
    kernel tiled(a: device buffer<f32>, b: device buffer<f32>, c: device mut buffer<f32>, p: P) {
        shared at: array<f32, 256>
        shared bt: array<f32, 256>
        let lx = local_id().x
        let ly = local_id().y
        let row = group_id().y * 16 + ly
        let col = group_id().x * 16 + lx
        let sum: f32 = 0.0
        let tiles = (p.k + 15) / 16
        for t in 0..tiles {
            let ak = t * 16 + lx
            let bk = t * 16 + ly
            if row < p.m && ak < p.k { at[ly * 16 + lx] = a[row * p.k + ak] } else { at[ly * 16 + lx] = 0.0 }
            if bk < p.k && col < p.n { bt[ly * 16 + lx] = b[bk * p.n + col] } else { bt[ly * 16 + lx] = 0.0 }
            barrier()
            for q in 0..16 {
                sum = sum + at[ly * 16 + q] * bt[q * 16 + lx]
            }
            barrier()
        }
        if row < p.m && col < p.n { c[row * p.n + col] = sum }
    }
);

/// 16x16 threads, 4x4 outputs each: 64x64 per workgroup, k stepped 16 at a time.
///
/// Each thread holds its 16 sums in registers and reads 4 a-values and 4 b-values per k, so the
/// shared tiles are read once for sixteen multiply-adds instead of once for one.
const REG: ZslShader = zsl!(
    push P { m: u32, n: u32, k: u32 }
    @workgroup_size(16, 16)
    kernel reg(a: device buffer<f32>, b: device buffer<f32>, c: device mut buffer<f32>, p: P) {
        shared at: array<f32, 1024>
        shared bt: array<f32, 1024>
        let lx = local_id().x
        let ly = local_id().y
        let tid = ly * 16 + lx
        let brow = group_id().y * 64
        let bcol = group_id().x * 64
        let c00: f32 = 0.0
        let c01: f32 = 0.0
        let c02: f32 = 0.0
        let c03: f32 = 0.0
        let c10: f32 = 0.0
        let c11: f32 = 0.0
        let c12: f32 = 0.0
        let c13: f32 = 0.0
        let c20: f32 = 0.0
        let c21: f32 = 0.0
        let c22: f32 = 0.0
        let c23: f32 = 0.0
        let c30: f32 = 0.0
        let c31: f32 = 0.0
        let c32: f32 = 0.0
        let c33: f32 = 0.0
        let tiles = (p.k + 15) / 16
        for t in 0..tiles {
            for j in 0..4 {
                let idx = tid + j * 256
                let r = idx / 16
                let kk = idx % 16
                let gr = brow + r
                let gk = t * 16 + kk
                if gr < p.m && gk < p.k { at[idx] = a[gr * p.k + gk] } else { at[idx] = 0.0 }
                let kk2 = idx / 64
                let cc = idx % 64
                let gk2 = t * 16 + kk2
                let gc = bcol + cc
                if gk2 < p.k && gc < p.n { bt[idx] = b[gk2 * p.n + gc] } else { bt[idx] = 0.0 }
            }
            barrier()
            for q in 0..16 {
                let a0 = at[(ly * 4 + 0) * 16 + q]
                let a1 = at[(ly * 4 + 1) * 16 + q]
                let a2 = at[(ly * 4 + 2) * 16 + q]
                let a3 = at[(ly * 4 + 3) * 16 + q]
                let b0 = bt[q * 64 + lx * 4 + 0]
                let b1 = bt[q * 64 + lx * 4 + 1]
                let b2 = bt[q * 64 + lx * 4 + 2]
                let b3 = bt[q * 64 + lx * 4 + 3]
                c00 = c00 + a0 * b0
                c01 = c01 + a0 * b1
                c02 = c02 + a0 * b2
                c03 = c03 + a0 * b3
                c10 = c10 + a1 * b0
                c11 = c11 + a1 * b1
                c12 = c12 + a1 * b2
                c13 = c13 + a1 * b3
                c20 = c20 + a2 * b0
                c21 = c21 + a2 * b1
                c22 = c22 + a2 * b2
                c23 = c23 + a2 * b3
                c30 = c30 + a3 * b0
                c31 = c31 + a3 * b1
                c32 = c32 + a3 * b2
                c33 = c33 + a3 * b3
            }
            barrier()
        }
        let r0 = brow + ly * 4
        let k0 = bcol + lx * 4
        if r0 + 0 < p.m && k0 + 0 < p.n { c[(r0 + 0) * p.n + k0 + 0] = c00 }
        if r0 + 0 < p.m && k0 + 1 < p.n { c[(r0 + 0) * p.n + k0 + 1] = c01 }
        if r0 + 0 < p.m && k0 + 2 < p.n { c[(r0 + 0) * p.n + k0 + 2] = c02 }
        if r0 + 0 < p.m && k0 + 3 < p.n { c[(r0 + 0) * p.n + k0 + 3] = c03 }
        if r0 + 1 < p.m && k0 + 0 < p.n { c[(r0 + 1) * p.n + k0 + 0] = c10 }
        if r0 + 1 < p.m && k0 + 1 < p.n { c[(r0 + 1) * p.n + k0 + 1] = c11 }
        if r0 + 1 < p.m && k0 + 2 < p.n { c[(r0 + 1) * p.n + k0 + 2] = c12 }
        if r0 + 1 < p.m && k0 + 3 < p.n { c[(r0 + 1) * p.n + k0 + 3] = c13 }
        if r0 + 2 < p.m && k0 + 0 < p.n { c[(r0 + 2) * p.n + k0 + 0] = c20 }
        if r0 + 2 < p.m && k0 + 1 < p.n { c[(r0 + 2) * p.n + k0 + 1] = c21 }
        if r0 + 2 < p.m && k0 + 2 < p.n { c[(r0 + 2) * p.n + k0 + 2] = c22 }
        if r0 + 2 < p.m && k0 + 3 < p.n { c[(r0 + 2) * p.n + k0 + 3] = c23 }
        if r0 + 3 < p.m && k0 + 0 < p.n { c[(r0 + 3) * p.n + k0 + 0] = c30 }
        if r0 + 3 < p.m && k0 + 1 < p.n { c[(r0 + 3) * p.n + k0 + 1] = c31 }
        if r0 + 3 < p.m && k0 + 2 < p.n { c[(r0 + 3) * p.n + k0 + 2] = c32 }
        if r0 + 3 < p.m && k0 + 3 < p.n { c[(r0 + 3) * p.n + k0 + 3] = c33 }
    }
);

/// Same shape as `REG`, with the two inputs held as f16 and the sums kept in f32.
///
/// Halving the weights halves what crosses memory and what the card must hold; the sums stay f32
/// so the error does not grow with k.
const REG_F16: ZslShader = zsl!(
    push P { m: u32, n: u32, k: u32 }
    @workgroup_size(16, 16)
    kernel reg_f16(a: device buffer<f16>, b: device buffer<f16>, c: device mut buffer<f32>, p: P) {
        shared at: array<f32, 1024>
        shared bt: array<f32, 1024>
        let lx = local_id().x
        let ly = local_id().y
        let tid = ly * 16 + lx
        let brow = group_id().y * 64
        let bcol = group_id().x * 64
        let c00: f32 = 0.0
        let c01: f32 = 0.0
        let c02: f32 = 0.0
        let c03: f32 = 0.0
        let c10: f32 = 0.0
        let c11: f32 = 0.0
        let c12: f32 = 0.0
        let c13: f32 = 0.0
        let c20: f32 = 0.0
        let c21: f32 = 0.0
        let c22: f32 = 0.0
        let c23: f32 = 0.0
        let c30: f32 = 0.0
        let c31: f32 = 0.0
        let c32: f32 = 0.0
        let c33: f32 = 0.0
        let tiles = (p.k + 15) / 16
        for t in 0..tiles {
            for j in 0..4 {
                let idx = tid + j * 256
                let r = idx / 16
                let kk = idx % 16
                let gr = brow + r
                let gk = t * 16 + kk
                if gr < p.m && gk < p.k { at[idx] = a[gr * p.k + gk] } else { at[idx] = 0.0 }
                let kk2 = idx / 64
                let cc = idx % 64
                let gk2 = t * 16 + kk2
                let gc = bcol + cc
                if gk2 < p.k && gc < p.n { bt[idx] = b[gk2 * p.n + gc] } else { bt[idx] = 0.0 }
            }
            barrier()
            for q in 0..16 {
                let a0 = at[(ly * 4 + 0) * 16 + q]
                let a1 = at[(ly * 4 + 1) * 16 + q]
                let a2 = at[(ly * 4 + 2) * 16 + q]
                let a3 = at[(ly * 4 + 3) * 16 + q]
                let b0 = bt[q * 64 + lx * 4 + 0]
                let b1 = bt[q * 64 + lx * 4 + 1]
                let b2 = bt[q * 64 + lx * 4 + 2]
                let b3 = bt[q * 64 + lx * 4 + 3]
                c00 = c00 + a0 * b0
                c01 = c01 + a0 * b1
                c02 = c02 + a0 * b2
                c03 = c03 + a0 * b3
                c10 = c10 + a1 * b0
                c11 = c11 + a1 * b1
                c12 = c12 + a1 * b2
                c13 = c13 + a1 * b3
                c20 = c20 + a2 * b0
                c21 = c21 + a2 * b1
                c22 = c22 + a2 * b2
                c23 = c23 + a2 * b3
                c30 = c30 + a3 * b0
                c31 = c31 + a3 * b1
                c32 = c32 + a3 * b2
                c33 = c33 + a3 * b3
            }
            barrier()
        }
        let r0 = brow + ly * 4
        let k0 = bcol + lx * 4
        if r0 + 0 < p.m && k0 + 0 < p.n { c[(r0 + 0) * p.n + k0 + 0] = c00 }
        if r0 + 0 < p.m && k0 + 1 < p.n { c[(r0 + 0) * p.n + k0 + 1] = c01 }
        if r0 + 0 < p.m && k0 + 2 < p.n { c[(r0 + 0) * p.n + k0 + 2] = c02 }
        if r0 + 0 < p.m && k0 + 3 < p.n { c[(r0 + 0) * p.n + k0 + 3] = c03 }
        if r0 + 1 < p.m && k0 + 0 < p.n { c[(r0 + 1) * p.n + k0 + 0] = c10 }
        if r0 + 1 < p.m && k0 + 1 < p.n { c[(r0 + 1) * p.n + k0 + 1] = c11 }
        if r0 + 1 < p.m && k0 + 2 < p.n { c[(r0 + 1) * p.n + k0 + 2] = c12 }
        if r0 + 1 < p.m && k0 + 3 < p.n { c[(r0 + 1) * p.n + k0 + 3] = c13 }
        if r0 + 2 < p.m && k0 + 0 < p.n { c[(r0 + 2) * p.n + k0 + 0] = c20 }
        if r0 + 2 < p.m && k0 + 1 < p.n { c[(r0 + 2) * p.n + k0 + 1] = c21 }
        if r0 + 2 < p.m && k0 + 2 < p.n { c[(r0 + 2) * p.n + k0 + 2] = c22 }
        if r0 + 2 < p.m && k0 + 3 < p.n { c[(r0 + 2) * p.n + k0 + 3] = c23 }
        if r0 + 3 < p.m && k0 + 0 < p.n { c[(r0 + 3) * p.n + k0 + 0] = c30 }
        if r0 + 3 < p.m && k0 + 1 < p.n { c[(r0 + 3) * p.n + k0 + 1] = c31 }
        if r0 + 3 < p.m && k0 + 2 < p.n { c[(r0 + 3) * p.n + k0 + 2] = c32 }
        if r0 + 3 < p.m && k0 + 3 < p.n { c[(r0 + 3) * p.n + k0 + 3] = c33 }
    }
);

fn bytes(s: &[f32]) -> &[u8] {
    unsafe { from_raw_parts(s.as_ptr() as *const u8, size_of_val(s)) }
}

fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let mut exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let mant = (b >> 13) & 0x3ff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        exp = 30;
    }
    sign | ((exp as u16) << 10) | mant as u16
}

fn f16_bytes(s: &[f32]) -> Vec<u8> {
    s.iter().flat_map(|v| f16_bits(*v).to_le_bytes()).collect()
}

fn f32_of(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn main() -> Result<(), Box<dyn Error>> {
    let inst = {
        let b = Instance::builder();
        #[cfg(feature = "vulkan")]
        let b = b.try_vulkan().unwrap_or_else(|b| b);
        #[cfg(feature = "hip")]
        let b = b.try_hip().unwrap_or_else(|b| b);
        #[cfg(feature = "cuda")]
        let b = b.cuda();
        #[cfg(feature = "metal")]
        let b = b.metal();
        b.build()
    };
    let adapter = inst
        .request_adapter(AdapterRequest {
            backend: BackendPreference::Auto,
            power: PowerPreference::HighPerformance,
        })
        .ok_or("no GPU adapter")?;
    let info = adapter.info();
    eprintln!("device: {} ({:?})\n", info.name, info.backend);
    let device = adapter.open(DeviceRequest::default())?;

    for (m, k, n, what) in [
        (4096usize, 768usize, 2304usize, "Wqkv/Wi  4096tok"),
        (4096, 768, 768, "Wattn-o  4096tok"),
        (4096, 1152, 768, "Wffn-o   4096tok"),
        (8192, 768, 2304, "Wqkv/Wi  8192tok"),
    ] {
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 17 + 3) % 31) as f32 * 0.125 - 2.0)
            .collect();
        let b: Vec<f32> = (0..k * n)
            .map(|i| ((i * 13 + 7) % 29) as f32 * 0.1 - 1.4)
            .collect();
        let st = BufferUsage::STORAGE | BufferUsage::READBACK;
        let ba = device.create_buffer(BufferDesc {
            size: (m * k * 4) as u64,
            usage: st,
            memory: MemoryUsage::GpuOnly,
        })?;
        let bb = device.create_buffer(BufferDesc {
            size: (k * n * 4) as u64,
            usage: st,
            memory: MemoryUsage::GpuOnly,
        })?;
        let bc = device.create_buffer(BufferDesc {
            size: (m * n * 4) as u64,
            usage: st,
            memory: MemoryUsage::GpuOnly,
        })?;
        device.write_buffer(ba, 0, bytes(&a))?;
        device.write_buffer(bb, 0, bytes(&b))?;

        // f16 copies of the same inputs, for the kernel that reads them half width.
        let ah = f16_bytes(&a);
        let bh = f16_bytes(&b);
        let bah = device.create_buffer(BufferDesc {
            size: ah.len() as u64,
            usage: st,
            memory: MemoryUsage::GpuOnly,
        })?;
        let bbh = device.create_buffer(BufferDesc {
            size: bh.len() as u64,
            usage: st,
            memory: MemoryUsage::GpuOnly,
        })?;
        device.write_buffer(bah, 0, &ah)?;
        device.write_buffer(bbh, 0, &bh)?;

        let runs: [(&ZslShader, u32, &str, bool); 3] = [
            (&TILED, 16, "tiled 1x1", false),
            (&REG, 64, "reg   4x4", false),
            (&REG_F16, 64, "reg   4x4 f16", true),
        ];
        for (shader_src, per_group, label, half) in runs {
            let (desc, entry) = shader_src.for_backend(info.backend)?;
            let shader = device.create_shader(desc)?;
            let pipeline = device.create_compute_pipeline(ComputePipelineDesc {
                shader,
                entry,
                block: [16, 16, 1],
            })?;
            let grid = [
                (n as u32).div_ceil(per_group),
                (m as u32).div_ceil(per_group),
                1,
            ];
            let bind = Bindings {
                buffers: if half {
                    &[bah.index(), bbh.index(), bc.index()]
                } else {
                    &[ba.index(), bb.index(), bc.index()]
                },
                textures: &[],
                images: &[],
                scalars: &[
                    Scalar::U32(m as u32),
                    Scalar::U32(n as u32),
                    Scalar::U32(k as u32),
                ],
            };
            device.dispatch(pipeline, bind, grid)?;
            let reps = 5;
            let t = Instant::now();
            for _ in 0..reps {
                device.dispatch(pipeline, bind, grid)?;
            }
            let ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
            let gf = 2.0 * m as f64 * n as f64 * k as f64 / (ms * 1e6);

            let out = f32_of(&device.read_buffer(bc, 0, (m * n * 4) as u64)?);
            let mut worst = 0.0f64;
            for (row, col) in [
                (0usize, 0usize),
                (m / 3, n / 3),
                (m / 2, n / 2),
                (m - 1, n - 1),
            ] {
                let want: f32 = (0..k).map(|i| a[row * k + i] * b[i * n + col]).sum();
                let got = out[row * n + col];
                let err = ((got - want).abs() / want.abs().max(1.0)) as f64;
                if err > worst {
                    worst = err;
                }
            }
            let bound = if half { 0.05 } else { 0.01 };
            let ok = if worst < bound { "ok" } else { "MISMATCH" };
            eprintln!("  {what}  {label:<14} {ms:7.2} ms {gf:8.1} GFLOP/s  {ok} (err {worst:.1e})");
            device.destroy_pipeline(pipeline);
            device.destroy_shader(shader);
        }
        eprintln!();
        device.destroy_buffer(ba);
        device.destroy_buffer(bb);
        device.destroy_buffer(bc);
        device.destroy_buffer(bah);
        device.destroy_buffer(bbh);
    }
    Ok(())
}
