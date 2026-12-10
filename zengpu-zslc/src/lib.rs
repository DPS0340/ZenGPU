//! ZSL compiler: IR, type checking, passes, SPIR-V / HIP / CUDA / MSL backends.
//!
//! `zengpu-zsl` (proc-macro) calls into here. Runtime code can build IR and lower it directly.

pub mod backend;
pub mod frontend;
pub mod ir;

#[cfg(all(test, feature = "test-all-backends"))]
mod phase_z_tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::env::{temp_dir, var};
    use std::fs::{remove_file, write};
    use std::path::Path;
    use std::process::{Command, id};
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::backend::spirv::graphics_ir::tests::validate;
    use crate::backend::{cuda, hip, msl, spirv};
    use crate::frontend::parser::parse_compute;

    fn spirv_opcodes(words: &[u32]) -> Vec<u32> {
        let mut out = Vec::new();
        let mut at = 5;
        while at < words.len() {
            out.push(words[at] & 0xffff);
            at += (words[at] >> 16).max(1) as usize;
        }
        out
    }

    const TILED_GEMM: &str = r#"
        push Shape { m: u32, n: u32, k: u32 }
        @workgroup_size(16, 16)
        kernel tiled_gemm(a: device buffer<f32>, b: device buffer<f32>, c: device mut buffer<f32>, p: Shape) {
            shared as_tile: array<f32, 256>
            shared bs_tile: array<f32, 256>
            let lx = local_id().x
            let ly = local_id().y
            let row = group_id().y * 16 + ly
            let col = group_id().x * 16 + lx
            let sum: f32 = 0.0
            let tile_count = (p.k + 15) / 16
            for tile in 0..tile_count {
                let ak = tile * 16 + lx
                let bk = tile * 16 + ly
                if row < p.m && ak < p.k {
                    as_tile[ly * 16 + lx] = a[row * p.k + ak]
                } else {
                    as_tile[ly * 16 + lx] = 0.0
                }
                if bk < p.k && col < p.n {
                    bs_tile[ly * 16 + lx] = b[bk * p.n + col]
                } else {
                    bs_tile[ly * 16 + lx] = 0.0
                }
                barrier()
                for q in 0..16 {
                    sum = sum + as_tile[ly * 16 + q] * bs_tile[q * 16 + lx]
                }
                barrier()
            }
            if row < p.m && col < p.n {
                c[row * p.n + col] = sum
            }
        }
    "#;

    const SCATTER_ADD: &str = r#"
        push Scatter { n: u32 }
        @workgroup_size(256)
        kernel scatter_add(idx: device buffer<f32>, val: device buffer<f32>, out: device mut buffer<f32>, p: Scatter, id: global_id) {
            let i = id.x
            if i < p.n {
                atomic_add(out, idx[i], val[i])
            }
        }
    "#;

    const TRIG: &str = r#"
        @workgroup_size(64)
        kernel trig(src: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
            let x = src[id.x]
            out[id.x] = sin(x) + cos(x) + tan(x)
        }
    "#;

    const INVERSE_TRIG: &str = r#"
        @workgroup_size(64)
        kernel arcs(src: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
            let x = src[id.x]
            out[id.x] = asin(x) + acos(x) + atan(x) + atan2(x, 0.5)
        }
    "#;

    const TYPED_BUFFERS: &str = r#"
        @workgroup_size(64)
        kernel typed(src_u: device buffer<u32>, src_i: device buffer<i32>, out_u: device mut buffer<u32>, out_i: device mut buffer<i32>, id: global_id) {
            out_u[id.x] = src_u[id.x]
            out_i[id.x] = src_i[id.x]
        }
    "#;

    const COPY_BF16: &str = r#"
        @workgroup_size(64)
        kernel copy_bf16(src: device buffer<bf16>, out: device mut buffer<bf16>, id: global_id) {
            out[id.x] = src[id.x]
        }
    "#;

    const VEC_COPY: &str = r#"
        push P { n: u32, tail: u32 }
        @workgroup_size(64)
        kernel vec_copy(src: device buffer<u32x4>, out: device mut buffer<u32x4>, words: device buffer<u32>, out_words: device mut buffer<u32>, push: P, id: global_id) {
            if id.x < push.n {
                let v = src[id.x]
                out[id.x] = u32x4(v.w, v.z, v.y + v.x, v.x)
            }
            if id.x < push.tail {
                out_words[push.n * 4 + id.x] = words[push.n * 4 + id.x]
            }
        }
    "#;

    const COPY_F16: &str = r#"
        @workgroup_size(64)
        kernel copy_f16(src: device buffer<f16>, out: device mut buffer<f16>, id: global_id) {
            out[id.x] = src[id.x]
        }
    "#;

    const FINITE_CLASSIFY: &str = r#"
        @workgroup_size(64)
        kernel classify(src: device buffer<f32>, out: device mut buffer<u32>, id: global_id) {
            let x = src[id.x]
            if isfinite(x) {
                out[id.x] = 1
            } else {
                if isnan(x) {
                    out[id.x] = 2
                } else {
                    if isinf(x) { out[id.x] = 3 } else { out[id.x] = 4 }
                }
            }
        }
    "#;

    #[test]
    fn math_builtins_lower_on_all_compute_backends() {
        let module = parse_compute(FINITE_CLASSIFY).expect("parse finite classification");
        let hip_source = hip::lower_compute(&module)
            .expect("lower finite classification to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower finite classification to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower finite classification to MSL")
            .source;
        for source in [&hip_source, &cuda_source, &msl_source] {
            assert!(source.contains("isfinite(x)"));
            assert!(source.contains("isnan(x)"));
            assert!(source.contains("isinf(x)"));
        }
        spirv::lower_compute(&module).expect("lower finite classification to SPIR-V");
        let module = parse_compute(TRIG).expect("parse trigonometry");
        let hip_source = hip::lower_compute(&module)
            .expect("lower trigonometry to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower trigonometry to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower trigonometry to MSL")
            .source;
        assert!(hip_source.contains("sinf(x)"));
        assert!(hip_source.contains("cosf(x)"));
        assert!(hip_source.contains("tanf(x)"));
        assert!(cuda_source.contains("sinf(x)"));
        assert!(cuda_source.contains("cosf(x)"));
        assert!(cuda_source.contains("tanf(x)"));
        assert!(msl_source.contains("sin(x)"));
        assert!(msl_source.contains("cos(x)"));
        assert!(msl_source.contains("tan(x)"));
        spirv::lower_compute(&module).expect("lower trigonometry to SPIR-V");
        let module = parse_compute(INVERSE_TRIG).expect("parse inverse trigonometry");
        let hip_source = hip::lower_compute(&module).expect("HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("CUDA").source;
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        for source in [&hip_source, &cuda_source] {
            for call in ["asinf(x)", "acosf(x)", "atanf(x)", "atan2f(x, "] {
                assert!(source.contains(call), "{call}");
            }
        }
        for call in ["asin(x)", "acos(x)", "atan(x)", "atan2(x, "] {
            assert!(msl_source.contains(call), "{call}");
        }
        spirv::lower_compute(&module).expect("lower inverse trigonometry to SPIR-V");
    }

    #[test]
    fn integer_storage_buffers_lower_on_all_compute_backends() {
        let module = parse_compute(TYPED_BUFFERS).expect("parse typed buffers");
        let hip_source = hip::lower_compute(&module)
            .expect("lower typed buffers to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower typed buffers to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower typed buffers to MSL")
            .source;
        assert!(hip_source.contains("const unsigned int* __restrict__ src_u"));
        assert!(hip_source.contains("const int* __restrict__ src_i"));
        assert!(hip_source.contains("unsigned int* __restrict__ out_u"));
        assert!(hip_source.contains("int* __restrict__ out_i"));
        assert!(cuda_source.contains("const unsigned int* __restrict__ src_u"));
        assert!(cuda_source.contains("const int* __restrict__ src_i"));
        assert!(cuda_source.contains("unsigned int* __restrict__ out_u"));
        assert!(cuda_source.contains("int* __restrict__ out_i"));
        assert!(msl_source.contains("device uint* src_u"));
        assert!(msl_source.contains("device int* src_i"));
        assert!(msl_source.contains("device uint* out_u"));
        assert!(msl_source.contains("device int* out_i"));
        spirv::lower_compute(&module).expect("lower typed buffers to SPIR-V");
    }

    #[test]
    fn u32x4_buffers_lower_on_all_compute_backends() {
        let module = parse_compute(VEC_COPY).expect("parse vec copy");
        let hip_source = hip::lower_compute(&module)
            .expect("lower vec copy to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower vec copy to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower vec copy to MSL")
            .source;
        assert!(hip_source.contains("const uint4* __restrict__ src"));
        assert!(hip_source.contains("uint4* __restrict__ out"));
        assert!(hip_source.contains("uint4(v.w, v.z, (v.y + v.x), v.x)"));
        assert!(cuda_source.contains("const uint4* __restrict__ src"));
        assert!(cuda_source.contains("make_uint4(v.w, v.z, (v.y + v.x), v.x)"));
        assert!(msl_source.contains("device uint4* src"));
        assert!(msl_source.contains("uint4(v.w, v.z, (v.y + v.x), v.x)"));
        spirv::lower_compute(&module).expect("lower vec copy to SPIR-V");
    }

    #[test]
    fn u32x4_arithmetic_is_rejected_at_parse() {
        let err = parse_compute(
            r#"
            @workgroup_size(64)
            kernel k(src: device buffer<u32x4>, out: device mut buffer<u32>, id: global_id) {
                let v = src[id.x]
                out[id.x] = v + 1
            }
        "#,
        )
        .expect_err("vector arithmetic is not supported");
        assert!(err.msg.contains("vector values"), "{}", err.msg);
    }

    #[test]
    fn bf16_buffer_lowers_on_all_compute_backends() {
        let module = parse_compute(COPY_BF16).expect("parse copy_bf16");
        let hip_source = hip::lower_compute(&module)
            .expect("lower copy_bf16 to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower copy_bf16 to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower copy_bf16 to MSL")
            .source;
        for source in [&hip_source, &cuda_source] {
            assert!(source.contains("const unsigned short* __restrict__ src"));
            assert!(source.contains("unsigned short* __restrict__ out"));
            assert!(source.contains("f32_to_bf16(bf16_to_f32(src[zsl_gx]))"));
            assert!(source.contains("__device__ __forceinline__ unsigned short f32_to_bf16"));
            assert!(source.contains("__device__ __forceinline__ float bf16_to_f32"));
        }
        assert!(msl_source.contains("device ushort* src"));
        assert!(msl_source.contains("device ushort* out"));
        assert!(msl_source.contains("f32_to_bf16(bf16_to_f32(src[__zsl_gid.x]))"));
        assert!(msl_source.contains("inline ushort f32_to_bf16"));
        assert!(msl_source.contains("inline float bf16_to_f32"));
        let words = spirv::lower_compute(&module).expect("lower copy_bf16 to SPIR-V");
        let opcodes: Vec<u32> = spirv_opcodes(&words);
        assert!(opcodes.contains(&240) && opcodes.contains(&241));
    }

    #[test]
    fn bf16_hip_round_trip_exact_match_when_gpu_present() {
        let module = parse_compute(COPY_BF16).expect("parse copy_bf16");
        let shader = hip::lower_compute(&module).expect("lower copy_bf16 to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!("skipping HIP bf16 proof: {} not found", hipcc.display());
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_bf16_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_bf16_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
{}
static unsigned short f32_to_bf16_host(float x) {{
    unsigned int bits;
    std::memcpy(&bits, &x, sizeof(bits));
    unsigned int bias = 0x7fffu + ((bits >> 16) & 1u);
    return (unsigned short)((bits + bias) >> 16);
}}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 65536;
    std::vector<unsigned short> src(N), out(N, 0);
    for (unsigned i = 0; i < N; ++i) {{
        float x = (float)i * 0.01f - 300.0f;
        src[i] = f32_to_bf16_host(x);
    }}
    unsigned short *dsrc = nullptr, *dout = nullptr;
    if (hipMalloc(&dsrc, src.size()*sizeof(unsigned short)) != hipSuccess ||
        hipMalloc(&dout, out.size()*sizeof(unsigned short)) != hipSuccess) return 2;
    hipMemcpy(dsrc, src.data(), src.size()*sizeof(unsigned short), hipMemcpyHostToDevice);
    zsl_copy_bf16<<<dim3((N+63)/64), dim3(64)>>>(dsrc, dout);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(out.data(), dout, out.size()*sizeof(unsigned short), hipMemcpyDeviceToHost);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < N; ++i) mismatches += out[i] != src[i];
    std::printf("BF16_EXACT mismatches=%u\n", mismatches);
    hipFree(dsrc); hipFree(dout);
    return mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP bf16 proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP bf16 compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path).output().expect("run HIP copy_bf16");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "HIP copy_bf16 failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP copy_bf16: {}", stdout.trim());
    }

    #[test]
    fn f16_buffer_lowers_on_all_compute_backends() {
        let module = parse_compute(COPY_F16).expect("parse copy_f16");
        let hip_source = hip::lower_compute(&module)
            .expect("lower copy_f16 to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower copy_f16 to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower copy_f16 to MSL")
            .source;
        assert!(!hip_source.contains("#include"));
        assert!(hip_source.contains("const unsigned short* __restrict__ src"));
        assert!(hip_source.contains("unsigned short* __restrict__ out"));
        assert!(hip_source.contains("f32_to_f16(f16_to_f32(src[zsl_gx]))"));
        assert!(cuda_source.contains("#include <cuda_fp16.h>"));
        assert!(cuda_source.contains("const __half* __restrict__ src"));
        assert!(cuda_source.contains("__float2half(__half2float(src[zsl_gx]))"));
        assert!(msl_source.contains("device half* src"));
        assert!(msl_source.contains("half(float(src[__zsl_gid.x]))"));
        let words = spirv::lower_compute(&module).expect("lower copy_f16 to SPIR-V");
        let opcodes: Vec<u32> = spirv_opcodes(&words);
        assert!(opcodes.contains(&240) && opcodes.contains(&241));
    }

    #[test]
    fn f16_hip_round_trip_exact_match_when_gpu_present() {
        let module = parse_compute(COPY_F16).expect("parse copy_f16");
        let shader = hip::lower_compute(&module).expect("lower copy_f16 to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!("skipping HIP f16 proof: {} not found", hipcc.display());
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_f16_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_f16_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 65536;
    std::vector<unsigned short> src(N), out(N, 0);
    for (unsigned i = 0; i < N; ++i) {{
        float x = (float)i * 0.01f - 300.0f;
        _Float16 h = (_Float16)x;
        std::memcpy(&src[i], &h, sizeof(unsigned short));
    }}
    unsigned short *dsrc = nullptr, *dout = nullptr;
    if (hipMalloc(&dsrc, src.size()*sizeof(unsigned short)) != hipSuccess ||
        hipMalloc(&dout, out.size()*sizeof(unsigned short)) != hipSuccess) return 2;
    hipMemcpy(dsrc, src.data(), src.size()*sizeof(unsigned short), hipMemcpyHostToDevice);
    zsl_copy_f16<<<dim3((N+63)/64), dim3(64)>>>(dsrc, dout);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(out.data(), dout, out.size()*sizeof(unsigned short), hipMemcpyDeviceToHost);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < N; ++i) mismatches += out[i] != src[i];
    std::printf("F16_EXACT mismatches=%u\n", mismatches);
    hipFree(dsrc); hipFree(dout);
    return mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP f16 proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP f16 compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path).output().expect("run HIP copy_f16");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "HIP copy_f16 failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP copy_f16: {}", stdout.trim());
    }

    const MUL_ADD_F32: &str = r#"
        @workgroup_size(64)
        kernel fma3(a: device buffer<f32>, b: device buffer<f32>, c: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
            out[id.x] = mul_add_f32(a[id.x], b[id.x], c[id.x])
        }
    "#;

    const SUBGROUP_QUERY: &str = r#"
        @workgroup_size(256)
        kernel query(
            out_size: device mut buffer<u32>,
            out_id: device mut buffer<u32>,
            out_lane: device mut buffer<u32>,
            id: global_id,
        ) {
            out_size[id.x] = subgroup_size()
            out_id[id.x] = subgroup_id()
            out_lane[id.x] = subgroup_local_id()
        }
    "#;

    const SUBGROUP_VOTE: &str = r#"
        push P { n: u32 }
        @workgroup_size(256)
        kernel vote(
            out_any: device mut buffer<u32>,
            out_all: device mut buffer<u32>,
            p: P,
            id: global_id,
        ) {
            if group_id().x < p.n {
                out_any[id.x] = u32(subgroup_any(subgroup_local_id() < 1u32))
                out_all[id.x] = u32(subgroup_all(subgroup_local_id() < 1u32))
            }
        }
    "#;

    const SUBGROUP_BALLOT: &str = r#"
        @workgroup_size(256)
        kernel ballot(out: device mut buffer<u32>, id: global_id) {
            subgroup_ballot(id.x < 10u32)
        }
    "#;

    const SUBGROUP_EXCHANGE: &str = r#"
        push P { n: u32 }
        @workgroup_size(256)
        kernel exchange(
            out_broadcast: device mut buffer<f32>,
            out_shuffle: device mut buffer<f32>,
            out_xor: device mut buffer<f32>,
            out_up: device mut buffer<f32>,
            out_down: device mut buffer<f32>,
            p: P,
            id: global_id,
        ) {
            if group_id().x < p.n {
                let value = id.x * 1.0
                out_broadcast[id.x] = subgroup_broadcast(value, 0u32)
                out_shuffle[id.x] = subgroup_shuffle(value, 1u32)
                out_xor[id.x] = subgroup_shuffle_xor(value, 1u32)
                out_up[id.x] = subgroup_shuffle_up(value, 1u32)
                out_down[id.x] = subgroup_shuffle_down(value, 1u32)
            }
        }
    "#;

    #[cfg(unix)]
    const SUBGROUP_SHUFFLE_XOR: &str = r#"
        @workgroup_size(256)
        kernel shuffle_xor(out: device mut buffer<f32>, id: global_id) {
            out[id.x] = subgroup_shuffle_xor(id.x * 1.0, 1u32)
        }
    "#;

    const SUBGROUP_ARITHMETIC: &str = r#"
        push P { n: u32 }
        @workgroup_size(256)
        kernel subgroup_arithmetic(
            src_f: device buffer<f32>,
            src_u: device buffer<u32>,
            out_f: device mut buffer<f32>,
            out_u: device mut buffer<u32>,
            p: P,
            id: global_id,
        ) {
            if group_id().x < p.n {
                let f = src_f[id.x]
                let u = src_u[id.x]
                out_f[id.x] = subgroup_reduce_add(f)
                out_f[id.x] = subgroup_reduce_min(f)
                out_f[id.x] = subgroup_reduce_max(f)
                out_f[id.x] = subgroup_scan_inclusive_add(f)
                out_f[id.x] = subgroup_scan_exclusive_add(f)
                out_u[id.x] = subgroup_reduce_add(u)
                out_u[id.x] = subgroup_reduce_min(u)
                out_u[id.x] = subgroup_reduce_max(u)
                out_u[id.x] = subgroup_reduce_and(u)
                out_u[id.x] = subgroup_reduce_or(u)
                out_u[id.x] = subgroup_scan_inclusive_add(u)
                out_u[id.x] = subgroup_scan_exclusive_add(u)
            }
        }
    "#;

    const SUBGROUP_ARITHMETIC_PROOF: &str = r#"
        @workgroup_size(256)
        kernel subgroup_arithmetic_proof(
            out_reduce_add: device mut buffer<u32>,
            out_scan_inclusive: device mut buffer<u32>,
            out_scan_exclusive: device mut buffer<u32>,
            out_reduce_min: device mut buffer<u32>,
            out_reduce_max: device mut buffer<u32>,
            id: global_id,
        ) {
            out_reduce_add[id.x] = subgroup_reduce_add(1u32)
            out_scan_inclusive[id.x] = subgroup_scan_inclusive_add(1u32)
            out_scan_exclusive[id.x] = subgroup_scan_exclusive_add(1u32)
            out_reduce_min[id.x] = subgroup_reduce_min(subgroup_local_id())
            out_reduce_max[id.x] = subgroup_reduce_max(subgroup_local_id())
        }
    "#;

    const WORKGROUP_REDUCE: &str = r#"
        push P { n: u32 }
        @workgroup_size(256)
        kernel workgroup_reduce(
            src: device buffer<f32>,
            out_add: device mut buffer<f32>,
            out_min: device mut buffer<f32>,
            out_max: device mut buffer<f32>,
            p: P,
            id: global_id,
        ) {
            if group_id().x < p.n {
                let value = src[id.x]
                out_add[id.x] = workgroup_reduce_add(value)
                out_min[id.x] = workgroup_reduce_min(value)
                out_max[id.x] = workgroup_reduce_max(value)
            }
        }
    "#;

    const WORKGROUP_REDUCE_PROOF: &str = r#"
        @workgroup_size(256)
        kernel workgroup_reduce_proof(
            out_add: device mut buffer<f32>,
            out_min: device mut buffer<f32>,
            out_max: device mut buffer<f32>,
            id: global_id,
        ) {
            out_add[id.x] = workgroup_reduce_add(1.0)
            let lane = local_id().x * 1.0
            out_min[id.x] = workgroup_reduce_min(lane)
            out_max[id.x] = workgroup_reduce_max(lane)
        }
    "#;

    #[test]
    fn subgroup_queries_lower_on_all_compute_backends() {
        let module = parse_compute(SUBGROUP_QUERY).expect("parse query");
        let hip_source = hip::lower_compute(&module)
            .expect("lower query to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower query to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower query to MSL")
            .source;
        assert!(hip_source.contains("((unsigned int)warpSize)"));
        assert!(hip_source.contains("(threadIdx.x / warpSize)"));
        assert!(hip_source.contains("__lane_id()"));
        assert!(cuda_source.contains("((unsigned int)warpSize)"));
        assert!(cuda_source.contains("(threadIdx.x / warpSize)"));
        assert!(cuda_source.contains("(threadIdx.x % warpSize)"));
        assert!(msl_source.contains("uint __zsl_simd_size [[threads_per_simdgroup]]"));
        assert!(msl_source.contains("uint __zsl_simd_group [[simdgroup_index_in_threadgroup]]"));
        assert!(msl_source.contains("uint __zsl_simd_lane [[thread_index_in_simdgroup]]"));
        assert!(msl_source.contains("out_size[__zsl_gid.x] = __zsl_simd_size"));
        assert!(msl_source.contains("out_id[__zsl_gid.x] = __zsl_simd_group"));
        assert!(msl_source.contains("out_lane[__zsl_gid.x] = __zsl_simd_lane"));
        spirv::lower_compute(&module).expect("lower query to SPIR-V");
    }

    #[test]
    fn subgroup_any_and_all_lower_on_all_compute_backends() {
        let module = parse_compute(SUBGROUP_VOTE).expect("parse vote");
        let hip_source = hip::lower_compute(&module)
            .expect("lower vote to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower vote to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower vote to MSL")
            .source;
        assert!(hip_source.contains("__any("));
        assert!(hip_source.contains("__all("));
        assert!(cuda_source.contains("__any_sync("));
        assert!(cuda_source.contains("__all_sync("));
        assert!(msl_source.contains("simd_any("));
        assert!(msl_source.contains("simd_all("));
        spirv::lower_compute(&module).expect("lower vote to SPIR-V");
    }

    #[test]
    fn subgroup_ballot_lowers_on_every_backend() {
        let module = parse_compute(SUBGROUP_BALLOT).expect("parse ballot");
        assert!(
            hip::lower_compute(&module)
                .expect("HIP")
                .source
                .contains("zsl_ballot(")
        );
        assert!(
            cuda::lower_compute(&module)
                .expect("CUDA")
                .source
                .contains("zsl_ballot(")
        );
        assert!(
            msl::lower_compute(&module)
                .expect("MSL")
                .source
                .contains("zsl_ballot(")
        );
        spirv::lower_compute(&module).expect("lower ballot to SPIR-V");
    }

    #[test]
    fn subgroup_data_exchange_lowers_on_all_compute_backends() {
        let module = parse_compute(SUBGROUP_EXCHANGE).expect("parse subgroup exchange");
        let hip_source = hip::lower_compute(&module)
            .expect("lower subgroup exchange to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower subgroup exchange to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower subgroup exchange to MSL")
            .source;
        assert!(hip_source.contains("__shfl("));
        assert!(hip_source.contains("__shfl_xor("));
        assert!(hip_source.contains("__shfl_up("));
        assert!(hip_source.contains("__shfl_down("));
        assert!(cuda_source.contains("__shfl_sync("));
        assert!(cuda_source.contains("__shfl_xor_sync("));
        assert!(cuda_source.contains("__shfl_up_sync("));
        assert!(cuda_source.contains("__shfl_down_sync("));
        assert!(msl_source.contains("simd_broadcast("));
        assert!(msl_source.contains("simd_shuffle("));
        assert!(msl_source.contains("simd_shuffle_xor("));
        assert!(msl_source.contains("simd_shuffle_up("));
        assert!(msl_source.contains("simd_shuffle_down("));
        spirv::lower_compute(&module).expect("lower subgroup exchange to SPIR-V");
    }

    #[test]
    fn subgroup_arithmetic_lowers_on_all_compute_backends() {
        let module = parse_compute(SUBGROUP_ARITHMETIC).expect("parse subgroup arithmetic");
        let hip_source = hip::lower_compute(&module)
            .expect("lower subgroup arithmetic to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower subgroup arithmetic to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower subgroup arithmetic to MSL")
            .source;
        assert!(hip_source.contains("auto __zsl_o = __shfl_xor(__zsl_v, __zsl_off)"));
        assert!(hip_source.contains("auto __zsl_o = __shfl_up(__zsl_v, __zsl_off)"));
        assert!(hip_source.contains("fminf(__zsl_v, __zsl_o)"));
        assert!(hip_source.contains("(__zsl_v & __zsl_o)"));
        assert!(hip_source.contains("__zsl_excl = 0.0f"));
        assert!(hip_source.contains("__zsl_excl = 0u"));
        assert!(cuda_source.contains("zsl_sg_xor_reduce("));
        assert!(cuda_source.contains("zsl_sg_scan_incl_add("));
        assert!(cuda_source.contains("zsl_sg_scan_excl_add("));
        assert!(!cuda_source.contains("({"), "CUDA statement expression");
        assert!(msl_source.contains("simd_sum("));
        assert!(msl_source.contains("simd_min("));
        assert!(msl_source.contains("simd_max("));
        assert!(msl_source.contains("simd_and("));
        assert!(msl_source.contains("simd_or("));
        assert!(msl_source.contains("simd_prefix_inclusive_sum("));
        assert!(msl_source.contains("simd_prefix_exclusive_sum("));
        spirv::lower_compute(&module).expect("lower subgroup arithmetic to SPIR-V");
    }

    #[test]
    fn workgroup_reduce_lowers_on_all_compute_backends() {
        let module = parse_compute(WORKGROUP_REDUCE).expect("parse workgroup reduce");
        let hip_source = hip::lower_compute(&module)
            .expect("lower workgroup reduce to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower workgroup reduce to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower workgroup reduce to MSL")
            .source;
        assert!(hip_source.contains("__shared__ float __zsl_wg_reduce_f32[256]"));
        assert!(hip_source.contains("fminf(__zsl_v, __zsl_o)"));
        assert!(hip_source.contains("fmaxf(__zsl_v, __zsl_o)"));
        assert!(hip_source.contains("__zsl_s[0]"));
        assert!(cuda_source.contains("__shared__ float __zsl_wg_reduce_f32[256]"));
        assert!(cuda_source.contains("zsl_wg_reduce(__zsl_wg_reduce_f32, 256u, "));
        assert!(cuda_source.contains("__syncthreads()"));
        assert!(msl_source.contains("threadgroup float __zsl_wg_reduce_f32[256]"));
        assert!(
            msl_source.contains("zsl_wg_reduce<1, float>(__zsl_wg_reduce_f32, __zsl_lid.x, 256u, ")
        );
        assert!(
            msl_source.contains("zsl_wg_reduce<2, float>(__zsl_wg_reduce_f32, __zsl_lid.x, 256u, ")
        );
        assert!(!msl_source.contains("({"));
        assert!(msl_source.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"));
        spirv::lower_compute(&module).expect("lower workgroup reduce to SPIR-V");
    }

    #[test]
    fn workgroup_reduce_rejects_non_power_of_two_workgroups() {
        let source = r#"
            @workgroup_size(48)
            kernel bad(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = workgroup_reduce_add(1.0)
            }
        "#;
        let module = parse_compute(source).expect("parse non-power-of-two workgroup reduce");
        let expected = "workgroup_reduce_* requires a power-of-two workgroup thread count, got 48";
        assert!(
            hip::lower_compute(&module)
                .err()
                .expect("HIP must reject")
                .message
                .contains(expected)
        );
        assert!(
            cuda::lower_compute(&module)
                .err()
                .expect("CUDA must reject")
                .message
                .contains(expected)
        );
        assert!(
            msl::lower_compute(&module)
                .err()
                .expect("MSL must reject")
                .message
                .contains(expected)
        );
        assert!(
            spirv::lower_compute(&module)
                .expect_err("SPIR-V must reject")
                .message
                .contains(expected)
        );
    }

    #[test]
    fn mixed_sign_int_uint_ops_cast_u32_operand_on_hip_and_cuda() {
        let source = r#"
            @workgroup_size(64)
            kernel mixed(a: device buffer<i32>, b: device buffer<u32>, out: device mut buffer<i32>, id: global_id) {
                out[id.x] = a[id.x] + b[id.x]
                if a[id.x] < b[id.x] {
                    out[id.x] = a[id.x] - b[id.x]
                }
                if b[id.x] >= a[id.x] {
                    out[id.x] = a[id.x] * b[id.x]
                }
            }
        "#;
        let module = parse_compute(source).expect("parse mixed-sign kernel");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        for src in [&hip_source, &cuda_source] {
            assert!(src.contains("(a[zsl_gx] + ((int)(b[zsl_gx])))"));
            assert!(src.contains("(a[zsl_gx] < ((int)(b[zsl_gx])))"));
            assert!(src.contains("(((int)(b[zsl_gx])) >= a[zsl_gx])"));
            assert!(!src.contains("(a[zsl_gx] + b[zsl_gx])"));
        }
        spirv::lower_compute(&module).expect("lower to SPIR-V");
    }

    #[test]
    fn global_id_y_and_z_declared_for_one_dimensional_workgroups() {
        let source = r#"
            @workgroup_size(64)
            kernel ids(out: device mut buffer<u32>, id: global_id) {
                out[id.x] = id.y + id.z
            }
        "#;
        let module = parse_compute(source).expect("parse global_id kernel");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        for src in [&hip_source, &cuda_source] {
            assert!(src.contains("unsigned int zsl_gy = blockIdx.y * blockDim.y + threadIdx.y;"));
            assert!(src.contains("unsigned int zsl_gz = blockIdx.z * blockDim.z + threadIdx.z;"));
            assert!(src.contains("(zsl_gy + zsl_gz)"));
        }
    }

    #[test]
    fn user_locals_named_like_global_ids_do_not_collide() {
        let source = r#"
            @workgroup_size(64)
            kernel ids(out: device mut buffer<u32>, id: global_id) {
                let gy = id.x
                out[gy] = gy
            }
        "#;
        let module = parse_compute(source).expect("parse kernel");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        for src in [&hip_source, &cuda_source] {
            assert_eq!(src.matches("unsigned int gy =").count(), 1);
            assert!(src.contains("unsigned int zsl_gy ="));
        }
    }

    #[test]
    fn subgroup_and_workgroup_templates_do_not_capture_user_locals() {
        let source = r#"
            @workgroup_size(64)
            kernel shadow(src: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
                let v = src[id.x]
                let o = src[id.x] + 1.0
                let off = v * o
                out[id.x] = subgroup_reduce_add(v + o)
                out[id.x] = subgroup_scan_inclusive_add(off)
                out[id.x] = workgroup_reduce_add(v)
            }
        "#;
        let module = parse_compute(source).expect("parse shadowing kernel");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        assert!(hip_source.contains("auto __zsl_v = (v + o);"));
        assert!(hip_source.contains("auto __zsl_v = off;"));
        assert!(hip_source.contains("__zsl_s[threadIdx.x] = (float)(v);"));
        assert!(cuda_source.contains("zsl_sg_xor_reduce((v + o), ZslAddOp())"));
        assert!(cuda_source.contains("zsl_sg_scan_incl_add(off)"));
        assert!(cuda_source.contains("zsl_wg_reduce(__zsl_wg_reduce_f32, 64u, v, ZslAddOp())"));
        for src in [&hip_source, &cuda_source] {
            assert!(!src.contains("auto v ="));
            assert!(!src.contains("auto o ="));
            assert!(!src.contains("auto off ="));
        }
        spirv::lower_compute(&module).expect("lower to SPIR-V");
    }

    #[test]
    fn non_finite_f32_literals_use_builtin_constants() {
        use crate::ir::node::{IrExpr, IrStmt};

        let source = r#"
            @workgroup_size(64)
            kernel fill(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = 0.0
            }
        "#;
        let cases = [
            (f32::NAN, "__builtin_nanf(\"\")", "NAN"),
            (f32::INFINITY, "__builtin_inff()", "INFINITY"),
            (f32::NEG_INFINITY, "(-__builtin_inff())", "(-INFINITY)"),
        ];
        for (value, expected, msl_expected) in cases {
            let mut module = parse_compute(source).expect("parse fill kernel");
            let IrStmt::AssignBuffer { value: slot, .. } = &mut module.entry.body[0] else {
                panic!("expected a buffer store as the first statement");
            };
            *slot = IrExpr::LitF32(value);
            let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
            let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
            assert!(hip_source.contains(expected), "HIP: {hip_source}");
            assert!(cuda_source.contains(expected), "CUDA: {cuda_source}");
            let msl_source = msl::lower_compute(&module).expect("lower to MSL").source;
            assert!(msl_source.contains(msl_expected), "MSL: {msl_source}");
            assert!(!hip_source.contains("inff") || expected.contains("inff"));
            assert!(!hip_source.contains("NaNf"));
        }
    }

    /// Shuffles and broadcasts keep the value's type; i32 arithmetic with a u32 literal stays
    /// signed on MSL (C++ would make it unsigned).
    #[test]
    fn integer_shuffles_and_mixed_sign_arithmetic() {
        let source = r#"
            @workgroup_size(32)
            kernel mixed(src: device buffer<i32>, out: device mut buffer<u32>, id: global_id) {
                let x = src[id.x]
                let v = subgroup_shuffle(bitcast_u32(x), 1u)
                out[id.x] = v + select(x - 1 < 0, 1u, 0u)
            }
        "#;
        let module = parse_compute(source).expect("parse");
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        assert!(
            msl_source.contains("uint v = simd_shuffle("),
            "{msl_source}"
        );
        assert!(msl_source.contains("(x - int(1u))"), "{msl_source}");
        spirv::lower_compute(&module).expect("SPIR-V");
        hip::lower_compute(&module).expect("HIP");
        cuda::lower_compute(&module).expect("CUDA");
    }

    /// `abs`, `min`, `max` and `clamp` take their operands' type. Mixed operands convert as in
    /// arithmetic: f32 if any is f32, else i32 if any is i32.
    #[test]
    fn integer_abs_min_max_clamp_lower_on_all_backends() {
        let source = r#"
            @workgroup_size(64)
            kernel int_minmax(src: device buffer<i32>, u: device buffer<u32>, out: device mut buffer<i32>, uo: device mut buffer<u32>, id: global_id) {
                let x = src[id.x]
                let m = max(u[id.x], 7u)
                out[id.x] = clamp(abs(x), -5, 5) + min(x, 3)
                uo[id.x] = min(m, u[0])
            }
        "#;
        let module = parse_compute(source).expect("parse integer min/max kernel");
        for c_like in [
            hip::lower_compute(&module).expect("HIP").source,
            cuda::lower_compute(&module).expect("CUDA").source,
        ] {
            assert!(c_like.contains("abs(((int)("), "{c_like}");
            assert!(c_like.contains("unsigned int m = max("), "{c_like}");
            let body: String = c_like
                .lines()
                .filter(|l| l.contains("out[") || l.contains(" m = "))
                .collect();
            assert!(!body.contains("fminf") && !body.contains("fabsf"), "{body}");
        }
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        assert!(msl_source.contains("uint m = max("), "{msl_source}");
        assert!(msl_source.contains("clamp(abs(x), int("), "{msl_source}");
        spirv::lower_compute(&module).expect("SPIR-V");
    }

    #[test]
    fn workgroup_reduce_rejects_multi_dimensional_workgroups() {
        let source = r#"
            @workgroup_size(16, 4)
            kernel wg2d(out: device mut buffer<f32>, id: global_id) {
                out[id.x] = workgroup_reduce_add(1.0)
            }
        "#;
        let module = parse_compute(source).expect("parse 2D workgroup reduce");
        let expected = "workgroup_reduce_* requires a 1D workgroup";
        assert!(
            hip::lower_compute(&module)
                .err()
                .expect("HIP must reject")
                .message
                .contains(expected)
        );
        assert!(
            cuda::lower_compute(&module)
                .err()
                .expect("CUDA must reject")
                .message
                .contains(expected)
        );
        assert!(
            spirv::lower_compute(&module)
                .expect_err("SPIR-V must reject")
                .message
                .contains(expected)
        );
    }

    const DOT4: &str = r#"
        @workgroup_size(64)
        kernel dot4(x: device buffer<i32>, y: device buffer<u32>, out_i: device mut buffer<i32>, out_iu: device mut buffer<i32>, out_u: device mut buffer<u32>, id: global_id) {
            out_i[id.x] = dot4_i8(x[id.x], x[id.x], 0)
            out_iu[id.x] = dot4_iu8(x[id.x], y[id.x], 0)
            out_u[id.x] = dot4_u8(y[id.x], y[id.x], 0u32)
        }
    "#;

    #[test]
    fn dot4_lowers_on_all_compute_backends() {
        let module = parse_compute(DOT4).expect("parse dot4");
        let hip_source = hip::lower_compute(&module)
            .expect("lower dot4 to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower dot4 to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower dot4 to MSL")
            .source;
        assert!(hip_source.contains("zsl_dot4_i8("));
        assert!(hip_source.contains("zsl_dot4_iu8("));
        assert!(hip_source.contains("zsl_dot4_u8("));
        assert!(cuda_source.contains("__dp4a("));
        assert!(msl_source.contains("zsl_dot4("));
        spirv::lower_compute(&module).expect("lower dot4 to SPIR-V");
    }

    const BITCAST_PACK: &str = r#"
        @workgroup_size(64)
        kernel bitcast_pack(x: device buffer<u32>, y: device buffer<f32>, out_f: device mut buffer<f32>, out_u: device mut buffer<u32>, out_i: device mut buffer<i32>, out_b: device mut buffer<u32>, out_s: device mut buffer<i32>, id: global_id) {
            out_f[id.x] = bitcast_f32(x[id.x]) + f16_lo(x[id.x]) + f16_hi(x[id.x])
            out_u[id.x] = pack_f16x2(y[id.x], y[id.x]) + byte(x[id.x], id.x)
            out_i[id.x] = bitcast_i32(x[id.x])
            out_b[id.x] = bitcast_u32(y[id.x]) + bitcast_u32(out_i[id.x])
            out_s[id.x] = sbyte(x[id.x], 3)
        }
    "#;

    #[test]
    fn bitcast_pack_lowers_on_all_compute_backends() {
        let module = parse_compute(BITCAST_PACK).expect("parse bitcast_pack");
        let hip_source = hip::lower_compute(&module)
            .expect("lower bitcast_pack to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower bitcast_pack to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower bitcast_pack to MSL")
            .source;
        for name in [
            "zsl_f16_lo(",
            "zsl_f16_hi(",
            "zsl_pack_f16x2(",
            "zsl_bitcast_f32(",
            "zsl_bitcast_i32(",
            "zsl_byte(",
            "zsl_sbyte(",
        ] {
            assert!(hip_source.contains(name), "HIP missing {name}");
            assert!(cuda_source.contains(name), "CUDA missing {name}");
            assert!(msl_source.contains(name), "MSL missing {name}");
        }
        spirv::lower_compute(&module).expect("lower bitcast_pack to SPIR-V");
    }

    /// Every integer atomic, as statements and as `let` values, on u32 and i32 buffers.
    const INT_ATOMICS: &str = r#"
        @workgroup_size(64)
        kernel int_atomics(words: device mut buffer<u32>, signed: device mut buffer<i32>, out: device mut buffer<u32>, id: global_id) {
            let i = id.x
            atomic_min(words, 0u, i)
            atomic_max(words, 1u, i)
            atomic_and(words, 2u, i)
            atomic_or(words, 3u, i)
            let was = atomic_exchange(words, 4u, i)
            let seen = atomic_compare_exchange(words, 5u, 0u, i)
            atomic_min(signed, 0u, i32(i))
            atomic_max(signed, 1u, i32(i))
            let sw = atomic_compare_exchange(signed, 2u, i32(0u), i32(i))
            out[i] = was + seen + u32(sw)
        }
    "#;

    #[test]
    fn integer_atomics_lower_on_all_compute_backends() {
        let module = parse_compute(INT_ATOMICS).expect("parse int_atomics");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        let msl_source = msl::lower_compute(&module).expect("lower to MSL").source;
        for name in [
            "atomicMin(&words[",
            "atomicMax(&signed_[",
            "atomicAnd(&words[",
            "atomicOr(&words[",
            "atomicExch(&words[",
            "atomicCAS(&words[",
            "atomicCAS(&signed_[",
        ] {
            assert!(hip_source.contains(name), "HIP missing {name}");
            assert!(cuda_source.contains(name), "CUDA missing {name}");
        }
        for name in [
            "atomic_fetch_min_explicit(&words[",
            "atomic_fetch_max_explicit(&signed_[",
            "atomic_fetch_and_explicit(&words[",
            "atomic_fetch_or_explicit(&words[",
            "atomic_exchange_explicit(&words[",
            "atomic_compare_exchange_weak_explicit(&words[",
            "atomic_compare_exchange_weak_explicit(&signed_[",
        ] {
            assert!(msl_source.contains(name), "MSL missing {name}");
        }
        assert!(
            msl_source.contains("zsl_cmp"),
            "MSL CAS retries spurious failures"
        );

        let words = spirv::lower_compute(&module).expect("lower to SPIR-V");
        let ops = spirv_opcodes(&words);
        // U/S min, U/S max, and, or, exchange, compare-exchange.
        for opcode in [237, 236, 239, 238, 240, 241, 229, 230] {
            assert!(ops.contains(&opcode), "SPIR-V missing opcode {opcode}");
        }
        validate(&words);
    }

    /// Packed visibility-style values and every u64 atomic.
    const U64_ATOMICS: &str = r#"
        @workgroup_size(64)
        kernel u64_atomics(vis: device mut buffer<u64>, out: device mut buffer<u64>, id: global_id) {
            let packed = (u64(id.y) << 32) | u64(id.x)
            let was = atomic_max(vis, id.x, packed)
            let lo = atomic_min(vis, 1, packed)
            let sum = atomic_add(vis, 2, 1u64)
            let ored = atomic_or(vis, 3, 1u64 << 40)
            let anded = atomic_and(vis, 4, ~0u64)
            let swapped = atomic_exchange(vis, 5, 0u64)
            let cas = atomic_compare_exchange(vis, 6, 0u64, packed)
            out[id.x] = was + lo + sum + ored + anded + swapped + cas
        }
    "#;

    #[test]
    fn u64_atomics_lower_on_all_compute_backends() {
        let module = parse_compute(U64_ATOMICS).expect("parse u64_atomics");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        for name in [
            "atomicMax(&vis[",
            "atomicMin(&vis[",
            "atomicAdd(&vis[",
            "atomicOr(&vis[",
            "atomicAnd(&vis[",
            "atomicExch(&vis[",
            "atomicCAS(&vis[",
        ] {
            assert!(hip_source.contains(name), "HIP missing {name}");
            assert!(cuda_source.contains(name), "CUDA missing {name}");
        }
        assert!(
            cuda_source.contains("unsigned long long* __restrict__ vis"),
            "{cuda_source}"
        );
        assert!(
            hip_source.contains("unsigned long long* __restrict__ vis"),
            "{hip_source}"
        );
        assert!(cuda_source.contains("18446744073709551615ull"));
        let words = spirv::lower_compute(&module).expect("lower to SPIR-V");
        validate(&words);
    }

    #[test]
    fn u64_max_and_min_lower_on_msl() {
        let src = r#"
            @workgroup_size(64)
            kernel u64_max(vis: device mut buffer<u64>, id: global_id) {
                atomic_max(vis, id.x, (u64(id.y) << 32) | u64(id.x))
                atomic_min(vis, 0, 3u64)
            }
        "#;
        let module = parse_compute(src).expect("parse u64_max");
        let msl_source = msl::lower_compute(&module).expect("lower to MSL").source;
        assert!(
            msl_source.contains("device atomic_ulong* vis"),
            "{msl_source}"
        );
        assert!(msl_source.contains("atomic_max_explicit(&vis["));
        assert!(msl_source.contains("atomic_min_explicit(&vis["));
    }

    /// Metal has no 64-bit and, or, add, exchange or compare-exchange, so MSL refuses them.
    #[test]
    fn u64_and_is_refused_on_msl() {
        let src = r#"
            @workgroup_size(64)
            kernel u64_and(vis: device mut buffer<u64>, id: global_id) {
                atomic_and(vis, id.x, 1u64)
            }
        "#;
        let module = parse_compute(src).expect("parse u64_and");
        let err = msl::lower_compute(&module).err().expect("MSL must refuse");
        assert!(
            err.message.contains("atomic_max and atomic_min"),
            "got: {err}"
        );
    }

    /// Counts are masked to the width on every backend. A literal shifted into a u64 store is a
    /// u64 shift.
    #[test]
    fn shift_counts_mask_to_the_width_on_every_backend() {
        let src = r#"
            @workgroup_size(64)
            kernel k(x: device mut buffer<u32>, wide: device mut buffer<u64>, id: global_id) {
                let v = x[id.x]
                x[id.x] = (v << 33) | (v >> 33)
                wide[id.x] = 1 << 40
            }
        "#;
        let module = parse_compute(src).expect("parse");
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        let hip_source = hip::lower_compute(&module).expect("HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("CUDA").source;
        for (name, source) in [
            ("MSL", &msl_source),
            ("HIP", &hip_source),
            ("CUDA", &cuda_source),
        ] {
            assert!(
                source.contains("& 31)"),
                "{name} misses the u32 mask:\n{source}"
            );
            assert!(
                source.contains("& 63)"),
                "{name} misses the u64 mask:\n{source}"
            );
        }
        assert!(msl_source.contains("1ul << (40u & 63)"), "{msl_source}");
        let words = spirv::lower_compute(&module).expect("SPIR-V");
        validate(&words);
        let ops = spirv_opcodes(&words);
        assert!(ops.contains(&199), "SPIR-V masks with OpBitwiseAnd");
        assert!(ops.contains(&196), "SPIR-V shift left");
    }

    #[test]
    fn atomic_min_rejects_f32_buffers_at_parse() {
        let src = r#"
            @workgroup_size(1)
            kernel bad(x: device mut buffer<f32>) {
                atomic_min(x, 0u, 1.0)
            }
        "#;
        assert!(parse_compute(src).is_err());
    }

    /// `view` over an f16 shared array: u32x4 stores, f16 loads from the base after the barrier.
    const VIEW_MMA: &str = r#"
        @workgroup_size(32)
        kernel view_mma(a: device buffer<u32x4>, b: device buffer<u32x4>, c: device buffer<f32>, out: device mut buffer<f32>) {
            shared sa: array<f16, 256>
            shared sb: array<f16, 256>
            view sa4: array<u32x4> = sa
            view sb4: array<u32x4> = sb
            let lane = local_id().x
            sa4[lane] = a[lane]
            sb4[lane] = b[lane]
            barrier()
            let fa: frag<f16, 16, 16, a> = frag_load_a(sa, 0, 16)
            let fb: frag<f16, 16, 16, b> = frag_load_b_t(sb, 0, 16)
            let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
            let done: frag<f32, 16, 16, acc> = mma(fa, fb, acc)
            frag_store(out, 0, 16, done)
        }
    "#;

    #[test]
    fn shared_views_lower_on_all_compute_backends() {
        let module = parse_compute(VIEW_MMA).expect("parse view_mma");
        let hip_source = hip::lower_compute(&module)
            .expect("lower view_mma to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower view_mma to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower view_mma to MSL")
            .source;
        assert!(hip_source.contains("__align__(16) unsigned short sa["));
        assert!(hip_source.contains("uint4* sa4 = reinterpret_cast<uint4*>(sa);"));
        assert!(cuda_source.contains("uint4* sa4 = reinterpret_cast<uint4*>(sa);"));
        assert!(msl_source.contains("threadgroup uint4* sa4 = (threadgroup uint4*)sa;"));
        spirv::lower_compute(&module).expect("lower view_mma to SPIR-V");
    }

    /// An f32 view reuses f16 staging memory for an f32 accumulator store.
    const VIEW_F32: &str = r#"
        @workgroup_size(32)
        kernel view_f32(a: device buffer<f16>, out: device mut buffer<f32>) {
            shared sa: array<f16, 512>
            view sc: array<f32> = sa
            let lane = local_id().x
            let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
            let fb: frag<f16, 16, 16, b> = frag_load_b_t(a, 0, 16)
            let d: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())
            frag_store(sc, 0, 16, d)
            barrier()
            out[lane] = sc[lane]
        }
    "#;

    #[test]
    fn f32_views_lower_on_all_compute_backends() {
        let module = parse_compute(VIEW_F32).expect("parse view_f32");
        let hip_source = hip::lower_compute(&module).expect("HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("CUDA").source;
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        assert!(hip_source.contains("float* sc = reinterpret_cast<float*>(sa);"));
        assert!(cuda_source.contains("float* sc = reinterpret_cast<float*>(sa);"));
        assert!(msl_source.contains("threadgroup float* sc = (threadgroup float*)sa;"));
        spirv::lower_compute(&module).expect("lower view_f32 to SPIR-V");
    }

    const FRAG_MMA: &str = r#"
        @workgroup_size(32)
        kernel frag_mma(a: device buffer<f16>, b: device buffer<f16>, c: device buffer<f32>, out: device mut buffer<f32>, id: global_id) {
            let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
            let fb: frag<f16, 16, 16, b> = frag_load_b(b, 0, 16)
            let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
            let d = mma(fa, fb, acc)
            frag_store(out, 0, 16, d)
        }
    "#;

    const FRAG_FN: &str = r#"
        fn mma_step(x: frag<f16, 16, 16, a>, w: frag<f16, 16, 16, b>, out dst: frag<f32, 16, 16, acc>) {
            dst = mma(x, w, dst)
        }
        @workgroup_size(32)
        kernel frag_fn(a: device buffer<f16>, b: device buffer<f16>, c: device mut buffer<f32>, id: global_id) {
            let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
            let fb: frag<f16, 16, 16, b> = frag_load_b(b, 0, 16)
            let d: frag<f32, 16, 16, acc> = frag_zero_acc()
            mma_step(fa, fb, d)
            frag_store(c, 0, 16, d)
        }
    "#;

    /// Int8 wmma needs sm_72 or newer. Compiled for compute_80 only.
    const FRAG_I8: &str = r#"
        @workgroup_size(32)
        kernel frag_i8(bytes: device buffer<u32>, out: device mut buffer<i32>, id: global_id) {
            let ia: frag<i8, 16, 16, a> = frag_load_a(bytes, 0, 16)
            let ib: frag<i8, 16, 16, b> = frag_load_b(bytes, 0, 16)
            let iacc: frag<i32, 16, 16, acc> = frag_zero_acc()
            let id2 = mma(ia, ib, iacc)
            frag_store(out, 0, 16, id2)
        }
    "#;

    #[test]
    fn frag_mma_lowers_per_backend() {
        let module = parse_compute(FRAG_MMA).expect("parse frag mma");
        let hip_source = hip::lower_compute(&module)
            .expect("lower frag mma to HIP")
            .source;
        assert!(hip_source.contains("zsl_mma_f16("));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower frag mma to CUDA")
            .source;
        assert!(cuda_source.contains("nvcuda::wmma::mma_sync("));
        spirv::lower_compute(&module).expect("lower frag mma to SPIR-V");
        let msl_source = msl::lower_compute(&module)
            .expect("lower frag mma to MSL")
            .source;
        assert_eq!(
            msl_source.matches("simdgroup_multiply_accumulate(").count(),
            8
        );
        assert_eq!(msl_source.matches("simdgroup_store(").count(), 4);
        let module = parse_compute(FRAG_FN).expect("parse frag fn");
        hip::lower_compute(&module).expect("lower frag fn to HIP");
        cuda::lower_compute(&module).expect("lower frag fn to CUDA");
        spirv::lower_compute(&module).expect("lower frag fn to SPIR-V");
        let module = parse_compute(FRAG_I8).expect("parse frag i8");
        let hip_source = hip::lower_compute(&module)
            .expect("lower frag i8 to HIP")
            .source;
        assert!(hip_source.contains("zsl_mma_i8("));
        cuda::lower_compute(&module).expect("lower frag i8 to CUDA");
        spirv::lower_compute(&module).expect("lower frag i8 to SPIR-V");
        // MSL: i8 operands as half tiles, the i32 accumulator element-wise.
        let msl_source = msl::lower_compute(&module)
            .expect("lower frag i8 to MSL")
            .source;
        assert!(msl_source.contains("int2 "), "{msl_source}");
        assert!(msl_source.contains("+= int2("), "{msl_source}");
    }

    #[cfg(unix)]
    const OCCUPANCY_KERNEL: &str = r#"
        @workgroup_size(256)
        @launch_bounds(512)
        @waves_per_eu(1, 2)
        @min_blocks(4)
        kernel occupancy(x: device mut buffer<f32>, id: global_id) {
            x[id.x] = 1.0
        }
    "#;

    const REM_KERNEL: &str = r#"
        @workgroup_size(32)
        kernel rem_kernel(ua: device buffer<u32>, ia: device buffer<i32>, fa: device buffer<f32>, ou: device mut buffer<u32>, oi: device mut buffer<i32>, of: device mut buffer<f32>, id: global_id) {
            let i = id.x
            ou[i] = ua[i] % 7u
            oi[i] = ia[i] % 5
            of[i] = fa[i] % 2.5
        }
    "#;

    #[test]
    fn rem_lowers_per_backend() {
        let module = parse_compute(REM_KERNEL).expect("parse %");
        let hip_source = hip::lower_compute(&module).expect("lower % to HIP").source;
        assert!(hip_source.contains("fmodf(") && hip_source.contains("%"));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower % to CUDA")
            .source;
        assert!(cuda_source.contains("fmodf(") && cuda_source.contains("%"));
        let msl_source = msl::lower_compute(&module).expect("lower % to MSL").source;
        assert!(msl_source.contains("fmod(") && msl_source.contains("%"));
        let words = spirv::lower_compute(&module).expect("lower % to SPIR-V");
        let ops = spirv_opcodes(&words);
        assert!(ops.contains(&137) && ops.contains(&140));
        assert!(
            !ops.contains(&138),
            "signed remainder must work without maintenance8"
        );
    }

    const SELECT_KERNEL: &str = r#"
        @workgroup_size(32)
        kernel select_kernel(fa: device buffer<f32>, ua: device buffer<u32>, of: device mut buffer<f32>, ou: device mut buffer<u32>, id: global_id) {
            let i = id.x
            let c = fa[i] < 0.5
            of[i] = select(c, fa[i], 1.0)
            ou[i] = select(c, ua[i], 7u)
        }
    "#;

    #[test]
    fn select_lowers_per_backend() {
        let module = parse_compute(SELECT_KERNEL).expect("parse select");
        let hip_source = hip::lower_compute(&module)
            .expect("lower select to HIP")
            .source;
        assert!(hip_source.contains("zsl_select("));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower select to CUDA")
            .source;
        assert!(cuda_source.contains("zsl_select("));
        let msl_source = msl::lower_compute(&module)
            .expect("lower select to MSL")
            .source;
        assert!(msl_source.contains("select("));
        let words = spirv::lower_compute(&module).expect("lower select to SPIR-V");
        assert!(spirv_opcodes(&words).contains(&169));
        let mismatched = "@workgroup_size(1)\nkernel k(o: device mut buffer<f32>, id: global_id) { o[id.x] = select(id.x < 1u, 1.0, 1u) }";
        assert!(parse_compute(mismatched).is_err());
    }

    const I32_KERNEL: &str = r#"
        @workgroup_size(32)
        kernel i32_kernel(fa: device buffer<f32>, ua: device buffer<u32>, oa: device mut buffer<i32>, ob: device mut buffer<i32>, id: global_id) {
            let i = id.x
            oa[i] = i32(fa[i])
            ob[i] = i32(ua[i])
        }
    "#;

    #[test]
    fn i32_cast_lowers_per_backend() {
        let module = parse_compute(I32_KERNEL).expect("parse i32()");
        let hip_source = hip::lower_compute(&module)
            .expect("lower i32() to HIP")
            .source;
        assert!(hip_source.contains("zsl_f32_to_i32(") && hip_source.contains("((int)("));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower i32() to CUDA")
            .source;
        assert!(cuda_source.contains("zsl_f32_to_i32(") && cuda_source.contains("((int)("));
        let msl_source = msl::lower_compute(&module)
            .expect("lower i32() to MSL")
            .source;
        assert!(msl_source.contains("zsl_f32_to_i32(") && msl_source.contains("int("));
        let words = spirv::lower_compute(&module).expect("lower i32() to SPIR-V");
        let ops = spirv_opcodes(&words);
        assert!(ops.contains(&110) && ops.contains(&156) && ops.contains(&124));
        let bool_src = "@workgroup_size(1)\nkernel k(o: device mut buffer<i32>, id: global_id) { o[id.x] = i32(id.x < 1u) }";
        assert!(parse_compute(bool_src).is_err());
    }

    const BYTE_KERNEL: &str = r#"
        @workgroup_size(32)
        kernel byte_kernel(si: device buffer<i8>, uu: device buffer<u8>, oi: device mut buffer<i8>, ou: device mut buffer<u8>, id: global_id) {
            let i = id.x
            oi[i] = si[i] + 1
            ou[i] = uu[i] + 1
        }
    "#;

    #[test]
    fn byte_buffers_lower_per_backend() {
        let module = parse_compute(BYTE_KERNEL).expect("parse i8/u8 buffers");
        let hip_source = hip::lower_compute(&module)
            .expect("lower bytes to HIP")
            .source;
        assert!(hip_source.contains("signed char*") && hip_source.contains("unsigned char*"));
        assert!(hip_source.contains("((unsigned int)("));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower bytes to CUDA")
            .source;
        assert!(cuda_source.contains("signed char*") && cuda_source.contains("unsigned char*"));
        let msl_source = msl::lower_compute(&module)
            .expect("lower bytes to MSL")
            .source;
        assert!(msl_source.contains("device char*") && msl_source.contains("device uchar*"));
        assert!(msl_source.contains("uint(uu["));
        let words = spirv::lower_compute(&module).expect("lower bytes to SPIR-V");
        let ops = spirv_opcodes(&words);
        assert!(ops.contains(&202) && ops.contains(&203));
    }

    #[test]
    fn f16_round_lowers_per_backend() {
        const ROUND: &str = r#"
            @workgroup_size(32)
            kernel round_kernel(fa: device buffer<f32>, o: device mut buffer<f32>, id: global_id) {
                o[id.x] = f16_round(fa[id.x] * 1.5)
            }
        "#;
        let module = parse_compute(ROUND).expect("parse f16_round");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        assert!(hip_source.contains("(_Float16)"));
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        assert!(cuda_source.contains("__float2half("));
        let msl_source = msl::lower_compute(&module).expect("lower to MSL").source;
        assert!(msl_source.contains("float(half("));
        spirv::lower_compute(&module).expect("lower to SPIR-V");
        assert!(parse_compute("@workgroup_size(1)\nkernel k(o: device mut buffer<f32>) { o[0] = f16_round(1.0, 2.0) }").is_err());
    }

    const FRAG_SHARED_AB: &str = r#"
        @workgroup_size(32)
        kernel frag_shared_ab(a: device buffer<f32>, b: device buffer<f32>, c: device buffer<f32>, out: device mut buffer<f32>) {
            shared sa: array<f32, 256>
            shared sb: array<f32, 256>
            let lane = local_id().x
            for i in 0..8 {
                sa[lane + i * 32] = a[lane + i * 32]
                sb[lane + i * 32] = b[lane + i * 32]
            }
            barrier()
            let fa: frag<f16, 16, 16, a> = frag_load_a(sa, 0, 16)
            let fb: frag<f16, 16, 16, b> = frag_load_b(sb, 0, 16)
            let acc: frag<f32, 16, 16, acc> = frag_load_acc(c, 0, 16)
            let d = mma(fa, fb, acc)
            frag_store(out, 0, 16, d)
        }
    "#;

    #[test]
    fn frag_ab_from_shared_lowers_per_backend() {
        let module = parse_compute(FRAG_SHARED_AB).expect("parse shared frag");
        let hip_source = hip::lower_compute(&module)
            .expect("lower shared frag to HIP")
            .source;
        assert!(hip_source.contains("zsl_load_h8f<"));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower shared frag to CUDA")
            .source;
        assert!(cuda_source.contains("zsl_stage_tile(zsl_stage["));
        assert!(cuda_source.contains("nvcuda::wmma::load_matrix_sync(fa"));
        let msl_source = msl::lower_compute(&module)
            .expect("lower shared frag to MSL")
            .source;
        assert!(
            msl_source.contains("thread_elements()[0] = half("),
            "{msl_source}"
        );
        let words = spirv::lower_compute(&module).expect("lower shared frag to SPIR-V");
        let ops = spirv_opcodes(&words);
        assert!(ops.contains(&4457) && ops.contains(&224) && ops.contains(&115));
    }

    const TYPED_SHARED: &str = r#"
        @workgroup_size(32)
        kernel typed_shared(a: device buffer<f32>, ci: device buffer<i32>, ui: device buffer<u8>, out: device mut buffer<f32>, oi: device mut buffer<i32>, ou: device mut buffer<u32>) {
            shared sh: array<f16, 256>
            shared sb: array<bf16, 256>
            shared sq: array<i8, 256>
            shared su: array<u8, 256>
            shared sn: array<u32, 256>
            shared sm: array<i32, 256>
            let lane = local_id().x
            for i in 0..8 {
                sh[lane + i * 32] = a[lane + i * 32]
                sb[lane + i * 32] = a[lane + i * 32]
                sq[lane + i * 32] = ci[lane + i * 32]
                su[lane + i * 32] = ui[lane + i * 32]
                sn[lane + i * 32] = ui[lane + i * 32]
                sm[lane + i * 32] = ci[lane + i * 32]
            }
            barrier()
            for i in 0..8 {
                out[lane + i * 32] = sh[lane + i * 32] + sb[lane + i * 32]
                oi[lane + i * 32] = sq[lane + i * 32] + sm[lane + i * 32]
                ou[lane + i * 32] = su[lane + i * 32] + sn[lane + i * 32]
            }
        }
    "#;

    #[test]
    fn typed_shared_lowers_per_backend() {
        let module = parse_compute(TYPED_SHARED).expect("parse typed shared");
        let hip_source = hip::lower_compute(&module)
            .expect("lower typed shared to HIP")
            .source;
        assert!(hip_source.contains("__shared__ unsigned short sh[256];"));
        assert!(hip_source.contains("__shared__ signed char sq[256];"));
        assert!(hip_source.contains("f32_to_f16("));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower typed shared to CUDA")
            .source;
        assert!(cuda_source.contains("__shared__ __half sh[256];"));
        assert!(cuda_source.contains("__float2half("));
        let msl_source = msl::lower_compute(&module)
            .expect("lower typed shared to MSL")
            .source;
        assert!(msl_source.contains("threadgroup half sh[256];"));
        assert!(msl_source.contains("threadgroup char sq[256];"));
        let words = spirv::lower_compute(&module).expect("lower typed shared to SPIR-V");
        let ops = spirv_opcodes(&words);
        assert!(ops.contains(&21) && ops.contains(&22));
        assert!(ops.contains(&114));
    }

    const FRAG_LOAD_B_T: &str = r#"
        @workgroup_size(32)
        kernel frag_bt(a: device buffer<f16>, b: device buffer<f16>, out: device mut buffer<f32>) {
            let fa: frag<f16, 16, 16, a> = frag_load_a(a, 0, 16)
            let fb: frag<f16, 16, 16, b> = frag_load_b_t(b, 0, 16)
            let acc: frag<f32, 16, 16, acc> = frag_zero_acc()
            let d = mma(fa, fb, acc)
            frag_store(out, 0, 16, d)
        }
    "#;

    #[test]
    fn frag_load_b_t_lowers_per_backend() {
        let module = parse_compute(FRAG_LOAD_B_T).expect("parse frag_load_b_t");
        let hip_source = hip::lower_compute(&module).expect("lower to HIP").source;
        assert!(hip_source.contains("zsl_load_h8<false, true>("));
        let cuda_source = cuda::lower_compute(&module).expect("lower to CUDA").source;
        assert!(cuda_source.contains("matrix_b, 16, 16, 16, __half, nvcuda::wmma::col_major>"));
        let msl_source = msl::lower_compute(&module).expect("lower to MSL").source;
        assert!(msl_source.contains("ulong2(0, 0), true);"));
        let words = spirv::lower_compute(&module).expect("lower to SPIR-V");
        assert!(spirv_opcodes(&words).contains(&4457));
    }

    #[test]
    fn frag_element_queries_lower_on_every_backend() {
        const ROW: &str = r#"
            @workgroup_size(32)
            kernel frag_row_probe(out: device mut buffer<u32>, id: global_id) {
                let fa: frag<f16, 16, 16, a> = frag_zero_acc()
                out[id.x] = frag_row(fa, 0)
            }
        "#;
        let module = parse_compute(ROW).expect("parse frag_row probe");
        assert!(hip::lower_compute(&module).is_ok());
        let cuda_source = cuda::lower_compute(&module).expect("CUDA").source;
        assert!(cuda_source.contains("zsl_frag_pos("), "{cuda_source}");
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        assert!(
            msl_source.contains("zsl_frag_row(__zsl_simd_lane"),
            "{msl_source}"
        );
        spirv::lower_compute(&module).expect("SPIR-V");
    }

    /// Builds `harness` with hipcc and runs it. `None` when hipcc is absent; panics on failure.
    fn hip_proof(tag: &str, harness: &str) -> Option<String> {
        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!("skipping HIP {tag} proof: {} not found", hipcc.display());
            return None;
        }
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let src_path = temp_dir().join(format!("zsl_{tag}_{}_{n}.hip", id()));
        let exe_path = temp_dir().join(format!("zsl_{tag}_{}_{n}", id()));
        write(&src_path, harness).expect("write HIP proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        let _ = remove_file(&src_path);
        assert!(
            compile.status.success(),
            "HIP {tag} compilation failed:\n{}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let run = Command::new(&exe_path).output().expect("run HIP proof");
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout).into_owned();
        assert!(
            run.status.success(),
            "HIP {tag} failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP {tag}: {}", stdout.trim());
        Some(stdout)
    }

    #[test]
    fn byte_perm_hip_matches_reference_when_gpu_present() {
        let module = parse_compute(
            r#"
            @workgroup_size(64)
            kernel perm(x: device buffer<u32>, y: device buffer<u32>, z: device buffer<u32>, o: device mut buffer<u32>, id: global_id) {
                o[id.x] = byte_perm(x[id.x], y[id.x], z[id.x])
            }
        "#,
        )
        .expect("parse byte_perm");
        let shader = hip::lower_compute(&module).expect("lower byte_perm to HIP");
        assert!(shader.source.contains("__builtin_amdgcn_perm"));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
static unsigned ref_perm(unsigned a, unsigned b, unsigned sel) {{
    unsigned r = 0;
    for (unsigned i = 0; i < 4; ++i) {{
        unsigned k = (sel >> (4 * i)) & 7u;
        unsigned w = k < 4u ? a : b;
        r |= ((w >> (8 * (k & 3u))) & 0xffu) << (8 * i);
    }}
    return r;
}}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 1u << 17;
    std::vector<unsigned> x(N), y(N), z(N), o(N, 0);
    unsigned s = 0x9e3779b9u;
    auto next = [&]() {{ s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }};
    for (unsigned i = 0; i < N; ++i) {{
        x[i] = next();
        y[i] = next();
        unsigned nib = i & 0xffffu;
        z[i] = i < 0x10000u ? nib | (next() & 0xffff0000u) : next();
    }}
    unsigned *dx, *dy, *dz, *dout;
    hipMalloc(&dx, N * 4); hipMalloc(&dy, N * 4); hipMalloc(&dz, N * 4); hipMalloc(&dout, N * 4);
    hipMemcpy(dx, x.data(), N * 4, hipMemcpyHostToDevice);
    hipMemcpy(dy, y.data(), N * 4, hipMemcpyHostToDevice);
    hipMemcpy(dz, z.data(), N * 4, hipMemcpyHostToDevice);
    zsl_perm<<<dim3(N / 64), dim3(64)>>>(dx, dy, dz, dout);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(o.data(), dout, N * 4, hipMemcpyDeviceToHost);
    unsigned bad = 0;
    for (unsigned i = 0; i < N; ++i) bad += o[i] != ref_perm(x[i], y[i], z[i]);
    std::printf("BYTE_PERM mismatches=%u\n", bad);
    return bad == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        hip_proof("byte_perm", &harness);
    }

    const PRIVATE_ARRAY: &str = r#"
        push P { n: u32 }
        @workgroup_size(64)
        kernel slots(src: device buffer<f32>, idx: device buffer<u32>, out: device mut buffer<f32>, cnt: device mut buffer<i32>, p: P, id: global_id) {
            let acc: array<f32, 8>
            let hits: array<i32, 8>
            let i = id.x
            if i < p.n {
                for k in 0..16 {
                    let s = idx[i * 16 + k] % 8
                    acc[s] = acc[s] + src[i * 16 + k]
                    hits[s] = hits[s] + 1
                }
                for s in 0..8 {
                    out[i * 8 + s] = acc[s] * f32(s + 1)
                    cnt[i * 8 + s] = hits[s]
                }
            }
        }
    "#;

    #[test]
    fn private_arrays_lower_everywhere_and_reject_misuse() {
        let module = parse_compute(PRIVATE_ARRAY).expect("parse private arrays");
        let hip_source = hip::lower_compute(&module).expect("HIP").source;
        let cuda_source = cuda::lower_compute(&module).expect("CUDA").source;
        let msl_source = msl::lower_compute(&module).expect("MSL").source;
        for source in [&hip_source, &cuda_source, &msl_source] {
            assert!(source.contains("float acc[8] = {};"), "{source}");
            assert!(source.contains("int hits[8] = {};"), "{source}");
        }
        validate(&spirv::lower_compute(&module).expect("SPIR-V"));
        for (body, what) in [
            ("let a: array<f32, 4>\n o[0] = a", "bare array"),
            ("let a: array<f32, 4> = 0.0", "initializer"),
            ("let a: array<f16, 4>", "element type"),
            ("let a: array<f32, 0>", "zero length"),
            ("let a: array<f32, 4>\n a[0] = 1u", "element mismatch"),
            ("let a: array<f32, 4>\n o[0] = a[i32(1u)]", "signed index"),
        ] {
            let src =
                format!("@workgroup_size(1)\nkernel k(o: device mut buffer<f32>) {{ {body} }}");
            assert!(parse_compute(&src).is_err(), "{what} must not parse");
        }
    }

    #[test]
    fn private_array_hip_matches_reference_when_gpu_present() {
        let module = parse_compute(PRIVATE_ARRAY).expect("parse private arrays");
        let shader = hip::lower_compute(&module).expect("lower private arrays to HIP");
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 4096;
    std::vector<float> src(N * 16), out(N * 8, -1.0f), ref(N * 8, 0.0f);
    std::vector<unsigned> idx(N * 16);
    std::vector<int> cnt(N * 8, -1), refc(N * 8, 0);
    unsigned s = 12345u;
    for (unsigned j = 0; j < N * 16; ++j) {{
        s = s * 1664525u + 1013904223u;
        idx[j] = s >> 8;
        src[j] = (float)((s >> 4) % 1000u) * 0.125f;
    }}
    for (unsigned i = 0; i < N; ++i) {{
        float acc[8] = {{}};
        for (unsigned k = 0; k < 16; ++k) {{
            unsigned b = idx[i * 16 + k] % 8u;
            acc[b] = acc[b] + src[i * 16 + k];
            refc[i * 8 + b] += 1;
        }}
        for (unsigned b = 0; b < 8; ++b) ref[i * 8 + b] = acc[b] * (float)(b + 1);
    }}
    float *dsrc, *dout; unsigned *didx; int *dcnt;
    hipMalloc(&dsrc, src.size() * 4); hipMalloc(&didx, idx.size() * 4);
    hipMalloc(&dout, out.size() * 4); hipMalloc(&dcnt, cnt.size() * 4);
    hipMemcpy(dsrc, src.data(), src.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(didx, idx.data(), idx.size() * 4, hipMemcpyHostToDevice);
    zsl_slots<<<dim3(N / 64), dim3(64)>>>(dsrc, didx, dout, dcnt, N);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost);
    hipMemcpy(cnt.data(), dcnt, cnt.size() * 4, hipMemcpyDeviceToHost);
    unsigned bad = 0;
    for (unsigned j = 0; j < N * 8; ++j) bad += out[j] != ref[j] || cnt[j] != refc[j];
    std::printf("PRIVATE_ARRAY mismatches=%u\n", bad);
    return bad == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        hip_proof("private_array", &harness);
    }

    #[test]
    fn load_u32_at_hip_matches_reference_when_gpu_present() {
        let module = parse_compute(
            r#"
            push P { n: u32 }
            @workgroup_size(64)
            kernel unaligned(bytes: device buffer<u8>, words: device buffer<u32>, ob: device mut buffer<u32>, ow: device mut buffer<u32>, p: P, id: global_id) {
                let i = id.x
                if i < p.n {
                    ob[i] = load_u32_at(bytes, i)
                    ow[i] = load_u32_at(words, i * 3)
                }
            }
        "#,
        )
        .expect("parse load_u32_at");
        assert!(spirv::lower_compute(&module).is_err());
        assert!(msl::lower_compute(&module).is_err());
        let cuda_source = cuda::lower_compute(&module).expect("CUDA").source;
        assert!(cuda_source.contains("zsl_load_u32_at((const unsigned int*)(bytes), i)"));
        let shader = hip::lower_compute(&module).expect("lower load_u32_at to HIP");
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstring>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 4093, BYTES = N + 3, WORDS = (3 * N + 3 + 3) / 4;
    std::vector<unsigned char> bytes((BYTES + 3) & ~3u);
    std::vector<unsigned> words(WORDS), ob(N), ow(N);
    for (unsigned j = 0; j < bytes.size(); ++j) bytes[j] = (unsigned char)(j * 131u + 7u);
    for (unsigned j = 0; j < WORDS; ++j) words[j] = j * 2654435761u;
    unsigned char *db; unsigned *dw, *dob, *dow;
    hipMalloc(&db, bytes.size()); hipMalloc(&dw, WORDS * 4); hipMalloc(&dob, N * 4); hipMalloc(&dow, N * 4);
    hipMemcpy(db, bytes.data(), bytes.size(), hipMemcpyHostToDevice);
    hipMemcpy(dw, words.data(), WORDS * 4, hipMemcpyHostToDevice);
    zsl_unaligned<<<dim3((N + 63) / 64), dim3(64)>>>(db, dw, dob, dow, N);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(ob.data(), dob, N * 4, hipMemcpyDeviceToHost);
    hipMemcpy(ow.data(), dow, N * 4, hipMemcpyDeviceToHost);
    unsigned bad = 0;
    for (unsigned i = 0; i < N; ++i) {{
        unsigned rb, rw;
        std::memcpy(&rb, bytes.data() + i, 4);
        std::memcpy(&rw, (const unsigned char*)words.data() + 3 * i, 4);
        bad += ob[i] != rb || ow[i] != rw;
    }}
    std::printf("LOAD_U32_AT mismatches=%u\n", bad);
    return bad == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        hip_proof("load_u32_at", &harness);
    }

    const PACKED: &str = r#"
        @workgroup_size(64)
        kernel packed(x: device buffer<u32>, y: device buffer<u32>, z: device buffer<u32>, f: device buffer<f32>, o1: device mut buffer<u32>, o2: device mut buffer<u32>, o3: device mut buffer<u32>, o4: device mut buffer<u32>, o5: device mut buffer<u32>, o6: device mut buffer<u32>, o7: device mut buffer<u32>, o8: device mut buffer<u32>, of: device mut buffer<f32>, id: global_id) {
            o1[id.x] = pk_add_u16(x[id.x], y[id.x])
            o2[id.x] = pk_mul_u16(x[id.x], y[id.x])
            o3[id.x] = pk_mad_u16(x[id.x], y[id.x], z[id.x])
            o4[id.x] = pk_add_f16(x[id.x], y[id.x])
            o5[id.x] = pk_mul_f16(x[id.x], y[id.x])
            o6[id.x] = pk_fma_f16(x[id.x], y[id.x], z[id.x])
            of[id.x] = dot2_f16(x[id.x], y[id.x], f[id.x])
            o7[id.x] = funnel_shr(x[id.x], y[id.x], z[id.x])
            o8[id.x] = byte_perm(x[id.x], y[id.x], z[id.x])
        }
    "#;

    #[test]
    fn packed_ops_lower_on_all_compute_backends() {
        let module = parse_compute(PACKED).expect("parse packed ops");
        let hip_source = hip::lower_compute(&module)
            .expect("lower packed to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower packed to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower packed to MSL")
            .source;
        assert!(hip_source.contains("zsl_pk_fma_f16("));
        assert!(hip_source.contains("zsl_dot2_f16("));
        assert!(hip_source.contains("zsl_funnel_shr("));
        assert!(hip_source.contains("zsl_byte_perm("));
        assert!(cuda_source.contains("__hfma2("));
        assert!(cuda_source.contains("__funnelshift_r("));
        assert!(cuda_source.contains("__byte_perm(a, b, sel & 0x7777u)"));
        assert!(msl_source.contains("as_type<ushort2>"));
        assert!(msl_source.contains("zsl_byte_perm("));
        spirv::lower_compute(&module).expect("lower packed ops to SPIR-V");
    }

    #[test]
    fn subgroup_query_kernel_without_use_has_no_msl_simd_params() {
        let module = parse_compute(COPY_BF16).expect("parse copy_bf16");
        let msl_source = msl::lower_compute(&module)
            .expect("lower copy_bf16 to MSL")
            .source;
        assert!(!msl_source.contains("simdgroup_index_in_threadgroup"));
    }

    #[test]
    fn subgroup_query_hip_matches_real_wave_layout_when_gpu_present() {
        let module = parse_compute(SUBGROUP_QUERY).expect("parse query");
        let shader = hip::lower_compute(&module).expect("lower query to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!(
                "skipping HIP subgroup query proof: {} not found",
                hipcc.display()
            );
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_subgroup_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_subgroup_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned WG = 256, N = WG * 256;
    std::vector<unsigned> size(N, 0), id(N, 0), lane(N, 0);
    unsigned *dsize = nullptr, *did = nullptr, *dlane = nullptr;
    if (hipMalloc(&dsize, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&did, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&dlane, N*sizeof(unsigned)) != hipSuccess) return 2;
    zsl_query<<<dim3(N/WG), dim3(WG)>>>(dsize, did, dlane);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(size.data(), dsize, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(id.data(), did, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(lane.data(), dlane, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < N; ++i) {{
        unsigned local = i % WG;
        bool ok = size[i] == 32 && lane[i] < size[i] && (id[i] * size[i] + lane[i]) == local;
        mismatches += !ok;
    }}
    std::printf("SUBGROUP_QUERY_EXACT mismatches=%u\n", mismatches);
    hipFree(dsize); hipFree(did); hipFree(dlane);
    return mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP subgroup query proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP subgroup query compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path).output().expect("run HIP query");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "HIP query failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP query: {}", stdout.trim());
    }

    #[test]
    fn subgroup_any_and_all_hip_match_real_wave_votes_when_gpu_present() {
        let module = parse_compute(SUBGROUP_VOTE).expect("parse vote");
        let shader = hip::lower_compute(&module).expect("lower vote to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!(
                "skipping HIP subgroup vote proof: {} not found",
                hipcc.display()
            );
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_subgroup_vote_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_subgroup_vote_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned WG = 256, GROUPS = 256, N = WG * GROUPS;
    std::vector<unsigned> any(N, 0), all(N, 1);
    unsigned *dany = nullptr, *dall = nullptr;
    if (hipMalloc(&dany, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&dall, N*sizeof(unsigned)) != hipSuccess) return 2;
    zsl_vote<<<dim3(GROUPS), dim3(WG)>>>(dany, dall, GROUPS);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(any.data(), dany, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(all.data(), dall, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < N; ++i) {{
        mismatches += any[i] != 1u;
        mismatches += all[i] != 0u;
    }}
    std::printf("SUBGROUP_VOTE_EXACT mismatches=%u\n", mismatches);
    hipFree(dany); hipFree(dall);
    return mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP subgroup vote proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP subgroup vote compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path).output().expect("run HIP vote");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            !stdout.contains("SKIP_NO_HIP_GPU"),
            "HIP subgroup vote proof unexpectedly skipped"
        );
        assert!(
            run.status.success(),
            "HIP vote failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP subgroup vote: {}", stdout.trim());
    }

    #[test]
    fn subgroup_arithmetic_hip_exact_invariants_when_gpu_present() {
        let module =
            parse_compute(SUBGROUP_ARITHMETIC_PROOF).expect("parse subgroup arithmetic proof");
        let shader = hip::lower_compute(&module).expect("lower subgroup arithmetic proof to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!(
                "skipping HIP subgroup arithmetic proof: {} not found",
                hipcc.display()
            );
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_subgroup_arithmetic_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_subgroup_arithmetic_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned WG = 256, GROUPS = 256, N = WG * GROUPS;
    std::vector<unsigned> reduce_add(N), scan_inclusive(N), scan_exclusive(N), reduce_min(N), reduce_max(N);
    unsigned *d_reduce_add = nullptr, *d_scan_inclusive = nullptr, *d_scan_exclusive = nullptr;
    unsigned *d_reduce_min = nullptr, *d_reduce_max = nullptr;
    if (hipMalloc(&d_reduce_add, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&d_scan_inclusive, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&d_scan_exclusive, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&d_reduce_min, N*sizeof(unsigned)) != hipSuccess ||
        hipMalloc(&d_reduce_max, N*sizeof(unsigned)) != hipSuccess) return 2;
    zsl_subgroup_arithmetic_proof<<<dim3(GROUPS), dim3(WG)>>>(
        d_reduce_add, d_scan_inclusive, d_scan_exclusive, d_reduce_min, d_reduce_max);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(reduce_add.data(), d_reduce_add, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(scan_inclusive.data(), d_scan_inclusive, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(scan_exclusive.data(), d_scan_exclusive, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(reduce_min.data(), d_reduce_min, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    hipMemcpy(reduce_max.data(), d_reduce_max, N*sizeof(unsigned), hipMemcpyDeviceToHost);
    unsigned add_mismatches = 0, inclusive_mismatches = 0, exclusive_mismatches = 0;
    unsigned min_mismatches = 0, max_mismatches = 0;
    for (unsigned i = 0; i < N; ++i) {{
        const unsigned lane = i % 32u;
        add_mismatches += reduce_add[i] != 32u;
        inclusive_mismatches += scan_inclusive[i] != lane + 1u;
        exclusive_mismatches += scan_exclusive[i] != lane;
        min_mismatches += reduce_min[i] != 0u;
        max_mismatches += reduce_max[i] != 31u;
    }}
    std::printf(
        "SUBGROUP_ARITHMETIC_EXACT reduce_add=%u scan_inclusive=%u scan_exclusive=%u reduce_min=%u reduce_max=%u\n",
        add_mismatches, inclusive_mismatches, exclusive_mismatches, min_mismatches, max_mismatches);
    hipFree(d_reduce_add);
    hipFree(d_scan_inclusive);
    hipFree(d_scan_exclusive);
    hipFree(d_reduce_min);
    hipFree(d_reduce_max);
    return add_mismatches + inclusive_mismatches + exclusive_mismatches +
        min_mismatches + max_mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP subgroup arithmetic proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP subgroup arithmetic compilation failed:\n{}\nsource: {}",
                String::from_utf8_lossy(&compile.stderr),
                src_path.display()
            );
        }
        let run = Command::new(&exe_path)
            .output()
            .expect("run HIP subgroup arithmetic");
        let stdout = String::from_utf8_lossy(&run.stdout);
        if run.status.success() {
            let _ = remove_file(&src_path);
            let _ = remove_file(&exe_path);
        }
        assert!(
            !stdout.contains("SKIP_NO_HIP_GPU"),
            "HIP subgroup arithmetic proof unexpectedly skipped"
        );
        assert!(
            run.status.success(),
            "HIP subgroup arithmetic failed: {stdout}\n{}\nsource: {}",
            String::from_utf8_lossy(&run.stderr),
            src_path.display()
        );
        eprintln!("HIP subgroup arithmetic: {}", stdout.trim());
    }

    #[test]
    fn workgroup_reduce_hip_exact_invariants_when_gpu_present() {
        let module = parse_compute(WORKGROUP_REDUCE_PROOF).expect("parse workgroup reduce proof");
        let shader = hip::lower_compute(&module).expect("lower workgroup reduce proof to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!(
                "skipping HIP workgroup reduce proof: {} not found",
                hipcc.display()
            );
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_workgroup_reduce_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_workgroup_reduce_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned WG = 256, GROUPS = 256, N = WG * GROUPS;
    std::vector<float> add(N), min(N), max(N);
    float *d_add = nullptr, *d_min = nullptr, *d_max = nullptr;
    if (hipMalloc(&d_add, N*sizeof(float)) != hipSuccess ||
        hipMalloc(&d_min, N*sizeof(float)) != hipSuccess ||
        hipMalloc(&d_max, N*sizeof(float)) != hipSuccess) return 2;
    zsl_workgroup_reduce_proof<<<dim3(GROUPS), dim3(WG)>>>(d_add, d_min, d_max);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(add.data(), d_add, N*sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(min.data(), d_min, N*sizeof(float), hipMemcpyDeviceToHost);
    hipMemcpy(max.data(), d_max, N*sizeof(float), hipMemcpyDeviceToHost);
    unsigned add_mismatches = 0, min_mismatches = 0, max_mismatches = 0;
    for (unsigned i = 0; i < N; ++i) {{
        add_mismatches += add[i] != 256.0f;
        min_mismatches += min[i] != 0.0f;
        max_mismatches += max[i] != 255.0f;
    }}
    std::printf(
        "WORKGROUP_REDUCE_EXACT add=%u min=%u max=%u\n",
        add_mismatches, min_mismatches, max_mismatches);
    hipFree(d_add);
    hipFree(d_min);
    hipFree(d_max);
    return add_mismatches + min_mismatches + max_mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP workgroup reduce proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP workgroup reduce compilation failed:\n{}\nsource: {}",
                String::from_utf8_lossy(&compile.stderr),
                src_path.display()
            );
        }
        let run = Command::new(&exe_path)
            .output()
            .expect("run HIP workgroup reduce");
        let stdout = String::from_utf8_lossy(&run.stdout);
        if run.status.success() {
            let _ = remove_file(&src_path);
            let _ = remove_file(&exe_path);
        }
        assert!(
            !stdout.contains("SKIP_NO_HIP_GPU"),
            "HIP workgroup reduce proof unexpectedly skipped"
        );
        assert!(
            run.status.success(),
            "HIP workgroup reduce failed: {stdout}\n{}\nsource: {}",
            String::from_utf8_lossy(&run.stderr),
            src_path.display()
        );
        eprintln!("HIP workgroup reduce: {}", stdout.trim());
    }

    #[test]
    fn mul_add_f32_lowers_on_all_compute_backends() {
        let module = parse_compute(MUL_ADD_F32).expect("parse fma3");
        let hip_source = hip::lower_compute(&module)
            .expect("lower fma3 to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower fma3 to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower fma3 to MSL")
            .source;
        assert!(hip_source.contains("fmaf(a[zsl_gx], b[zsl_gx], c[zsl_gx])"));
        assert!(cuda_source.contains("fmaf(a[zsl_gx], b[zsl_gx], c[zsl_gx])"));
        assert!(msl_source.contains("fma(a[__zsl_gid.x], b[__zsl_gid.x], c[__zsl_gid.x])"));
        spirv::lower_compute(&module).expect("lower fma3 to SPIR-V");
    }

    #[test]
    fn mul_add_f32_hip_matches_rust_fma_when_gpu_present() {
        let module = parse_compute(MUL_ADD_F32).expect("parse fma3");
        let shader = hip::lower_compute(&module).expect("lower fma3 to HIP");

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!(
                "skipping HIP mul_add_f32 proof: {} not found",
                hipcc.display()
            );
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_fma_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_fma_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 65536;
    std::vector<float> a(N), b(N), c(N), out(N, 0.0f), ref(N, 0.0f);
    for (unsigned i = 0; i < N; ++i) {{
        a[i] = 1.0000001f + (float)(i % 997) * 0.000013f;
        b[i] = 1.0000001f - (float)(i % 883) * 0.000017f;
        c[i] = (float)((int)(i % 2011) - 1005) * 0.0009f;
        ref[i] = fmaf(a[i], b[i], c[i]);
    }}
    float *da = nullptr, *db = nullptr, *dc = nullptr, *dout = nullptr;
    if (hipMalloc(&da, a.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&db, b.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&dc, c.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&dout, out.size()*sizeof(float)) != hipSuccess) return 2;
    hipMemcpy(da, a.data(), a.size()*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(db, b.data(), b.size()*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dc, c.data(), c.size()*sizeof(float), hipMemcpyHostToDevice);
    zsl_fma3<<<dim3((N+63)/64), dim3(64)>>>(da, db, dc, dout);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(out.data(), dout, out.size()*sizeof(float), hipMemcpyDeviceToHost);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < N; ++i) mismatches += out[i] != ref[i];
    std::printf("FMA_EXACT mismatches=%u\n", mismatches);
    hipFree(da); hipFree(db); hipFree(dc); hipFree(dout);
    return mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP fma proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP fma compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path).output().expect("run HIP fma3");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "HIP fma3 failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP fma3: {}", stdout.trim());
    }

    #[test]
    fn spirv_bindless_descriptor_array_declares_extension() {
        let module = parse_compute(TRIG).expect("parse bindless-buffer shader");
        let words = spirv::lower_compute(&module).expect("lower bindless-buffer shader to SPIR-V");
        let mut at = 5usize;
        let mut runtime_descriptor_array = false;
        let mut descriptor_indexing_extension = false;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let opcode = words[at] & 0xffff;
            assert!(
                wc > 0 && at + wc <= words.len(),
                "malformed SPIR-V instruction at word {at}"
            );
            if opcode == 17 && wc == 2 && words[at + 1] == 5302 {
                runtime_descriptor_array = true;
            }
            if opcode == 10 {
                let bytes: Vec<u8> = words[at + 1..at + wc]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|byte| *byte != 0)
                    .collect();
                descriptor_indexing_extension |= bytes == b"SPV_EXT_descriptor_indexing";
            }
            at += wc;
        }
        assert!(
            runtime_descriptor_array,
            "missing RuntimeDescriptorArray capability"
        );
        assert!(
            descriptor_indexing_extension,
            "missing SPV_EXT_descriptor_indexing extension"
        );
    }

    #[test]
    fn scatter_add_lowers_on_all_backends_and_has_spirv_atomic_extension() {
        let module = parse_compute(SCATTER_ADD).expect("parse scatter_add");
        let hip_source = hip::lower_compute(&module)
            .expect("lower scatter_add to HIP")
            .source;
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower scatter_add to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower scatter_add to MSL")
            .source;
        assert!(hip_source.contains("atomicAdd(&out_["));
        assert!(cuda_source.contains("atomicAdd(&out_["));
        assert!(msl_source.contains("device atomic_float* out"));
        assert!(msl_source.contains("atomic_fetch_add_explicit(&out_["));
        assert!(msl_source.contains("memory_order_relaxed"));

        let words = spirv::lower_compute(&module).expect("lower scatter_add to SPIR-V");
        let mut at = 5usize;
        let mut atomic_fadds = 0;
        let mut atomic_float_caps = 0;
        let mut atomic_extension = false;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let opcode = words[at] & 0xffff;
            assert!(
                wc > 0 && at + wc <= words.len(),
                "malformed SPIR-V instruction at word {at}"
            );
            if opcode == 6035 {
                assert_eq!(wc, 7, "malformed OpAtomicFAddEXT");
                atomic_fadds += 1;
            }
            if opcode == 17 && wc == 2 && words[at + 1] == 6033 {
                atomic_float_caps += 1;
            }
            if opcode == 10 {
                let bytes: Vec<u8> = words[at + 1..at + wc]
                    .iter()
                    .flat_map(|word| word.to_le_bytes())
                    .take_while(|byte| *byte != 0)
                    .collect();
                atomic_extension |= bytes == b"SPV_EXT_shader_atomic_float_add";
            }
            at += wc;
        }
        assert_eq!(atomic_fadds, 1, "missing OpAtomicFAddEXT");
        assert_eq!(
            atomic_float_caps, 1,
            "missing AtomicFloat32AddEXT capability"
        );
        assert!(
            atomic_extension,
            "missing SPV_EXT_shader_atomic_float_add extension"
        );
    }

    #[test]
    fn scatter_add_hip_exact_match_when_gpu_present() {
        let module = parse_compute(SCATTER_ADD).expect("parse scatter_add");
        let shader = hip::lower_compute(&module).expect("lower scatter_add to HIP");
        assert!(shader.source.contains("atomicAdd(&out_["));

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!("skipping HIP scatter proof: {} not found", hipcc.display());
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_scatter_add_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_scatter_add_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned N = 65536, BINS = 37;
    std::vector<float> idx(N), val(N), out(BINS, 0.0f), ref(BINS, 0.0f);
    for (unsigned i = 0; i < N; ++i) {{
        unsigned bin = (i * 17 + i / 11) % BINS;
        idx[i] = float(bin);
        val[i] = float((i % 4) + 1);
        ref[bin] += val[i];
    }}
    float *didx = nullptr, *dval = nullptr, *dout = nullptr;
    if (hipMalloc(&didx, idx.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&dval, val.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&dout, out.size()*sizeof(float)) != hipSuccess) return 2;
    hipMemcpy(didx, idx.data(), idx.size()*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(dval, val.data(), val.size()*sizeof(float), hipMemcpyHostToDevice);
    hipMemset(dout, 0, out.size()*sizeof(float));
    zsl_scatter_add<<<dim3((N+255)/256), dim3(256)>>>(didx, dval, dout, N);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(out.data(), dout, out.size()*sizeof(float), hipMemcpyDeviceToHost);
    unsigned mismatches = 0;
    for (unsigned i = 0; i < BINS; ++i) mismatches += out[i] != ref[i];
    std::printf("SCATTER_EXACT mismatches=%u\n", mismatches);
    hipFree(didx); hipFree(dval); hipFree(dout);
    return mismatches == 0 ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP scatter proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP scatter compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path)
            .output()
            .expect("run HIP scatter_add");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "HIP scatter_add failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP scatter_add: {}", stdout.trim());
    }

    #[test]
    fn tiled_gemm_spirv_has_workgroup_memory_and_barrier() {
        let module = parse_compute(TILED_GEMM).expect("parse tiled GEMM");
        assert_eq!(module.entry.shared.len(), 2);
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower tiled GEMM to CUDA")
            .source;
        let msl_source = msl::lower_compute(&module)
            .expect("lower tiled GEMM to MSL")
            .source;
        assert!(cuda_source.contains("__shared__ float as_tile[256]"));
        assert!(cuda_source.contains("threadIdx.x") && cuda_source.contains("blockIdx.y"));
        assert!(cuda_source.contains("__syncthreads()"));
        assert!(msl_source.contains("threadgroup float as_tile[256]"));
        assert!(msl_source.contains("thread_position_in_threadgroup"));
        assert!(msl_source.contains("threadgroup_position_in_grid"));
        assert!(msl_source.contains("threadgroup_barrier(mem_flags::mem_threadgroup)"));
        let words = spirv::lower_compute(&module).expect("lower tiled GEMM to SPIR-V");
        let mut at = 5usize;
        let mut workgroup_vars = 0;
        let mut barriers = 0;
        while at < words.len() {
            let wc = (words[at] >> 16) as usize;
            let opcode = words[at] & 0xffff;
            assert!(
                wc > 0 && at + wc <= words.len(),
                "malformed SPIR-V instruction at word {at}"
            );
            if opcode == 59 && wc >= 4 && words[at + 3] == 4 {
                workgroup_vars += 1;
            }
            if opcode == 224 {
                assert_eq!(wc, 4, "malformed OpControlBarrier");
                barriers += 1;
            }
            at += wc;
        }
        assert_eq!(
            at,
            words.len(),
            "SPIR-V instruction stream ended mid-instruction"
        );
        assert_eq!(workgroup_vars, 2, "missing Workgroup variables");
        assert_eq!(barriers, 2, "missing control barriers");
    }

    /// Workgroup memory only: the barrier must not order device buffers or textures.
    const SHARED_BARRIER: &str = r#"
        @workgroup_size(32)
        kernel shared_only(out: device mut buffer<f32>, id: global_id) {
            shared s: array<f32, 32>
            s[local_id().x] = 1.0
            shared_barrier()
            out[id.x] = s[local_id().x]
        }
    "#;

    #[test]
    fn shared_barrier_orders_only_workgroup_memory() {
        let module = parse_compute(SHARED_BARRIER).expect("parse shared_barrier");
        let msl_source = msl::lower_compute(&module)
            .expect("lower shared_barrier to MSL")
            .source;
        assert!(msl_source.contains("threadgroup_barrier(mem_flags::mem_threadgroup);"));
        assert!(!msl_source.contains("mem_device"));
        let cuda_source = cuda::lower_compute(&module)
            .expect("lower shared_barrier to CUDA")
            .source;
        assert!(cuda_source.contains("__syncthreads()"));
        let words = spirv::lower_compute(&module).expect("lower shared_barrier to SPIR-V");
        let constant = |value: u32| {
            let mut at = 5usize;
            let mut found = false;
            while at < words.len() {
                let wc = (words[at] >> 16) as usize;
                found |= words[at] & 0xffff == 43 && wc == 4 && words[at + 3] == value;
                at += wc;
            }
            found
        };
        assert!(constant(0x108), "shared barrier semantics missing");
        assert!(!constant(0x148), "shared barrier orders uniform memory");
    }

    #[test]
    fn tiled_gemm_hip_compiles_and_matches_reference_when_gpu_present() {
        let module = parse_compute(TILED_GEMM).expect("parse tiled GEMM");
        let shader = hip::lower_compute(&module).expect("lower tiled GEMM to HIP");
        assert!(shader.source.contains("__shared__ float as_tile[256]"));
        assert!(shader.source.contains("__syncthreads()"));

        let rocm = var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".into());
        let hipcc = Path::new(&rocm).join("bin/hipcc");
        if !hipcc.exists() {
            eprintln!(
                "skipping HIP compile/runtime proof: {} not found",
                hipcc.display()
            );
            return;
        }

        static NEXT: AtomicU64 = AtomicU64::new(0);
        let tag = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = temp_dir();
        let src_path = dir.join(format!("zsl_tiled_gemm_{}_{}.hip", id(), tag));
        let exe_path = dir.join(format!("zsl_tiled_gemm_{}_{}", id(), tag));
        let harness = format!(
            r#"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
{}
int main() {{
    int count = 0;
    if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {{ std::puts("SKIP_NO_HIP_GPU"); return 0; }}
    const unsigned M = 31, N = 29, K = 23;
    std::vector<float> a(M*K), b(K*N), c(M*N, 0.0f);
    for (unsigned i = 0; i < M*K; ++i) a[i] = float(int(i % 17) - 8) * 0.03125f;
    for (unsigned i = 0; i < K*N; ++i) b[i] = float(int(i % 13) - 6) * 0.025f;
    float *da = nullptr, *db = nullptr, *dc = nullptr;
    if (hipMalloc(&da, a.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&db, b.size()*sizeof(float)) != hipSuccess ||
        hipMalloc(&dc, c.size()*sizeof(float)) != hipSuccess) return 2;
    hipMemcpy(da, a.data(), a.size()*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(db, b.data(), b.size()*sizeof(float), hipMemcpyHostToDevice);
    hipMemset(dc, 0, c.size()*sizeof(float));
    zsl_tiled_gemm<<<dim3((N+15)/16, (M+15)/16), dim3(16,16)>>>(da, db, dc, M, N, K);
    if (hipDeviceSynchronize() != hipSuccess) return 3;
    hipMemcpy(c.data(), dc, c.size()*sizeof(float), hipMemcpyDeviceToHost);
    float max_err = 0.0f;
    for (unsigned row = 0; row < M; ++row) for (unsigned col = 0; col < N; ++col) {{
        float ref = 0.0f;
        for (unsigned q = 0; q < K; ++q) ref += a[row*K+q] * b[q*N+col];
        max_err = std::fmax(max_err, std::fabs(c[row*N+col] - ref));
    }}
    std::printf("MAX_ERR %.9g\n", max_err);
    hipFree(da); hipFree(db); hipFree(dc);
    return max_err < 1.0e-3f ? 0 : 4;
}}
"#,
            shader.source
        );
        write(&src_path, harness).expect("write HIP proof source");
        let compile = Command::new(&hipcc)
            .arg("-O2")
            .arg(&src_path)
            .arg("-o")
            .arg(&exe_path)
            .output()
            .expect("run hipcc");
        if !compile.status.success() {
            panic!(
                "HIP compilation failed:\n{}",
                String::from_utf8_lossy(&compile.stderr)
            );
        }
        let run = Command::new(&exe_path)
            .output()
            .expect("run HIP tiled GEMM");
        let _ = remove_file(&src_path);
        let _ = remove_file(&exe_path);
        let stdout = String::from_utf8_lossy(&run.stdout);
        assert!(
            run.status.success(),
            "HIP tiled GEMM failed: {stdout}\n{}",
            String::from_utf8_lossy(&run.stderr)
        );
        eprintln!("HIP tiled GEMM: {}", stdout.trim());
        if !stdout.contains("SKIP_NO_HIP_GPU") {
            let max_err: f32 = stdout.split_whitespace().last().unwrap().parse().unwrap();
            assert!(max_err < 1.0e-3, "HIP max error {max_err}");
        }
    }

    const TEXEL_KERNEL: &str = r#"
        push P { n: u32 }
        @workgroup_size(8, 8)
        kernel k(buf: device buffer<f32>, src: texture, dst: image, p: P, id: global_id) {
            let x = id.x
            let y = id.y
            if x < dst.width() && y < p.n {
                let u = (x + 0.5) / src.width()
                dst.store(x, y, src.load(x, y).r + buf[x], src.sample(u, 0.5).a, 0.0, 1.0)
            }
        }
    "#;

    #[test]
    fn texel_params_sit_after_buffers_in_the_push_block() {
        use crate::ir::reflection::reflect_compute;
        let module = parse_compute(TEXEL_KERNEL).expect("parse");
        let params: Vec<(String, u32, Option<u32>)> = reflect_compute(&module)
            .params
            .into_iter()
            .map(|p| (p.name, p.layout.offset, p.binding.map(|b| b.binding)))
            .collect();
        let want = [
            ("buf", 0, Some(0)),
            ("src", 4, Some(1)),
            ("dst", 8, Some(4)),
            ("n", 12, None),
        ];
        for ((name, offset, binding), (w_name, w_offset, w_binding)) in params.iter().zip(want) {
            assert_eq!(
                (name.as_str(), *offset, *binding),
                (w_name, w_offset, w_binding)
            );
        }
        assert_eq!(params.len(), want.len());
    }

    #[test]
    fn msl_binds_textures_then_images() {
        let module = parse_compute(TEXEL_KERNEL).expect("parse");
        let src = msl::lower_compute(&module).expect("lower to MSL").source;
        for want in [
            "texture2d<float> src [[texture(0)]]",
            "sampler src_smp [[sampler(0)]]",
            "texture2d<float, access::write> dst [[texture(1)]]",
            "src.read(uint2(x, y)).r",
            "src.sample(src_smp, float2(",
            "dst.write(float4(",
            "dst.get_width()",
        ] {
            assert!(src.contains(want), "missing `{want}` in\n{src}");
        }
    }

    #[test]
    fn msl_images_ask_only_for_the_access_they_use() {
        let module = parse_compute(
            r#"
            @workgroup_size(8, 8)
            kernel k(a: image, b: image, c: image, id: global_id) {
                if id.x < a.width() {
                    c.store(id.x, id.y, a.load(id.x, id.y).r + b.load(id.x, id.y).g, 0.0, 0.0, 1.0)
                    b.store(id.x, id.y, 0.0, 0.0, 0.0, 1.0)
                }
            }
        "#,
        )
        .expect("parse");
        let src = msl::lower_compute(&module).expect("lower to MSL").source;
        for want in [
            "texture2d<float, access::read> a [[texture(0)]]",
            "texture2d<float, access::read_write> b [[texture(1)]]",
            "texture2d<float, access::write> c [[texture(2)]]",
        ] {
            assert!(src.contains(want), "missing `{want}` in\n{src}");
        }
    }

    #[test]
    fn hip_and_cuda_turn_texel_kernels_down() {
        let module = parse_compute(TEXEL_KERNEL).expect("parse");
        assert!(hip::lower_compute(&module).is_err());
        assert!(cuda::lower_compute(&module).is_err());
    }

    #[test]
    fn texel_access_is_checked_when_parsing() {
        let kernel = |params: &str, body: &str| {
            format!("@workgroup_size(8)\nkernel k({params}, id: global_id) {{\n{body}\n}}")
        };
        for (params, body) in [
            ("t: image", "let a = t.sample(0.5, 0.5).r"),
            ("t: texture", "t.store(id.x, 0, 0.0, 0.0, 0.0, 1.0)"),
            ("t: texture", "let a = t.load(id.x, 0)"),
            ("t: texture", "let a = t.load(0.5, 0.5).r"),
            ("t: texture", "let a = t.sample(id.x, 0).r"),
            ("t: image", "t.store(id.x, 0, 1.0)"),
        ] {
            let src = kernel(params, body);
            assert!(parse_compute(&src).is_err(), "accepted:\n{src}");
        }
    }

    /// Loads NVRTC via `dlopen`, with no link-time dependency.
    #[cfg(unix)]
    mod nvrtc {
        use std::ffi::{CString, c_char, c_int, c_void};
        use std::mem::transmute;
        use std::ptr::{null, null_mut};

        #[cfg_attr(target_os = "linux", link(name = "dl"))]
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }

        type Create = unsafe extern "C" fn(
            *mut *mut c_void,
            *const c_char,
            *const c_char,
            c_int,
            *const *const c_char,
            *const *const c_char,
        ) -> c_int;
        type Compile = unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int;
        type LogSize = unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int;
        type Log = unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int;
        type Destroy = unsafe extern "C" fn(*mut *mut c_void) -> c_int;

        pub struct Nvrtc {
            create: Create,
            compile: Compile,
            log_size: LogSize,
            log: Log,
            destroy: Destroy,
        }

        impl Nvrtc {
            pub fn open(path: &str) -> Option<Self> {
                let c_path = CString::new(path).ok()?;
                // SAFETY: plain library load; the handle is never closed.
                let handle = unsafe { dlopen(c_path.as_ptr(), 2) };
                if handle.is_null() {
                    return None;
                }
                let sym = |name: &str| {
                    let c_name = CString::new(name).ok()?;
                    // SAFETY: symbol looked up by name in the loaded library.
                    let p = unsafe { dlsym(handle, c_name.as_ptr()) };
                    (!p.is_null()).then_some(p)
                };
                // SAFETY: each symbol has the NVRTC C signature declared above.
                unsafe {
                    Some(Self {
                        create: transmute::<*mut c_void, Create>(sym("nvrtcCreateProgram")?),
                        compile: transmute::<*mut c_void, Compile>(sym("nvrtcCompileProgram")?),
                        log_size: transmute::<*mut c_void, LogSize>(sym("nvrtcGetProgramLogSize")?),
                        log: transmute::<*mut c_void, Log>(sym("nvrtcGetProgramLog")?),
                        destroy: transmute::<*mut c_void, Destroy>(sym("nvrtcDestroyProgram")?),
                    })
                }
            }

            /// Returns the NVRTC log on failure.
            pub fn compile(
                &self,
                name: &str,
                src: &str,
                arch: &str,
                include: &str,
            ) -> Result<(), String> {
                let c_src = CString::new(src).map_err(|e| e.to_string())?;
                let c_name = CString::new(name).map_err(|e| e.to_string())?;
                let opts = [
                    CString::new(format!("--gpu-architecture={arch}"))
                        .map_err(|e| e.to_string())?,
                    CString::new(format!("-I{include}")).map_err(|e| e.to_string())?,
                    CString::new("-default-device").map_err(|e| e.to_string())?,
                ];
                let opt_ptrs: Vec<*const c_char> = opts.iter().map(|o| o.as_ptr()).collect();
                let mut prog: *mut c_void = null_mut();
                // SAFETY: pointers valid for the call. program destroyed on every path
                unsafe {
                    let created = (self.create)(
                        &mut prog,
                        c_src.as_ptr(),
                        c_name.as_ptr(),
                        0,
                        null(),
                        null(),
                    );
                    if created != 0 {
                        return Err(format!("nvrtcCreateProgram returned {created}"));
                    }
                    let rc = (self.compile)(prog, opt_ptrs.len() as c_int, opt_ptrs.as_ptr());
                    let mut size = 0usize;
                    (self.log_size)(prog, &mut size);
                    let mut log = vec![0u8; size.max(1)];
                    (self.log)(prog, log.as_mut_ptr().cast::<c_char>());
                    (self.destroy)(&mut prog);
                    if rc == 0 {
                        Ok(())
                    } else {
                        let end = log.iter().position(|&b| b == 0).unwrap_or(log.len());
                        Err(String::from_utf8_lossy(&log[..end]).into_owned())
                    }
                }
            }
        }
    }

    /// Compiles every ZSL kernel const for compute_70 and compute_80.
    ///
    /// Skipped unless `ZENGPU_NVRTC` (libnvrtc.so path) and `ZENGPU_CUDA_INCLUDE` (CUDA headers)
    /// are set.
    #[cfg(unix)]
    #[test]
    fn lowered_cuda_kernels_compile_with_nvrtc() {
        let (Ok(lib), Ok(include)) = (var("ZENGPU_NVRTC"), var("ZENGPU_CUDA_INCLUDE")) else {
            return;
        };
        let nvrtc = nvrtc::Nvrtc::open(&lib).expect("load ZENGPU_NVRTC");
        let kernels: [(&str, &str); 34] = [
            ("tiled_gemm", TILED_GEMM),
            ("vec_copy", VEC_COPY),
            ("typed_shared", TYPED_SHARED),
            ("frag_load_b_t", FRAG_LOAD_B_T),
            ("scatter_add", SCATTER_ADD),
            ("trig", TRIG),
            ("typed_buffers", TYPED_BUFFERS),
            ("copy_bf16", COPY_BF16),
            ("copy_f16", COPY_F16),
            ("finite_classify", FINITE_CLASSIFY),
            ("mul_add_f32", MUL_ADD_F32),
            ("subgroup_query", SUBGROUP_QUERY),
            ("subgroup_vote", SUBGROUP_VOTE),
            ("subgroup_ballot", SUBGROUP_BALLOT),
            ("subgroup_exchange", SUBGROUP_EXCHANGE),
            ("subgroup_shuffle_xor", SUBGROUP_SHUFFLE_XOR),
            ("subgroup_arithmetic", SUBGROUP_ARITHMETIC),
            ("subgroup_arithmetic_proof", SUBGROUP_ARITHMETIC_PROOF),
            ("workgroup_reduce", WORKGROUP_REDUCE),
            ("workgroup_reduce_proof", WORKGROUP_REDUCE_PROOF),
            ("dot4", DOT4),
            ("bitcast_pack", BITCAST_PACK),
            ("view_mma", VIEW_MMA),
            ("frag_mma", FRAG_MMA),
            ("frag_i8", FRAG_I8),
            ("frag_fn", FRAG_FN),
            ("frag_shared_ab", FRAG_SHARED_AB),
            ("rem", REM_KERNEL),
            ("select", SELECT_KERNEL),
            ("i32_cast", I32_KERNEL),
            ("byte_buffers", BYTE_KERNEL),
            ("packed", PACKED),
            ("texel_kernel", TEXEL_KERNEL),
            ("occupancy", OCCUPANCY_KERNEL),
        ];
        let mut failures = Vec::new();
        let mut checked = 0;
        for (name, src) in kernels {
            let module = parse_compute(src).expect("parse kernel constant");
            let text = match cuda::lower_compute(&module) {
                Ok(shader) => shader.source,
                Err(diag) => {
                    eprintln!("NVRTC skips {name}: {diag:?}");
                    continue;
                }
            };
            for arch in ["compute_70", "compute_80"] {
                if name == "frag_i8" && arch == "compute_70" {
                    continue;
                }
                checked += 1;
                if let Err(log) = nvrtc.compile(name, &text, arch, &include) {
                    failures.push(format!("{name} {arch}:\n{log}"));
                }
            }
        }
        eprintln!("NVRTC: {} of {checked} compilations failed", failures.len());
        assert!(
            failures.is_empty(),
            "NVRTC rejected:\n{}",
            failures.join("\n")
        );
    }
}

/// Every compute and graphics feature lowers on every backend, and the SPIR-V validates.
#[cfg(all(test, feature = "test-all-backends"))]
mod portability_tests {
    use crate::backend::spirv::graphics_ir::tests::validate;
    use crate::backend::{cuda, hip, msl, spirv};
    use crate::frontend::parser::{Shader, parse_zsl};

    fn kernel(params: &str, body: &str) -> String {
        format!(
            "@workgroup_size(64)\nkernel probe({params}o: device mut buffer<u32>, of: device mut buffer<f32>, ai: device mut buffer<i32>, id: global_id) {{\nlet i = id.x\nlet u = i * 3u\nlet x = bitcast_i32(u) - 7\nlet f = f32(u) * 0.5\n{body}\n}}\n"
        )
    }

    const COMPUTE: &[(&str, &str, &str)] = &[
        ("i32 bitwise", "", "o[i] = bitcast_u32((x & 3) | (x ^ 5))"),
        (
            "i32 shifts",
            "",
            "o[i] = bitcast_u32((x >> 2u) + (x << 1u))",
        ),
        ("integer sign", "", "o[i] = bitcast_u32(sign(x)) + sign(u)"),
        (
            "integer min/max/clamp/abs",
            "",
            "o[i] = bitcast_u32(clamp(abs(x), -5, 5) + min(x, 3)) + max(u, 7u)",
        ),
        (
            "i32 reduce and/or",
            "",
            "o[i] = bitcast_u32(subgroup_reduce_and(x) | subgroup_reduce_or(x))",
        ),
        (
            "integer workgroup reduce",
            "",
            "o[i] = workgroup_reduce_add(u) + bitcast_u32(workgroup_reduce_min(x)) + workgroup_reduce_max(u)",
        ),
        (
            "integer shuffles",
            "",
            "o[i] = subgroup_shuffle(u, 1u) + subgroup_broadcast(u, 0u) + bitcast_u32(subgroup_shuffle_xor(x, 1u))",
        ),
        (
            "ballot",
            "",
            "let m = subgroup_ballot(u > 3u)\no[i] = m.x + m.y + m.z + m.w + subgroup_ballot(x < 0).x",
        ),
        (
            "dot4 and bytes",
            "",
            "o[i] = bitcast_u32(dot4_i8(x, x, 3) + dot4_iu8(x, u, 1) + sbyte(u, 1u)) + dot4_u8(u, u, 2u) + byte(u, 2u)",
        ),
        (
            "i32 view",
            "",
            "shared sa: array<f16, 512>\nview si: array<i32> = sa\nsi[i % 256u] = x\nbarrier()\no[i] = bitcast_u32(si[0])",
        ),
        (
            "integer atomics",
            "",
            "atomic_add(o, 0u, u)\natomic_add(ai, 1u, x)\natomic_add(of, 2u, f)",
        ),
        (
            "atomics hand back the old value",
            "",
            "let at = atomic_add(o, 0u, 1u)\no[at + 1u] = u\nlet back: i32 = atomic_add(ai, 1u, x)\nai[2u] = back\nlet was = atomic_add(of, 2u, f)\nof[3u] = was",
        ),
        (
            "frag element access",
            "",
            "let c: frag<f32, 16, 16, acc> = frag_zero_acc()\nc = frag_set(c, 0u, f)\nof[i] = frag_get(c, 1u) + f32(frag_row(c, 1u) + frag_col(c, 1u) + frag_len(c))\nfrag_store(of, 0u, 16u, c)",
        ),
        (
            "i8 frag element access",
            "",
            "shared s: array<i8, 256>\nlet fa: frag<i8, 16, 16, a> = frag_load_a(s, 0u, 16u)\nfa = frag_set(fa, 0u, x)\no[i] = bitcast_u32(frag_get(fa, 1u))",
        ),
        (
            "i8 mma",
            "",
            "shared s: array<i8, 256>\nlet fa: frag<i8, 16, 16, a> = frag_load_a(s, 0u, 16u)\nlet fb: frag<i8, 16, 16, b> = frag_load_b_t(s, 0u, 16u)\nlet c: frag<i32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())\nfrag_store(ai, 0u, 16u, c)",
        ),
        (
            "shared barrier",
            "",
            "shared s: array<f32, 64>\ns[id.x] = f\nshared_barrier()\nof[i] = s[id.x]",
        ),
        (
            "f16 frags from f32 shared",
            "",
            "shared s: array<f32, 256>\nlet fa: frag<f16, 16, 16, a> = frag_load_a(s, 0u, 16u)\nlet fb: frag<f16, 16, 16, b> = frag_load_b_t(s, 0u, 16u)\nlet c: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())\nfrag_store(of, 0u, 16u, c)",
        ),
        (
            "f32 frags from f32 buffers",
            "src: device buffer<f32>, ",
            "let fa: frag<f32, 16, 16, a> = frag_load_a(src, 0u, 16u)\nlet fb: frag<f32, 16, 16, b> = frag_load_b_t(src, 0u, 16u)\nlet c: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())\nfrag_store(of, 0u, 16u, c)",
        ),
        (
            "f32 frags from f32 shared",
            "",
            "shared s: array<f32, 256>\nlet fa: frag<f32, 16, 16, a> = frag_load_a(s, 0u, 16u)\nlet fb: frag<f32, 16, 16, b> = frag_load_b(s, 0u, 16u)\nlet c: frag<f32, 16, 16, acc> = mma(fa, fb, frag_zero_acc())\nfrag_store(of, 0u, 16u, c)",
        ),
        (
            "f32 frag element access",
            "src: device buffer<f32>, ",
            "let fa: frag<f32, 16, 16, a> = frag_load_a(src, 0u, 16u)\nfa = frag_set(fa, 0u, f)\no[i] = bitcast_u32(frag_get(fa, 1u)) + frag_row(fa, 1u) + frag_col(fa, 1u) + frag_len(fa)",
        ),
    ];

    #[test]
    fn compute_features_lower_everywhere_and_validate() {
        for (name, params, body) in COMPUTE {
            let src = kernel(params, body);
            let Ok(Shader::Compute(m)) = parse_zsl(&src) else {
                panic!("{name}: does not parse\n{src}");
            };
            let words =
                spirv::lower_compute(&m).unwrap_or_else(|e| panic!("{name}: SPIR-V: {e:?}"));
            validate(&words);
            msl::lower_compute(&m).unwrap_or_else(|e| panic!("{name}: MSL: {e:?}"));
            hip::lower_compute(&m).unwrap_or_else(|e| panic!("{name}: HIP: {e:?}"));
            cuda::lower_compute(&m).unwrap_or_else(|e| panic!("{name}: CUDA: {e:?}"));
        }
    }

    #[test]
    fn graphics_features_lower_everywhere_and_validate() {
        for src in [
            "push P { mvp: mat4x4<f32> }\nvertex vs(@location(0) pos: f32x3, p: P) -> f32x4 {\nlet m = p.mvp\nm * pos.extend(1.0)\n}",
            "push P { n: u32 }\nvertex vs(vi: vertex_index, p: P) -> f32x4 {\nf32x4(f32(min(vi, p.n)), f32(max(vi, 2u)), f32(clamp(vi, 1u, 3u)), 1.0)\n}",
            "push P { n: u32 }\nfragment fs(@location(0) c: f32x3, s: device buffer<f32>, p: P) -> f32x4 {\nlet sum = f32x3(0.0, 0.0, 0.0)\nfor i in 0..4 {\nif i < p.n {\nlet at = i * 3\nsum = sum + f32x3(s[at], s[at + 1], s[at + 2])\n}\n}\nf32x4(c.x + sum.x, c.y + sum.y, c.z + sum.z, 1.0)\n}",
        ] {
            let Ok(Shader::Graphics(m)) = parse_zsl(src) else {
                panic!("does not parse\n{src}");
            };
            validate(&spirv::lower_graphics(&m).unwrap_or_else(|e| panic!("SPIR-V: {e:?}\n{src}")));
            msl::lower_graphics(&m).unwrap_or_else(|e| panic!("MSL: {e:?}\n{src}"));
        }
    }
}
