# ZenGPU

Early GPU runtime for Rust: one device model for graphics and compute,
and ZSL, a Rust-flavoured shader language that compiles to every backend.

> Early API. Check the backend status below before enabling optional paths.

Resource handles preserve a process-unique table identity as well as their slot
and generation. Handles from another device, including a replacement device,
are rejected. Keep the complete typed handle in wrappers; code that reconstructs
one must use `Handle::from_owned_parts(index, generation, owner)`.
`Handle::from_parts` now creates an invalid, unowned sentinel. Raw bindless slot
indices in `Bindings` remain local to the submitting device.

Built-in array and BLAS operations validate contiguous layouts and buffer
capacity before recording, and recheck full handles before submission. An
`OpList` must run on its pool's underlying device. Custom HAL implementations
must provide the nonblocking `GpuDevice::buffer_size` query to use these
helpers. Raw slot-based dispatches can opt into full-handle checks with
`OpList::require_buffer`.

## Quick Start

```toml
[dependencies]
zengpu = "0.2.0"
```

```rust,ignore
use zengpu::{ZslShader, zsl};

const SCALE: ZslShader = zsl!(
    push Push { n: u32, scale: f32 }
    @workgroup_size(64)
    kernel scale(p: Push, src: device buffer<f32>, dst: device mut buffer<f32>, id: global_id) {
        let i = id.x
        if i < p.n {
            dst[i] = src[i] * p.scale
        }
    }
);
```

One `zsl!` gives SPIR-V, HIP, CUDA and MSL; `ZslShader::for_backend` picks one.
`zengpu::native` names the platform's graphics backend (Metal on macOS, Vulkan elsewhere) and `native::shader` picks its artifact.

## Support

| Backend | Graphics | Compute | Platforms |
| --- | --- | --- | --- |
| Vulkan 1.2 (`vulkan`, default) | yes | yes | Windows, Linux, macOS via MoltenVK |
| Metal (`metal`, default) | yes | yes | macOS |
| HIP/ROCm (`hip`) | no | yes | Linux |
| CUDA (`cuda`) | no | yes | Linux, Windows |
| CPU (`cpu`) | no | yes | all, for conformance tests |

GPU image codec calls are reserved through `image_codec_caps`, `decode_image`
and `encode_image`. Every current backend reports no codec support and returns
`Unsupported`; there is no implicit CPU codec fallback.

Other features: `compute` (default) for device arrays, pooling and
elementwise kernels. GEMM and other BLAS routines live in the ZenBLAS repo.

HIP loads ROCm at run time, so building needs no ROCm and an app built with
`hip` still starts where ROCm is missing (the backend then has no adapters).
It needs ROCm 5.0 or newer at run time and compiles kernels with hipRTC for the exact
gfx target, so RDNA 1 (RX 5000), RDNA 2 laptop parts and other GPUs missing
from AMD's support list run without `HSA_OVERRIDE_GFX_VERSION`. On RDNA 1/2 it
sets `HSA_ENABLE_SDMA=0` before `hipInit` unless you set it yourself or set
`ZENGPU_HIP_NO_ENV_WORKAROUNDS=1`. Peer-to-peer copies are on for CDNA and off
for consumer RDNA; `ZENGPU_HIP_P2P=1` or `0` overrides that.
Set `DeviceRequest::pipeline_cache_path` to keep compiled HIP kernels in
`<path>.hip/`: a kernel then loads in under a millisecond instead of the
~250 ms hipRTC takes.
Waiting threads poll for 200 us, then block rather than spin
(`ZENGPU_HIP_SYNC=spin`, `yield` or `block` picks HIP's wait mode; `block` is
the default). Freed buffers are cached per device for reuse, and the
rest are released on a background thread, so destroying a buffer never
waits for running kernels.

ZSL covers compute, vertex and fragment shaders: bindless buffers
(`u32`/`i32`/`f32`/`bf16`/`f16`), push constants, vectors and matrices,
`if`/`for`, shared memory, atomics, subgroup and workgroup reductions.
Graphics adds swizzles, constant arrays, `vertex_index`/`frag_coord`, bindless
texture sampling, `discard` and dual-source output. Clip space is Vulkan's (+y down) on every backend; MSL output flips y to match.

A kernel may bind one host buffer to two params of different element types
(for example `buffer<f16>` and `buffer<u32x4>`). The backends do not track that
aliasing, so put a `barrier()` between a write through one param and a read
through the other. A `view` declared in a kernel body (`view v: array<u32x4> = s`)
reinterprets shared array `s` as `u32`, `u32x2` or `u32x4` elements over the same
bytes. On Vulkan that needs `VK_KHR_workgroup_memory_explicit_layout`.

Limits: no structs, modules or recursion in ZSL yet. Asynchronous transfer
support and built-in kernel dtypes vary by backend; CUDA supports
submission-based uploads and readbacks. Vulkan stores `bf16`/`f16` buffers
as packed 32-bit words.

## Examples

```bash
cargo run --example vec_add
cargo run --example cube
cargo run --release --features hip --example heavy_compute
```

More in [`examples/`](examples/).

## Crates

Depend on `zengpu`. Subcrates: `zengpu-hal` (types and traits), one per
backend (`zengpu-vulkan`, `-metal`, `-hip`, `-cuda`, `-cpu`),
`zengpu-compute`, `zengpu-shader` and `zengpu-zsl` (shaders),
`zengpu-spv` (SPIR-V checks).

## Building

Rust 1.88+. Vulkan needs a driver with descriptor indexing.

Metal needs nothing extra. For Vulkan on macOS:

```sh
brew install vulkan-loader molten-vk
```

Before publishing Metal support, run the offscreen graphics and transfer
regressions on a real Mac. This mode fails if no Metal adapter opens and prints
the selected adapter:

```sh
ZENGPU_REQUIRE_METAL=1 cargo test -p zengpu-metal graphics_tests -- --test-threads=1 --nocapture
```

## License

[Apache-2.0](LICENSE).
