pub mod compute;

pub use compute::lower_compute;

pub struct CudaShader {
    pub source: String,
    /// Kernel symbol: `zsl_<name>` for `kernel <name>`.
    pub entry: String,
    pub buffer_count: u32,
    pub has_scalars: bool,
    pub local_size: [u32; 3],
}
