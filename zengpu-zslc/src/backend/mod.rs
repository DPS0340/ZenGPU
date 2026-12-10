//! ZSL lowering backends. Each consumes the shared front-end IR; none defines the language.

#[cfg(feature = "metal")]
#[allow(dead_code, unused_imports)]
pub mod msl;

#[cfg(feature = "spirv")]
pub mod spirv;

#[cfg(feature = "hip")]
#[allow(dead_code, unused_imports)]
pub mod hip;

#[cfg(feature = "cuda")]
#[allow(dead_code, unused_imports)]
pub mod cuda;

/// Placeholder the HIP and CUDA emitters write for the kernel symbol until the body is known.
#[cfg(any(feature = "hip", feature = "cuda"))]
const ENTRY_SLOT: &str = "void zsl_kernel(";

/// Names the HIP or CUDA kernel `zsl_<name>`, or `zsl_kernel_<name>` if a helper in `source`
/// already uses that name, and writes it over [`ENTRY_SLOT`].
#[cfg(any(feature = "hip", feature = "cuda"))]
fn name_kernel(source: String, name: &str) -> (String, String) {
    let plain = format!("zsl_{name}");
    let symbol = if has_ident(&source, &plain) {
        format!("zsl_kernel_{name}")
    } else {
        plain
    };
    let source = source.replacen(ENTRY_SLOT, &format!("void {symbol}("), 1);
    (source, symbol)
}

#[cfg(any(feature = "hip", feature = "cuda"))]
fn has_ident(source: &str, ident: &str) -> bool {
    let word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    source.match_indices(ident).any(|(at, _)| {
        !source[..at].ends_with(word) && !source[at + ident.len()..].starts_with(word)
    })
}

#[cfg(all(test, feature = "hip", feature = "cuda"))]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use crate::backend::{cuda, hip};
    use crate::frontend::parser::parse_compute;

    fn entries(name: &str) -> [(String, String); 2] {
        let src = format!(
            "@workgroup_size(64)\nkernel {name}(out: device mut buffer<u32>, id: global_id) {{ out[id.x] = id.x }}"
        );
        let module = parse_compute(&src).expect("parse");
        let h = hip::lower_compute(&module).expect("hip");
        let c = cuda::lower_compute(&module).expect("cuda");
        [(h.entry, h.source), (c.entry, c.source)]
    }

    #[test]
    fn kernel_symbol_carries_source_name() {
        for (entry, source) in entries("moe_count") {
            assert_eq!(entry, "zsl_moe_count");
            assert!(source.contains("void zsl_moe_count("), "{source}");
            assert!(!source.contains("zsl_kernel"));
        }
        for (entry, source) in entries("byte_perm") {
            assert_eq!(entry, "zsl_kernel_byte_perm");
            assert!(source.contains("void zsl_kernel_byte_perm("));
        }
    }
}
