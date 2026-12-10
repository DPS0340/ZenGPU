use crate::ir::escape;
use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::fmt::Write;

use crate::backend::hip::HipShader;
use crate::backend::{ENTRY_SLOT, name_kernel};
use crate::frontend::diagnostic::{Diagnostic, DiagnosticCode};
use crate::ir::arena::TypeArena;
use crate::ir::node::{AtomicOp, BuiltinFn, IrBinOp, IrExpr, IrStmt, stmts_use_workgroup_reduce};
use crate::ir::typeck::{
    ComputeTypeCtx, StorageElem, private_array, storage_elem, type_of_compute_expr, u32_vec_lanes,
};
use crate::ir::types::{FloatFormat, IntWidth, Signedness, Type, TypeId};
use crate::ir::validate::check_uniformity;
use crate::ir::{EntryKind, Module, Mutability, ParamKind};

mod frag;

pub fn lower_compute(module: &Module) -> Result<HipShader, Diagnostic> {
    let module = &*escape::compute(module);
    check_uniformity(module)?;
    let e = &module.entry;
    let EntryKind::Compute {
        local_size,
        occupancy,
    } = e.kind;
    if e.params
        .iter()
        .any(|p| matches!(p.kind, ParamKind::Texture | ParamKind::Image))
    {
        return Err(Diagnostic::new(
            DiagnosticCode::Unsupported,
            "HIP has no texture or image params",
        ));
    }

    let mut locals: HashMap<&str, &'static str> = HashMap::new();
    let mut arrays: HashMap<&str, u32> = HashMap::new();
    for (n, t) in &e.locals {
        let cty = if let Some((elem, len)) = private_array(&module.types, *t) {
            arrays.insert(n.as_str(), len);
            hip_scalar(module.types.get(elem))?
        } else {
            match frag::hip_frag_type(&module.types, *t) {
                Some(cty) => cty,
                None => hip_scalar(module.types.get(*t))?,
            }
        };
        locals.insert(n.as_str(), cty);
    }

    let buffers: Vec<(&str, Mutability, TypeId)> = e
        .params
        .iter()
        .filter_map(|p| match &p.kind {
            ParamKind::Buffer { elem, mutability } => Some((p.name.as_str(), *mutability, *elem)),
            _ => None,
        })
        .collect();

    let scalars: Vec<(&str, TypeId)> = e
        .params
        .iter()
        .filter_map(|p| match &p.kind {
            ParamKind::Scalar(t) => Some((p.name.as_str(), *t)),
            _ => None,
        })
        .collect();

    let bf16_id = {
        let mut t = module.types.clone();
        t.bf16_id()
    };
    let bf16_buffers: HashSet<&str> = buffers
        .iter()
        .filter(|(_, _, elem)| *elem == bf16_id)
        .map(|(name, _, _)| *name)
        .collect();

    let f16_id = {
        let mut t = module.types.clone();
        t.f16_id()
    };
    let f16_buffers: HashSet<&str> = buffers
        .iter()
        .filter(|(_, _, elem)| *elem == f16_id)
        .map(|(name, _, _)| *name)
        .collect();
    let uses_workgroup_reduce = stmts_use_workgroup_reduce(&e.body);
    let block_size = local_size[0] * local_size[1] * local_size[2];
    if uses_workgroup_reduce && (local_size[1] != 1 || local_size[2] != 1) {
        return Err(Diagnostic::new(
            DiagnosticCode::Unsupported,
            format!(
                "ZSL: workgroup_reduce_* requires a 1D workgroup, got local_size {local_size:?}"
            ),
        ));
    }
    if uses_workgroup_reduce && !block_size.is_power_of_two() {
        return Err(Diagnostic::new(
            DiagnosticCode::Unsupported,
            format!(
                "ZSL: workgroup_reduce_* requires a power-of-two workgroup thread count, got {block_size}"
            ),
        ));
    }

    let mut s = String::new();

    let shared_has = |kind: StorageElem| {
        e.shared
            .iter()
            .any(|d| storage_elem(&module.types, d.elem) == Some(kind))
    };
    if !f16_buffers.is_empty() || shared_has(StorageElem::F16) {
        s.push_str(
            "__device__ __forceinline__ unsigned short f32_to_f16(float x) {\n\
             \x20   return __builtin_bit_cast(unsigned short, (_Float16)x);\n\
             }\n\
             __device__ __forceinline__ float f16_to_f32(unsigned short x) {\n\
             \x20   return (float)__builtin_bit_cast(_Float16, x);\n\
             }\n",
        );
    }
    if !bf16_buffers.is_empty() || shared_has(StorageElem::Bf16) {
        s.push_str(
            "__device__ __forceinline__ unsigned short f32_to_bf16(float x) {\n\
             \x20   unsigned int bits = __float_as_uint(x);\n\
             \x20   unsigned int bias = 0x7fffu + ((bits >> 16) & 1u);\n\
             \x20   if ((bits & 0x7fffffffu) > 0x7f800000u) {\n\
             \x20       return (unsigned short)((bits >> 16) | 0x40u);\n\
             \x20   }\n\
             \x20   return (unsigned short)((bits + bias) >> 16);\n\
             }\n\
             __device__ __forceinline__ float bf16_to_f32(unsigned short x) {\n\
             \x20   return __uint_as_float(((unsigned int)x) << 16);\n\
             }\n",
        );
    }

    s.push_str(
        "// Lane n is bit n % 32 of component n / 32.\n\
         __device__ __forceinline__ uint4 zsl_ballot(bool p) {\n\
         \x20   unsigned long long v = __ballot(p);\n\
         \x20   return make_uint4((unsigned int)v, (unsigned int)(v >> 32), 0u, 0u);\n\
         }\n\
         __device__ __forceinline__ int zsl_dot4_i8(int a, int b, int acc) {\n\
         #if defined(__GFX11__) || defined(__GFX12__)\n\
         \x20   return __builtin_amdgcn_sudot4(true, a, true, b, acc, false);\n\
         #else\n\
         \x20   unsigned int s = (unsigned int)acc;\n\
         \x20   for (int i = 0; i < 4; ++i) s += (unsigned int)((signed char)(a >> (8 * i)) * (signed char)(b >> (8 * i)));\n\
         \x20   return (int)s;\n\
         #endif\n\
         }\n\
         __device__ __forceinline__ unsigned int zsl_dot4_u8(unsigned int a, unsigned int b, unsigned int acc) {\n\
         #if defined(__GFX11__) || defined(__GFX12__)\n\
         \x20   return (unsigned int)__builtin_amdgcn_sudot4(false, (int)a, false, (int)b, (int)acc, false);\n\
         #else\n\
         \x20   for (unsigned int i = 0; i < 4; ++i) acc += ((a >> (8 * i)) & 0xffu) * ((b >> (8 * i)) & 0xffu);\n\
         \x20   return acc;\n\
         #endif\n\
         }\n\
         __device__ __forceinline__ int zsl_dot4_iu8(int a, unsigned int b, int acc) {\n\
         #if defined(__GFX11__) || defined(__GFX12__)\n\
         \x20   return __builtin_amdgcn_sudot4(true, a, false, (int)b, acc, false);\n\
         #else\n\
         \x20   unsigned int s = (unsigned int)acc;\n\
         \x20   for (int i = 0; i < 4; ++i) s += (unsigned int)(((signed char)(a >> (8 * i))) * (int)((b >> (8 * i)) & 0xffu));\n\
         \x20   return (int)s;\n\
         #endif\n\
         }\n",
    );

    s.push_str(r#"
typedef unsigned short zsl_u16x2 __attribute__((ext_vector_type(2)));
typedef _Float16 zsl_f16x2 __attribute__((ext_vector_type(2)));
// Rust `as` from f32: NaN -> 0, saturate at the i32 bounds, truncate.
__device__ __forceinline__ float zsl_f16_lo(unsigned int x) { return (float)__builtin_bit_cast(_Float16, (unsigned short)(x & 0xffffu)); }
__device__ __forceinline__ float zsl_f16_hi(unsigned int x) { return (float)__builtin_bit_cast(_Float16, (unsigned short)(x >> 16)); }
__device__ __forceinline__ unsigned int zsl_pack_f16x2(float lo, float hi) {
    return (unsigned int)__builtin_bit_cast(unsigned short, (_Float16)lo) | ((unsigned int)__builtin_bit_cast(unsigned short, (_Float16)hi) << 16);
}
__device__ __forceinline__ float zsl_bitcast_f32(unsigned int x) { return __builtin_bit_cast(float, x); }
__device__ __forceinline__ unsigned int zsl_bitcast_u32(float x) { return __builtin_bit_cast(unsigned int, x); }
__device__ __forceinline__ unsigned int zsl_bitcast_u32(int x) { return (unsigned int)x; }
__device__ __forceinline__ unsigned int zsl_bitcast_u32(unsigned int x) { return x; }
__device__ __forceinline__ int zsl_bitcast_i32(unsigned int x) { return (int)x; }
__device__ __forceinline__ unsigned int zsl_byte(unsigned int x, unsigned int i) { return (x >> (8u * (i & 3u))) & 0xffu; }
__device__ __forceinline__ int zsl_sbyte(unsigned int x, unsigned int i) { return (int)(signed char)((x >> (8u * (i & 3u))) & 0xffu); }
__device__ __forceinline__ int zsl_f32_to_i32(float x) {
    if (x != x) return 0;
    if (x >= 2147483648.0f) return 2147483647;
    if (x <= -2147483648.0f) return (-2147483647 - 1);
    return (int)x;
}
__device__ __forceinline__ unsigned int zsl_select(bool c, unsigned int a, unsigned int b) { return c ? a : b; }
__device__ __forceinline__ int zsl_select(bool c, int a, int b) { return c ? a : b; }
__device__ __forceinline__ float zsl_select(bool c, float a, float b) { return c ? a : b; }
__device__ __forceinline__ unsigned int zsl_pk_add_u16(unsigned int a, unsigned int b) {
    return __builtin_bit_cast(unsigned int, __builtin_bit_cast(zsl_u16x2, a) + __builtin_bit_cast(zsl_u16x2, b));
}
__device__ __forceinline__ unsigned int zsl_pk_mul_u16(unsigned int a, unsigned int b) {
    return __builtin_bit_cast(unsigned int, __builtin_bit_cast(zsl_u16x2, a) * __builtin_bit_cast(zsl_u16x2, b));
}
__device__ __forceinline__ unsigned int zsl_pk_mad_u16(unsigned int a, unsigned int b, unsigned int c) {
    return zsl_pk_add_u16(zsl_pk_mul_u16(a, b), c);
}
__device__ __forceinline__ unsigned int zsl_pk_add_f16(unsigned int a, unsigned int b) {
    return __builtin_bit_cast(unsigned int, __builtin_bit_cast(zsl_f16x2, a) + __builtin_bit_cast(zsl_f16x2, b));
}
__device__ __forceinline__ unsigned int zsl_pk_mul_f16(unsigned int a, unsigned int b) {
    return __builtin_bit_cast(unsigned int, __builtin_bit_cast(zsl_f16x2, a) * __builtin_bit_cast(zsl_f16x2, b));
}
__device__ __forceinline__ unsigned int zsl_pk_fma_f16(unsigned int a, unsigned int b, unsigned int c) {
    return __builtin_bit_cast(unsigned int, __builtin_elementwise_fma(__builtin_bit_cast(zsl_f16x2, a), __builtin_bit_cast(zsl_f16x2, b), __builtin_bit_cast(zsl_f16x2, c)));
}
// v_dot2_f32_f16 (gfx11, gfx12): within 1e-4 of the largest term.
__device__ __forceinline__ float zsl_dot2_f16(unsigned int a, unsigned int b, float acc) {
    zsl_f16x2 x = __builtin_bit_cast(zsl_f16x2, a);
    zsl_f16x2 y = __builtin_bit_cast(zsl_f16x2, b);
#if defined(__GFX11__) || defined(__GFX12__)
    return __builtin_amdgcn_fdot2(x, y, acc, false);
#else
    acc = acc + (float)x[0] * (float)y[0];
    return acc + (float)x[1] * (float)y[1];
#endif
}
__device__ __forceinline__ unsigned int zsl_funnel_shr(unsigned int hi, unsigned int lo, unsigned int s) {
    return __builtin_amdgcn_alignbit(hi, lo, s);
}
__device__ __forceinline__ unsigned int zsl_load_u32_at(const unsigned int* w, unsigned int off) {
    unsigned int lo = w[off >> 2];
    unsigned int hi = w[(off + 3u) >> 2];
    return __builtin_amdgcn_alignbyte(hi, lo, off & 3u);
}
__device__ __forceinline__ unsigned int zsl_byte_perm(unsigned int a, unsigned int b, unsigned int sel) {
#if __has_builtin(__builtin_amdgcn_perm)
    unsigned int bytes = (sel & 7u) | ((sel & 0x70u) << 4) | ((sel & 0x700u) << 8) | ((sel & 0x7000u) << 12);
    return __builtin_amdgcn_perm(b, a, bytes);
#else
    unsigned int r = 0;
    for (unsigned int i = 0; i < 4; ++i) {
        unsigned int k = (sel >> (4 * i)) & 7u;
        unsigned int w = k < 4u ? a : b;
        r |= ((w >> (8 * (k & 3u))) & 0xffu) << (8 * i);
    }
    return r;
#endif
}
"#);

    let kernel_start = s.len();
    let waves = match occupancy.waves_per_eu {
        Some((min, Some(max))) => format!(" __attribute__((amdgpu_waves_per_eu({min}, {max})))"),
        Some((min, None)) => format!(" __attribute__((amdgpu_waves_per_eu({min})))"),
        None => String::new(),
    };
    let bounds = occupancy.launch_bounds(local_size);
    let _ = writeln!(
        s,
        "extern \"C\" __global__ __launch_bounds__({bounds}){waves}"
    );
    let _ = writeln!(s, "{ENTRY_SLOT}");

    for (i, (name, mutability, elem)) in buffers.iter().enumerate() {
        let comma = if i + 1 < buffers.len() + scalars.len() {
            ","
        } else {
            ""
        };
        match mutability {
            Mutability::Read => {
                let ty = hip_buffer_elem(module.types.get(*elem))?;
                let _ = writeln!(s, "    const {ty}* __restrict__ {name}{comma}");
            }
            Mutability::ReadWrite => {
                let ty = hip_buffer_elem(module.types.get(*elem))?;
                let _ = writeln!(s, "    {ty}* __restrict__ {name}{comma}");
            }
        }
    }

    for (i, (name, ty)) in scalars.iter().enumerate() {
        let comma = if i + 1 < scalars.len() { "," } else { "" };
        let cty = hip_scalar(module.types.get(*ty))?;
        let _ = writeln!(s, "    {cty} zsl_pc_{name}{comma}");
    }

    s.push_str(") {\n");
    let body_start = s.len();

    let aligned = e.shared.iter().any(|d| d.view_of.is_some());
    for shared in &e.shared {
        let cty = shared_c_type(&module.types, shared.elem)?;
        match &shared.view_of {
            None => {
                let align = if aligned { "__align__(16) " } else { "" };
                let _ = writeln!(
                    s,
                    "    __shared__ {align}{cty} {}[{}];",
                    shared.name, shared.len
                );
            }
            Some(base) => {
                let _ = writeln!(
                    s,
                    "    {cty}* {} = reinterpret_cast<{cty}*>({base});",
                    shared.name
                );
            }
        }
    }
    if uses_workgroup_reduce {
        let _ = writeln!(s, "    __shared__ float __zsl_wg_reduce_f32[{block_size}];");
    }

    let _ = writeln!(
        s,
        "    unsigned int zsl_gx = blockIdx.x * blockDim.x + threadIdx.x;"
    );
    let _ = writeln!(
        s,
        "    unsigned int zsl_gy = blockIdx.y * blockDim.y + threadIdx.y;"
    );
    let _ = writeln!(
        s,
        "    unsigned int zsl_gz = blockIdx.z * blockDim.z + threadIdx.z;"
    );

    let ctx = Ctx {
        locals,
        arrays,
        bf16_buffers,
        f16_buffers,
        type_ctx: ComputeTypeCtx {
            locals: e.locals.iter().cloned().collect(),
            shared: e.shared.iter().map(|d| (d.name.clone(), d.elem)).collect(),
            scalars: scalars
                .iter()
                .map(|(name, ty)| ((*name).to_string(), *ty))
                .collect(),
            buffers: buffers
                .iter()
                .map(|(name, _, ty)| ((*name).to_string(), *ty))
                .collect(),
        },
        types: RefCell::new(module.types.clone()),
        block_size,
        local_size,
        frag_used: Cell::new(false),
        f32_mma: Cell::new(false),
    };
    for st in &e.body {
        emit_stmt(&mut s, &ctx, st, 1)?;
    }

    s.push_str("}\n");
    if ctx.f32_mma.get() {
        s.insert_str(body_start, &frag::mma_prologue(local_size, block_size));
    }
    if ctx.frag_used.get() {
        s.insert_str(kernel_start, frag::FRAG_PRELUDE);
    }

    let (source, entry) = name_kernel(s, &e.name);
    Ok(HipShader {
        source,
        entry,
        buffer_count: buffers.len() as u32,
        has_scalars: !scalars.is_empty(),
        local_size,
    })
}

struct Ctx<'a> {
    locals: HashMap<&'a str, &'static str>,
    /// Private `array<T, N>` locals and their lengths; `locals` holds the element type.
    arrays: HashMap<&'a str, u32>,
    bf16_buffers: HashSet<&'a str>,
    f16_buffers: HashSet<&'a str>,
    type_ctx: ComputeTypeCtx,
    types: RefCell<TypeArena>,
    block_size: u32,
    /// Workgroup dimensions, to pick each wave's f32 `mma` scratch.
    local_size: [u32; 3],
    frag_used: Cell<bool>,
    /// An f32 `mma` was emitted: the kernel needs its scratch.
    f32_mma: Cell<bool>,
}

fn is_i32(ctx: &Ctx<'_>, expr: &IrExpr) -> bool {
    let ty = expr_type_id(ctx, expr);
    ty == ctx.types.borrow_mut().i32_id()
}

fn expr_type_id(ctx: &Ctx<'_>, expr: &IrExpr) -> TypeId {
    let mut types = ctx.types.borrow_mut();
    type_of_compute_expr(expr, &ctx.type_ctx, &mut types)
}

/// `u8` buffers load zero-extended. f16 and bf16 shared elements are `unsigned short` bits,
/// converted on each access.
fn shared_c_type(types: &TypeArena, elem: TypeId) -> Result<&'static str, Diagnostic> {
    if let Some(lanes) = u32_vec_lanes(types, elem) {
        return Ok(if lanes == 2 { "uint2" } else { "uint4" });
    }
    Ok(match storage_elem(types, elem) {
        Some(StorageElem::F32) => "float",
        Some(StorageElem::F16 | StorageElem::Bf16) => "unsigned short",
        Some(StorageElem::I8) => "signed char",
        Some(StorageElem::U8) => "unsigned char",
        Some(StorageElem::I32) => "int",
        Some(StorageElem::U32) => "unsigned int",
        Some(StorageElem::U64) => "unsigned long long",
        None => {
            return Err(Diagnostic::new(
                DiagnosticCode::Unsupported,
                "HIP: unsupported shared array element type",
            ));
        }
    })
}

fn shared_kind(ctx: &Ctx<'_>, name: &str) -> Option<StorageElem> {
    let elem = *ctx.type_ctx.shared.get(name)?;
    storage_elem(&ctx.types.borrow(), elem)
}

fn buffer_is_u8(ctx: &Ctx<'_>, buf: &str) -> bool {
    ctx.type_ctx.buffers.get(buf).is_some_and(|elem| {
        ctx.types.borrow().get(*elem)
            == &Type::Int {
                width: IntWidth::W8,
                signedness: Signedness::Unsigned,
            }
    })
}

/// A device-buffer index with its `+` and `*` chains in 64 bits, so constant terms fold into
/// address offsets instead of each needing its own wrapped 32-bit address.
fn emit_buffer_index(ctx: &Ctx<'_>, e: &IrExpr) -> Result<String, Diagnostic> {
    let u32_id = ctx.types.borrow_mut().u32_id();
    Ok(match e {
        IrExpr::LitU32(v) => format!("{v}ull"),
        IrExpr::Binary {
            op: op @ (IrBinOp::Add | IrBinOp::Mul),
            lhs,
            rhs,
        } if expr_type_id(ctx, e) == u32_id => format!(
            "({} {} {})",
            emit_buffer_index(ctx, lhs)?,
            if *op == IrBinOp::Add { "+" } else { "*" },
            emit_buffer_index(ctx, rhs)?
        ),
        _ => format!("(unsigned long long)({})", emit_expr(ctx, e)?),
    })
}

fn expr_is_f32(ctx: &Ctx<'_>, expr: &IrExpr) -> bool {
    let ty = expr_type_id(ctx, expr);
    ty == ctx.types.borrow_mut().f32_id()
}

/// Mixed `i32`/`u32` operands unify to `i32`, as in SPIR-V. Bitwise and `&&`/`||` excluded.
fn is_mixed_sign_checked_op(op: IrBinOp) -> bool {
    matches!(
        op,
        IrBinOp::Add
            | IrBinOp::Sub
            | IrBinOp::Mul
            | IrBinOp::Div
            | IrBinOp::Rem
            | IrBinOp::Lt
            | IrBinOp::Le
            | IrBinOp::Gt
            | IrBinOp::Ge
            | IrBinOp::Eq
            | IrBinOp::Ne
    )
}

/// Builtins SPIR-V rejects unless all operands are `f32`. HIP and CUDA must reject the same set.
fn builtin_requires_f32(func: BuiltinFn) -> bool {
    matches!(
        func,
        BuiltinFn::Exp
            | BuiltinFn::FastExp
            | BuiltinFn::RoundEven
            | BuiltinFn::Tanh
            | BuiltinFn::Sin
            | BuiltinFn::Cos
            | BuiltinFn::Tan
            | BuiltinFn::Asin
            | BuiltinFn::Acos
            | BuiltinFn::Atan
            | BuiltinFn::Atan2
            | BuiltinFn::Log
            | BuiltinFn::Sqrt
            | BuiltinFn::Rsqrt
            | BuiltinFn::Floor
            | BuiltinFn::Ceil
            | BuiltinFn::Fract
            | BuiltinFn::IsNan
            | BuiltinFn::IsInf
            | BuiltinFn::IsFinite
            | BuiltinFn::Pow
            | BuiltinFn::Mix
            | BuiltinFn::MulAddF32
    )
}

fn indent(s: &mut String, depth: usize) {
    for _ in 0..depth {
        s.push_str("    ");
    }
}

fn is_frag_zero_acc(e: &IrExpr) -> bool {
    matches!(
        e,
        IrExpr::Builtin {
            func: BuiltinFn::FragZeroAcc,
            ..
        }
    )
}

fn is_frag_builtin(f: BuiltinFn) -> bool {
    matches!(
        f,
        BuiltinFn::FragZeroAcc
            | BuiltinFn::Mma
            | BuiltinFn::FragLen
            | BuiltinFn::FragRow
            | BuiltinFn::FragCol
            | BuiltinFn::FragGet
            | BuiltinFn::FragSet
    )
}

/// HIP spelling of a scalar [`Type`]. Non-scalar is an `Unsupported` diagnostic.
fn hip_scalar(ty: &Type) -> Result<&'static str, Diagnostic> {
    match ty {
        Type::Int {
            width: IntWidth::W32,
            signedness: Signedness::Unsigned,
        } => Ok("unsigned int"),
        Type::Int {
            width: IntWidth::W64,
            signedness: Signedness::Unsigned,
        } => Ok("unsigned long long"),
        Type::Int {
            width: IntWidth::W32,
            signedness: Signedness::Signed,
        } => Ok("int"),
        Type::Float {
            format: FloatFormat::F32,
        } => Ok("float"),
        Type::Bool => Ok("bool"),
        Type::Vector { lanes: 2, .. } => Ok("uint2"),
        Type::Vector { lanes: 4, .. } => Ok("uint4"),
        other => Err(Diagnostic::new(
            DiagnosticCode::Unsupported,
            format!("HIP backend: unsupported scalar type {other:?}"),
        )),
    }
}

/// HIP spelling of a buffer element [`Type`]. `bf16` is `unsigned short`, bit-exact with
/// `laminax-runtime`: round-to-nearest-even on store, zero-extend on load.
fn hip_buffer_elem(ty: &Type) -> Result<&'static str, Diagnostic> {
    match ty {
        Type::Int {
            width: IntWidth::W8,
            signedness: Signedness::Signed,
        } => Ok("signed char"),
        Type::Int {
            width: IntWidth::W8,
            signedness: Signedness::Unsigned,
        } => Ok("unsigned char"),
        Type::Float {
            format: FloatFormat::F32,
        } => Ok("float"),
        Type::Float {
            format: FloatFormat::Bf16,
        } => Ok("unsigned short"),
        Type::Vector { lanes: 2, .. } => Ok("uint2"),
        Type::Vector { lanes: 4, .. } => Ok("uint4"),
        Type::Float {
            format: FloatFormat::F16,
        } => Ok("unsigned short"),
        Type::Int {
            width: IntWidth::W32,
            signedness: Signedness::Unsigned,
        } => Ok("unsigned int"),
        Type::Int {
            width: IntWidth::W64,
            signedness: Signedness::Unsigned,
        } => Ok("unsigned long long"),
        Type::Int {
            width: IntWidth::W32,
            signedness: Signedness::Signed,
        } => Ok("int"),
        other => Err(Diagnostic::new(
            DiagnosticCode::Unsupported,
            format!("HIP backend: unsupported compute buffer element {other:?}"),
        )),
    }
}

fn emit_stmt(s: &mut String, ctx: &Ctx<'_>, stmt: &IrStmt, depth: usize) -> Result<(), Diagnostic> {
    match stmt {
        IrStmt::Let { name, init } => {
            let ty = ctx
                .locals
                .get(name.as_str())
                .copied()
                .unwrap_or("unsigned int");
            indent(s, depth);
            if let Some(len) = ctx.arrays.get(name.as_str()) {
                let _ = writeln!(s, "{ty} {name}[{len}] = {{}};");
                return Ok(());
            }
            if is_frag_zero_acc(init) {
                let _ = writeln!(s, "{ty} {name} = {{}};");
            } else {
                let _ = writeln!(s, "{} {} = {};", ty, name, emit_expr(ctx, init)?);
            }
        }
        IrStmt::AssignLocal { name, value } => {
            indent(s, depth);
            if is_frag_zero_acc(value) {
                let ty = ctx
                    .locals
                    .get(name.as_str())
                    .copied()
                    .unwrap_or("unsigned int");
                let _ = writeln!(s, "{name} = {ty}{{}};");
            } else {
                let _ = writeln!(s, "{} = {};", name, emit_expr(ctx, value)?);
            }
        }
        IrStmt::FragStore {
            src,
            offset,
            ld,
            value,
        } => {
            indent(s, depth);
            let _ = writeln!(s, "{}", frag::store_stmt(ctx, src, offset, ld, value)?);
        }
        IrStmt::AssignBuffer { buf, index, value } => {
            indent(s, depth);
            let idx = emit_buffer_index(ctx, index)?;
            let val = emit_expr(ctx, value)?;
            let val = if ctx.bf16_buffers.contains(buf.as_str()) {
                format!("f32_to_bf16({val})")
            } else if ctx.f16_buffers.contains(buf.as_str()) {
                format!("f32_to_f16({val})")
            } else {
                val
            };
            let _ = writeln!(s, "{buf}[{idx}] = {val};");
        }
        IrStmt::Atomic {
            op: aop,
            buf,
            index,
            value,
            compare,
            old,
        } => {
            indent(s, depth);
            // The value converts to the buffer's element type, which picks the overload.
            let cty = {
                let mut types = ctx.types.borrow_mut();
                match ctx.type_ctx.buffers.get(buf.as_str()) {
                    Some(&t) if t == types.u32_id() => "unsigned int",
                    Some(&t) if t == types.i32_id() => "int",
                    Some(&t) if t == types.u64_id() => "unsigned long long",
                    _ => "float",
                }
            };
            if let Some(old) = old {
                let _ = write!(s, "{cty} {old} = ");
            }
            let idx = emit_expr(ctx, index)?;
            let val = emit_expr(ctx, value)?;
            let call = if *aop == AtomicOp::CompareExchange {
                let cmp = emit_expr(
                    ctx,
                    compare.as_ref().ok_or_else(|| {
                        "ZSL: atomic_compare_exchange needs an expected value".to_string()
                    })?,
                )?;
                format!("atomicCAS(&{buf}[(unsigned int)({idx})], ({cty})({cmp}), ({cty})({val}))")
            } else {
                let name = match aop {
                    AtomicOp::Min => "atomicMin",
                    AtomicOp::Max => "atomicMax",
                    AtomicOp::And => "atomicAnd",
                    AtomicOp::Or => "atomicOr",
                    AtomicOp::Exchange => "atomicExch",
                    _ => "atomicAdd",
                };
                format!("{name}(&{buf}[(unsigned int)({idx})], ({cty})({val}))")
            };
            let _ = writeln!(s, "{call};");
        }
        IrStmt::AssignIndex {
            array,
            index,
            value,
        } => {
            indent(s, depth);
            let idx = emit_expr(ctx, index)?;
            let _ = writeln!(s, "{array}[{idx}] = {};", emit_expr(ctx, value)?);
        }
        IrStmt::AssignShared { name, index, value } => {
            indent(s, depth);
            let val = emit_expr(ctx, value)?;
            let val = match shared_kind(ctx, name) {
                Some(StorageElem::Bf16) => format!("f32_to_bf16({val})"),
                Some(StorageElem::F16) => format!("f32_to_f16({val})"),
                _ => val,
            };
            let _ = writeln!(s, "{}[{}] = {};", name, emit_expr(ctx, index)?, val);
        }
        IrStmt::Discard => {
            return Err(Diagnostic::new(
                DiagnosticCode::Internal,
                "discard is fragment-only and never reaches a compute backend",
            ));
        }
        IrStmt::ImageStore { .. } => {
            return Err(Diagnostic::new(
                DiagnosticCode::Internal,
                "kernels with image params are rejected before emission",
            ));
        }
        IrStmt::Barrier | IrStmt::SharedBarrier => {
            indent(s, depth);
            s.push_str("__syncthreads();\n");
        }
        IrStmt::If { cond, then, else_ } => {
            indent(s, depth);
            let _ = writeln!(s, "if ({}) {{", emit_expr(ctx, cond)?);
            for st in then {
                emit_stmt(s, ctx, st, depth + 1)?;
            }
            if let Some(els) = else_ {
                indent(s, depth);
                s.push_str("} else {\n");
                for st in els {
                    emit_stmt(s, ctx, st, depth + 1)?;
                }
            }
            indent(s, depth);
            s.push_str("}\n");
        }
        IrStmt::For { var, lo, hi, body } => {
            indent(s, depth);
            let _ = writeln!(
                s,
                "for (unsigned int {var} = {}; {var} < {}; {var}++) {{",
                emit_expr(ctx, lo)?,
                emit_expr(ctx, hi)?,
            );
            for st in body {
                emit_stmt(s, ctx, st, depth + 1)?;
            }
            indent(s, depth);
            s.push_str("}\n");
        }
        IrStmt::Eval(e) => {
            indent(s, depth);
            let _ = writeln!(s, "{};", emit_expr(ctx, e)?);
        }
    }
    Ok(())
}

fn emit_expr(ctx: &Ctx<'_>, e: &IrExpr) -> Result<String, Diagnostic> {
    Ok(match e {
        IrExpr::LitU32(v) => format!("{v}u"),
        IrExpr::LitU64(v) => format!("{v}ull"),
        IrExpr::LitF32(v) => {
            if v.is_nan() {
                "__builtin_nanf(\"\")".to_string()
            } else if *v == f32::INFINITY {
                "__builtin_inff()".to_string()
            } else if *v == f32::NEG_INFINITY {
                "(-__builtin_inff())".to_string()
            } else if v.fract() == 0.0 {
                format!("{v}.0f")
            } else {
                format!("{v}f")
            }
        }
        IrExpr::Local(n) => n.clone(),
        IrExpr::ScalarParam(n) => format!("zsl_pc_{n}"),
        IrExpr::BufferLoad { buf, index } => {
            let inner = format!("{}[{}]", buf, emit_expr(ctx, index)?);
            if ctx.bf16_buffers.contains(buf.as_str()) {
                format!("bf16_to_f32({inner})")
            } else if ctx.f16_buffers.contains(buf.as_str()) {
                format!("f16_to_f32({inner})")
            } else if buffer_is_u8(ctx, buf) {
                format!("((unsigned int)({inner}))")
            } else {
                inner
            }
        }
        IrExpr::SharedLoad { name, index } => {
            let inner = format!("{}[{}]", name, emit_expr(ctx, index)?);
            match shared_kind(ctx, name) {
                Some(StorageElem::Bf16) => format!("bf16_to_f32({inner})"),
                Some(StorageElem::F16) => format!("f16_to_f32({inner})"),
                Some(StorageElem::I8) => format!("((int)({inner}))"),
                Some(StorageElem::U8) => format!("((unsigned int)({inner}))"),
                _ => inner,
            }
        }
        IrExpr::GlobalId(0) => "zsl_gx".into(),
        IrExpr::GlobalId(1) => "zsl_gy".into(),
        IrExpr::GlobalId(2) => "zsl_gz".into(),
        IrExpr::GlobalId(n) => format!("/* bad GlobalId({n}) */ 0u"),
        IrExpr::LocalId(c) => format!("threadIdx.{}", ["x", "y", "z"][*c as usize]),
        IrExpr::GroupId(c) => format!("blockIdx.{}", ["x", "y", "z"][*c as usize]),
        IrExpr::Input(n) => n.clone(),
        IrExpr::FieldAccess { base, component } => {
            let field = ["x", "y", "z", "w"]
                .get(*component as usize)
                .copied()
                .unwrap_or("x");
            format!("{}.{}", emit_expr(ctx, base)?, field)
        }
        IrExpr::Index { array, index } if ctx.type_ctx.buffers.contains_key(array) => {
            format!("{array}[{}]", emit_buffer_index(ctx, index)?)
        }
        IrExpr::Index { array, index } => format!("{array}[{}]", emit_expr(ctx, index)?),
        IrExpr::Swizzle { .. }
        | IrExpr::Sample { .. }
        | IrExpr::SampleCompare { .. }
        | IrExpr::ArrayLit(_) => {
            return Err(Diagnostic::new(
                DiagnosticCode::Internal,
                "swizzles, arrays and texture samples are graphics-only and never reach a compute backend",
            ));
        }
        IrExpr::Texel { .. } | IrExpr::TexSize { .. } => {
            return Err(Diagnostic::new(
                DiagnosticCode::Internal,
                "kernels with texture params are rejected before emission",
            ));
        }
        IrExpr::Construct { ty, dim, args } => {
            let mut args_s = Vec::with_capacity(args.len());
            for a in args {
                args_s.push(emit_expr(ctx, a)?);
            }
            let u32_vec = ty.is_some_and(|t| u32_vec_lanes(&ctx.types.borrow(), t).is_some());
            let prefix = if u32_vec { "uint" } else { "float" };
            format!("{prefix}{}({})", dim, args_s.join(", "))
        }
        IrExpr::FragLoad {
            ty,
            src,
            offset,
            ld,
            trans,
        } => frag::load_expr(ctx, *ty, src, offset, ld, *trans)?,
        IrExpr::Builtin { func, args } if is_frag_builtin(*func) => {
            frag::builtin_expr(ctx, *func, args)?
        }
        IrExpr::Builtin { func, args } => {
            let mut args_s = Vec::with_capacity(args.len());
            for a in args {
                args_s.push(emit_expr(ctx, a)?);
            }
            if builtin_requires_f32(*func) && args.iter().any(|a| !expr_is_f32(ctx, a)) {
                return Err(Diagnostic::new(
                    DiagnosticCode::Unsupported,
                    format!("ZSL: {}() requires f32 operands", func.name()),
                ));
            }
            match func {
                BuiltinFn::FragZeroAcc
                | BuiltinFn::Mma
                | BuiltinFn::FragLen
                | BuiltinFn::FragRow
                | BuiltinFn::FragCol
                | BuiltinFn::FragGet
                | BuiltinFn::FragSet => {
                    return Err(Diagnostic::new(
                        DiagnosticCode::Internal,
                        "fragment builtin reached the scalar builtin path",
                    ));
                }
                BuiltinFn::Dot => format!("dot({}, {})", args_s[0], args_s[1]),
                BuiltinFn::Extend => format!("float4({}, {})", args_s[0], args_s[1]),
                BuiltinFn::U32 => format!("((unsigned int)({}))", args_s[0]),
                BuiltinFn::U64 => format!("((unsigned long long)({}))", args_s[0]),
                BuiltinFn::F32 => format!("((float)({}))", args_s[0]),
                BuiltinFn::Step | BuiltinFn::Smoothstep => {
                    return Err(Diagnostic::new(
                        DiagnosticCode::Internal,
                        "step and smoothstep are graphics-only",
                    ));
                }
                BuiltinFn::Abs
                | BuiltinFn::Sign
                | BuiltinFn::Min
                | BuiltinFn::Max
                | BuiltinFn::Clamp
                    if !expr_is_f32(ctx, e) =>
                {
                    // Integer forms. Operands convert to the call's type, as in arithmetic.
                    let cty = if is_i32(ctx, e) {
                        "int"
                    } else {
                        "unsigned int"
                    };
                    let c: Vec<String> = args_s.iter().map(|a| format!("(({cty})({a}))")).collect();
                    match func {
                        BuiltinFn::Abs if cty == "int" => format!("abs({})", c[0]),
                        BuiltinFn::Abs => c[0].clone(),
                        BuiltinFn::Sign if cty == "int" => {
                            format!("(({0} > 0) - ({0} < 0))", c[0])
                        }
                        BuiltinFn::Sign => format!("((unsigned int)({} != 0u))", c[0]),
                        BuiltinFn::Min => format!("min({}, {})", c[0], c[1]),
                        BuiltinFn::Max => format!("max({}, {})", c[0], c[1]),
                        _ => format!("min(max({}, {}), {})", c[0], c[1], c[2]),
                    }
                }
                BuiltinFn::Abs => format!("fabsf({})", args_s[0]),
                BuiltinFn::Sign => format!("(({0} > 0.0f) - ({0} < 0.0f))", args_s[0]),
                BuiltinFn::Exp => format!("expf({})", args_s[0]),
                BuiltinFn::FastExp => format!("__expf({})", args_s[0]),
                BuiltinFn::RoundEven => format!("rintf({})", args_s[0]),
                BuiltinFn::Tanh => format!("tanhf({})", args_s[0]),
                BuiltinFn::Sin => format!("sinf({})", args_s[0]),
                BuiltinFn::Cos => format!("cosf({})", args_s[0]),
                BuiltinFn::Tan => format!("tanf({})", args_s[0]),
                BuiltinFn::Asin => format!("asinf({})", args_s[0]),
                BuiltinFn::Acos => format!("acosf({})", args_s[0]),
                BuiltinFn::Atan => format!("atanf({})", args_s[0]),
                BuiltinFn::Atan2 => format!("atan2f({}, {})", args_s[0], args_s[1]),
                BuiltinFn::IsNan => format!("isnan({})", args_s[0]),
                BuiltinFn::IsInf => format!("isinf({})", args_s[0]),
                BuiltinFn::IsFinite => format!("isfinite({})", args_s[0]),
                BuiltinFn::Log => format!("logf({})", args_s[0]),
                BuiltinFn::Sqrt => format!("sqrtf({})", args_s[0]),
                BuiltinFn::Rsqrt => format!("rsqrtf({})", args_s[0]),
                BuiltinFn::Floor => format!("floorf({})", args_s[0]),
                BuiltinFn::Ceil => format!("ceilf({})", args_s[0]),
                BuiltinFn::Fract => format!("({0} - floorf({0}))", args_s[0]),
                BuiltinFn::Pow => format!("powf({}, {})", args_s[0], args_s[1]),
                BuiltinFn::Min => format!("fminf({}, {})", args_s[0], args_s[1]),
                BuiltinFn::Max => format!("fmaxf({}, {})", args_s[0], args_s[1]),
                BuiltinFn::Clamp => {
                    format!("fminf(fmaxf({}, {}), {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::Mix => format!(
                    "({0} + ({2}) * ({1} - {0}))",
                    args_s[0], args_s[1], args_s[2]
                ),
                BuiltinFn::Normalize => {
                    format!(
                        "(({0} > 0.0f) ? 1.0f : ({0} < 0.0f) ? -1.0f : 0.0f)",
                        args_s[0]
                    )
                }
                BuiltinFn::Length => format!("sqrtf(dot({0}, {0}))", args_s[0]),
                BuiltinFn::MulAddF32 => {
                    format!("fmaf({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::Dot4I8 => {
                    format!("zsl_dot4_i8({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::Dot4U8 => {
                    format!("zsl_dot4_u8({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::Dot4IU8 => {
                    format!("zsl_dot4_iu8({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::PkAddU16 => format!("zsl_pk_add_u16({}, {})", args_s[0], args_s[1]),
                BuiltinFn::PkMulU16 => format!("zsl_pk_mul_u16({}, {})", args_s[0], args_s[1]),
                BuiltinFn::PkMadU16 => {
                    format!(
                        "zsl_pk_mad_u16({}, {}, {})",
                        args_s[0], args_s[1], args_s[2]
                    )
                }
                BuiltinFn::PkAddF16 => format!("zsl_pk_add_f16({}, {})", args_s[0], args_s[1]),
                BuiltinFn::PkMulF16 => format!("zsl_pk_mul_f16({}, {})", args_s[0], args_s[1]),
                BuiltinFn::PkFmaF16 => {
                    format!(
                        "zsl_pk_fma_f16({}, {}, {})",
                        args_s[0], args_s[1], args_s[2]
                    )
                }
                BuiltinFn::Dot2F16 => {
                    format!("zsl_dot2_f16({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::Select => {
                    format!("zsl_select({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::F16Round => format!("((float)((_Float16)({})))", args_s[0]),
                BuiltinFn::I32 => {
                    if expr_is_f32(ctx, &args[0]) {
                        format!("zsl_f32_to_i32({})", args_s[0])
                    } else {
                        format!("((int)({}))", args_s[0])
                    }
                }
                BuiltinFn::FunnelShr => {
                    format!(
                        "zsl_funnel_shr({}, {}, {})",
                        args_s[0], args_s[1], args_s[2]
                    )
                }
                BuiltinFn::LoadU32At => {
                    let [IrExpr::BufferLoad { buf, index }] = args.as_slice() else {
                        return Err(Diagnostic::new(
                            DiagnosticCode::Internal,
                            "load_u32_at takes one buffer load",
                        ));
                    };
                    let off = emit_expr(ctx, index)?;
                    format!("zsl_load_u32_at((const unsigned int*)({buf}), {off})")
                }
                BuiltinFn::BytePerm => {
                    format!("zsl_byte_perm({}, {}, {})", args_s[0], args_s[1], args_s[2])
                }
                BuiltinFn::F16Lo => format!("zsl_f16_lo({})", args_s[0]),
                BuiltinFn::F16Hi => format!("zsl_f16_hi({})", args_s[0]),
                BuiltinFn::PackF16x2 => format!("zsl_pack_f16x2({}, {})", args_s[0], args_s[1]),
                BuiltinFn::BitcastF32 => format!("zsl_bitcast_f32({})", args_s[0]),
                BuiltinFn::BitcastU32 => format!("zsl_bitcast_u32({})", args_s[0]),
                BuiltinFn::BitcastI32 => format!("zsl_bitcast_i32({})", args_s[0]),
                BuiltinFn::Byte => format!("zsl_byte({}, {})", args_s[0], args_s[1]),
                BuiltinFn::SByte => format!("zsl_sbyte({}, {})", args_s[0], args_s[1]),
                BuiltinFn::SubgroupAny => {
                    format!("((bool)__any((int)({})))", args_s[0])
                }
                BuiltinFn::SubgroupAll => {
                    format!("((bool)__all((int)({})))", args_s[0])
                }
                BuiltinFn::SubgroupBallot => format!("zsl_ballot({})", args_s[0]),
                BuiltinFn::SubgroupBroadcast | BuiltinFn::SubgroupShuffle => {
                    format!("__shfl({}, (int)({}))", args_s[0], args_s[1])
                }
                BuiltinFn::SubgroupShuffleXor => match args.get(1) {
                    Some(IrExpr::LitU32(m)) if *m < 32 => {
                        format!("__shfl_xor({}, (int)({m}u), 32)", args_s[0])
                    }
                    _ => format!("__shfl_xor({}, (int)({}))", args_s[0], args_s[1]),
                },
                BuiltinFn::SubgroupShuffleUp => {
                    format!("__shfl_up({}, (unsigned int)({}))", args_s[0], args_s[1])
                }
                BuiltinFn::SubgroupShuffleDown => {
                    format!("__shfl_down({}, (unsigned int)({}))", args_s[0], args_s[1])
                }
                BuiltinFn::SubgroupReduceAdd
                | BuiltinFn::SubgroupReduceMin
                | BuiltinFn::SubgroupReduceMax
                | BuiltinFn::SubgroupReduceAnd
                | BuiltinFn::SubgroupReduceOr => {
                    let combine = match func {
                        BuiltinFn::SubgroupReduceAdd => "__zsl_v + __zsl_o",
                        BuiltinFn::SubgroupReduceMin if expr_is_f32(ctx, &args[0]) => {
                            "fminf(__zsl_v, __zsl_o)"
                        }
                        BuiltinFn::SubgroupReduceMin => "(__zsl_v < __zsl_o ? __zsl_v : __zsl_o)",
                        BuiltinFn::SubgroupReduceMax if expr_is_f32(ctx, &args[0]) => {
                            "fmaxf(__zsl_v, __zsl_o)"
                        }
                        BuiltinFn::SubgroupReduceMax => "(__zsl_v > __zsl_o ? __zsl_v : __zsl_o)",
                        BuiltinFn::SubgroupReduceAnd => "(__zsl_v & __zsl_o)",
                        BuiltinFn::SubgroupReduceOr => "(__zsl_v | __zsl_o)",
                        _ => unreachable!(),
                    };
                    format!(
                        "({{ auto __zsl_v = {}; for (unsigned int __zsl_off = warpSize / 2; __zsl_off > 0; __zsl_off /= 2) {{ auto __zsl_o = __shfl_xor(__zsl_v, __zsl_off); __zsl_v = {combine}; }} __zsl_v; }})",
                        args_s[0]
                    )
                }
                BuiltinFn::SubgroupScanInclusiveAdd => format!(
                    "({{ auto __zsl_v = {}; for (unsigned int __zsl_off = 1; __zsl_off < warpSize; __zsl_off *= 2) {{ auto __zsl_o = __shfl_up(__zsl_v, __zsl_off); if (__lane_id() >= __zsl_off) __zsl_v = __zsl_v + __zsl_o; }} __zsl_v; }})",
                    args_s[0]
                ),
                BuiltinFn::SubgroupScanExclusiveAdd => {
                    let zero = if expr_is_f32(ctx, &args[0]) {
                        "0.0f"
                    } else {
                        "0u"
                    };
                    format!(
                        "({{ auto __zsl_v = {}; for (unsigned int __zsl_off = 1; __zsl_off < warpSize; __zsl_off *= 2) {{ auto __zsl_o = __shfl_up(__zsl_v, __zsl_off); if (__lane_id() >= __zsl_off) __zsl_v = __zsl_v + __zsl_o; }} auto __zsl_incl = __zsl_v; auto __zsl_excl = __shfl_up(__zsl_incl, 1u); if (__lane_id() == 0) __zsl_excl = {zero}; __zsl_excl; }})",
                        args_s[0]
                    )
                }
                BuiltinFn::WorkgroupReduceAdd
                | BuiltinFn::WorkgroupReduceMin
                | BuiltinFn::WorkgroupReduceMax => {
                    // The float scratch holds any 32-bit operand type.
                    let float = expr_is_f32(ctx, &args[0]);
                    let cty = if float {
                        "float"
                    } else if is_i32(ctx, &args[0]) {
                        "int"
                    } else {
                        "unsigned int"
                    };
                    let combine = match (func, float) {
                        (BuiltinFn::WorkgroupReduceAdd, _) => "__zsl_v + __zsl_o",
                        (BuiltinFn::WorkgroupReduceMin, true) => "fminf(__zsl_v, __zsl_o)",
                        (BuiltinFn::WorkgroupReduceMax, true) => "fmaxf(__zsl_v, __zsl_o)",
                        (BuiltinFn::WorkgroupReduceMin, false) => "min(__zsl_v, __zsl_o)",
                        (BuiltinFn::WorkgroupReduceMax, false) => "max(__zsl_v, __zsl_o)",
                        _ => unreachable!(),
                    };
                    let mut steps = String::new();
                    let mut s = ctx.block_size / 2;
                    while s > 0 {
                        steps.push_str(&format!(
                            "if (threadIdx.x < {s}u) {{ auto __zsl_o = __zsl_s[threadIdx.x + {s}u]; auto __zsl_v = __zsl_s[threadIdx.x]; __zsl_s[threadIdx.x] = {combine}; }} __syncthreads(); "
                        ));
                        s /= 2;
                    }
                    format!(
                        "({{ {cty} *__zsl_s = reinterpret_cast<{cty} *>(__zsl_wg_reduce_f32); __syncthreads(); __zsl_s[threadIdx.x] = ({cty})({}); __syncthreads(); {steps} __zsl_s[0]; }})",
                        args_s[0]
                    )
                }
                BuiltinFn::SubgroupSize => "((unsigned int)warpSize)".to_string(),
                BuiltinFn::SubgroupLocalId => "__lane_id()".to_string(),
                BuiltinFn::SubgroupId => "(threadIdx.x / warpSize)".to_string(),
            }
        }
        IrExpr::Neg(inner) => format!("(-{})", emit_expr(ctx, inner)?),
        IrExpr::Binary { op, lhs, rhs } => {
            if *op == IrBinOp::Rem && expr_is_f32(ctx, lhs) {
                return Ok(format!(
                    "fmodf({}, {})",
                    emit_expr(ctx, lhs)?,
                    emit_expr(ctx, rhs)?
                ));
            }
            let op_s = match op {
                IrBinOp::Add => "+",
                IrBinOp::Sub => "-",
                IrBinOp::Mul => "*",
                IrBinOp::Div => "/",
                IrBinOp::Rem => "%",
                IrBinOp::Lt => "<",
                IrBinOp::Le => "<=",
                IrBinOp::Gt => ">",
                IrBinOp::Ge => ">=",
                IrBinOp::Eq => "==",
                IrBinOp::Ne => "!=",
                IrBinOp::And => "&&",
                IrBinOp::Or => "||",
                IrBinOp::BitAnd => "&",
                IrBinOp::BitOr => "|",
                IrBinOp::BitXor => "^",
                IrBinOp::Shl => "<<",
                IrBinOp::Shr => ">>",
            };
            let mut l = emit_expr(ctx, lhs)?;
            let mut r = emit_expr(ctx, rhs)?;
            if is_mixed_sign_checked_op(*op) {
                let (lt, rt) = (expr_type_id(ctx, lhs), expr_type_id(ctx, rhs));
                let (i32_id, u32_id) = {
                    let mut types = ctx.types.borrow_mut();
                    (types.i32_id(), types.u32_id())
                };
                if lt == i32_id && rt == u32_id {
                    r = format!("((int)({r}))");
                } else if lt == u32_id && rt == i32_id {
                    l = format!("((int)({l}))");
                }
            }
            if matches!(op, IrBinOp::Shl | IrBinOp::Shr) {
                // The count is masked to the width, as on every backend.
                let wide = expr_type_id(ctx, lhs) == ctx.types.borrow_mut().u64_id();
                r = format!("({r} & {})", if wide { 63 } else { 31 });
            }
            format!("({l} {op_s} {r})")
        }
    })
}
