use super::*;

pub(super) fn bin(op: IrBinOp, lhs: IrExpr, rhs: IrExpr) -> IrExpr {
    IrExpr::Binary {
        op,
        lhs: Box::new(lhs),
        rhs: Box::new(rhs),
    }
}

/// An untyped integer literal becomes `u64`, and so does the untyped left side of a shift, since
/// a shift keeps its left operand's type. Other expressions are unchanged.
pub(super) fn widen_u64_literal(expr: IrExpr) -> IrExpr {
    match expr {
        IrExpr::LitU32(v) => IrExpr::LitU64(u64::from(v)),
        IrExpr::Binary {
            op: op @ (IrBinOp::Shl | IrBinOp::Shr),
            lhs,
            rhs,
        } => bin(op, widen_u64_literal(*lhs), *rhs),
        other => other,
    }
}

/// Renames `Local`s per `map`. Names absent from `map` stay as they are.
///
/// Also inlines `fn` bodies at call sites.
pub(super) fn rename_expr(expr: &IrExpr, map: &HashMap<String, String>) -> IrExpr {
    let renamed = |name: &String| map.get(name).cloned().unwrap_or_else(|| name.clone());
    match expr {
        IrExpr::LitU32(v) => IrExpr::LitU32(*v),
        IrExpr::LitU64(v) => IrExpr::LitU64(*v),
        IrExpr::LitF32(v) => IrExpr::LitF32(*v),
        IrExpr::Local(name) => IrExpr::Local(renamed(name)),
        IrExpr::ScalarParam(name) => IrExpr::ScalarParam(name.clone()),
        IrExpr::BufferLoad { buf, index } => IrExpr::BufferLoad {
            buf: buf.clone(),
            index: Box::new(rename_expr(index, map)),
        },
        IrExpr::SharedLoad { name, index } => IrExpr::SharedLoad {
            name: name.clone(),
            index: Box::new(rename_expr(index, map)),
        },
        IrExpr::FragLoad {
            ty,
            src,
            offset,
            ld,
            trans,
        } => IrExpr::FragLoad {
            ty: *ty,
            src: src.clone(),
            offset: Box::new(rename_expr(offset, map)),
            ld: Box::new(rename_expr(ld, map)),
            trans: *trans,
        },
        IrExpr::GlobalId(c) => IrExpr::GlobalId(*c),
        IrExpr::LocalId(c) => IrExpr::LocalId(*c),
        IrExpr::GroupId(c) => IrExpr::GroupId(*c),
        IrExpr::Input(name) => IrExpr::Input(name.clone()),
        IrExpr::FieldAccess { base, component } => IrExpr::FieldAccess {
            base: Box::new(rename_expr(base, map)),
            component: *component,
        },
        IrExpr::Swizzle { base, lanes } => IrExpr::Swizzle {
            base: Box::new(rename_expr(base, map)),
            lanes: lanes.clone(),
        },
        IrExpr::ArrayLit(elems) => {
            IrExpr::ArrayLit(elems.iter().map(|e| rename_expr(e, map)).collect())
        }
        IrExpr::Index { array, index } => IrExpr::Index {
            array: renamed(array),
            index: Box::new(rename_expr(index, map)),
        },
        IrExpr::SampleCompare { index, uv, depth } => IrExpr::SampleCompare {
            index: Box::new(rename_expr(index, map)),
            uv: Box::new(rename_expr(uv, map)),
            depth: Box::new(rename_expr(depth, map)),
        },
        IrExpr::Sample { index, uv, lod } => IrExpr::Sample {
            index: Box::new(rename_expr(index, map)),
            uv: Box::new(rename_expr(uv, map)),
            lod: lod.as_ref().map(|l| Box::new(rename_expr(l, map))),
        },
        IrExpr::Construct { ty, dim, args } => IrExpr::Construct {
            ty: *ty,
            dim: *dim,
            args: args.iter().map(|a| rename_expr(a, map)).collect(),
        },
        IrExpr::Builtin { func, args } => IrExpr::Builtin {
            func: *func,
            args: args.iter().map(|a| rename_expr(a, map)).collect(),
        },
        IrExpr::Texel {
            tex,
            op,
            args,
            component,
        } => IrExpr::Texel {
            tex: tex.clone(),
            op: *op,
            args: args.iter().map(|a| rename_expr(a, map)).collect(),
            component: *component,
        },
        IrExpr::TexSize { tex, axis } => IrExpr::TexSize {
            tex: tex.clone(),
            axis: *axis,
        },
        IrExpr::Neg(inner) => IrExpr::Neg(Box::new(rename_expr(inner, map))),
        IrExpr::Binary { op, lhs, rhs } => IrExpr::Binary {
            op: *op,
            lhs: Box::new(rename_expr(lhs, map)),
            rhs: Box::new(rename_expr(rhs, map)),
        },
    }
}

pub(super) fn rename_stmt(stmt: &IrStmt, map: &HashMap<String, String>) -> IrStmt {
    let renamed = |name: &String| map.get(name).cloned().unwrap_or_else(|| name.clone());
    match stmt {
        IrStmt::Let { name, init } => IrStmt::Let {
            name: renamed(name),
            init: rename_expr(init, map),
        },
        IrStmt::AssignLocal { name, value } => IrStmt::AssignLocal {
            name: renamed(name),
            value: rename_expr(value, map),
        },
        IrStmt::AssignBuffer { buf, index, value } => IrStmt::AssignBuffer {
            buf: buf.clone(),
            index: rename_expr(index, map),
            value: rename_expr(value, map),
        },
        IrStmt::Atomic {
            op,
            buf,
            index,
            value,
            compare,
            old,
        } => IrStmt::Atomic {
            op: *op,
            buf: buf.clone(),
            index: rename_expr(index, map),
            value: rename_expr(value, map),
            compare: compare.as_ref().map(|c| rename_expr(c, map)),
            old: old.as_ref().map(renamed),
        },

        IrStmt::AssignShared { name, index, value } => IrStmt::AssignShared {
            name: name.clone(),
            index: rename_expr(index, map),
            value: rename_expr(value, map),
        },
        IrStmt::AssignIndex {
            array,
            index,
            value,
        } => IrStmt::AssignIndex {
            array: renamed(array),
            index: rename_expr(index, map),
            value: rename_expr(value, map),
        },
        IrStmt::FragStore {
            src,
            offset,
            ld,
            value,
        } => IrStmt::FragStore {
            src: src.clone(),
            offset: rename_expr(offset, map),
            ld: rename_expr(ld, map),
            value: rename_expr(value, map),
        },
        IrStmt::ImageStore { image, args } => IrStmt::ImageStore {
            image: image.clone(),
            args: args.iter().map(|a| rename_expr(a, map)).collect(),
        },
        IrStmt::Barrier => IrStmt::Barrier,
        IrStmt::SharedBarrier => IrStmt::SharedBarrier,
        IrStmt::Discard => IrStmt::Discard,
        IrStmt::If { cond, then, else_ } => IrStmt::If {
            cond: rename_expr(cond, map),
            then: then.iter().map(|s| rename_stmt(s, map)).collect(),
            else_: else_
                .as_ref()
                .map(|stmts| stmts.iter().map(|s| rename_stmt(s, map)).collect()),
        },
        IrStmt::For { var, lo, hi, body } => IrStmt::For {
            var: renamed(var),
            lo: rename_expr(lo, map),
            hi: rename_expr(hi, map),
            body: body.iter().map(|s| rename_stmt(s, map)).collect(),
        },
        IrStmt::Eval(e) => IrStmt::Eval(rename_expr(e, map)),
    }
}

/// Fills each `Construct` `ty`. It is `None` after parsing because the parser has no `TypeArena`.
///
/// Runs once at the end of `parse_kernel_rest` and `parse_graphics_rest`.
pub(super) fn resolve_construct_types_expr(expr: &IrExpr, types: &mut TypeArena) -> IrExpr {
    match expr {
        IrExpr::FragLoad {
            ty,
            src,
            offset,
            ld,
            trans,
        } => IrExpr::FragLoad {
            ty: *ty,
            src: src.clone(),
            offset: Box::new(resolve_construct_types_expr(offset, types)),
            ld: Box::new(resolve_construct_types_expr(ld, types)),
            trans: *trans,
        },
        IrExpr::LitU32(v) => IrExpr::LitU32(*v),
        IrExpr::LitU64(v) => IrExpr::LitU64(*v),
        IrExpr::LitF32(v) => IrExpr::LitF32(*v),
        IrExpr::Local(name) => IrExpr::Local(name.clone()),
        IrExpr::ScalarParam(name) => IrExpr::ScalarParam(name.clone()),
        IrExpr::BufferLoad { buf, index } => IrExpr::BufferLoad {
            buf: buf.clone(),
            index: Box::new(resolve_construct_types_expr(index, types)),
        },
        IrExpr::SharedLoad { name, index } => IrExpr::SharedLoad {
            name: name.clone(),
            index: Box::new(resolve_construct_types_expr(index, types)),
        },
        IrExpr::GlobalId(c) => IrExpr::GlobalId(*c),
        IrExpr::LocalId(c) => IrExpr::LocalId(*c),
        IrExpr::GroupId(c) => IrExpr::GroupId(*c),
        IrExpr::Input(name) => IrExpr::Input(name.clone()),
        IrExpr::FieldAccess { base, component } => IrExpr::FieldAccess {
            base: Box::new(resolve_construct_types_expr(base, types)),
            component: *component,
        },
        IrExpr::Swizzle { base, lanes } => IrExpr::Swizzle {
            base: Box::new(resolve_construct_types_expr(base, types)),
            lanes: lanes.clone(),
        },
        IrExpr::ArrayLit(elems) => IrExpr::ArrayLit(
            elems
                .iter()
                .map(|e| resolve_construct_types_expr(e, types))
                .collect(),
        ),
        IrExpr::Index { array, index } => IrExpr::Index {
            array: array.clone(),
            index: Box::new(resolve_construct_types_expr(index, types)),
        },
        IrExpr::SampleCompare { index, uv, depth } => IrExpr::SampleCompare {
            index: Box::new(resolve_construct_types_expr(index, types)),
            uv: Box::new(resolve_construct_types_expr(uv, types)),
            depth: Box::new(resolve_construct_types_expr(depth, types)),
        },
        IrExpr::Sample { index, uv, lod } => IrExpr::Sample {
            index: Box::new(resolve_construct_types_expr(index, types)),
            uv: Box::new(resolve_construct_types_expr(uv, types)),
            lod: lod
                .as_ref()
                .map(|l| Box::new(resolve_construct_types_expr(l, types))),
        },
        IrExpr::Construct { ty, dim, args } => IrExpr::Construct {
            ty: Some(ty.unwrap_or_else(|| types.vec_id(*dim))),
            dim: *dim,
            args: args
                .iter()
                .map(|a| resolve_construct_types_expr(a, types))
                .collect(),
        },
        IrExpr::Builtin { func, args } => IrExpr::Builtin {
            func: *func,
            args: args
                .iter()
                .map(|a| resolve_construct_types_expr(a, types))
                .collect(),
        },
        IrExpr::Texel {
            tex,
            op,
            args,
            component,
        } => IrExpr::Texel {
            tex: tex.clone(),
            op: *op,
            args: args
                .iter()
                .map(|a| resolve_construct_types_expr(a, types))
                .collect(),
            component: *component,
        },
        IrExpr::TexSize { tex, axis } => IrExpr::TexSize {
            tex: tex.clone(),
            axis: *axis,
        },
        IrExpr::Neg(inner) => IrExpr::Neg(Box::new(resolve_construct_types_expr(inner, types))),
        IrExpr::Binary { op, lhs, rhs } => IrExpr::Binary {
            op: *op,
            lhs: Box::new(resolve_construct_types_expr(lhs, types)),
            rhs: Box::new(resolve_construct_types_expr(rhs, types)),
        },
    }
}

pub(super) fn resolve_construct_types_stmt(stmt: &IrStmt, types: &mut TypeArena) -> IrStmt {
    match stmt {
        IrStmt::Let { name, init } => IrStmt::Let {
            name: name.clone(),
            init: resolve_construct_types_expr(init, types),
        },
        IrStmt::AssignLocal { name, value } => IrStmt::AssignLocal {
            name: name.clone(),
            value: resolve_construct_types_expr(value, types),
        },
        IrStmt::AssignBuffer { buf, index, value } => IrStmt::AssignBuffer {
            buf: buf.clone(),
            index: resolve_construct_types_expr(index, types),
            value: resolve_construct_types_expr(value, types),
        },
        IrStmt::Atomic {
            op,
            buf,
            index,
            value,
            compare,
            old,
        } => IrStmt::Atomic {
            op: *op,
            buf: buf.clone(),
            index: resolve_construct_types_expr(index, types),
            value: resolve_construct_types_expr(value, types),
            compare: compare
                .as_ref()
                .map(|c| resolve_construct_types_expr(c, types)),
            old: old.clone(),
        },

        IrStmt::AssignShared { name, index, value } => IrStmt::AssignShared {
            name: name.clone(),
            index: resolve_construct_types_expr(index, types),
            value: resolve_construct_types_expr(value, types),
        },
        IrStmt::AssignIndex {
            array,
            index,
            value,
        } => IrStmt::AssignIndex {
            array: array.clone(),
            index: resolve_construct_types_expr(index, types),
            value: resolve_construct_types_expr(value, types),
        },
        IrStmt::FragStore {
            src,
            offset,
            ld,
            value,
        } => IrStmt::FragStore {
            src: src.clone(),
            offset: resolve_construct_types_expr(offset, types),
            ld: resolve_construct_types_expr(ld, types),
            value: resolve_construct_types_expr(value, types),
        },
        IrStmt::ImageStore { image, args } => IrStmt::ImageStore {
            image: image.clone(),
            args: args
                .iter()
                .map(|a| resolve_construct_types_expr(a, types))
                .collect(),
        },
        IrStmt::Barrier => IrStmt::Barrier,
        IrStmt::SharedBarrier => IrStmt::SharedBarrier,
        IrStmt::Discard => IrStmt::Discard,
        IrStmt::If { cond, then, else_ } => IrStmt::If {
            cond: resolve_construct_types_expr(cond, types),
            then: then
                .iter()
                .map(|s| resolve_construct_types_stmt(s, types))
                .collect(),
            else_: else_.as_ref().map(|blk| {
                blk.iter()
                    .map(|s| resolve_construct_types_stmt(s, types))
                    .collect()
            }),
        },
        IrStmt::For { var, lo, hi, body } => IrStmt::For {
            var: var.clone(),
            lo: resolve_construct_types_expr(lo, types),
            hi: resolve_construct_types_expr(hi, types),
            body: body
                .iter()
                .map(|s| resolve_construct_types_stmt(s, types))
                .collect(),
        },
        IrStmt::Eval(e) => IrStmt::Eval(resolve_construct_types_expr(e, types)),
    }
}
