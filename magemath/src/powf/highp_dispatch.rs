//! One whole-operation feature selection for the canonical HIGHP graph.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
use super::highp_simd;
use super::{PowfError, PowfErrorKind, PowfOptions, dispatch::Plan, graph, highp, highp_scalar};
use crate::{Execution, SliceError};
use archmage::ScalarToken;
use highp::HighpCfg;

type SliceResult = Result<(), (usize, PowfError)>;

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn for_token_const<const CFG: u128, T: archmage::IntoConcreteToken, const N: usize>(
    t: T,
    bases: [f32; N],
    n: f32,
) -> Result<[f32; N], PowfError> {
    let cfg = const { HighpCfg::from_options(PowfOptions::decode_const(CFG)) };
    #[cfg(feature = "std")]
    if const { PowfOptions::decode_const(CFG).is_backend() } {
        return highp::run_cfg(cfg, bases, n);
    }
    if const {
        let c = HighpCfg::from_options(PowfOptions::decode_const(CFG));
        !c.elide || c.subnormals
    } {
        run_token_const::<CFG, false, false, T, N>(t, cfg, bases, n)
    } else if const { HighpCfg::from_options(PowfOptions::decode_const(CFG)).zero } {
        run_token_const::<CFG, true, true, T, N>(t, cfg, bases, n)
    } else {
        run_token_const::<CFG, true, false, T, N>(t, cfg, bases, n)
    }
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn run_token_const<
    const CFG: u128,
    const ELIDE: bool,
    const ZERO: bool,
    T: archmage::IntoConcreteToken,
    const N: usize,
>(
    t: T,
    cfg: HighpCfg,
    bases: [f32; N],
    n: f32,
) -> Result<[f32; N], PowfError> {
    let (bases, nan_mask) = prepare::<true, N>(cfg, bases, n)?;
    let out = if const { HighpCfg::from_options(PowfOptions::decode_const(CFG)).alg_kind != 0 } {
        eval_alg_token_const::<CFG, T, N>(t, cfg.alg_kind, bases)
    } else {
        eval_pow_token_const::<CFG, ELIDE, ZERO, T, N>(t, bases, n)
    };
    finish::<true, N>(cfg, &bases, out, n, nan_mask)
}

#[inline(always)]
fn eval_alg_token_const<const CFG: u128, T: archmage::IntoConcreteToken, const N: usize>(
    t: T,
    alg_kind: u8,
    bases: [f32; N],
) -> [f32; N] {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        if const { N < 8 } {
            return v3_alg::<N>(t.try_v3().unwrap(), alg_kind, bases);
        }
        return v4_alg::<N>(t.try_v4().unwrap(), alg_kind, bases);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V3 } {
        #[cfg(feature = "avx512")]
        if const { N >= 8 && !PowfOptions::decode_const(CFG).is_caller() }
            && let Some(v4) = crate::plan::upgrade_v4()
        {
            return v4_alg::<N>(v4, alg_kind, bases);
        }
        return v3_alg::<N>(t.try_v3().unwrap(), alg_kind, bases);
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        return neon_alg::<N>(t.try_neon().unwrap(), alg_kind, bases);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        return wasm_alg::<N>(t.try_wasm128().unwrap(), alg_kind, bases);
    }
    if const { PowfOptions::decode_const(CFG).is_caller() } {
        return highp::eval_alg_token::<_, N>(ScalarToken, alg_kind, bases);
    }
    let plan = select(t, false, N >= 8);
    run_alg_plan::<N>(plan, alg_kind, bases)
}

#[inline(always)]
fn eval_pow_token_const<
    const CFG: u128,
    const ELIDE: bool,
    const ZERO: bool,
    T: archmage::IntoConcreteToken,
    const N: usize,
>(
    t: T,
    bases: [f32; N],
    n: f32,
) -> [f32; N] {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        if const { N == 1 } {
            let mut out = [0.0; N];
            out[0] = native_scalar_v3_t::<ELIDE>(t.try_v3().unwrap(), bases[0], n);
            return out;
        }
        if const { N < 8 } {
            return v3::<ELIDE, ZERO, N>(t.try_v3().unwrap(), bases, n);
        }
        return v4::<ELIDE, ZERO, N>(t.try_v4().unwrap(), bases, n);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V3 } {
        if const { N == 1 } {
            let mut out = [0.0; N];
            out[0] = native_scalar_v3_t::<ELIDE>(t.try_v3().unwrap(), bases[0], n);
            return out;
        }
        #[cfg(feature = "avx512")]
        if const { N >= 8 && !PowfOptions::decode_const(CFG).is_caller() }
            && let Some(v4_tok) = crate::plan::upgrade_v4()
        {
            return v4::<ELIDE, ZERO, N>(v4_tok, bases, n);
        }
        return v3::<ELIDE, ZERO, N>(t.try_v3().unwrap(), bases, n);
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        if const { N == 1 } {
            let mut out = [0.0; N];
            out[0] = native_scalar_neon_t::<ELIDE>(t.try_neon().unwrap(), bases[0], n);
            return out;
        }
        return neon::<ELIDE, ZERO, N>(t.try_neon().unwrap(), bases, n);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        if crate::wasm_fma::powf_f64_fuses() {
            if const { N == 1 } {
                let mut out = [0.0; N];
                out[0] = native_scalar_wasm128_t::<ELIDE>(t.try_wasm128().unwrap(), bases[0], n);
                return out;
            }
            return wasm::<ELIDE, ZERO, N>(t.try_wasm128().unwrap(), bases, n);
        }
        return scalar::<ScalarToken, { graph::SOFTWARE }, ELIDE, N>(ScalarToken, bases, n);
    }
    if const { PowfOptions::decode_const(CFG).is_caller() } {
        return scalar::<ScalarToken, { graph::SOFTWARE }, ELIDE, N>(ScalarToken, bases, n);
    }
    let plan = select(t, false, N >= 8);
    run_pow_plan::<ELIDE, ZERO, N>(plan, bases, n)
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn for_token_slice_const<const CFG: u128, T: archmage::IntoConcreteToken>(
    t: T,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), SliceError<PowfErrorKind>> {
    let cfg = const { HighpCfg::from_options(PowfOptions::decode_const(CFG)) };
    #[cfg(feature = "std")]
    if const { PowfOptions::decode_const(CFG).is_backend() } {
        return std_slice(cfg, src, dst, n);
    }
    if const {
        let c = HighpCfg::from_options(PowfOptions::decode_const(CFG));
        c.full || c.assume
    } {
        slice_token_const_validate::<CFG, false, T>(t, cfg, src, dst, n)
    } else {
        slice_token_const_validate::<CFG, true, T>(t, cfg, src, dst, n)
    }
}

#[inline(always)]
fn slice_token_const_validate<
    const CFG: u128,
    const VALIDATE: bool,
    T: archmage::IntoConcreteToken,
>(
    t: T,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), SliceError<PowfErrorKind>> {
    if const { HighpCfg::from_options(PowfOptions::decode_const(CFG)).alg_kind != 0 } {
        slice_token_const_run::<CFG, false, false, VALIDATE, true, T>(t, cfg, src, dst, n)
    } else if const {
        let c = HighpCfg::from_options(PowfOptions::decode_const(CFG));
        !c.elide || c.subnormals
    } {
        slice_token_const_run::<CFG, false, false, VALIDATE, false, T>(t, cfg, src, dst, n)
    } else if const { HighpCfg::from_options(PowfOptions::decode_const(CFG)).zero } {
        slice_token_const_run::<CFG, true, true, VALIDATE, false, T>(t, cfg, src, dst, n)
    } else {
        slice_token_const_run::<CFG, true, false, VALIDATE, false, T>(t, cfg, src, dst, n)
    }
}

#[inline(always)]
fn slice_token_const_run<
    const CFG: u128,
    const ELIDE: bool,
    const ZERO: bool,
    const VALIDATE: bool,
    const ALGEBRAIC: bool,
    T: archmage::IntoConcreteToken,
>(
    t: T,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), SliceError<PowfErrorKind>> {
    macro_rules! finish_slice {
        ($plan:expr, $res:expr) => {{
            let Err((base, error)) = $res else {
                return Ok(());
            };
            if const { PowfOptions::decode_const(CFG).is_infallible() } {
                return Err(SliceError {
                    kind: error.kind,
                    index: base,
                });
            }
            let plan = $plan;
            let width = plan.midp_slice_width().min(8);
            if width == 1 || src.len() - base < width {
                return Err(SliceError {
                    kind: error.kind,
                    index: base,
                });
            }
            return Err(refine_highp_chunk_const::<ELIDE, ALGEBRAIC>(
                plan, cfg, src, base, error, n,
            ));
        }};
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        let v4 = t.try_v4().unwrap();
        finish_slice!(
            Plan::V4(v4),
            v4_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(v4, cfg, src, dst, n)
        );
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V3 } {
        #[cfg(feature = "avx512")]
        if const { !PowfOptions::decode_const(CFG).is_caller() }
            && let Some(v4) = crate::plan::upgrade_v4()
        {
            finish_slice!(
                Plan::V4(v4),
                v4_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(v4, cfg, src, dst, n)
            );
        }
        let v3 = t.try_v3().unwrap();
        finish_slice!(
            Plan::V3(v3),
            v3_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(v3, cfg, src, dst, n)
        );
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        let neon = t.try_neon().unwrap();
        finish_slice!(
            Plan::Neon(neon),
            neon_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(neon, cfg, src, dst, n)
        );
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        let wasm = t.try_wasm128().unwrap();
        if crate::wasm_fma::powf_f64_fuses() {
            finish_slice!(
                Plan::Wasm(wasm, true),
                wasm_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(wasm, cfg, src, dst, n)
            );
        }
        let Err((base, error)) = scalar_slice::<ELIDE, VALIDATE, ALGEBRAIC>(cfg, src, dst, n)
        else {
            return Ok(());
        };
        return Err(SliceError {
            kind: error.kind,
            index: base,
        });
    }
    if const { PowfOptions::decode_const(CFG).is_caller() } {
        let Err((base, error)) = scalar_slice::<ELIDE, VALIDATE, ALGEBRAIC>(cfg, src, dst, n)
        else {
            return Ok(());
        };
        return Err(SliceError {
            kind: error.kind,
            index: base,
        });
    }
    let plan = select(t, false, true);
    finish_slice!(
        plan,
        run_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(plan, cfg, src, dst, n)
    );
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline)]
pub(super) fn for_token_cfg<T: archmage::IntoConcreteToken, const N: usize>(
    t: T,
    opts: PowfOptions,
    bases: [f32; N],
    n: f32,
) -> Result<[f32; N], PowfError> {
    let cfg = HighpCfg::from_options(opts);
    #[cfg(feature = "std")]
    if opts.is_backend() {
        return highp::run_cfg(cfg, bases, n);
    }
    let plan = select(t, opts.is_caller(), N >= 8);
    eval_array(plan, cfg, bases, n)
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline)]
pub(super) fn for_token_slice_cfg<T: archmage::IntoConcreteToken>(
    t: T,
    opts: PowfOptions,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), SliceError<PowfErrorKind>> {
    let cfg = HighpCfg::from_options(opts);
    slice_with_options(t, opts, cfg, src, dst, n)
}

#[inline(always)]
fn slice_with_options(
    t: impl archmage::IntoConcreteToken,
    opts: PowfOptions,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), SliceError<PowfErrorKind>> {
    #[cfg(feature = "std")]
    if opts.is_backend() {
        return std_slice(cfg, src, dst, n);
    }
    let plan = select(t, opts.is_caller(), true);
    let Err((base, error)) = eval_slice(plan, cfg, src, dst, n) else {
        return Ok(());
    };
    // Keep the known infallibility on this side of the cold call. At opt-z an
    // out-of-line map_err closure can retain replay in infallible consumers.
    let width = plan.midp_slice_width().min(8);
    if opts.is_infallible() || width == 1 || src.len() - base < width {
        return Err(SliceError {
            kind: error.kind,
            index: base,
        });
    }
    Err(refine_highp_chunk_runtime(plan, cfg, src, base, error, n))
}

#[inline(always)]
fn prepare<const VALIDATE: bool, const N: usize>(
    cfg: HighpCfg,
    bases: [f32; N],
    n: f32,
) -> Result<([f32; N], u16), PowfError> {
    if !VALIDATE {
        return Ok((bases, 0));
    }
    let (bases, nan_mask) = highp::sanitize_bases_cfg(cfg, bases, n);
    highp::check_bases_cfg(cfg, &bases, n)?;
    Ok((bases, nan_mask))
}

#[inline(always)]
fn finish<const VALIDATE: bool, const N: usize>(
    cfg: HighpCfg,
    bases: &[f32; N],
    mut out: [f32; N],
    n: f32,
    nan_mask: u16,
) -> Result<[f32; N], PowfError> {
    if VALIDATE {
        highp::check_results_cfg(cfg, bases, &out, n)?;
        highp::restore_nans(&mut out, nan_mask);
    }
    Ok(out)
}

#[inline(always)]
fn run_alg_plan<const N: usize>(plan: Plan, alg_kind: u8, bases: [f32; N]) -> [f32; N] {
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => v3_alg::<N>(t, alg_kind, bases),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => {
            if const { N < 8 } {
                v3_alg::<N>(t.v3(), alg_kind, bases)
            } else {
                v4_alg::<N>(t, alg_kind, bases)
            }
        }
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => neon_alg::<N>(t, alg_kind, bases),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, _) => wasm_alg::<N>(t, alg_kind, bases),
        _ => highp::eval_alg_token::<_, N>(ScalarToken, alg_kind, bases),
    }
}

#[inline(always)]
fn run_pow_plan<const ELIDE: bool, const ZERO: bool, const N: usize>(
    plan: Plan,
    bases: [f32; N],
    n: f32,
) -> [f32; N] {
    if const { N == 1 } {
        let mut out = [0.0; N];
        out[0] = match plan {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Plan::V3(t) => native_scalar_v3_t::<ELIDE>(t, bases[0], n),
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
            Plan::V4(t) => native_scalar_v3_t::<ELIDE>(t.v3(), bases[0], n),
            #[cfg(target_arch = "aarch64")]
            Plan::Neon(t) => native_scalar_neon_t::<ELIDE>(t, bases[0], n),
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Plan::Wasm(t, true) => native_scalar_wasm128_t::<ELIDE>(t, bases[0], n),
            _ => highp_scalar::pow::<ScalarToken, { graph::SOFTWARE }, ELIDE>(
                ScalarToken,
                bases[0],
                n,
            ),
        };
        return out;
    }
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => v3::<ELIDE, ZERO, N>(t, bases, n),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => {
            if const { N < 8 } {
                v3::<ELIDE, ZERO, N>(t.v3(), bases, n)
            } else {
                v4::<ELIDE, ZERO, N>(t, bases, n)
            }
        }
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => neon::<ELIDE, ZERO, N>(t, bases, n),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, true) => wasm::<ELIDE, ZERO, N>(t, bases, n),
        _ => scalar::<ScalarToken, { graph::SOFTWARE }, ELIDE, N>(ScalarToken, bases, n),
    }
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn run<const ELIDE: bool, const ZERO: bool, const N: usize>(
    plan: Plan,
    cfg: HighpCfg,
    bases: [f32; N],
    n: f32,
) -> Result<[f32; N], PowfError> {
    let (bases, nan_mask) = prepare::<true, N>(cfg, bases, n)?;
    let out = if cfg.alg_kind != 0 {
        run_alg_plan::<N>(plan, cfg.alg_kind, bases)
    } else {
        run_pow_plan::<ELIDE, ZERO, N>(plan, bases, n)
    };
    finish::<true, N>(cfg, &bases, out, n, nan_mask)
}

#[inline]
fn scalar<
    T: magetypes::simd::backends::F64x2Backend,
    const MODE: usize,
    const ELIDE: bool,
    const N: usize,
>(
    t: T,
    x: [f32; N],
    n: f32,
) -> [f32; N] {
    let mut out = [0.; N];
    let mut i = 0;
    while i < N {
        out[i] = highp_scalar::pow::<T, MODE, ELIDE>(t, x[i], n);
        i += 1;
    }
    out
}

#[archmage::attune(_v3_t, _neon_t)]
fn native_scalar<const ELIDE: bool>(t: Token, x: f32, n: f32) -> f32 {
    highp_scalar::pow::<Token, { graph::NATIVE }, ELIDE>(t, x, n)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[archmage::attune(_wasm128_t)]
fn native_scalar<const ELIDE: bool>(t: Token, x: f32, n: f32) -> f32 {
    highp_scalar::pow::<Token, { graph::NATIVE }, ELIDE>(t, x, n)
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
trait HighpChunk<const ELIDE: bool, const ZERO: bool, const N: usize>:
    magetypes::simd::backends::F64x2Backend
{
    fn eval_chunk(self, x: [f32; N], n: f32) -> [f32; N];
}

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
macro_rules! packed_backend {
    ($token:ident, $packed:ident, $array:ident, $alg:ident, $slice:ident, $width:literal) => {
        impl<const ELIDE: bool, const ZERO: bool> HighpChunk<ELIDE, ZERO, $width>
            for archmage::$token
        {
            #[inline(always)]
            fn eval_chunk(self, x: [f32; $width], n: f32) -> [f32; $width] {
                highp_simd::$packed::<_, ELIDE, ZERO, $width>(self, x, n)
            }
        }

        #[archmage::attune(wrap)]
        fn $array<const ELIDE: bool, const ZERO: bool, const N: usize>(
            t: archmage::$token,
            x: [f32; N],
            n: f32,
        ) -> [f32; N] {
            highp_simd::$packed::<_, ELIDE, ZERO, N>(t, x, n)
        }

        #[archmage::attune(wrap)]
        fn $alg<const N: usize>(t: archmage::$token, kind: u8, x: [f32; N]) -> [f32; N] {
            highp::eval_alg_token(t, kind, x)
        }

        #[archmage::attune(wrap)]
        fn $slice<
            const ELIDE: bool,
            const ZERO: bool,
            const VALIDATE: bool,
            const ALGEBRAIC: bool,
        >(
            t: archmage::$token,
            cfg: HighpCfg,
            src: &[f32],
            dst: &mut [f32],
            n: f32,
        ) -> SliceResult {
            eval_slice_loop::<_, { graph::NATIVE }, ELIDE, ZERO, VALIDATE, ALGEBRAIC, $width>(
                t, cfg, src, dst, n,
            )
        }
    };
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
packed_backend!(X64V3Token, packed4, v3, v3_alg, v3_slice, 8);
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
packed_backend!(X64V4Token, packed8, v4, v4_alg, v4_slice, 8);
#[cfg(target_arch = "aarch64")]
packed_backend!(NeonToken, packed2, neon, neon_alg, neon_slice, 8);
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
packed_backend!(Wasm128Token, packed2, wasm, wasm_alg, wasm_slice, 4);

#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn eval_alg_slice_loop<T: magetypes::simd::backends::F64x2Backend, const N: usize>(
    t: T,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), (usize, PowfError)> {
    let (chunks, tail) = src.as_chunks::<N>();
    let (out_chunks, out_tail) = dst.as_chunks_mut::<N>();
    for (i, (s, d)) in chunks.iter().zip(out_chunks.iter_mut()).enumerate() {
        let (bases, nan_mask) = highp::sanitize_bases_cfg::<N>(cfg, *s, n);
        highp::check_bases_cfg(cfg, &bases, n).map_err(|e| (i * N, e))?;
        let mut out = highp::eval_alg_token::<T, N>(t, cfg.alg_kind, bases);
        highp::check_results_cfg(cfg, &bases, &out, n).map_err(|e| (i * N, e))?;
        highp::restore_nans(&mut out, nan_mask);
        *d = out;
    }
    let tail_base = chunks.len() * N;
    for (i, (&x, d)) in tail.iter().zip(out_tail.iter_mut()).enumerate() {
        let ([bx], nan_mask) = highp::sanitize_bases_cfg::<1>(cfg, [x], n);
        highp::check_bases_cfg(cfg, &[bx], n)
            .map_err(|e| (tail_base + i, PowfError { lane_mask: 1, ..e }))?;
        let mut out = highp::eval_alg_token::<T, 1>(t, cfg.alg_kind, [bx]);
        highp::check_results_cfg(cfg, &[bx], &out, n)
            .map_err(|e| (tail_base + i, PowfError { lane_mask: 1, ..e }))?;
        highp::restore_nans(&mut out, nan_mask);
        *d = out[0];
    }
    Ok(())
}

// Keep the packed result assignment in this loop. Factoring each chunk
// through the scalar validation helpers produced extra stores on x86.
#[cfg(any(
    all(target_arch = "x86_64", target_feature = "sse2"),
    target_arch = "aarch64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[cfg_attr(debug_assertions, inline)]
#[cfg_attr(not(debug_assertions), inline(always))]
fn eval_slice_loop<
    T: HighpChunk<ELIDE, ZERO, N>,
    const MODE: usize,
    const ELIDE: bool,
    const ZERO: bool,
    const VALIDATE: bool,
    const ALGEBRAIC: bool,
    const N: usize,
>(
    t: T,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), (usize, PowfError)> {
    if ALGEBRAIC {
        return eval_alg_slice_loop::<T, N>(t, cfg, src, dst, n);
    }
    let cfg = if VALIDATE {
        cfg
    } else {
        const { HighpCfg::from_options(PowfOptions::new().full_domain().highp()) }
    };
    let (chunks, tail) = src.as_chunks::<N>();
    let (out_chunks, out_tail) = dst.as_chunks_mut::<N>();
    for (i, (s, d)) in chunks.iter().zip(out_chunks.iter_mut()).enumerate() {
        let (bases, nan_mask) = highp::sanitize_bases_cfg::<N>(cfg, *s, n);
        highp::check_bases_cfg(cfg, &bases, n).map_err(|e| (i * N, e))?;
        let mut out = t.eval_chunk(bases, n);
        highp::check_results_cfg(cfg, &bases, &out, n).map_err(|e| (i * N, e))?;
        highp::restore_nans(&mut out, nan_mask);
        *d = out;
    }
    let tail_base = chunks.len() * N;
    for (i, (&x, d)) in tail.iter().zip(out_tail.iter_mut()).enumerate() {
        let ([bx], nan_mask) = highp::sanitize_bases_cfg::<1>(cfg, [x], n);
        highp::check_bases_cfg(cfg, &[bx], n)
            .map_err(|e| (tail_base + i, PowfError { lane_mask: 1, ..e }))?;
        let mut out = [highp_scalar::pow::<T, MODE, ELIDE>(t, bx, n)];
        highp::check_results_cfg(cfg, &[bx], &out, n)
            .map_err(|e| (tail_base + i, PowfError { lane_mask: 1, ..e }))?;
        highp::restore_nans(&mut out, nan_mask);
        *d = out[0];
    }
    Ok(())
}

#[inline(always)]
fn eval_lane<
    T: magetypes::simd::backends::F64x2Backend,
    const MODE: usize,
    const ELIDE: bool,
    const VALIDATE: bool,
    const ALGEBRAIC: bool,
>(
    t: T,
    cfg: HighpCfg,
    x: f32,
    n: f32,
) -> Result<f32, PowfError> {
    let (bases, nan_mask) = prepare::<VALIDATE, 1>(cfg, [x], n)?;
    let out = if ALGEBRAIC {
        highp::eval_alg_token(t, cfg.alg_kind, bases)
    } else {
        [highp_scalar::pow::<T, MODE, ELIDE>(t, bases[0], n)]
    };
    Ok(finish::<VALIDATE, 1>(cfg, &bases, out, n, nan_mask)?[0])
}

#[inline(never)]
fn scalar_slice<const ELIDE: bool, const VALIDATE: bool, const ALGEBRAIC: bool>(
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> SliceResult {
    for (i, (&x, d)) in src.iter().zip(dst.iter_mut()).enumerate() {
        *d =
            eval_lane::<_, { graph::SOFTWARE }, ELIDE, VALIDATE, ALGEBRAIC>(ScalarToken, cfg, x, n)
                .map_err(|e| (i, e))?;
    }
    Ok(())
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn run_slice<const ELIDE: bool, const ZERO: bool, const VALIDATE: bool, const ALGEBRAIC: bool>(
    plan: Plan,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> SliceResult {
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => v3_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(t, cfg, src, dst, n),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => v4_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(t, cfg, src, dst, n),
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => neon_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(t, cfg, src, dst, n),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, true) => wasm_slice::<ELIDE, ZERO, VALIDATE, ALGEBRAIC>(t, cfg, src, dst, n),
        _ => scalar_slice::<ELIDE, VALIDATE, ALGEBRAIC>(cfg, src, dst, n),
    }
}

// Each native tier enters through an `#[attune(wrap)]` boundary: callers
// already inside matching target features inline the inner kernel directly,
// while plain baseline callers holding a proof token cross the boundary once
// and get inline hardware FMA throughout the packed loop and scalar tail.
#[inline(always)]
fn select(t: impl archmage::IntoConcreteToken, caller_only: bool, wide: bool) -> Plan {
    if caller_only {
        super::dispatch::select_highp(t, Execution::Caller, false)
    } else {
        super::dispatch::select_highp(t, Execution::Upgrade, wide)
    }
}

/// Replay a failed SIMD `Highp` chunk one lane at a time to identify the first
/// failing element. Callers already return early when `plan.midp_slice_width() == 1`
/// (`Plan::Software`, `Plan::Std`, `Plan::Wasm(_, false)`), so this helper only
/// evaluates native SIMD tiers and never pulls dead software-FMA or unrelated
/// algebraic / `<ELIDE, ZERO>` code into checked `Highp` slice consumers.
#[cold]
#[inline(never)]
fn refine_highp_chunk_const<const ELIDE: bool, const ALGEBRAIC: bool>(
    plan: Plan,
    cfg: HighpCfg,
    src: &[f32],
    base: usize,
    error: PowfError,
    n: f32,
) -> SliceError<PowfErrorKind> {
    #[cfg(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    {
        super::const_api::refine_slice_error(
            src,
            base,
            plan.midp_slice_width().min(8),
            error,
            |x| {
                let (bases, nan_mask) = prepare::<true, 1>(cfg, [x], n)?;
                let out = if ALGEBRAIC {
                    match plan {
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                        Plan::V3(t) => v3_alg::<1>(t, cfg.alg_kind, bases),
                        #[cfg(all(
                            target_arch = "x86_64",
                            target_feature = "sse2",
                            feature = "avx512"
                        ))]
                        Plan::V4(t) => v3_alg::<1>(t.v3(), cfg.alg_kind, bases),
                        #[cfg(target_arch = "aarch64")]
                        Plan::Neon(t) => neon_alg::<1>(t, cfg.alg_kind, bases),
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        Plan::Wasm(t, _) => wasm_alg::<1>(t, cfg.alg_kind, bases),
                        _ => return Err(error),
                    }
                } else {
                    let v = match plan {
                        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                        Plan::V3(t) => native_scalar_v3_t::<ELIDE>(t, bases[0], n),
                        #[cfg(all(
                            target_arch = "x86_64",
                            target_feature = "sse2",
                            feature = "avx512"
                        ))]
                        Plan::V4(t) => native_scalar_v3_t::<ELIDE>(t.v3(), bases[0], n),
                        #[cfg(target_arch = "aarch64")]
                        Plan::Neon(t) => native_scalar_neon_t::<ELIDE>(t, bases[0], n),
                        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                        Plan::Wasm(t, true) => native_scalar_wasm128_t::<ELIDE>(t, bases[0], n),
                        _ => return Err(error),
                    };
                    [v]
                };
                Ok(finish::<true, 1>(cfg, &bases, out, n, nan_mask)?[0])
            },
        )
    }
    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "sse2"),
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        let _ = (plan, cfg, src, n);
        SliceError {
            kind: error.kind,
            index: base,
        }
    }
}

#[cold]
#[inline(never)]
fn refine_highp_chunk_runtime(
    plan: Plan,
    cfg: HighpCfg,
    src: &[f32],
    base: usize,
    error: PowfError,
    n: f32,
) -> SliceError<PowfErrorKind> {
    if cfg.alg_kind != 0 {
        refine_highp_chunk_const::<false, true>(plan, cfg, src, base, error, n)
    } else if !cfg.elide || cfg.subnormals {
        refine_highp_chunk_const::<false, false>(plan, cfg, src, base, error, n)
    } else {
        refine_highp_chunk_const::<true, false>(plan, cfg, src, base, error, n)
    }
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn eval_array<const N: usize>(
    plan: Plan,
    cfg: HighpCfg,
    bases: [f32; N],
    n: f32,
) -> Result<[f32; N], PowfError> {
    if !cfg.elide || cfg.subnormals {
        return run::<false, false, N>(plan, cfg, bases, n);
    }
    if cfg.zero {
        run::<true, true, N>(plan, cfg, bases, n)
    } else {
        run::<true, false, N>(plan, cfg, bases, n)
    }
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn eval_slice(plan: Plan, cfg: HighpCfg, src: &[f32], dst: &mut [f32], n: f32) -> SliceResult {
    if cfg.full || cfg.assume {
        eval_slice_with_validation::<false>(plan, cfg, src, dst, n)
    } else {
        eval_slice_with_validation::<true>(plan, cfg, src, dst, n)
    }
}

#[inline(always)]
fn eval_slice_with_validation<const VALIDATE: bool>(
    plan: Plan,
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> SliceResult {
    if cfg.alg_kind != 0 {
        return run_slice::<false, false, VALIDATE, true>(plan, cfg, src, dst, n);
    }
    if !cfg.elide || cfg.subnormals {
        return run_slice::<false, false, VALIDATE, false>(plan, cfg, src, dst, n);
    }
    if cfg.zero {
        run_slice::<true, true, VALIDATE, false>(plan, cfg, src, dst, n)
    } else {
        run_slice::<true, false, VALIDATE, false>(plan, cfg, src, dst, n)
    }
}

#[cfg(feature = "std")]
#[inline(always)]
fn std_slice(
    cfg: HighpCfg,
    src: &[f32],
    dst: &mut [f32],
    n: f32,
) -> Result<(), SliceError<PowfErrorKind>> {
    let (chunks, tail) = src.as_chunks::<8>();
    let (out_chunks, out_tail) = dst.as_chunks_mut::<8>();
    for (i, (s, d)) in chunks.iter().zip(out_chunks.iter_mut()).enumerate() {
        *d = highp::run_cfg::<8>(cfg, *s, n)
            .map_err(|error| refine_std_chunk(cfg, src, i * 8, error, n))?;
    }
    let tail_base = chunks.len() * 8;
    for (i, (&x, d)) in tail.iter().zip(out_tail.iter_mut()).enumerate() {
        *d = highp::run_cfg::<1>(cfg, [x], n).map_err(|error| SliceError {
            kind: error.kind,
            index: tail_base + i,
        })?[0];
    }
    Ok(())
}

#[cfg(feature = "std")]
#[cold]
#[inline(never)]
fn refine_std_chunk(
    cfg: HighpCfg,
    src: &[f32],
    base: usize,
    error: PowfError,
    n: f32,
) -> SliceError<PowfErrorKind> {
    super::const_api::refine_slice_error(src, base, 8, error, |x| {
        highp::run_cfg(cfg, [x], n).map(|value| value[0])
    })
}
