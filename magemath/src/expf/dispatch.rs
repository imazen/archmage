//! One-time operation selection. The chosen proof is reused for the whole
//! polynomial or slice, never per operation.
use super::{ExpfError, graph};
use crate::Execution;
pub(crate) use crate::plan::Plan;
use archmage::{IntoConcreteToken, ScalarToken};

#[inline(always)]
pub(crate) fn select<T: IntoConcreteToken>(
    token: T,
    execution: Execution,
    backend: bool,
    widen_v3: bool,
) -> Plan {
    crate::plan::select_f32(token, execution, backend, widen_v3)
}

macro_rules! run_cfg {
    (narrow $name:ident, $v3:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[cfg_attr(debug_assertions, inline(never))]
        #[cfg_attr(not(debug_assertions), inline(always))]
        pub(super) fn $name(
            plan: Plan,
            input: [f32; $n],
            op: u8,
            backend: bool,
            cfg: graph::KernelCfg,
        ) -> Result<[f32; $n], ExpfError> {
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v3::<{ graph::NATIVE }>(t.v3(), input, op, cfg),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => graph::$wasm::<{ graph::WASM_SOFTWARE }>(t, input, op, cfg),
                Plan::Software => {
                    if backend {
                        graph::$scalar::<{ graph::NATIVE }>(ScalarToken, input, op, cfg)
                    } else {
                        graph::$scalar::<{ graph::SOFTWARE }>(ScalarToken, input, op, cfg)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => {
                    if backend {
                        graph::$scalar::<{ graph::NATIVE }>(ScalarToken, input, op, cfg)
                    } else {
                        graph::$scalar::<{ graph::SOFTWARE }>(ScalarToken, input, op, cfg)
                    }
                }
            }
        }
    };
    (wide $name:ident, $v3:ident, $v4:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[cfg_attr(debug_assertions, inline(never))]
        #[cfg_attr(not(debug_assertions), inline(always))]
        pub(super) fn $name(
            plan: Plan,
            input: [f32; $n],
            op: u8,
            backend: bool,
            cfg: graph::KernelCfg,
        ) -> Result<[f32; $n], ExpfError> {
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v4::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<{ graph::NATIVE }>(t, input, op, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => graph::$wasm::<{ graph::WASM_SOFTWARE }>(t, input, op, cfg),
                Plan::Software => {
                    if backend {
                        graph::$scalar::<{ graph::NATIVE }>(ScalarToken, input, op, cfg)
                    } else {
                        graph::$scalar::<{ graph::SOFTWARE }>(ScalarToken, input, op, cfg)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => {
                    if backend {
                        graph::$scalar::<{ graph::NATIVE }>(ScalarToken, input, op, cfg)
                    } else {
                        graph::$scalar::<{ graph::SOFTWARE }>(ScalarToken, input, op, cfg)
                    }
                }
            }
        }
    };
}
run_cfg!(
    narrow run4_cfg,
    kernel4_cfg_v3_t,
    kernel4_cfg_neon_t,
    kernel4_cfg_wasm128_t,
    kernel4_cfg_scalar_t,
    4
);
run_cfg!(
    narrow run8_cfg,
    kernel8_cfg_v3_t,
    kernel8_cfg_neon_t,
    kernel8_cfg_wasm128_t,
    kernel8_cfg_scalar_t,
    8
);
#[cfg(feature = "w512")]
run_cfg!(
    wide run16_cfg,
    kernel16_cfg_v3_t,
    kernel16_cfg_v4_t,
    kernel16_cfg_neon_t,
    kernel16_cfg_wasm128_t,
    kernel16_cfg_scalar_t,
    16
);

macro_rules! run_const {
    (narrow $name:ident, $cfg_fn:ident, $v3:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[inline(always)]
        pub(super) fn $name<K: graph::Kernel, const OP: u8>(
            plan: Plan,
            input: [f32; $n],
        ) -> Result<[f32; $n], ExpfError> {
            #[cfg(debug_assertions)]
            {
                return $cfg_fn(plan, input, OP, K::BACKEND, graph::cfg_of::<K>());
            }
            #[cfg(not(debug_assertions))]
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v3::<K, OP, { graph::NATIVE }>(t.v3(), input),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => {
                    if const { K::BACKEND } {
                        graph::$wasm::<K, OP, { graph::NATIVE }>(t, input)
                    } else {
                        graph::$wasm::<K, OP, { graph::WASM_SOFTWARE }>(t, input)
                    }
                }
                Plan::Software => {
                    if const { K::BACKEND } {
                        graph::$scalar::<K, OP, { graph::NATIVE }>(ScalarToken, input)
                    } else {
                        graph::$scalar::<K, OP, { graph::SOFTWARE }>(ScalarToken, input)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => {
                    if const { K::BACKEND } {
                        graph::$scalar::<K, OP, { graph::NATIVE }>(ScalarToken, input)
                    } else {
                        graph::$scalar::<K, OP, { graph::SOFTWARE }>(ScalarToken, input)
                    }
                }
            }
        }
    };
    (wide $name:ident, $cfg_fn:ident, $v3:ident, $v4:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[inline(always)]
        pub(super) fn $name<K: graph::Kernel, const OP: u8>(
            plan: Plan,
            input: [f32; $n],
        ) -> Result<[f32; $n], ExpfError> {
            #[cfg(debug_assertions)]
            {
                return $cfg_fn(plan, input, OP, K::BACKEND, graph::cfg_of::<K>());
            }
            #[cfg(not(debug_assertions))]
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v4::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<K, OP, { graph::NATIVE }>(t, input),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => {
                    if const { K::BACKEND } {
                        graph::$wasm::<K, OP, { graph::NATIVE }>(t, input)
                    } else {
                        graph::$wasm::<K, OP, { graph::WASM_SOFTWARE }>(t, input)
                    }
                }
                Plan::Software => {
                    if const { K::BACKEND } {
                        graph::$scalar::<K, OP, { graph::NATIVE }>(ScalarToken, input)
                    } else {
                        graph::$scalar::<K, OP, { graph::SOFTWARE }>(ScalarToken, input)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => {
                    if const { K::BACKEND } {
                        graph::$scalar::<K, OP, { graph::NATIVE }>(ScalarToken, input)
                    } else {
                        graph::$scalar::<K, OP, { graph::SOFTWARE }>(ScalarToken, input)
                    }
                }
            }
        }
    };
}
run_const!(
    narrow run4_const,
    run4_cfg,
    kernel4_with_v3_t,
    kernel4_with_neon_t,
    kernel4_with_wasm128_t,
    kernel4_with_scalar_t,
    4
);
run_const!(
    narrow run8_const,
    run8_cfg,
    kernel8_with_v3_t,
    kernel8_with_neon_t,
    kernel8_with_wasm128_t,
    kernel8_with_scalar_t,
    8
);
#[cfg(feature = "w512")]
run_const!(
    wide run16_const,
    run16_cfg,
    kernel16_with_v3_t,
    kernel16_with_v4_t,
    kernel16_with_neon_t,
    kernel16_with_wasm128_t,
    kernel16_with_scalar_t,
    16
);

macro_rules! token_const_narrow {
    ($name:ident, $run_const:ident, $cfg_v3:ident, $with_v3:ident, $cfg_neon:ident, $with_neon:ident, $cfg_wasm:ident, $with_wasm:ident, $cfg_scalar:ident, $with_scalar:ident, $n:literal) => {
        #[inline(always)]
        pub(super) fn $name<K: graph::Kernel, const OP: u8, T: IntoConcreteToken>(
            token: T,
            input: [f32; $n],
        ) -> Result<[f32; $n], ExpfError> {
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            if const {
                let tier = crate::plan::token_tier::<T>();
                tier == crate::plan::TIER_V3 || {
                    #[cfg(feature = "avx512")]
                    {
                        tier == crate::plan::TIER_V4
                    }
                    #[cfg(not(feature = "avx512"))]
                    {
                        false
                    }
                }
            } {
                let v3 = token.try_v3().unwrap();
                #[cfg(debug_assertions)]
                return graph::$cfg_v3::<{ graph::NATIVE }>(v3, input, OP, graph::cfg_of::<K>());
                #[cfg(not(debug_assertions))]
                return graph::$with_v3::<K, OP, { graph::NATIVE }>(v3, input);
            }
            #[cfg(target_arch = "aarch64")]
            if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
                let neon = token.try_neon().unwrap();
                #[cfg(debug_assertions)]
                return graph::$cfg_neon::<{ graph::NATIVE }>(
                    neon,
                    input,
                    OP,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_neon::<K, OP, { graph::NATIVE }>(neon, input);
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
                let wasm = token.try_wasm128().unwrap();
                if const { K::BACKEND } {
                    #[cfg(debug_assertions)]
                    return graph::$cfg_wasm::<{ graph::NATIVE }>(
                        wasm,
                        input,
                        OP,
                        graph::cfg_of::<K>(),
                    );
                    #[cfg(not(debug_assertions))]
                    return graph::$with_wasm::<K, OP, { graph::NATIVE }>(wasm, input);
                }
                if crate::wasm_fma::powf_f32_fuses() {
                    #[cfg(debug_assertions)]
                    return graph::$cfg_wasm::<{ graph::NATIVE }>(
                        wasm,
                        input,
                        OP,
                        graph::cfg_of::<K>(),
                    );
                    #[cfg(not(debug_assertions))]
                    return graph::$with_wasm::<K, OP, { graph::NATIVE }>(wasm, input);
                }
                #[cfg(debug_assertions)]
                return graph::$cfg_wasm::<{ graph::WASM_SOFTWARE }>(
                    wasm,
                    input,
                    OP,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_wasm::<K, OP, { graph::WASM_SOFTWARE }>(wasm, input);
            }
            if const { K::CALLER } {
                if const { K::BACKEND } {
                    #[cfg(debug_assertions)]
                    return graph::$cfg_scalar::<{ graph::NATIVE }>(
                        ScalarToken,
                        input,
                        OP,
                        graph::cfg_of::<K>(),
                    );
                    #[cfg(not(debug_assertions))]
                    return graph::$with_scalar::<K, OP, { graph::NATIVE }>(ScalarToken, input);
                }
                #[cfg(debug_assertions)]
                return graph::$cfg_scalar::<{ graph::SOFTWARE }>(
                    ScalarToken,
                    input,
                    OP,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_scalar::<K, OP, { graph::SOFTWARE }>(ScalarToken, input);
            }
            let plan = select(token, Execution::Upgrade, K::BACKEND, false);
            $run_const::<K, OP>(plan, input)
        }
    };
}
token_const_narrow!(
    run4_token_const,
    run4_const,
    kernel4_cfg_v3_t,
    kernel4_with_v3_t,
    kernel4_cfg_neon_t,
    kernel4_with_neon_t,
    kernel4_cfg_wasm128_t,
    kernel4_with_wasm128_t,
    kernel4_cfg_scalar_t,
    kernel4_with_scalar_t,
    4
);
token_const_narrow!(
    run8_token_const,
    run8_const,
    kernel8_cfg_v3_t,
    kernel8_with_v3_t,
    kernel8_cfg_neon_t,
    kernel8_with_neon_t,
    kernel8_cfg_wasm128_t,
    kernel8_with_wasm128_t,
    kernel8_cfg_scalar_t,
    kernel8_with_scalar_t,
    8
);

#[cfg(feature = "w512")]
#[inline(always)]
pub(super) fn run16_token_const<K: graph::Kernel, const OP: u8, T: IntoConcreteToken>(
    token: T,
    input: [f32; 16],
) -> Result<[f32; 16], ExpfError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        let v4 = token.try_v4().unwrap();
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_v4_t::<{ graph::NATIVE }>(v4, input, OP, graph::cfg_of::<K>());
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_v4_t::<K, OP, { graph::NATIVE }>(v4, input);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V3 } {
        #[cfg(feature = "avx512")]
        if const { !K::CALLER }
            && let Some(v4) = crate::plan::upgrade_v4()
        {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_v4_t::<{ graph::NATIVE }>(
                v4,
                input,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_v4_t::<K, OP, { graph::NATIVE }>(v4, input);
        }
        let v3 = token.try_v3().unwrap();
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_v3_t::<{ graph::NATIVE }>(v3, input, OP, graph::cfg_of::<K>());
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_v3_t::<K, OP, { graph::NATIVE }>(v3, input);
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        let neon = token.try_neon().unwrap();
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_neon_t::<{ graph::NATIVE }>(
            neon,
            input,
            OP,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_neon_t::<K, OP, { graph::NATIVE }>(neon, input);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        let wasm = token.try_wasm128().unwrap();
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                input,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_wasm128_t::<K, OP, { graph::NATIVE }>(wasm, input);
        }
        if crate::wasm_fma::powf_f32_fuses() {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                input,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_wasm128_t::<K, OP, { graph::NATIVE }>(wasm, input);
        }
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_wasm128_t::<{ graph::WASM_SOFTWARE }>(
            wasm,
            input,
            OP,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_wasm128_t::<K, OP, { graph::WASM_SOFTWARE }>(wasm, input);
    }
    if const { K::CALLER } {
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_scalar_t::<{ graph::NATIVE }>(
                ScalarToken,
                input,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_scalar_t::<K, OP, { graph::NATIVE }>(ScalarToken, input);
        }
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_scalar_t::<{ graph::SOFTWARE }>(
            ScalarToken,
            input,
            OP,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_scalar_t::<K, OP, { graph::SOFTWARE }>(ScalarToken, input);
    }
    let plan = select(token, Execution::Upgrade, K::BACKEND, true);
    run16_const::<K, OP>(plan, input)
}

#[inline(always)]
pub(super) fn run1_cfg(
    plan: Plan,
    input: f32,
    op: u8,
    backend: bool,
    cfg: graph::KernelCfg,
) -> Result<f32, ExpfError> {
    let use_scalar = matches!(plan, Plan::Software) || {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            matches!(plan, Plan::Wasm(_, false))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            false
        }
    };
    if use_scalar {
        return if backend {
            graph::kernel1_cfg::<{ graph::NATIVE }>(input, op, cfg)
        } else {
            graph::kernel1_cfg::<{ graph::SOFTWARE }>(input, op, cfg)
        };
    }
    run4_cfg(plan, [input; 4], op, backend, cfg)
        .map(|result| result[0])
        .map_err(|error| ExpfError {
            lane_mask: 1,
            ..error
        })
}

#[inline(always)]
pub(super) fn run1_const<K: graph::Kernel, const OP: u8>(
    plan: Plan,
    input: f32,
) -> Result<f32, ExpfError> {
    let use_scalar = matches!(plan, Plan::Software) || {
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            matches!(plan, Plan::Wasm(_, false))
        }
        #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
        {
            false
        }
    };
    if use_scalar {
        return if const { K::BACKEND } {
            graph::kernel1_with::<K, OP, { graph::NATIVE }>(input)
        } else {
            graph::kernel1_with::<K, OP, { graph::SOFTWARE }>(input)
        };
    }
    run4_const::<K, OP>(plan, [input; 4])
        .map(|result| result[0])
        .map_err(|error| ExpfError {
            lane_mask: 1,
            ..error
        })
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn run_slice_cfg(
    plan: Plan,
    src: &[f32],
    dst: &mut [f32],
    op: u8,
    backend: bool,
    cfg: graph::KernelCfg,
) -> Result<(), (usize, ExpfError)> {
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => graph::slice8_cfg_v3_t::<{ graph::NATIVE }>(t, src, dst, op, cfg),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => graph::slice16_cfg_v4_t::<{ graph::NATIVE }>(t, src, dst, op, cfg),
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => graph::slice8_cfg_neon_t::<{ graph::NATIVE }>(t, src, dst, op, cfg),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, true) => {
            graph::slice4_cfg_wasm128_t::<{ graph::NATIVE }>(t, src, dst, op, cfg)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(_, false) => graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, op, cfg),
        Plan::Software => {
            if backend {
                graph::slice1_cfg_scalar::<{ graph::NATIVE }>(src, dst, op, cfg)
            } else {
                graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, op, cfg)
            }
        }
        #[cfg(all(feature = "std", not(miri)))]
        Plan::Std => {
            if backend {
                graph::slice1_cfg_scalar::<{ graph::NATIVE }>(src, dst, op, cfg)
            } else {
                graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, op, cfg)
            }
        }
    }
}

#[inline(always)]
pub(super) fn run_slice_const<K: graph::Kernel, const OP: u8>(
    plan: Plan,
    src: &[f32],
    dst: &mut [f32],
) -> Result<(), (usize, ExpfError)> {
    #[cfg(debug_assertions)]
    {
        run_slice_cfg(plan, src, dst, OP, K::BACKEND, graph::cfg_of::<K>())
    }
    #[cfg(not(debug_assertions))]
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => graph::slice8_with_v3_t::<K, OP, { graph::NATIVE }>(t, src, dst),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => graph::slice16_with_v4_t::<K, OP, { graph::NATIVE }>(t, src, dst),
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => graph::slice8_with_neon_t::<K, OP, { graph::NATIVE }>(t, src, dst),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, true) => {
            graph::slice4_with_wasm128_t::<K, OP, { graph::NATIVE }>(t, src, dst)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(_, false) => {
            if const { K::BACKEND } {
                graph::slice1_with_scalar::<K, OP, { graph::NATIVE }>(src, dst)
            } else {
                graph::slice1_with_scalar::<K, OP, { graph::SOFTWARE }>(src, dst)
            }
        }
        Plan::Software => {
            if const { K::BACKEND } {
                graph::slice1_with_scalar::<K, OP, { graph::NATIVE }>(src, dst)
            } else {
                graph::slice1_with_scalar::<K, OP, { graph::SOFTWARE }>(src, dst)
            }
        }
        #[cfg(all(feature = "std", not(miri)))]
        Plan::Std => {
            if const { K::BACKEND } {
                graph::slice1_with_scalar::<K, OP, { graph::NATIVE }>(src, dst)
            } else {
                graph::slice1_with_scalar::<K, OP, { graph::SOFTWARE }>(src, dst)
            }
        }
    }
}

#[inline(always)]
pub(super) fn run_slice_token_const<K: graph::Kernel, const OP: u8, T: IntoConcreteToken>(
    token: T,
    src: &[f32],
    dst: &mut [f32],
) -> Result<(), (usize, ExpfError)> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        let v4 = token.try_v4().unwrap();
        #[cfg(debug_assertions)]
        return graph::slice16_cfg_v4_t::<{ graph::NATIVE }>(
            v4,
            src,
            dst,
            OP,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::slice16_with_v4_t::<K, OP, { graph::NATIVE }>(v4, src, dst);
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V3 } {
        #[cfg(feature = "avx512")]
        if const { !K::CALLER }
            && let Some(v4) = crate::plan::upgrade_v4()
        {
            #[cfg(debug_assertions)]
            return graph::slice16_cfg_v4_t::<{ graph::NATIVE }>(
                v4,
                src,
                dst,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::slice16_with_v4_t::<K, OP, { graph::NATIVE }>(v4, src, dst);
        }
        let v3 = token.try_v3().unwrap();
        #[cfg(debug_assertions)]
        return graph::slice8_cfg_v3_t::<{ graph::NATIVE }>(v3, src, dst, OP, graph::cfg_of::<K>());
        #[cfg(not(debug_assertions))]
        return graph::slice8_with_v3_t::<K, OP, { graph::NATIVE }>(v3, src, dst);
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        let neon = token.try_neon().unwrap();
        #[cfg(debug_assertions)]
        return graph::slice8_cfg_neon_t::<{ graph::NATIVE }>(
            neon,
            src,
            dst,
            OP,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::slice8_with_neon_t::<K, OP, { graph::NATIVE }>(neon, src, dst);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        let wasm = token.try_wasm128().unwrap();
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            return graph::slice4_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                src,
                dst,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::slice4_with_wasm128_t::<K, OP, { graph::NATIVE }>(wasm, src, dst);
        }
        if crate::wasm_fma::powf_f32_fuses() {
            #[cfg(debug_assertions)]
            return graph::slice4_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                src,
                dst,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::slice4_with_wasm128_t::<K, OP, { graph::NATIVE }>(wasm, src, dst);
        }
        #[cfg(debug_assertions)]
        return graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, OP, graph::cfg_of::<K>());
        #[cfg(not(debug_assertions))]
        return graph::slice1_with_scalar::<K, OP, { graph::SOFTWARE }>(src, dst);
    }
    if const { K::CALLER } {
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            return graph::slice1_cfg_scalar::<{ graph::NATIVE }>(
                src,
                dst,
                OP,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::slice1_with_scalar::<K, OP, { graph::NATIVE }>(src, dst);
        }
        #[cfg(debug_assertions)]
        return graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, OP, graph::cfg_of::<K>());
        #[cfg(not(debug_assertions))]
        return graph::slice1_with_scalar::<K, OP, { graph::SOFTWARE }>(src, dst);
    }
    let plan = select(token, Execution::Upgrade, K::BACKEND, true);
    run_slice_const::<K, OP>(plan, src, dst)
}
