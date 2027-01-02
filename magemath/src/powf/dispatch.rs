use super::{PowfError, graph};
use crate::Execution;
pub(super) use crate::plan::Plan;
use archmage::{IntoConcreteToken, ScalarToken};

#[inline(always)]
fn std_available() -> bool {
    #[cfg(all(feature = "std", not(miri)))]
    {
        super::std_probe::available()
    }
    #[cfg(not(all(feature = "std", not(miri))))]
    {
        false
    }
}

#[inline(always)]
pub(super) fn select<T: IntoConcreteToken>(token: T, execution: Execution, widen_v3: bool) -> Plan {
    crate::plan::select_powf::<T, true, false>(token, execution, widen_v3, std_available)
}

#[inline(always)]
pub(super) fn select_relaxed<T: IntoConcreteToken>(
    token: T,
    execution: Execution,
    widen_v3: bool,
) -> Plan {
    crate::plan::select_powf::<T, false, false>(token, execution, widen_v3, std_available)
}

#[inline(always)]
pub(super) fn select_highp<T: IntoConcreteToken>(
    token: T,
    execution: Execution,
    widen_v3: bool,
) -> Plan {
    crate::plan::select_powf::<T, true, true>(token, execution, widen_v3, std_available)
}

macro_rules! run_cfg {
    (narrow $name:ident, $v3:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[cfg_attr(debug_assertions, inline(never))]
        #[cfg_attr(not(debug_assertions), inline(always))]
        pub(super) fn $name(
            plan: Plan,
            backend: bool,
            bases: [f32; $n],
            exponent: f32,
            cfg: graph::KernelCfg,
        ) -> Result<[f32; $n], PowfError> {
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v3::<{ graph::NATIVE }>(t.v3(), bases, exponent, cfg),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => {
                    graph::$wasm::<{ graph::WASM_SOFTWARE }>(t, bases, exponent, cfg)
                }
                Plan::Software => {
                    if backend {
                        graph::$scalar::<{ graph::NATIVE }>(ScalarToken, bases, exponent, cfg)
                    } else {
                        graph::$scalar::<{ graph::SOFTWARE }>(ScalarToken, bases, exponent, cfg)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => graph::$scalar::<{ graph::STD }>(ScalarToken, bases, exponent, cfg),
            }
        }
    };
    (wide $name:ident, $v3:ident, $v4:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[cfg_attr(debug_assertions, inline(never))]
        #[cfg_attr(not(debug_assertions), inline(always))]
        pub(super) fn $name(
            plan: Plan,
            backend: bool,
            bases: [f32; $n],
            exponent: f32,
            cfg: graph::KernelCfg,
        ) -> Result<[f32; $n], PowfError> {
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v4::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<{ graph::NATIVE }>(t, bases, exponent, cfg),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => {
                    graph::$wasm::<{ graph::WASM_SOFTWARE }>(t, bases, exponent, cfg)
                }
                Plan::Software => {
                    if backend {
                        graph::$scalar::<{ graph::NATIVE }>(ScalarToken, bases, exponent, cfg)
                    } else {
                        graph::$scalar::<{ graph::SOFTWARE }>(ScalarToken, bases, exponent, cfg)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => graph::$scalar::<{ graph::STD }>(ScalarToken, bases, exponent, cfg),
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
        pub(super) fn $name<K: graph::Kernel>(
            plan: Plan,
            bases: [f32; $n],
            exponent: f32,
        ) -> Result<[f32; $n], PowfError> {
            #[cfg(debug_assertions)]
            {
                return $cfg_fn(plan, K::BACKEND, bases, exponent, graph::cfg_of::<K>());
            }
            #[cfg(not(debug_assertions))]
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v3::<K, { graph::NATIVE }>(t.v3(), bases, exponent),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => {
                    if const { K::BACKEND } {
                        graph::$wasm::<K, { graph::NATIVE }>(t, bases, exponent)
                    } else {
                        graph::$wasm::<K, { graph::WASM_SOFTWARE }>(t, bases, exponent)
                    }
                }
                Plan::Software => {
                    if const { K::BACKEND } {
                        graph::$scalar::<K, { graph::NATIVE }>(ScalarToken, bases, exponent)
                    } else {
                        graph::$scalar::<K, { graph::SOFTWARE }>(ScalarToken, bases, exponent)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => {
                    if const { !K::BACKEND } {
                        graph::$scalar::<K, { graph::STD }>(ScalarToken, bases, exponent)
                    } else {
                        graph::$scalar::<K, { graph::NATIVE }>(ScalarToken, bases, exponent)
                    }
                }
            }
        }
    };
    (wide $name:ident, $cfg_fn:ident, $v3:ident, $v4:ident, $neon:ident, $wasm:ident, $scalar:ident, $n:literal) => {
        #[inline(always)]
        pub(super) fn $name<K: graph::Kernel>(
            plan: Plan,
            bases: [f32; $n],
            exponent: f32,
        ) -> Result<[f32; $n], PowfError> {
            #[cfg(debug_assertions)]
            {
                return $cfg_fn(plan, K::BACKEND, bases, exponent, graph::cfg_of::<K>());
            }
            #[cfg(not(debug_assertions))]
            match plan {
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
                Plan::V3(t) => graph::$v3::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
                Plan::V4(t) => graph::$v4::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(target_arch = "aarch64")]
                Plan::Neon(t) => graph::$neon::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, true) => graph::$wasm::<K, { graph::NATIVE }>(t, bases, exponent),
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                Plan::Wasm(t, false) => {
                    if const { K::BACKEND } {
                        graph::$wasm::<K, { graph::NATIVE }>(t, bases, exponent)
                    } else {
                        graph::$wasm::<K, { graph::WASM_SOFTWARE }>(t, bases, exponent)
                    }
                }
                Plan::Software => {
                    if const { K::BACKEND } {
                        graph::$scalar::<K, { graph::NATIVE }>(ScalarToken, bases, exponent)
                    } else {
                        graph::$scalar::<K, { graph::SOFTWARE }>(ScalarToken, bases, exponent)
                    }
                }
                #[cfg(all(feature = "std", not(miri)))]
                Plan::Std => {
                    if const { !K::BACKEND } {
                        graph::$scalar::<K, { graph::STD }>(ScalarToken, bases, exponent)
                    } else {
                        graph::$scalar::<K, { graph::NATIVE }>(ScalarToken, bases, exponent)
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
        pub(super) fn $name<K: graph::Kernel, T: IntoConcreteToken>(
            token: T,
            bases: [f32; $n],
            exponent: f32,
        ) -> Result<[f32; $n], PowfError> {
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
                return graph::$cfg_v3::<{ graph::NATIVE }>(
                    v3,
                    bases,
                    exponent,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_v3::<K, { graph::NATIVE }>(v3, bases, exponent);
            }
            #[cfg(target_arch = "aarch64")]
            if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
                let neon = token.try_neon().unwrap();
                #[cfg(debug_assertions)]
                return graph::$cfg_neon::<{ graph::NATIVE }>(
                    neon,
                    bases,
                    exponent,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_neon::<K, { graph::NATIVE }>(neon, bases, exponent);
            }
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
                let wasm = token.try_wasm128().unwrap();
                if const { K::BACKEND } {
                    #[cfg(debug_assertions)]
                    return graph::$cfg_wasm::<{ graph::NATIVE }>(
                        wasm,
                        bases,
                        exponent,
                        graph::cfg_of::<K>(),
                    );
                    #[cfg(not(debug_assertions))]
                    return graph::$with_wasm::<K, { graph::NATIVE }>(wasm, bases, exponent);
                }
                if crate::wasm_fma::powf_f32_fuses() {
                    #[cfg(debug_assertions)]
                    return graph::$cfg_wasm::<{ graph::NATIVE }>(
                        wasm,
                        bases,
                        exponent,
                        graph::cfg_of::<K>(),
                    );
                    #[cfg(not(debug_assertions))]
                    return graph::$with_wasm::<K, { graph::NATIVE }>(wasm, bases, exponent);
                }
                #[cfg(debug_assertions)]
                return graph::$cfg_wasm::<{ graph::WASM_SOFTWARE }>(
                    wasm,
                    bases,
                    exponent,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_wasm::<K, { graph::WASM_SOFTWARE }>(wasm, bases, exponent);
            }
            if const { K::CALLER } {
                if const { K::BACKEND } {
                    #[cfg(debug_assertions)]
                    return graph::$cfg_scalar::<{ graph::NATIVE }>(
                        ScalarToken,
                        bases,
                        exponent,
                        graph::cfg_of::<K>(),
                    );
                    #[cfg(not(debug_assertions))]
                    return graph::$with_scalar::<K, { graph::NATIVE }>(
                        ScalarToken,
                        bases,
                        exponent,
                    );
                }
                #[cfg(debug_assertions)]
                return graph::$cfg_scalar::<{ graph::SOFTWARE }>(
                    ScalarToken,
                    bases,
                    exponent,
                    graph::cfg_of::<K>(),
                );
                #[cfg(not(debug_assertions))]
                return graph::$with_scalar::<K, { graph::SOFTWARE }>(ScalarToken, bases, exponent);
            }
            let plan = if const { K::BACKEND } {
                select_relaxed(token, Execution::Upgrade, false)
            } else {
                select(token, Execution::Upgrade, false)
            };
            $run_const::<K>(plan, bases, exponent)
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
pub(super) fn run16_token_const<K: graph::Kernel, T: IntoConcreteToken>(
    token: T,
    bases: [f32; 16],
    exponent: f32,
) -> Result<[f32; 16], PowfError> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        let v4 = token.try_v4().unwrap();
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_v4_t::<{ graph::NATIVE }>(
            v4,
            bases,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_v4_t::<K, { graph::NATIVE }>(v4, bases, exponent);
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
                bases,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_v4_t::<K, { graph::NATIVE }>(v4, bases, exponent);
        }
        let v3 = token.try_v3().unwrap();
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_v3_t::<{ graph::NATIVE }>(
            v3,
            bases,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_v3_t::<K, { graph::NATIVE }>(v3, bases, exponent);
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        let neon = token.try_neon().unwrap();
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_neon_t::<{ graph::NATIVE }>(
            neon,
            bases,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_neon_t::<K, { graph::NATIVE }>(neon, bases, exponent);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        let wasm = token.try_wasm128().unwrap();
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                bases,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_wasm128_t::<K, { graph::NATIVE }>(wasm, bases, exponent);
        }
        if crate::wasm_fma::powf_f32_fuses() {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                bases,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_wasm128_t::<K, { graph::NATIVE }>(wasm, bases, exponent);
        }
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_wasm128_t::<{ graph::WASM_SOFTWARE }>(
            wasm,
            bases,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_wasm128_t::<K, { graph::WASM_SOFTWARE }>(
            wasm, bases, exponent,
        );
    }
    if const { K::CALLER } {
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            return graph::kernel16_cfg_scalar_t::<{ graph::NATIVE }>(
                ScalarToken,
                bases,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            return graph::kernel16_with_scalar_t::<K, { graph::NATIVE }>(
                ScalarToken,
                bases,
                exponent,
            );
        }
        #[cfg(debug_assertions)]
        return graph::kernel16_cfg_scalar_t::<{ graph::SOFTWARE }>(
            ScalarToken,
            bases,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        return graph::kernel16_with_scalar_t::<K, { graph::SOFTWARE }>(
            ScalarToken,
            bases,
            exponent,
        );
    }
    let plan = if const { K::BACKEND } {
        select_relaxed(token, Execution::Upgrade, true)
    } else {
        select(token, Execution::Upgrade, true)
    };
    run16_const::<K>(plan, bases, exponent)
}

#[inline(always)]
pub(super) fn run1_cfg(
    plan: Plan,
    input: f32,
    exponent: f32,
    backend: bool,
    cfg: graph::KernelCfg,
) -> Result<f32, PowfError> {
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
            graph::kernel1_cfg::<{ graph::NATIVE }>(input, exponent, cfg)
        } else {
            graph::kernel1_cfg::<{ graph::SOFTWARE }>(input, exponent, cfg)
        };
    }
    #[cfg(all(feature = "std", not(miri)))]
    if matches!(plan, Plan::Std) {
        return graph::kernel1_cfg::<{ graph::STD }>(input, exponent, cfg);
    }
    run4_cfg(plan, backend, [input; 4], exponent, cfg)
        .map(|result| result[0])
        .map_err(|error| PowfError {
            lane_mask: 1,
            ..error
        })
}

#[inline(always)]
pub(super) fn run1_const<K: graph::Kernel>(
    plan: Plan,
    input: f32,
    exponent: f32,
) -> Result<f32, PowfError> {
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
            graph::kernel1_with::<K, { graph::NATIVE }>(input, exponent)
        } else {
            graph::kernel1_with::<K, { graph::SOFTWARE }>(input, exponent)
        };
    }
    #[cfg(all(feature = "std", not(miri)))]
    if matches!(plan, Plan::Std) {
        return if const { !K::BACKEND } {
            graph::kernel1_with::<K, { graph::STD }>(input, exponent)
        } else {
            graph::kernel1_with::<K, { graph::NATIVE }>(input, exponent)
        };
    }
    run4_const::<K>(plan, [input; 4], exponent)
        .map(|result| result[0])
        .map_err(|error| PowfError {
            lane_mask: 1,
            ..error
        })
}

#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
pub(super) fn run_slice_cfg(
    plan: Plan,
    backend: bool,
    src: &[f32],
    dst: &mut [f32],
    exponent: f32,
    cfg: graph::KernelCfg,
) -> Result<(), (usize, PowfError)> {
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => graph::slice8_cfg_v3_t::<{ graph::NATIVE }>(t, src, dst, exponent, cfg),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => graph::slice16_cfg_v4_t::<{ graph::NATIVE }>(t, src, dst, exponent, cfg),
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => graph::slice8_cfg_neon_t::<{ graph::NATIVE }>(t, src, dst, exponent, cfg),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, true) => {
            graph::slice4_cfg_wasm128_t::<{ graph::NATIVE }>(t, src, dst, exponent, cfg)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(_, false) => {
            graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, exponent, cfg)
        }
        Plan::Software => {
            if backend {
                graph::slice1_cfg_scalar::<{ graph::NATIVE }>(src, dst, exponent, cfg)
            } else {
                graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(src, dst, exponent, cfg)
            }
        }
        #[cfg(all(feature = "std", not(miri)))]
        Plan::Std => graph::slice1_cfg_scalar::<{ graph::STD }>(src, dst, exponent, cfg),
    }
}

#[inline(always)]
pub(super) fn run_slice<K: graph::Kernel>(
    plan: Plan,
    src: &[f32],
    dst: &mut [f32],
    exponent: f32,
) -> Result<(), (usize, PowfError)> {
    #[cfg(debug_assertions)]
    {
        run_slice_cfg(plan, K::BACKEND, src, dst, exponent, graph::cfg_of::<K>())
    }
    #[cfg(not(debug_assertions))]
    match plan {
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        Plan::V3(t) => graph::slice8_with_v3_t::<K, { graph::NATIVE }>(t, src, dst, exponent),
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
        Plan::V4(t) => graph::slice16_with_v4_t::<K, { graph::NATIVE }>(t, src, dst, exponent),
        #[cfg(target_arch = "aarch64")]
        Plan::Neon(t) => graph::slice8_with_neon_t::<K, { graph::NATIVE }>(t, src, dst, exponent),
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(t, true) => {
            graph::slice4_with_wasm128_t::<K, { graph::NATIVE }>(t, src, dst, exponent)
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        Plan::Wasm(_, false) => {
            if const { K::BACKEND } {
                graph::slice1_with_scalar::<K, { graph::NATIVE }>(src, dst, exponent)
            } else {
                graph::slice1_with_scalar::<K, { graph::SOFTWARE }>(src, dst, exponent)
            }
        }
        Plan::Software => {
            if const { K::BACKEND } {
                graph::slice1_with_scalar::<K, { graph::NATIVE }>(src, dst, exponent)
            } else {
                graph::slice1_with_scalar::<K, { graph::SOFTWARE }>(src, dst, exponent)
            }
        }
        #[cfg(all(feature = "std", not(miri)))]
        Plan::Std => {
            if const { !K::BACKEND } {
                graph::slice1_with_scalar::<K, { graph::STD }>(src, dst, exponent)
            } else {
                graph::slice1_with_scalar::<K, { graph::NATIVE }>(src, dst, exponent)
            }
        }
    }
}

#[inline(always)]
pub(super) fn run_slice_token_const<K: graph::Kernel, T: IntoConcreteToken>(
    token: T,
    src: &[f32],
    dst: &mut [f32],
    exponent: f32,
) -> Result<(), (Plan, usize, PowfError)> {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V4 } {
        let v4 = token.try_v4().unwrap();
        #[cfg(debug_assertions)]
        let res = graph::slice16_cfg_v4_t::<{ graph::NATIVE }>(
            v4,
            src,
            dst,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        let res = graph::slice16_with_v4_t::<K, { graph::NATIVE }>(v4, src, dst, exponent);
        return res.map_err(|(base, e)| (Plan::V4(v4), base, e));
    }
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_V3 } {
        #[cfg(feature = "avx512")]
        if const { !K::CALLER }
            && let Some(v4) = crate::plan::upgrade_v4()
        {
            #[cfg(debug_assertions)]
            let res = graph::slice16_cfg_v4_t::<{ graph::NATIVE }>(
                v4,
                src,
                dst,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            let res = graph::slice16_with_v4_t::<K, { graph::NATIVE }>(v4, src, dst, exponent);
            return res.map_err(|(base, e)| (Plan::V4(v4), base, e));
        }
        let v3 = token.try_v3().unwrap();
        #[cfg(debug_assertions)]
        let res = graph::slice8_cfg_v3_t::<{ graph::NATIVE }>(
            v3,
            src,
            dst,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        let res = graph::slice8_with_v3_t::<K, { graph::NATIVE }>(v3, src, dst, exponent);
        return res.map_err(|(base, e)| (Plan::V3(v3), base, e));
    }
    #[cfg(target_arch = "aarch64")]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_NEON } {
        let neon = token.try_neon().unwrap();
        #[cfg(debug_assertions)]
        let res = graph::slice8_cfg_neon_t::<{ graph::NATIVE }>(
            neon,
            src,
            dst,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        let res = graph::slice8_with_neon_t::<K, { graph::NATIVE }>(neon, src, dst, exponent);
        return res.map_err(|(base, e)| (Plan::Neon(neon), base, e));
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if const { crate::plan::token_tier::<T>() == crate::plan::TIER_WASM } {
        let wasm = token.try_wasm128().unwrap();
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            let res = graph::slice4_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                src,
                dst,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            let res =
                graph::slice4_with_wasm128_t::<K, { graph::NATIVE }>(wasm, src, dst, exponent);
            return res.map_err(|(base, e)| (Plan::Wasm(wasm, true), base, e));
        }
        if crate::wasm_fma::powf_f32_fuses() {
            #[cfg(debug_assertions)]
            let res = graph::slice4_cfg_wasm128_t::<{ graph::NATIVE }>(
                wasm,
                src,
                dst,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            let res =
                graph::slice4_with_wasm128_t::<K, { graph::NATIVE }>(wasm, src, dst, exponent);
            return res.map_err(|(base, e)| (Plan::Wasm(wasm, true), base, e));
        }
        #[cfg(debug_assertions)]
        let res = graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(
            src,
            dst,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        let res = graph::slice1_with_scalar::<K, { graph::SOFTWARE }>(src, dst, exponent);
        return res.map_err(|(base, e)| (Plan::Wasm(wasm, false), base, e));
    }
    if const { K::CALLER } {
        if const { K::BACKEND } {
            #[cfg(debug_assertions)]
            let res = graph::slice1_cfg_scalar::<{ graph::NATIVE }>(
                src,
                dst,
                exponent,
                graph::cfg_of::<K>(),
            );
            #[cfg(not(debug_assertions))]
            let res = graph::slice1_with_scalar::<K, { graph::NATIVE }>(src, dst, exponent);
            return res.map_err(|(base, e)| (Plan::Software, base, e));
        }
        #[cfg(debug_assertions)]
        let res = graph::slice1_cfg_scalar::<{ graph::SOFTWARE }>(
            src,
            dst,
            exponent,
            graph::cfg_of::<K>(),
        );
        #[cfg(not(debug_assertions))]
        let res = graph::slice1_with_scalar::<K, { graph::SOFTWARE }>(src, dst, exponent);
        return res.map_err(|(base, e)| (Plan::Software, base, e));
    }
    let plan = if const { K::BACKEND } {
        select_relaxed(token, Execution::Upgrade, true)
    } else {
        select(token, Execution::Upgrade, true)
    };
    run_slice::<K>(plan, src, dst, exponent).map_err(|(base, e)| (plan, base, e))
}
