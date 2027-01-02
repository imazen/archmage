//! One-time SIMD tier selection shared across all `magemath` operation families.
//!
//! Each operation resolves a [`Plan`] once at the entry boundary and reuses the
//! chosen capability proof across the whole vector or slice — never probing per
//! FMA or per chunk.

use crate::Execution;
use archmage::IntoConcreteToken;

/// Compile-time hardware tier tags returned by [`token_tier`].
pub(crate) const TIER_SCALAR: u8 = 0;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
pub(crate) const TIER_V3: u8 = 1;
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
pub(crate) const TIER_V4: u8 = 2;
#[cfg(target_arch = "aarch64")]
pub(crate) const TIER_NEON: u8 = 3;
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
pub(crate) const TIER_WASM: u8 = 4;

#[allow(dead_code)]
const fn has_feature(csv: &str, needle: &str) -> bool {
    let hay = csv.as_bytes();
    let want = needle.as_bytes();
    if want.is_empty() || want.len() > hay.len() {
        return false;
    }
    let mut start = 0;
    while start <= hay.len() {
        let mut end = start;
        while end < hay.len() && hay[end] != b',' {
            end += 1;
        }
        if end - start == want.len() {
            let mut eq = true;
            let mut i = 0;
            while i < want.len() {
                if hay[start + i] != want[i] {
                    eq = false;
                    break;
                }
                i += 1;
            }
            if eq {
                return true;
            }
        }
        if end == hay.len() {
            break;
        }
        start = end + 1;
    }
    false
}

/// Compile-time hardware tier for any concrete Archmage token.
///
/// Using `const { token_tier::<T>() }` lets rustc prune unreachable tier and
/// upgrade branches before monomorphization, keeping consumer LLVM IR compact
/// without adding any public trait bounds.
#[inline(always)]
pub(crate) const fn token_tier<T: archmage::SimdToken>() -> u8 {
    let f = T::TARGET_FEATURES;
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(feature = "avx512")]
        if has_feature(f, "avx512f")
            && has_feature(f, "avx512dq")
            && has_feature(f, "avx512vl")
            && has_feature(f, "avx512bw")
        {
            return TIER_V4;
        }
        if has_feature(f, "avx2") && has_feature(f, "fma") {
            return TIER_V3;
        }
    }
    #[cfg(target_arch = "aarch64")]
    if has_feature(f, "neon") {
        return TIER_NEON;
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if has_feature(f, "simd128") {
        return TIER_WASM;
    }
    let _ = f;
    TIER_SCALAR
}

/// Selected execution tier for a `magemath` operation.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Plan {
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    V3(archmage::X64V3Token),
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
    V4(archmage::X64V4Token),
    #[cfg(target_arch = "aarch64")]
    Neon(archmage::NeonToken),
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Wasm(archmage::Wasm128Token, bool),
    Software,
    #[cfg(all(feature = "std", not(miri)))]
    Std,
}

impl Plan {
    #[inline(always)]
    pub(crate) fn midp_slice_width(self) -> usize {
        match self {
            Self::Software => 1,
            #[cfg(all(feature = "std", not(miri)))]
            Self::Std => 1,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
            Self::V4(_) => 16,
            #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
            Self::V3(_) => 8,
            #[cfg(target_arch = "aarch64")]
            Self::Neon(_) => 8,
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            Self::Wasm(_, native) => {
                if native {
                    4
                } else {
                    1
                }
            }
        }
    }
}

#[inline(always)]
fn reattune_tier_wide() -> Plan {
    archmage::reattune!(
        upgrade(),
        [_v4_t(cfg(avx512)), _v3_t, _neon_t, _wasm128_t, _scalar_t]
    )
}

#[inline(always)]
fn reattune_tier_narrow() -> Plan {
    archmage::reattune!(upgrade(), [_v3_t, _neon_t, _wasm128_t, _scalar_t])
}

#[archmage::attune(_*_t, -wasm128, +v4(cfg(avx512)))]
fn upgrade(token: Token) -> Plan {
    select_tier(token, Execution::Caller, false)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[archmage::attune(_wasm128_t)]
fn upgrade(token: Token) -> Plan {
    select_tier(token, Execution::Caller, false)
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "avx512"))]
#[inline(always)]
pub(crate) fn upgrade_v4() -> Option<archmage::X64V4Token> {
    <archmage::X64V4Token as archmage::SimdToken>::summon()
}

/// Select the hardware tier without probing WASM FMA fusion or `std::f32::mul_add`.
///
/// On `wasm32`, `Plan::Wasm(token, false)` carries the raw `Wasm128Token`;
/// callers that distinguish native vs. software WASM FMA use [`select_f32`] or
/// [`select_powf`].
#[inline(always)]
pub(crate) fn select_tier<T: IntoConcreteToken>(
    token: T,
    execution: Execution,
    widen_v3: bool,
) -> Plan {
    let _ = (token, widen_v3);
    #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
    {
        #[cfg(feature = "avx512")]
        if let Some(t) = token.try_v4() {
            return Plan::V4(t);
        }
        if let Some(v3) = token.try_v3() {
            #[cfg(feature = "avx512")]
            if widen_v3
                && execution == Execution::Upgrade
                && let Some(v4) = upgrade_v4()
            {
                return Plan::V4(v4);
            }
            return Plan::V3(v3);
        }
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = token.try_neon() {
        return Plan::Neon(t);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Some(t) = token.try_wasm128() {
        return Plan::Wasm(t, false);
    }
    if execution == Execution::Caller {
        return Plan::Software;
    }
    if widen_v3 {
        reattune_tier_wide()
    } else {
        reattune_tier_narrow()
    }
}

/// Select a tier for `f32` polynomial families (`expf`, `logf`, `log1pf`).
#[inline(always)]
pub(crate) fn select_f32<T: IntoConcreteToken>(
    token: T,
    execution: Execution,
    backend: bool,
    widen_v3: bool,
) -> Plan {
    let _ = backend;
    let plan = select_tier(token, execution, widen_v3);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Plan::Wasm(t, _) = plan {
        return Plan::Wasm(t, backend || crate::wasm_fma::powf_f32_fuses());
    }
    plan
}

/// Select a tier for `powf` (`Midp`/`Lowp` `f32` and `Highp` `f64`), optionally
/// upgrading scalar software to `Plan::Std` when `std` hardware FMA is available.
#[inline(always)]
pub(crate) fn select_powf<T: IntoConcreteToken, const EXACT: bool, const DOUBLE: bool>(
    token: T,
    execution: Execution,
    widen_v3: bool,
    std_available: impl FnOnce() -> bool,
) -> Plan {
    let _ = &std_available;
    let plan = select_tier(token, execution, widen_v3);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    if let Plan::Wasm(t, _) = plan {
        return Plan::Wasm(
            t,
            !EXACT
                || if DOUBLE {
                    crate::wasm_fma::powf_f64_fuses()
                } else {
                    crate::wasm_fma::powf_f32_fuses()
                },
        );
    }
    #[cfg(all(feature = "std", not(miri)))]
    if EXACT
        && !DOUBLE
        && execution == Execution::Upgrade
        && matches!(plan, Plan::Software)
        && std_available()
    {
        return Plan::Std;
    }
    plan
}
