//! Integration test crate: archmage with NO feature flags.
//!
//! This crate depends on archmage with zero features enabled — no "avx512",
//! no "std". It exercises all dispatch macros to verify they generate valid,
//! warning-free code without any cargo feature gates.
//!
//! If a macro silently wraps variants in `#[cfg(feature = "avx512")]`, those
//! variants become dead code here (the feature doesn't exist in this crate),
//! and `#[deny(dead_code)]` will catch it.
#![deny(warnings)]
#![allow(deprecated)] // Legacy SimdToken usage in autoversion — will migrate to tokenless
#![no_std]

extern crate alloc;
use alloc::vec::Vec;

use archmage::prelude::*;

// ============================================================================
// #[autoversion] — default tiers (includes v4)
// ============================================================================

#[autoversion]
pub fn sum_squares(_token: SimdToken, data: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for &x in data {
        sum += x * x;
    }
    sum
}

#[autoversion]
pub fn scale_vec(_token: SimdToken, data: &[f32], factor: f32) -> Vec<f32> {
    data.iter().map(|&x| x * factor).collect()
}

// ============================================================================
// #[autoversion] — explicit tiers including v4
// ============================================================================

#[autoversion(v3, v4, neon)]
pub fn dot_product(_token: SimdToken, a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut sum = 0.0f32;
    for i in 0..n {
        sum += a[i] * b[i];
    }
    sum
}

// ============================================================================
// #[autoversion] — explicit non-x86 tiers (issue #34 repro)
// ============================================================================
//
// On 32-bit x86 (target_arch = "x86"), none of `v3` / `neon` / `wasm128`
// are dispatchable — every variant is cfg'd out. The dispatcher's
// `use archmage::SimdToken;` then has nothing to refer to and triggers
// `unused_imports` warnings unless the macro suppresses them.
//
// The downstream symptom (per issue #34) is a warning like:
//   warning: unused import: `entropy_score`
// pointing at the user's fn declaration via the dispatcher's quote_spanned!.
//
// This crate compiles with `#![deny(warnings)]`, so any regression breaks
// the build on i686.

#[autoversion(v3, neon, wasm128)]
pub fn entropy_score(_token: SimdToken, data: &[u8]) -> u32 {
    let mut score = 0u32;
    for &b in data {
        score = score.wrapping_add(b as u32);
    }
    score
}

#[autoversion(v3, neon, wasm128)]
pub fn premul_u8_impl(_token: SimdToken, buf: &mut [u8]) {
    for chunk in buf.as_chunks_mut::<4>().0 {
        let a = chunk[3] as u16;
        chunk[0] = ((chunk[0] as u16 * a + 127) / 255) as u8;
        chunk[1] = ((chunk[1] as u16 * a + 127) / 255) as u8;
        chunk[2] = ((chunk[2] as u16 * a + 127) / 255) as u8;
    }
}

// ============================================================================
// #[autoversion] with self receiver
// ============================================================================

pub struct Buffer {
    data: Vec<f32>,
}

impl Buffer {
    #[autoversion]
    pub fn total(&self, _token: SimdToken) -> f32 {
        self.data.iter().sum()
    }
}

// ============================================================================
// attuned! in value position (clippy -D warnings runs on this crate)
// ============================================================================
//
// A call that resolves to a single guaranteed arm (every covered call in an
// #[attune] body, or a scalar-only list) used to expand to
// `{ 'l: { { break 'l f(x); } } }`; in a `let`, argument or `return` clippy
// reported diverging_sub_expression. A statement-start continuation such as
// `attuned!(f(x)) + 1` in an #[attune] body did not parse.

#[attune(make(_v3, _v3_t, _scalar, _scalar_t, _))]
pub fn bump(x: u32) -> u32 {
    x + 1
}

fn identity(x: u32) -> u32 {
    x
}

pub fn scalar_let(x: u32) -> u32 {
    let y = attuned!(bump(x), [_scalar]);
    y * 2
}

pub fn scalar_arg(x: u32) -> u32 {
    identity(attuned!(bump(x), [_scalar]))
}

#[attune(make(_v3, _v3_t, _scalar, _scalar_t, _))]
pub fn covered_let(x: u32) -> u32 {
    let y = attuned!(bump(x));
    y * 2
}

#[attune(make(_v3, _v3_t, _scalar, _scalar_t, _))]
pub fn covered_arg(x: u32) -> u32 {
    let y = identity(attuned!(bump(x)));
    y * 2
}

#[attune(make(_v3, _v3_t, _scalar, _scalar_t, _))]
pub fn covered_return(x: u32) -> u32 {
    if x == 0 {
        return attuned!(bump(x));
    }
    x
}

#[attune(make(_v3, _v3_t, _scalar, _scalar_t, _))]
pub fn covered_statement_start(x: u32) -> u32 {
    attuned!(bump(x)) + attuned!(bump(x)).wrapping_mul(2)
}

// Give both build targets concrete calls to the emitted dispatchers.
#[arcane]
pub fn add_one_v3(_token: X64V3Token, x: f32) -> f32 {
    add_one(x)
}

#[rite(v3)]
fn add_one(x: f32) -> f32 {
    x + 1.0
}

fn add_one_scalar(_token: ScalarToken, x: f32) -> f32 {
    x + 1.0
}

pub fn dispatch_add_one(x: f32) -> f32 {
    incant!(add_one(x), [v3, scalar])
}

pub fn no_features_magemath_smoke(x: f32) -> f32 {
    const EXP_CFG: u128 = magemath::expf::ExpfOptions::new()
        .domain(magemath::expf::ExpfDomain::SignedUnit)
        .assume_in_bounds()
        .bits();
    magemath::expf::Expf::<EXP_CFG>::exp2_infallible(x)
}

#[cfg(all(target_arch = "x86_64", not(target_feature = "sse2")))]
pub fn soft_float_smoke(x: f32) -> f32 {
    use magetypes::simd::f32x8;
    assert!(!archmage::is_x86_feature_available!("sse2"));
    assert!(!archmage::is_x86_feature_available!("avx2"));
    assert!(X64V1Token::summon().is_none());
    let lanes = f32x8::splat_t(ScalarToken, dispatch_add_one(x));
    let _ = magetypes::simd::i64x8::splat_t(ScalarToken, 1);
    magemath::expf::try_exp(lanes.to_array()[0]).unwrap()
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[archmage::arcane]
fn nested_leaf_neon(_t: NeonToken, v: f32) -> f32 {
    v + 10.0
}

fn nested_leaf_scalar(_t: ScalarToken, v: f32) -> f32 {
    v + 0.5
}

#[archmage::autoversion(neon)]
pub fn nested_incant_in_autoversion(v: f32) -> f32 {
    incant!(nested_leaf(v), [neon, scalar])
}

// Nested incant! inside #[arcane] with a non-underscore `token` binding and
// LE-only callee must compile warning-free on aarch64_be (no E0425, no
// unused_variables).
#[cfg(target_arch = "aarch64")]
#[archmage::arcane]
fn nested_incant_in_arcane_neon(token: NeonToken, v: f32) -> f32 {
    incant!(nested_leaf(v), [neon, scalar])
}

// Private #[attune(make(...))] variants must not emit dead_code warnings on
// aarch64_be, and nested attuned! with LE-only callees must compile cleanly.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "neon")]
fn le_attuned_leaf_neon(v: f32) -> f32 {
    v + 20.0
}

fn le_attuned_leaf_scalar(v: f32) -> f32 {
    v + 0.25
}

#[attune(make(_neon_t, _scalar_t))]
fn private_attune_proof_family(v: f32) -> f32 {
    attuned!(le_attuned_leaf(v), [_neon, _scalar])
}

pub fn call_private_attune_proof_family(v: f32) -> f32 {
    attuned!(private_attune_proof_family(v), [_neon_t, _scalar_t])
}

#[attune(make(_neon, _scalar))]
fn private_attune_direct_family(v: f32) -> f32 {
    v + 2.0
}

#[attune(dispatch)]
pub fn nested_attuned_dispatch(v: f32) -> f32 {
    attuned!(le_attuned_leaf(v), [_neon, _scalar])
        + attuned!(private_attune_direct_family(v), [_neon, _scalar])
}

#[cfg(target_arch = "aarch64")]
#[archmage::rite(neon)]
fn nested_incant_in_tokenless_rite_neon(v: f32) -> f32 {
    incant!(nested_leaf(v), [neon, scalar])
}

#[cfg(target_arch = "aarch64")]
pub fn call_nested_neon_variants(v: f32) -> f32 {
    #[archmage::arcane]
    fn call_tokenless_rite_neon(_t: NeonToken, v: f32) -> f32 {
        nested_incant_in_tokenless_rite_neon(v)
    }
    if let Some(t) = NeonToken::summon() {
        nested_incant_in_arcane_neon(t, v) + call_tokenless_rite_neon(t, v)
    } else {
        v
    }
}

#[cfg(all(target_arch = "aarch64", target_endian = "big"))]
pub fn aarch64_be_smoke(x: f32) -> f32 {
    // 1. All ARM64 tokens decline selection on big-endian AArch64.
    assert!(NeonToken::summon().is_none());
    assert_eq!(NeonToken::compiled_with(), Some(false));
    assert!(Arm64V2Token::summon().is_none());
    assert!(Arm64V3Token::summon().is_none());

    // 2. Top-level dispatch no longer references NEON variants on aarch64_be,
    //    so LE-only NEON leaves need no forwarding shim.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    fn le_only_neon(_t: NeonToken, v: f32) -> f32 {
        v + 100.0
    }
    fn le_only_scalar(_t: ScalarToken, v: f32) -> f32 {
        v + 1.0
    }
    let via_incant = incant!(le_only(x), [neon, scalar]);

    // 3. Existing plain #[cfg(target_arch = "aarch64")] direct-call pattern
    //    and magetypes::simd::neon types continue to compile on aarch64_be.
    #[cfg(target_arch = "aarch64")]
    #[archmage::arcane]
    fn direct_neon(t: NeonToken, v: f32) -> f32 {
        magetypes::simd::neon::f32x4::splat_t(t, v).to_array()[0]
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = NeonToken::summon() {
        return direct_neon(t, via_incant);
    }

    // 4. Nested dispatch inside #[autoversion(neon)], #[arcane], #[attune(dispatch)],
    //    #[rite(neon)], and private #[attune(make(_neon_t, _scalar_t))] compiles
    //    warning-free on aarch64_be even when callees are LE-only, and selects
    //    scalar at runtime.
    let via_nested = nested_incant_in_autoversion(via_incant);
    assert!((via_nested - (x + 1.5)).abs() < 1e-6);
    let via_attune_proof = call_private_attune_proof_family(via_incant);
    assert!((via_attune_proof - (x + 1.25)).abs() < 1e-6);
    let via_attune_dispatch = nested_attuned_dispatch(via_incant);
    assert!((via_attune_dispatch - (2.0 * x + 4.25)).abs() < 1e-6);
    assert!((call_nested_neon_variants(via_incant) - via_incant).abs() < 1e-6);

    magemath::expf::try_exp(via_incant).unwrap()
}

// ============================================================================
// Smoke tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;

    #[test]
    fn autoversion_default_tiers() {
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let result = sum_squares(&data);
        assert!((result - 30.0).abs() < 1e-6);
    }

    #[test]
    fn autoversion_explicit_v4_tier() {
        let a = [1.0f32, 2.0, 3.0];
        let b = [4.0f32, 5.0, 6.0];
        let result = dot_product(&a, &b);
        assert!((result - 32.0).abs() < 1e-6);
    }

    #[test]
    fn autoversion_self_receiver() {
        let buf = Buffer {
            data: vec![1.0, 2.0, 3.0, 4.0],
        };
        assert!((buf.total() - 10.0).abs() < 1e-6);
    }

    #[test]
    fn autoversion_allocating_return() {
        let data = [1.0f32, 2.0, 3.0];
        let result = scale_vec(&data, 2.0);
        assert_eq!(result, vec![2.0, 4.0, 6.0]);
    }

    /// Verify v4 variant is callable on x86_64 (if CPU supports it).
    /// The point is that it COMPILES — the cfg guard doesn't eliminate it.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn v4_variant_reachable() {
        if let Some(token) = X64V4Token::summon() {
            let data = [1.0f32, 2.0, 3.0, 4.0];
            let result = sum_squares_v4(token, &data);
            assert!((result - 30.0).abs() < 1e-6);
        }
    }

    /// Verify v3 variant is callable on x86_64.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn v3_variant_reachable() {
        if let Some(token) = X64V3Token::summon() {
            let data = [1.0f32, 2.0, 3.0, 4.0];
            let result = sum_squares_v3(token, &data);
            assert!((result - 30.0).abs() < 1e-6);
        }
    }

    /// Issue #34 repro: explicit non-x86 tier list dispatcher must compile
    /// cleanly on every arch including i686 (where every cfg arm is excluded).
    #[test]
    fn issue_34_explicit_non_x86_tiers_compiles() {
        let data = [1u8, 2, 3, 4];
        let _ = entropy_score(&data);
        let mut buf = [10u8, 20, 30, 200];
        premul_u8_impl(&mut buf);
    }

    #[test]
    fn attuned_value_positions() {
        assert_eq!(scalar_let(1), 4);
        assert_eq!(scalar_arg(1), 2);
        assert_eq!(covered_let(1), 4);
        assert_eq!(covered_arg(1), 4);
        assert_eq!(covered_return(0), 1);
        assert_eq!(covered_return(5), 5);
        assert_eq!(covered_statement_start(1), 6);
    }

    #[test]
    fn scalar_variant_reachable() {
        let data = [1.0f32, 2.0, 3.0, 4.0];
        let result = sum_squares_scalar(ScalarToken, &data);
        assert!((result - 30.0).abs() < 1e-6);
        assert!((no_features_magemath_smoke(0.5) - core::f32::consts::SQRT_2).abs() < 1e-5);
    }
}
