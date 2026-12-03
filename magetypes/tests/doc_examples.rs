//! Compiled tests for every code example in the magetypes documentation.
//!
//! Each module corresponds to a doc page under `docs/site/content/magetypes/`.
//! If you change a doc example, update the corresponding test here.
//! If you add a new doc page with code, add a test module.
//!
//! Run: `cargo test -p magetypes --test doc_examples`

#![allow(dead_code, unused_variables)]

use archmage::ScalarToken;
#[cfg(target_arch = "x86_64")]
use archmage::SimdToken;
use magetypes::simd::backends::{F32x8Backend, F32x8Convert, I32x8Backend};
use magetypes::simd::generic::{f32x8, i32x8};

#[cfg(target_arch = "x86_64")]
use archmage::X64V3Token;

// ============================================================================
// magetypes/_index.md — Introduction
// ============================================================================
mod index_page {
    use super::*;

    fn example<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::from_array_t(token, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let b = f32x8::<T>::splat_t(token, 2.0);
        let c = a * b;
        let sum = c.reduce_add();
        // (1+2+3+4+5+6+7+8) * 2 = 72
        assert!((sum - 72.0).abs() < 0.01);
    }

    #[test]
    fn intro_example_scalar() {
        example(ScalarToken);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn intro_example_x86() {
        if let Some(token) = X64V3Token::summon() {
            example(token);
        }
    }
}

// ============================================================================
// getting-started/installation.md — Verify It Works
// ============================================================================
mod installation {
    use super::*;

    fn verify<T: F32x8Backend>(token: T) {
        let v = f32x8::<T>::splat_t(token, 42.0);
        assert_eq!(v.to_array(), [42.0; 8]);
    }

    #[test]
    fn verify_scalar() {
        verify(ScalarToken);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn verify_x86() {
        if let Some(token) = X64V3Token::summon() {
            verify(token);
        }
    }
}

// ============================================================================
// getting-started/first-types.md — Your First Types
// ============================================================================
mod first_types {
    use super::*;

    // The Pattern: summon → construct → operate → extract
    fn the_pattern<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::from_array_t(token, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let b = f32x8::<T>::splat_t(token, 2.0);
        let c = a * b;
        let result: [f32; 8] = c.to_array();
        assert_eq!(result, [2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0]);
    }

    // Summon once, pass to functions
    fn process_data<T: F32x8Backend>(token: T, input: &[f32; 8]) -> f32 {
        let a = f32x8::<T>::from_array_t(token, *input);
        let b = f32x8::<T>::splat_t(token, 0.5);
        let scaled = a * b;
        scaled.reduce_add()
    }

    // Type properties: Copy
    fn copy_demo<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::splat_t(token, 1.0);
        let b = a; // Copy
        let c = a + b; // Both still valid
        assert_eq!(c.to_array(), [2.0; 8]);
    }

    #[test]
    fn pattern_scalar() {
        the_pattern(ScalarToken);
    }

    #[test]
    fn process_data_scalar() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = process_data(ScalarToken, &data);
        assert!((result - 18.0).abs() < 0.01);
    }

    #[test]
    fn copy_demo_scalar() {
        copy_demo(ScalarToken);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn pattern_x86() {
        if let Some(token) = X64V3Token::summon() {
            the_pattern(token);
        }
    }
}

// ============================================================================
// types/overview.md — Type Overview
// ============================================================================
mod overview {
    use super::*;

    fn basic_usage<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::from_array_t(token, [1.0; 8]);
        let b = f32x8::<T>::splat_t(token, 2.0);
        let c = a + b;
        let d = c * c;
        let result: [f32; 8] = d.to_array();
        assert_eq!(result, [9.0; 8]);
    }

    #[test]
    fn basic_usage_scalar() {
        basic_usage(ScalarToken);
    }
}

// ============================================================================
// operations/construction.md — Construction & Extraction
// ============================================================================
mod construction {
    use super::*;

    // The `3.14159` literal below is copied verbatim from
    // `docs/site/content/magetypes/operations/construction.md`; keep it in sync
    // with the doc rather than swapping in `core::f32::consts::PI`.
    #[allow(clippy::approx_constant)]
    fn constructors<T: F32x8Backend>(token: T) {
        // from_array
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let v = f32x8::<T>::from_array_t(token, data);
        assert_eq!(v.to_array(), data);

        // splat
        let v = f32x8::<T>::splat_t(token, 3.14159);
        assert!((v[0] - 3.14159).abs() < 1e-5);

        // zero
        let v = f32x8::<T>::zero_t(token);
        assert_eq!(v.to_array(), [0.0; 8]);

        // load from array reference
        let v = f32x8::<T>::load_t(token, &data);
        assert_eq!(v.to_array(), data);
    }

    fn extraction<T: F32x8Backend>(token: T) {
        let v = f32x8::<T>::from_array_t(token, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        // to_array
        let arr: [f32; 8] = v.to_array();
        assert_eq!(arr[0], 1.0);

        // store
        let mut buf = [0.0f32; 8];
        v.store(&mut buf);
        assert_eq!(buf[0], 1.0);

        // lane access
        assert_eq!(v[0], 1.0);
        assert_eq!(v[2], 3.0);
    }

    #[test]
    fn constructors_scalar() {
        constructors(ScalarToken);
    }

    #[test]
    fn extraction_scalar() {
        extraction(ScalarToken);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn constructors_x86() {
        if let Some(token) = X64V3Token::summon() {
            constructors(token);
        }
    }
}

// ============================================================================
// operations/operators.md — Arithmetic & Comparisons
// ============================================================================
mod operators {
    use super::*;

    fn arithmetic<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::splat_t(token, 2.0);
        let b = f32x8::<T>::splat_t(token, 3.0);

        let sum = a + b;
        assert_eq!(sum.to_array(), [5.0; 8]);

        let diff = a - b;
        assert_eq!(diff.to_array(), [-1.0; 8]);

        let prod = a * b;
        assert_eq!(prod.to_array(), [6.0; 8]);

        let neg = -a;
        assert_eq!(neg.to_array(), [-2.0; 8]);
    }

    fn fma<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::splat_t(token, 2.0);
        let b = f32x8::<T>::splat_t(token, 3.0);
        let c = f32x8::<T>::splat_t(token, 1.0);

        let result = a.mul_add_relaxed(b, c);
        assert_eq!(result.to_array(), [7.0; 8]);
    }

    fn comparisons<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::from_array_t(token, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let b = f32x8::<T>::splat_t(token, 4.0);

        let mask = a.simd_lt(b);
        let result = f32x8::<T>::blend(mask, f32x8::<T>::splat_t(token, 0.0), a);
        // Where a < 4: 0.0; else: a
        assert_eq!(result[0], 0.0);
        assert_eq!(result[3], 4.0); // 4.0 is NOT < 4.0
    }

    fn min_max<T: F32x8Backend>(token: T) {
        let a = f32x8::<T>::from_array_t(token, [1.0, 5.0, 3.0, 7.0, 2.0, 6.0, 4.0, 8.0]);
        let b = f32x8::<T>::splat_t(token, 4.0);

        let min = a.min(b);
        assert_eq!(min[0], 1.0);
        assert_eq!(min[1], 4.0);

        let max = a.max(b);
        assert_eq!(max[0], 4.0);
        assert_eq!(max[1], 5.0);
    }

    fn dot_product<T: F32x8Backend>(token: T, a: &[f32; 8], b: &[f32; 8]) -> f32 {
        let va = f32x8::<T>::from_array_t(token, *a);
        let vb = f32x8::<T>::from_array_t(token, *b);
        (va * vb).reduce_add()
    }

    #[test]
    fn arithmetic_scalar() {
        arithmetic(ScalarToken);
    }

    #[test]
    fn fma_scalar() {
        fma(ScalarToken);
    }

    #[test]
    fn comparisons_scalar() {
        comparisons(ScalarToken);
    }

    #[test]
    fn min_max_scalar() {
        min_max(ScalarToken);
    }

    #[test]
    fn dot_product_scalar() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let result = dot_product(ScalarToken, &a, &b);
        assert!((result - 120.0).abs() < 0.01);
    }
}

// ============================================================================
// operations/reductions.md — Reductions
// ============================================================================
mod reductions {
    use super::*;

    fn basic_reductions<T: F32x8Backend>(token: T) {
        let v = f32x8::<T>::from_array_t(token, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);

        let sum = v.reduce_add();
        assert!((sum - 36.0).abs() < 0.01);

        let max = v.reduce_max();
        assert_eq!(max, 8.0);

        let min = v.reduce_min();
        assert_eq!(min, 1.0);
    }

    fn find_max<T: F32x8Backend>(token: T, data: &[f32]) -> f32 {
        let (chunks, remainder) = data.as_chunks::<8>();

        let mut max_v = f32x8::<T>::splat_t(token, f32::NEG_INFINITY);
        for chunk in chunks {
            let v = f32x8::<T>::load_t(token, chunk);
            max_v = max_v.max(v);
        }

        let mut result = max_v.reduce_max();
        for &x in remainder {
            if x > result {
                result = x;
            }
        }
        result
    }

    #[test]
    fn basic_reductions_scalar() {
        basic_reductions(ScalarToken);
    }

    #[test]
    fn find_max_scalar() {
        let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        let result = find_max(ScalarToken, &data);
        assert_eq!(result, 100.0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn find_max_x86() {
        if let Some(token) = X64V3Token::summon() {
            let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
            let result = find_max(token, &data);
            assert_eq!(result, 100.0);
        }
    }
}

// ============================================================================
// operations/bitwise.md — Integer & Bitwise
// ============================================================================
mod bitwise {
    use super::*;

    fn integer_arithmetic<T: I32x8Backend>(token: T) {
        let a = i32x8::<T>::splat_t(token, 10);
        let b = i32x8::<T>::splat_t(token, 3);

        let sum = a + b;
        assert_eq!(sum.to_array(), [13; 8]);

        let diff = a - b;
        assert_eq!(diff.to_array(), [7; 8]);
    }

    fn bitwise_ops<T: I32x8Backend>(token: T) {
        let a = i32x8::<T>::splat_t(token, 0xFF);
        let b = i32x8::<T>::splat_t(token, 0x0F);

        let result = a & b;
        assert_eq!(result[0], 0x0F);

        let result = a | b;
        assert_eq!(result[0], 0xFF);

        let result = a ^ b;
        assert_eq!(result[0], 0xF0);

        let result = a.not();
        assert_eq!(result[0], !0xFF);
    }

    #[test]
    fn integer_arithmetic_scalar() {
        integer_arithmetic(ScalarToken);
    }

    #[test]
    fn bitwise_ops_scalar() {
        bitwise_ops(ScalarToken);
    }
}

// ============================================================================
// conversions/float-int.md — Float / Integer
// ============================================================================
mod float_int {
    use super::*;

    fn float_to_int<T: F32x8Convert>(token: T) {
        let floats = f32x8::<T>::from_array_t(token, [1.5, 2.7, -3.2, 4.0, 5.9, 6.1, 7.0, 8.5]);
        let ints = floats.to_i32();
        assert_eq!(ints.to_array(), [1, 2, -3, 4, 5, 6, 7, 8]);
    }

    fn int_to_float<T: F32x8Convert>(token: T) {
        let ints = i32x8::<T>::from_array_t(token, [1, 2, 3, 4, 5, 6, 7, 8]);
        let floats = f32x8::<T>::from_i32_t(token, ints);
        assert_eq!(floats.to_array(), [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    }

    #[test]
    fn float_to_int_scalar() {
        float_to_int(ScalarToken);
    }

    #[test]
    fn int_to_float_scalar() {
        int_to_float(ScalarToken);
    }
}

// ============================================================================
// conversions/bitcast.md — Bitcast
// ============================================================================
mod bitcast {
    use super::*;

    fn float_to_int_bitcast<T: F32x8Convert>(token: T) {
        let floats = f32x8::<T>::splat_t(token, 1.0);
        let bits = floats.bitcast_to_i32();
        // IEEE 754: 1.0f32 = 0x3f800000
        assert_eq!(bits[0], 0x3f800000_i32);
    }

    #[test]
    fn float_to_int_bitcast_scalar() {
        float_to_int_bitcast(ScalarToken);
    }
}

// ============================================================================
// conversions/slice-casting.md — Slice Casting
// ============================================================================
mod slice_casting {
    use super::*;

    #[test]
    fn cast_slice_scalar() {
        let data: Vec<f32> = (0..64).map(|i| i as f32).collect();
        if let Some(vectors) = f32x8::<ScalarToken>::cast_slice_t(ScalarToken, &data) {
            assert_eq!(vectors.len(), 8);
            assert_eq!(
                vectors[0].to_array(),
                [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
            );
        }
    }

    #[test]
    fn bytes_roundtrip_scalar() {
        let v = f32x8::<ScalarToken>::splat_t(ScalarToken, 1.0);
        let bytes: &[u8; 32] = v.as_bytes();
        let restored = f32x8::<ScalarToken>::from_bytes_t(ScalarToken, bytes);
        assert_eq!(restored.to_array(), [1.0; 8]);
    }
}

// ============================================================================
// math/transcendentals.md — Transcendentals
// ============================================================================
mod transcendentals {
    use super::*;

    fn exp_and_log<T: F32x8Convert>(token: T) {
        let v = f32x8::<T>::splat_t(token, 3.0);
        let exp2 = v.exp2_midp();
        assert!((exp2[0] - 8.0).abs() < 0.01);

        let v = f32x8::<T>::splat_t(token, 8.0);
        let log2 = v.log2_midp();
        assert!((log2[0] - 3.0).abs() < 0.01);
    }

    fn sqrt_test<T: F32x8Backend>(token: T) {
        let v = f32x8::<T>::splat_t(token, 9.0);
        let result = v.sqrt();
        assert!((result[0] - 3.0).abs() < 0.01);
    }

    fn softmax<T: F32x8Convert>(token: T, logits: &[f32; 8]) -> [f32; 8] {
        let v = f32x8::<T>::load_t(token, logits);
        let max_val = f32x8::<T>::splat_t(token, v.reduce_max());
        let shifted = v - max_val;
        let exp = shifted.exp_midp();
        let sum = exp.reduce_add();
        let result = exp / f32x8::<T>::splat_t(token, sum);
        result.to_array()
    }

    #[test]
    fn exp_and_log_scalar() {
        exp_and_log(ScalarToken);
    }

    #[test]
    fn sqrt_scalar() {
        sqrt_test(ScalarToken);
    }

    #[test]
    fn softmax_scalar() {
        let logits = [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0];
        let probs = softmax(ScalarToken, &logits);
        for &p in &probs {
            assert!(p > 0.0);
        }
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 0.02);
    }
}

// ============================================================================
// math/precision.md — Precision Levels
// ============================================================================
mod precision {
    use super::*;

    fn precision_tiers<T: F32x8Convert>(token: T) {
        let v = f32x8::<T>::splat_t(token, 2.0);

        let fast = v.exp2_lowp();
        let balanced = v.exp2_midp();

        // Both should be approximately 4.0
        assert!((fast[0] - 4.0).abs() < 0.1);
        assert!((balanced[0] - 4.0).abs() < 0.01);
    }

    #[test]
    fn precision_tiers_scalar() {
        precision_tiers(ScalarToken);
    }
}

// ============================================================================
// math/approximations.md — Approximations
// ============================================================================
mod approximations {
    use super::*;

    fn rcp_and_rsqrt<T: F32x8Backend>(token: T) {
        let v = f32x8::<T>::splat_t(token, 4.0);

        let rcp = v.rcp_approx();
        assert!((rcp[0] - 0.25).abs() < 0.01);

        let rsqrt = v.rsqrt_approx();
        assert!((rsqrt[0] - 0.5).abs() < 0.01);

        let precise_rcp = v.recip();
        assert!((precise_rcp[0] - 0.25).abs() < 0.001);
    }

    fn newton_raphson_rsqrt<T: F32x8Backend>(token: T) {
        let v = f32x8::<T>::splat_t(token, 4.0);
        let approx = v.rsqrt_approx();
        let half = f32x8::<T>::splat_t(token, 0.5);
        let three_halves = f32x8::<T>::splat_t(token, 1.5);
        let refined = approx * (three_halves - half * v * approx * approx);
        assert!((refined[0] - 0.5).abs() < 0.001);
    }

    #[test]
    fn rcp_and_rsqrt_scalar() {
        rcp_and_rsqrt(ScalarToken);
    }

    #[test]
    fn newton_raphson_scalar() {
        newton_raphson_rsqrt(ScalarToken);
    }
}

// ============================================================================
// memory/load-store.md — Load & Store
// ============================================================================
mod load_store {
    use super::*;

    fn load_and_store<T: F32x8Backend>(token: T) {
        let arr = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];

        // from_array
        let v = f32x8::<T>::from_array_t(token, arr);
        assert_eq!(v.to_array(), arr);

        // store
        let v = f32x8::<T>::splat_t(token, 42.0);
        let mut buf = [0.0f32; 8];
        v.store(&mut buf);
        assert_eq!(buf, [42.0; 8]);
    }

    #[test]
    fn load_and_store_scalar() {
        load_and_store(ScalarToken);
    }
}

// ============================================================================
// memory/chunked.md — Chunked Processing
// ============================================================================
mod chunked {
    use super::*;

    fn process_large<T: F32x8Backend>(token: T, data: &mut [f32]) {
        let (chunks, remainder) = data.split_at_mut(data.len() - data.len() % 8);

        for chunk in chunks.as_chunks_mut::<8>().0 {
            let chunk_arr: &mut [f32; 8] = chunk;
            let v = f32x8::<T>::from_array_t(token, *chunk_arr);
            let result = v * v;
            result.store(chunk_arr);
        }

        for x in remainder {
            *x = *x * *x;
        }
    }

    fn sum_array<T: F32x8Backend>(token: T, data: &[f32]) -> f32 {
        let (chunks, remainder) = data.as_chunks::<8>();

        let mut acc = f32x8::<T>::zero_t(token);
        for chunk in chunks {
            let chunk_arr: &[f32; 8] = chunk;
            let v = f32x8::<T>::from_array_t(token, *chunk_arr);
            acc += v;
        }

        let mut total = acc.reduce_add();
        for &x in remainder {
            total += x;
        }
        total
    }

    #[test]
    fn process_large_scalar() {
        let mut data = vec![2.0_f32; 16];
        process_large(ScalarToken, &mut data);
        assert_eq!(data, vec![4.0_f32; 16]);
    }

    #[test]
    fn sum_array_scalar() {
        let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
        let result = sum_array(ScalarToken, &data);
        assert!((result - 5050.0).abs() < 0.01);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn sum_array_x86() {
        if let Some(token) = X64V3Token::summon() {
            let data: Vec<f32> = (1..=100).map(|i| i as f32).collect();
            let result = sum_array(token, &data);
            assert!((result - 5050.0).abs() < 0.01);
        }
    }
}

// ============================================================================
// cross-platform/polyfills.md — Polyfills
// ============================================================================
mod polyfills {
    use super::*;

    fn polyfill_demo<T: F32x8Backend>(token: T) {
        // f32x8 works with any backend — native or polyfilled
        let a = f32x8::<T>::splat_t(token, 1.0);
        let b = f32x8::<T>::splat_t(token, 2.0);
        let c = a + b;
        let sum = c.reduce_add();
        assert!((sum - 24.0).abs() < 0.01);
    }

    #[test]
    fn polyfill_scalar() {
        polyfill_demo(ScalarToken);
    }

    // implementation_name() is only available on platform-native types,
    // not on ScalarToken. Test with concrete platform types.
    #[cfg(target_arch = "x86_64")]
    #[test]
    fn impl_name_x86() {
        assert_eq!(f32x8::<X64V3Token>::implementation_name(), "x86::v3::f32x8");
    }
}

// ============================================================================
// dispatch/types-and-dispatch.md — Types and Dispatch
// ============================================================================
mod dispatch {
    use super::*;
    // --- Section 1: The Generic Pattern ---
    // Doc shows: #[inline(always)] generic fn + concrete #[arcane] wrappers + incant!
    // We test the generic function and manual dispatch here (macros need "macros" feature,
    // tested separately in tests/incant_macro.rs and tests/magetypes_macro.rs).

    // 1. Generic function — #[inline(always)], no #[arcane]
    #[inline(always)]
    fn sum_impl<T: F32x8Backend>(token: T, data: &[f32; 8]) -> f32 {
        f32x8::<T>::from_array_t(token, *data).reduce_add()
    }

    // Manual dispatch (equivalent to what incant! generates)
    fn sum_dispatch(data: &[f32; 8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if let Some(token) = X64V3Token::summon() {
            return sum_impl(token, data);
        }

        sum_impl(ScalarToken, data)
    }

    #[test]
    fn generic_pattern_dispatch() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = sum_dispatch(&data);
        assert!((result - 36.0).abs() < 0.01);
    }

    #[test]
    fn generic_function_with_scalar() {
        let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = sum_impl(ScalarToken, &data);
        assert!((result - 36.0).abs() < 0.01);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn generic_function_with_x64v3() {
        if let Some(token) = X64V3Token::summon() {
            let data = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
            let result = sum_impl(token, &data);
            assert!((result - 36.0).abs() < 0.01);
        }
    }

    // --- Section 2: When Algorithms Differ Per Platform ---
    // Doc shows separate implementations per architecture.

    #[cfg(target_arch = "x86_64")]
    fn dot_product_v3(token: X64V3Token, a: &[f32; 8], b: &[f32; 8]) -> f32 {
        let va = f32x8::<X64V3Token>::from_array_t(token, *a);
        let vb = f32x8::<X64V3Token>::from_array_t(token, *b);
        (va * vb).reduce_add()
    }

    fn dot_product_scalar(_token: ScalarToken, a: &[f32; 8], b: &[f32; 8]) -> f32 {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }

    fn dot_product_dispatch(a: &[f32; 8], b: &[f32; 8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if let Some(token) = X64V3Token::summon() {
            return dot_product_v3(token, a, b);
        }

        dot_product_scalar(ScalarToken, a, b)
    }

    #[test]
    fn per_platform_dispatch() {
        let a = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        let result = dot_product_dispatch(&a, &b);
        // 1*8 + 2*7 + 3*6 + 4*5 + 5*4 + 6*3 + 7*2 + 8*1 = 120
        assert!((result - 120.0).abs() < 0.01);
    }

    #[test]
    fn scalar_dot_product_takes_token() {
        // Verify scalar functions take ScalarToken (not bare fn)
        let a = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let b = [5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let result = dot_product_scalar(ScalarToken, &a, &b);
        assert!((result - 5.0).abs() < 0.01);
    }

    // --- Polyfill story ---
    // f32x8::<ScalarToken> uses polyfills (two f32x4 ops). Same generic fn, no changes.

    #[test]
    fn polyfill_via_generic() {
        // ScalarToken uses polyfill backend — same sum_impl function
        let data = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0];
        let result = sum_impl(ScalarToken, &data);
        assert!((result - 360.0).abs() < 0.01);
    }
}

// ============================================================================
// operations/operators.md — Vector normalization example
// ============================================================================
mod normalization {
    use super::*;

    fn normalize<T: F32x8Backend>(token: T, v: &mut [f32; 8]) {
        let vec = f32x8::<T>::from_array_t(token, *v);
        let len_sq = (vec * vec).reduce_add();
        let len = len_sq.sqrt();

        if len > 0.0 {
            let inv_len = f32x8::<T>::splat_t(token, 1.0 / len);
            let normalized = vec * inv_len;
            *v = normalized.to_array();
        }
    }

    #[test]
    fn normalize_scalar() {
        let mut v = [3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        normalize(ScalarToken, &mut v);
        assert!((v[0] - 0.6).abs() < 1e-5);
        assert!((v[1] - 0.8).abs() < 1e-5);
    }
}

// ============================================================================
// math/transcendentals.md — Gaussian example
// ============================================================================
mod gaussian {
    use super::*;

    fn gaussian<T: F32x8Convert>(token: T, x: &[f32; 8], sigma: f32) -> [f32; 8] {
        let v = f32x8::<T>::from_array_t(token, *x);
        let sigma_v = f32x8::<T>::splat_t(token, sigma);
        let two = f32x8::<T>::splat_t(token, 2.0);

        let x_sq = v * v;
        let two_sigma_sq = two * sigma_v * sigma_v;
        let exponent = -(x_sq / two_sigma_sq);
        let result = exponent.exp_midp();
        result.to_array()
    }

    #[test]
    fn gaussian_scalar() {
        let x = [0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0];
        let result = gaussian(ScalarToken, &x, 1.0);
        // At x=0, gaussian(0, sigma=1) = exp(0) = 1.0
        assert!((result[0] - 1.0).abs() < 0.01);
        // At x=1, gaussian(1, sigma=1) = exp(-0.5) ≈ 0.606
        assert!((result[1] - 0.606).abs() < 0.02);
    }
}

// magetypes/isa-quirks.md — concrete values in the tables. These assertions
// record current behavior, including divergences; changes require updating the page.
#[path = "common/fma_expected.rs"]
mod fma_expected;
mod isa_quirks {
    use crate::fma_expected::FmaExpected;
    use archmage::ScalarToken;
    #[cfg(any(
        target_arch = "x86_64",
        target_arch = "aarch64",
        target_arch = "wasm32"
    ))]
    use archmage::SimdToken;
    use magetypes::simd::generic::*;

    macro_rules! check_float {
        ($token:expr, $ty:ident, $lanes:expr, $min_fast_kind:expr) => {{
            let token = $token;
            let a = $ty::from_array_t(
                token,
                core::array::from_fn(|i| [f32::NAN, 1.0, 0.0, -0.0][i % 4]),
            );
            let b = $ty::from_array_t(
                token,
                core::array::from_fn(|i| [1.0, f32::NAN, -0.0, 0.0][i % 4]),
            );
            // Tier 1: min/max match f32::min / f32::max uniformly across all backends and widths.
            for values in [a.min(b).to_array(), a.max(b).to_array()] {
                for i in (0..$lanes).step_by(4) {
                    assert_eq!(values[i], 1.0);
                    assert_eq!(values[i + 1], 1.0);
                }
            }
            // Tier 2: minimum/maximum follow IEEE 754-2019 (NaN-propagating, -0.0 < +0.0).
            let mn = a.minimum(b).to_array();
            let mx = a.maximum(b).to_array();
            for i in (0..$lanes).step_by(4) {
                assert!(mn[i].is_nan());
                assert!(mn[i + 1].is_nan());
                assert_eq!(mn[i + 2].to_bits(), (-0.0f32).to_bits());
                assert_eq!(mn[i + 3].to_bits(), (-0.0f32).to_bits());
                assert!(mx[i].is_nan());
                assert!(mx[i + 1].is_nan());
                assert_eq!(mx[i + 2].to_bits(), 0);
                assert_eq!(mx[i + 3].to_bits(), 0);
            }
            // Tier 3: min_fast/max_fast reflect the target's single instruction.
            for values in [a.min_fast(b).to_array(), a.max_fast(b).to_array()] {
                for i in (0..$lanes).step_by(4) {
                    match $min_fast_kind {
                        0 => {
                            assert_eq!(values[i], 1.0);
                            assert!(values[i + 1].is_nan());
                        }
                        1 => {
                            assert!(values[i] == 1.0 || values[i].is_nan());
                            assert!(values[i + 1] == 1.0 || values[i + 1].is_nan());
                        }
                        2 => {
                            assert_eq!(values[i], 1.0);
                            assert_eq!(values[i + 1], 1.0);
                        }
                        _ => unreachable!(),
                    }
                }
            }
            for (i, mask) in a.simd_ne(b).to_array().iter().enumerate() {
                let want = if i % 4 < 2 { u32::MAX } else { 0 };
                assert_eq!(mask.to_bits(), want);
            }
            let neg = (-a).to_array();
            assert_eq!(neg[2].to_bits(), (-0.0f32).to_bits());
            assert_eq!(neg[3].to_bits(), 0);
            let rounding = $ty::from_array_t(
                token,
                core::array::from_fn(|i| [2.5, 3.5, -2.5, -3.5][i % 4]),
            )
            .round()
            .to_array();
            assert_eq!(&rounding[..4], &[2.0, 4.0, -2.0, -4.0]);
            // Exact product is 1 - 2^-46. A separate f32 multiply rounds to 1.
            let x = $ty::splat_t(token, 1.0 + f32::EPSILON);
            let y = $ty::splat_t(token, 1.0 - f32::EPSILON);
            let z = $ty::splat_t(token, -1.0);
            let expected = (1.0 + f32::EPSILON).mul_add_expected(1.0 - f32::EPSILON, -1.0, token);
            assert_eq!(x.mul_add_relaxed(y, z).to_array(), [expected; $lanes]);
            // One rounding keeps the exact -2^-46 on every backend. Built from
            // bits: Miri perturbs powi by design.
            assert_eq!(
                x.mul_add_portable(y, z).to_array(),
                [-f32::from_bits((127 - 46) << 23); $lanes]
            );
        }};
    }

    #[test]
    fn scalar_tables() {
        check_float!(ScalarToken, f32x4, 4, 0);
        check_float!(ScalarToken, f32x8, 8, 0);
        #[cfg(feature = "w512")]
        check_float!(ScalarToken, f32x16, 16, 0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn x86_tables() {
        if let Some(t) = archmage::X64V3Token::summon() {
            check_float!(t, f32x4, 4, 0);
            check_float!(t, f32x8, 8, 0);
            #[cfg(feature = "w512")]
            check_float!(t, f32x16, 16, 0);
        }
        #[cfg(feature = "avx512")]
        {
            if let Some(t) = archmage::X64V4Token::summon() {
                check_float!(t, f32x16, 16, 0);
            }
            if let Some(t) = archmage::X64V4xToken::summon() {
                check_float!(t, f32x16, 16, 0);
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn neon_tables() {
        let t = archmage::NeonToken::summon().expect("NEON test runner");
        check_float!(t, f32x4, 4, 2);
        check_float!(t, f32x8, 8, 2);
        #[cfg(feature = "w512")]
        check_float!(t, f32x16, 16, 2);
    }

    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    #[test]
    fn wasm_tables() {
        let t = archmage::Wasm128Token::summon().expect("SIMD128 test runner");
        let fast_kind = if cfg!(target_feature = "relaxed-simd") {
            1
        } else {
            0
        };
        check_float!(t, f32x4, 4, fast_kind);
        check_float!(t, f32x8, 8, fast_kind);
        #[cfg(feature = "w512")]
        check_float!(t, f32x16, 16, fast_kind);
    }
}

// Complete call chains copied from the corresponding documentation snippets.

mod complete_gain {
    #![forbid(unsafe_code)]
    use archmage::prelude::*;

    #[magetypes(define(f32x8), v3, neon, wasm128, scalar)]
    fn gain_impl(token: Token, plane: &mut [f32], gain: f32) {
        let factor = f32x8::splat_t(token, gain);
        let (chunks, tail) = f32x8::partition_slice_mut_t(token, plane);
        for chunk in chunks {
            (f32x8::load_t(token, chunk) * factor).store(chunk);
        }
        for value in tail {
            *value *= gain;
        }
    }

    pub fn apply_gain(plane: &mut [f32], gain: f32) {
        incant!(gain_impl(plane, gain), [v3, neon, wasm128, scalar])
    }

    #[test]
    fn empty_chunks_and_tail() {
        for len in 0..34 {
            let mut input: Vec<f32> = (0..len).map(|x| x as f32 - 9.0).collect();
            let expected: Vec<f32> = input.iter().map(|x| x * 2.0).collect();
            apply_gain(&mut input, 2.0);
            assert_eq!(input, expected);
        }
    }
}

mod generic_gain {
    use archmage::prelude::*;
    use magetypes::simd::{backends::F32x8Backend, generic::f32x8};

    #[inline(always)]
    fn gain_kernel<T: F32x8Backend>(token: T, plane: &mut [f32], gain: f32) {
        let factor = f32x8::<T>::splat_t(token, gain);
        let (chunks, tail) = f32x8::<T>::partition_slice_mut_t(token, plane);
        for chunk in chunks {
            (f32x8::<T>::load_t(token, chunk) * factor).store(chunk);
        }
        for value in tail {
            *value *= gain;
        }
    }

    #[magetypes(v3, neon, wasm128, scalar)]
    fn gain_entry(token: Token, plane: &mut [f32], gain: f32) {
        gain_kernel(token, plane, gain);
    }

    pub fn gain(plane: &mut [f32], factor: f32) {
        incant!(gain_entry(plane, factor), [v3, neon, wasm128, scalar])
    }

    #[test]
    fn empty_chunks_and_tail() {
        for len in 0..34 {
            let mut input: Vec<f32> = (0..len).map(|x| x as f32 - 9.0).collect();
            let expected: Vec<f32> = input.iter().map(|x| x * 2.0).collect();
            gain(&mut input, 2.0);
            assert_eq!(input, expected);
        }
    }
}

mod complete_square {
    use archmage::prelude::*;

    #[magetypes(define(f32x8), v3, neon, wasm128, scalar)]
    fn square_impl(token: Token, plane: &mut [f32]) {
        let (chunks, tail) = f32x8::partition_slice_mut_t(token, plane);
        for chunk in chunks {
            let v = f32x8::load_t(token, chunk);
            (v * v).store(chunk);
        }
        for value in tail {
            *value *= *value;
        }
    }

    pub fn square(plane: &mut [f32]) {
        incant!(square_impl(plane), [v3, neon, wasm128, scalar])
    }

    #[test]
    fn empty_chunks_and_tail() {
        for len in 0..34 {
            let mut input: Vec<f32> = (0..len).map(|x| x as f32 - 9.0).collect();
            let expected: Vec<f32> = input.iter().map(|x| x * x).collect();
            square(&mut input);
            assert_eq!(input, expected);
        }
    }
}

mod complete_lookup {
    #![forbid(unsafe_code)]
    use archmage::prelude::*;

    #[magetypes(define(f32x8), v3, neon, wasm128, scalar)]
    fn lookup_impl(token: Token, table: &[f32], indices: &[usize; 8], gain: f32) -> [f32; 8] {
        let values = core::array::from_fn(|lane| table[indices[lane]]);
        let v = f32x8::from_array_t(token, values);
        (v * f32x8::splat_t(token, gain)).to_array()
    }

    pub fn lookup(table: &[f32], indices: &[usize; 8], gain: f32) -> [f32; 8] {
        incant!(
            lookup_impl(table, indices, gain),
            [v3, neon, wasm128, scalar]
        )
    }

    #[test]
    fn repeated_and_boundary_indices() {
        let table = [0.0, 10.0, 20.0, 30.0];
        assert_eq!(
            lookup(&table, &[3, 0, 3, 1, 2, 0, 2, 1], 2.0),
            [60.0, 0.0, 60.0, 20.0, 40.0, 0.0, 40.0, 20.0]
        );
    }
    #[test]
    #[should_panic]
    fn invalid_index_panics() {
        lookup(&[1.0], &[0, 0, 0, 0, 0, 0, 0, 1], 1.0);
    }
}

mod safe_rite_test {
    #![forbid(unsafe_code)]
    use archmage::prelude::*;

    #[rite(v3)]
    fn double(value: f32) -> f32 {
        value * 2.0
    }

    #[arcane]
    fn test_entry(token: X64V3Token, value: f32) -> f32 {
        double(value)
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn test_double() {
        if let Some(token) = X64V3Token::summon() {
            assert_eq!(test_entry(token, 3.0), 6.0);
        }
    }
}

#[cfg(feature = "w512")]
mod linear_srgb_gamma_chain {
    #![forbid(unsafe_code)]
    use archmage::prelude::*;

    fn gamma_to_linear_scalar(encoded: f32, gamma: f32) -> f32 {
        if encoded <= 0.0 {
            0.0
        } else if encoded >= 1.0 {
            1.0
        } else {
            encoded.powf(gamma)
        }
    }

    #[archmage::magetypes(define(f32x16), v4(cfg(avx512)), v3, neon, wasm128, scalar)]
    fn gamma_to_linear_slice_tier(token: Token, values: &mut [f32], gamma: f32) {
        let (chunks, remainder) = values.as_chunks_mut::<16>();
        for chunk in chunks {
            let v = f32x16::from_array_t(token, *chunk);
            let clamped = v
                .max(f32x16::zero_t(token))
                .min(f32x16::splat_t(token, 1.0));
            *chunk = clamped.pow_midp(gamma).to_array();
        }
        for v in remainder {
            *v = gamma_to_linear_scalar(*v, gamma);
        }
    }

    pub fn gamma_to_linear_slice(values: &mut [f32], gamma: f32) {
        incant!(
            gamma_to_linear_slice_tier(values, gamma),
            [v4, v3, neon, wasm128, scalar]
        )
    }

    #[test]
    fn complete_chunks_and_tail_match_the_curve_budget() {
        for len in 0..34 {
            let mut values: Vec<f32> = (0..len).map(|x| x as f32 / 33.0).collect();
            let expected: Vec<f32> = values.iter().map(|x| x.powf(2.2)).collect();
            gamma_to_linear_slice(&mut values, 2.2);
            for (actual, expected) in values.iter().zip(expected) {
                assert!(
                    (actual - expected).abs() <= 0.00005,
                    "{actual} vs {expected}"
                );
            }
        }
    }
}

mod zenblend_complete_chain {
    #![forbid(unsafe_code)]
    use archmage::prelude::*;
    use magetypes::simd::{backends::F32x4Backend, generic::f32x4};

    #[inline]
    fn blend_kernel<T: F32x4Backend>(token: T, fg: &mut [f32], bg: &[f32]) {
        let (fg_chunks, _) = f32x4::<T>::partition_slice_mut_t(token, fg);
        let (bg_chunks, _) = f32x4::<T>::partition_slice_t(token, bg);

        for (fg_chunk, bg_chunk) in fg_chunks.iter_mut().zip(bg_chunks.iter()) {
            let fg_pixel = f32x4::load_t(token, fg_chunk);
            let bg_pixel = f32x4::load_t(token, bg_chunk);
            let inv_alpha = f32x4::splat_t(token, 1.0 - fg_chunk[3]);
            let result = fg_pixel + bg_pixel * inv_alpha;
            result.store(fg_chunk);
        }
    }

    #[magetypes(v3, neon, wasm128, scalar)]
    fn blend_entry(token: Token, fg: &mut [f32], bg: &[f32]) {
        blend_kernel(token, fg, bg);
    }

    pub fn blend_row(fg: &mut [f32], bg: &[f32]) {
        incant!(blend_entry(fg, bg), [v3, neon, wasm128, scalar])
    }

    #[test]
    fn partial_rows_and_complete_pixels() {
        for len in 0..22 {
            let mut fg = vec![0.25; len];
            let bg = vec![0.5; 16];
            let mut expected = fg.clone();
            for px in expected.as_chunks_mut::<4>().0.iter_mut().take(4) {
                let inverse = 1.0 - px[3];
                for x in px {
                    *x += 0.5 * inverse;
                }
            }
            blend_row(&mut fg, &bg);
            assert_eq!(fg, expected);
        }
    }
}

mod zenwebp_complete_chain {
    #![forbid(unsafe_code)]
    use archmage::prelude::*;

    #[inline(always)]
    fn add_green_portable<T: magetypes::simd::backends::U8x16Backend>(
        _token: T,
        image_data: &mut [u8],
    ) {
        // Process 4 pixels (16 bytes) at a time for autovectorization
        let (chunks, remainder) = image_data.as_chunks_mut::<16>();
        for chunk in chunks {
            let g0 = chunk[1];
            let g1 = chunk[5];
            let g2 = chunk[9];
            let g3 = chunk[13];
            chunk[0] = chunk[0].wrapping_add(g0);
            chunk[2] = chunk[2].wrapping_add(g0);
            chunk[4] = chunk[4].wrapping_add(g1);
            chunk[6] = chunk[6].wrapping_add(g1);
            chunk[8] = chunk[8].wrapping_add(g2);
            chunk[10] = chunk[10].wrapping_add(g2);
            chunk[12] = chunk[12].wrapping_add(g3);
            chunk[14] = chunk[14].wrapping_add(g3);
        }
        for pixel in remainder.as_chunks_mut::<4>().0 {
            pixel[0] = pixel[0].wrapping_add(pixel[1]);
            pixel[2] = pixel[2].wrapping_add(pixel[1]);
        }
    }

    #[magetypes(v3, neon, wasm128, scalar)]
    fn add_green_entry(token: Token, rgba: &mut [u8]) {
        add_green_portable(token, rgba);
    }

    pub fn add_green(rgba: &mut [u8]) {
        incant!(add_green_entry(rgba), [v3, neon, wasm128, scalar])
    }

    #[test]
    fn chunks_tails_and_wrapping() {
        for len in 0..36 {
            let mut input: Vec<u8> = (0..len).map(|i| (i * 71 + 200) as u8).collect();
            let mut expected = input.clone();
            for px in expected.as_chunks_mut::<4>().0 {
                px[0] = px[0].wrapping_add(px[1]);
                px[2] = px[2].wrapping_add(px[1]);
            }
            add_green(&mut input);
            assert_eq!(input, expected);
        }
    }
}

// ============================================================================
// attunement/helpers.md — Vector helpers with define(...) in signatures
// ============================================================================
mod attune_define_signatures {
    use archmage::prelude::*;

    #[attune(_*, define(f32x8))]
    fn affine_vec(token: Token, v: f32x8, scale: f32, bias: f32) -> f32x8 {
        v * f32x8::splat_t(token, scale) + f32x8::splat_t(token, bias)
    }

    #[attune(_*, define(f32x8))]
    fn clamp_nonneg(v: f32x8) -> f32x8 {
        let zero = f32x8::zero_t(Token::from_context());
        v.max(zero)
    }

    #[attune(dispatch, define(f32x8))]
    fn apply_affine_clamped(values: &mut [f32], scale: f32, bias: f32) {
        let token = Token::from_context();
        let (chunks, tail) = f32x8::partition_slice_mut_t(token, values);
        for chunk in chunks {
            let v = f32x8::load_t(token, chunk);
            let out = attuned!(clamp_nonneg(attuned!(affine_vec(token, v, scale, bias))));
            out.store(chunk);
        }
        for x in tail {
            *x = (*x * scale + bias).max(0.0);
        }
    }

    #[test]
    fn vector_helpers_with_define_in_signature() {
        let mut buf = [-2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0, -3.0, 1.5, 5.0];
        apply_affine_clamped(&mut buf, 2.0, 1.0);
        assert_eq!(
            buf,
            [0.0, 0.0, 1.0, 2.0, 3.0, 5.0, 7.0, 9.0, 0.0, 4.0, 11.0]
        );
    }
}
