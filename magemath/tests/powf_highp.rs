//! Canonical HIGHP values come from an independent exact-rational graph oracle.
#![forbid(unsafe_code)]
use magemath::{
    Execution, SimdMath, Validation,
    powf::{Powf, PowfErrorKind, PowfOptions},
};
mod fixtures {
    include!("common/highp_vectors.rs");
}

const FULL: u128 = PowfOptions::new().full_domain().highp().bits();
const CALLER_FULL: u128 = PowfOptions::new().full_domain().highp().caller().bits();

fn equal(actual: f32, expected: u32) {
    if expected & 0x7fffffff > 0x7f800000 {
        assert!(actual.is_nan());
    } else {
        assert_eq!(actual.to_bits(), expected);
    }
}

fn verify<const CFG: u128, const N: usize>() {
    for &[x, n, y] in fixtures::CASES {
        let result = Powf::<CFG>::array::<N>([f32::from_bits(x); N], f32::from_bits(n)).unwrap();
        for v in result {
            equal(v, y);
        }
    }
}

#[test]
fn canonical_scalar_and_all_array_widths() {
    verify::<FULL, 1>();
    verify::<CALLER_FULL, 1>();
    verify::<FULL, 4>();
    verify::<CALLER_FULL, 4>();
    verify::<FULL, 8>();
    verify::<CALLER_FULL, 8>();
    #[cfg(feature = "w512")]
    {
        verify::<FULL, 16>();
        verify::<CALLER_FULL, 16>();
    }
}

#[test]
fn canonical_checked_masks_and_const_assumptions() {
    const G: u128 = PowfOptions::new()
        .gamma()
        .reject_subnormals()
        .highp()
        .bits();
    const A: u128 = PowfOptions::new().gamma().highp().unchecked().bits();
    assert_eq!(
        Powf::<G>::array::<4>([0., 1., 4., 16.], 0.).unwrap(),
        [1.; 4]
    );
    let err = Powf::<G>::array::<4>([0., -0., f32::from_bits(1), f32::NAN], 2.4).unwrap_err();
    assert_eq!(err.kind, PowfErrorKind::InvalidBase);
    assert_eq!(err.lane_mask, 14);
    assert_eq!(
        Powf::<G>::array::<4>([1.; 4], f32::from_bits(1))
            .unwrap_err()
            .lane_mask,
        15
    );
    for n in [0., 0.5, 2.4, 4.] {
        let xs = [0., 1. / 65536., 1., 65536.];
        assert_eq!(
            Powf::<G>::array::<4>(xs, n).unwrap().map(f32::to_bits),
            Powf::<A>::array::<4>(xs, n).unwrap().map(f32::to_bits)
        );
    }
    assert!(
        PowfOptions::new()
            .gamma()
            .highp()
            .runtime()
            .array([2.; 4], 2.4)
            .is_ok()
    );
}

// Different table indices must occupy the same pack. Broadcast-only fixtures
// cannot catch lane ordering, gather or packing mistakes.
#[archmage::magetypes(v3, neon, wasm128, scalar)]
fn vector4(token: Token, x: [f32; 4], n: f32) -> [f32; 4] {
    magetypes::simd::generic::f32x4::from_array_t(token, x)
        .powf::<CALLER_FULL>(n)
        .to_array()
}

fn mixed<const N: usize>() {
    let mut cases = fixtures::CASES.to_vec();
    cases.sort_by_key(|r| r[1]);
    for chunk in cases.chunks(N) {
        let x = core::array::from_fn(|i| f32::from_bits(chunk[i % chunk.len()][0]));
        for (i, &[_, n, expected]) in chunk.iter().enumerate() {
            equal(
                Powf::<FULL>::array::<N>(x, f32::from_bits(n)).unwrap()[i],
                expected,
            );
        }
    }
}

#[test]
fn canonical_mixed_lanes() {
    mixed::<4>();
    mixed::<8>();
    #[cfg(feature = "w512")]
    mixed::<16>();
    let mut cases = fixtures::CASES.to_vec();
    cases.sort_by_key(|r| r[1]);
    for chunk in cases.chunks(4) {
        let x = core::array::from_fn(|i| f32::from_bits(chunk[i % chunk.len()][0]));
        for (i, &[_, n, expected]) in chunk.iter().enumerate() {
            let n = f32::from_bits(n);
            equal(vector4_scalar(archmage::ScalarToken, x, n)[i], expected);
            #[cfg(target_arch = "x86_64")]
            if let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
                equal(vector4_v3(t, x, n)[i], expected);
            }
            #[cfg(target_arch = "aarch64")]
            equal(
                vector4_neon(
                    <archmage::NeonToken as archmage::SimdToken>::summon().unwrap(),
                    x,
                    n,
                )[i],
                expected,
            );
            #[cfg(target_arch = "wasm32")]
            if let Some(t) = <archmage::Wasm128Token as archmage::SimdToken>::summon() {
                equal(vector4_wasm128(t, x, n)[i], expected);
            }
        }
    }
}

fn gamma_mixed<const N: usize>() {
    const G: u128 = PowfOptions::new()
        .gamma()
        .reject_subnormals()
        .highp()
        .bits();
    const A: u128 = PowfOptions::new().gamma().highp().unchecked().bits();
    let mut cases: Vec<_> = fixtures::CASES
        .iter()
        .copied()
        .filter(|r| {
            let x = f32::from_bits(r[0]);
            let n = f32::from_bits(r[1]);
            (r[0] == 0 || (1. / 65536. ..=65536.).contains(&x))
                && (0. ..=4.).contains(&n)
                && (n == 0. || n.is_normal())
        })
        .collect();
    assert!(cases.len() >= 128);
    cases.sort_by_key(|r| r[1]);
    for chunk in cases.chunks(N) {
        let x = core::array::from_fn(|i| f32::from_bits(chunk[i % chunk.len()][0]));
        for (i, &[_, n, expected]) in chunk.iter().enumerate() {
            equal(
                Powf::<G>::array::<N>(x, f32::from_bits(n)).unwrap()[i],
                expected,
            );
            equal(
                Powf::<A>::array::<N>(x, f32::from_bits(n)).unwrap()[i],
                expected,
            );
        }
    }
}

#[test]
fn canonical_gamma_mixed_lanes() {
    gamma_mixed::<1>();
    gamma_mixed::<4>();
    gamma_mixed::<8>();
    #[cfg(feature = "w512")]
    gamma_mixed::<16>();
}

#[test]
fn every_canonical_highp_encoding_reaches_the_same_graph() {
    const fn opts_for(domain: u32, caller: bool, unchecked: bool) -> PowfOptions {
        let b = match domain {
            0 => PowfOptions::new().highp(),
            1 => PowfOptions::new().admit_zero().highp(),
            2 => PowfOptions::new().gamma().highp(),
            _ => PowfOptions::new().full_domain().highp(),
        };
        b.execution(if caller {
            Execution::Caller
        } else {
            Execution::Upgrade
        })
        .validation(if unchecked {
            Validation::AssumeValid
        } else {
            Validation::Checked
        })
    }

    fn verify_one<const CFG: u128>(opts: PowfOptions) {
        let expected = Powf::<CFG>::array::<4>([2., 4., 8., 16.], 0.5).unwrap();
        let runtime = opts.runtime().array([2., 4., 8., 16.], 0.5).unwrap();
        assert_eq!(expected.map(f32::to_bits), runtime.map(f32::to_bits));
        for (x, value) in [2f32, 4., 8., 16.].into_iter().zip(expected) {
            let row = fixtures::CASES
                .iter()
                .find(|r| r[0] == x.to_bits() && r[1] == 0.5f32.to_bits());
            if x == 4. {
                assert_eq!(value.to_bits(), 2f32.to_bits());
            }
            if x == 16. {
                assert_eq!(value.to_bits(), 4f32.to_bits());
            }
            if let Some(r) = row {
                equal(value, r[2]);
            }
        }
    }

    macro_rules! check {
        ($(($d:literal, $c:literal, $u:literal)),+ $(,)?) => {$(
            {
                const O: PowfOptions = opts_for($d, $c, $u);
                verify_one::<{ O.bits() }>(O);
            }
        )+};
    }

    check!(
        (0, false, false),
        (1, false, false),
        (2, false, false),
        (3, false, false),
        (0, true, false),
        (1, true, false),
        (2, true, false),
        (3, true, false),
        (0, false, true),
        (1, false, true),
        (2, false, true),
        (3, false, true),
        (0, true, true),
        (1, true, true),
        (2, true, true),
        (3, true, true),
    );
}

#[test]
fn token_scalar_and_slice_tails_match_packed_and_oracle() {
    const BOUNDED_CONST: u128 = PowfOptions::new()
        .base_range(4.0, (1u64 << 51) as f32)
        .const_exponent(2.4)
        .highp()
        .bit_exact()
        .assume_in_bounds()
        .caller()
        .bits();

    fn verify_token<
        T: archmage::IntoConcreteToken
            + magetypes::simd::backends::F32x4Convert
            + magetypes::simd::backends::F32x8Convert
            + Copy,
    >(
        token: T,
    ) {
        use magetypes::simd::generic::{f32x4, f32x8};

        // 1. Full domain (including subnormals, overflow, underflow, ±0, negative, ±Inf, NaN):
        //    scalar_with_token must be bit-identical to the oracle and packed vectors.
        for &[xb, nb, expected] in fixtures::CASES {
            let x = f32::from_bits(xb);
            let n = f32::from_bits(nb);
            let scalar = Powf::<CALLER_FULL>::scalar_with_token(token, x, n).unwrap();
            equal(scalar, expected);
            let packed4 = Powf::<CALLER_FULL>::simd(f32x4::splat_t(token, x), n)
                .unwrap()
                .to_array();
            let packed8 = Powf::<CALLER_FULL>::simd(f32x8::splat_t(token, x), n)
                .unwrap()
                .to_array();
            if !scalar.is_nan() {
                assert_eq!(scalar.to_bits(), packed4[0].to_bits());
                assert_eq!(scalar.to_bits(), packed8[0].to_bits());
            } else {
                assert!(packed4[0].is_nan() && packed8[0].is_nan());
            }
        }

        // 2. Slice lengths 0..=17 exercise packed chunks plus every remainder tail length (1..7),
        //    mixing normal, subnormal, overflow, underflow, zero, negative, Inf, and NaN inputs.
        let mut cases = fixtures::CASES.to_vec();
        cases.sort_by_key(|r| r[1]);
        let mut start = 0;
        while start < cases.len() {
            let nb = cases[start][1];
            let mut end = start + 1;
            while end < cases.len() && cases[end][1] == nb {
                end += 1;
            }
            let group = &cases[start..end];
            let n = f32::from_bits(nb);
            let max_len = group.len().min(17);
            for len in 0..=max_len {
                let src: Vec<f32> = group[..len].iter().map(|r| f32::from_bits(r[0])).collect();
                let mut dst = vec![f32::NAN; len];
                Powf::<CALLER_FULL>::slice_with_token(token, &src, &mut dst, n).unwrap();
                for (i, &actual) in dst.iter().enumerate() {
                    equal(actual, group[i][2]);
                }
            }
            start = end;
        }

        // 3. Bounded const-exponent Highp (Issue #243): scalar_const_with_token,
        //    simd_const, and slice_const_with_token (chunks + remainder tails)
        //    must be bit-identical to ScalarToken.
        let bounded_inputs: [f32; 17] = [
            4.0,
            4.000_000_5,
            5.5,
            8.0,
            15.999_999,
            16.0,
            23.75,
            64.125,
            255.0,
            1024.5,
            65_536.0,
            1.0e6,
            1.0e9,
            1.0e12,
            1.0e14,
            ((1u64 << 50) as f32) * 1.5,
            (1u64 << 51) as f32,
        ];
        let oracle: Vec<f32> = bounded_inputs
            .iter()
            .map(|&x| {
                Powf::<BOUNDED_CONST>::scalar_const_with_token(archmage::ScalarToken, x).unwrap()
            })
            .collect();
        for (&x, &ref_y) in bounded_inputs.iter().zip(&oracle) {
            let y = Powf::<BOUNDED_CONST>::scalar_const_with_token(token, x).unwrap();
            assert_eq!(
                y.to_bits(),
                ref_y.to_bits(),
                "scalar_const_with_token at {x}"
            );
        }
        let packed8 = Powf::<BOUNDED_CONST>::simd_const(f32x8::from_array_t(
            token,
            core::array::from_fn::<f32, 8, _>(|i| bounded_inputs[i]),
        ))
        .unwrap()
        .to_array();
        for i in 0..8 {
            assert_eq!(packed8[i].to_bits(), oracle[i].to_bits());
        }
        for len in 0..=bounded_inputs.len() {
            let mut dst = vec![f32::NAN; len];
            Powf::<BOUNDED_CONST>::slice_const_with_token(token, &bounded_inputs[..len], &mut dst)
                .unwrap();
            for i in 0..len {
                assert_eq!(
                    dst[i].to_bits(),
                    oracle[i].to_bits(),
                    "slice_const_with_token len={len} idx={i} x={}",
                    bounded_inputs[i]
                );
            }
        }
    }

    verify_token(archmage::ScalarToken);
    #[cfg(target_arch = "x86_64")]
    if let Some(t) = <archmage::X64V3Token as archmage::SimdToken>::summon() {
        verify_token(t);
        #[archmage::attune(wrap)]
        fn verify_in_v3(token: archmage::X64V3Token) {
            verify_token(token);
        }
        verify_in_v3(t);
    }
    #[cfg(all(target_arch = "x86_64", feature = "avx512"))]
    if let Some(t) = <archmage::X64V4Token as archmage::SimdToken>::summon() {
        verify_token(t);
    }
    #[cfg(target_arch = "aarch64")]
    if let Some(t) = <archmage::NeonToken as archmage::SimdToken>::summon() {
        verify_token(t);
    }
    #[cfg(target_arch = "wasm32")]
    if let Some(t) = <archmage::Wasm128Token as archmage::SimdToken>::summon() {
        verify_token(t);
    }
}
