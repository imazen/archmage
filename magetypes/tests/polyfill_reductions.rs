//! Pinned behavior tests for polyfilled float reductions.
//!
//! Polyfilled wide float sums preserve 0.9.x per-chunk evaluation order so
//! opposite-sign extreme pairs across sub-vectors do not introduce new overflow
//! (`[MAX, -MAX, ..., MAX, -MAX] -> +inf + -inf = NaN`) or cancellation drift.
//! Polyfilled float extrema prefer numbers over quiet NaNs and preserve IEEE
//! signed-zero selection (`-0.0` for min, `+0.0` for max) on NEON and WASM.

/// V3 `f32x16`/`f64x8::reduce_add` reduce each 256-bit half horizontally before
/// adding the two partial sums, preserving 0.9.x overflow and cancellation behavior.
#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "w512"))]
#[test]
fn v3_w512_reduce_add_preserves_chunk_sum() {
    use archmage::SimdToken;
    use magetypes::simd::generic::{f32x16, f64x8};

    if let Some(token) = archmage::X64V3Token::summon() {
        let mut overflow = [0.0f32; 16];
        overflow[0] = f32::MAX;
        overflow[1] = -f32::MAX;
        overflow[8] = f32::MAX;
        overflow[9] = -f32::MAX;
        assert_eq!(
            f32x16::from_array_t(token, overflow).reduce_add().to_bits(),
            0.0f32.to_bits()
        );

        let mut cancel = [0.0f32; 16];
        cancel[0] = 1e20;
        cancel[1] = 1.0;
        cancel[8] = -1e20;
        assert_eq!(
            f32x16::from_array_t(token, cancel).reduce_add().to_bits(),
            0.0f32.to_bits()
        );

        let overflow64 = [f64::MAX, -f64::MAX, 0.0, 0.0, f64::MAX, -f64::MAX, 0.0, 0.0];
        assert_eq!(
            f64x8::from_array_t(token, overflow64)
                .reduce_add()
                .to_bits(),
            0.0f64.to_bits()
        );

        let cancel64 = [1e100, 1.0, 0.0, 0.0, -1e100, 0.0, 0.0, 0.0];
        assert_eq!(
            f64x8::from_array_t(token, cancel64).reduce_add().to_bits(),
            0.0f64.to_bits()
        );
    }
}

/// NEON W512 `f32x16`/`f64x8::reduce_add` reduce each 128-bit chunk horizontally
/// before adding partial sums, preserving 0.9.x overflow and cancellation behavior.
#[cfg(all(target_arch = "aarch64", feature = "w512"))]
#[test]
fn neon_w512_reduce_add_preserves_chunk_sum() {
    use archmage::SimdToken;
    use magetypes::simd::generic::{f32x16, f64x8};

    let token = archmage::NeonToken::summon().expect("AArch64 NEON");
    let mut overflow = [0.0f32; 16];
    overflow[0] = f32::MAX;
    overflow[1] = -f32::MAX;
    overflow[8] = f32::MAX;
    overflow[9] = -f32::MAX;
    assert_eq!(
        f32x16::from_array_t(token, overflow).reduce_add().to_bits(),
        0.0f32.to_bits()
    );

    let mut cancel = [0.0f32; 16];
    cancel[0] = 1e20;
    cancel[1] = 1.0;
    cancel[8] = -1e20;
    assert_eq!(
        f32x16::from_array_t(token, cancel).reduce_add().to_bits(),
        0.0f32.to_bits()
    );

    let overflow64 = [f64::MAX, -f64::MAX, 0.0, 0.0, f64::MAX, -f64::MAX, 0.0, 0.0];
    assert_eq!(
        f64x8::from_array_t(token, overflow64)
            .reduce_add()
            .to_bits(),
        0.0f64.to_bits()
    );
}

/// NEON `f32x8::reduce_min`/`max` folds halves with number-preferring `min`/`max`
/// before `vminnmvq_f32`/`vmaxnmvq_f32`, matching NEON `f32x4::reduce_min`/`max`.
#[cfg(target_arch = "aarch64")]
#[test]
fn neon_f32x8_reduce_extrema_number_preferring() {
    use archmage::SimdToken;
    use magetypes::simd::generic::f32x8;

    let token = archmage::NeonToken::summon().expect("AArch64 NEON");
    let v = f32x8::from_array_t(token, [f32::NAN, 8.0, 3.0, 4.0, 1.0, f32::NAN, 5.0, 6.0]);
    assert_eq!(v.reduce_min().to_bits(), 1.0f32.to_bits());
    assert_eq!(v.reduce_max().to_bits(), 8.0f32.to_bits());

    let zeros = f32x8::from_array_t(token, [-0.0, 0.0, -0.0, 0.0, 0.0, -0.0, 0.0, -0.0]);
    assert_eq!(zeros.reduce_min().to_bits(), (-0.0_f32).to_bits());
    assert_eq!(zeros.reduce_max().to_bits(), 0.0_f32.to_bits());
}

/// WASM `f64x4` and W512 `f32x16`/`f64x8` `reduce_add` preserve 0.9.x scalar
/// accumulation order, avoiding cross-chunk overflow and cancellation drift.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[test]
fn wasm_wide_reduce_add_preserves_scalar_order() {
    use archmage::SimdToken;
    use magetypes::simd::generic::f64x4;

    let token = archmage::Wasm128Token::summon().expect("WASM SIMD128");
    assert_eq!(
        f64x4::from_array_t(token, [1e100, 1.0, -1e100, 0.0])
            .reduce_add()
            .to_bits(),
        0.0f64.to_bits()
    );
    assert_eq!(
        f64x4::from_array_t(token, [1e100, 0.0, -1e100, 1.0])
            .reduce_add()
            .to_bits(),
        1.0f64.to_bits()
    );
    assert_eq!(
        f64x4::from_array_t(token, [f64::MAX, -f64::MAX, f64::MAX, -f64::MAX])
            .reduce_add()
            .to_bits(),
        0.0f64.to_bits()
    );

    #[cfg(feature = "w512")]
    {
        use magetypes::simd::generic::{f32x16, f64x8};
        let mut overflow = [0.0f32; 16];
        overflow[0] = f32::MAX;
        overflow[1] = -f32::MAX;
        overflow[8] = f32::MAX;
        overflow[9] = -f32::MAX;
        assert_eq!(
            f32x16::from_array_t(token, overflow).reduce_add().to_bits(),
            0.0f32.to_bits()
        );

        let mut cancel = [0.0f32; 16];
        cancel[0] = 1e20;
        cancel[1] = 1.0;
        cancel[8] = -1e20;
        assert_eq!(
            f32x16::from_array_t(token, cancel).reduce_add().to_bits(),
            0.0f32.to_bits()
        );

        let overflow64 = [f64::MAX, -f64::MAX, 0.0, 0.0, f64::MAX, -f64::MAX, 0.0, 0.0];
        assert_eq!(
            f64x8::from_array_t(token, overflow64)
                .reduce_add()
                .to_bits(),
            0.0f64.to_bits()
        );
    }
}

/// WASM polyfilled float extrema prefer numbers over quiet NaNs and preserve
/// IEEE signed-zero selection (`min == -0.0`, `max == +0.0`) in both lane orders.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[test]
fn wasm_wide_reduce_extrema_signed_zero_and_nan() {
    use archmage::SimdToken;
    use magetypes::simd::generic::{f32x8, f64x4};

    let token = archmage::Wasm128Token::summon().expect("WASM SIMD128");

    for lanes in [[0.0, 0.0, -0.0, -0.0], [-0.0, -0.0, 0.0, 0.0]] {
        let v = f64x4::from_array_t(token, lanes);
        assert_eq!(v.reduce_min().to_bits(), (-0.0_f64).to_bits());
        assert_eq!(v.reduce_max().to_bits(), 0.0_f64.to_bits());
    }

    for lanes in [
        [0.0_f32, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0],
        [-0.0_f32, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
    ] {
        let v = f32x8::from_array_t(token, lanes);
        assert_eq!(v.reduce_min().to_bits(), (-0.0_f32).to_bits());
        assert_eq!(v.reduce_max().to_bits(), 0.0_f32.to_bits());
    }

    let v8_nan = f32x8::from_array_t(token, [f32::NAN, 8.0, 3.0, 4.0, 1.0, f32::NAN, 5.0, 6.0]);
    assert_eq!(v8_nan.reduce_min().to_bits(), 1.0_f32.to_bits());
    assert_eq!(v8_nan.reduce_max().to_bits(), 8.0_f32.to_bits());

    #[cfg(feature = "w512")]
    {
        use magetypes::simd::generic::{f32x16, f64x8};

        for lanes in [
            [0.0, 0.0, 0.0, 0.0, -0.0, -0.0, -0.0, -0.0],
            [-0.0, -0.0, -0.0, -0.0, 0.0, 0.0, 0.0, 0.0],
        ] {
            let v = f64x8::from_array_t(token, lanes);
            assert_eq!(v.reduce_min().to_bits(), (-0.0_f64).to_bits());
            assert_eq!(v.reduce_max().to_bits(), 0.0_f64.to_bits());
        }

        let mut pos_neg = [0.0_f32; 16];
        let mut neg_pos = [-0.0_f32; 16];
        for i in 8..16 {
            pos_neg[i] = -0.0;
            neg_pos[i] = 0.0;
        }
        for lanes in [pos_neg, neg_pos] {
            let v = f32x16::from_array_t(token, lanes);
            assert_eq!(v.reduce_min().to_bits(), (-0.0_f32).to_bits());
            assert_eq!(v.reduce_max().to_bits(), 0.0_f32.to_bits());
        }
    }
}

#[cfg(feature = "w512")]
macro_rules! check_wide_lanes {
    ($token:expr) => {{
        use magetypes::simd::generic::{f32x16, i16x32, u8x64};

        let token = $token;
        let bytes = core::array::from_fn(|i| {
            if [0, 15, 16, 31, 32, 47, 48, 63].contains(&i) {
                255
            } else {
                i as u8
            }
        });
        let a = u8x64::from_array_t(token, bytes);
        let zero = u8x64::zero_t(token);
        assert_eq!(a.bitmask(), 0x8001_8001_8001_8001);
        assert_eq!(a.simd_gt(zero).bitmask(), u64::MAX);
        assert_eq!(a.reduce_add_u32(), bytes.into_iter().map(u32::from).sum());
        assert_eq!(
            a.sum_abs_diff(u8x64::splat_t(token, 128)),
            bytes.into_iter().map(|x| u32::from(x.abs_diff(128))).sum()
        );

        let low = core::array::from_fn(|i| i as i16 * 15 - 120);
        let high = core::array::from_fn(|i| 300 - i as i16 * 17);
        let expected = core::array::from_fn(|i| {
            let lane = if i < 32 { low[i] } else { high[i - 32] };
            lane.clamp(0, 255) as u8
        });
        assert_eq!(
            i16x32::from_array_t(token, low)
                .narrow_saturating_u8(i16x32::from_array_t(token, high))
                .to_array(),
            expected
        );

        let x = [
            -0.0_f32,
            0.0,
            f32::from_bits(0x7f80_0042),
            f32::NEG_INFINITY,
            f32::INFINITY,
            i32::MIN as f32,
            2_147_483_648.0,
            f32::from_bits(1),
            -1.5,
            1.5,
            -2.5,
            2.5,
            f32::MIN,
            f32::MAX,
            12.75,
            -12.75,
        ];
        let v = f32x16::from_array_t(token, x);
        assert_eq!(
            v.bitcast_to_i32().to_array(),
            x.map(|lane| lane.to_bits().cast_signed())
        );
        assert_eq!(v.to_i32_saturating().to_array(), x.map(|lane| lane as i32));
        let minimum = v.minimum(f32x16::splat_t(token, 0.0)).to_array();
        assert_eq!(minimum[0].to_bits(), (-0.0_f32).to_bits());
        assert_eq!(minimum[1].to_bits(), 0);
        assert!(minimum[2].is_nan());
        assert_eq!(minimum[3], f32::NEG_INFINITY);
        assert_eq!(minimum[4].to_bits(), 0);
    }};
}

#[cfg(feature = "w512")]
#[test]
fn wide_scalar_backends_follow_lane_contracts() {
    check_wide_lanes!(archmage::ScalarToken);
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2", feature = "w512"))]
#[test]
fn wide_x86_backends_follow_lane_contracts() {
    use archmage::SimdToken;

    if let Some(token) = archmage::X64V3Token::summon() {
        check_wide_lanes!(token);
    }
    #[cfg(feature = "avx512")]
    {
        if let Some(token) = archmage::X64V4Token::summon() {
            check_wide_lanes!(token);
        }
        if let Some(token) = archmage::X64V4xToken::summon() {
            check_wide_lanes!(token);
        }
    }
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
#[test]
fn v3_vnni_delegated_byte_reductions_match_integer_arithmetic() {
    use archmage::SimdToken;
    use magetypes::simd::generic::u8x32;

    let Some(token) = archmage::X64V3VnniToken::summon() else {
        return;
    };
    let bytes = core::array::from_fn(|i| if i % 3 == 0 { 255 } else { i as u8 });
    let vector = u8x32::from_array_t(token, bytes);
    let mask = bytes
        .iter()
        .enumerate()
        .filter(|(_, lane)| **lane >= 128)
        .map(|(i, _)| 1_u32 << i)
        .sum();
    assert_eq!(vector.bitmask(), mask);
    assert_eq!(
        vector.reduce_add_u32(),
        bytes.into_iter().map(u32::from).sum()
    );
    assert_eq!(
        vector.sum_abs_diff(u8x32::splat_t(token, 128)),
        bytes.into_iter().map(|x| u32::from(x.abs_diff(128))).sum()
    );
}
