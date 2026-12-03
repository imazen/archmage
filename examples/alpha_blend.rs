//! Alpha blending with raw intrinsics and `#[attune]`
//!
//! Demonstrates premultiply, unpremultiply, and Porter-Duff "over" compositing
//! using raw AVX2 intrinsics inside `#[attune(wrap, import_intrinsics)]` entry
//! points calling direct `#[attune(v3, import_intrinsics)]` pixel helpers. No
//! magetypes dependency.
//!
//! Run: `cargo run --example alpha_blend --release`
//!
//! For a version using magetypes' ergonomic f32x8 API, see:
//! <https://github.com/imazen/archmage/blob/main/magetypes/examples/alpha_blend.rs>

#![forbid(unsafe_code)]

#[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
fn main() {
    println!("This example requires x86_64 with AVX2");
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
fn main() {
    x86_impl::run();
}

#[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
mod x86_impl {
    use archmage::prelude::*;

    /// Premultiply alpha for 2 RGBA pixels packed as [R0,G0,B0,A0, R1,G1,B1,A1].
    ///
    /// Direct V3 helper — inlines into any V3 `#[attune(wrap)]` loop with zero
    /// boundary overhead.
    #[attune(v3, import_intrinsics)]
    fn premultiply_2px_v3(pixels: &[f32; 8]) -> [f32; 8] {
        let v = _mm256_loadu_ps(pixels);

        // Broadcast alpha: [A0,A0,A0,A0, A1,A1,A1,A1]
        let alpha = _mm256_permutevar8x32_ps(v, _mm256_set_epi32(7, 7, 7, 7, 3, 3, 3, 3));

        // Multiply all channels by alpha
        let premul = _mm256_mul_ps(v, alpha);

        // Restore original alpha (don't multiply alpha by itself)
        // Mask: blend alpha lanes from original, RGB from premultiplied
        let mask = _mm256_set_epi32(-1, 0, 0, 0, -1, 0, 0, 0); // 1 = keep original
        let result = _mm256_blendv_ps(premul, v, _mm256_castsi256_ps(mask));

        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(&mut out, result);
        out
    }

    /// Unpremultiply alpha for 2 RGBA pixels.
    ///
    /// Direct V3 helper — converts premultiplied back to straight:
    /// R = R' / A, G = G' / A, B = B' / A
    #[attune(v3, import_intrinsics)]
    fn unpremultiply_2px_v3(pixels: &[f32; 8]) -> [f32; 8] {
        let v = _mm256_loadu_ps(pixels);

        // Broadcast alpha
        let alpha = _mm256_permutevar8x32_ps(v, _mm256_set_epi32(7, 7, 7, 7, 3, 3, 3, 3));

        // Avoid division by zero: if alpha == 0, use 1.0
        let epsilon = _mm256_set1_ps(1e-10);
        let safe_alpha = _mm256_max_ps(alpha, epsilon);

        // Divide RGB by alpha
        let divided = _mm256_div_ps(v, safe_alpha);

        // Restore original alpha
        let mask = _mm256_set_epi32(-1, 0, 0, 0, -1, 0, 0, 0);
        let result = _mm256_blendv_ps(divided, v, _mm256_castsi256_ps(mask));

        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(&mut out, result);
        out
    }

    /// Porter-Duff "over" compositing for 2 pixel pairs.
    ///
    /// Direct V3 helper: out = src + dst * (1 - src_alpha)
    #[attune(v3, import_intrinsics)]
    fn composite_over_2px_v3(src: &[f32; 8], dst: &[f32; 8]) -> [f32; 8] {
        let s = _mm256_loadu_ps(src);
        let d = _mm256_loadu_ps(dst);

        // Broadcast src alpha
        let src_alpha = _mm256_permutevar8x32_ps(s, _mm256_set_epi32(7, 7, 7, 7, 3, 3, 3, 3));

        // (1 - src_alpha) * dst + src
        let one = _mm256_set1_ps(1.0);
        let inv_alpha = _mm256_sub_ps(one, src_alpha);
        let result = _mm256_fmadd_ps(inv_alpha, d, s);

        let mut out = [0.0f32; 8];
        _mm256_storeu_ps(&mut out, result);
        out
    }

    /// Enter the V3 target-feature region once around the whole row/batch loop
    /// rather than crossing a proof-wrapper boundary per 2-pixel chunk.
    #[attune(wrap)]
    fn premultiply_batch(_token: X64V3Token, pairs: &mut [[f32; 8]]) {
        for chunk in pairs {
            *chunk = premultiply_2px_v3(chunk);
        }
    }

    #[attune(wrap)]
    fn unpremultiply_batch(_token: X64V3Token, pairs: &mut [[f32; 8]]) {
        for chunk in pairs {
            *chunk = unpremultiply_2px_v3(chunk);
        }
    }

    #[attune(wrap)]
    fn composite_over_batch(_token: X64V3Token, src: &[[f32; 8]], dst: &mut [[f32; 8]]) {
        for (s, d) in src.iter().zip(dst.iter_mut()) {
            *d = composite_over_2px_v3(s, d);
        }
    }

    /// Single-boundary demo helper calling all three direct V3 helpers.
    #[attune(wrap)]
    fn run_demo(
        _token: X64V3Token,
        pixels: &[f32; 8],
        src: &[f32; 8],
        dst: &[f32; 8],
    ) -> ([f32; 8], [f32; 8], [f32; 8]) {
        let premul = premultiply_2px_v3(pixels);
        let restored = unpremultiply_2px_v3(&premul);
        let over = composite_over_2px_v3(src, dst);
        (premul, restored, over)
    }

    pub fn run() {
        let Some(token) = X64V3Token::summon() else {
            println!("AVX2+FMA not available");
            return;
        };

        // Two RGBA pixels: semi-transparent red and green
        let pixels = [1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 0.0, 0.8];
        // Composite: semi-transparent blue over white
        let src = [0.0, 0.0, 0.5, 0.5, 0.0, 0.0, 0.5, 0.5]; // premultiplied blue @ 50%
        let dst = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]; // opaque white

        let (premul, restored, over) = run_demo(token, &pixels, &src, &dst);
        println!("Input:         {pixels:?}");
        println!("Premultiplied: {premul:?}");
        // Expected: [0.5, 0.0, 0.0, 0.5, 0.0, 0.8, 0.0, 0.8]
        println!("Restored:      {restored:?}");
        println!("Over:          {over:?}");
        // Expected: [0.5, 0.5, 1.0, 1.0, 0.5, 0.5, 1.0, 1.0]
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn test_premultiply() {
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            let mut batch = [[1.0, 0.5, 0.0, 0.5, 0.0, 1.0, 0.0, 0.8]];
            premultiply_batch(token, &mut batch);
            assert_eq!(batch[0], [0.5, 0.25, 0.0, 0.5, 0.0, 0.8, 0.0, 0.8]);
        }

        #[test]
        fn test_roundtrip() {
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            let pixels = [0.8, 0.4, 0.2, 0.6, 0.1, 0.9, 0.5, 1.0];
            let mut batch = [pixels];
            premultiply_batch(token, &mut batch);
            unpremultiply_batch(token, &mut batch);
            for (a, b) in pixels.iter().zip(batch[0].iter()) {
                assert!((a - b).abs() < 1e-5, "{a} != {b}");
            }
        }

        #[test]
        fn test_composite_over() {
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            // Opaque source overwrites destination
            let src = [[1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]];
            let mut dst = [[0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0]];
            composite_over_batch(token, &src, &mut dst);
            assert_eq!(dst[0], [1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
        }
    }
}
