# magetypes [![CI](https://img.shields.io/github/actions/workflow/status/imazen/archmage/ci.yml?branch=main&style=flat-square&label=CI)](https://github.com/imazen/archmage/actions/workflows/ci.yml) [![crates.io](https://img.shields.io/crates/v/magetypes?style=flat-square)](https://crates.io/crates/magetypes) [![lib.rs](https://img.shields.io/crates/v/magetypes?style=flat-square&label=lib.rs&color=blue)](https://lib.rs/crates/magetypes) [![docs.rs](https://img.shields.io/docsrs/magetypes?style=flat-square)](https://docs.rs/magetypes) [![MSRV](https://img.shields.io/badge/MSRV-1.89-blue?style=flat-square)](https://github.com/imazen/archmage/blob/main/MSRV.md) [![license](https://img.shields.io/crates/l/magetypes?style=flat-square)](#license)

[Guide](https://imazen.github.io/archmage/) · [Intrinsics browser](https://imazen.github.io/archmage/intrinsics/) · [Changelog](https://github.com/imazen/archmage/blob/main/CHANGELOG.md) · [Archmage API](https://docs.rs/archmage/latest/archmage/) · [Magetypes API](https://docs.rs/magetypes/latest/magetypes/) · [Magemath API](https://docs.rs/magemath/latest/magemath/)

magetypes provides SIMD vector types with ordinary Rust operators: `f32x8`,
`i32x4`, `u8x16` and the rest of the 128-, 256- and 512-bit float and integer
vectors.

You write a kernel once, and it compiles for AVX2, AVX-512, NEON, WASM SIMD128
and scalar. Each vector carries an [archmage](https://crates.io/crates/archmage)
token proving its CPU features, so using it takes no `unsafe` in your code.

## Quick start

Use matching versions of `magetypes` and `archmage` so their tokens come from the same `archmage` package (beta prereleases need exact `=` pins):

```toml
[dependencies]
magetypes = "=0.9.34-beta.1"
archmage  = "=0.9.34-beta.1"   # the macros and tokens
```

Multiply a buffer by a factor, using AVX2, NEON or WASM SIMD where available:

```rust
#![forbid(unsafe_code)]
use archmage::prelude::*;

#[attune(_*_t, define(f32x8))]
fn scale_plane_impl(token: Token, plane: &mut [f32], factor: f32) {
    // `define(f32x8)` specializes `f32x8` as `f32x8<X64V3Token>` in `_v3_t`,
    // `f32x8<NeonToken>` in `_neon_t`, and so on (in both body and helper signatures).
    let factor_v = f32x8::splat_t(token, factor);
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, plane);
    for chunk in chunks {
        (f32x8::load_t(token, chunk) * factor_v).store(chunk);
    }
    for v in tail { *v *= factor; }
}

pub fn scale_plane(plane: &mut [f32], factor: f32) {
    attuned!(scale_plane_impl(plane, factor))
}

let mut plane = [2.0; 11];
scale_plane(&mut plane, 0.5);
assert_eq!(plane, [1.0; 11]);
```

- `#[attune(_*_t, define(f32x8))]` compiles `scale_plane_impl` once per
  default portable tier (`scale_plane_impl_v3_t`, `_neon_t`, `_wasm128_t`,
  `_scalar_t`). List several vector types as `define(f32x8, u8x16, i16x8)`.
  For a single-function entry point without a separate wrapper, use
  `#[attune(dispatch, define(f32x8))]` with `let token = Token::from_context();`.
- `attuned!(scale_plane_impl(plane, factor))` calls `summon()` for each tier,
  best first, and falls back to scalar. Dispatch once around your loop, as
  here, not inside it. On WASM, `Wasm128Token::summon()` reflects
  `-Ctarget-feature=+simd128` at compile time; engines without SIMD128 need a
  separate scalar build.
- Constructors ending in `_t` take the token as their first argument.

Don't write per-tier wrappers around a `#[attune(_*_t)]` kernel: the macro
already generates them. Configurable domain-checked
`powf`/`expf`/`logf`/`cbrtf` with matching scalar tail helpers live in
[Magemath](https://github.com/imazen/archmage/tree/main/magemath); unified
macros (`#[attune]`, `attuned!`, `reattune!`) are documented in the
[unified macro guide](https://github.com/imazen/archmage/blob/main/docs/ATTUNE.md).

The kernel is adapted from `zenfilters`;
[Reusable generic kernels](https://imazen.github.io/archmage/magetypes/examples/generic-kernels/)
links the production source. Upgrading from older constructor names (`splat`,
`load`, …)? See the
[token constructor migration guide](https://github.com/imazen/archmage/blob/main/docs/TOKEN-CONSTRUCTOR-MIGRATION.md).

### Imports

| You want | Import |
|---|---|
| The macros and tokens (`#[attune]`, `attuned!`, `X64V3Token`, …) | `use archmage::prelude::*;` |
| Vectors inside a `#[attune(..., define(f32x8))]` body or `_*` / `_*_t` helper signature | Nothing extra: `define(f32x8)` supplies them |
| Vectors for a token you name, as in [`f32x8::<X64V3Token>`](https://docs.rs/magetypes/latest/magetypes/simd/generic/struct.f32x8.html) | `use magetypes::prelude::*;` |
| Platform-specific concrete alias (e.g. `f32x8<X64V3Token>` on x86-64; does not accept `X64V4Token`) | `use magetypes::simd::f32x8;` (prefer `define(f32x8)` or `generic::f32x8<T>` in portable code) |

The vector types live under `magetypes::simd`; there are none at the crate root.

### Loads and stores are unaligned

`load_t` and `store` take array references such as `&[f32; 8]` and do unaligned
transfers. Any slice works: `partition_slice_mut_t` splits it into `[f32; 8]`
chunks and a tail. You need no aligned allocator and no padding.

### Scalar tails

Plain Rust arithmetic (`+ - * / -`, `.abs()`) works in `#![no_std]` and matches
`magetypes` portable vector semantics. Reach for `magetypes::scalar` where
`core` 1.89 omits an operation (`minimum_f32` / `maximum_f32`, `#![no_std]`
`round_f32` ties-to-even / `floor_f32` / `ceil_f32` / `sqrt_f32`,
`mul_add_fused_f32`) or whenever the vector loop uses token-matched fast
primitives (`min_fast_f32`, `max_fast_f32`, `clamp_f32`, `mul_add_relaxed_f32`,
`to_i32_fast`, `to_i32`) — plain `f32::min`/`max`, `as i32`, or `a * b + c` do
not match those fast vector methods across NaNs, overflows, or fused rounding.
Vector `clamp` is `max_fast` then `min_fast`: a quiet `NaN` lane becomes `lo` on
x86, NEON, strict WASM, and `ScalarToken` (signalling `NaN` and WASM
`relaxed-simd` `NaN` lanes are unspecified per backend) and it never panics, so
its tail is `scalar::clamp_f32`, not `f32::clamp`:

```rust
use archmage::prelude::*;
use magetypes::scalar;

#[attune(_*_t, define(f32x8))]
fn clamp_scale(token: Token, data: &mut [f32], scale: f32, bias: f32) {
    let s = f32x8::splat_t(token, scale);
    let b = f32x8::splat_t(token, bias);
    let lo = f32x8::zero_t(token);
    let hi = f32x8::splat_t(token, 255.0);
    let (chunks, tail) = f32x8::partition_slice_mut_t(token, data);
    for c in chunks {
        f32x8::load_t(token, c)
            .mul_add_relaxed(s, b)
            .max_fast(lo)
            .min_fast(hi)
            .store(c);
    }
    for x in tail {
        let v = scalar::mul_add_relaxed_f32(token, *x, scale, bias);
        *x = scalar::min_fast_f32(token, scalar::max_fast_f32(token, v, 0.0), 255.0);
    }
}

let mut buf = [0.0f32, 100.0, 300.0, -5.0, 1.0, 2.0, 3.0, 4.0, 200.0];
attuned!(clamp_scale(&mut buf, 2.0, 1.0));
assert_eq!(buf[0], 1.0);
assert_eq!(buf[8], 255.0);
```

For pure lane-wise kernels where executing one padded vector costs less code size than duplicating the tail loop in scalar code, use [`load_padded_t`](https://docs.rs/magetypes/latest/magetypes/simd/generic/struct.f32x8.html#method.load_padded_t) and [`store_prefix`](https://docs.rs/magetypes/latest/magetypes/simd/generic/struct.f32x8.html#method.store_prefix) with a benign `pad` value instead. Keep explicit scalar tails (`core` + `magetypes::scalar` or `magemath`) for expensive transcendentals (where extra padded lanes cost more runtime than scalar), reductions whose identity isn't convenient, or domain-checked operations where dummy lanes could distort outputs or trigger traps:

```rust
use archmage::prelude::*;

#[attune(_*_t, define(f32x8))]
fn affine_padded(token: Token, src: &[f32], dst: &mut [f32], scale: f32, bias: f32) {
    assert_eq!(src.len(), dst.len());
    let s = f32x8::splat_t(token, scale);
    let b = f32x8::splat_t(token, bias);
    let (src_chunks, src_tail) = f32x8::partition_slice_t(token, src);
    let (dst_chunks, dst_tail) = f32x8::partition_slice_mut_t(token, dst);
    for (sc, dc) in src_chunks.iter().zip(dst_chunks) {
        f32x8::load_t(token, sc).mul_add_relaxed(s, b).store(dc);
    }
    if !src_tail.is_empty() {
        f32x8::load_padded_t(token, src_tail, 0.0)
            .mul_add_relaxed(s, b)
            .store_prefix(dst_tail);
    }
}

let src = [1.0f32, 2.0, 3.0];
let mut dst = [0.0f32; 3];
attuned!(affine_padded(&src, &mut dst, 2.0, 1.0));
assert_eq!(dst, [3.0, 5.0, 7.0]);
```

## What's included

- 30 vector types: `f32`, `f64`, and signed and unsigned 8- to 64-bit integers,
  at 128, 256 and 512 bits (`f32x4` through `u64x8`).
- Arithmetic and bitwise operators (`/` on float vectors only), comparisons and
  `blend`, `min`, `max`, `abs`, rounding, `sqrt`, `mul_add_fused`/`mul_add_relaxed`,
  and reductions such as `reduce_add`.
- Reciprocals and transcendentals (`exp2`, `exp`, `ln`, `log2`, `log10`, `pow`,
  `cbrt`) in documented precision tiers.
- Conversions between float and integer lanes, widening and narrowing, f16, and
  pixel helpers such as `to_u8` and the RGBA stores.
- Interleave, deinterleave and transpose.
- Raw register interop with `core::arch` (`raw()`, `from_raw_t`).
- Bounds-checked AVX-512
  [gather and scatter](https://imazen.github.io/archmage/magetypes/memory/gather-scatter/)
  on `u32x16`, `i32x16` and `f32x16`.

## Naming: `<name>_<tier>` and `<name>_<tier>_t`

- Direct feature bodies end in `_<tier>` (`scale_plane_impl_v3`) and are safe to
  call only inside a feature context covering `<tier>`.
- Proof wrappers end in `_<tier>_t` (`scale_plane_impl_v3_t`) and take that
  tier's token as their first argument so ordinary callers with a summoned token
  can call them safely.

Name your own functions the same way:

- Leave `v3` out and write `scale_plane_impl_v3_t` by hand, and `attuned!`
  still finds it in the same family.
- Inside an annotated feature body, `attuned!(helper(…))` calls direct `_<tier>`
  helpers (`#[attune(_*)]`) with no runtime probe and no token check. If the
  helper only generated `_t` proof wrappers (`#[attune(_*_t)]`), use `[_v3_t, …]`
  or add `_*` (`#[attune(_*, _*_t)]`).
- The suffix shows, at every call site, which CPU features a function needs.

## Which `#[attune]` form

The macros come from archmage:

| You want | Write | Call it |
|---|---|---|
| One portable vector kernel (no wrapper boilerplate) | `#[attune(dispatch, define(f32x8))]` on `fn kernel(data: &mut [f32])` with `let token = Token::from_context();` | `kernel(data)` |
| Vector family with explicit proof entry points | `#[attune(_*_t, define(f32x8))]` on `fn kernel(token: Token, …)` | `attuned!(kernel(…))` (or explicit tier list) |
| Plain elementwise loop the compiler vectorizes per tier | `#[attune(dispatch)]` on `fn scale(data: &mut [f32], k: f32)` | `scale(data, k)` |
| Intrinsics of one instruction set | `#[attune(wrap, import_intrinsics)]` (or `_v3_t` suffix) on `fn kernel_v3_t(token: X64V3Token, …)` | `attuned!(kernel(…), [_v3, _scalar])` |
| Portable helper called inside an `#[attune]` family | [`#[attune(_*, define(f32x8))]`](https://imazen.github.io/archmage/attunement/helpers/) on `fn helper(v: f32x8) -> f32x8` | `attuned!(helper(v))` inside the family |
| Single-ISA helper called only inside V3 code | `#[attune(v3)]` on `fn helper(…)` | `helper(…)` from a V3-only body |
| Algorithm shared across widths/backends | [A generic helper](https://imazen.github.io/archmage/magetypes/examples/generic-kernels/): `#[inline(always)] fn helper<T: F32x8Backend>(token: T, …)` | `helper(token, …)` from a `#[attune]` kernel |

**`#[cfg]` rule:** never put `#[cfg(target_arch = ...)]` or `target_feature = "sse2"`
on `#[attune]` definitions or `use archmage::prelude::*` — `#[attune]` gates its
own outputs automatically (and accepts `cfg(avx512)` directly inside `#[attune]`).

Earlier attributes (`#[magetypes]`, `#[arcane]`, `#[rite]`, `#[autoversion]`,
`incant!`) are superseded by `#[attune]` and `attuned!` and queued for
deprecation in a later 0.9.x release (warning-free in `0.9.34-beta.1`); see
[docs/ATTUNE.md](https://github.com/imazen/archmage/blob/main/docs/ATTUNE.md)
for the mapping.
[Types and dispatch](https://imazen.github.io/archmage/magetypes/dispatch/types-and-dispatch/)
covers kernels that are also generic over a pixel type or a constant.

## Features

| Feature | Default | Effect |
|---|---|---|
| `std` | on | Runtime CPU detection. Without it, `summon()` sees only the features enabled at compile time. |
| `w512` | on | The 512-bit vector types. They run as narrower vectors where native AVX-512 is not in use. |
| `avx512` | off | Native AVX-512 vectors. Implies `w512` and `archmage/avx512`. |

For `no_std + alloc`, set `default-features = false` on both crates — note that
this also turns off `w512`, so re-enable `features = ["w512"]` on `magetypes` if
your code uses 512-bit types such as `f32x16`.
[Installation](https://imazen.github.io/archmage/archmage/getting-started/installation/)
has the full `no_std` and WASM `-Ctarget-feature=+simd128` setup.

### AVX-512

AVX-512 is opt-in from your own crate. Give it an `avx512` feature that
forwards to both crates (if your crate lacks an `avx512` feature, `+v4(cfg(avx512))`
silently omits the V4 arm with only an `unexpected_cfgs` warning):

```toml
[features]
avx512 = ["archmage/avx512", "magetypes/avx512"]
```

Then write the kernel with a 512-bit type (requires `magetypes/w512`, enabled by
default) and opt in `+v4(cfg(avx512))`. Use `#[attune(dispatch, +v4(cfg(avx512)), define(f32x16))]`
when you want a single-function dispatcher with no repeated call-site list, or
`_*_t` + `attuned!` when you need explicit proof wrappers or a per-tier width split:

```rust
#![forbid(unsafe_code)]
use archmage::prelude::*;

#[attune(_*_t, +v4(cfg(avx512)), define(f32x16))]
fn scale_wide_impl(token: Token, plane: &mut [f32], factor: f32) {
    let factor_v = f32x16::splat_t(token, factor);
    let (chunks, tail) = f32x16::partition_slice_mut_t(token, plane);
    for chunk in chunks {
        (f32x16::load_t(token, chunk) * factor_v).store(chunk);
    }
    for v in tail { *v *= factor; }
}

pub fn scale_wide(plane: &mut [f32], factor: f32) {
    attuned!(scale_wide_impl(plane, factor), [_v4(cfg(avx512)), _v3, _neon, _wasm128, _scalar])
}

let mut plane = [2.0; 37];
scale_wide(&mut plane, 0.5);
assert_eq!(plane, [1.0; 37]);
```

The `v4` copy runs each `f32x16` operation as one 512-bit instruction when your
crate's `avx512` feature is on. Listing `_v4` on an `f32x8` kernel does not
widen it: `f32x8` stays eight lanes there.

### Polyfills

Every other tier runs the same `f32x16` as a polyfill: two 256-bit operations
on AVX2, four 128-bit operations on NEON and WASM. An `f32x8` is two 128-bit
operations on NEON and WASM.

In the kernel above and a sum kernel, each polyfilled operation compiled to
those native operations and nothing else: no stack traffic and no extra moves
in the AVX2 and NEON loops ([assembly results](https://github.com/imazen/archmage/blob/main/benchmarks/polyfill_asm_2026-10-06.md)).

[Timed](https://github.com/imazen/archmage/blob/main/benchmarks/polyfill_timing_2026-10-06.md) on Zen 5 and a Neoverse-N1 from 1,024 floats up, the multiply
ran within 9% of the native width. The sum ran 1.4 to 3 times faster with the
wider type, because each part keeps its own accumulator. At 64 floats the
`f32x16` versions took up to 20% longer.

Three costs remain. Each `f32x16` value takes two registers on AVX2 and four on
NEON. Chunk-sum reductions (`reduce_add` on W512 and WASM `f64x4`) run once per
part to preserve 0.9.x floating-point association (extrema reductions
`reduce_min`/`reduce_max` fold sub-vectors lane-wise before one horizontal
reduction). A wider chunk leaves a longer scalar tail.
[Polyfills](https://imazen.github.io/archmage/magetypes/cross-platform/polyfills/) has the
numbers.

## Safety

Using magetypes takes no `unsafe` in your code, so your crate can keep
`#![forbid(unsafe_code)]`.

Every vector carries the archmage token it was built with. Its operations run
only where the CPU's features are proven, and no constructor works without that
proof.

Inside, magetypes stacks its own proofs on archmage's and on Rust's. The
compiler checks each x86 and NEON intrinsic against the features of the token
it runs under. Compile-time assertions check the size and layout of every
reinterpretation of memory. What the compiler can't check is memory access
through a pointer. That is left to a few one-line `unsafe` blocks in one
internal module, which load, store, gather and scatter vector storage.

The [magetypes safety model](https://imazen.github.io/archmage/magetypes/safety/)
has the details.

## Limits

- A vector wider than the CPU's registers is a polyfill. It runs as two or
  four native operations, and each value takes that many registers: see
  [Polyfills](#polyfills).
- SIMD tiers cover little-endian x86-64 with SSE2, little-endian AArch64, and
  WASM SIMD128. Other targets — including 32-bit x86, soft-float x86-64, and
  big-endian AArch64 (`aarch64_be`) — run the scalar backend.
- With the `avx512` feature, AVX-512 tokens also support the 128- and
  256-bit float and integer types. Narrower integer, f64, conversion and
  bitcast operations delegate to V3 (with AVX-512VL overrides where faster on
  `f32x4`/`f32x8`); 512-bit types use AVX-512.
- Transcendentals are approximations with documented error:
  [Transcendentals](https://imazen.github.io/archmage/magetypes/math/transcendentals/)
  gives each function's domain and precision.
- Some floating-point results differ between backends. `mul_add_fused` rounds
  once everywhere (using software FMA where needed); `mul_add_relaxed` rounds
  once where hardware fuses (x86 v3/v4, NEON), twice on scalar and strict WASM,
  and is engine-dependent on WASM `relaxed-simd`. [ISA quirks and fixups](https://imazen.github.io/archmage/magetypes/isa-quirks/)
  lists every difference.

## License

MIT OR Apache-2.0

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · [ultrahdr] |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · **magetypes** · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[ultrahdr]: https://github.com/imazen/ultrahdr
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage/tree/main/magemath
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
