# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/archmage/latest?style=flat-square)](https://github.com/imazen/archmage/releases)

## archmage

### [Unreleased]

#### QUEUED DEPRECATIONS (next 0.9.x)

- Use `SimdToken::summon()` instead of `SimdToken::attempt()` and `SimdToken::try_new()`.
- Use `#[attune]`, `attuned!`, and `reattune!` instead of re-exported legacy macros `#[arcane]`, `#[rite]`, `#[magetypes]`, `#[autoversion]`, `incant!`, `dispatch_variant!`, `#[simd_fn]`, `simd_route!`, `#[token_target_features]`, and `#[token_target_features_boundary]` (`0.9.34-beta.1` keeps all legacy spellings warning-free).

#### QUEUED BREAKING CHANGES

- Use `SimdToken::compiled_with()` instead of `SimdToken::guaranteed()` — remove `guaranteed()` from `SimdToken` (deprecated since 0.6.0, zero callers).
- Use concrete tier tokens (`X64V3Token`, `X64V4Token`, `NeonToken`) or tier traits (`HasX64V2`, `HasX64V4`, `HasNeon`) instead of width traits `Has128BitSimd`, `Has256BitSimd`, `Has512BitSimd` — remove width traits (deprecated since 0.9.9; `Has256BitSimd` only enables AVX, not AVX2/FMA).
- Use `X64V1Token` instead of `Sse2Token` and `X64V3Token` (or `Desktop64`) instead of `Avx2FmaToken` — remove deprecated token type aliases (deprecated since 0.9.9).
- Use `Token::from_context()` (or `SimdToken::summon()` for runtime detection) instead of `forge_token_dangerously()` — remove `forge_token_dangerously()` across all concrete, stub, and scalar tokens (deprecated since 0.9.29).
- Planned 0.10: add "adx" and "sha" target features to `X64V3GfniCryptoToken`, `X64V4xToken`, and `Avx512Fp16Token` to match real shipping CPUs at those tiers (Alder Lake+, Ice Lake+, Sapphire Rapids+, Zen 4+); deferred from 0.9.x because adding required `#[target_feature]` gates breaks semver on existing `from_context` and `magetypes` `from_raw` signatures (#174).

### [0.9.34-beta.1] - 2027-01-02

#### Fixed

- Disable AArch64 NEON token selection (`NeonToken`, `NeonAesToken`, `NeonSha3Token`, `NeonCrcToken`, `Arm64V2Token`, `Arm64V3Token`) on big-endian AArch64 (`aarch64_be`, `target_endian = "big"`): `summon()` returns `None`, `compiled_with()` returns `Some(false)`, `dangerously_disable_token_process_wide()` and `manually_disabled()` return `Err(CompileTimeGuaranteedError)`, and `dangerously_disable_tokens_except_wasm()` / `for_each_token_permutation()` skip NEON tokens while token definitions stay available under `target_arch = "aarch64"` so existing downstream callers continue to compile without source breakage. Little-endian AArch64 is unchanged (#257, #258).
- Preserve token-testing lock ownership after a recursive `lock_token_testing()` refusal and restore token availability cleanly when a `for_each_token_permutation()` callback panics (#246, #238).
- Fold `summon()` directly to `None` (and omit `*_detect()` and cache reads) on `no_std` x86 and non-Windows / non-Apple-M1-baseline `no_std` AArch64 builds when compile-time target features are absent, and mark `X64V1Token::summon()` / `Wasm128*Token::summon()` `#[inline(always)]`, so linkers dead-strip unreachable SIMD kernels and cache/detector statics cleanly (#252).

#### Changed

- Pin matching `archmage-macros = "=0.9.34-beta.1"`.
- Derive `testing` token-slot descendant tables directly from the `token-registry.toml` DAG and single-source cached native `summon()` / cold-detect templates (#227, #231). Under `testable_dispatch`, `X64V3VnniToken` sits at its generated DAG slot in `for_each_token_permutation()` (same permutation set, shifted slot order).
- Remove orphaned AGPL-headed `src/dequant.rs` from the repository and published `archmage` tarball (`f9842f1b`).
- Refresh the crates.io package description and overview lead, and document `IntoConcreteToken::try_v3` alongside `.v3()` and `as_x64v3()` (#244, `d831328e`).

### [0.9.33] - 2026-11-22

#### Added

- Generate `IntoConcreteToken` and all 19 concrete token impls from `token-registry.toml` and add 18 hierarchical `try_<short_name>()` methods (`try_v3`, `try_v4`, `try_v4x`, `try_neon`, `try_wasm128`, etc.) for recovering parent-tier proofs via safe downgrades while preserving all 19 exact-identity `as_*` methods verbatim (#205, 9f954003).
- Add `X64V3VnniToken` (`v3_vnni`, `dispatch_priority = 38`, parent `X64V3GfniCryptoToken`) proving pure-VEX `avxvnni`, `adx`, and `sha` on top of `X64V3GfniCryptoToken` without requiring AVX-512, along with `IntoConcreteToken::as_x64v3_vnni`, `is_x86_feature_available!` support for `"avxvnni"` and `"adx"`, and `for_each_token_permutation` coverage (#161, #199, 0b933aee).
- Support disabling WASM SIMD128 and relaxed-SIMD selection with `testable_dispatch`; existing proofs remain valid after a disable (#200, 39520f74).

#### Changed

- Pin matching `archmage-macros = "=0.9.33"`.

### [0.9.32] - 2026-11-20

#### Fixed

- Support soft-float `x86_64-unknown-none` and `x86_64-unknown-uefi`. Archmage token detection and macro-generated x86-64 SIMD require baseline SSE2, while 32-bit `x86` retains runtime CPUID when `std` is enabled and non-Windows AArch64 runtime detection resolves `std` hygienically inside `archmage`. Magetypes and Magemath use their scalar backends when the target lacks SSE2 (a504ffb9).

#### Changed

- Support Rust `1.100.0` (Cargo 1.100 build-dir layout compatibility in SDE, codegen, and UI tests, 294ebd26).
- Pin matching `archmage-macros = "=0.9.32"` (294ebd26).

### [0.9.31] - 2026-11-07

Stable `0.9.31` includes both published betas and the follow-up fixes below.
The `0.9.31-beta.1` entries cover changes since `0.9.30`, and the
`0.9.31-beta.2` entries cover changes since `0.9.31-beta.1`. The earlier
`0.9.31-beta` version was prepared but never published.

#### Changed

- Graduate the unified macros from beta to stable. Existing macro names and constructor signatures remain supported; the matching macro dependency is pinned to `=0.9.31`.
- Clarify automatic architecture gating, default dispatch, V4 versus V4x, per-tier vector widths, and migration of suffixed callers (9199c31e).

### [0.9.31-beta.2] - 2026-10-25

#### Changed

- archmage depends on archmage-macros at exactly `0.9.31-beta.2`, so the archmage-macros changes below arrive with this release.

#### Added

- `testing::TokenTestGuard` implements `Debug`, so crates enabling `missing_debug_implementations` can derive it on types that hold the guard. `CompileTimeGuaranteedError` deliberately stays non-`Copy` so it can gain fields later.

#### Fixed

- No warnings on wasm32 from generated tokens (unused `unsafe` around safe target-feature calls) or in tests under `-Ctarget-cpu`; library warnings reach crates that depend on archmage by path and deny warnings (5f547440).

### [0.9.31-beta.1] - 2026-10-13

#### Added

- Export `attune`, `attuned!`, and `reattune!` for direct feature bodies, proof wrappers, and runtime dispatch; legacy macro names remain supported (72910a29).

### [0.9.30] - 2026-10-07

#### Fixed

- Token `detect()` no longer loses a race against `disable()`: the cold-path probe published its result with an unconditional cache store, so a `summon()` that entered `*_detect()` while the cache read "undetected" could overwrite a `dangerously_disable_token_process_wide(true)` landing mid-probe and leave `summon()` returning `Some` for a disabled token. The generated x86 and aarch64 detects now publish with `compare_exchange(0, ..)` and recheck the disabled flag. `tests/token_permutations.rs` gained `detect_cannot_resurrect_a_disabled_token`, a two-thread reproducer that trips the old code.
- archmage depends on archmage-macros at an exact version, so the archmage-macros changes below arrive with this release.

#### Changed

- The `testable_dispatch` docs say what it costs and where it belongs: it makes every `summon()` read a cache, even `X64V1Token`'s on x86-64, which is otherwise a constant, and Cargo unifies it across the whole build, so enable it from `[dev-dependencies]` or a dev-only feature, never `[dependencies]` (aea4d41a).

## archmage-macros

### [Unreleased]

#### QUEUED DEPRECATIONS (next 0.9.x)

- Use `#[attune]`, `attuned!`, and `reattune!` instead of legacy `#[arcane]`, `#[rite]`, `#[magetypes]`, `#[autoversion]`, `incant!`, `dispatch_variant!`, `#[simd_fn]`, `simd_route!`, `#[token_target_features]`, and `#[token_target_features_boundary]`:
  - `#[attune(wrap)]` or `#[attune] fn name_<tier>_t` replaces `#[arcane]` / `#[simd_fn]` / `#[token_target_features_boundary]`.
  - `#[attune(<tier>)]`, `#[attune] fn name_<tier>`, or `#[attune(_*)]` replaces `#[rite]` / `#[token_target_features]`.
  - `#[attune(_*_t, define(...))]` + `attuned!` (or `#[attune(dispatch, define(...))]`) replaces `#[magetypes]`.
  - `#[attune(dispatch)]` replaces `#[autoversion]`.
  - `attuned!` and `reattune!` (with `using(token)` for held proofs) replace `incant!` / `dispatch_variant!` / `simd_route!`.

#### QUEUED BREAKING CHANGES

- Omit the `_token: SimdToken` placeholder parameter (or use `ScalarToken` when bridging manual dispatch) — remove `SimdToken` parameter support from `#[autoversion]` (deprecated since 0.9.11).
- Use plain `self` in inherent sibling methods — remove `_self = Type` without `in_trait` from `#[autoversion]` (with `in_trait` it names the receiver type and stays).
- Use `attuned!(..., using(token))`, `#[attune(_*)]` context forwarding, or direct `IntoConcreteToken` dispatch — deprecate and remove `incant!` passthrough mode (`with token`).
- Require explicit `scalar` or `default` in `incant!` tier lists (currently auto-appended with a deprecation warning).
- Require explicit `tier(cfg(feature))` syntax — remove implicit `cfg_feature` auto-gating on `v4`/`v4x` in legacy macros.

### [0.9.34-beta.1] - 2027-01-02

#### Added

- Specialize `#[attune(..., define(f32x8, ...))]` vector type aliases in function signatures (`_*`, `_*_t`, and single-tier direct bodies, including associated-type constraints and bounds) as well as function bodies, with a clear compile error if a tier-specific `define(...)` type is placed on a `dispatch` signature. **Behavior note:** bare names listed in `define(...)` are now rejected in `dispatch` signatures and rewritten in `_*`/`_*_t` signatures; callers with an outer type alias sharing the same name in a `dispatch` signature must qualify it (e.g. `crate::f32x8`) (#252).

#### Fixed

- Gate hidden dispatch-only SIMD variants (`#[attune(dispatch)]` without exported `_*`/`_*_t` outputs, nested `#[autoversion(in_trait)]` variants, and `#[autoversion]` AArch64 variants) and AArch64/WASM dispatch arms (`incant!`, `attuned!`, `reattune!`, `#[autoversion]`, `#[attune(dispatch)]`, and runtime upgrade `summon()` arms) on `all(target_arch = "aarch64", target_endian = "little")` and `all(target_arch = "wasm32", target_feature = "simd128")` / `relaxed-simd`, and guard sibling `#[autoversion]` WASM `#[target_feature]` attributes with `#[cfg_attr(target_feature = ...)]`. On `aarch64_be`, top-level dispatch routes directly to scalar while exposed NEON bodies stay type-consistent when calling nested token-bearing helpers; on baseline `wasm32`, debug and release builds emit zero `v128` instructions while preserving `#[autoversion]` WASM and `_*` / `_*_t` variant names under `target_arch = "wasm32"` / `target_arch = "aarch64"` for backwards compatibility (with `dead_code` allowed only on `target_endian = "big"` for private `make(...)` NEON variants) (#257, #258, #252).
- Restore public rustdoc comments on `pub fn incant` (#252).
- Guard the missing-`archmage/avx512` `import_intrinsics` compile error behind the caller's own `#[cfg(...)]` when `cfg(avx512)` (or another `cfg(feature)`) is specified on `#[attune(wrap, cfg(avx512), import_intrinsics)]` or `#[attune(v4, cfg(avx512), import_intrinsics)]`, removing the need for duplicate outer `#[cfg(...)]` attributes while still erroring if the caller enables their feature without forwarding `archmage/avx512`.
- Reject receiver-only `_self = Type` proof discovery on explicitly typed receivers (`self: &Type`, `self: Box<Type>`, etc.) so an unrelated receiver type cannot enter a native `#[target_feature]` body without holding the declared proof token (#211).
- Check callee shadowing against the emitted `format_ident!` callee identifier (stripping `r#` on raw-ident function names such as `fn r#move`) instead of a `format!`-rendered string, and handle raw-ident proof parameter names cleanly (#211, #238).
- Resolve nightly `clippy::unnecessary_to_owned` warnings in `tiers.rs` and macro tests (#222, #248).

#### Changed

- Optimize `archmage-macros` hot paths: emit `#[inline]` / `#[target_feature]` / `#[allow]` / `::archmage::*` token paths directly without `parse_quote!` / `syn::parse_str`, generate `known_token_str` / `known_trait_str` from `token-registry.toml`, inspect `_self = Type` without cloning `syn::Signature`, and avoid body clones in `#[attune]` proof wrappers (#211, #176).
- Emit nested `#[autoversion]` variants inline (dropping the token postpass), share dispatch-presence and macro-call scanning across rewriters, and keep parsed legacy tier entries structured (#224, #225, #230).

### [0.9.33] - 2026-11-22

#### Added

- Support the `v3_vnni` tier (`X64V3VnniToken`, dispatch priority `38`) across `#[attune]`, `attuned!`, `reattune!`, `#[autoversion]`, `#[magetypes]`, and `incant!` (#161, #199, 0b933aee).

### [0.9.32] - 2026-11-20

#### Added

- Support `#[attune(..., suppress_const_test)]` on proof boundaries (`docs/ATTUNE.md`, a504ffb9).

#### Fixed

- Close safe-Rust callee shadowing on `@`-subpatterns (`t @ _`), `.unraw()`, `const` generic parameters, and post-rename `#[attune]`/`#[magetypes]` generated sibling names, and reject manual `#[target_feature]` on macro-annotated functions before emitting a safe proof wrapper (#193, 30334157).
- Preserve author body brace spans across macro expansion (`#[arcane]`, `#[rite]`) so `cargo llvm-cov` counts annotated function bodies (#154, a504ffb9).

#### Changed

- Skip provably no-op attribute, `Self`-value, and turbofish rewrites during macro expansion (a504ffb9).

### [0.9.31] - 2026-11-07

Stable `0.9.31` includes both published betas and the follow-up fixes below.
The `0.9.31-beta.1` entries cover changes since `0.9.30`, and the
`0.9.31-beta.2` entries cover changes since `0.9.31-beta.1`. The earlier
`0.9.31-beta` version was prepared but never published.

#### Changed

- Graduate the beta macro implementation unchanged to stable. See the beta entries below for the new `attune` family, macro-hygiene fixes, and migration details. Rewritten call macros must remain imported in the caller's scope.

### [0.9.31-beta.2] - 2026-10-25

#### Fixed

- `attuned!`/`reattune!` calls that resolve to a single guaranteed arm (covered calls inside `#[attune]` bodies, scalar-only lists) no longer trigger `clippy::diverging_sub_expression` in `let`, argument, `return` or assignment position; the guaranteed arm is now the block's value instead of a `break` (62dd14e3).
- Inside `#[attune]` bodies, `attuned!(f(x)) + 1` and `attuned!(f(x)).method()` at statement start now parse (62dd14e3; now through the caller's macro path, 739e5150), and a brace-delimited `attuned! { f(x) }` still needs no `;` before the next statement (190a2b36).
- A named import of `incant!`/`dispatch_variant!`/`attuned!`/`reattune!` is no longer reported unused when every call sits inside a feature body that rewrites it: rewritten calls are re-emitted through the caller's own macro path. Such calls now need the macro in scope, like any macro call; code that relied on the rewrite to omit the import must add it (739e5150).
- A qualified `archmage::incant!(f(x) without token)` inside a `#[rite]` body expanded to `archmage::f_v3(x)` (E0425); it now calls the caller's variant (739e5150).
- Macro output no longer trips `clippy::pedantic` in the invoking crate. Forwarding layers (wrappers, proof wrappers, dispatchers) give an author's `_name` parameter a reserved name (`_t` becomes `__archmage_t`, which clippy exempts), so forwarding it needs no `used_underscore_binding` allow and rustdoc shows that name for such parameters; attune proof wrappers allow `inline_always` where the `inline(always)` is the macro's rather than an explicit policy. Boundary wrappers carry no lint levels (739e5150, 38a8a58f, 11d5122c).
- Unused `#[attune]` wildcard proof wrappers (`_*_t`, `all`, `+tier`) allow `dead_code` on the wrapper, which holds no author code; explicit selectors keep the lint (739e5150; narrowed, 38a8a58f).
- Macro-emitted lint levels no longer cover the author's code: items nested in `#[attune(_*)]` bodies and in `#[autoversion]` SIMD-variant bodies report `dead_code` again (autoversion's had never been reported), and an underscore binding used in a nested `#[arcane(_self = ...)]` body reports `used_underscore_binding`. `#[autoversion]` allows `dead_code` on the SIMD variants' forwarding wrappers and the scalar fallback, so where only the fallback compiles (wasm32, i686) its nested items stay unreported (38a8a58f).
- A default-tier `incant!` nested in a v4 body no longer reports `unreachable_code` in the caller's crate when its `avx512` feature is on: gated guaranteed arms and the fallback are now mutually exclusive cfg blocks (44cb1e34).

### [0.9.31-beta.1] - 2026-10-13

#### Added

- `#[attune]` supports explicit tiers, conventional suffix inference, structured output selectors, per-output visibility and inline policies, and explicitly gated extra tiers (72910a29).
- `attuned!` uses covered feature contexts or an eligible enclosing proof; `using(...)` overrides proof inference and `reattune!` permits runtime reselection. Explicit tier lists require a guaranteed fallback (72910a29).
- `#[attune]` accepts flat selectors (`_*`, `_*_t`, `dispatch`/`_`, `all`) or grouped `make(...)`, `wrap`, `names(...)`, `define(...)`, tier removals, and per-output gates and visibility. Receiver methods and concrete trait implementations use the supported sibling/nested placement rules; `in_impl` handles receiverless associated functions (72910a29).
- Inline policies can target feature bodies separately from proof wrappers and dispatchers: `inline(hint)`, `inline(none)`, `inline(never)`, and visibility-sensitive `inline(default)`. Policies apply to the operation body rather than only its trampoline; legacy inline defaults remain unchanged (72910a29).

#### Changed

- Legacy frontends and the new attributes share feature-body and proof-boundary emission; existing calling conventions and default inline behavior remain supported (72910a29).

#### Fixed

- Unavailable invocation candidates cannot demand an ambiguous parent-proof choice before an available fallback (72910a29).

### [0.9.30] - 2026-10-07

#### Changed

- The `#[target_feature]` function `#[arcane]` and `#[rite]` emit keeps the parameters as written (`(lo, hi): (f32, f32)`, `_: f32`); only the `#[arcane]` wrapper, which forwards its arguments by name, names non-identifier patterns (`__archmage_arg_N`), and only a wildcard token is renamed in the feature-enabled function, for the nested `incant!` rewrite. A `#[magetypes]` variant that already carries the `#[cfg(target_arch = ...)]` the inner macro would add is no longer gated twice.
- `syn` floor raised to 3.0.6, the tested version (27f814c).

#### Added

- `#[magetypes(rite, ...)]` accepts functions without a token parameter, which 0.9.29 rejected ("rite requires a token parameter or a tier name"). Each SIMD variant becomes a tier-based `#[rite(<tier>)]` function, and the scalar and default variants call the covered scalar callees directly. Token-taking fallbacks keep runtime dispatch (0833022, 3aef13f).
- `#[arcane(in_impl)]`, `#[autoversion(in_impl)]` and `#[magetypes(in_impl)]` handle an associated function without a receiver in an inherent impl: the wrapper or dispatcher calls `Self::`, which the macro cannot infer from the function alone (#123).
- `#[arcane(in_trait, _self = Type)]` (`in_trait` is an alias of `nested`) and the new `#[autoversion(in_trait, _self = Type)]` work in trait impls with plain `self` in the body: the receiver becomes `_self`, and `self` and `Self` in the body are rewritten for the nested function. `#[autoversion]` previously had no trait path at all; its variants now nest inside the dispatcher instead of landing in the trait impl (#123).
- Two token parameters on `#[arcane]` or `#[rite]` are a compile error that names both; 0.9.29 silently used the first. `#[autoversion]` rejects an `impl Trait` return type with a message instead of rustc's type error on generated code. `#[rite(in_trait)]` and `#[rite(in_impl)]` say what to use instead; rustc rejects `#[target_feature]` on a safe trait method, which `#[rite]` applies directly (#123).
- The `incant!(... with token)` fallback panic names the token and the tier list when no tier matches (#123).
- Fixes from an external review of #123 (gpt-6-astra): `#[arcane]` rejects a parameter named like the function it generates (`__arcane_<fn>`, `__simd_inner_<fn>`), the one binding that could shadow it inside the wrapper's `unsafe` call; nested receivers keep their lifetime, mutability or explicit type (`&'a self`, `self: Box<Self>`) in both `#[arcane(in_trait)]` and `#[autoversion(in_trait)]`, through one shared lowering; `#[autoversion(in_trait, _self = T)]` substitutes `Self` across the whole signature; the `self` rewrite leaves nested `impl`/`trait` bodies alone; a nested `incant!` keeps a covered tier's `cfg(feature)` gate as an arm (it was an unconditional call, E0425 with the feature off), replaces the caller's named token in the scalar fallback (E0061), and threads a wildcard token under its generated name (E0425); `#[autoversion]` passes the token at the user's parameter position (E0308 when it was not first). Diagnostics: the two-token message names a working alternative, the `#[rite]` trait-method text is qualified by architecture, and the rite rustdoc no longer lists `-Ctarget-cpu` as a safe-call context (#123).

#### Fixed

- `#[arcane]` on a function that takes `ScalarToken` compiles; 0.9.29 emitted `#[target_feature(enable = "")]`, which rustc rejects (c766c238).
- `#[magetypes]` no longer replaces the `Token` marker in a nested `incant!` or `dispatch_variant!` argument list with the tier's token type, which broke those calls in 0.9.29 (c766c238).
- The package includes the MIT and Apache-2.0 license texts (683bef73).
- The `#[rite]` unknown-argument error no longer lists `stub`, which the parser rejects as removed (6f2bd1c3).
- `#[arcane]` and `#[rite]` no longer rebind a wildcard parameter with an `impl Trait` bound as `let _: impl Trait = ...`, which rustc rejects (E0562); wildcards are not rebound at all, and `#[rite]` renames tuple and wildcard parameters the way `#[arcane]` does (#123).
- `#[autoversion]` forwards a parameter written as a pattern, such as `(lo, hi): (f32, f32)`; 0.9.29 kept the pattern in the dispatcher's signature and left the parameter out of the call (E0061). Wildcards and patterns appear as `__archmage_arg_N` in the dispatcher's signature (#123).
- `#[arcane]` and `#[rite]` collect generic bounds from every inline and `where` position, so a token bound split across both, or declared after another parameter's bound, is found (#123).
- `#[arcane]` and `#[rite]` share one argument parser, diagnostic set, parameter renamer and variant emitter, so the fixes above apply to the sibling, nested and WASM expansions and to single- and multi-tier `#[rite]` alike (#123).
- `#[arcane]` on an `unsafe fn` keeps `unsafe` on the generated `#[target_feature]` function (the `__arcane_<fn>` sibling, or the nested inner function); 0.9.0 through 0.9.29 (sibling mode, the default since 0.9.0) emitted a safe one, which any function with matching target features in the same module could call without `unsafe`, dropping the preconditions the user declared on the wrapper. The `#[autoversion]` variants of an `unsafe fn` are `#[arcane]` expansions, so they had the same hole (0.9.13 fixed their dispatcher, which had been safe too, and left the siblings). The sibling is private and `#[doc(hidden)]`, so only code in the defining module could reach it, by naming the generated function; no other crate can. A safe input still gets a safe sibling, so `#![forbid(unsafe_code)]` crates are unaffected. Pinned by `tests/soundness/sibling_unsafe_bypass.rs` and `autoversion_unsafe_bypass.rs` (E0133). Found by an external review before this release.
- `#[track_caller]` on an `#[arcane]`, `#[autoversion]` or `#[magetypes]` function reaches the body: the attribute now goes on the generated `#[target_feature]` function as well as the wrapper or dispatcher, so `Location::caller()` and panic messages name the user's call site. 0.9.29 put it on the wrapper only, which named the body's own line. Pinned by `tests/boundary_attrs.rs`.
- `#[expect(..)]` on an `#[arcane]`, `#[autoversion]` or `#[magetypes]` function is fulfilled by the body alone: the generated `#[target_feature]` function keeps the `#[expect]` and the wrapper or dispatcher gets `#[allow]` of the same lints (in nested mode the wrapper keeps the `#[expect]`, which covers the inner function). 0.9.29 copied the `#[expect]` onto the wrapper, where every parameter is used, so the copy was reported unfulfilled (a warning, or an error under `deny(unfulfilled_lint_expectations)`). `#[autoversion]` variants also now carry the user's lint levels, which 0.9.29 left on the dispatcher only. Pinned by `tests/boundary_attrs.rs`, which denies `unfulfilled_lint_expectations`.

## magemath

### [Unreleased]

#### QUEUED BREAKING CHANGES

- None currently queued.

### [0.1.2-beta.1] - 2027-01-02

#### Fixed

- Use token-backed hardware FMA (`f64x2::mul_add_relaxed`) in `std` `Highp` `powf` SIMD scalar and slice-tail paths instead of `f64::mul_add`, remove the broken `in_context` bypass that skipped `#[attune(wrap)]` for plain baseline x86_64 callers holding a token, and replace `FnMut::call_mut` in `eval_slice_loop` with a zero-overhead `HighpChunk` trait (`5.7×–14.7×` faster AVX-512 `Highp` `powf` slices and scalar tails on Zen 5, `0` `libm::fma`/`call_mut`/`___simd_inner_*` calls on hardware SIMD paths; non-SIMD `Plan::Software` / `Plan::Std` scalar fallback may still use `f64::mul_add`) (#243, #249).
- Eliminate linker dead-stripping leaks across baseline WASM, strict/relaxed WASM, x86-64 `avx512`, and macOS Apple Silicon (#252):
  - Split wide vs narrow `reattune` in `plan.rs` so narrow `Execution::Upgrade` calls (e.g. `try_exp(x)`) with `avx512` enabled do not pull `x64_v4_detect` or `X64_V4_CACHE`.
  - Split `Highp` `powf` slice error refinement (`refine_highp_chunk_const::<ELIDE, ALGEBRAIC>`) and replace slice indexing with `src.get(base..)` so checked `Highp` slices do not pull dead software-FMA, algebraic, or panic formatting (`core::fmt`, `slice_index_fail`) code.
  - Route strict `wasm32 +simd128` scalar `run1` calls (`try_exp`, `try_ln`, `try_powf`, `try_cbrt`) to 1-lane scalar matching `run_slice` instead of 4-lane `v128` software FMA.
  - Gate internal `wasm128` kernels, `wasm_fma`, and `Plan::Wasm` on `all(target_arch = "wasm32", target_feature = "simd128")` so baseline `wasm32` `libmagemath.rlib` carries zero `+simd128` `target_features` entries and passes `wasm-tools validate --features=-simd` in both debug and release builds.

#### Changed

- Require minimum compatible `archmage = "0.9.34-beta.1"` and `magetypes = "0.9.34-beta.1"`.
- Cut LLVM IR fan-out across all five families (`powf`, `expf`, `logf`, `log1pf`, `cbrtf`) with zero public API changes: remove separate `Plan::V4x` / `_v4x_t` kernels (`X64V4xToken` dispatches through `Plan::V4`), route narrow 4/8-lane `V4` calls through `V3` (while `Highp` f64 uses `V4` at `N >= 8`), prune unreachable tiers/backends/ops via `const fn plan::token_tier<T>()` and `if const`, and add single-lane `native_scalar_v3_t` / `native_scalar_neon_t` / `native_scalar_wasm128_t` `Highp` paths. Under Rust 1.100.1 (#250), reduces `magemath --lib --release` IR by `38.8%` (`58,855 → 36,012` lines), budget-consumer `magemath` IR by `65.4%` (`345,313 → 119,427`), `release-consumer` symbols by `60.7%` (`262 → 103`) and compile time by `25.7%`, and `debug-unit-tests` peak RSS by `35.8%` (`738.4 → 474.2 MiB`), with zero instruction regressions across `powf`/`expf`/`logf`/`log1pf`/`cbrtf_lowp` in the 41-case Ryzen 9 9950X3D comparison (#251; `cbrtf_midp` `v4x` slice `+3.2%–+3.7%` from using AVX512-BW `vpmaddwd+vpaddd` instead of AVX512-VNNI `vpdpwssd`) (#245, #250, #251).
- Unify internal dispatch `Plan`, migrate internal macros to `#[attune]`, replace nested graph macros with generic Rust functions, share option-word enum codecs and BF16 range decoding, and remove dead WASM FMA helpers (#212, #213, #223, #226).

### [0.1.1] - 2026-11-22

#### Changed

- Require matching `archmage = "0.9.33"` and `magetypes = "0.9.33"`.
- Replace `cbrtf` rational/division approximations with division-free minimax polynomials across `Lowp`, `Midp`, and `Highp`, and use hardware FMA on the final `BackendDependent` `cbrtf` step (#201, 21823c2f; #202, 443fa386).
- Unify `log1pf` polynomial evaluation with zero monotonicity decreases across the domain (#202, 443fa386).
- Simplify internal token dispatchers across `cbrtf`, `expf`, `logf`, and `powf` to use `IntoConcreteToken::try_*` hierarchical extraction, routing `X64V3VnniToken` cleanly to V3 kernels (#205, 9f954003).
- Specialize single-lane scalar and `opt-z` codegen across `cbrtf`, `expf`, `logf`, `log1pf`, and `powf`, demorphize `Highp` `powf` slice kernels on structural flags (`ELIDE_RANGE_CHECK`, `ZERO_BEHAVIOR`, `VALIDATE`), and replay only rejected SIMD slice chunks using the executed plan and exact lane width (`powf_slice_scalar` `37.3 KB → 625 B` WASM `opt-z`, 4-config `Highp` gamma slice `-69.5%` WASM / `-71.4%` x64 `opt-z`, `2.0×–10.8×` `Highp` speedup and `5×–105×` `opt-z` scalar throughput speedup) (#203, 190af9b0).
- Route WASM slice kernels to native 4-lane W128 `slice4` loops (`-51.6%` strict / `-52.7%` relaxed `opt-3` WASM bytes, `2.8–5.6×` faster `N=4`), route unfused WASM `BitExact` slices directly to `Scalar 1` (`1.4–2.7×` faster), and fix `BitExact` `cbrtf` admission-to-kernel fusion parity under `testable_dispatch` (#208, ddd51d78).
- Deduplicate `Highp` `powf` error-closure lowering under `opt-z`, cutting `Highp` slice code size by `3.8×–5.2×` across x64, AArch64, and WASM (#207, 8b38a1eb).
- Document caller-side loop widths (`f32x4` on WASM, `f32x8` on V3/NEON, `f32x16` on AVX-512), `SimdMath` vs slice entry-point choice, and WASM `BitExact` vs `BackendDependent` tradeoffs in `magemath/README.md`, `docs/PERFORMANCE.md`, and the site guide (#209, cb55badf).

### [0.1.0] - 2026-11-20

#### Added

- Add the `magemath` (`0.1.0`) `#![no_std]`, `#![forbid(unsafe_code)]` crate (optional `std`, `w512`, `avx512`) paired with `archmage = "0.9.32"` and `magetypes = "0.9.32"` providing configurable `f32` `powf`, `expf` (`exp2`, `exp`), `logf` (`log2`, `ln`, `log10`), `log1pf` (`log1p`), and `cbrtf` approximations with explicit domain, subnormal, precision, portability, and execution options plus matching scalar and `*_with_token` entry points for SIMD tails (f665a8aa, `docs/MAGEMATH-MIGRATION.md`, `magemath/VALIDATION.md`).
- Configure each family through one fluent `const` options builder (`PowfOptions`, `ExpfOptions`, `LogfOptions`, `Log1pfOptions`, `CbrtfOptions`) with discrete `#[non_exhaustive]` per-family `*Domain` enums (`PowfDomain`, `ExpfDomain`, `LogfDomain`, `Log1pfDomain`, `CbrtfDomain`), outward-rounded `bf16` custom range/clamp bounds (`bf16::{MAX_BF16, MAX_CBRT_BF16, expand_bf16, floor_bf16, ceil_bf16}`), and compile-time `PowfOptions::const_exponent(n: f32)` specialization (`Powf::<CFG>::{scalar_const, scalar_const_infallible, scalar_const_with_token, array_const, slice_const, slice_const_with_token, simd_const}`, `PowfRuntime::*_const`, and `SimdMath::{try_powf_const, powf_const}`, with IEEE hardware algebraic fast-paths for `0, 0.25, ±0.5, ±1, 1.5, ±2, 3, 4`). Encode options into `const CFG: u128` via `.bits()` (with distinct per-family tags, 38–76 reserved expansion bits, and `from_bits` round-trip) for compile-time specialization on `Powf<CFG>`, `Expf<CFG>`, `Logf<CFG>`, `Log1pf<CFG>`, `Cbrtf<CFG>`, and inline vector chaining via `SimdMath` (reusing `v.token()`), plus `.runtime()` dynamic evaluators and shared root enums (`Execution::{Upgrade, Caller}`, `Portability`, `Validation::{Checked, ClampOutOfBounds, AssumeValid, ClampFinite}`, `Subnormals::{Reject, FlushOrClamp, Normalize}`). Bounded domains use `Subnormals::FlushOrClamp` by default, with explicit `.reject_subnormals()` and `.admit_subnormals()` opt-ins. `.clamp_finite()` skips NaN save and restore in clamped evaluation.
- Mark policy-axis enums, `*Domain` enums, and `*ErrorKind` enums `#[non_exhaustive]` so future approximation families, domains, and option axes remain minor-compatible.
- Add single-dispatch slice entry points (`Powf::<CFG>::{slice, slice_const}`, `Expf::<CFG>::{exp2_slice, exp_slice}`, `Logf::<CFG>::{log2_slice, ln_slice, log10_slice}`, `Log1pf::<CFG>::slice`, `Cbrtf::<CFG>::slice`, `*_slice_with_token`, and default `try_*_slice` helpers), including native 16-lane AVX-512 `zmm` slice loops and `Execution::Upgrade` `X64V3Token -> X64V4xToken/X64V4Token` widening on slices, 16-lane vectors, and 8-lane `Highp` `powf`, single-pass SIMD range checks with `tail[0]` padding, hoisted WASM `relaxed-simd` fusion probing with probe-free `WASM_SOFTWARE` fallback across `powf`, `expf`, and `logf`/`log1pf`, and `magemath::SliceError { kind, index }` naming the exact first rejected element. At the 8-lane baseline (`1cb042ba3741`, Zen 4) per-chunk 8-element array calls took 4.6x to 12x as long as slice entries; on Zen 5 with 16-lane AVX-512 `Execution::Upgrade` they take 2.68x to 19.2x as long (1.48x to 2.35x as long as an 8-lane `#[attune]` loop; `benchmarks/magemath_slices_2026-11-17/RESULTS.md`).
- Replace `core::any::Any` / `TypeId` downcasts inside `magemath` with static `archmage::IntoConcreteToken` selection, enforce compile-time memory/symbol budgets via `xtask/check_compile_budget.py`, and pin bit-exact hashes across 11 configurations in `magemath/tests/portable_hashes.rs`.

## magetypes

### [Unreleased]

#### QUEUED DEPRECATIONS (next 0.9.x)

- Use `f32x8<ScalarToken>` (and sibling `*<ScalarToken>` vector types) for the scalar tier and plain Rust arithmetic, `magetypes::scalar`, or `magemath` `*_with_token` for scalar tails instead of single-lane `*x1` wrappers (`f32x1`, `f64x1`, `i8x1`, `u8x1`, `i16x1`, `u16x1`, `i32x1`, `u32x1`, `i64x1`, `u64x1`).
- Use inherent `v.simd_eq(..)`, `v.simd_ne(..)`, `v.simd_lt(..)`, `v.simd_le(..)`, `v.simd_gt(..)`, and `v.simd_ge(..)` methods instead of unimplemented comparison traits `SimdEq`, `SimdNe`, `SimdLt`, `SimdLe`, `SimdGt`, and `SimdGe`.
- Use `#[attune(_*_t, define(...))]` and `F32x8Backend` (and sibling backend traits) generics instead of `SimdTypes` and `WidthDispatch`.
- Use `log2_midp`, `ln_midp`, `log10_midp`, `exp2_midp`, `exp_midp`, and `pow_midp` (or `magemath` with `.admit_subnormals()` when subnormal rescaling is needed) instead of the six no-op `{log2,ln,log10,exp2,exp,pow}_midp_precise` aliases (`cbrt_midp_precise` performs real subnormal and overflow rescaling and stays).
- Use `shl_const::<N>()`, `shr_arithmetic_const::<N>()`, and `shr_logical_const::<N>()` instead of const-shift aliases `shl::<N>()`, `shr_arithmetic::<N>()`, and `shr_logical::<N>()`.

#### QUEUED BREAKING CHANGES

- Use `load_rgba_u8_t` and `store_rgba_u8(..., out)` instead of numbered `load_{4,8}_rgba_u8[_t]`, `store_{4,8}_rgba_u8`, and `F32x{4,8}Backend::store_rgba_bytes` — remove in 0.10 (deprecated since 0.9.32).
- Use `from_raw_t(token, raw)` (or `from_raw(raw)` inside a matching target-feature context) instead of x86 platform-named raw constructors `from_m128`, `from_m128d`, `from_m128i`, `from_m256`, `from_m256d`, and `from_m256i` — remove in 0.10 (deprecated since 0.9.30).
- Planned: `mul_add`/`mul_sub` become the fused, single-rounding operations, matching `f32::mul_add`. Step one shipped in 0.9.31: `mul_add_relaxed`/`mul_sub_relaxed` (the previous `mul_add`: fused where the hardware fuses, multiply then add on the scalar backend and strict WASM, the engine's madd with relaxed SIMD) and `mul_add_fused`/`mul_sub_fused` (the same operation as `mul_add_portable`/`mul_sub_portable`, which stay), with `mul_add`/`mul_sub` deprecated pointing at both (#138). After the deprecation has shipped through a full release (0.10), `mul_add`/`mul_sub` return undeprecated as the fused forms (0.11). Calls still on `mul_add` then round once everywhere, at software-FMA cost on the scalar backend without FMA hardware and on strict WASM. Neither form is fastest everywhere: separate multiply-add is faster for single-accumulator reductions, fused for Horner chains (`benchmarks/fused_vs_separate_2026-10-25.md`).
- Remove deprecated one-lane wrappers (`f32x1`..`u64x1`), unimplemented comparison traits (`SimdEq`..`SimdGe`), and `SimdTypes` / `WidthDispatch` in a breaking release after deprecation (use `*<ScalarToken>` + `magetypes::scalar` / `magemath`, inherent `v.simd_*(..)`, and `#[attune(_*_t, define(...))]` + `*Backend` generics).
- Planned magetypes 0.10: reserve short constructor names for matching feature contexts; `_t(token, ...)` provides the explicit-token spelling in 0.9 and remains supported in 0.10 (772ef504).
- Remove the six no-op `*_midp_precise` aliases (`exp2`/`exp`/`ln`/`log2`/`log10`/`pow` — use `*_midp`, or `magemath` `.admit_subnormals()`); `cbrt_midp_precise` stays because it performs real denormal and range rescaling.
- Planned magetypes 0.10: switch polyfilled wide float `reduce_add` (`X64V3Token` `f32x16`/`f64x8`, `NeonToken` `f32x16`/`f64x8`, and `Wasm128Token` `f64x4`/`f32x16`/`f64x8`) from per-chunk horizontal reductions plus scalar addition to lane-wise vector folding (`sub_reduce_tree!`, performing one horizontal reduction instead of 2 or 4, matching native AVX-512 and NEON/WASM `f32x8`). Deferred from 0.9.x because changing float association alters rounding near cancellation (e.g. `[1e20, 1.0, ..., -1e20]`) and can overflow opposite-sign extreme pairs across sub-vectors (`[MAX, -MAX, ..., MAX, -MAX]` → `+inf + -inf = NaN`).

### [0.9.34-beta.1] - 2027-01-02

#### Fixed

- Use `vpminnmq_f64` / `vpmaxnmq_f64` for NEON `f64x2` `reduce_min` and `reduce_max` so a quiet NaN paired with a finite lane drops the NaN and returns the numeric lane (matching IEEE `minNum`/`maxNum`, Rust `f64::min`/`f64::max`, and NEON `f32x4`), while a signaling NaN quiets and propagates (#239).
- Call 1-element scalar f16 helpers directly for `<4`-element tails in hardware `neon_f16_*_hw` and `f16c_*_v3` paths instead of linking the full software slice loop (#252).

#### Changed

- Require minimum compatible `archmage = "0.9.34-beta.1"`.
- Replace generated W512 and NEON/WASM W256 polyfills with hand-written `polyfill.rs`, strip redundant `#[attune]` boundaries on polyfilled ops, migrate internal `#[arcane]` boundaries to `#[attune(wrap)]`, gate `w512` impls at module declaration, and finish uniform `from_fn` cleanup in `scalar.rs` (#215, #218, #219, #220, #221, #228).
- **Behavior note (polyfilled wide float `reduce_min`/`reduce_max`):** polyfilled wide float extrema (`X64V3Token` `f32x16`/`f64x8`, `NeonToken` `f32x8`/`f64x4`/`f32x16`/`f64x8`, and `Wasm128Token` `f32x8`/`f64x4`/`f32x16`/`f64x8`) now fold sub-vectors lane-wise before a single horizontal reduction instead of reducing each sub-vector and combining scalars. On NEON and WASM cross-sub-vector folds, this prefers numbers over quiet NaNs (and orders `-0.0 < +0.0` across sub-vectors, while WASM's final 128-bit horizontal reduction still follows `f32::min`/`f64::min` operand order on equal `±0.0` ties); on x86 V3 `f32x16`/`f64x8`, lane-wise `min`/`max` folding before `_mm_min_ps`/`_mm_min_pd` can change quiet-NaN or `±0.0` tie results compared to `0.9.33`.

### [0.9.33] - 2026-11-22

#### Added

- `f32x16<T>` supports lane interleave, dual 8×8 and 16×16 matrix transposes, zero-copy signed bitcast references, and packed RGB loads and stores for sixteen pixels (#197, 4be34f89).
- Add concrete W128/W256 V3 delegation for `X64V3VnniToken` across all 34 backend, conversion, and bitcast traits plus `F32ScalarBackend`/`F64ScalarBackend`, `F32x8FromHalves`, and `SimdTypes`, available outside `feature = "avx512"` (#161, #199, 0b933aee).
- Add checked scalar and SIMD integer, half-precision, reciprocal, and reciprocal-square-root operations that report the violated input contract and every rejected lane (#200, 39520f74).

#### Changed

- Require matching `archmage = "0.9.33"`.
- Replace verbatim AVX-512 narrow forwarding with crate-private concrete-impl delegation macros (`x86_v4_f32_delegated.rs`, `x86_v3_delegated.rs`), reducing complete `x86_64` generated backend source from `43,767` to `37,827` lines while preserving all concrete impls, AVX-512VL overrides, and assembly (#198, 55f48029, 0b933aee).
- Use hardware square root for scalar vectors where std or compile-time target features provide it (#152, #200, 39520f74).
- Use single-instruction hardware rounding (`floor`, `ceil`, `trunc`, `round_ties_even` via `roundss`/`roundsd`, `frint*`, `f32.floor`/etc.) and IEEE `minimum`/`maximum` in `magetypes::scalar` and `ScalarToken` across both `no_std` and `std` whenever compile-time target features provide them (#206, 22e6b307).
- Compute the generic f32 cube-root seed in registers with exact integer division by three (#162, #200, 39520f74).
- Optimize wide NEON W256/W512 load/store paths to emit 128-bit chunked `ldp`/`stp` pairs, add WASM/Scalar `recip_with` short-circuit with integer masking, and tighten anchored `exp2_lowp`/`pow_lowp` cubic error by `55.4×` (#202, 443fa386).
- Eliminate `ScalarToken` codegen bloat and spurious panic paths across `magetypes` (`f32x16` transpose `41.4×` smaller, RGB deinterleave `29.7×`, `f32x8` RGB load/store `20.4×`, `scalar_sqrt` `50–78.7×`, `rsqrt_with` up to `22.4×`, `round` `11×`, `u8x32::bitmask` `16.3×`, plus `exp2`/`pow` scalar shrinks) with zero public API changes and zero AVX2/AVX-512 regressions (#204, 02d136b0).

#### Fixed

- Preserve the upper bound for finite nonzero division results in SIMD `Nr1Ceil + AllFloats`. Normal estimate lanes bypass division when the whole vector is in range (#195, #200, 39520f74).
- Make `f32x1::clamp` follow the scalar SIMD comparison order for reversed or NaN bounds (#200, 39520f74).
- Planned: make `w512` non-default in magetypes; users who need 512-bit types add `features = ["w512"]`.
- Rebuild vectors under the target token (`from_array_t` or `from_raw_t`) instead of `cast::Upcast` and `cast::Downcast` — remove both traits and the `cast` module in 0.10 (deprecated since 0.9.30, never implemented; b1b2ff67).

### [0.9.32] - 2026-11-20

#### Added

- Add const-configured `magetypes::numerics::{IntConvert, HalfConvert, RecipOptions, ExtremaOptions}` (with distinct per-family encoding tags) for register operations and scalar tails. The new `u16` conversion accepts nearest-even or truncating policies with explicit saturation bounds. Add binary16 and bfloat16 register conversions, unsigned `u32` widening and narrowing, `trunc`, and fused and relaxed multiply-negate-add (41913c59).
- Add exact raw `u16` loads for generic `f32x4`, `f32x8` and `f32x16`, `load_rgb_u16_t` at widths 4 and 8, and bit-preserving RGBA alpha operations at all three widths (41913c59).
- Add width-polymorphic `load_rgba_u8_t` and `store_rgba_u8[_with](..., out)` for `f32x4`, `f32x8` and `f32x16`. Add `f32x16` RGBA block operations and use native SIMD shuffles for `f32x4` transpose and WASM128 RGB deinterleave (41913c59).
- Add `minimum` / `maximum` (IEEE 754-2019 `NaN`-propagating) and `min_fast` / `max_fast` (single-instruction, `NaN`/signed-zero-agnostic) alongside the existing `min` / `max` across `f32x4`, `f32x8`, `f32x16`, `f64x2`, `f64x4`, `f64x8` (and `f32x1` / `f64x1`; `f64x1` also gains `min`, `max`, `clamp`, and `reduce_*`) (#156, 41913c59):
  - `min` / `max`: now return the numeric operand over a quiet `NaN`, like `f32::min` / `f32::max` (`f64::min` / `f64::max`), on all backends (see Fixed); signalling `NaN` is unspecified per backend; scalar tails use `a.min(b)` / `a.max(b)`.
  - `minimum` / `maximum`: IEEE 754-2019 conformant (`NaN`-propagating to quiet `NaN`, strictly ordering `-0.0 < +0.0`); scalar tails use `magetypes::scalar::{minimum_f32, maximum_f32, minimum_f64, maximum_f64}`.
  - `min_fast` / `max_fast`: fastest single-instruction lane-wise operation per platform ignoring `NaN` and signed-zero ordering (`vminps`/`vminpd` on x86, `vminnmq` on NEON, `f32x4.pmin`/`f64x2.pmin` or `relaxed_min` with `relaxed-simd` on WASM, compare+select on `ScalarToken`); scalar tails use `magetypes::scalar::{min_fast_f32, max_fast_f32, min_fast_f64, max_fast_f64}`.
- Add a flat `magetypes::scalar` module with `#![no_std]` portable helpers (`minimum_f{32,64}`, `maximum_f{32,64}`, ties-to-even `round_f{32,64}`, `floor_f{32,64}`, `ceil_f{32,64}`, `sqrt_f{32,64}`, `mul_add_fused_f{32,64}`, `mul_sub_fused_f{32,64}`) and token-matched 1-instruction helpers (`F32ScalarBackend` / `F64ScalarBackend` supertraits: `min_fast_f{32,64}`, `max_fast_f{32,64}`, `clamp_f{32,64}`, `mul_add_relaxed_f{32,64}`, `mul_sub_relaxed_f{32,64}`, `to_i32`, `to_i32_fast`), with `archmage::IntoConcreteToken` as a supertrait on the sealed scalar backend traits (41913c59, 35eb67f6).
- Add unchecked in-range truncation `to_i32_fast` on `f32x4`, `f32x8`, and `f32x16` (plus `f32x1::to_i32_fast`, `magetypes::scalar::to_i32_fast`, and `convert_f32_to_i32_fast` on `F32x4Convert`, `F32x8Convert`, and `F32x16Convert`), omitting x86 saturation fixups and using `i32x4.relaxed_trunc_f32x4_s` on `Wasm128Token` when compiled with `relaxed-simd` (#158, 41913c59).
- Add `deinterleave_3ch`, `interleave_3ch`, `load_rgb_u8_t` and destination-buffer `store_rgb_u8[_with]` for `f32x4` and `f32x8` across x86, NEON, WASM SIMD128 and scalar (#169, 41913c59).
- Add `load_padded_t(token, slice, pad)` and `store_prefix(out)` across all 30 generic vector types (`f32x4`..`u64x8`) for branchless single-vector remainder handling paired with `partition_slice_t` / `partition_slice_mut_t` (41913c59).
- Add `pub fn token(self) -> T` across all 30 generic vector types (`f32x4`..`u64x8`) to recover the capability token proof carried inside a vector without passing a separate token argument (41913c59).

#### Deprecated

- Deprecate width-numbered `f32x{4,8}::{load_{4,8}_rgba_u8, load_{4,8}_rgba_u8_t, store_{4,8}_rgba_u8}` and `F32x{4,8}Backend::store_rgba_bytes` in favor of width-polymorphic `load_rgba_u8_t` and destination-buffer `store_rgba_u8(..., out)` (41913c59).

#### Fixed

- `min` and `max` on float vectors (`f32x{4,8,16}`, `f64x{2,4,8}`) now return the numeric operand when the other is a quiet `NaN`, like Rust `f32::min`/`f64::min`, on every backend (x86 and `ScalarToken`'s W512 float `min`/`max` returned the second operand; NEON and WASM propagated `NaN`). Signalling `NaN` handling is unspecified and differs by backend, as Rust leaves it: NEON and AVX-512 `f32` (`vrangeps`) return a quiet `NaN`, while x86 V3, AVX-512 `f64`, WASM and `ScalarToken` return the numeric operand. Cost: on x86 V3 `min`/`max` go from one `minps`/`minpd`/`maxps`/`maxpd` to that op plus an unordered compare and a blend (3 instructions); on AVX-512 `f32` one `vrangeps` handles quiet `NaN` in 1 instruction; on NEON one `vminq`/`vmaxq` becomes one `vminnmq`/`vmaxnmq` (1 instruction, the same lowering as `min_fast`/`max_fast`). `min_fast`/`max_fast` keep the single-instruction cost on x86 V3. Not benchmarked (41913c59).
- `log2_midp`, `ln_midp`, `log10_midp`, `log2_midp_precise`, `exp2_midp`, `exp2_lowp`, `exp_midp`, `exp_lowp`, `pow_midp`, and `sigmoid_midp` now preserve quiet `NaN` inputs across all backends while keeping 1-instruction per-bound clamping in `exp2_midp` / `exp2_lowp` (41913c59, 98e6e12d).
- `silu_midp(-inf)` now returns `-0.0` (matching large finite negative inputs) instead of `NaN` from `(-inf) * 0.0`; adds one splat+compare+select per call (small constant-factor cost, not benchmarked; 98e6e12d).

#### Changed

- Depend on `archmage = "0.9.32"` (294ebd26).
- Float `clamp` (`f32x{4,8,16}`, `f64x{2,4,8}`, and newly added `f64x1::clamp`) is `min_fast(max_fast(self, lo), hi)`, two instructions on native backends; x86 output is bit-identical to 0.9.31. A quiet `NaN` lane becomes `lo` on x86, NEON, strict WASM, and `ScalarToken` (0.9.31 propagated `NaN` on NEON and WASM); a signalling `NaN` lane and WASM `relaxed-simd` `NaN` lanes are unspecified per backend. `NaN` bounds and `lo > hi` give an unspecified lane and never panic; `f32::clamp` differs on both counts, so scalar tails use `magetypes::scalar::clamp_f32` / `clamp_f64`. Existing `f32x1::clamp` keeps `f32::clamp` semantics (41913c59).
- NEON `bitmask` lowering rewritten from per-lane extracts to weighted-lane reductions on the wider integer and float vector types (two-lane types keep extraction; generator and generated code together). Measured neutral through the public API on Apple M4 Pro — `i32x4` +0.1%, `i16x8` -4.2%, `u8x16` +1.9% (`benchmarks/neon_bitmask_apple-m4-pro_2026-09-08.md`); isolated raw-NEON microbenchmarks showed up to 1.94x but do not reproduce through the generic types, so this is a code-shape change, not a perf win (e93e6898).
- Clarify positive-normal domain documentation on `rcp_approx_portable` and `rsqrt_approx_portable` and unconditional zero masking in `pow_lowp`. Flat `magetypes` transcendental approximations keep their arithmetic and are not deprecated (41913c59).

### [0.9.31] - 2026-11-07

Stable `0.9.31` includes both published betas and the follow-up fixes below.
The `0.9.31-beta.1` entries cover changes since `0.9.30`, and the
`0.9.31-beta.2` entries cover changes since `0.9.31-beta.1`. The earlier
`0.9.31-beta` version was prepared but never published.

#### Changed

- Float negation now flips exactly the sign bit on every backend. On x86, `-(+0.0)` now returns `-0.0`; NaN signs flip while payloads and signalling bits are preserved instead of passing through subtraction (c50ee7e4; #135).

- Float `simd_ne` now uses unordered inequality on every backend, matching Rust `!=`. NaN lanes on x86 V3 and delegated V4/V4x widths now return true masks instead of false; integer comparisons are unchanged (4478ac5b; #130).

- Graduate the beta vector APIs and explicit fused/relaxed multiply-add names to stable. Existing `mul_add`/`mul_sub` remain deprecated with their previous behavior; default features and constructor signatures are unchanged.

### [0.9.31-beta.2] - 2026-10-25

#### Added

- `mul_add_relaxed`/`mul_sub_relaxed` (backend-dependent rounding, the previous `mul_add`/`mul_sub` behavior) and `mul_add_fused`/`mul_sub_fused` (one rounding everywhere, the same operation as `mul_add_portable`/`mul_sub_portable`, which stay) on every float vector type and on `f32x1`/`f64x1` (#138).
- rustdoc search aliases `fma`/`fmadd`/`fmla` on `mul_add_fused` and `fms`/`fmsub`/`fmls` on `mul_sub_fused` (e90c03a9).

#### Deprecated

- `mul_add`/`mul_sub`, so that backend-dependent rounding is an explicit choice: use `mul_add_relaxed` for the previous behavior or `mul_add_fused` for one rounding. In 0.11 they return as the fused operations (queued above) (#138).

#### Changed

- Relaxed-SIMD WASM `mul_add_fused`/`mul_sub_fused` (and `_portable`) use the engine's relaxed madd when a cached probe, evaluated once per element type, shows that it rounds once; engines that round twice keep the software path. The relaxed-SIMD specification fixes that choice per engine, and V8 made the same choice in every tier. Results are unchanged. With wasmtime 40 on a Ryzen 9 9950X3D, a fusing engine runs f32x4 in 0.08–0.15× and f64x2 in 0.15–0.18× of the software path's time; engines that round twice measured the same as before (4042687c).
- The runtime-checked f64 hardware path takes two lanes per call, operands and results in registers: f64x2 0.36–0.53×, f64x4 streams 0.62–0.67×, f64x8 0.75–0.84× the previous time on a Core Ultra 7 265K; single lanes, f64x4 chains and V3 callers unchanged (647f2d3d).
- Scalar-backend f64 `mul_add_portable`/`mul_sub_portable` on x86_64 with `std` now check archmage's cached V3 token once per call and use the FMA instruction per lane when the CPU has it: 0.09–0.43× the software path's time on a Ryzen 9 7900X and a Core Ultra 7 265K, faster than std's `mul_add`; about 1.0× on a simulated CPU without FMA. no_std builds reach the FMA instruction through a compile-time token (V3 or NEON target features) instead of software. Results are unchanged (eae93cb0).
- Software `mul_add_portable`/`mul_sub_portable` (the scalar backend without a compile-time FMA guarantee, and WASM f64) run over whole lane arrays without a branch per lane, so they vectorize: f32 rounds once through f64, f64 uses a double-double product, and the rare halfway or out-of-range lanes take an exact per-lane path. Results are unchanged. Interleaved on a Ryzen 9 7900X and a Core Ultra 7 265K, vector shapes take 0.14–0.70× the previous time; on WASM, f64 vectors take 0.34–0.45×. magetypes no longer depends on libm: the exact f64 FMA is ported from libm 0.2.16 (MIT) (06291ec2).

#### Fixed

- No warnings on wasm32 from the generated WASM backend (`<< 0` in bitmasks, parenthesized innermost `wrapping_add` arguments) or on i686/armv7/thumbv7em (storage helper only the native backends call) (5f547440).

### [0.9.31-beta.1] - 2026-10-13

#### Changed

- Use the matching archmage beta so vector token types interoperate with its unified macros. Constructor signatures remain unchanged (72910a29).

#### Added

- Complete the 128-/256-bit integer and `f64` backend, conversion, and bitcast trait implementations for `X64V4Token`, `X64V4xToken`, and `Avx512Fp16Token` under `avx512`, delegating to V3. These 90 additional implementations let generic kernels accept the stronger tokens without changing existing method signatures (dea3a461).

#### Fixed

- Correct portable f32 multiply-add/subtract subnormal rounding on all software backends using f64/TwoSum/round-to-odd, including WASM, no-FMA x86 and ARMv7. Portable f64 calls libm's integer implementation directly, avoiding its runtime CPU dispatcher and unsupported CPUID under Miri. Libm is pinned for this internal API; its other dependents are not forced onto software. Scalar hardware lowering is selected only by compile-time guarantees (std AArch64 NEON/x86 FMA). Native vector FMA and bare scalar/strict-WASM multiply-add remain unchanged; relaxed WASM keeps the engine's madd instruction (5dd1c917).
- Enforce portable expected bits with an independent exact-rational corpus across widths, add/subtract, signed zeros, subnormals, cancellation and overflow. CI covers std/no_std native and cross targets, strict/relaxed WASM and Miri; NaN payload/sign remain unspecified (5dd1c917, 33093d1b).
- W512 scalar generation uses the same explicit lane expressions as W128/W256 to avoid extra array copies around portable FMA calls (9e462e61).

### [0.9.30] - 2026-10-07

#### Added

- Add magetypes inherent methods such as `splat_t(token, value)`, `zero_t(token)`, and `load_t(token, data)` across token-taking constructors, conversions, slice helpers, and single-lane scalar types. The `_t` methods hold the implementations; existing names retain their signatures as deprecated forwarders (772ef504, d53d425d).
- Add raw-register interop to every native-backend vector type: `raw()` returns the platform register, `from_raw_t(token, raw)` wraps one for a caller that holds a token (generic code included), and `from_raw(raw)` takes no token and wraps one inside a matching or stronger target-feature context that rustc checks. That covers all NEON and WASM types, all AVX-512 types (`X64V4Token`, `X64V4xToken`) and the x86 V3 128- and 256-bit types, which already had `raw()`. The x86 platform names 0.9.29 shipped (`from_m128`, `from_m128d`, `from_m128i`, `from_m256`, `from_m256d`, `from_m256i`) are deprecated forwarders to `from_raw_t`, removed in 0.10. The platform names 0.9.27 removed with the concrete types (NEON, WASM, AVX-512) do not come back: the one published crate that used them, jxl-encoder-simd 0.3.0, does not build on those targets without changes of its own, and it is ours to migrate. No type has a `_t` twin of a platform name (772ef504, #125).
- The [constructor inventory](docs/constructors/README.md) lists the old and new signature, bounds and platform gates of every token-taking constructor for all 40 vector types (e619c59a).
- Add `mul_add_portable` and `mul_sub_portable` to every float vector type and to `f32x1`/`f64x1`: one rounding on every backend, the same result as `f32::mul_add`/`f64::mul_add` apart from NaN payload and sign. x86 v3/v4 and NEON use FMA, the same instruction as `mul_add`; so do the scalar backend and `f32x1`/`f64x1` when the CPU has FMA (always on AArch64; on x86-64 through `X64V3Token::summon()`, a constant with `-Ctarget-cpu` from Haswell/Zen 1 on), where they cost the same as `mul_add` ([record](benchmarks/fma_scalar_backend_2026-10-07.md), #125). Without hardware FMA they fuse in software, WASM included (relaxed madd may round twice), at 2.7–29.5× the time of `a * b + c` on the scalar backend and 8.2–24× under wasmtime ([#116](https://github.com/imazen/archmage/issues/116); 66986145; [benchmark](benchmarks/mul_add_portable_zen5-m4pro_2026-10-05.md), [WASM](benchmarks/mul_add_wasm_wasmtime_zen5-9950x3d_2026-10-05.md)).
- Add bounds-safe AVX-512 gather and scatter to `u32x16`, `i32x16` and `f32x16` with `X64V4Token`, indexed by a `u32x16`: `gather_wrapping` reads a power-of-two table with wrapping indices, `gather_or` reads a slice and leaves out-of-range lanes at a fallback, and `scatter_select` writes enabled, in-range lanes. None of them panics; there are no versions for other widths or backends ([guide](docs/site/content/magetypes/memory/gather-scatter.md); e3543634). Their docs and the guide name each intrinsic they use and link to Intel's entry for it; the guide and `simd_storage.rs` quote Intel's description and pseudocode (5b5fd7a9).

#### Deprecated

- Deprecate legacy token-taking constructor and helper names in favor of `_t(token, ...)`, preserving argument order and signatures. Builds using `deny(deprecated)` or `deny(warnings)` must migrate those calls or allow the warnings. `_t` remains supported in the planned 0.10 transition; native NEON names already ending in `_t` and feature-context `from_raw(raw)` are not deprecated (d53d425d).
- Deprecate `cast::Upcast` and `cast::Downcast`. Nothing has ever implemented either: a generic vector carries its token, so moving one to another context means rebuilding it with that context's token, `from_array_t(token, v.to_array())` for any vector or `from_raw_t(token, v.raw())` on native backends. Width changes use `low()`, `high()`, `split()` and `from_halves_t()` (b1b2ff67).

#### Changed

- magetypes keeps all of its `unsafe` in one module, `simd_storage.rs`, and denies `unsafe_code` everywhere else; the `TokenStorage` impls there check each wrapper's layout at compile time. Generated code is unchanged on x86_64, aarch64 and wasm32, except that four V3 128-bit pairwise-widen-add kernels name the two operands of their final add in the other order: same instructions, same results (7e49ccac).
- On WASM built with `relaxed-simd`, `mul_add` and `mul_sub` use the engine's relaxed madd, which may round once or twice; 0.9.29 multiplied and then added. There is no runtime probe. Under wasmtime it takes 0.96–1.06× the time of `a * b + c` ([#116](https://github.com/imazen/archmage/issues/116); 11a35a8b, 66986145). The generic transcendentals use `mul_add`, so in relaxed builds their last bits can differ from 0.9.29. Every other backend keeps the 0.9.29 contract: one rounding with hardware FMA (x86 v3/v4, NEON), multiply then add on the scalar backend and strict WASM.
- The `mul_add` documentation and the ISA quirks page state what each multiply-add form costs on each backend: with hardware FMA, `mul_add` takes 24–38% less time than `a * b + c` in dependency chains and about the same in streams (d652f728, ea6e5e75).
- The transcendental docs state accuracy measured over every f32 input instead of sampled estimates. midp: `log2`, `ln` and `log10` at most 4.5 ULP, `cbrt` 3.2, `exp2` 1.9 below x = 127.5 and 134.1 above it, `exp` and `pow` growing with the exponent. lowp: `exp2`, `exp` and `pow` within 0.56% relative error, `log2`, `ln` and `log10` within 8.5e-6 absolute error ([record](benchmarks/transcendental_precision_2026-10-05.md); eeb58da8, 2819d03d).
- `all_true` and `any_true` test each lane's sign bit on every backend and width, as their documentation always said. In 0.9.29, AVX-512, NEON and WASM tested for nonzero lanes (NEON `u32x4` for all-ones), and x86 V3 `i16`/`u16` vectors tested the sign bit of every byte. Comparison masks give the same results as before; other inputs can change, for example a lane holding `1` is now false (050e25c1, 8014e94a).
- On WASM, `to_u8` and the RGBA stores use native rounding, saturating conversion and narrowing instead of the scalar default. Results are unchanged (050e25c1).
- The published magetypes crate no longer includes tests, benches or examples: 245 KiB instead of 0.9.29's 393 KiB (877a3e61).

#### Fixed

- On AVX-512, the f32 block operations ran the scalar default instead of native code ([#60](https://github.com/imazen/archmage/issues/60)). `to_u8` (both widths) and `f32x4::store_4_rgba_u8` now narrow with `vpmovusdb`, and the rest use the AVX2 implementations; results are unchanged. On Zen 5, `f32x8::to_u8` took 118 ns per 4096 values instead of 6,042 ns, and `store_8_rgba_u8` 113 ns per 1024 pixels instead of 8,273 ns ([benchmark](benchmarks/pixel_pack_zen5-9950x3d_2026-10-03.md); 3999a29d, 2bc19d85).
- On x86 V3 (AVX2), `to_u8` and `store_*_rgba_u8` returned 0 for `+inf` and for values at or above 2^31; they now saturate to 255 like the other backends, and NaN still gives 0. The clamp makes these calls take 1.25–1.6× as long as the 0.9.29 form ([benchmark](benchmarks/pixel_pack_zen5-9950x3d_2026-10-03.md); ff9e0a50).
- `exp2_lowp` clamped its input to 126, so every x in [126, 128) returned 2^126, up to 75% low; `exp_lowp` and `pow_lowp` inherited it. The clamp is now 127.99: at most 0.56% relative error below it and 1.23% above, at the same speed (64ae008f).
- `cbrt_midp_precise` returned NaN, or +inf for a few inputs, for every input from 1.1342859e38 up. It now covers the whole f32 range at 3.2 ULP and takes 15–17% longer with AVX2, 8–9% on the scalar backend. `cbrt_midp` and `cbrt_lowp` keep their speed and document that above `f32::MAX / 3` they return NaN, or ±inf near the limit; every fix measured 8–47% slower (2f856d2c, 96f85cd8).
- The package includes the MIT and Apache-2.0 license texts (683bef73).
- The docs of `log2_midp_precise`, `ln_midp_precise`, `log10_midp_precise` and `pow_midp_precise` promised subnormal handling that they do not have: each is its plain `_midp` form, so `log2_midp_precise(1e-42)` returns about -127 (true -139.5). The docs now say so; only `cbrt_midp_precise` handles subnormal inputs. Behavior is unchanged (780e205c).

## Workspace

### [Unreleased]

#### QUEUED BREAKING CHANGES

(none)

### [0.9.34-beta.1] - 2027-01-02

#### Added

- Add `--std-highp-fma` CI codegen witness in `xtask/magemath_codegen.py` and `.github/workflows/ci.yml` enforcing inline hardware FMA and zero `libm::fma`/`call_mut`/`___simd_inner_*` calls on `std` x86_64 `Highp` `powf` scalar and slice-tail entry points (#243, #249).
- Expand behavioral and regression tests across `archmage`, `archmage-macros`, `magetypes`, `magemath`, and `xtask`, and tighten loose test assertions (#238, #240).
- Add `assets/icon.svg`, adaptive Viridian spec plate, green-only badges, and zero-noise QA (`codecov.yml` `comment: false`, `codeql.yml`, `scorecard.yml`) (#247).
- Add `aarch64-be` cross-compilation CI job (`aarch64_be-unknown-linux-gnu`) verifying big-endian scalar routing (#258).

#### Changed

- Refresh stdarch intrinsics metadata for Rust `1.100.1` (#242) and Rust `1.101.0` (#255).
- Split `xtask/src/main.rs` into focused command modules, retire the legacy CSV intrinsic regex scanner in favor of `rustc` + targeted AST soundness guards, remove obsolete `just parity` / `xtask parity` (`f9842f1b`), and unify backend trait and scalar/NEON/WASM/x86 emitter code generation (#214, #216, #217, #229, #232–#237).
- Teach `xtask generate` (`strip_readme_for_crates`) to strip inline H1 badges and `<!-- crates.io:skip-start -->`..`<!-- crates.io:skip-end -->` blocks when rendering `README.crates.md`.
- Update package and documentation install examples to `0.9.34-beta.1` / `magemath 0.1.2-beta.1`.

#### Fixed

- Resolve remaining nightly `clippy::unnecessary_to_owned` warnings in `xtask/src/registry.rs` (#222, #248).

### [0.9.33] - 2026-11-22

#### Added

- Add 512-pattern regression coverage for 256-bit integer `all_true`/`any_true` reductions across NEON, WASM128, x86, and scalar (#196, 7894b86c).
- Add generation-time audit and completeness checks for concrete delegation macros and include narrow delegation in `xtask` `COMPILE_BUDGETS` (#198, 55f48029).
- Add unfused relaxed-SIMD WASM (`-W relaxed-simd-deterministic=n -C cranelift-has-fma=false`) contract coverage in CI (#202, 443fa386).
- Generate `src/tokens/generated/into_concrete.rs` from `token-registry.toml` via `xtask`, enforce strict feature-subset validation on registry parent edges, and simplify `xtask`/workspace token dispatchers (#205, 9f954003, 4bd1b8dd).
- Allow strict instruction-count reductions (`len(new) < len(old)`) in `xtask/codegen.py` for reviewed scalar `f32` FMA shrinks (#204, 02d136b0).
- Add versioned, cost-table-scored, LLVM-resilient `xtask/magemath_codegen.py` guardrails (`234` probes across `x86_64`, `aarch64`, `wasm32`, `wasm32_relaxed`, and `i686` in `xtask/codegen_baselines/magemath_v1.json`) and `magemath/benches/transcendentals.rs` (#207, 8b38a1eb).
- Add caller-width, `SimdMath` vs slice, and WASM `BitExact` guidance across `docs/PERFORMANCE.md`, `magemath/README.md`, and the site docs (#209, cb55badf).

#### Changed

- Update package and documentation install examples to `0.9.33` / `magemath 0.1.1`.

### [0.9.32] - 2026-11-19

#### Added

- Add `tests/zen-patterns/` consumer pattern suites split into `released` (`published` 0.9.31 vs workspace `candidate`) and `unreleased` (`just zen-patterns-check`).
- Wire `magemath` (`0.1.0`) into `apidoc` public API snapshots, `xtask` Miri contract runs, warning sweep, package license/packaging checks, and CI.

#### Changed

- Update package and documentation install examples to `0.9.32` and add Cargo `1.100.0` build-dir support across CI and verification harnesses.

### [0.9.31] - 2026-11-07

Stable `0.9.31` includes both published betas and the follow-up fixes below.
The `0.9.31-beta.1` entries cover changes since `0.9.30`, and the
`0.9.31-beta.2` entries cover changes since `0.9.31-beta.1`. The earlier
`0.9.31-beta` version was prepared but never published.

#### Changed

- Update package and website installation examples to stable 0.9.31.
- Validate semver against both 0.9.30 and beta.2, and verify 34 downstream consumer graphs compile candidate Archmage, including 27 compiling candidate Magetypes. See `docs/DOWNSTREAM-COMPATIBILITY.md` for compile-only scope and exclusions (54156c9e).
- Enforce exact inequality and negation contracts on native ARM and WASM as well as x86 (8794ff94).

### [0.9.31-beta.2] - 2026-10-25

#### Added

- Preserve the self-contained, free-function-only [artisanal dispatch prototype](experiments/artisanal-dispatch/README.md) on main, with its proof/tier layer, audit, expansion and assembly evidence, and native CI checks. Its independent unpublished workspace adds no dependencies or exports to release crates (8416f708).
- `xtask/warning_sweep.py` (`just warnings`) runs clippy over 24 target/feature/CPU configurations (five `optin-*`, below); the `warning-sweep` CI job requires it to report nothing. `tests/clippy-consumer` invokes every macro shape under the lints downstream crates commonly enable (pedantic, `missing_docs`, `unreachable_pub`, `rust_2018_idioms`, …) (56e12020, e0f6a7be, 7964e1cd).
- Tests, benches, examples and xtask are warning-free on every swept configuration (1e47a3f7).
- `missing_debug_implementations` joins the opt-in lint set; the hidden `bypass_adversarial::BypassAdversarialProofs` marker derives `Debug, Clone, Copy`.
- A weekly `nightly-lints` workflow runs the warning sweep on the nightly toolchain and reports failures as a `nightly-lints` issue, ahead of new lints reaching stable.
- The library crates are clean under the allow-by-default rustc lints a downstream crate may pass through `RUSTFLAGS` (which reach path dependencies): `unused_qualifications`, `trivial_casts`/`trivial_numeric_casts`, `unreachable_pub`, `rust_2018_idioms` and others; previously about 1,900 warnings, mostly in generated magetypes code. Generated files have qualified paths shortened to the names they import, and templates emit casts only between different types. Five `optin-*` warning-sweep configurations keep it that way (6b904214, 83a41b21, 2fb0463d).

### [0.9.31-beta.1] - 2026-10-13

#### Added

- A simplified Path of Attunement on the docs site: kernels, covered helpers, Magetypes vectors and tails, with short legacy-syntax notes (72910a29).
- Side-by-side source and real `cargo expand` output for x86-64, AVX-512, AArch64, and WASM; mobile tabs retain the selected example and scroll it below the controls (4df5f714, eb1d5922, 0d9ef633).
- Compile and reject the unified syntax across architecture/gate combinations, retaining raw expansions and diagnostics; run the precise concrete-impl target-feature check alongside the remaining semver checks (72910a29).
- Enforce the prohibition on hidden CPU detection in single-vector operations while retaining whole-slice f16 dispatch, and test WASM portable arithmetic with std disabled (570bc103, cd7e87f0).

#### Changed

- CI and benchmark macOS coverage now uses ARM64 on `macos-latest`; Windows ARM64 and cross-tested i686 remain required (2ca98915).

#### Fixed

- Validate Rust 1.99 rustdoc format 61 alongside format 60 in the precise target-feature check, retaining rejection of unknown or mixed formats (72910a29).
- Pin cargo-expand 1.0.126 for macrotest's intentionally invalid expansion inputs; retain existing snapshots and independent rejection checks (e4a7719d).
- Create expansion-capture scratch directories on fresh runners so the website expansion check works without a preexisting build tree (ac191f75).

### [0.9.30] - 2026-10-07

#### Added

- Raw expansion snapshots under `tests/expand-raw/`: the macros' own output before cfg evaluation, so every architecture's variant, every feature gate and every diagnostic is visible (the cargo-expand snapshots show only the host's post-cfg view). Written and checked by `archmage-macros/src/raw_snapshots.rs`; `just expand-snapshots` refreshes both sets. New `combinations/*_incant.rs` inputs show the nested-dispatch rewrite calling the covered tier directly with no `summon()`.
- `magetypes/tests/harvest_shapes.rs` compiles every macro signature shape the local consumer crates use: 233 shapes from 2,043 `#[arcane]`/`#[rite]`/`#[autoversion]`/`#[magetypes]` functions in 50 crates, each with placeholder types and a stub body, so a macro change that stops accepting a shape some crate relies on fails here first. Regenerated by `just harvest-shapes ROOT` (`xtask/harvest_shapes.py`) from snapshots of the crates.
- `just ci` ends with a table of every step's wall time, and runs Miri and the no_std gate as background jobs in their own build directories (`target/miri-ci.log`, `target/nostd`): 399 s → 162 s on the same box and load. Three sweeps that are safe lane code join `MIRI_SKIPPED_TESTS` with their retained coverage named (`int_uniform_shift_saturating::scalar_backend`, `precise_reciprocals`, `exp2_lowp_range`); native, SDE and cross-architecture CI still run them.
- `cargo xtask generate` writes expansion snapshots for 40 signature shapes (receivers, wildcards, tuples, generics, bounds, `impl Trait`, placement flags) across `#[arcane]`, `#[rite]`, `#[autoversion]` and `#[magetypes]` under `tests/expand/shapes/`, and the shapes the macros cannot handle under `tests/expand/should-fail/` (#123).
- `archmage-macros/src/lib.rs` holds the macro entry points and their docs; its unit tests moved to `archmage-macros/src/tests.rs` (#123).
- Enforce generated-backend size budgets to detect unintended growth (3999a29d, a97decd1). The AVX-512 tokens' W128/W256 f32 backends are now generated from the `F32x4Backend`/`F32x8Backend` definitions (`xtask/src/simd_types/v4_delegation_gen.rs`), so a trait method cannot be left to its scalar default body for those tokens; that replaces the hand-written `x86_v4_f32_delegated.rs`, its `validate` check and its private `V4Proof` trait. The three AVX-512VL pixel-packing helpers stay hand-written in `x86_v4_f32_overrides.rs` (#125).
- Add tokenful/tokenless calling-convention fixtures on x86, ARM/QEMU, and WASM/Wasmtime (c766c238, 595d13e0).
- Record [native compilation checks for 23 published consumer libraries](docs/DOWNSTREAM-COMPATIBILITY.md), including optional SIMD feature checks; this audit does not establish ARM/WASM consumer compatibility or runtime equivalence (5bfae758, aac61604).
- Record [generic-vs-intrinsic codegen and compile-cost measurements](benchmarks/magetypes_vs_intrinsics_r5900xt_2026-09-08.md) (1a0ea59a).
- Record [magetypes cold-build time against 0.9.29](benchmarks/magetypes_compile_zen5-9950x3d_2026-10-03.md): 3.6–6.7% longer, about 40–60 ms on a Ryzen 9 9950X3D, measured with the new `benchmarks/magetypes_compile_perf.py` harness (ee27ecc7; moved beside its results in #125).
- `magetypes/benches/mul_add_cost.rs` times `a * b + c`, `mul_add` and `mul_add_portable` on each backend, in a streaming loop and in a dependency chain (97730e5c, ca30e564).
- `xtask soundness` keeps magetypes' hand-written `unsafe` in `simd_storage.rs`: it rejects `unsafe` blocks elsewhere (outside the generated backend impls) and gather/scatter intrinsics anywhere else, so every gather/scatter lane offset is bounded against the borrowed slice in that one file (e3543634, 3fb0c910).
- `cargo xtask validate` fails when archmage-macros or magetypes lacks a license text or its copy differs from the root file (683bef73).
- Exercise tests for the NEON dotprod, fp16 and fhm intrinsics and the AVX-512 FP16 intrinsics, which became stable in Rust 1.94 and 1.98; CI runs the suite under Intel SDE's Sapphire Rapids model, the only lane where `Avx512Fp16Token` summons (916be548).
- `cargo xtask <command>` works: the repository defines the alias its docs use (d98d2b43).
- The guide explains the safety model of [archmage](docs/site/content/archmage/concepts/safety.md) and [magetypes](docs/site/content/magetypes/safety.md): how safe code gets a token, the one `unsafe` block in each `#[arcane]` expansion, magetypes' single `unsafe` module, the known limits and the checks. Both crate docs and READMEs link it (8e2b8710).

#### Fixed

- The Miri CI job runs on `nightly-2026-10-06`: zerocopy 0.8.61 calls `align_of_val_raw` under `cfg(miri)`, stable from Rust 1.99, which the old `nightly-2026-02-03` pin rejected (E0658) (02bc075f). The pin lives in `xtask/miri-nightly.txt`, which `cargo xtask miri`, `just ci` and `just miri-tokens` read too, so a local run uses the toolchain CI uses.
- The intrinsic database and browser listed the FHM `vfmlal*`/`vfmlsl*` intrinsics under `Arm64V2Token`; they also need `fhm`, so `Arm64V3Token`. The extractor now reads `cfg_attr` target features (1ed03ff1).

#### Changed

- The archmage and magetypes READMEs open with what each crate does, run their examples, add a direct-intrinsics example, Limits and (magetypes) What's included sections, and move release history to the migration guide (56d2dfb7).
- The READMEs put the first example ahead of its explanation, show features in a table with the `avx512` forwarding lines, and link to the guide for detail (724e9e03).
- The READMEs write the AVX-512 tier as `v4(cfg(avx512))` and show the `avx512` feature your crate needs for it. The AVX-512 guide page recommends the explicit form (47068cd4).
- The READMEs state the `<name>_<tier>` naming rule and show how each macro's functions are called. The `incant!` guide page gains a tested example of a hand-written `_v3` variant beside generated ones (e637cb03).
- The AVX-512 guide page says what the `v4` context changes for `f32x8` code, from assembly inspection recorded in `benchmarks/v4_context_asm_2026-10-06.md` (463ad6a2).
- The READMEs and the AVX-512 page say that `f32x4` and `f32x8` on the V4 tokens lack transcendentals, integer conversions and raw interop (463ad6a2).
- The magetypes README demos AVX-512 with an `f32x16` kernel under Features, and its quick start lists `v3, neon, wasm128, scalar` (d71523ba).
- The READMEs and the polyfills guide page say what polyfills cost, from assembly inspection recorded in `benchmarks/polyfill_asm_2026-10-06.md` (d71523ba).
- The polyfills guide page and the magetypes README report timings of polyfilled kernels on a Neoverse-N1, an Apple M4 Pro and Zen 5, recorded in `benchmarks/polyfill_timing_2026-10-06.md` (584c9577).
- `just diff-rs` shows `.rs` changes since the last release tag without generated code or expansion snapshots (584c9577, 3159652a).
- The dispatch-testing page shows the `[dev-dependencies]` entry before its caveats, and the safety pages split their longest sentences (78e1ada3).
- The AVX-512 page states which macros need the caller's `avx512` feature (cae48443).
- The two guide landing pages say what each crate is before their example (dae6f383).
- The integer codegen probe (`xtask/codegen.py --integer-ops`) treats swapped source operands of x86 instructions that commute bit-exactly as equal, like its NEON multiply rule (f287f3b3).
- Miri skips `int_widen_narrow::scalar_backend` and the `fused_arithmetic` binary, about 95% of its work, and the new `cbrt_range` sweep, which took 432 s under Miri on its own and runs only safe code there. `scalar_backend`'s exhaustive loops reach the same `unsafe` bitcast path as `scalar_w512_bitcast_values`, which still runs under Miri; `fused_arithmetic` is safe code only. Native, SDE and cross-arch CI run everything. The local Miri run takes 255–394 s, depending on load (ec9c66b7, d570aa9b, 4d486072, 69061859).
- The publish workflow runs the complete CI matrix at the release commit, as a reusable workflow, and publishes only if every job passed; a missing, skipped or cancelled job fails the gate, except the PR-only codegen comparison (8444c63).
- CI runs `cargo-semver-checks` for archmage and magetypes on every push and in the release gate; the separate PR-only workflow is removed (f209b894).
- `just ci` runs the full `cargo xtask validate` set, the same checks as CI's Validate Token Safety job (f4cd76e6).

Historical entries below describe bundled releases of archmage, archmage-macros,
and magetypes. Their original content is preserved.

### [0.9.29] - 2026-09-07

- Reduce procedural-macro allocation work using shared tier checks, borrowed
  static feature lists, generated feature strings, and reused per-tier preparation.
  Expansion snapshots and 3,155 ISA codegen probes remain unchanged; consumer
  compile-time measurements and limitations are in `docs/PERFORMANCE.md`.
- Derive covered callee tokens with `from_context()` when dispatching inside a
  tokenless `#[rite]` context, with compiler checks for feature coverage.
- Rewrite and consolidate the documentation around complete production SIMD
  call chains and generic kernels; crosslink the official docs and all three crates.

- Make arcane's concrete-token check a shared tier-constant lookup by default,
  and pin archmage-macros exactly to the matching 0.9.29 release.
  This internal protocol requires matching token and macro crates; the new pin
  cannot retroactively constrain older published archmage dependency ranges.

- Add `pairwise_widen_add()` for unsigned byte and halfword vectors at 128/256/512 bits. Each output is the exact widened sum of adjacent inputs. Methods live on the existing source backend traits; no new capability traits are introduced. NEON accumulation can fuse to `UADALP`.

- Consolidate 27 unpublished integer capability traits into the existing source backend traits. Cross-type operations require only their destination backend; byte sums no longer require an `AbsDiff` trait. Existing published conversion traits remain supported.

- Prune unpublished `msub_adjacent` (use `accumulator - a.madd_adjacent(b)`) and W512 i16/u16 reference bitcasts; retain the W512 value casts. Byte reductions document the cost of reducing inside accumulation loops.

#### Added

- **`Token::from_context()` — a safe `#[target_feature]` constructor that makes rustc the arbiter of every token construction ([#87](https://github.com/imazen/archmage/pull/87)).** Inside a `#[target_feature]` region — an `#[arcane]`, `#[rite]` or `#[magetypes]` body — the attribute already *is* the proof, so the call needs no `unsafe`: `let token = X64V3Token::from_context();` in a `#[rite(v3)]` body compiles under `#![forbid(unsafe_code)]`. Generated for all 17 tiers from each one's complete feature list. `forge_token_dangerously()` becomes a deprecated alias with the identical gate, so existing `unsafe { forge_token_dangerously() }` call sites still compile.
  - **What it is for:** stop threading a token through code that has already proved the features. A tokenless `#[rite(v3)]` can materialize one at the point of use; a *recursive* `#[rite]` needs no token parameter in any frame; a closure inside the region inherits the region's features and may construct one too (verified by disassembly that such a closure really is compiled with the features, so this holds even when it is boxed and outlives the region). It does **not** replace backend-trait `self` receivers — those methods are UFCS-reachable from any context, and the soundness scanner enforces the receiver.
  - **Prefer it to `summon().unwrap()` inside a proven region,** which is a latent panic rather than just a wasted check: `testable_dispatch` and `dangerously_disable_token_process_wide()` make `summon()` return `None` on purpose so dispatch can be exercised down the lower tiers, and the `unwrap()` then fires in code that provably has the features and is already executing them. Measured: construction keeps working across a disable, `summon().unwrap()` panics.
  - **The feature gate is free.** `#[inline(always)]` is not permitted on a `#[target_feature]` fn, so this is plain `#[inline]` and LLVM will not inline it into the feature-free functions that call it (`summon()`, the cold detect fns, the extraction methods, `IntoConcreteToken`). It does not need to — the body constructs a ZST and emits no instructions, so the call is dead-code-eliminated instead. Verified with `cargo asm` across five probes, generic and `-C target-cpu=x86-64-v3`: no constructor call survives in any probe, `call` counts are unchanged, every probe is instruction-identical under `-C target-cpu=x86-64-v3` (bare `summon()` is still `mov eax, 1; ret`), and the generic builds move by −2/+0/+1/+0/−1 instructions — branch layout, not work.
  - rustc rejects constructing a stronger token from a weaker context, constructing from no context without `unsafe`, and coercion to a safe function pointer. Features enabled only *globally* (`-C target-feature`, `-C target-cpu=native`) do not count — rustc requires them on the caller's own attribute. Pinned by `tests/from_context.rs` (`#![forbid(unsafe_code)]`) and four `tests/soundness/from_context_*.rs` (driven by `tests/soundness_exploits.rs`) cases.
  - Foreign-architecture stubs get no `from_context()` at all — no `#[target_feature]` context for those features can exist there, so there is nothing for rustc to check; only the deprecated `unsafe fn` alias remains. `ScalarToken::from_context()` is an ungated safe `const fn`, since it asserts no features. The `forge-token-api` feature becomes a backwards-compat no-op: the constructors are always public. That gate had been excluding `tests/token_downcast.rs` from CI entirely; it now runs.

- **magetypes: `impl_pod!` now requires a field-byte total, closing the one `Pod` violation with no backstop.** Padding is invisible to every existing check — a padded type has an ordinary size and alignment, so the call-site asserts all pass, and then `copy`/`cast` reach `transmute_copy`, which reads `size_of::<Dst>()` bytes including the uninitialized padding (Miri: `constructing invalid value: encountered uninitialized memory`). Each registration now declares the sum of its type's field sizes, asserted against `size_of`; for a padded type the honest sum is strictly smaller, so it fails to compile. Eagerly evaluated as a `const _`, not post-monomorphization.

- **magetypes: generated coverage for every backend method with a bare `simd_storage` call.** The helpers' size/alignment asserts are inline `const` blocks in generic functions, so they are evaluated at codegen rather than type-check — a call site nothing instantiates is never checked. Measured with `-Zprint-mono-items` across all 40 test targets: **70 of the 180 host-instantiable backend call sites were never instantiated** (26 `load`, 26 `store`, 18 `reduce_add`), and corrupting `U8x32Backend::load` to read 64 bytes from a 32-byte array compiled cleanly through the whole suite. Not unsound — an uninstantiated function is never emitted, so the failure mode is a compile error deferred to the first caller — but CI was not checking them. `generate_simd_tests` now emits a `load`/`store`/`from_array`/`to_array`/`reduce_add` round-trip for all 30 types on every native token: **0 of 180 unverified**. The 146 ARM/WASM sites are `cfg`'d out on an x86 host and remain unmeasured.

- **Soundness: `#[arcane]`/`#[rite]` now authenticate a tier-trait bound, closing [#99](https://github.com/imazen/archmage/issues/99).** The macros select a tier's `#[target_feature]` list from the trait *name* in the signature, so a downstream crate could declare its own `pub trait HasX64V2 {}`, use it as the token bound, and receive the whole feature set with no token, no sealing and no runtime detection — in ordinary safe code, with no diagnostic. On a CPU without the features that is SIGILL. Verified reachable through `impl Trait`, a generic parameter, a where-clause, and `#[rite]`; concrete tokens were already covered by their tier-tag const.

  The emitted code now re-states each tier trait through an absolute `::archmage::` path, which a local trait cannot shadow, and requires the token value to satisfy it:

  ```rust
  const fn __archmage_assert_tier_trait<__T: ?Sized + ::archmage::HasX64V2>(_: &__T) {}
  __archmage_assert_tier_trait(&token);
  ```

  The tier traits are sealed through `SimdToken`, so only a genuine token of that tier or stronger passes; rustc supplies the diagnostic itself ("implements similarly named trait `HasX64V2`, but not `archmage::HasX64V2`"). A real but *weaker* token is rejected too, closing the trait analogue of the token-aliasing hole. No trait definition changed, so the tier traits stay dyn-compatible and the fix carries no semver break; a `const fn` so it provably has no runtime body, taken by reference so the form works for `impl Trait` in argument position. `#[magetypes]` and `#[autoversion]` inherit it by delegation. Pinned by four cases in `tests/soundness_exploits.rs`; the `token_trait_bound` and `rite/trait_bound` expansion snapshots show the emitted assertion.

- **`cargo xtask validate` now rejects non-portable compile-fail snapshots.** trybuild compares rustc's rendered stderr byte-for-byte, so a case whose diagnostic varies by host or toolchain passes only on the machine that blessed it. The check rejects a committed `.stderr` that names target features, quotes the build configuration's enabled set, embeds an absolute or toolchain path, carries a rustc version (clippy help URLs do), or depends on pointer width, and points the author at `tests/soundness_exploits.rs` — which asserts an error code plus message fragments drawn from our own identifiers rather than rustc prose. Found the hard way: the `from_context` rejection cases were blessed on Linux x86-64, whose note reads "the sse and sse2 target features being enabled in the build configuration", while macOS-Intel renders "the cmpxchg16b, sse, sse2, sse3, sse4.1, and ssse3" for the same code.

- **Soundness scanner: two new structural rules covering the `simd_storage` abstraction.** `unsafe impl Pod` outside `magetypes/src/simd_storage.rs` is rejected (Pod asserts every bit pattern is valid, which would let the byte-cast helpers fabricate a token-bearing wrapper out of arbitrary bytes), and every `unsafe impl TokenStorage` type must be declared `#[repr(C)]` — the trait's contract is "repr(C) pair of a Pod representation and a 1-ZST token", of which only the token half was mechanically checked. Both verified to fire against injected violations.

- **magetypes: width-polyfill `all_true`/`any_true` combine sub-vectors with a vector AND/OR before one reduction** instead of reducing each half and short-circuiting in scalar — fearless_simd's polyfill lesson (via #81), measured +10.2% on a realistic early-false predicate loop over `i8x64` on the v3 `[__m256i; 2]` path (4740 vs 5280 ns, interleaved min-of-400). Applies to the 2x and 4x polyfills of every W512 integer and float type; semantics unchanged (no lane has side effects to short-circuit past), pinned by the existing boolean-reduction suites on all backends.
- **magetypes: `to_i32_saturating()` on the f32 types — uniform f32→i32 conversion, closes [#80](https://github.com/imazen/archmage/issues/80).** Bare `to_i32()` keeps each backend's native single instruction and now documents its divergence (x86 `cvttps` yields the `i32::MIN` sentinel for overflow in both directions AND NaN; NEON/WASM/scalar saturate with NaN→0 — `3e9_f32` was −2147483648 on x86 and +2147483647 everywhere else, silently). The new variant is contracted as Rust scalar `as` semantics on every backend: saturate to `i32::MIN`/`i32::MAX`, NaN→0. Native on NEON/WASM/scalar (their ops already conform); on x86 a 4-op `cvttps` + compare/blend fixup (mask-register form on the native 512-bit V4/V4x impls). Pinned lane-for-lane against `as` on every backend and width by `magetypes/tests/convert_saturating.rs`, which also pins the documented bare-op x86 sentinel so the divergence can't drift. Found via the fearless_simd review (#81; their #134/#167/#348 fixed the same class).

- **magetypes: `recip()`/`rsqrt()` are the working tier — ≤4 ULP AND exact IEEE rails, branchlessly — and `recip_portable`/`rsqrt_portable` are the precise tier; zero new names.** The unreleased exact-everywhere flip fixed #64's NaN rails but cost ~1.9x/~3.6x on Zen-class x86 and silently regressed real zen callers (iwssim uses `.recip()` as a speed idiom). The bare names now keep the fast estimate+Newton lowerings AND contract the rails, via three probe-verified branchless techniques: an FMA-Newton + `cmp_unord`+`blendv` rescue on x86 128/256-bit (the error term is NaN exactly on rail lanes; the raw estimate it rescues to is rail-exact — measured +2.6% recip / +20% rsqrt vs plain Newton, against +21%/+232% for exact division); a one-instruction `VFIXUPIMM` patch on the native AVX-512 512-bit impls (tables silicon-verified; +11.7%); and on NEON, hardware that was designed for this — FRECPS/FRSQRTS special-case `inf·0`, so `recip` was never rail-broken (earlier docs corrected) and `rsqrt` is fixed for free by forming the product inside the fused op (`y·FRSQRTS(a, y·y)`). WASM/scalar and all f64 divide (0 ULP). Subnormal inputs are the one case left unspecified at the working tier — `_portable` covers them (0 ULP, bit-identical). `sigmoid_midp`/`silu_midp` keep exact division internally so saturated lanes stay exactly 0/1. Pins on every backend and width: `precise_reciprocals.rs` (≤4 ULP + rails on bare, 0 ULP + rails on `_portable`).

- **magetypes: `sigmoid_midp()` / `silu_midp()` on `f32x4`/`f32x8`/`f32x16`** ([#64](https://github.com/imazen/archmage/issues/64)): rail-safe NN activations in the generic transcendental layer, built on the now-exact `recip()` — pre-activations at ±100 give clean 0/1 (sigmoid) and −0.0/x (silu) lanes instead of NaN. Guarded by `magetypes/tests/sigmoid_silu.rs` on scalar/x86/NEON/WASM. (817cdd6)
- `recip_x86` bench + `benchmarks/recip_x86_zen5-9950x3d_2026-09-03.md`: the x86 half of the exact-vs-Newton reciprocal measurement the NEON fix deferred. (dec6a46)

- **magetypes: integer widening and saturating narrowing.** `widen_low()` / `widen_high()` on `u8xN`/`i8xN`/`u16xN`/`i16xN` (to `u16`/`i16`/`u32`/`i32`), and `narrow_saturating_i8`/`_u8` on `i16xN` plus `narrow_saturating_i16`/`_u16` on `i32xN`, at all three widths. Widening is one native instruction per half at every tier, in natural lane order. Narrowing is offered **only** in the signed-source shape, because x86 and wasm have no unsigned-source narrowing instruction at all — `packus` clamps its input as `i16`, so a generic `u16 -> u8` saturating narrow would return `0` on x86/wasm and `255` on NEON for every lane above `0x7FFF`; typing the op on `i16xN`/`i32xN` makes that divergence unrepresentable. Truncating narrowing and the rounding narrowing shift stay unexposed (NEON-only as single instructions). Two lane-order traps are handled in the backends rather than by callers: AVX2's `_mm256_pack*` emits `[a.lo, b.lo, a.hi, b.hi]` in 64-bit groups and gets a `_mm256_permute4x64_epi64::<0xD8>` fixup, and `_mm512_pack*` (which scrambles across all four 128-bit lanes) is avoided entirely in favour of the natural-order `VPMOVSWB`/`VPMOVSDW` family plus `_mm512_inserti64x4`. Audit: `docs/CROSS-ISA-INT-PRIMITIVES.md`; measured cost: `benchmarks/int_widen_narrow_apple-m4-pro_2026-09-03.md` (NEON: 2.5-2.9x faster than the array round trip in the compute-shaped `u8 -> u16 -> u32` chain at 16-256 elements, parity at the bandwidth ceiling; a reproducible 1.5-2.2x **regression** in the *scalar* fallback's copy-shaped widening is reported there rather than hidden).

- **magetypes: uniform (runtime-count) shifts on 16/32-bit integers and saturating add/sub on 8/16-bit integers.** `shl_uniform(count)`, `shr_logical_uniform(count)`, `shr_arithmetic_uniform(count)` (signed only) and `saturating_add`/`saturating_sub` at all three widths. Runtime byte shifts are deferred until a concrete consumer needs them; constant byte shifts remain available. The shift count is a runtime `u32` applied identically to every lane — the form a CDEF-style `max(damping - msb(strength), 0)` needs, which otherwise forces one monomorph per reachable shift amount. Out-of-range counts are contracted rather than left to the ISA: `count >= lane_bits` yields zero for `shl`/`shr_logical` and a sign fill for `shr_arithmetic`, on every backend. Saturating add/sub deliberately stops at 16 bits and per-lane variable shift is deliberately absent — x86 has no `_mm*_adds_epi32` at any tier, wasm128 has no 32-bit `*_add_sat`, per-lane 16-bit shift needs AVX-512BW+VL, and wasm has no per-lane variable shift at any width. The full per-tier availability and semantics audit is `docs/CROSS-ISA-INT-PRIMITIVES.md`; measured cost is `benchmarks/int_uniform_shift_apple-m4-pro_2026-09-03.md` (NEON: +13-15 % at 16 lanes, +1.8 % at 4096, nothing measurable from 65536 up, against the shift-by-constant it replaces).

- **magetypes: the 32-bit uniform variable shifts** — `shl_uniform`/`shr_logical_uniform` on `u32xN` and those plus `shr_arithmetic_uniform` on `i32xN`, at 128/256/512-bit widths, the follow-up the 8/16-bit pass named. Same runtime-`u32` count and same out-of-range contract (`count >= 32` → zero / sign fill on every backend); native `PSLLD/PSRLD/PSRAD` with the count in an XMM on x86 (AVX-512F forms on the native 512-bit V4/V4x impls), clamped `vshlq_{s,u}32` on NEON, keep-masked `i32x4/u32x4` shifts on wasm. No 32-bit saturating arithmetic is exposed — it does not exist on x86 or wasm at any tier — and 64-bit stays out deliberately (`sra_epi64` needs AVX-512; audit §2a). Differential coverage extends `int_uniform_shift_saturating.rs` to the 32-bit types on every backend; measured cost on Zen 5 is `benchmarks/int_uniform_shift_zen5-9950x3d_2026-09-04.md` — first sampled as "+34-40% at exactly 4096 `u32x4` lanes", since root-caused as a code-placement-keyed bistable dispatch state on Zen 5 (AGU scheduler-token exhaustion) that hits either shift form by layout lottery, not a cost of the uniform form: under interleaved sampling the register-count form is 0-20% unstable at 4096 and parity at 64K/1M, and the 256-bit lowering is robustly fast in every layout (`benchmarks/anomaly-u32-shift-4096-INVESTIGATION.md`, `magetypes/examples/u32_shift_anomaly.rs`).
- **`X64V3GfniCryptoToken` and the `v3_gfni_crypto` dispatch tier** ([#65](https://github.com/imazen/archmage/issues/65)): proves the complete `X64V3CryptoToken` feature set plus GFNI, exposing the unmasked 128/256-bit GF(2^8) multiply and affine-transform intrinsics on AVX2-capable CPUs without requiring AVX-512. The token is ungated, descends from `X64V3CryptoToken`, and is an ancestor of `X64V4xToken`; native GFNI behavior, hierarchy/downcasts, macro name mangling, cross-architecture stubs, and permutation disabling are covered by tests.

#### Fixed

- **`docs/public-api/` snapshots are now per-target and host-independent — closes [#75](https://github.com/imazen/archmage/issues/75).** The snapshots were built by `cargo rustdoc` with no `--target`, so their content was a function of whoever last regenerated them (an aarch64 regen dropped every `__m128`/`__m256`/`__m512` entry, an x86 one the NEON surface), and — since nobody could safely regenerate — they were also stale (#71/#74 shipped without them). The apidoc runner now produces one directory per target (`x86_64/`, `aarch64/`, `wasm32/`, each pinned via `CARGO_BUILD_TARGET`), regeneration is byte-identical on any host and idempotent, a stray-file guard catches orphaned layouts, and the new `Public API Check` CI job (`ZEN_API_DOC=check`) keeps the files from rotting again. Snapshots regenerated fresh, including the #71/#74 API. (20d2e53, 8354a1f)
- **magetypes: scalar `widen_low`/`widen_high` now match the inline-cast baseline — closes [#77](https://github.com/imazen/archmage/issues/77).** The `from_fn(|i| a[i] as D)` half-read let LLVM's SROA promote the low 8 bytes of the by-value source to an `i64`, turning that half into shift/extract scalar soup instead of one vector load + extend (4.6x slower at N=4096 on Zen 5, 1.8x on Apple M4). The generated bodies now widen the full array and select the half — the unused half is dead-code-eliminated and each method compiles byte-identically to the casts written inline (widen 346 -> 75 ns and `widen_chain` 356 -> 184 ns at N=4096 on Zen 5, parity with the via-array baseline at every size; SIMD backends untouched). The "obvious" `try_into` + `map` fix from the PR notes is confirmed worse — the 8-byte half copy itself gets integer-promoted and *both* halves degrade. Root cause, candidate matrix, and disassembly: `benchmarks/int_widen_narrow_scalar_fix_zen5-9950x3d_2026-09-03.md`.
- **magetypes: x86 `recip()`/`rsqrt()` are now exact IEEE division on every width — closes [#64](https://github.com/imazen/archmage/issues/64).** The last estimate-and-refine holdouts: 128/256-bit f32 (`rcpps`/`rsqrtps` + one Newton step, pinned at 4 ULP "pending an x86 run") and the 512-bit `f32x16`/`f64x8` V4/V4x impls (`rcp14`/`rsqrt14` refined, both element types). Refinement computes `a*r = inf*0 = NaN` at `±0`/`±inf` — the #64 sigmoid footgun (`((-v).exp_midp() + one).recip()` NaN'd 97% of a conv tensor) — and misses the 0 ULP contract. The deferred measurement now exists (`benchmarks/recip_x86_zen5-9950x3d_2026-09-03.md`, Zen 5: exact ~1.9x/~3.6x slower than the removed Newton forms in an L1 microbench) and exactness ships anyway: correctness wins in the full-precision tier, `rcp_approx`/`rsqrt_approx` keep the throughput path. `precise_reciprocals.rs` now pins 0 ULP + IEEE rails on every backend and width, 512-bit and V4/V4x included; front-end and backend-trait docs state the division contract and the estimate tier's per-backend rail caveats. (dec6a46)
- **magetypes: the NEON `recip()`/`rsqrt()` precision fixes are now in the generator, not just its output.** `defbbc2`/`1b36fc7` fixed `magetypes/src/simd/impls/arm_neon.rs` — a generated file — while `xtask/src/simd_types/backend_gen.rs` kept emitting the estimate-and-refine form, so any `just generate` silently reverted both fixes and re-broke `magetypes/tests/precise_reciprocals.rs`. The template now emits exact `FDIV` / `FDIV`+`FSQRT`, so regeneration is idempotent. Reported as out-of-scope drift in [#66](https://github.com/imazen/archmage/pull/66).
- **magetypes: NEON `f64` `recip()`/`rsqrt()` are now bit-exact.** The f64 backend still refined `vrecpeq_f64`/`vrsqrteq_f64` with three Newton steps, landing 1 ULP off its documented "full precision" contract (`1/sqrt(1.000001)` gave `0.9999995000003751`, want `0.999999500000375`; measured on Apple M-series). f32 was fixed in `defbbc2`/`1b36fc7`; f64 was missed because the test only covered f32. x86 already computed f64 exactly, so this also removes a cross-arch divergence. `rcp_approx`/`rsqrt_approx` are unchanged on every backend.
- **magetypes docs: `mul_add`/`mul_sub` no longer claim fusion on every backend.** The generic front-end, backend-trait, and `f32x1`/`f64x1` doc comments called every implementation "Fused multiply-add"; the scalar and WASM backends actually compute an unfused `mul` + `add` (two roundings) and can differ from the hardware-FMA backends (x86 v3/v4, NEON) by 1 ULP per lane. Doc-only — no behavior change. (4546c43)

#### Fixed

- **WASM CI could not install wasmtime.** `install.sh` resolves "latest" by scraping the unauthenticated `api.github.com` releases endpoint, which is rate-limited on Actions runners; the rate-limit JSON then `sed`s down to a bare `{` and the step failed with `Could not download Wasmtime version '{'`, taking the whole `Test WASM SIMD128` job with it (run 33271901730). The version is now pinned to v48.0.1, which skips that API call.
- **`clippy::drain_collect` in `archmage-macros`** — `input_fn.attrs.drain(..).collect()` is now `core::mem::take(&mut input_fn.attrs)`. This lint has failed the `Clippy`, `Clippy (aarch64 Linux)` and `Clippy (aarch64 macOS)` CI jobs on every run since 2026-08-25 (run 32900999692); it fires only on the newer clippy CI installs, not on the 0.1.98 local toolchain. The two forms are equivalent (both empty the vector and yield every element in order) and all 96 macro-expansion snapshots are unchanged, aggregate SHA-256 `b14d10a5c2d66db8cd2b82eb81ed963bb91b51765e84ff91ce1fc8143055b533`.

#### Changed

- **`archmage-macros` now builds on `syn` 3.0.4** (was `2.0`), which de-duplicates `syn` out of the published dependency graph — `serde_derive` 1.0.229 and `clap_derive` already require `syn` ^3. Two syn-3 API renames were ported: `Signature::unsafety: Option<Token![unsafe]>` became `Signature::safety: Safety`, and `Receiver::reference` moved into `Receiver::kind: ReceiverKind`. Both ports preserve the old classification exactly. **Verified byte-identical:** all 96 `tests/expand/**` macro inputs were expanded before and after the change and compared — 96/96 identical, aggregate SHA-256 `b14d10a5c2d66db8cd2b82eb81ed963bb91b51765e84ff91ce1fc8143055b533` unchanged across `syn` 2.0.117→3.0.4, `quote` 1.0.45→1.0.47 and `proc-macro2` 1.0.106→1.0.107. Downstream consumer `linear-srgb` 0.6.12 also produces identical pixels: 2,446 cases / 3,387,989 bytes, SHA-256 `6813ab2481adadf9eda4cceacff8b819e7ac5030ed2bef243018a062854a0f88` on both dependency sets. Test suite unchanged at 46 suites / 311 passed / 0 failed.
- Dependency requirements that were truncated to two components are now written as the full version actually locked and tested — this raises declared floors (additive, but visible to consumers): `quote` 1.0→1.0.47, `proc-macro2` 1.0→1.0.107, `trybuild` 1.0→1.0.120, `proptest` 1.5→1.11.0, `zenbench` 0.1.2→0.1.7, `anyhow` 1.0→1.0.104, `serde_json` 1.0→1.0.151, `walkdir` 2.5→2.5.0.
- Third-party requirement bumps: `regex` 1.12.2→1.13.1, `serde` 1.0.228→1.0.229, `toml` 1.1.0→1.1.4, `rustversion` 1.0.22→1.0.23.
- `downstream-compat` fixtures now pin the current published consumers instead of long-stale ones, so the CI gate exercises what users actually build: `linear-srgb` 0.6→0.6.12, `zensim` 0.2→0.2.7, `zenpixels-convert` 0.1→0.2.16. Their committed lockfiles had drifted to `archmage` 0.9.7/0.9.8.
- `zenbench` was held at 0.1.7 in `Cargo.lock` (a plain `cargo update` moved it to 0.1.9); zen-family crates are pinned back after third-party refreshes so they never move as a side effect.
- `magetypes/tests/precise_reciprocals.rs` now covers `f64x2`/`f64x4` alongside `f32x4`/`f32x8`, pinned at 0 ULP on NEON, x86, and scalar.
- CI no longer cancels in-progress runs for pushes to `main` (each commit gets its own concurrency group, keyed by SHA). Cancellation still applies to PR updates. Three commits pushed within three minutes on 2026-07-28 had the first two runs cancelled, which is why the generator drift was never reported against the commit that caused it.
- New `just check-generated` — hash-based local mirror of CI's `generate-check` that works on a dirty tree (asserts regeneration is a no-op).
- CI now lints on aarch64 (`clippy-aarch64`, over `ubuntu-24.04-arm` **and** `macos-latest`) and lints `magetypes` at default features on every lane. Clippy previously ran only on `ubuntu-latest`, where every NEON backend impl is `cfg`'d out — which is why three aarch64-only defects shipped undetected. The two runners are not interchangeable: `aarch64-apple-darwin` enables aes/sha2/sha3/crc by default and Neoverse does not, and that difference is what made the token cache statics dead on one and live on the other.
- `main` is now a protected branch: 10 required status checks, force-pushes and deletion blocked. `enforce_admins` is deliberately off so the work-on-main workflow is unaffected; the backstop for an admin push landing red is the new **Main Red Alert** workflow, which opens a `red-main` issue on any CI failure on `main` and closes it when a run goes green.

#### Fixed (tooling)

- **`cargo clippy` failed on every Apple Silicon host** with 8 dead-code errors in `src/tokens/generated/arm.rs`. The generator predicted deadness from an architecture baseline (SSE/SSE2, NEON), but these statics are touched only by the runtime-detection path, which is `cfg`'d out when the token's features are enabled at compile time — a property of the *target*, not the architecture. `aarch64-apple-darwin` enables aes/sha2/sha3/crc by default, so those tokens took the fast path and their statics went dead. `#[allow(dead_code)]` is now unconditional.
- 13 aarch64-only lints in generated NEON bitmask/reduce bodies (`identity_op` from a literal `<< 0`, `unused_parens`, `needless_range_loop`) fixed at their templates. Output is semantically identical; the WASM backend inherits the loop change via the shared template.

### [0.9.28] - 2026-07-20

#### Added

- **Structure-aware intrinsic soundness scanner** (`xtask/src/soundness.rs`, runs in `just soundness` / `validate` / `generate` / `ci`): derives gating contexts from the code itself (impl-for-token blocks, `#[target_feature]` fns, token-typed params — contexts union), detects intrinsics by membership in the 10,884-entry stdarch database instead of prefix whitelists, and hard-fails on feature mismatches, ungated intrinsics (incl. trait default bodies), unknown intrinsic-shaped names, structural-rule breaches (`MaybeUninit`/`mem::zeroed`/forging in magetypes, bare `transmute` outside backend impls, `Default`/serde/bytemuck on SIMD wrappers, backend-trait methods without a `self` receiver), and missing SAFETY discipline. Vacuous-pass guards (global floor 4,000 verified calls + per-file floors; 4,478 measured at introduction) make an empty scan a failure, and the scanner's own unit tests plant every violation class and assert it fires (`cargo test -p xtask`, now CI step 6). (e30bfea, 865ba31)
- `docs/SOUNDNESS.md` — canonical audit entry point: the token-as-proof invariant, the complete `unsafe` inventory (81 forge sites + ~1,960 contract-covered backend blocks + 225 commented layout casts), what each mechanical verifier proves, trust boundaries, the by-hand audit procedure, and an incident log. (865ba31)
- `tests/apple_fallback_guard.rs` — source-scan guards (run on every CI lane) pinning the Apple Silicon detection fallback to provably-M1+ hosts, plus a macOS-host execution check. (c2d92c2)

#### Changed

- **magetypes: out-of-range shift-by-const `N` is now a uniform compile-time failure on every backend** ([#63](https://github.com/imazen/archmage/issues/63)). The generic front-ends for `shl_const`, `shr_arithmetic_const`, and `shr_logical_const` const-assert `N ∈ 0..=lane_bits-1` at monomorphization. Previously out-of-range `N` was backend-specific: x86 clamped/zeroed, WASM masked `N mod lane_bits`, scalar split between compile-error (i32/i64) and wrap (i8/i16), NEON errored. What compiles is now bit-identical on all backends; in-range behavior is unchanged. Strictly a tightening: code relying on the undocumented out-of-range behavior no longer compiles. Enforcement pinned by `compile_fail` doctests in `simd/mod.rs`. (54b34bc)

#### Fixed

- **magetypes: four right-shift-by-const backend bugs** ([#63](https://github.com/imazen/archmage/issues/63)). NEON rejected `N == 0` at compile time (`vshrq_n_*` immediate encoding has no shift-0 form; now lowered through `vshlq_*` with a negated splat count, which LLVM folds to the immediate `sshr`/`ushr` forms — plus a `const` assert making the portable contract `0..=lane_bits-1` explicit, which also rejects the formerly-NEON-only `N == lane_bits`). x86 v3 `i8x16`/`i8x32` `shr_arithmetic_const::<0>` silently turned negative lanes into `-1` (`wrapping_shl` wraps the shift amount at `N == 0`, producing a full fill mask). AVX-512 `i8x64` `shr_arithmetic_const` (V4 and V4x tokens) was byte-identical to the logical shift — zero-fill instead of sign-fill at every `N`. WASM signed `i8`/`i16` `shr_logical_const` called the i-prefixed (arithmetic) intrinsic. All four are locked in by `magetypes/tests/shift_const_boundaries.rs`: `N == 0` and `N == lane_bits-1` vs scalar-computed references, 24 integer generic types, scalar/X64V3/X64V4/NEON/WASM backends. Out-of-range-`N` behavior on non-NEON backends is still divergent — tracked in #63. (0dc8fbe)
- **archmage: Apple aarch64 detection fallback was unsound on device iOS/tvOS/watchOS/visionOS.** `__impl_aarch64_apple_or_runtime_check!` returned `true` unconditionally under `target_vendor = "apple"` with no OS narrowing, so on device targets (hardware back to A7–A12 that lacks crc/rdm/dotprod/fp16/fhm/fcma/sha3) safe code could summon `Arm64V2Token`/`NeonCrcToken`/`NeonSha3Token` without the CPU backing them — undefined behavior (in practice SIGILL). The unconditional arm is now gated to macOS, Mac Catalyst, and the aarch64 simulators (all exclusively Apple Silicon hosts); device targets use genuine runtime detection and otherwise fail closed. (c2d92c2)
- **xtask: both intrinsic-vs-token validators had gone vacuous** — they iterated `[[magetypes_file]]` registry mappings that no longer exist after the generic-backend refactor, so `just soundness` and `just validate-tokens` passed while verifying **zero** intrinsic calls (and the old ARM regex was a prefix whitelist that silently missed `vrecpe`/`vqtbl`/`vclz`-class intrinsics even when it ran). Replaced by the structure-aware scanner above; dead registry plumbing and its stale failing test removed. (e30bfea)
- magetypes: generated byte/slice casts (`as_bytes`, `from_bytes`, `cast_slice`, `bitcast_*`, …) now open with an inline-const assert tying `size_of::<Self>()` to the exact literal size they cast to, evaluated per backend at monomorphization — a future mis-sized `Repr` becomes a compile error instead of an out-of-bounds view. Their SAFETY comments also now state the true invariant (`#[repr(C)]` + size assert + all-bit-patterns-valid lanes) instead of claiming `repr(transparent)`. (30a6b44)
- magetypes: `cargo test -p magetypes` (default features) failed to compile — `tests/reciprocal_precision.rs` referenced the V4-native `f64x8` backend, which only exists under the non-default `avx512` feature; the check is now feature-gated, so the default-features lane compiles and runs 1,590 tests it previously couldn't. (1711c56)
- Generated backends docs claimed trait methods are "associated functions (no `self`/token parameter)"; they take `self`, and that receiver is the anti-UFCS soundness mechanism (30 doc sites regenerated). (865ba31)

#### Removed

- magetypes: the dead `#[doc(hidden)]` `#[macro_export]` op-impl templates (`impl_arithmetic_ops!`, `impl_int_arithmetic_ops!`, `impl_int_mul_op!`, `impl_bitwise_ops!`, `impl_assign_ops!`, `impl_float_assign_ops!`, `impl_neg!`, `impl_index!`). Zero invocations since the concrete per-platform types were retired, never documented, and each expanded to token-less `unsafe { $intrinsic }` blocks — an unsound-by-construction footgun for any downstream invoker. (865ba31)

#### Documentation

- magetypes: documented all 60 aarch64/wasm32 bare-name type aliases in `simd/mod.rs` — every target now compiles `missing_docs`-clean (previously 30 warnings per ARM/WASM build). (9843557)
- Every generated `forge_token_dangerously()` call site (81) now carries a site-specific `// SAFETY:` comment, and every intrinsic-bearing generated impls file carries a `# Safety (audit contract)` header stating the uniform justification for its unsafe blocks; both enforced by the soundness scanner so coverage cannot regress. (865ba31)
- README overhaul for both `archmage` and `magetypes`, conformed to the zen README conventions: badge row now includes `&label=CI`, an MSRV 1.89 badge, and a `license` → `#license` anchor (all badges linked); added a `## Quick start` section (copy-paste `#[arcane]` + `incant!` runtime dispatch for archmage, `#[magetypes]` for magetypes) and made every body link absolute. Split each crate's crates.io README into a generated, badge-free `README.crates.md` (`readme = "README.crates.md"`, `include` updated) so version-pinned crates.io pages no longer show HEAD-reflecting badges, while the GitHub READMEs keep the full row. Replaced the hand-maintained crosslink footer with the canonical registry-rendered footer (repo links), placed last after License. (49023ce)

### [0.9.27] - 2026-06-23

#### Added

- Versioned public-API surface snapshots at `docs/public-api/{archmage,magetypes}.txt`, regenerated by `tests/public_api_doc.rs` on every `cargo test` (`ZEN_API_DOC=check` verifies in CI's clippy job, `=off` skips; `just api-doc` / `just api-doc-check` locally).
- macros: **`incant!(foo(args) without token)`** — a tokenless variant-call modifier (sibling to `with token`). Inside a tier-macro body (`#[rite]`/`#[arcane]`/`#[magetypes]`/`#[autoversion]`) it rewrites to the caller's exact-tier variant called with **no token and no `summon()`**: `foo_<caller_tier>(args)`. This is how you compose **tokenless** multi-tier helpers (tier-based `#[rite(v3, neon)]`) from inside another tier body — the token-first nested-`incant!` rewrite can't reach them (no token to thread). The call is a direct, safe matching-feature call (the caller is already in that `#[target_feature]` region); a missing variant or feature mismatch is a compile error. Only valid inside a tier-macro body (clear error in plain code); the target must be multi-tier/suffixed (always emits a `_<tier>` suffix); takes no tier list (resolves to the caller's own tier). The body rewriter also now leaves non-rewritten `incant!` calls byte-identical (emits the original tokens verbatim instead of reconstructing), and tokenless tier bodies (`#[rite(v3)]`) + `#[autoversion]` scalar/default variants are scanned so `without token` resolves there too. Spec + table: `docs/SPEC-INCANT-REWRITING.md`; expand tests in `tests/expand/rewrite/without_token_*` (#57).
- magetypes: **deterministic, cross-platform bit-identical reciprocal / reciprocal-sqrt** for f32 (`f32x4`/`f32x8`/`f32x16`), for callers who need the *same bits on every machine* (x86/ARM/WASM): `rcp_approx_portable` / `rsqrt_approx_portable` (~8-bit estimate), `recip_newton_portable` / `rsqrt_newton_portable` (one opt-in Newton step, ~16-bit), and `recip_portable` / `rsqrt_portable` (full precision via IEEE div/sqrt). Determinism comes from an integer bit-trick seed (pure integer math) plus Newton steps in plain IEEE-754 `mul`/`sub` — never `mul_add` (WASM SIMD has no fused FMA, and FMA-vs-non-FMA itself diverges). Hardware estimate instructions (`rsqrtps`/`vrsqrte`) are deliberately avoided — their bits differ across vendors/generations. Full precision uses correctly-rounded div/sqrt (already bit-identical, true ~24-bit). Implemented once on the generic type from existing ops, so no per-backend code. **Measured bit-identical x86 == aarch64 (QEMU) over 73,692 inputs, all 6 variants** (`magetypes/tests/portable_reciprocal.rs`): rsqrt 9.2/17.7/23.5-bit, rcp 8.2/16.4/24.0-bit. Additive (`cargo semver-checks` clean); added alongside the unchanged per-platform fast methods. f64 not yet (92ec698).

#### Changed

- magetypes: **the fast per-platform `rcp_approx` / `rsqrt_approx` (f32) now guarantee a ≥~12-bit floor** by the cheapest *measured* path on each target, instead of forwarding a bare hardware estimate everywhere. x86 keeps the raw `rcpps`/`rsqrtps` estimate (~12-bit); **ARM adds one fused FRECPS/FRSQRTS step** to the ~8-bit `vrecpe`/`vrsqrte` estimate (~16-bit). On **WASM/scalar** (no hardware estimate): `rcp_approx` is exact division (~24-bit — benchmarked as fast as, and more accurate than, a bit-hack), while **`rsqrt_approx` is an integer bit-hack seed + 2 Newton steps (~17-bit)** replacing the expensive `sqrt`+division — **measured 1.9× faster on WASM and 11× faster on scalar** (`benchmarks/wasm_scalar_reciprocal_2026-06-21.md`), and bit-identical to `rsqrt_approx_portable` + one `rsqrt_newton_portable`. Previously ARM/WASM callers got the unrefined ~8-bit estimate (or identity), and WASM/scalar `rsqrt_approx` paid for a full `sqrt`+division. **Each backend owns its own ≥12-bit estimate**; the generic wrapper is a thin forward (no dispatch consts, no new trait bounds). Measured floors (`magetypes/tests/reciprocal_precision.rs`): x86 11.9/12.2-bit, ARM 17.1/16.5-bit, WASM/scalar 24.3/17.7-bit. For the *same bits on every machine* use the `_portable` family above; for full precision use `recip`/`rsqrt`.
- magetypes: **full-precision ARM/NEON `recip` / `rsqrt` now use the native Newton-Raphson assist instructions** FRECPS (`vrecpsq`) and FRSQRTS (`vrsqrtsq`) for the two refinement steps, instead of hand-rolled `mul`/`sub` + 2.0/3.0/0.5 splats. The fused `2 − a·y` / `(3 − a·y·y)/2` is one rounding and measurably faster on real silicon — **1.32× (rcp) / 1.51× (rsqrt) on an Ampere Neoverse-N1** (`benchmarks/rsqrt_arm_neoverse-n1_2026-06-21.md`) — at the same full f32 (~24-bit) precision. (At this commit the fast `_approx` methods were still the raw `vrecpe`/`vrsqrte` estimate; the ≥12-bit floor above was added separately.) The full-precision NEON `rsqrt` now does two Newton steps (it previously did only one in one path, ~16-bit rather than full). (2ad2f17)
- magetypes: **the generic types reproduce the retired concrete types' native block-op codegen** — `to_u8` / `store_4_rgba_u8` / `store_8_rgba_u8` / `transpose_8x8` (f32x4/f32x8) regained per-backend native sequences via sealed-trait overrides (no public-API change): x86 `cvtps`+`packs`+`packus`(+`pshufb` interleave); ARM `FCVTNS`+`SQXTN`+`SQXTUN` and the `R|G<<8|B<<16|A<<24` shift-or pack; AVX2 `unpck`+`shuffle`+`permute2f128` for the 8×8 transpose. LLVM does **not** recover those scalar fallbacks (the scalar `roundevenf`, and the cross-lane gather that bloated to ~60 AVX2 ops), so this keeps the retirement perf-neutral. Verified native asm (x86 + aarch64) + value parity on x86 / aarch64(qemu) / wasm(wasmtime); `from_u8` and the shuffle round-trips were measured to recover natively and left as-is (398660da).

#### Fixed

- magetypes: **generic `log2_midp(+inf)` now returns `+inf`** instead of `128` (infinity's raw unbiased exponent that the polynomial path produces). The retired concrete `log2_midp` special-cased `+inf`; the generic one — now the only implementation, reached via `simd::v3::f32x8` etc. — blended in only the zero→`-inf` and negative→`NaN` cases. Adding the `+inf → +inf` blend also corrects the `ln` / `log10` / `pow` paths built on it. Surfaced by the full concrete-type retirement routing `transcendental_edge_cases::log2_midp_inf_is_inf` through the generic type.
- magetypes: **f64 `recip` / `rsqrt` now reach full precision (~52–53 bit) on every width and backend**, and the **scalar `f32x16`/`f64x8` reciprocals (previously the identity) are fixed.** Four latent defects, each verified across x86 / aarch64 (QEMU) / wasm32 (wasmtime) and now including `ScalarToken` at every width by `magetypes/tests/reciprocal_precision.rs`: **(1)** x86 `f64x2` / `f64x4` have no hardware reciprocal estimate below AVX-512 and fell through to the trait-default `recip = rcp_approx = a` — they **returned the input unchanged** (the identity); they now use exact IEEE division / sqrt. **(2)** the AVX-512 `f64x8` did a single Newton step from the 14-bit `rcp14`/`rsqrt14` estimate (~28-bit, *half* of full f64) — now two steps (~52-bit), and `rcp_approx`/`rsqrt_approx` expose the raw 14-bit estimate. **(3)** the ARM/WASM `f64x8` (and `f32x16`) W512 polyfills omitted the reciprocal methods entirely, so they too were the identity; they now delegate per-lane-group to the narrower backend. **(4)** the **scalar `f32x16` and `f64x8`** W512 backends *also* never overrode the reciprocals, so on the no-SIMD fallback they returned the input unchanged — now overridden (exact division / sqrt, with the f32 `rsqrt_approx` bit-hack). ARM native `f64x2` / polyfill `f64x4` also go from two to three Newton steps (the f64 mantissa needs three from the 8-bit NEON estimate). Before this, only the AVX-512 `f64x8` path produced even approximately-right f64 reciprocals.
- docs: archmage README now has a runtime-dispatched slice-body example — an element-wise op over a whole `&mut [f32]` (windowing into `&[f32; 8]` via `try_into` + scalar tail + `incant!`), with a verified x86 `_mm256_loadu_ps`/`_mm256_storeu_ps` body, a NEON `vld1q_f32`/`vst1q_f32`/`vmulq_f32` variant, and the unaligned-vs-NEON-element-aligned memory caveats. Prior examples only showed `&[f32; N]` fixed arrays. Found via an insulated external-developer usability test.
- docs: magetypes README now has a `[dependencies]` block with real versions (`magetypes`/`archmage` `0.9.26`) stating that `archmage` is a required direct dependency for the macros and tokens, an import-path table, and an explicit note that `load`/`store` are **unaligned** (`_mm256_loadu_ps`/`_mm256_storeu_ps`, only `f32` alignment required) so `partition_slice_mut` works on any slice. Previously there was no dependency block, making a compilable Cargo.toml impossible from the README alone (build-blocker). Found via an insulated external-developer usability test.

#### Removed

- magetypes: **fully retired the legacy concrete per-platform SIMD type structs (BREAKING)** — the hand-written `#[repr(transparent)]` structs at `simd::x86::w128`/`w256`/`w512`, `simd::arm::w128`, `simd::wasm::w128`, and the entire `simd::polyfill` module are gone (~1.5 MB of generated code + their xtask generators). Every SIMD type is now the single generic strategy-pattern type `simd::generic::TYPE<Token>`, which carries the token as a field and is structurally sound. The per-token namespaces (`simd::v3`, `v4`, `v4x`, `neon`, `wasm128`, `scalar`) are now thin **generic aliases** — `simd::v3::f32x8` is `generic::f32x8<X64V3Token>` rather than a re-exported concrete struct (x86 128/256-bit aliases all use `X64V3Token`, the sole x86 ≤256-bit backend; AVX-512 adds nothing below 512-bit). The bare `simd::fNxM` names already resolved to the generic types. `implementation_name()` and all results are preserved; the migration surfaced and fixed one divergence the concrete path had masked — generic `log2_midp(+inf)` now returns `+inf` (see Fixed). `WidthDispatch`'s x86 512-bit associated types are now the always-available `[f32x8; 2]`/`[i8x32; 2]`/… array form (the `w512`-gated generic 512-bit types can't back an unconditional trait), matching the ARM/WASM array fallback. No downstream consumer used the concrete full paths or the `polyfill` module (verified across the workspace).
- magetypes: **removed the unsound concrete raw-memory constructors (BREAKING, no deprecation)** — `from_u8(&[u8; N])`, `load_4_rgba_u8(&[u8; 16])`, `load_8_rgba_u8(&[u8; 32])`, `load_8x8(&[f32; 64])` on the *concrete* per-platform float types (`simd::x86::w128::f32x4`, `simd::v3::f32x8`, `simd::arm::w128::f32x4`, `simd::wasm::w128::f32x4`). They built a SIMD register from raw scalar memory with **no token and no `Self` to borrow proof from**, so on x86 they executed SSE4/AVX2 (e.g. `_mm256_cvtepu8_epi32`) with no guarantee the CPU has the tier — a safe `fn` that could **SIGILL**. The **generic** equivalents (`generic::fNxM<T>::from_u8(token, …)` / `load_*(token, …)`) take the token (proof) explicitly and are the supported, sound path; the bare `simd::fNxM` names already route to them. Sound siblings (`to_u8`, `store_*`, `deinterleave_4ch`, `transpose_4x4` — each takes a `Self`/`[Self; N]`, a transitive proof) are retained. Zero downstream consumers (verified across the workspace), so this narrow break — together with the full concrete retirement above — ships on the **0.9 chain** (next `0.9.x`) rather than forcing a `0.10`.
- magetypes: **`magetypes::prelude` no longer re-exports the platform-"best" aliases (BREAKING)** — `F32Vec`/`F64Vec`/`I32Vec`/`I64Vec`/`U32Vec`/`U8Vec`/`U16Vec`/`I8Vec`/`I16Vec`/`U64Vec`, `RecommendedToken`, and `LANES`/`F32_LANES`/`F64_LANES`/`I32_LANES` are gone. They hid the lane width **and** token, so the same source compiled to different lane counts per architecture — the project bans them outside `#[magetypes]`. The prelude now re-exports the generic `simd::generic::*` types plus `SimdToken`; name the token explicitly (`f32x8::<X64V3Token>`) and pair with `use archmage::prelude::*;` for tokens and macros. **`archmage::prelude` also drops the deprecated width-trait re-exports** `Has128BitSimd`/`Has256BitSimd`/`Has512BitSimd` (still reachable by full path; deprecated since 0.9.9). Zero downstream consumers; ships on the 0.9 chain.

### [0.9.26] - 2026-06-01

#### Added

- magetypes: **AVX-512F 16-wide f16 slice path** (`token.f16_to_f32_slice` / `token.f32_to_f16_slice`). A slice is a whole-buffer op, so it summons-up to the best tier **once per call** — amortized over every lane (the cached `summon()` is ~1.3 ns); single-vector register methods (`i32x4::f16_to_f32` / `f32x4::to_f16`) never summon. A `X64V3Token` slice runs 8-wide F16C (`_mm256_cvtph_ps` / `_mm256_cvtps_ph`) and, with the `avx512` feature on a CPU that proves it, summons-up to the 16-wide AVX-512F `_mm512_cvtph_ps` / `_mm512_cvtps_ph` for the slice bulk (8/4-wide F16C tail); a V4-tier holder reaches the same 16-wide path via `token.v3()`. Verified **bit-identical to the software (and 8-wide F16C) path** over the full f16 sweep with the same benign **NaN-only** divergences (16-wide zmm `vcvtph2ps`/`vcvtps2ph` emission confirmed in `objdump`; `tests/convert_f16_exhaustive.rs` adds the `x86_avx512f` 16-lane-boundary tests). AVX-512 **FP16** (`avx512fp16`, Sapphire Rapids / Zen 5+) is intentionally **not** used — its `vcvtph2psx` / `vcvtps2phx` match AVX-512F throughput for f16↔f32 while being far less available; the FP16 ISA's value is native half-precision *arithmetic*, which a converter does not need. Public API unchanged (`cargo semver-checks` clean); purely additive. **Measured (Zen 4 / 7950X, `benchmarks/f16_convert_zen4-7950x_2026-06-01.md`):** the 16-wide path is a *modest* win over 8-wide F16C, **not 2×** — decode ≈1.2–1.5×, encode ≈1.5–1.8× when compute-bound (L1-resident), ≈parity once memory-bandwidth-bound (Zen 4 double-pumps AVX-512 on 256-bit units; native-512-bit Intel server parts should gain more, **unmeasured** here); the once-per-slice summon is amortized to negligible (9c63dc2).

#### Changed

- archmage: anchor root-level paths in `include` with a leading `/` to prevent `docs/site/themes/goyo` git-submodule files from leaking into published tarballs via gitignore-style glob depth-matching (e.g. `LICENSE*` was matching `docs/site/themes/goyo/LICENSE`) (4fb9e7c).
- archmage: stop publishing the `tests/` directory in the crate tarball (727 KB / 276 files removed from the published package) (beb38dd).

### [0.9.25] - 2026-05-31

This patch release adds an f16 (IEEE-754 binary16) ↔ f32 conversion arc to
magetypes. It is purely additive — a new converter trait and hardware
backends, no breaking changes (`cargo semver-checks` clean against 0.9.24).
MSRV is unchanged at 1.89, and the AVX-512 (v4) tier remains in the
`#[autoversion]` default tier list.

#### Added

- magetypes: branchless, vectorized **f16 (IEEE-754 binary16) ↔ f32** converters in `simd::generic::convert_f16` (no free functions — methods only), generic over the backend token, so NEON / WASM128 / SSE / scalar all get a straight-line SIMD path instead of an element-by-element software decode. The **register-level** conversions are **inherent methods on the value types** — `i32x4::f16_to_f32(self) -> f32x4` (decode one lane) and `f32x4::to_f16(self) -> i32x4` (encode one lane) — matching the magetypes value-method convention (`f32x4::sqrt`, `f32x4::min`, …) for value→value ops. The **slice** conversions stay **token methods on the sealed `F16Convert` trait** (re-exported at `simd::F16Convert` / `simd::generic::F16Convert`): `token.f16_to_f32_slice(in, out)` / `token.f32_to_f16_slice(in, out)` convert whole `&[u16]` ↔ `&mut [f32]` slices (inherently token-keyed — they take slices, not vector values). Decode uses Fabian Giesen's magic-multiply (`2^112` rescale, branchless Inf/NaN fixup); encode uses Giesen's `float_to_half_full_rtne` (RTNE magic-add, subnormal-flush, ±Inf saturation, NaN→canonical qNaN). Verified **bit-identical to a scalar IEEE reference exhaustively**: all 65 536 f16 decode inputs (incl. NaN bit patterns) and **all 2³² f32 encode inputs** (finite/Inf; NaN→NaN per the documented payload-may-differ contract) — `tests/convert_f16_exhaustive.rs`. The register kernels are pure safe arithmetic (no `unsafe`, no intrinsics), so correctness is arch-independent (b3862b9).
- magetypes: **native x86-64 F16C hardware backend** for the f16 slice converters. The `F16Convert` slice methods dispatch through the trait's overridable `f16_to_f32_into` / `f32_to_f16_into` methods: an `X64V3Token` (x86-64-v3, whose tier includes `f16c`) routes through the native `vcvtph2ps` / `vcvtps2ph` instructions, processing 8 lanes per AVX op; every other token keeps the branchless software kernel. AVX-512 (`X64V4Token`) holders reach the F16C path via `token.v3()`. The intrinsics are encapsulated behind `#[archmage::arcane]` boundaries (the framework's blessed `#[target_feature]` trampoline), so the module stays free of module-level `unsafe` and the public methods remain safe to call from ordinary code; memory ops use the safe `safe_unaligned_simd` re-exports (no raw pointers). The hardware path is verified **bit-identical to the software path** over all 65 536 f16 (decode) and the boundary-band + dense-sweep encode coverage, with two documented benign **NaN-only** divergences: decode hardware-quiets the 1022 f16 *signaling* NaNs (`vcvtph2ps` sets the f32 mantissa MSB; the software path widens the signaling payload — both valid f32 NaNs), and encode may emit a different (still valid) f16 NaN payload. F16C is stable since Rust 1.68. The whole f16 surface is methods (slice ops on the sealed `F16Convert` trait, register ops as inherent `i32x4`/`f32x4` methods — no free functions), and 0.9.24 shipped no f16 API at all, so `cargo semver-checks` reports **no breaking change** (purely additive) against the last published version (e25aa84).
- magetypes: **toolchain-version gate** (`rustversion` + `target_arch`) for hardware paths that use a `core::arch` intrinsic stabilized *above* the crate MSRV — replacing the trialed build-script capability-probe for the stable case. A stable intrinsic has a nameable stabilization version, so the path is selected by `#[rustversion::since(X)]` / `#[rustversion::before(X)]` inside its `#[cfg(target_arch = "…")]` scope: on rustc ≥ X the hardware kernel compiles and a runtime token decides whether to use it; on rustc < X only the branchless software fallback compiles — **MSRV unchanged (1.89), no missing-intrinsic error**. `rustversion` 1.0.22 is a dep-light, trusted proc-macro (no build script, no bespoke-probe gotchas like a cross-`core` false-negative). Both sides of the bound are exercised by the **normal** CI matrix — the MSRV-1.89 `aarch64 Linux` job `cargo check`s the `before(1.94)` software arm (below the bound) and the `test-aarch64` (native) + `test-cross` (QEMU) stable jobs compile and run the `since(1.94)` HW arm (above it). The dropped build-script probe was measured (~80 ms one-time cold compile, ~0 hot — `benchmarks/build_script_overhead_*.md`); `rustversion` was chosen over it for maintainability. **No build script ships** — the f16 arc adds zero build-time/complexity cost for downstream consumers (c6efa9f, 40bd485).
- magetypes: **native aarch64 NEON-f16 hardware backend** for the f16 slice converters, un-deferred via the version gate above. When compiled with Rust ≥ 1.94 (the `#[rustversion::since(1.94)]`-gated kernels compile) **and** the CPU presents `fp16` at runtime (the `Arm64V2Token` tier: NEON+FP16, i.e. Cortex-A55+/Apple M1+/Graviton 2+), a `NeonToken` routes the slice converters through native `vcvt_f32_f16` / `vcvt_f16_f32` (4 lanes per op); otherwise it keeps the branchless software kernel — same runtime-token dispatch the F16C path uses. **Measured on Neoverse-N1** (generic aarch64, full dispatch path incl. the `summon()` check): the HW path runs **2.6–4.7× faster than the NEON-software fallback** (and 1.6–5.2× over scalar) across 16…1 M elements — including the memory-bound 1 MP case (2.6×); the runtime dispatch is negligible (at n=16 it's within noise of the software path and well under scalar). Bench + full table: `benchmarks/f16_convert_neoverse-n1_2026-06-01.md`. The intrinsics are encapsulated behind `#[archmage::arcane]` (the `Arm64V2Token` tier enables `fp16` in the emitted `#[target_feature]` region) and memory ops use the safe `safe_unaligned_simd` re-exports, so no module-level `unsafe`. Verified **bit-identical to the software path** under QEMU (`-cpu max`): all 65 536 f16 (decode) and the boundary-band + dense-sweep encode coverage, with the same benign **NaN-only** divergences as F16C — decode hardware-quiets exactly the 1022 f16 *signaling* NaNs, encode may emit a different (valid) f16 NaN payload. On a toolchain < 1.94 the same source compiles cleanly with the software path and **no MSRV bump** (proven by `cargo +1.93 check --target aarch64-unknown-linux-gnu`). Public API unchanged; `cargo semver-checks` reports no breaking change (c6efa9f, 40bd485).

### [0.9.24] - 2026-05-26

#### Added

- Windows-on-ARM detection now routes unconditionally through `winarm-cpufeatures` ≥ 0.1.2 via `Features::current_full().has(Feature::from_name(...))`. The `__winarm_cpufeatures_detected!` bridge macro folds each string-literal feature name to a `Feature` discriminant at compile time (using winarm's new `pub const fn from_name`), then bit-tests a single cached snapshot — no per-call name dispatch, and the full snapshot path includes the registry-decoded `ID_AA64*_EL1` layer. Every aarch64 token's `summon()` slow path inherits the wider coverage automatically: recovers ~30 feature names that stdarch's IPFP-only Windows backend cannot see (`fhm`, `fcma`, `sha3`, `i8mm`, `bf16`, `paca`, `bti`, `dpb`, `flagm`, `mte`, `frintts`, `sm4`, the SVE2 variants, SME, FP8, …). Sandboxed callers can disable the registry layer at runtime via `winarm_cpufeatures::set_registry_enabled(false)`. The dep is target-scoped to `cfg(all(target_os = "windows", target_arch = "aarch64"))` and the crate is internally cfg-gated to that combo, so it never resolves on any other target. No cargo feature flag required (962fceb, e13907d, 7fd6749).
- `cobalt100_runner_must_summon_full_arm64_v3` test in `arm_feature_intrinsics`. Hardware assertion that the GH `windows-11-arm` and `ubuntu-24.04-arm` runners (both Neoverse N2 / Cobalt 100) detect the full V2 + V3 token set. CI runs it via `--ignored` on those two matrix entries; without it a detection regression on Windows would silently degrade `summon()` to `None` and the existing implication tests would skip with no failure (e13907d).
- Tier lists across `incant!`, `#[autoversion]`, `#[magetypes]`, and `#[rite]` now accept plain tiers **mixed** with `+`/`-` modifiers, and `#[rite]` gains `+`/`-` support. Any `+` makes the list additive (a plain tier is treated as `+tier`); a plain list with `-` removals and no `+` overrides the defaults with the plain tiers and drops the named fallback — so `#[magetypes(v3, -scalar)]` resolves to just `v3`, replacing the brittle `[-v4, -neon, -wasm128, -scalar]` workaround (#48, e365a6b).
- `magetypes/tests/incant_chain_combinations.rs` — combinatorial coverage threading `incant!` through chains that mix every macro kind; documents that `incant!` cold-dispatch targets must be safe-wrapped (`#[arcane]`/`#[magetypes]`/plain/`#[autoversion]`-default), not `#[rite]` (67fdb89).

#### Changed

- `f32` `reduce_add` now uses the adjacent-pair tree `(v0+v1)+(v2+v3)` consistently across x86 v3 (128/256-bit), NEON, WASM, scalar, and the polyfill. x86 replaces `_mm_hadd_ps`/`_mm256_hadd_ps` with `shuffle+add` (same tree, ~6–8 % faster on Zen 4: 3 µops → 2 µops). **x86 v3, NEON, and AVX-512 numeric results are unchanged; WASM, scalar, and polyfilled `f32` `reduce_add` now match x86/NEON** — wide-magnitude `f32` sums that previously diverged across those backends are now consistent. `f64` and AVX-512 512-bit reductions are untouched (f6452e4, a9ef9f2).

#### Fixed

- Hardened the Windows-on-ARM bridge against silently reverting to the IPFP-only `_fast` path (which skips the registry decoder and drops the ~30 registry-classified features above). The bridge funnels through a single `registry_aware_detected()` → `Features::current_full()` entry point, guarded by a cross-platform source-scan test (`winarm_registry_path_guard`) that fails on every CI lane — not just the lone `windows-11-arm` runner — if the fast path creeps back (6ade322).

#### Docs

- README: add the `_v4x` tier and the `X64V4xToken` / `Avx512Fp16Token` rows; correct the tier-mixing rules (#48 made mixing legal); replace the `_mm256_hadd_ps` horizontal-sum example; stop recommending the deprecated `_token: SimdToken` `#[autoversion]` parameter. docs/site: sweep `hadd` reductions out of the concept/dispatch examples, fix a raw-pointer load, and note that `incant!` dispatch targets must be safe-wrapped — `#[arcane]`, not `#[rite]` (78fbe95, 5dd73c8).

### 0.9.23 — 2026-04-26

#### Fixed

- `#[magetypes(..., -scalar)]` (and `incant!` / `#[autoversion]` tier lists with `-scalar` or `-default`) now actually drop the fallback variant. Previously the resolver auto-appended `scalar` *after* `-scalar` had removed it, silently undoing the removal and breaking the documented "piecewise tier blocks" pattern with `the name foo_scalar is defined multiple times`. Pure additive lists and override mode are unchanged — auto-append still protects users who omit the fallback without opting out (#47, closes #46, 1eae110).
- `archmage-macros` doctest in `src/magetypes.rs` no longer fails: an indented snippet in a doc comment was being parsed as a runnable doctest referencing `::magetypes::` (a circular dep) and an unbound `Token`. Moved to a fenced `text` block (#47, 1eae110).

### 0.9.22 — 2026-04-23

#### Added

- `#[magetypes(define(f32x8, u8x16, ...), ...)]` — inject `type <name> = ::magetypes::simd::generic::<name><Token>;` aliases at the top of each per-tier variant body. Eliminates the `#[allow(non_camel_case_types)] type f32x8 = GenericF32x8<Token>;` boilerplate users previously wrote at the top of every `#[magetypes]` body. `Token` is substituted per tier (`f32x8<X64V3Token>` in the v3 variant, `f32x8<ScalarToken>` in scalar, etc.) (40617c6).
- `#[magetypes(rite, ...)]` — flag that makes each per-tier variant use `#[archmage::rite(import_intrinsics)]` (direct `#[target_feature]` + `#[inline]`) instead of `#[archmage::arcane]` (safe wrapper + inner trampoline). For inner helpers called from matching-feature contexts, this eliminates the optimization boundary entirely. Not for public API dispatch — the scalar variant of an arcane-flavored magetypes falls through to the standard incant! dispatcher, which can't safely call a bare `#[target_feature]` rite variant (e735aef).
- `#[rite(scalar)]` and `#[rite(default)]` — two tokenless/featureless tiers for `#[rite]`. `scalar` takes `ScalarToken` (tokenful — fits incant!'s token-passing rewriting); `default` is tokenless. Both emit `#[inline]` with no `#[target_feature]` and no cfg-gating, callable from any context. Enables `#[rite(v3, v4, neon, wasm128, scalar)]` multi-tier as a full suffix-convention family for incant! routing (7c4e932).
- `implementation_name()` emitted on every concrete `{Type}Backend` impl, not just `X64V3Token`. Now available on `f32xN<NeonToken>`, `f32xN<Wasm128Token>`, `f32xN<ScalarToken>`, and AVX-512 variants. Names follow the `<arch>::<tier>::<type>` / `polyfill::<tier>::<type>` / `scalar::<type>` scheme documented in polyfills.md — which was aspirational before this commit and now matches the code (34793c0, closes the gap in polyfills.md:67-88).
- `magetypes/tests/expand/` — parallel macro-expansion snapshot test harness. Covers features whose emitted code references `::magetypes::simd::generic::*` (specifically `#[magetypes(define(...))]` and `#[magetypes(rite, ...)]`) — these can't be tested in archmage's `tests/expand/` because archmage has no `magetypes` dependency. Three test groups: snapshot diff, unexpanded compile, and expanded compile (32031cb).
- `magetypes/examples/idiomatic_patterns_all.rs` — runnable reference for every idiomatic magetypes + archmage pattern in one file. Self-tests A: inline `#[magetypes]`, B: extracted generic kernel, C: hand-tuned `_v4x` slotted by suffix, D: `#[autoversion]`, E: nested `incant!` rewriting, F: polyfill `implementation_name()` assertions. Passes on x86_64 (±avx512), aarch64, wasm32-wasip1 (9161d7c, updated by 40617c6).

#### Changed

- `docs/site/content/magetypes/dispatch/types-and-dispatch.md` — rewritten. Led with "generic `fn<T: F32x8Backend>` + hand-written `#[arcane]` wrapper per tier + `incant!`" as the canonical pattern, which was a consistent source of user misread. `#[magetypes]` IS the per-tier `#[arcane]` wrapper generator; users don't hand-write wrappers. Also dropped the stale "X64V4Token doesn't implement F32x8Backend" limitation (it does, via delegation — see 0.9.21 changelog) (38785cc).
- `docs/site/content/archmage/concepts/arcane.md`, `CLAUDE.md`, `magetypes/README.md` — coordinated doc fixes to eliminate the `#[magetypes]` wrapper confusion across every reader entry point (e6123e4).
- `docs/site/content/archmage/dispatch/magetypes-macro.md` — added sections documenting the `rite` flag and the `define(...)` flag as they ship (e735aef, 40617c6).
- Release-prep doc updates: top-level `README.md` SIMD-types section surfaces `define()` + `rite` flags; magetypes first-types tutorial page closes with "One Body, Every Platform" section linking to types-and-dispatch (639602b).

### 0.9.21 — 2026-04-20

#### Changed — narrow breaking

- Every `F32xN` / `I*xN` / `U*xN` backend trait method now takes `self` as its first parameter. Closes the UFCS path where `<X64V3Token as F32x8Backend>::splat(7.0)` could invoke a backend primitive without holding a token. The generic wrapper changes from `f32xN<T>(Repr, PhantomData<T>)` to `#[repr(C)] f32xN<T>(Repr, T)`; token storage is inline and `const _: ()` asserts keep the layout identical to `T::Repr` (#40, 7876c81). The backend traits are sealed, so the only public methods whose signatures actually changed are the five conversion helpers in the next bullet. `cargo semver-checks` reports this as a major break; the shipping surface is narrow enough that a patch was preferred over forcing every downstream off `^0.9`.
- `f32x4::from_u8`, `f32x4::load_4_rgba_u8`, `f32x8::from_u8`, `f32x8::load_8_rgba_u8`, `f32x8::load_8x8` — each gained a leading `token: T` parameter. These were the five associated functions on the generic wrappers that previously allowed constructing a SIMD value without a token (part of the UFCS gap fixed above). Callers on `^0.9` will see a compile error pointing at the missing first argument; the fix is to pass the token used elsewhere in the surrounding code (#40, 7876c81).

#### Added

- Cross-width raise/lower for the f32 chain: `F32x8FromHalves` and `F32x16FromHalves` traits with `from_halves` / `low` / `high` / `split`, plus `f32x8<T>::from_halves(token, lo, hi)` and `f32x16<T>::from_halves(token, lo, hi)` generic constructors. Native AVX `vinsertf128` / AVX-512 `vinsertf32x8` / NEON + Wasm128 polyfill as appropriate. Closes the moxcms migration blocker for Double-variant interpolators (#38, 3ccf38d, closes #36).
- Backend delegation: `X64V4Token`, `X64V4xToken`, and `Avx512Fp16Token` now implement `F32x4Backend` and `F32x8Backend` by delegating to `X64V3Token` via the `.v3()` extractor. Previously those tokens only had `F32x16Backend`, so generic code on narrower widths couldn't accept a V4 token at all (#38, 3ccf38d).
- `magetypes/tests/cross_width_adversarial.rs` — 13 adversarial tests including `v4_native_matches_v3_polyfill` (AVX-512 `_mm512_insertf32x8` vs V3 polyfill bit-parity gate), lane-order checks, NaN / ±0 / ±inf round-trips, and a permutation sweep (#38, 3ccf38d).
- `magetypes/tests/bypass_closed.rs` + `magetypes/src/bypass_adversarial.rs` — adversarial soundness suite. 20 `compile_fail` doctests (construction, memory, arithmetic, math, comparison, reduction, bitwise, shift, boolean, bitcast) paired with 12 runtime-sanctioned counterparts. Uses `ScalarToken` so every target exercises the closure (#40, b635ae3).
- Compile-time layout assertions in every generic `*_impl.rs`. Build fails if a token ever gains a non-ZST field (#40, 4197620).

#### Fixed

- NEON `f32x8` polyfill `recip` / `rsqrt` use two-step Newton-Raphson for precision parity with single-width NEON (#40, 6ea5448).
- `_approx` tolerance widened from 1e-3 → 4e-3 to match the ARM Architecture Reference Manual bound for `frecpe` / `frsqrte`; earlier value was tighter than the spec permits and failed under QEMU (#40, 9c48311).
- ARM and WASM polyfill UFCS trait calls thread `self` correctly through every `recip` / `rsqrt` / `rcp_approx` / `rsqrt_approx` path (#40, f2a76fd, 4e31ec9).
- Bench CI: matrix entries like `summon_overhead|archmage ...` were expanded into bash as bare pipe tokens, causing `syntax error near unexpected token '|'` on every runner. Assigning the matrix string to a single-quoted variable first makes bash treat `|` as literal (8089d5f).
- `tests/token_permutations.rs` and `tests/token_infrastructure.rs` gated on `feature = "std"` — both imported `archmage::testing`, which is std-only, so they failed to compile under `cargo test --no-default-features` in `just ci`'s full-integration-test mode. CI's own no-default matrix used `--lib` and sidestepped the issue (fdd502e).

#### Changed

- CI runs magetypes integration tests on aarch64 (via `cross`) and wasm32-wasip1 (via `wasmtime`) targets, not just x86 (#39, 9d34c81).
- Moved magetypes-dependent benches (`asm_patterns`, `cbrt_variants`, `generic_vs_concrete`, `safe_memory_overhead`) from archmage to magetypes. The bench workflow was failing because the magetypes dev-dep was removed from archmage in 0.9.18 (83519ca) but these benches were missed (8c8c9e5).
- `magetypes` allows `clippy::wrong_self_convention` crate-wide. Backend trait methods thread the CPU-feature token through `self` on every method (including `from_*` / `to_*`), which the lint's constructor heuristic doesn't apply to (4fd8f02).

### 0.9.20 — 2026-04-15

#### Fixed

- `#[autoversion]` and `incant!` no longer emit `unused_imports` warnings on archs where every dispatch arm is cfg'd out (notably 32-bit x86 with `[v3, neon, wasm128]`-style tier lists). Downstream crates no longer need to sprinkle `#[cfg_attr(target_arch = "x86", allow(unused_imports))]` on every call site (#34, cae6284)

### 0.9.19 — 2026-04-14

#### Added

- `w512` cargo feature for magetypes gating 512-bit SIMD types (`f32x16`, `f64x8`, `i*x64`, `u*x64`, etc.). Default-on for backwards compatibility. Users who only need W128/W256 can disable default features and skip `w512` for ~25% faster builds. `avx512` implies `w512`. (75a32d6)

#### Changed

- Token tier-tag assertions use per-token `__ARCHMAGE_TIER_TAG` constants instead of `::archmage::` path checks, enabling re-exporters to use `#[arcane]` without requiring downstream crates to depend on archmage directly (6b34824)

#### Fixed

- `#[magetypes]` now propagates doc comments, `#[allow]`, and other attributes to all generated variants — previously stripped them, causing `missing_docs` warnings (#32, f2f8b94)
- Token aliasing compile errors now show `_ARCHMAGE_TOKEN_MISMATCH` in the error instead of anonymous `_`, making the failure immediately diagnosable (ba5ef4d)

### 0.9.16 — 2026-04-01

#### Scalar rounding now matches hardware (ties-to-even)

The scalar backend's `round()` and `to_i32_round()` now use IEEE 754 round-to-nearest-even, matching the behavior of SSE `cvtps2dq`, AVX2 `vcvtps2dq`, NEON `vcvtnq_s32_f32`, and WASM `f32x4.nearest`. Previously, the scalar fallback used ties-away-from-zero (`f32::round()` semantics), causing dispatch parity failures — e.g., a 47-byte divergence in zenjpeg's encoder when comparing scalar vs SIMD output.

New `nostd_math::roundevenf` and `nostd_math::roundeven` functions are available for `no_std` code that needs IEEE 754 default rounding.

#### Token disable tests no longer flaky

Tests that call `dangerously_disable_token_process_wide()` now hold `lock_token_testing()`, preventing races when tests run in parallel.

### 0.9.11 — 2026-03-24

#### `#[autoversion]` — tokenless mode + ScalarToken nesting

`#[autoversion]` no longer requires a `SimdToken` parameter. Write plain functions:

```rust
#[autoversion]
fn sum(data: &[f32]) -> f32 { data.iter().sum() }

let result = sum(&data);
```

Three token forms:

| Parameter | Dispatcher signature | Use case |
|-----------|---------------------|----------|
| *(none)* | Token-free | **Recommended** for new code |
| `_: ScalarToken` | Keeps ScalarToken | **incant! nesting** — no bridge needed |
| `_: SimdToken` | Token stripped | **Deprecated** — use tokenless or ScalarToken |

**ScalarToken nesting** — hand-written SIMD + autoversioned fallback, zero boilerplate:

```rust
fn process(data: &[f32]) -> f32 {
    incant!(process(data), [v4, scalar])
}

#[arcane(import_intrinsics)]
fn process_v4(_: X64V4Token, data: &[f32]) -> f32 { /* AVX-512 intrinsics */ }

#[autoversion(v3, neon)]
fn process_scalar(_: ScalarToken, data: &[f32]) -> f32 {
    data.iter().sum()  // auto-vectorized, dispatches v3/neon/scalar internally
}
```

`process_scalar` IS the autoversion dispatcher. `incant!` calls it with ScalarToken — signature matches directly.

#### Deprecations

- **`SimdToken` in `#[autoversion]`**: Emits deprecation warning. `SimdToken` is a trait, not a type — it can't appear in compiled signatures. Use tokenless or `ScalarToken`.

#### Errors

- **Concrete tokens in `#[autoversion]`** (`X64V3Token`, `NeonToken`, etc.): Now produces a clear compile error directing users to `#[arcane]` or `#[rite]` for single-token functions.

#### `default` tier — tokenless fallback

New `default` tier for `incant!`, `#[autoversion]`, and `#[magetypes]`. Like `scalar` but calls `_default(args)` without any token:

```rust
fn process(data: &[f32]) -> f32 {
    incant!(process(data), [v4, default])
}

#[arcane(import_intrinsics)]
fn process_v4(_: X64V4Token, data: &[f32]) -> f32 { /* intrinsics */ }

#[autoversion(v3, neon)]
fn process_default(data: &[f32]) -> f32 {
    data.iter().sum()  // tokenless — no ScalarToken, no bridge
}
```

`scalar` and `default` are mutually exclusive. If neither is listed, `scalar` is auto-appended for backwards compatibility.

#### Docs

Comprehensive autoversion docs: name collision patterns, incant! nesting (bridgeless via `default` and via `ScalarToken`), feature-gated tiers, const generics, method patterns, when-to-use comparison.

### 0.9.10 — 2026-03-24

#### Deprecations

- **Width traits deprecated**: `Has128BitSimd`, `Has256BitSimd`, `Has512BitSimd` now emit `#[deprecated]` warnings. `Has256BitSimd` is actively misleading (enables AVX, not AVX2). Use concrete tokens (`X64V3Token`) or tier traits (`HasX64V2`, `HasX64V4`). Will be removed in v1.0.

- **`Avx2FmaToken` alias deprecated**: Misleading name — V3 includes BMI1/2, F16C, and more, not just AVX2+FMA. Use `X64V3Token` or `Desktop64`.

- **Missing `scalar` in explicit `incant!` tier lists**: Now emits a deprecation warning. `incant!` always calls `fn_scalar()` as the final fallback — not listing it hides this requirement. Will become a compile error in v1.0.

#### Infrastructure

- Trait deprecation driven from `token-registry.toml` via `deprecated` field.
- Token alias deprecation via `deprecated_aliases` map in `token-registry.toml`.
- Generator handles `#[allow(deprecated)]` on all internal references.

### 0.9.9 — 2026-03-24

#### Backwards compat fix for explicit tier lists

`incant!` with explicit `[v4, v3, neon]` tier lists now always auto-applies the `(avx512)` feature gate to v4/v4x — matching 0.9.5 behavior. 0.9.8 only applied this for default tier lists, breaking zenresize and zensim whose published code uses `[v4, v3]` with cfg-gated `_v4` functions.

#### CI

Added downstream compat tests for zensim and zenpixels-convert (both depend on linear-srgb which uses the `[v4, v3, neon]` pattern).

### 0.9.8 — 2026-03-24

#### Feature-gated tiers: `tier(feature)` syntax

New syntax for conditionally dispatching to tiers based on the calling crate's cargo features. Works across all dispatch macros:

```rust
// incant! — dispatch gated on calling crate's "avx512" feature
incant!(foo(x), [v4(avx512), v3, neon, scalar])

// #[arcane] — combined arch + feature cfg guard (replaces manual #[cfg(all(...))])
#[arcane(import_intrinsics, cfg(avx512))]
fn process_v4(_token: X64V4Token, data: &mut [f32]) { ... }

// #[rite] — same for single and multi-tier
#[rite(v4, import_intrinsics, cfg(avx512))]
fn helper() { ... }

// #[autoversion] — full dispatch when feature on, scalar-only when off
#[autoversion(cfg(simd))]
fn process(_token: SimdToken, data: &[f32]) -> f32 { ... }
```

- `tier(feature)` wraps dispatch in `#[cfg(feature = "feature")]` — checks the *calling crate's* features, not archmage's. No `#[allow(unexpected_cfgs)]` emitted (the user explicitly declared the feature).
- **Default tiers** auto-apply `(avx512)` to v4/v4x with `#[allow(unexpected_cfgs)]` — graceful degradation for crates that don't define an avx512 feature.
- **`#[arcane(cfg(feat))]`** generates `#[cfg(all(target_arch = "...", feature = "feat"))]` — replaces the manual `#[cfg(all(target_arch = "x86_64", feature = "avx512"))]` pattern.
- **`#[autoversion(cfg(feat))]`** emits two dispatchers: full dispatch under `#[cfg(feature)]`, scalar-only under `#[cfg(not(feature))]`.

#### `#[autoversion]` macro_rules! hygiene fix

`#[autoversion]` now uses `return` instead of `break '__dispatch` in the generated dispatcher. This fixes a label hygiene issue where `#[autoversion]` applied inside `macro_rules!` would fail with "undeclared label `'__dispatch`". The labeled block's span was in the proc macro context while the function body was in the `macro_rules!` context. `return` has no hygiene issues since it's a keyword.

`incant!` still uses labeled blocks (it's used as an expression where `return` would exit the enclosing function).

### 0.9.7 — 2026-03-24

#### Backwards compatibility fix

- **`incant!`/`#[magetypes]` with explicit `[v4, ...]` tier lists** — AVX-512 tiers are now silently skipped when the `avx512` feature is off, even in explicit tier lists. This matches the old behavior where v4 dispatch arms were cfg-gated, but via the correct mechanism (expansion-time check on archmage-macros, not `#[cfg(feature)]` in output). Crates like linear-srgb that use `incant!(foo(x), [v4, v3, neon])` with cfg-gated `_v4` functions now work without changes.

### 0.9.6 — 2026-03-24

#### Bug fixes

- **`i16x16`/`u16x16` bitmask correctness** — `bitmask()` was returning incorrect results on x86_64 AVX2: lanes 8-15 were always zero. Root cause: `_mm256_packs_epi16(shifted, shifted)` interleaves within 128-bit lanes, producing wrong lane ordering. Fix: extract 128-bit halves first, then use `_mm_packs_epi16(lo, hi)` for correct order. Fixed in both the raw W256 types and the generic backend implementations. ([#16])

- **`#[arcane]` lint attribute propagation** — `#[allow(clippy::too_many_arguments)]` and similar lint-control attributes (`#[expect]`, `#[deny]`, `#[warn]`, `#[forbid]`) now propagate to the generated dispatch wrapper in both sibling mode (default) and nested mode. Previously, clippy would lint the generated code even when the user explicitly suppressed the warning. ([#17])

- **`#[autoversion]` v4/v4x variants no longer require `avx512` feature** — `#[autoversion]` generates scalar code compiled with `#[target_feature]`, so the `avx512` cargo feature was never needed. Previously, v4/v4x variants were silently eliminated by `#[cfg(feature = "avx512")]` in macro output — which checked the *calling crate's* features (always wrong for downstream crates). Now v4/v4x variants are always generated.

#### avx512 feature gating overhaul

The `avx512` cargo feature handling was redesigned. The old approach emitted `#[cfg(feature = "avx512")]` in proc-macro output, which checked the calling crate's features instead of archmage's — always wrong for downstream crates, and triggering `unexpected_cfgs` warnings on modern rustc.

**New behavior:**

- **`avx512` feature propagated to `archmage-macros`** — macros check `cfg!(feature = "avx512")` at expansion time on their own crate, not via `#[cfg]` in output.
- **`#[autoversion]`** — always generates v4/v4x (scalar code, no safe memory ops needed).
- **`incant!`/`#[magetypes]` default tiers** — include v4 only when `avx512` is enabled. Without it, dispatch gracefully skips v4.
- **`#[arcane(import_intrinsics)]`/`#[rite(import_intrinsics)]` with AVX-512 tokens** — clear `compile_error!` when `avx512` is not enabled, telling users exactly what to add to `Cargo.toml`. Works for all token spellings: concrete (`X64V4Token`, `Avx512Token`, `Server64`), trait bounds (`impl HasX64V4`), and generics (`T: HasX64V4`).
- **`#[arcane]`/`#[rite]` without `import_intrinsics`** — always works with any token. Value intrinsics don't need the cargo feature.
- **No `#[cfg(feature = "...")]` ever emitted in macro output** — eliminates `unexpected_cfgs` warnings entirely.

#### Testing

- 192 bitmask correctness tests covering all 24 integer SIMD types (W128/W256/W512).
- No-features integration test crate (`archmage-no-features-test`) with `#![deny(warnings)]`.
- 5 standalone avx512-cfg-test crates verifying every feature gating scenario.
- Token infrastructure tests now serialized in CI to prevent races from process-wide state mutations.

[#16]: https://github.com/imazen/archmage/issues/16
[#17]: https://github.com/imazen/archmage/issues/17

### 0.9.5 — 2026-03-09

#### Transcendental accuracy improvements

- **`exp2_midp`: floor → round-to-nearest split** — Splitting the input into integer and fractional parts now uses round-to-nearest instead of floor, keeping |frac| ≤ 0.5 instead of [0, 1). This eliminates the accuracy hot spot near integer boundaries where the polynomial was evaluating at frac ≈ 1.0. The integer part is clamped to 127 to prevent the `(n+127)<<23` bit trick from overflowing. Accuracy is now uniform across all input regions (1 ULP for evenly-spaced inputs, 63 ULP worst case overall). Applied on all platforms (x86, ARM, WASM, generic).

- **`exp2_midp` overflow threshold**: changed from `> 128` to `>= 128`. Since 2^128 > f32::MAX, `exp2_midp(128.0)` now correctly returns inf instead of ~3.4e38.

- **`exp2_midp` underflow limit**: tightened from -150 to -126. Inputs in [-150, -126] were producing garbage via the bit trick (which can't construct denormal floats). Now returns 0 for all inputs below -126.

- **`pow_lowp(0, n)` for positive n**: now returns 0 instead of NaN. The zero-mask was being applied before the exp2 computation instead of after.

- **`cbrt` zero handling**: `cbrt(±0)` now returns ±0 (preserving sign) instead of producing small nonzero values from the bit-hack initial guess.

- **Accuracy improvements** (max ULP vs std, measured on x86-64):
  - `exp2_midp`: 132 → 63 ULP
  - `exp_midp`: 256+ → 58 ULP
  - `pow_midp` (n=0.5): 149 → 9 ULP
  - `pow_midp` (n=2): ~130 → 16 ULP
  - `pow_midp` (n=3): ~150 → 55 ULP

- **No performance impact**: round instruction costs the same as floor (same opcode, different rounding mode bit). The added `min(xi, 127)` is one extra SIMD min instruction.

### 0.9.4 — 2026-03-08

Multi-tier `#[rite]`, `#[inline(always)]` wrappers, improved cbrt, docs overhaul.

#### `#[rite]` multi-tier support

`#[rite]` now supports three modes:

- **Token-based** (`#[rite]`): reads the token type from the function signature (existing behavior)
- **Tier-based** (`#[rite(v3)]`): specifies features via tier name, no token parameter needed (existing behavior)
- **Multi-tier** (`#[rite(v3, v4, neon)]`): generates a suffixed variant for each tier (`fn_v3`, `fn_v4`, `fn_neon`), each with its own `#[target_feature]` and `#[cfg(target_arch)]`

Multi-tier lets you write one function body and get per-tier compiled variants — like `#[autoversion]` but for internal SIMD functions (no dispatcher generated). Each variant is safe to call from matching `#[arcane]` or `#[rite]` contexts (Rust 1.86+). Single-tier behavior is unchanged — no suffix is added.

```rust
#[rite(v3, v4, neon)]
fn scale(data: &[f32; 4], factor: f32) -> [f32; 4] {
    [data[0] * factor, data[1] * factor, data[2] * factor, data[3] * factor]
}
// Generates: scale_v3(), scale_v4(), scale_neon()
```

#### `#[inline(always)]` on `#[arcane]` wrappers

`#[arcane]` now generates `#[inline(always)]` on the safe wrapper function. Previously the wrapper had no inline hint, which could prevent LLVM from inlining the dispatch trampoline. If you had `#[inline(always)]` on the function yourself, the macro strips it to avoid the duplicate-attribute warning (which Rust is phasing into a hard error).

#### `incant!` explicit tiers: `scalar` recommended

When using explicit tier lists with `incant!`, always include `scalar`: `incant!(sum(data), [v3, neon, scalar])`. This documents the mandatory fallback path. Currently `scalar` is auto-appended if omitted for backwards compatibility; this will become a compile error in v1.0.

#### Improved `cbrt` (cube root)

- `cbrt_midp` now uses 2-iteration Halley refinement (was Newton-Raphson). ~2 ULP max error across the full f32 range, down from ~4 ULP.
- `cbrt_lowp` uses 1-iteration Halley. ~22 ULP max error, faster than midp.
- Added `cbrt_lowp`/`cbrt_midp` with `_unchecked` and `_precise` variants.
- All variants handle negative inputs, zero, NaN, and infinity correctly.
- Added scalar `ScalarToken` implementations for all cbrt variants.

#### `macros` feature is now always-on

The `macros` cargo feature is now a no-op — macros (`#[arcane]`, `#[rite]`, `incant!`, etc.) are always available. The feature flag still exists so `features = ["macros"]` doesn't break existing code.

#### Documentation overhaul

- **README**: safety model diagram showing Rust's `#[target_feature]` call rules and how archmage makes dispatch sound. Macro selection flowchart (`#[arcane]` vs `#[rite]` vs `#[autoversion]` vs `incant!`). Tier naming conventions table. Both `#[rite]` syntaxes with code examples. Expanded testing section with `testable_dispatch`, `CompileTimePolicy`, and `lock_token_testing()`.
- **All docs**: updated `incant!` examples to include `scalar` in explicit tier lists.

#### Other fixes

- Use `f64::clamp()` instead of manual min/max pattern.
- User `#[inline(always)]` on `#[arcane]`/`#[rite]` functions no longer causes duplicate attribute warnings.
- `#[rite]` strips user `#[inline]` attributes to avoid conflicts with its own `#[inline]`.

### 0.9.3 — 2026-03-05

Fixed `no_std` compilation on bare-metal targets, added `no_std` CI enforcement.

- **Fixed `no_std` on aarch64/WASM bare metal** — ARM and WASM `f64x2` transcendentals (`log2_lowp`, `exp2_lowp`, `ln_lowp`, `exp_lowp`, `log10_lowp`, `pow_lowp`) used `f64` inherent methods (`.log2()`, `.exp2()`, etc.) that only exist with `std`. Added scalar polynomial approximations to `nostd_math` using the same coefficients as the x86 SIMD implementations.

- **Mandatory `no_std` CI checks** — CI now auto-installs and compiles against `aarch64-unknown-none` and `thumbv7m-none-eabi` targets. Host-target `--no-default-features` checks don't catch `std` leaks because libstd is always linkable on the host; cross-target checks are required to catch them.

- **`just test-nostd`** — new justfile target runs `no_std` compilation checks and tests for all crates.

- **Bitmask tests handle missing runtime detection** — tests now skip gracefully when `summon()` returns `None` (happens under `no_std` without `-Ctarget-cpu`) instead of panicking.

### 0.9.2 — 2026-03-05

Const generic support for `#[autoversion]` and `#[arcane]`, semver-checks CI.

- **Const generic support** — `#[autoversion]`, `#[arcane]` (sibling mode), and `#[arcane]` (nested mode) now forward const generic parameters via turbofish in generated dispatch/wrapper calls. Previously, const generics that couldn't be inferred from argument types alone (e.g., `<const BPP: usize>` used only in the function body) caused `E0282: type annotations needed`. This matches `multiversion`'s `#[multiversed]` behavior.

  ```rust
  // Now works — CHUNK forwarded via turbofish in dispatcher
  #[autoversion]
  fn fill_row<const BPP: usize>(_token: SimdToken, data: &[u8]) { ... }

  fill_row::<3>(&data); // Dispatcher calls fill_row_v3::<3>(...)
  ```

- **Semver-checks CI** — new `semver-checks.yml` workflow runs `cargo-semver-checks` on every PR for all three crates, catching accidental breaking changes before merge.

- **22 new const generic tests** — covers `#[autoversion]` and `#[arcane]` with: basic const generics, body-only const generics, return-type-only, multiple const generics, mixed type+const generics, lifetimes, self receivers, `_self = Type` nested mode, explicit tiers, and direct variant calls with turbofish.

### 0.9.1 — 2026-03-05

Generic `f32x16<T>` transcendentals, bitmask bug fix, `#[autoversion]` improvements.

- **Fixed i16x16/u16x16 bitmask** — `_mm256_packs_epi16` lane interleaving caused lanes 8-15 to be dropped on x86_64. The fix uses per-lane `_mm256_extract_epi16` + manual bit assembly, matching the pattern used for other element sizes.

- **`#[autoversion]` self receiver fix** — inherent methods with `self`/`&self`/`&mut self` now work without `_self = Type`. The `_self` parameter is only needed for trait impl delegation (nested mode). Previously, `#[autoversion]` incorrectly required `_self` for all self receivers.

- **Generated functions are private** — `#[autoversion]` variants and `#[arcane]` sibling functions no longer inherit the user's visibility. Only the dispatcher (for `#[autoversion]`) or the safe wrapper (for `#[arcane]`) gets the original visibility. This prevents leaking internal implementation functions.

- **`#[autoversion]` reference page** — comprehensive documentation at `docs/site/content/archmage/dispatch/autoversion.md` covering all parameters, tier tables, dispatch flow, and usage patterns.

- **`F32x16Convert` trait** — new backend trait enabling bitcast and numeric conversion between `f32x16` and `i32x16`. Implemented for all backends: X64V3Token (2×256-bit polyfill), X64V4Token/X64V4xToken (native AVX-512), NeonToken (4×128-bit polyfill), Wasm128Token (4×128-bit polyfill), ScalarToken.

- **Generic `f32x16<T>` transcendentals** — `pow_midp`, `log2`, `exp2`, `ln`, `exp`, `log10`, `cbrt` (all with `_lowp`/`_midp`, `_unchecked`, `_precise` variants). Same polynomial approximations as `f32x4<T>` and `f32x8<T>`, works on any backend that implements `F32x16Convert`.

- **`f32x16<T>` ↔ `i32x16<T>` conversion methods** — `bitcast_to_i32`, `from_i32_bitcast`, `to_i32`, `to_i32_round`, `from_i32` on `f32x16<T>`; `bitcast_to_f32`, `to_f32` on `i32x16<T>`.

- **Comprehensive bitmask tests** — correctness tests for all 24 generic SIMD integer types (W128/W256/W512, signed/unsigned, 8/16/32/64-bit) covering individual lanes, cross-boundary patterns, all-set, and all-clear.

- **30 `#[autoversion]` integration tests** — plain self receivers, owned self, explicit tiers, wildcards, tuple/Option returns, in-place mutation, scalar/v3 variant direct calls.

- **34 f32x16 tests** covering transcendentals, conversions, edge cases, roundtrips, cross-backend consistency, and generic function usage.

### 0.9.0 — 2026-03-04

Sibling expansion, cfg-out default, macro options, `import_intrinsics`.

**BREAKING:** `#[arcane]` and `#[rite]` now cfg-out functions on non-matching architectures by default (no unreachable stub). Code referencing these functions on wrong platforms without `#[cfg]` guards will fail to compile. **Migration:** Add `#[arcane(stub)]` / `#[rite(stub)]` to restore old behavior, or use `#[cfg(target_arch)]` guards, or use `incant!` (unaffected — already cfg-gates dispatch calls).

**BREAKING:** The `safe_unaligned_simd` cargo feature is gone — the dependency is now always included. `import_intrinsics` (new in 0.9) generates combined intrinsics modules that re-export `safe_unaligned_simd`'s reference-based memory ops alongside `core::arch`, so the dependency is no longer optional. A no-op `safe_unaligned_simd` feature flag exists for backwards compatibility — `features = ["safe_unaligned_simd"]` won't break, it just does nothing. If you were using `default-features = false` to exclude it, note that the `safe_unaligned_simd` crate is now always pulled in (it's small and `no_std`).

- **Sibling expansion (default)** — `#[arcane]` now generates a sibling `__arcane_fn` with `#[target_feature]` at the same scope, plus a safe wrapper. Both functions share the `impl` block, so `self`, `Self`, and associated constants work naturally in methods. No more `_self` boilerplate for inherent methods.

- **Nested expansion (opt-in)** — `#[arcane(nested)]` uses the old inner-function approach. `#[arcane(_self = Type)]` implies nested. **Required for trait impls** — sibling expansion adds `__arcane_fn` which isn't in the trait definition.

- **Cfg-out default** — On wrong architectures, `#[arcane]` and `#[rite]` emit no code at all. Less dead code. `incant!` is unaffected (already cfg-gates each tier).

- **`stub` param** — `#[arcane(stub)]` and `#[rite(stub)]` generate `unreachable!()` stubs on wrong architectures, restoring previous cross-platform behavior for dispatch patterns that reference functions without `#[cfg]` guards.

- **LightFn (internal)** — Proc macro now parses only the function signature into AST, leaving the body as opaque `TokenStream`. Saves ~2ms per function. Token-level `Self`/`self` replacement instead of syn `Fold`.

- **`import_intrinsics` parameter** — `#[arcane(import_intrinsics)]` and `#[rite(import_intrinsics)]` inject `use archmage::intrinsics::{arch}::*` into the function body. This brings all `core::arch` types and value intrinsics into scope alongside [`safe_unaligned_simd`](https://crates.io/crates/safe_unaligned_simd)'s reference-based memory ops. Rust's name resolution makes explicit re-exports shadow glob imports, so `_mm256_loadu_ps` resolves to the safe version (takes `&[f32; 8]`) automatically. Combined with Rust 1.87+ making value intrinsics safe inside `#[target_feature]`, this means zero `unsafe` in your SIMD code — `#![forbid(unsafe_code)]` compatible.

- **Combined intrinsics modules** — `archmage::intrinsics::{x86_64, x86, aarch64, wasm32}` glob-import `core::arch` and explicitly re-export every `safe_unaligned_simd` function. Auto-generated by `cargo xtask generate`. These modules are what `import_intrinsics` injects.

- **`#[autoversion]`** — new single-attribute macro that generates architecture-specific function variants *and* a runtime dispatcher from one annotated function. Write a plain scalar loop with a `SimdToken` placeholder parameter; `#[autoversion]` clones it per tier (v4, v3, neon, wasm128, scalar by default), replaces `SimdToken` with each concrete token type in the signature, wraps non-scalar variants in `#[arcane]` for `#[target_feature]`, and emits a dispatcher function (same name, `SimdToken` param removed) that calls the best variant at runtime via `Token::summon()`.

  - **Signature-only replacement** — only the `SimdToken` type annotation in the parameter list is swapped. The function body is never reparsed (uses `LightFn`'s opaque body), keeping compile times low. Compare with `#[magetypes]` which does full text substitution including the body.

  - **Explicit tiers** — `#[autoversion(v3, v4, v4x, neon, arm_v2, wasm128)]`. `scalar` is always appended implicitly. Unknown tier names produce a compile error. Tiers are sorted by dispatch priority automatically.

  - **Self receivers** — inherent methods with `self`/`&self`/`&mut self` work naturally (fixed in 0.9.1 — originally required `_self = Type`). For trait impl delegation, use `#[autoversion(_self = Type)]` with `_self` in the body.

  - **Trait method delegation** — trait impl methods can't expand to multiple siblings, so `#[autoversion]` can't be used directly on them. Documented delegation pattern: trait method calls an autoversioned inherent method.

  - **Generated variants are private** — individually callable within the module, `incant!`-compatible, with `#[cfg(target_arch)]` and `#[cfg(feature)]` guards matching each tier. Only the dispatcher inherits the user's visibility.

  - **74 unit tests** — argument parsing, `SimdToken` parameter discovery, tier resolution, AST replacement for all known tiers, dispatcher parameter removal and wildcard renaming, tier descriptor properties, suffix_path.

- **MSRV 1.89** — required for stabilized target features and intrinsics. On x86, Rust 1.89 stabilizes `avx512fp16`, `sm3`, `sm4`, `kl`, and `widekl` target features, plus additional AVX-512 intrinsics and target features. These are needed for archmage's token-to-feature mappings and `#[target_feature]` attributes emitted by `#[arcane]`.

### 0.8.3 — 2026-02-19

Complete `X64CryptoToken` integration with `incant!` dispatch.

- **`x64_crypto` tier in `incant!`** — dispatch to `X64CryptoToken` via explicit tier lists: `incant!(func(data), [v4x, x64_crypto, arm_v2, neon_aes])`. Priority 25 (between v3=30 and v2=20), so crypto is tried before plain v2.

- **`IntoConcreteToken::as_x64_crypto()`** — safe downcasting to `X64CryptoToken` for passthrough dispatch.

- **Prelude** — `X64CryptoToken` now re-exported from `archmage::prelude::*`.

### 0.8.2 — 2026-02-19

New `X64CryptoToken` for PCLMULQDQ + AES-NI.

- **`X64CryptoToken`** — new leaf token off `X64V2Token` providing `pclmulqdq` and `aes` features. PCLMULQDQ and AES-NI are not part of the psABI v2 spec (Nehalem 2008 and some VMs lack them), so they belong in a dedicated token rather than in `X64V2Token`. Available on Westmere (2010)+, Bulldozer+, Silvermont+, all Zen. Use for CRC-32 folding, AES encryption, and GF(2) polynomial arithmetic. Dispatch tier name: `x64_crypto`.

- **Reverts 0.8.1** — removed `pclmulqdq` and `aes` from `X64V2Token` and all higher tokens (V3, V4, V4x, FP16). V2 now matches the psABI spec exactly.

### 0.8.1 — 2026-02-18 [YANKED]

Incorrectly added PCLMULQDQ/AES-NI to V2 baseline. These are not in the psABI v2 spec — Nehalem (2008) and QEMU's x86-64-v2 CPU model lack them. Use 0.8.2's `X64CryptoToken` instead.

### 0.8.0 — 2026-02-18

ARM compute tiers, better macro diagnostics, edition 2024.

- **`Arm64V2Token` and `Arm64V3Token`** — new compute-tier tokens for AArch64, analogous to x86's V2/V3/V4 hierarchy. V2 covers Cortex-A55+, Apple M1+, Graviton 2+ (adds CRC, RDM, DotProd, FP16, AES, SHA2 over baseline NEON). V3 covers Cortex-A510+, Apple M2+, Snapdragon X, Graviton 3+ (adds FHM, FCMA, SHA3, I8MM, BF16). Both tokens work with `#[arcane]`, `#[rite]`, `incant!`, and `#[magetypes]`.

- **`HasArm64V2` and `HasArm64V3` traits** — tier traits for generic bounds over the new ARM compute tiers, matching the pattern of `HasX64V2`/`HasX64V4`.

- **`incant!` tiers `arm_v2` and `arm_v3`** — dispatch to ARM compute tiers in explicit tier lists: `incant!(process(data), [v3, arm_v2, arm_v3, neon])`.

- **`IntoConcreteToken` gains `as_arm_v2()` and `as_arm_v3()`** — safe downcasting to the new ARM tokens.

- **Featureless trait rejection** — `#[arcane]` and `#[rite]` now give a specific error when you use `SimdToken` or `IntoConcreteToken` as a token bound. These traits carry no CPU features, so the macros can't emit `#[target_feature]`. The error message explains why and suggests concrete tokens or feature traits like `HasX64V2`.

- **`detect_features` example** — new example (`cargo run --example detect_features`) that prints all detected SIMD capabilities on the current CPU.

- **Edition 2024** — `archmage-macros` upgraded from Rust edition 2021 to 2024 (requires rustc 1.89+). `archmage` and `magetypes` were already on edition 2024.

### 0.7.1 — 2026-02-14

Docs, warnings, and magetypes 0.7.0.

- **Documentation: token type is the feature selector** — all docs (lib.rs, README, PERFORMANCE.md, spec.md, magetypes README) now explain that `#[arcane]` and `#[rite]` parse the token type from your function signature to determine which `#[target_feature]` to emit. Passing the same token through your call hierarchy keeps features consistent; mismatched types create optimization boundaries.

- **Documentation: `#[arcane]` wrapper vs `#[rite]` direct** — clarified that `#[arcane]` generates a wrapper function to cross the `#[target_feature]` boundary without `unsafe` at the call site, but that wrapper *is* the optimization boundary. `#[rite]` applies `#[target_feature]` + `#[inline]` directly with no wrapper. `#[rite]` should be the default; `#[arcane]` only at entry points.

- **Zero compiler warnings** — fixed all warnings across xtask (14), tests, and examples. Removed unused imports, unnecessary `unsafe` blocks (safe since Rust 1.87), and minor clippy lints.

- **Fixed rustdoc warning** — escaped `#[arcane]` doc link in X64V1Token.

- **`magetypes` 0.7.0** — version aligned with archmage 0.7.0 dependency.

### 0.7.0 — 2026-02-13

New token, explicit dispatch control, and docs refresh.

- **`X64V1Token` / `Sse2Token`** — baseline x86_64 token covering SSE + SSE2. Rust 1.87+ made intrinsics safe inside `#[target_feature]` functions, but that means even `_mm_add_ps` requires a `#[target_feature(enable = "sse2")]` context. Without a token to enter that context, `#![forbid(unsafe_code)]` crates couldn't call baseline SIMD intrinsics at all. `X64V1Token::summon()` succeeds on every x86_64 CPU (SSE2 is mandatory for the architecture), so it compiles down to nothing — but it gives you the `#[target_feature]` gate you need.

- **Explicit tier lists for `incant!`** — control which dispatch tiers are attempted:

  ```rust
  // Only dispatch to V1, V3, and NEON (plus implicit scalar fallback)
  pub fn sum(data: &[f32]) -> f32 {
      incant!(sum(data), [v1, v3, neon])
  }
  ```

  Without a tier list, `incant!` tries all tiers and you need `_v2`, `_v3`, `_v4`, `_neon`, `_wasm128`, and `_scalar` variants. With a tier list, you only write the variants you care about. Scalar is always implicit.

- **Explicit tier lists for `#[magetypes]`** — same idea, applied to code generation:

  ```rust
  #[magetypes([v3, neon])]
  fn process(token: Token, data: &[f32]) -> f32 { ... }
  // Generates: process_v3, process_neon, process_scalar
  ```

- **`testable_dispatch` feature** — renamed from `disable_compile_time_tokens`. The old name described the mechanism; the new name says what it's for. Enable it in dev-dependencies so `for_each_token_permutation()` and `dangerously_disable_token_process_wide()` work even when compiled with `-Ctarget-cpu=native`.

- **Documentation refresh** — updated safety model docs, token reference, and README to cover V1 token, tier lists, and the `dangerously_disable_tokens_except_wasm` API.

### 0.6.1 — 2026-02-12

- **`archmage::testing` module** — `for_each_token_permutation()` runs a closure for every unique combination of SIMD tokens disabled, testing all dispatch fallback tiers on native hardware. Handles cascade hierarchy, mutex serialization, panic-safe re-enable, and deduplication of equivalent effective states. On an AVX-512 machine this produces 5–7 permutations; on Haswell-era, 3.

  ```rust
  use archmage::testing::{for_each_token_permutation, CompileTimePolicy};

  #[test]
  fn dispatch_works_at_all_tiers() {
      let report = for_each_token_permutation(CompileTimePolicy::Warn, |perm| {
          let result = sum_squares(&data);
          assert!((result - expected).abs() < 1e-1, "failed at: {perm}");
      });
      assert!(report.permutations_run >= 2);
  }
  ```

- **`CompileTimePolicy` enum** — `Warn` (silent, collect in report), `WarnStderr` (also prints), `Fail` (panics with exact compiler flags to fix). Wire an env var for CI enforcement.

### 0.6.0 — 2026-02-12

Cross-platform hardening, testability, and CI infrastructure.

- **Test every dispatch path without cross-compilation.** Disable individual tokens or kill all SIMD at once to force your code through scalar and lower-tier fallbacks — on your native hardware, in your existing test suite:

  ```rust
  use archmage::{X64V3Token, SimdToken, dangerously_disable_tokens_except_wasm};

  #[test]
  fn scalar_fallback_produces_same_results() {
      let result_simd = my_function(&data);

      // Kill V3 (AVX2+FMA) — summon() now returns None
      X64V3Token::dangerously_disable_token_process_wide(true).unwrap();
      let result_scalar = my_function(&data);
      X64V3Token::dangerously_disable_token_process_wide(false).unwrap();

      assert_eq!(result_simd, result_scalar);
  }

  #[test]
  fn everything_works_without_simd() {
      dangerously_disable_tokens_except_wasm(true).unwrap();
      // entire test runs through scalar fallbacks
      run_full_integration_test();
      dangerously_disable_tokens_except_wasm(false).unwrap();
  }
  ```

  Disabling V2 cascades to V3/V4/Modern/Fp16. Disabling NEON cascades to Aes/Sha3/Crc. Per-token `manually_disabled()` lets you query the current state.

- **Cross-architecture SIMD API consistency** — final alignment pass across all platforms
- **Coverage tests** — targeted tests for stubs, `forge()`, `disable()`, `detect` helpers, and `IntoConcreteToken` on ARM/WASM stubs
- **Feature combination CI** — 8 feature combos tested (no-default, individual, pairs, all-features) plus aarch64 coverage with codecov flag-based merging
- **Cross-platform CI** — ARM, WASM, and i686 compilation verified; arch guards on platform-specific tests
- **Performance documentation** — DCT-8 and cross-token nesting benchmarks consolidated into `docs/PERFORMANCE.md`
- **SIMD reference mdbook** — searchable docs with ASM-verified load/store patterns
- **Feature flag strings and `AUDITING.md`** — `DISABLE_TARGET_FEATURES` string per token tells auditors exactly which RUSTFLAGS to set
- **Codegen quality** — replaced 330 `writeln!` chains with `formatdoc!` across token_gen.rs and main.rs
- **Miri CI stability** — isolated target dirs, pinned nightly, gated platform-specific tests

### 0.5.0 — 2025-12-20

Macro system overhaul and performance infrastructure.

- **`#[rite]` macro** — inner SIMD helpers with `#[target_feature]` + `#[inline]`. Use this by default; `#[arcane]` only at entry points. Benchmarked: calling `#[arcane]` per iteration costs 4-6x vs `#[rite]` inlining.
- **`incant!` macro** — runtime dispatch across `_v3`, `_v4`, `_neon`, `_wasm128`, `_scalar` suffixed functions
- **`#[magetypes]` macro** — replaces `#[multiwidth]`. Generates platform-specific variants from a generic `Token` parameter.
- **`ScalarToken`** — always-available fallback token for `incant!` dispatch
- **`IntoConcreteToken`** — safe upcasting with `as_x64v3()`, `as_x64v4()`, etc.
- **Atomic `summon()` caching** — 2-6x faster detection after first call (~1.3 ns cached, 0 ns when compiled away)
- **`compiled_with()` rename** — `guaranteed()` → `compiled_with()` for clarity
- **Token disable mechanism** — per-token `.disable(true)` for testing
- **NEON runtime detection fix** — no longer assumes NEON on AArch64 (broken on some Android/Linux kernels)
- **`SimdToken` sealed** — removed unsound `From` impls, added `forge()` for `unsafe` token construction
- **Per-token namespace modules** — `archmage::x64v3::Token`, `archmage::neon::Token`, etc.
- **Prelude module** — `use archmage::prelude::*` for tokens, traits, macros, intrinsics, and memory ops
- **`implementation_name()`** — all magetypes vectors report their backing implementation
- **Cross-architecture stubs** — all tokens compile on all platforms; `summon()` returns `None` on wrong arch
- **Removed `#[multiwidth]`** — replaced by `#[magetypes]`
- **Removed `bytemuck` dependency** — token-gated cast methods instead
- **`safe_unaligned_simd` integration** — re-exported via prelude, reference-based loads/stores

### 0.4.0 — 2025-11-15

Full cross-platform parity.

- **`token-registry.toml`** — single source of truth for all token definitions, feature sets, and trait mappings. Code generation reads this; validation checks against it.
- **API parity: 270 → 0 issues** — every W128 SIMD type has identical methods across x86, ARM, and WASM
- **ARM transcendentals** — full lowp + midp coverage: log2, exp2, ln, exp, log10, pow, cbrt for f32x4; lowp for f64x2
- **WASM transcendentals** — cbrt_midp, f64x2 log10_lowp, complete `_unchecked` and `_precise` suffix variants
- **ARM/WASM block ops** — interleave, deinterleave, transpose for all W128 types
- **x86 byte shift polyfills** — i8x16/u8x16 shl, shr, shr_arithmetic
- **WASM u64x2 ordering comparisons** — simd_lt/le/gt/ge via bias-to-signed polyfill
- **AVX-512 fast-path methods** — `_fast` variants for i64/u64 min/max/abs accepting `X64V4Token`
- **`cargo xtask parity`** — detects API variance between architectures
- **`cargo xtask validate`** — static soundness verification for all magetypes intrinsics
- **Miri boundary tests** — exhaustive load/store verification under Miri
- **Proptest fuzzing** — divergence detection across implementations
- **Codegen refactor** — generated files moved to `generated/` subfolders; all codegen uses `formatdoc!`

### 0.3.0 — 2025-10-28

Architecture cleanup.

- **Microarchitecture-level tokens** — replaced granular per-feature tokens with `X64V2Token`, `X64V3Token`, `X64V4Token` matching LLVM's x86-64 levels
- **Full WASM SIMD128 support** — `Wasm128Token` with optimized codegen
- **Intrinsic safety validation** — complete intrinsic database with automated safety checks
- **Intrinsic reference docs** — auto-generated docs organized by token tier
- **Removed ~2200 lines of dead wrapper code** and 6 unused dependencies

### 0.2.0 — 2025-10-15

Types and cross-platform.

- **`magetypes` crate** — token-gated SIMD types with natural operators (`f32x4`, `f32x8`, `i32x4`, etc.)
- **WASM SIMD support** — `Wasm128Token` and W128 types
- **AArch64 NEON support** — `NeonToken` with polyfilled wide types
- **`#[multiwidth]` macro** — generate multi-width SIMD variants (later replaced by `#[magetypes]`)
- **Token-gated bytemuck replacements** — `cast_slice`, `as_bytes`, `from_bytes` without `unsafe`
- **AVX-512 types** — 512-bit SIMD types behind `avx512` feature
- **`WidthDispatch` trait** — associated-type-based SIMD width dispatch

### 0.1.0 — 2025-10-01

Initial release.

- **Token-based SIMD capability proof** — `X64V3Token::summon()` returns `Some` only if CPU supports AVX2+FMA
- **`#[arcane]` macro** — generates `#[target_feature]` functions with cross-arch stubs
- **Zero overhead** — identical assembly to hand-written `unsafe` code
- **`#[forbid(unsafe_code)]` compatible** — all unsafety is inside the macro expansion
- **`no_std` + `alloc` by default** — `std` opt-in via feature flag
