# Soundness: the model, the machinery, and how to audit it

> **Macro interface note:** User-facing definitions and dispatch now use the unified `#[attune]`, `attuned!`, and `reattune!` macros (see [`ATTUNE.md`](ATTUNE.md)). `#[attune(wrap)]` and `_tier_t` proof wrappers emit the same `__arcane_<fn>` boundary wrapper and token/trait authentication checks as legacy `#[arcane]`, and magetypes' generated backend impls continue to use `#[arcane(suppress_const_test, _self = Token)]` as inventoried below.

This is the entry point for verifying — mechanically or by hand — that
archmage and magetypes are sound. It states the one invariant everything
rests on, inventories every place `unsafe` lives, lists what each tool
proves, and gives the audit procedure for reviewing changes.

Last full audit: 2026-07-14. The inventory below was re-measured 2026-10-05.

## The invariant

> **Every call to a feature-gated CPU intrinsic is enclosed by a proof that
> the feature is available on the executing CPU.**

A *proof* is one of:

1. **A token value.** Token types (`X64V3Token`, `NeonToken`, …) are
   zero-sized and unforgeable from safe code: private field, sealed
   `SimdToken` supertrait, no `Default`/`new`. The constructors are
   `summon()` (runtime CPU detection, including the compile-time
   `cfg(target_feature)` fast path — the binary only runs where the features
   exist) and `from_context()` (see below), which `summon()` is itself built
   from. Holding a token therefore implies the CPU has that tier's features.
2. **A `#[target_feature(enable = …)]` region.** Reaching such a function
   means the caller discharged the feature obligation — via a token-gated
   `#[attune(wrap)]` / `_tier_t` (or legacy `#[arcane]`) wrapper, a
   matching-feature safe call (Rust 1.86+), or an explicit `unsafe` call that
   took on the obligation.

Both proofs are authenticated, because both are selected **by name** from the
signature and a name is not a proof:

* A **concrete token** (`token: X64V3Token`) is checked against its generated
  `__ARCHMAGE_ASSERT_TIER_<tag>` const, which a same-named local struct does not
  have (`tests/soundness/token_shadowing_exploit.rs`) and a lower tier aliased to
  a higher tier's name does not match (`token_aliasing_exploit.rs`).
* A **tier trait bound** (`impl HasX64V2`, `<T: HasX64V2>`, or a where-clause) is
  re-stated through an absolute `::archmage::` path that a local trait cannot
  shadow, and required of the token value:

  ```rust
  const fn __archmage_assert_tier_trait<__T: ?Sized + ::archmage::HasX64V2>(_: &__T) {}
  __archmage_assert_tier_trait(&token);
  ```

  Since the tier traits are sealed through `SimdToken`, only a genuine token of
  that tier or stronger satisfies it. A `const fn` so it provably has no runtime
  body; by reference so the form also works for `impl Trait` in argument
  position, where the type cannot be named; all bounds on one helper so a
  multi-trait bound is checked as the same union of tiers the feature list was
  built from. Pinned by `trait_shadowing_exploit.rs` (plus its generic and
  `#[rite]` variants) and `trait_aliasing_exploit.rs`.

The wrapper's one `unsafe` block names the sibling by name as well
(`unsafe { __arcane_<fn>(..) }`). Rust's name resolution keeps that call
pointed at the generated function for every item-level collision: a second
item of that name in the module is a duplicate definition (E0428), an explicit
import of one conflicts (E0255), a glob import loses to the local item, and an
inherent method or associated function wins over a trait item of the same
name. The one binding that beats an item is a local, and the only locals in
scope at that call are the function's parameters, so the macro rejects a
parameter named like the sibling (or like the nested inner function): a
`__arcane_<fn>: T` parameter whose `T` derefs to an `unsafe fn` would
otherwise receive the call under the token's proof (found by review,
2026-10-07). The sibling is private and `#[doc(hidden)]`, so no other crate
can name it, and it shares one `cfg` guard with the wrapper, so the two never
appear separately. In nested mode the inner function is block-local to the
wrapper. Within the module, a function with matching target features can call
the sibling directly and safely, so the sibling is `unsafe fn` exactly when the
user's function is: a safe sibling of an `unsafe fn` would discard the
preconditions the wrapper declares (found by review, 2026-10-07). Pinned by
`tests/soundness/sibling_duplicate_exploit.rs`, `sibling_import_exploit.rs`,
`sibling_param_shadow_exploit.rs`, `sibling_unsafe_bypass.rs`,
`autoversion_unsafe_bypass.rs` and the runtime cases in
`tests/arcane_sibling_resolution.rs`.

Proofs union: a method taking `X64V4Token` inside an
`impl … for X64V3Token` block may use V3 ∪ V4 features.

### Converting proof 2 back into proof 1

`from_context()` is a **safe** `#[target_feature]` function carrying its
tier's complete feature list, which makes rustc the arbiter of each call
site:

* From a caller whose own `#[target_feature]` attribute enables the tier's
  features or a superset — an `#[attune]` (or legacy `#[arcane]` / `#[rite]` /
  `#[magetypes]`) body —
  the call needs no `unsafe`. The caller's attribute *is* proof 2, and the
  compiler checks the subset relation; the result is proof 1. This is the
  only way to move from a feature region back to a token without either a
  redundant runtime check or a hand-written obligation.
* From every other caller the call is `unsafe` and the caller carries the
  obligation by hand. That is how every generated internal call site uses
  it — `summon()`, the cold detect functions, the extraction methods and
  `IntoConcreteToken` are all feature-free functions.

`forge_token_dangerously()` is a deprecated alias with the identical gate.

Three properties are load-bearing and pinned by tests:

* Features enabled *globally* (`-C target-feature=+avx2`, `-C
  target-cpu=native`) do **not** make the call safe — rustc requires them on
  the caller's own attribute
  (`tests/soundness/from_context_missing_context.rs`).
* A weaker context cannot construct a stronger token
  (`tests/soundness/from_context_weaker_context.rs`).
* The function cannot be coerced to a safe function pointer — there would be
  no call site left to check (`tests/soundness/from_context_fn_pointer.rs`).

On a **foreign architecture** the stub constructor stays `unsafe fn`: no
`#[target_feature]` context for those features can exist on that target, so
there is nothing for rustc to check, so no `from_context()` is generated at
all — only the `unsafe fn` alias
(`tests/soundness/from_context_wrong_arch.rs`). On **WASM**, Rust permits safe
calls to `#[target_feature]` functions from any context; the engine validates
the required instructions when the module is loaded, so a module that runs at
all has the features. `ScalarToken` asserts the empty feature set, so its
constructor carries no gate.

Forging performs no runtime detection, so it also bypasses process-wide token
disabling (including `testable_dispatch`). That is intentional: the caller's
feature context is already the proof, and there is no way to make a
`#[target_feature]` region stop having its features. Use `summon()` when
dispatch must respond to runtime state.

The whole safe path is pinned by `tests/from_context.rs`, which is
`#![forbid(unsafe_code)]` — it compiles only if the safe route is genuinely
safe. The four rejection cases are driven by `tests/soundness_exploits.rs`
rather than trybuild: rustc's diagnostic names the target features enabled in
the *build configuration*, and that set differs per platform (Linux x86-64
says "the sse and sse2"; macOS-Intel says "the cmpxchg16b, sse, sse2, sse3,
sse4.1, and ssse3"), so a committed `.stderr` snapshot cannot pass on every
runner. The exploit harness asserts an error code plus message fragments
instead — and the fragments are our own identifiers, not rustc prose, so a
reworded diagnostic cannot break them either. `cargo xtask validate` enforces
the boundary: it rejects any committed trybuild `.stderr` that names target
features, quotes the build configuration, embeds an absolute or toolchain path,
carries a rustc version, or depends on pointer width. The soundness scanner's structural rules ban
`forge_token_dangerously` from magetypes. `from_context()` is allowed there only
inside a safe function whose own `#[target_feature]` set covers the token's
features (the generated `from_raw` constructors); `xtask/src/soundness/raw_context.rs`
checks every such call against its enclosing function.

**The feature gate is free.** `#[inline(always)]` is not permitted on a
`#[target_feature]` function, so `from_context()` is plain `#[inline]`, and
LLVM will not inline it into the feature-free functions that call it. It does
not need to: the body constructs a ZST and emits no instructions, so the call
is dead-code-eliminated instead. Measured with `cargo asm` (0.2.62, rustc
1.97.1) against the pre-gate constructor across five probes — the entry
`summon()`-then-dispatch pattern, an extraction downcast, `summon()` in a
loop, `IntoConcreteToken`, and bare `summon()` — built both generically and
with `-C target-cpu=x86-64-v3`:

* no call to the constructor survives in **any** probe;
* the `call` count is unchanged everywhere (the one that remains is the cold
  `x64_v3_detect`, which was always there);
* under `-C target-cpu=x86-64-v3` every probe is instruction-identical, and
  bare `summon()` is still `mov eax, 1; ret` — it compiles away entirely;
* generically the instruction counts move by −2/+0/+1/+0/−1, which is branch
  layout and register allocation, not work.

Since Rust 1.87, value-based `core::arch` intrinsics are *safe* inside a
matching `#[target_feature]` region; everywhere else they require `unsafe`
with exactly this feature-availability obligation. magetypes' x86 and NEON
backend impls use token-matched `#[arcane]` contexts, so the compiler checks
value-intrinsic feature requirements inside each generated body. The WASM
backend needs no context, for the module-validation reason above.

## Where `unsafe` lives (the complete inventory)

| Surface | Count | Invariant | Discipline |
|---|---|---|---|
| `src/tokens/generated/{x86,arm,wasm}.rs` `from_context()` call sites | 90 (58 x86 + 29 arm + 3 wasm) | summon/detect just verified the features, the features are compile-time guaranteed, or the source token's feature set is a registry-verified superset (extraction methods) | per-block `// SAFETY:` comments, generator-emitted, checker-enforced |
| `src/tokens/mod.rs` (`ScalarToken` constructors) | 0 | `ScalarToken` proves the empty feature set, so `from_context()` and its deprecated alias are ungated safe `const fn`s | doc sections |
| `src/tokens/generated/{x86,arm,wasm}_stubs.rs` forge definitions | 17 total (9 x86 + 6 arm + 2 wasm); 8–15 visible per target | foreign-architecture constructors: `unsafe fn` with an *unsatisfiable* `# Safety` contract — they exist so cross-architecture code compiles, not to be called | doc sections; `tests/soundness/from_context_wrong_arch.rs` |
| `magetypes/src/simd/impls/{x86_v3,x86_v4,arm_neon,wasm128}.rs` | **0** (was ~1,960) | per-method `#[attune(wrap, suppress_const_test, _self = Token)]` turns each x86 and NEON body into a `#[target_feature]` region, and WASM SIMD intrinsics are safe to call from any context, so the value intrinsics in these files need no `unsafe` at all; `x86_v3.rs`'s SSE2-only operations (`sse2_baseline!`) run in `#[attune(wrap)]` regions for `X64V1Token`, so they inline into callers without AVX | crate-wide `#![deny(unsafe_code)]`; `rustc 1.85+` enforces value-intrinsic `#[target_feature]` gates across compiled CI targets (`x86_64`, `aarch64`, `wasm32`), while structural rules check active and inactive source for disallowed `unsafe` / gather-scatter / `from_context()` |
| `magetypes/src/simd_storage.rs`, the only magetypes module allowed `unsafe` | **14 blocks** (was 225 across magetypes), plus the `Pod` and `TokenStorage` traits and impls and the `Upcast` declaration (deprecated in 0.9.30, never implemented) | size/align-guarded layout casts over `Pod` (all-bit-patterns-valid) storage; the four token-taking helpers additionally require a token value and const-assert the token is a 1-ZST; `TokenStorage` is implemented only through `impl_token_storage!`, whose expansion checks that each wrapper is exactly `(T::Repr, T)` with `T::Repr` at offset 0 and no extra size; the six AVX-512 gather/scatter helpers (`simd_storage::gather`, `X64V4Token` only) bound every accessed lane's offset to `0..len` of the borrow: wrapping gathers mask with `N - 1` (`N` a power of two no larger than 2^31, const-asserted), and slice gathers and scatters enable only lanes whose unsigned index is below `min(len, 2^31)` | per-block `// SAFETY:` comments, checker-enforced; `#![deny(unsafe_code)]` at the crate root with `#[allow(unsafe_code)]` only on this module; structural rules reject the `unsafe` keyword and any other `allow(unsafe_code)` elsewhere in magetypes (including code cfg'd out for the host), and gather/scatter intrinsics outside this file; every `Pod` registration declares a field-byte total; hostile-index gather/scatter tests in `magetypes/tests/gather_scatter_v4.rs`; the `gather` module quotes the Intel Intrinsics Guide entry (description and Operation pseudocode) for each intrinsic it uses, and each gather/scatter `SAFETY` comment cites the Operation it relies on |
| `archmage-macros` emitted proof wrappers (`#[attune(wrap)]`, `_tier_t`, `#[arcane]`, etc.) | 1 `unsafe` block per wrapper | the token parameter (tier-tag const-asserted, or macro-synthesized in generated families) proves the sibling's `#[target_feature]` set | justified in macro source; committed expansion snapshots under `tests/attune_expansion/` and `tests/expand/` are checked by the structural soundness verifier (plus AST guards for `from_context()` and the six `simd_storage::gather` operations; comments cannot survive tokenization, so snapshots carry no SAFETY text) |

Notable absences, enforced by structural rules: no `MaybeUninit`, no
`mem::zeroed`, no forged tokens (`forge_token_dangerously`), no `from_context()`
outside a safe function whose target features cover the token (checked by
`raw_context.rs`), no `unsafe` of any kind outside `simd_storage.rs` (the
compiler denies it, and the scanner also checks code cfg'd out for the host), no
gather/scatter intrinsics outside `simd_storage.rs`, no `Default`/serde/bytemuck
construction of SIMD wrappers anywhere in magetypes. The `unsafe` blocks that
proof wrappers (`#[attune(wrap)]` / `#[arcane]`) emit are not magetypes code: the lint skips external proc-macro
output, and their soundness argument is archmage's (the macro row above).

### Two things the storage helpers do **not** check, and what covers them

Moving the pointer work into `simd_storage` helpers inverted most call-site
bugs: a wrong `Dst` is a hard `E0080` at monomorphization (size), or an
alignment assert, or a wrong-`N` assert — none of which a raw
pointer-to-reference cast at the call site checked at all. Two gaps
survive that inversion, and both are now covered.

**1. Padding in a `Pod` type.** This is the only `Pod` violation with no other
backstop: a padded type has an ordinary size and alignment, so every call-site
assert passes, and then `copy`/`cast` reach `transmute_copy`, which reads
`size_of::<Dst>()` bytes — including the uninitialized padding. Miri reports
`constructing invalid value: encountered uninitialized memory`. `impl_pod!`
therefore takes a **field-byte total**, asserted against `size_of`: for a padded
type the honest field sum is strictly smaller, so registration fails to compile.
Being a `const _` item this is evaluated eagerly, not post-monomorphization. The
remaining `Pod` obligations — no pointers, no validity invariant (`bool`,
`char`, `NonZero*`, enums), no interior mutability — are still the author's to
check.

**2. Call sites nothing instantiates.** The helpers' asserts are inline `const`
blocks in generic functions, so they are evaluated at *codegen*, not at
type-check. A call site on a path no test reaches is never checked. Measured
with `-Zprint-mono-items` across all 40 magetypes test targets: **70 of the 180
host-instantiable backend `simd_storage` call sites were never instantiated** —
26 `load`, 26 `store`, 18 `reduce_add`. Corrupting `U8x32Backend::load` to read
64 bytes out of a 32-byte array compiled cleanly through the entire suite.

Nothing about that was unsound: an uninstantiated function is never emitted, so
the failure mode is a compile error deferred to whoever first calls it, never
UB. But CI was not checking those sites. `generate_simd_tests` now emits a
round-trip touching `load`, `store`, `from_array`, `to_array` and `reduce_add`
for all 30 types on every native token, taking the count to **0 of 180**. The
146 ARM/WASM sites are `cfg`'d out on an x86 host and were not measured; they
need an aarch64/wasm32 mono run before anything can be claimed about them.

## The mechanical verifiers

Run everything with `just ci`. Individually:

| Command | What it proves |
|---|---|
| `just soundness` (= `cargo xtask soundness`, also inside `generate`/`validate`/`ci`) | Structural and unsafe-surface soundness verifier (`xtask/src/soundness.rs` + `raw_context.rs`): enforces that `#![deny(unsafe_code)]` stays on `magetypes`, every `unsafe` / bare `transmute` / gather-scatter / `unsafe impl Pod` stays confined to `simd_storage.rs`, every `unsafe` AVX-512 gather/scatter intrinsic in `simd_storage.rs` is AST-verified inside an `#[arcane]`/`#[attune(wrap)]` `X64V4Token` function, `from_context()` requires a safe matching `#[target_feature]`/`#[attune]`/`#[rite]` context, backend traits require a `self` receiver, no hidden CPU detection or token forging exists, and every `unsafe {` block carries a `// SAFETY:` comment. Value-intrinsic target-feature gating is enforced directly by `rustc` 1.86/1.87+ (`target_feature_11` / safe value intrinsics; crate MSRV 1.89) via `#![deny(unsafe_code)]` + `#[arcane]`/`#[attune]` across all CI targets (`x86_64`, `aarch64`, `wasm32`). |
| `cargo test -p xtask` (CI step 6) | The verifiers themselves: unit tests plant every violation class (structural-rule breaches, wrong-token or unannotated `simd_storage.rs` gather/scatter, invalid `from_context`, missing SAFETY comments, non-`self` backend methods) and assert the verifier fires, plus a full-repo verification pass. |
| `just validate-tokens` | Every token's `summon()` checks exactly the features the registry declares (parses the generated detection code). |
| `just miri` | UB detection over magetypes under Miri (layout casts, transmutes, pointer ops — the obligations the intrinsic scanner does *not* prove). It skips three expensive tests whose `unsafe` coverage it keeps elsewhere: `int_widen_narrow::scalar_backend`, whose exhaustive loops reach the bitcast path that the retained `scalar_w512_bitcast_values` test covers; the `fused_arithmetic` binary, which is safe code only; and `cbrt_range::cbrt_midp_precise_covers_the_whole_range`, about 33,000 cbrt calls per function that run only safe code on the scalar backend Miri uses. `MIRI_SKIPPED_TESTS` in `xtask/src/main.rs` lists the reasons; native, SDE and cross-arch runs still execute all three. |
| `just audit` | A report, not a check: counts `CRITICAL`/`FRAGILE`/`SAFETY` markers, `unsafe` blocks without a nearby `// SAFETY:` comment, and every `forge_token_dangerously`/`from_context` call. It never fails; `just soundness` enforces. See `docs/SAFETY-CRITICAL.md`. |
| `cargo test` (all platforms in CI) | Exercise tests: every token's claimed features drive real intrinsics on x86-64, ARM64 (cross/QEMU), WASM (wasmtime), Windows ARM64, macOS — see `tests/*_intrinsics*.rs`, `tests/feature_consistency.rs`. |
| Compile-fail suites (`tests/compile_fail.rs`, `magetypes/src/bypass_adversarial.rs` doctests, `tests/soundness/*`) | Negative space: tokenless UFCS calls, token shadowing/aliasing around `#[arcane]`, raw-pointer intrinsics without `unsafe` — all fail to compile. |
| Source-guard tests (`tests/apple_fallback_guard.rs`, `tests/winarm_registry_path_guard.rs`) | Platform detection paths that CI hardware cannot execute are pinned at the source level so known-bad patterns can't silently return. |

### Trust boundaries (what is asserted, not proven, and by whom)

- **`token-registry.toml`** is the axiom set: which features each token
  claims, and the tier hierarchy. Everything (tokens, macros, magetypes,
  the scanner) is generated from or checked against it. Auditing a token
  change = auditing the registry diff.
- **`complete_intrinsics.csv`** is extracted from rust stdarch sources
  (`just intrinsics-refresh`) for reference docs and the Intrinsics Browser
  (`cargo xtask intrinsics-browser`); routine soundness verification does not
  depend on it because `rustc` checks safe value intrinsics directly against
  stdarch's own `#[target_feature]` attributes.
- **Platform detection truths**: x86-64 via std_detect (CPUID, plus the
  XCR0 check that the OS saves AVX and AVX-512 state); without the `std`
  feature, x86 counts only compile-time features. aarch64 via std_detect
  (Linux), `winarm-cpufeatures` registry decoding (Windows), and the Apple
  Silicon fallback **only** on provably-M1+ hosts (macOS, Catalyst,
  simulators — device iOS/tvOS/watchOS/visionOS use genuine runtime
  detection and otherwise fail closed). WASM is compile-time-only by
  design: a validated module implies the features.
- **AST + textual checks:** `from_context()` and `simd_storage.rs` gather/scatter
  guards parse full Rust ASTs with `syn`; structural rules scan comment-stripped
  source so even `#[cfg]`'d-out architectures are checked on every host. Unit
  tests plant violations for every rule class and assert the verifier fires.

## Auditing a change by hand

1. **`token-registry.toml` changed?** Verify each feature list against
   vendor documentation, and that every feature is exercised by an
   intrinsic test (`tests/*_intrinsics*.rs`). The registry is the axiom set
   — nothing downstream can catch a wrong axiom.
2. **`src/detect.rs` or generated token files changed?** Re-derive the
   summon proof: detection must positively verify *every* registry feature
   before any forge runs; caches must only reach "available" from a
   positive check (`grep 'store(if available'`); re-enable paths must reset
   to "unknown", never "available". Any unconditional-`true` arm must be
   justified by an ABI/target guarantee, narrowed with `cfg` to exactly the
   targets where it holds (see the Apple incident below).
3. **Backend impls or their generators changed?** `just generate` must
   leave a clean worktree; `just soundness` enforces the structural unsafe,
   `from_context()`, and `simd_storage::gather` AST rules (including inactive
   `#[cfg]` source), while `rustc` verifies compiled value-intrinsic
   `#[target_feature]` gates across the CI target matrix (`x86_64`, `aarch64`,
   `wasm32`). Note that retiring the CSV regex pass drops extra inspection of
   feature requirements inside bodies outside the compile matrix.
4. **New `unsafe` anywhere else?** In magetypes it can only go in
   `simd_storage.rs`: the compiler and the checker reject it everywhere else.
   Everywhere, the checker demands a `// SAFETY:` comment; the comment must
   name the invariant, not restate the code. If the obligation is
   layout/pointer validity, extend the Miri tests
   (`magetypes/tests/miri_boundary_tests.rs`).
5. **Macros changed?** Regenerate expansion snapshots (`cargo xtask
   gen-expand`), then read the `.expanded.rs` diff — the sibling must stay
   a *safe* `fn` with `#[target_feature]`, the wrapper's `unsafe` call must
   remain justified by a token parameter or tier-tag assertion, and `just
   soundness` walks the snapshots under the structural and `from_context()`
   rules (while `rustc` checks expanded value intrinsics in compiled targets).
6. **Run `just ci` before push.** It chains all of the above.

## Incident log (why the guards exist)

- **2026-07-14 — vacuous checker.** The original intrinsic checker iterated
  `[[magetypes_file]]` registry mappings; a refactor emptied the list and
  the checker passed while verifying 0 calls. Replaced by the
  structure-aware scanner with coverage floors and self-tests.
- **2026-07-14 — Apple device fallback.** The Apple Silicon detection
  fallback was gated on `target_vendor = "apple"` alone, unconditionally
  asserting ten features on device iOS/tvOS/watchOS/visionOS targets whose
  hardware baseline only guarantees three. Fixed by narrowing to
  macOS/Catalyst/simulators; guarded by `tests/apple_fallback_guard.rs`.
- **(historical) token-by-self refactor.** Backend trait methods were
  associated functions callable via UFCS without a token value; PR #40 made
  every method take `self` (see `docs/SOUNDNESS_HANDOFF.md` for the design
  record). Now enforced mechanically by a structural rule plus the
  `bypass_adversarial.rs` compile-fail tests.
