//! Token code generator — generates `src/tokens/generated/` from `token-registry.toml`.
//!
//! Produces:
//! - Real implementations for native arch (with runtime detection)
//! - Stub implementations for cross-platform (summon → None)
//! - Trait definitions
//! - Module file with cfg-gated imports

use crate::registry::{Registry, TokenDef, TraitDef, tier_tag};
use indoc::formatdoc;

/// Convert token name to a screaming snake case variable name with given suffix.
fn screaming_snake(token_name: &str, suffix: &str) -> String {
    let mut result = String::new();
    let mut prev_was_upper = false;
    for (i, c) in token_name.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 && !prev_was_upper {
                result.push('_');
            }
            result.push(c);
            prev_was_upper = true;
        } else if c.is_lowercase() {
            result.push(c.to_ascii_uppercase());
            prev_was_upper = false;
        } else {
            result.push(c);
            prev_was_upper = false;
        }
    }
    // Remove "TOKEN" suffix
    let result = result.trim_end_matches("_TOKEN").to_string();
    format!("{result}_{suffix}")
}

/// Convert token name to a lower_snake_case function name with given suffix.
fn lower_snake(token_name: &str, suffix: &str) -> String {
    let mut result = String::new();
    let mut prev_was_upper = false;
    for (i, c) in token_name.chars().enumerate() {
        if c.is_uppercase() {
            if i > 0 && !prev_was_upper {
                result.push('_');
            }
            result.push(c.to_ascii_lowercase());
            prev_was_upper = true;
        } else {
            result.push(c);
            prev_was_upper = c.is_uppercase();
        }
    }
    // Remove "_token" suffix
    let result = result.trim_end_matches("_token").to_string();
    format!("{result}_{suffix}")
}

/// Convert token name to a screaming snake case cache variable name.
fn cache_var_name(token_name: &str) -> String {
    screaming_snake(token_name, "CACHE")
}

/// Convert token name to a screaming snake case disabled variable name.
fn disabled_var_name(token_name: &str) -> String {
    screaming_snake(token_name, "DISABLED")
}

/// All generated token files as (relative_path, content) pairs.
///
/// Relative to `src/tokens/generated/`.
pub fn generate_token_files(reg: &Registry, major_version: u32) -> Vec<(String, String)> {
    let mut files = Vec::new();

    // Collect deprecated trait names for #[allow(deprecated)] on impls
    let deprecated_traits: Vec<&str> = reg
        .traits
        .iter()
        .filter(|t| t.deprecated.is_some())
        .map(|t| t.name.as_str())
        .collect();

    // Group tokens by arch
    let x86_tokens: Vec<&TokenDef> = reg.token.iter().filter(|t| t.arch == "x86").collect();
    let arm_tokens: Vec<&TokenDef> = reg.token.iter().filter(|t| t.arch == "aarch64").collect();
    let wasm_tokens: Vec<&TokenDef> = reg.token.iter().filter(|t| t.arch == "wasm").collect();

    // Real implementations (all x86 tokens in one file — no base/avx512 split)
    files.push((
        "x86.rs".into(),
        gen_real_tokens(reg, &x86_tokens, "x86", &deprecated_traits, major_version),
    ));
    files.push((
        "arm.rs".into(),
        gen_real_tokens(
            reg,
            &arm_tokens,
            "aarch64",
            &deprecated_traits,
            major_version,
        ),
    ));
    files.push((
        "wasm.rs".into(),
        gen_real_tokens(reg, &wasm_tokens, "wasm", &deprecated_traits, major_version),
    ));

    // Stubs (all x86 tokens in one file)
    files.push((
        "x86_stubs.rs".into(),
        gen_stub_tokens(reg, &x86_tokens, &deprecated_traits, major_version),
    ));
    files.push((
        "arm_stubs.rs".into(),
        gen_stub_tokens(reg, &arm_tokens, &deprecated_traits, major_version),
    ));
    files.push((
        "wasm_stubs.rs".into(),
        gen_stub_tokens(reg, &wasm_tokens, &deprecated_traits, major_version),
    ));

    // Traits and test slots
    files.push(("traits.rs".into(), gen_traits(reg)));
    files.push(("into_concrete.rs".into(), gen_into_concrete(reg)));
    files.push((
        "testing_slots.rs".into(),
        gen_testing_slots(reg, &x86_tokens, &arm_tokens, &wasm_tokens),
    ));

    // Module file
    files.push(("mod.rs".into(), gen_mod_rs()));

    files
}

// ============================================================================
// Real token implementations (native arch)
// ============================================================================

fn gen_real_tokens(
    reg: &Registry,
    tokens: &[&TokenDef],
    arch: &str,
    deprecated_traits: &[&str],
    major_version: u32,
) -> String {
    let mut out = String::with_capacity(4096);

    out.push_str(&formatdoc! {"
        //! Generated from token-registry.toml — DO NOT EDIT.
        //!
        //! Regenerate with: cargo xtask generate

        use crate::tokens::SimdToken;
    "});

    // Atomic imports for native detection and WASM test-only suppression.
    if !tokens.is_empty() {
        if arch == "wasm" {
            let features: Vec<&str> = tokens
                .iter()
                .flat_map(|token| token.features.iter().map(String::as_str))
                .collect();
            let all_features = cfg_all_features(&features);
            out.push_str("use core::sync::atomic::{AtomicBool, AtomicU8};\n");
            out.push_str(&format!(
                "#[cfg(not(all({all_features}, not(feature = \"testable_dispatch\"))))]\nuse core::sync::atomic::Ordering;\n"
            ));
        } else if arch == "aarch64" {
            out.push_str("use core::sync::atomic::{AtomicBool, AtomicU8};\n");
            out.push_str(
                "#[cfg(not(target_endian = \"big\"))]\nuse core::sync::atomic::Ordering;\n",
            );
        } else {
            out.push_str("use core::sync::atomic::{AtomicBool, AtomicU8, Ordering};\n");
        }
    }

    // Collect all trait names used by tokens in this file
    let trait_names: Vec<&str> = tokens
        .iter()
        .flat_map(|t| t.traits.iter().map(|s| s.as_str()))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();

    if !trait_names.is_empty() {
        if trait_names.iter().any(|t| deprecated_traits.contains(t)) {
            out.push_str("#[allow(deprecated)]\n");
        }
        let traits_list = trait_names.join(", ");
        out.push_str(&format!("use crate::tokens::{{{traits_list}}};\n"));
    }

    // Import ancestor tokens from other files (for extraction methods)
    let mut external_imports: std::collections::BTreeSet<(&str, &str)> =
        std::collections::BTreeSet::new();
    for token in tokens {
        let ancestors = collect_ancestors(reg, token);
        for ancestor in &ancestors {
            let in_file = tokens.iter().any(|other| other.name == ancestor.name);
            if !in_file {
                let mod_name = file_module_for_token(ancestor);
                external_imports.insert((mod_name, &ancestor.name));
            }
        }
    }
    for (mod_name, type_name) in &external_imports {
        out.push_str(&format!("use super::{mod_name}::{type_name};\n"));
    }

    out.push('\n');

    // WASM uses the disabled flag for testable_dispatch; ordinary builds
    // retain compile-time-only selection and optimize these statics away.
    if !tokens.is_empty() {
        out.push_str("// Cache statics: 0 = unknown, 1 = unavailable, 2 = available\n");
        for token in tokens {
            let cache_name = cache_var_name(&token.name);
            let disabled_name = disabled_var_name(&token.name);

            // These statics are read/written ONLY by the runtime-detection
            // path, which is `cfg`'d out whenever every feature the token
            // asserts is already enabled at compile time (and
            // `testable_dispatch` is off). Whether that happens depends on the
            // TARGET's default feature set, which is not knowable here — so
            // every one of them is dead code on some target and live on
            // another, and `#[allow(dead_code)]` is unconditional.
            //
            // This used to be predicted from an architecture-baseline
            // heuristic (SSE/SSE2 on x86, NEON on aarch64). That was wrong:
            // `aarch64-apple-darwin` enables aes/sha2/sha3/crc by default, so
            // NEON_AES_*, NEON_SHA3_*, NEON_CRC_* and ARM64_V2_* were dead
            // there too and `cargo clippy -D warnings` failed on any Apple
            // Silicon host. CI never saw it because the Clippy lane runs on
            // ubuntu-latest (x86), where those cfgs resolve the other way.
            out.push_str(&formatdoc! {"
                #[allow(dead_code)]
                pub(super) static {cache_name}: AtomicU8 = AtomicU8::new(0);
                #[allow(dead_code)]
                pub(super) static {disabled_name}: AtomicBool = AtomicBool::new(false);
            "});
        }
        out.push('\n');
    }

    // Generate each token
    for token in tokens {
        gen_real_token_struct(&mut out, reg, token, arch, tokens);
        // Cold-path detection function (outside the impl block; WASM is compile-time only).
        if matches!(arch, "x86" | "aarch64") {
            out.push_str(&gen_summon_cold_native(token, arch));
        }
        out.push('\n');
    }

    // Aliases
    for token in tokens {
        gen_aliases(&mut out, token);
    }

    // Tier tags — compile-time assertion constants
    gen_tier_tags(&mut out, tokens, major_version);

    // Trait impls
    gen_trait_impls(&mut out, tokens, deprecated_traits);

    out
}

fn gen_real_token_struct(
    out: &mut String,
    reg: &Registry,
    token: &TokenDef,
    arch: &str,
    all_tokens_in_file: &[&TokenDef],
) {
    let name = &token.name;
    let display = token.display_name.as_deref().unwrap_or(name);

    // Doc comment
    let doc_block = gen_doc_comment(&token.doc);

    // Feature flag strings
    let (_, target_features, enable_flags, disable_flags) = feature_flag_strings(token);

    out.push_str(&formatdoc! {"
        {doc_block}#[derive(Clone, Copy, Debug)]
        pub struct {name} {{
            _private: (),
        }}

        impl crate::tokens::Sealed for {name} {{}}

        impl SimdToken for {name} {{
            const NAME: &'static str = \"{display}\";
            const TARGET_FEATURES: &'static str = \"{target_features}\";
            const ENABLE_TARGET_FEATURES: &'static str = \"{enable_flags}\";
            const DISABLE_TARGET_FEATURES: &'static str = \"{disable_flags}\";

    "});

    // compiled_with()
    out.push_str(&gen_compiled_with(token, arch));

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    // summon()
    out.push('\n');
    out.push_str(&gen_summon(token, arch));

    // Close SimdToken impl
    out.push_str(&formatdoc! {"
        }}
    "});

    // from_context() + its deprecated forge_token_dangerously() alias:
    // safe constructors gated by #[target_feature].
    out.push_str(&gen_from_context(token));

    // Extraction methods
    gen_extraction_methods(out, reg, token);

    // WASM participates in the same test-only disabling hierarchy.
    gen_disable_methods(out, reg, token, all_tokens_in_file);
}

/// Generate the public `from_context()` constructor.
///
/// A **safe** `fn` carrying this tier's complete `#[target_feature]` list, which
/// makes rustc the arbiter of whether a given call site may construct the proof:
///
/// * From a caller whose own `#[target_feature]` set is this tier's set or a
///   superset (an `#[arcane]` / `#[rite]` / `#[magetypes]` body), the call is
///   safe and needs no `unsafe` block — the caller's attribute *is* the proof.
/// * From anywhere else the call is `unsafe`, and the caller carries the
///   obligation by hand. That is how the generated internals use it.
///
/// Globally enabled features (`-C target-feature=+avx2`, `-C target-cpu=native`)
/// do **not** make the call safe; rustc requires them on the caller's own
/// `#[target_feature]`.
///
/// `#[inline(always)]` is not permitted on a `#[target_feature]` function, so
/// this is plain `#[inline]`. Codegen is unaffected: the body is a ZST
/// construction with no instructions, so LLVM drops the call even where the
/// feature mismatch blocks inlining (verified with `cargo asm`, see
/// `docs/SOUNDNESS.md`).
fn gen_from_context(token: &TokenDef) -> String {
    let name = &token.name;
    let features = token.features.join(",");
    let display = token.display_name.as_deref().unwrap_or(name);
    let context_docs = if token.arch == "wasm" {
        "/// Rust permits safe calls to `#[target_feature]` functions from any\n    /// WASM context: the engine validates the required instructions when the\n    /// module is loaded, so a module that runs at all has the features."
    } else {
        "/// A safe call requires a caller whose `#[target_feature]` attribute\n    /// enables every feature of this tier; a superset is sufficient. Outside\n    /// such a context rustc requires an `unsafe` block at the call site.\n    ///\n    /// Features enabled globally (`-C target-feature`, `-C target-cpu`) do\n    /// not satisfy this — rustc requires them on the caller's own attribute."
    };
    formatdoc! {r#"

        impl {name} {{
            /// Construct a {display} proof from the caller's statically proven
            /// feature context.
            ///
            {context_docs}
            ///
            /// No runtime detection happens here, so this also bypasses
            /// process-wide token disabling (including `testable_dispatch`):
            /// the caller's feature context is already the proof. Use
            /// [`SimdToken::summon`](crate::SimdToken::summon) when the
            /// features have to be detected at runtime.
            ///
            /// Being a `#[target_feature]` function, this cannot be coerced to
            /// a safe function pointer — there would be no call site left for
            /// rustc to check.
            ///
            /// # Safety
            ///
            /// When called through an `unsafe` block, the caller must ensure
            /// every feature in this tier is available on the executing CPU.
            /// Safe calls have that obligation discharged by the compiler.
            #[inline]
            #[target_feature(enable = "{features}")]
            pub fn from_context() -> Self {{
                Self {{ _private: () }}
            }}

            /// **Deprecated:** Use [`{name}::from_context`] instead.
            ///
            /// Identical in every respect — same `#[target_feature]` gate, same
            /// safe-call rules. The name predates the compiler-checked design
            /// and describes only the `unsafe` half of it.
            ///
            /// # Safety
            ///
            /// Identical to [`{name}::from_context`]: when called through an
            /// `unsafe` block, the caller must ensure every feature in this
            /// tier is available on the executing CPU. Safe calls have that
            /// obligation discharged by the compiler.
            #[deprecated(
                since = "0.9.29",
                note = "Renamed to from_context() — the constructor is checked against the caller's target-feature context"
            )]
            #[inline]
            #[target_feature(enable = "{features}")]
            pub fn forge_token_dangerously() -> Self {{
                // Matching features: a safe call inside the same region.
                Self::from_context()
            }}
        }}
    "#}
}

/// Features that must be checked at compile/runtime for a native cached token.
///
/// On x86-64, SSE/SSE2 are ABI baseline and omitted from runtime probes (yielding
/// an empty list for `X64V1Token`). On AArch64, every feature — including `neon`
/// — is checked explicitly.
fn native_check_features<'a>(token: &'a TokenDef, arch: &str) -> Vec<&'a str> {
    match arch {
        "x86" => token
            .features
            .iter()
            .filter(|f| *f != "sse" && *f != "sse2")
            .map(String::as_str)
            .collect(),
        "aarch64" => token.features.iter().map(String::as_str).collect(),
        _ => unreachable!("unknown native arch: {arch}"),
    }
}

/// Generate the `compiled_with()` method for a real token.
///
/// When the `testable_dispatch` feature is active, compile-time
/// detection always returns `None` so that runtime disable can work.
fn gen_compiled_with(token: &TokenDef, arch: &str) -> String {
    // The "testable_dispatch" feature suppresses the compile-time fast path:
    // compiled_with() returns None instead of Some(true), forcing runtime detection.
    let dct_guard = ", not(feature = \"testable_dispatch\")";

    match arch {
        "x86" | "aarch64" => {
            let check_features = native_check_features(token, arch);
            if check_features.is_empty() {
                // Baseline-only token (V1): always available on x86_64,
                // but testable_dispatch must still allow runtime disabling.
                formatdoc! {"
                    {INDENT}#[inline]
                    {INDENT}fn compiled_with() -> Option<bool> {{
                    {INDENT}    #[cfg(not(feature = \"testable_dispatch\"))]
                    {INDENT}    {{ Some(true) }}
                    {INDENT}    #[cfg(feature = \"testable_dispatch\")]
                    {INDENT}    {{ None }}
                    {INDENT}}}
                "}
            } else if arch == "aarch64" {
                let all_conditions = cfg_all_features(&check_features);
                formatdoc! {"
                    {INDENT}#[inline]
                    {INDENT}fn compiled_with() -> Option<bool> {{
                    {INDENT}    // Big-endian AArch64 (aarch64_be) disables NEON token selection (#257).
                    {INDENT}    #[cfg(target_endian = \"big\")]
                    {INDENT}    {{ Some(false) }}
                    {INDENT}    #[cfg(all(not(target_endian = \"big\"), {all_conditions}{dct_guard}))]
                    {INDENT}    {{ Some(true) }}
                    {INDENT}    #[cfg(all(not(target_endian = \"big\"), not(all({all_conditions}{dct_guard}))))]
                    {INDENT}    {{ None }}
                    {INDENT}}}
                "}
            } else {
                let all_conditions = cfg_all_features(&check_features);
                formatdoc! {"
                    {INDENT}#[inline]
                    {INDENT}fn compiled_with() -> Option<bool> {{
                    {INDENT}    #[cfg(all({all_conditions}{dct_guard}))]
                    {INDENT}    {{ Some(true) }}
                    {INDENT}    #[cfg(not(all({all_conditions}{dct_guard})))]
                    {INDENT}    {{ None }}
                    {INDENT}}}
                "}
            }
        }
        "wasm" => {
            // Testing may suppress a compile-time-proven WASM tier.
            let check_features: Vec<&str> = token.features.iter().map(|s| s.as_str()).collect();
            let all_conditions = format!(
                "{}, not(feature = \"testable_dispatch\")",
                cfg_all_features(&check_features)
            );
            formatdoc! {"
                {INDENT}#[inline]
                {INDENT}fn compiled_with() -> Option<bool> {{
                {INDENT}    #[cfg(all(target_arch = \"wasm32\", {all_conditions}))]
                {INDENT}    {{ Some(true) }}
                {INDENT}    #[cfg(not(all(target_arch = \"wasm32\", {all_conditions})))]
                {INDENT}    {{ None }}
                {INDENT}}}
            "}
        }
        _ => unreachable!("unknown arch: {arch}"),
    }
}

fn gen_summon(token: &TokenDef, arch: &str) -> String {
    match arch {
        "x86" | "aarch64" => gen_summon_native(token, arch),
        "wasm" => gen_summon_wasm(token),
        _ => unreachable!("unknown arch: {arch}"),
    }
}

fn gen_summon_native(token: &TokenDef, arch: &str) -> String {
    let dct_guard = ", not(feature = \"testable_dispatch\")";
    let check_features = native_check_features(token, arch);

    if check_features.is_empty() {
        // Baseline-only token (V1): always available on x86_64.
        // With testable_dispatch, use cache so runtime disabling works.
        let cache_name = cache_var_name(&token.name);
        return formatdoc! {"
            {INDENT}#[inline(always)]
            {INDENT}fn summon() -> Option<Self> {{
            {INDENT}    #[cfg(not(feature = \"testable_dispatch\"))]
            {INDENT}    {{
            {INDENT}        // SAFETY: SSE/SSE2 are the x86-64 ABI baseline — every
            {INDENT}        // x86-64 CPU has them, so this token needs no detection.
            {INDENT}        Some(unsafe {{ Self::from_context() }})
            {INDENT}    }}
            {INDENT}    #[cfg(feature = \"testable_dispatch\")]
            {INDENT}    {{
            {INDENT}        match {cache_name}.load(Ordering::Relaxed) {{
            {INDENT}            1 => None,
            {INDENT}            // SAFETY: SSE/SSE2 are the x86-64 ABI baseline (the
            {INDENT}            // cache only simulates unavailability for tests).
            {INDENT}            _ => Some(unsafe {{ Self::from_context() }}),
            {INDENT}        }}
            {INDENT}    }}
            {INDENT}}}
        "};
    }

    let cache_name = cache_var_name(&token.name);
    let all_features = cfg_all_features(&check_features);
    let detect_fn_name = lower_snake(&token.name, "detect");

    if arch == "aarch64" {
        let nostd_unavailable = aarch64_nostd_unavailable_cfg(&check_features);
        return formatdoc! {"
            {INDENT}#[inline(always)]
            {INDENT}fn summon() -> Option<Self> {{
            {INDENT}    // Big-endian AArch64 (aarch64_be) disables NEON token selection (#257).
            {INDENT}    #[cfg(target_endian = \"big\")]
            {INDENT}    {{
            {INDENT}        None
            {INDENT}    }}

            {INDENT}    // Compile-time fast path (suppressed by testable_dispatch)
            {INDENT}    #[cfg(all(not(target_endian = \"big\"), {all_features}{dct_guard}))]
            {INDENT}    {{
            {INDENT}        // SAFETY: every feature this token asserts is enabled at
            {INDENT}        // compile time (cfg(target_feature)), so the binary only
            {INDENT}        // runs on CPUs that have them.
            {INDENT}        Some(unsafe {{ Self::from_context() }})
            {INDENT}    }}

            {INDENT}    // No runtime detector and not compile-time enabled: fold directly to None
            {INDENT}    // so no_std builds dead-strip unreachable SIMD kernels and cache/detect code.
            {INDENT}    #[cfg(all(not(target_endian = \"big\"), not(all({all_features})), {nostd_unavailable}))]
            {INDENT}    {{
            {INDENT}        None
            {INDENT}    }}

            {INDENT}    // Runtime path with caching
            {INDENT}    #[cfg(all(
            {INDENT}        not(target_endian = \"big\"),
            {INDENT}        not(all({all_features}{dct_guard})),
            {INDENT}        not(all(not(all({all_features})), {nostd_unavailable}))
            {INDENT}    ))]
            {INDENT}    {{
            {INDENT}        match {cache_name}.load(Ordering::Relaxed) {{
            {INDENT}            // SAFETY: 2 is only ever stored by {detect_fn_name}()
            {INDENT}            // after a positive runtime check of every feature.
            {INDENT}            2 => Some(unsafe {{ Self::from_context() }}),
            {INDENT}            1 => None,
            {INDENT}            _ => {detect_fn_name}(),
            {INDENT}        }}
            {INDENT}    }}
            {INDENT}}}
        "};
    }

    formatdoc! {"
        {INDENT}#[inline(always)]
        {INDENT}fn summon() -> Option<Self> {{
        {INDENT}    // Compile-time fast path (suppressed by testable_dispatch)
        {INDENT}    #[cfg(all({all_features}{dct_guard}))]
        {INDENT}    {{
        {INDENT}        // SAFETY: every feature this token asserts is enabled at
        {INDENT}        // compile time (cfg(target_feature)), so the binary only
        {INDENT}        // runs on CPUs that have them.
        {INDENT}        Some(unsafe {{ Self::from_context() }})
        {INDENT}    }}

        {INDENT}    // No std runtime detector and not compile-time enabled: fold directly to None
        {INDENT}    // so no_std builds dead-strip unreachable SIMD kernels and cache/detect code.
        {INDENT}    #[cfg(all(not(feature = \"std\"), not(all({all_features}))))]
        {INDENT}    {{
        {INDENT}        None
        {INDENT}    }}

        {INDENT}    // Runtime path with caching
        {INDENT}    #[cfg(all(
        {INDENT}        not(all({all_features}{dct_guard})),
        {INDENT}        not(all(not(feature = \"std\"), not(all({all_features}))))
        {INDENT}    ))]
        {INDENT}    {{
        {INDENT}        match {cache_name}.load(Ordering::Relaxed) {{
        {INDENT}            // SAFETY: 2 is only ever stored by {detect_fn_name}()
        {INDENT}            // after a positive runtime check of every feature.
        {INDENT}            2 => Some(unsafe {{ Self::from_context() }}),
        {INDENT}            1 => None,
        {INDENT}            _ => {detect_fn_name}(),
        {INDENT}        }}
        {INDENT}    }}
        {INDENT}}}
    "}
}

/// Predicate matching AArch64 `no_std` targets that have no runtime feature
/// detector for `check_features`.
///
/// Mirrors `src/detect.rs`:
/// - `target_os = "windows"` always has `winarm-cpufeatures` without `std`.
/// - Apple Silicon (`macos` / `macabi` / `sim`) guarantees the M1 baseline
///   features (`neon, aes, sha2, sha3, crc, dotprod, rdm, fp16, fhm, fcma`)
///   even in `no_std` when `-Ctarget-cpu=native` drops `cfg(target_feature)`.
/// - Every other non-`std` AArch64 target (Linux, embedded, iOS devices, and
///   Apple Silicon for post-M1 features like `i8mm`/`bf16`) has no runtime
///   detector, so `summon()` can fold directly to `None`.
fn aarch64_nostd_unavailable_cfg(check_features: &[&str]) -> &'static str {
    const APPLE_M1_BASELINE: &[&str] = &[
        "neon", "aes", "sha2", "sha3", "crc", "dotprod", "rdm", "fp16", "fhm", "fcma",
    ];
    let all_apple_m1 = check_features.iter().all(|f| APPLE_M1_BASELINE.contains(f));
    if all_apple_m1 {
        concat!(
            "not(any(",
            "feature = \"std\", ",
            "target_os = \"windows\", ",
            "all(target_vendor = \"apple\", any(target_os = \"macos\", target_abi = \"macabi\", target_abi = \"sim\"))",
            "))"
        )
    } else {
        "not(any(feature = \"std\", target_os = \"windows\"))"
    }
}

/// Generate the cold-path detection function for a native cached token (x86-64 or AArch64).
///
/// Marked `#[cold] #[inline(never)]` so `summon()`'s inline body stays tiny:
/// an atomic `u8` read plus two-way branch. Hardware probing runs only on the
/// first `summon()` for each token.
fn gen_summon_cold_native(token: &TokenDef, arch: &str) -> String {
    let check_features = native_check_features(token, arch);
    if check_features.is_empty() {
        return String::new();
    }

    let name = &token.name;
    let cache_name = cache_var_name(name);
    let disabled_name = disabled_var_name(name);
    let detect_fn_name = lower_snake(name, "detect");
    let detect_expr = match arch {
        "x86" => gen_x86_detect_expr(&check_features),
        "aarch64" => gen_aarch64_detect_expr(&check_features),
        _ => unreachable!("unknown native arch: {arch}"),
    };
    let dct_guard = ", not(feature = \"testable_dispatch\")";
    let all_features = cfg_all_features(&check_features);

    let detect_cfg = if arch == "aarch64" {
        let nostd_unavailable = aarch64_nostd_unavailable_cfg(&check_features);
        format!(
            "all(not(target_endian = \"big\"), not(all({all_features}{dct_guard})), not(all(not(all({all_features})), {nostd_unavailable})))"
        )
    } else {
        format!(
            "all(not(all({all_features}{dct_guard})), not(all(not(feature = \"std\"), not(all({all_features})))))"
        )
    };

    formatdoc! {"
        #[cfg({detect_cfg})]
        #[cold]
        #[inline(never)]
        fn {detect_fn_name}() -> Option<{name}> {{
            let available = {detect_expr};
            // Publish only while the cache is still undetected (0): a
            // concurrent disable/enable writes the cache itself, and an
            // unconditional store here could overwrite it — resurrecting a
            // token that was disabled mid-detect (lost update: summon()
            // returning Some for a disabled token).
            let _ = {cache_name}.compare_exchange(
                0,
                if available {{ 2 }} else {{ 1 }},
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
            // disable() stores the flag before the cache, so loading the
            // flag after the CAS observes every disable that could have
            // raced this probe.
            if available && !{disabled_name}.load(Ordering::Relaxed) {{
                // SAFETY: `available` — runtime detection just confirmed every
                // feature this token asserts is present on this CPU.
                Some(unsafe {{ {name}::from_context() }})
            }} else {{
                None
            }}
        }}

    "}
}

fn gen_summon_wasm(token: &TokenDef) -> String {
    // Availability is proved at module load; the only dynamic check is an
    // explicit testable_dispatch override, never hardware discovery.
    let check_features: Vec<&str> = token.features.iter().map(|s| s.as_str()).collect();
    let all_conditions = cfg_all_features(&check_features);
    let disabled_name = disabled_var_name(&token.name);
    formatdoc! {"
        {INDENT}#[inline(always)]
        {INDENT}fn summon() -> Option<Self> {{
        {INDENT}    #[cfg(all(target_arch = \"wasm32\", {all_conditions}))]
        {INDENT}    {{
        {INDENT}        // The required wasm features are compile-time enabled; a
        {INDENT}        // runtime that validated this module supports them (wasm has
        {INDENT}        // no runtime feature detection). wasm32 `#[target_feature]`
        {INDENT}        // functions are safe to call, so no `unsafe` is needed.
        {INDENT}        #[cfg(feature = \"testable_dispatch\")]
        {INDENT}        if {disabled_name}.load(Ordering::Relaxed) {{
        {INDENT}            return None;
        {INDENT}        }}
        {INDENT}        Some(Self::from_context())
        {INDENT}    }}
        {INDENT}    #[cfg(not(all(target_arch = \"wasm32\", {all_conditions})))]
        {INDENT}    {{
        {INDENT}        None
        {INDENT}    }}
        {INDENT}}}
    "}
}

fn gen_extraction_methods(out: &mut String, reg: &Registry, token: &TokenDef) {
    // Use feature subset math: generate a method for every same-arch token
    // whose features are a strict subset of this token's features.
    // This is more complete than the parent DAG (catches cross-branch subsets).
    let token_features: std::collections::BTreeSet<&str> =
        token.features.iter().map(|s| s.as_str()).collect();

    let mut targets: Vec<&TokenDef> = reg
        .token
        .iter()
        .filter(|other| {
            other.name != token.name && other.arch == token.arch && {
                let other_features: std::collections::BTreeSet<&str> =
                    other.features.iter().map(|s| s.as_str()).collect();
                other_features.is_subset(&token_features) && other_features != token_features
            }
        })
        .collect();

    if targets.is_empty() {
        return;
    }

    // Sort for deterministic output
    targets.sort_by_key(|t| &t.name);

    let name = &token.name;
    let token_display = token.display_name.as_deref().unwrap_or(name);

    out.push_str(&format!("\nimpl {name} {{\n"));

    // wasm32 `#[target_feature]` functions are safe to call; an `unsafe`
    // block there is reported as unused.
    let wasm = token.arch == "wasm";
    for ancestor in &targets {
        let anc_name = &ancestor.name;
        let short = extraction_name(ancestor);
        let anc_display = ancestor.display_name.as_deref().unwrap_or(anc_name);

        let doc = formatdoc! {"
            {INDENT}/// Extract a {anc_name} — guaranteed because {token_display} implies {anc_display}.
            {INDENT}///
            {INDENT}/// Zero-cost: compiles away entirely.
            {INDENT}#[inline(always)]
        "};
        out.push_str(&doc);
        out.push_str(&if wasm {
            formatdoc! {"
                {INDENT}pub fn {short}(self) -> {anc_name} {{
                {INDENT}    // Holding `self` proves {token_display}'s feature set, a superset
                {INDENT}    // of {anc_display}'s; wasm32 target-feature calls are safe.
                {INDENT}    {anc_name}::from_context()
                {INDENT}}}
            "}
        } else {
            formatdoc! {"
                {INDENT}pub fn {short}(self) -> {anc_name} {{
                {INDENT}    // SAFETY: holding `self` proves this CPU has {token_display}'s
                {INDENT}    // full feature set, a superset of {anc_display}'s (registry-
                {INDENT}    // verified hierarchy), so the ancestor token's claim holds.
                {INDENT}    unsafe {{ {anc_name}::from_context() }}
                {INDENT}}}
            "}
        });

        // Extraction aliases for this ancestor (e.g., .avx512() for X64V4Token)
        for alias_name in &ancestor.extraction_aliases {
            let body = if wasm {
                formatdoc! {"
                    {INDENT}    self.{short}()
                "}
            } else {
                formatdoc! {"
                    {INDENT}    // SAFETY: identical to `.{short}()` — self's feature set is a
                    {INDENT}    // registry-verified superset of {anc_display}'s.
                    {INDENT}    unsafe {{ {anc_name}::from_context() }}
                "}
            };
            out.push_str(&formatdoc! {"

                {INDENT}/// Get a {anc_name} (alias for `.{short}()`)
                {INDENT}#[inline(always)]
                {INDENT}pub fn {alias_name}(self) -> {anc_name} {{
                {body}{INDENT}}}
            "});
        }
    }

    out.push_str("}\n");
}

fn extraction_name(token: &TokenDef) -> &str {
    token.short_name.as_deref().unwrap_or("MISSING_SHORT_NAME")
}

/// Generate disable/getter methods for a real token.
fn gen_disable_methods(
    out: &mut String,
    reg: &Registry,
    token: &TokenDef,
    all_tokens_in_file: &[&TokenDef],
) {
    let name = &token.name;
    let cache_name = cache_var_name(&token.name);
    let disabled_name = disabled_var_name(&token.name);

    // For the compile-time guard, use the FULL unfiltered feature list.
    // The testable_dispatch feature suppresses the guard.
    let base_conditions = cfg_all_features_full(&token.features);
    let all_conditions = format!("{base_conditions}, not(feature = \"testable_dispatch\")");
    let unavailable_cfg = if token.arch == "aarch64" {
        format!("any(target_endian = \"big\", all({all_conditions}))")
    } else {
        format!("all({all_conditions})")
    };

    // Collect descendants (tokens that have this token in their ancestor chain)
    let descendants = collect_descendants(reg, token);

    // Build cascade code
    let cascade_code = gen_cascade_code(&descendants, all_tokens_in_file);

    // Build descendant doc lines
    let descendant_docs = if !descendants.is_empty() {
        let mut lines = String::from("    ///\n    /// **Cascading:** Also affects descendants:\n");
        for desc in &descendants {
            lines.push_str(&format!("    /// - `{}`\n", desc.name));
        }
        lines
    } else {
        String::new()
    };

    out.push_str(&formatdoc! {"

        impl {name} {{
            /// Disable this token process-wide for testing and benchmarking.
            ///
            /// When disabled, `summon()` will return `None` even if the CPU supports
            /// the required features.
            ///
            /// Returns `Err` when all required features are compile-time enabled
            /// (e.g., via `-Ctarget-cpu=native`), since the compiler has already
            /// elided the runtime checks.
        {descendant_docs}    #[allow(clippy::needless_return)]
            pub fn dangerously_disable_token_process_wide(disabled: bool) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {{
                #[cfg({unavailable_cfg})]
                {{
                    let _ = disabled;
                    return Err(crate::tokens::CompileTimeGuaranteedError {{ token_name: Self::NAME, target_features: Self::TARGET_FEATURES, disable_flags: Self::DISABLE_TARGET_FEATURES }});
                }}
                #[cfg(not({unavailable_cfg}))]
                {{
                    {disabled_name}.store(disabled, Ordering::Relaxed);
                    let v = if disabled {{ 1 }} else {{ 0 }};
                    {cache_name}.store(v, Ordering::Relaxed);
        {cascade_code}            Ok(())
                }}
            }}

            /// Check if this token has been manually disabled process-wide.
            ///
            /// Returns `Err` when all required features are compile-time enabled.
            #[allow(clippy::needless_return)]
            pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {{
                #[cfg({unavailable_cfg})]
                {{
                    return Err(crate::tokens::CompileTimeGuaranteedError {{ token_name: Self::NAME, target_features: Self::TARGET_FEATURES, disable_flags: Self::DISABLE_TARGET_FEATURES }});
                }}
                #[cfg(not({unavailable_cfg}))]
                {{
                    Ok({disabled_name}.load(Ordering::Relaxed))
                }}
            }}
        }}
    "});
}

/// Generate cascade code for disabling descendant tokens.
fn gen_cascade_code(descendants: &[&TokenDef], all_tokens_in_file: &[&TokenDef]) -> String {
    let mut cascade = String::new();
    for desc in descendants {
        let desc_cache = cache_var_name(&desc.name);
        let desc_disabled = disabled_var_name(&desc.name);
        let desc_mod = file_module_for_token(desc);
        let in_same_file = all_tokens_in_file.iter().any(|t| t.name == desc.name);

        if in_same_file {
            cascade.push_str(&formatdoc! {"
                {INDENT}{INDENT}{INDENT}{desc_disabled}.store(disabled, Ordering::Relaxed);
                {INDENT}{INDENT}{INDENT}{desc_cache}.store(v, Ordering::Relaxed);
            "});
        } else if let Some(cargo_feat) = &desc.cargo_feature {
            cascade.push_str(&formatdoc! {"
                {INDENT}{INDENT}{INDENT}#[cfg(feature = \"{cargo_feat}\")]
                {INDENT}{INDENT}{INDENT}{{
                {INDENT}{INDENT}{INDENT}    super::{desc_mod}::{desc_disabled}.store(disabled, Ordering::Relaxed);
                {INDENT}{INDENT}{INDENT}    super::{desc_mod}::{desc_cache}.store(v, Ordering::Relaxed);
                {INDENT}{INDENT}{INDENT}}}
            "});
        } else {
            cascade.push_str(&formatdoc! {"
                {INDENT}{INDENT}{INDENT}super::{desc_mod}::{desc_disabled}.store(disabled, Ordering::Relaxed);
                {INDENT}{INDENT}{INDENT}super::{desc_mod}::{desc_cache}.store(v, Ordering::Relaxed);
            "});
        }
    }
    cascade
}

/// BFS through parent DAG and collect all ancestors (deduplicated, stable order).
fn collect_ancestors<'a>(reg: &'a Registry, token: &'a TokenDef) -> Vec<&'a TokenDef> {
    let mut ancestors = Vec::new();
    let mut visited = std::collections::HashSet::new();
    let mut queue: std::collections::VecDeque<&str> =
        token.parents.iter().map(|s| s.as_str()).collect();
    while let Some(name) = queue.pop_front() {
        if !visited.insert(name) {
            continue;
        }
        if let Some(parent) = reg.token.iter().find(|t| t.name == name) {
            ancestors.push(parent);
            for gp in &parent.parents {
                queue.push_back(gp.as_str());
            }
        }
    }
    ancestors
}

/// Collect all descendants (tokens that have this token in their ancestor chain).
fn collect_descendants<'a>(reg: &'a Registry, token: &'a TokenDef) -> Vec<&'a TokenDef> {
    let mut descendants = Vec::new();
    for other in &reg.token {
        if other.name == token.name {
            continue;
        }
        // Check if token is an ancestor of other
        let ancestors = collect_ancestors(reg, other);
        if ancestors.iter().any(|a| a.name == token.name) {
            descendants.push(other);
        }
    }
    descendants
}

// ============================================================================
// Stub token implementations (cross-platform)
// ============================================================================

fn gen_stub_tokens(
    reg: &Registry,
    tokens: &[&TokenDef],
    deprecated_traits: &[&str],
    major_version: u32,
) -> String {
    let _ = reg; // available if needed later
    let mut out = String::with_capacity(2048);

    out.push_str(&formatdoc! {"
        //! Generated from token-registry.toml — DO NOT EDIT.
        //!
        //! Stub tokens: `summon()` always returns `None`.

        use crate::tokens::SimdToken;
    "});

    // Collect all trait names
    let trait_names: Vec<&str> = tokens
        .iter()
        .flat_map(|t| t.traits.iter().map(|s| s.as_str()))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();

    if !trait_names.is_empty() {
        if trait_names.iter().any(|t| deprecated_traits.contains(t)) {
            out.push_str("#[allow(deprecated)]\n");
        }
        let traits_list = trait_names.join(", ");
        out.push_str(&format!("use crate::tokens::{{{traits_list}}};\n"));
    }

    out.push('\n');

    // Generate struct + SimdToken impl for each token
    for token in tokens {
        gen_stub_token_struct(&mut out, token);
        out.push('\n');
    }

    // Aliases
    for token in tokens {
        gen_aliases(&mut out, token);
    }

    // Tier tags — compile-time assertion constants (same tags as real tokens)
    gen_tier_tags(&mut out, tokens, major_version);

    // Trait impls (same as real — traits apply to stubs too for generic code)
    gen_trait_impls(&mut out, tokens, deprecated_traits);

    out
}

fn gen_stub_token_struct(out: &mut String, token: &TokenDef) {
    let name = &token.name;
    let display = token.display_name.as_deref().unwrap_or(name);

    // Feature flag strings — stubs carry the SAME strings as real tokens
    let (_, target_features, enable_flags, disable_flags) = feature_flag_strings(token);

    out.push_str(&format!(
        "/// Stub for {display} token (not available on this architecture).\n"
    ));
    if token.arch == "aarch64" {
        out.push_str(
            "///\n\
             /// On AArch64, this token is only available on little-endian targets (`target_endian = \"little\"`);\n\
             /// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.\n",
        );
    }
    out.push_str(&formatdoc! {"
        #[derive(Clone, Copy, Debug)]
        pub struct {name} {{
            _private: (),
        }}

        impl crate::tokens::Sealed for {name} {{}}

        impl SimdToken for {name} {{
            const NAME: &'static str = \"{display}\";
            const TARGET_FEATURES: &'static str = \"{target_features}\";
            const ENABLE_TARGET_FEATURES: &'static str = \"{enable_flags}\";
            const DISABLE_TARGET_FEATURES: &'static str = \"{disable_flags}\";

            #[inline]
            fn compiled_with() -> Option<bool> {{
                Some(false) // Wrong architecture
            }}

            // Note: guaranteed() has a default impl in the trait that calls compiled_with()

            #[inline]
            fn summon() -> Option<Self> {{
                None // Not available on this architecture
            }}

        }}

        impl {name} {{
            /// **Deprecated:** Use `from_context()` on native architectures (or [`SimdToken::summon`] for cross-platform runtime detection) instead.
            ///
            /// Construct a proof for a foreign architecture. Always `unsafe`.
            ///
            /// On this token's native architecture the constructor is
            /// `from_context()`, a **safe** `#[target_feature]` function that
            /// rustc checks against the caller's feature context. The current
            /// compilation target is a different architecture, so no such
            /// context can exist, there is nothing for rustc to check, and no
            /// `from_context()` is generated — only this `unsafe fn`.
            ///
            /// # Safety
            ///
            /// Unsatisfiable: this token asserts CPU features that the target
            /// architecture does not have. Any token produced here is a lie,
            /// and using it to enter a SIMD region is undefined behavior. It
            /// exists so cross-architecture code compiles, not to be called.
            #[deprecated(
                since = \"0.9.29\",
                note = \"Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all\"
            )]
            #[inline(always)]
            pub unsafe fn forge_token_dangerously() -> Self {{
                Self {{ _private: () }}
            }}
        }}

        impl {name} {{
            /// This token is not available on this architecture.
            pub fn dangerously_disable_token_process_wide(_disabled: bool) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {{
                Err(crate::tokens::CompileTimeGuaranteedError {{ token_name: Self::NAME, target_features: Self::TARGET_FEATURES, disable_flags: Self::DISABLE_TARGET_FEATURES }})
            }}

            /// This token is not available on this architecture.
            pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {{
                Err(crate::tokens::CompileTimeGuaranteedError {{ token_name: Self::NAME, target_features: Self::TARGET_FEATURES, disable_flags: Self::DISABLE_TARGET_FEATURES }})
            }}
        }}
    "});
}

// ============================================================================
// Aliases (shared between real and stub)
// ============================================================================

fn gen_aliases(out: &mut String, token: &TokenDef) {
    for alias in &token.aliases {
        if let Some(msg) = token.deprecated_aliases.get(alias) {
            let escaped = msg.replace('"', "\\\"");
            out.push_str(&formatdoc! {"
                /// **Deprecated:** Use [`{name}`] instead.
                #[deprecated(since = \"0.9.9\", note = \"{escaped}\")]
                pub type {alias} = {name};

            ", name = token.name});
        } else {
            out.push_str(&formatdoc! {"
                /// Type alias for [`{name}`].
                pub type {alias} = {name};

            ", name = token.name});
        }
    }
}

// ============================================================================
// Trait impls (shared between real and stub)
// ============================================================================

fn gen_trait_impls(out: &mut String, tokens: &[&TokenDef], deprecated_trait_names: &[&str]) {
    // Group by trait for readability
    let mut trait_to_tokens: std::collections::BTreeMap<&str, Vec<&str>> =
        std::collections::BTreeMap::new();

    for token in tokens {
        for trait_name in &token.traits {
            trait_to_tokens
                .entry(trait_name.as_str())
                .or_default()
                .push(&token.name);
        }
    }

    if trait_to_tokens.is_empty() {
        return;
    }

    out.push('\n');

    for (trait_name, token_names) in &trait_to_tokens {
        let needs_allow = deprecated_trait_names.contains(trait_name);
        for token_name in token_names {
            if needs_allow {
                out.push_str("#[allow(deprecated)]\n");
            }
            out.push_str(&format!("impl {trait_name} for {token_name} {{}}\n"));
        }
    }
}

// ============================================================================
// Tier tags — compile-time assertion constants
// ============================================================================

/// Generate tier tags and shared tier assertion constants for each token.
///
/// The expected tag is encoded in the assertion constant's name. Arcane refers
/// to it through the type in the signature, without requiring an archmage path.
fn gen_tier_tags(out: &mut String, tokens: &[&TokenDef], major_version: u32) {
    out.push('\n');
    for token in tokens {
        let name = &token.name;
        let tag = tier_tag(name, major_version);
        out.push_str(&formatdoc! {"
            impl {name} {{
                #[doc(hidden)]
                pub const __ARCHMAGE_TIER_TAG: u32 = 0x{tag:08X};

                #[doc(hidden)]
                pub const __ARCHMAGE_ASSERT_TIER_{tag:08X}: () =
                    [()][!(Self::__ARCHMAGE_TIER_TAG == 0x{tag:08X}) as usize];
            }}

        "});
    }
}

// ============================================================================
// Trait definitions
// ============================================================================

fn gen_into_concrete(reg: &Registry) -> String {
    let token_imports = reg
        .token
        .iter()
        .map(|token| token.name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    let mut out = formatdoc! {r#"
        //! Generated from token-registry.toml — DO NOT EDIT.
        //!
        //! Regenerate with: cargo xtask generate

        use super::{{{token_imports}}};
        use crate::tokens::{{ScalarToken, SimdToken}};

        /// Recover concrete proofs from a generic SIMD token.
        ///
        /// The `as_*` methods check the token's exact type. The `try_*` methods also
        /// accept descendants of the requested token in the registry's parent
        /// hierarchy. For example, an [`X64V4Token`] can supply a proof through
        /// [`Self::try_v3`], while [`Self::as_x64v3`] returns `None` for it.
        ///
        /// Both forms use the proof already held by the caller. They perform no
        /// CPU detection, and monomorphization lets the compiler fold the checks.
        /// For a known concrete type, its inherent extraction method (such as
        /// `X64V4Token::v3`) gives the parent proof directly on the native target.
        ///
        /// # Example
        ///
        /// Check stronger proofs first when multiple tiers can run the operation.
        ///
        /// ```rust
        /// use archmage::{{IntoConcreteToken, ScalarToken, SimdToken, X64V4Token}};
        ///
        /// fn selected_tier(token: impl IntoConcreteToken) -> &'static str {{
        ///     if let Some(proof) = token.try_v4x() {{
        ///         proof.name()
        ///     }} else if let Some(proof) = token.try_v4() {{
        ///         proof.name()
        ///     }} else if let Some(proof) = token.try_v3() {{
        ///         proof.name()
        ///     }} else if let Some(proof) = token.try_neon() {{
        ///         proof.name()
        ///     }} else if let Some(proof) = token.try_wasm128() {{
        ///         proof.name()
        ///     }} else {{
        ///         "Scalar"
        ///     }}
        /// }}
        ///
        /// assert_eq!(selected_tier(ScalarToken), "Scalar");
        /// if let Some(v4) = X64V4Token::summon() {{
        ///     assert_eq!(selected_tier(v4), X64V4Token::NAME);
        ///     assert!(v4.as_x64v3().is_none());
        ///     assert!(v4.try_v3().is_some());
        /// }}
        /// ```
        pub trait IntoConcreteToken: SimdToken + Sized {{
    "#};

    for token in &reg.token {
        let name = &token.name;
        let exact = dispatch_identity(token);
        out.push_str(&formatdoc! {"
            {INDENT}/// Returns the proof if this token is exactly [`{name}`].
            {INDENT}#[inline(always)]
            {INDENT}fn {exact}(self) -> Option<{name}> {{
            {INDENT}    None
            {INDENT}}}

        "});
    }
    out.push_str(&formatdoc! {"
        {INDENT}/// Returns the proof if this token is exactly [`ScalarToken`].
        {INDENT}#[inline(always)]
        {INDENT}fn as_scalar(self) -> Option<ScalarToken> {{
        {INDENT}    None
        {INDENT}}}
    "});

    for token in &reg.token {
        let name = &token.name;
        let exact = dispatch_identity(token);
        let tier = token.try_method_name();
        out.push_str(&formatdoc! {"

            {INDENT}/// Returns a [`{name}`] proof from that token or a descendant in the
            {INDENT}/// registry's parent hierarchy. Returns `None` for other tokens.
            {INDENT}/// Use [`Self::{exact}`] to check for the exact type.
            {INDENT}#[inline(always)]
            {INDENT}fn {tier}(self) -> Option<{name}> {{
            {INDENT}    None
            {INDENT}}}
        "});
    }
    out.push_str("}\n");
    out.push_str(&formatdoc! {"

        impl IntoConcreteToken for ScalarToken {{
            #[inline(always)]
            fn as_scalar(self) -> Option<ScalarToken> {{
                Some(self)
            }}
        }}
    "});

    for token in &reg.token {
        let name = &token.name;
        let exact = dispatch_identity(token);
        let tier = token.try_method_name();
        out.push_str(&formatdoc! {"

            impl IntoConcreteToken for {name} {{
                #[inline(always)]
                fn {exact}(self) -> Option<{name}> {{
                    Some(self)
                }}

                #[inline(always)]
                fn {tier}(self) -> Option<{name}> {{
                    Some(self)
                }}
        "});

        // Only native tokens can be summoned or have inherent extraction methods.
        let native = match token.arch.as_str() {
            "x86" => r#"all(target_arch = "x86_64", target_feature = "sse2")"#,
            "aarch64" => r#"target_arch = "aarch64""#,
            "wasm" => r#"target_arch = "wasm32""#,
            arch => unreachable!("unknown token architecture: {arch}"),
        };
        for ancestor in collect_ancestors(reg, token) {
            let name = &ancestor.name;
            let tier = ancestor.try_method_name();
            let extract = extraction_name(ancestor);
            out.push_str(&formatdoc! {"

                {INDENT}#[cfg({native})]
                {INDENT}#[inline(always)]
                {INDENT}fn {tier}(self) -> Option<{name}> {{
                {INDENT}    Some(self.{extract}())
                {INDENT}}}
            "});
        }
        out.push_str("}\n");
    }
    out
}

fn dispatch_identity(token: &TokenDef) -> &str {
    token.dispatch_as.as_deref().expect("validated dispatch_as")
}

fn gen_traits(reg: &Registry) -> String {
    let mut out = String::with_capacity(2048);

    out.push_str(&formatdoc! {"
        //! Generated from token-registry.toml — DO NOT EDIT.
        //!
        //! Marker traits for SIMD capability levels.

        use crate::tokens::SimdToken;

    "});

    let deprecated_names: Vec<&str> = reg
        .traits
        .iter()
        .filter(|t| t.deprecated.is_some())
        .map(|t| t.name.as_str())
        .collect();

    for trait_def in &reg.traits {
        gen_trait_def(&mut out, trait_def, &deprecated_names);
        out.push('\n');
    }

    out
}

fn gen_trait_def(out: &mut String, trait_def: &TraitDef, deprecated_trait_names: &[&str]) {
    let doc_block = gen_doc_comment(&trait_def.doc);
    let name = &trait_def.name;

    // If this trait or any parent is deprecated, add #[allow(deprecated)]
    let has_deprecated_parent = trait_def
        .parents
        .iter()
        .any(|p| deprecated_trait_names.contains(&p.as_str()));
    let allow_deprecated = if has_deprecated_parent || trait_def.deprecated.is_some() {
        "#[allow(deprecated)]\n"
    } else {
        ""
    };

    let dep_attr = if let Some(msg) = &trait_def.deprecated {
        format!(
            "#[deprecated(since = \"0.9.9\", note = \"{}\")]\n",
            msg.replace('"', "\\\"")
        )
    } else {
        String::new()
    };

    if trait_def.parents.is_empty() {
        out.push_str(&formatdoc! {"
            {doc_block}{allow_deprecated}{dep_attr}pub trait {name}: SimdToken {{}}
        "});
    } else {
        let bounds = trait_def.parents.join(" + ");
        out.push_str(&formatdoc! {"
            {doc_block}{allow_deprecated}{dep_attr}pub trait {name}: {bounds} {{}}
        "});
    }
}

// ============================================================================
// Module file
// ============================================================================

fn gen_mod_rs() -> String {
    formatdoc! {r#"
        //! Generated from token-registry.toml — DO NOT EDIT.
        //!
        //! cfg-gated module imports and re-exports for all token types.

        mod into_concrete;
        pub use into_concrete::IntoConcreteToken;

        mod traits;
        pub use traits::*;

        // x86_64: real tokens require baseline SSE2; other targets use stubs.
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        mod x86;
        #[cfg(all(target_arch = "x86_64", target_feature = "sse2"))]
        pub use x86::*;

        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        mod x86_stubs;
        #[cfg(not(all(target_arch = "x86_64", target_feature = "sse2")))]
        pub use x86_stubs::*;

        // aarch64: real implementations on aarch64, stubs elsewhere
        #[cfg(target_arch = "aarch64")]
        mod arm;
        #[cfg(target_arch = "aarch64")]
        pub use arm::*;

        #[cfg(not(target_arch = "aarch64"))]
        mod arm_stubs;
        #[cfg(not(target_arch = "aarch64"))]
        pub use arm_stubs::*;

        // wasm32: real implementations on wasm32, stubs elsewhere
        #[cfg(target_arch = "wasm32")]
        mod wasm;
        #[cfg(target_arch = "wasm32")]
        pub use wasm::*;

        #[cfg(not(target_arch = "wasm32"))]
        mod wasm_stubs;
        #[cfg(not(target_arch = "wasm32"))]
        pub use wasm_stubs::*;

        #[cfg(feature = "std")]
        pub(super) mod testing_slots;
    "#}
}

/// Generate `src/tokens/generated/testing_slots.rs` deriving transitive cascade
/// descendant indices directly from the token registry DAG.
fn gen_testing_slots(
    reg: &Registry,
    x86_tokens: &[&TokenDef],
    arm_tokens: &[&TokenDef],
    wasm_tokens: &[&TokenDef],
) -> String {
    let format_arch_block = |cfg: &str, tokens: &[&TokenDef]| -> String {
        let mut block = format!("    #[cfg({cfg})]\n    {{\n");
        for token in tokens {
            let desc_names: std::collections::HashSet<&str> = collect_descendants(reg, token)
                .into_iter()
                .map(|d| d.name.as_str())
                .collect();
            let indices: Vec<String> = tokens
                .iter()
                .enumerate()
                .filter(|(_, other)| desc_names.contains(other.name.as_str()))
                .map(|(idx, _)| idx.to_string())
                .collect();
            let name = &token.name;
            let desc_slice = indices.join(", ");
            block.push_str(&format!(
                "        slots.push(TokenSlot::new::<crate::{name}>(\n\
                 \x20           &[{desc_slice}],\n\
                 \x20           crate::{name}::dangerously_disable_token_process_wide,\n\
                 \x20       ));\n"
            ));
        }
        block.push_str("    }\n");
        block
    };

    let x86_block = format_arch_block(
        "all(target_arch = \"x86_64\", target_feature = \"sse2\")",
        x86_tokens,
    );
    let arm_block = format_arch_block(
        "all(target_arch = \"aarch64\", target_endian = \"little\")",
        arm_tokens,
    );
    let wasm_block = format_arch_block("target_arch = \"wasm32\"", wasm_tokens);

    formatdoc! {"
        //! Generated from token-registry.toml — DO NOT EDIT.
        //!
        //! Test token slots and transitive cascade descendant indices derived from
        //! the token registry DAG.

        use crate::testing::TokenSlot;

        pub(crate) fn build_token_slots() -> Vec<TokenSlot> {{
            #[allow(unused_mut)]
            let mut slots = Vec::new();

        {x86_block}
        {arm_block}
        {wasm_block}
            // ScalarToken is always available and does not contribute to permutations.
            slots
        }}
    "}
}

// ============================================================================
// Helpers
// ============================================================================

/// Indent constant for generated code inside impl blocks.
const INDENT: &str = "    ";

/// Compute the feature flag strings for a token:
/// (target_features, enable_flags, disable_flags).
///
/// All features are included (sse/sse2 are NOT stripped for x86).
/// For aarch64: includes all features (neon is NOT baseline).
/// For wasm: uses "simd128".
fn feature_flag_strings(token: &TokenDef) -> (&'static str, String, String, String) {
    let filtered: Vec<&str> = match token.arch.as_str() {
        "x86" => token.features.iter().map(|s| s.as_str()).collect(),
        "aarch64" => token.features.iter().map(|s| s.as_str()).collect(),
        "wasm" => token.features.iter().map(|s| s.as_str()).collect(),
        _ => vec![],
    };

    if filtered.is_empty() {
        return ("", String::new(), String::new(), String::new());
    }

    let target_features = filtered.join(",");
    let enable = format!(
        "-Ctarget-feature={}",
        filtered
            .iter()
            .map(|f| format!("+{f}"))
            .collect::<Vec<_>>()
            .join(",")
    );
    let disable = format!(
        "-Ctarget-feature={}",
        filtered
            .iter()
            .map(|f| format!("-{f}"))
            .collect::<Vec<_>>()
            .join(",")
    );

    // We return a &'static str "" placeholder — caller must use the Strings
    ("", target_features, enable, disable)
}

/// Determine which generated module file a token lives in.
fn file_module_for_token(token: &TokenDef) -> &str {
    match token.arch.as_str() {
        "x86" => "x86",
        "aarch64" => "arm",
        "wasm" => "wasm",
        _ => "unknown",
    }
}

/// Generate `target_feature = "feat1", target_feature = "feat2", ...` for cfg(all(...)).
fn cfg_all_features(features: &[&str]) -> String {
    features
        .iter()
        .map(|f| format!("target_feature = \"{f}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Generate cfg conditions from full (owned) feature list.
fn cfg_all_features_full(features: &[String]) -> String {
    features
        .iter()
        .map(|f| format!("target_feature = \"{f}\""))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Generate x86 feature detection expression.
fn gen_x86_detect_expr(features: &[&str]) -> String {
    if features.len() == 1 {
        format!("crate::is_x86_feature_available!(\"{}\")", features[0])
    } else {
        let parts: Vec<String> = features
            .iter()
            .map(|f| format!("crate::is_x86_feature_available!(\"{f}\")"))
            .collect();
        parts.join("\n                        && ")
    }
}

/// Generate aarch64 feature detection expression.
fn gen_aarch64_detect_expr(features: &[&str]) -> String {
    if features.len() == 1 {
        format!("crate::is_aarch64_feature_available!(\"{}\")", features[0])
    } else {
        let parts: Vec<String> = features
            .iter()
            .map(|f| format!("crate::is_aarch64_feature_available!(\"{f}\")"))
            .collect();
        parts.join("\n                        && ")
    }
}

/// Generate a doc comment block from an optional doc string.
fn gen_doc_comment(doc: &Option<String>) -> String {
    match doc {
        Some(doc) => {
            let mut block = String::new();
            for line in doc.lines() {
                if line.is_empty() {
                    block.push_str("///\n");
                } else {
                    block.push_str(&format!("/// {line}\n"));
                }
            }
            block
        }
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::Registry;
    use std::path::Path;

    fn load_test_registry() -> Registry {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("token-registry.toml");
        Registry::load(&path).expect("Failed to load token-registry.toml")
    }

    #[test]
    fn generates_expected_file_set() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);
        let names: Vec<&str> = files.iter().map(|(n, _)| n.as_str()).collect();

        // Must produce exactly these files
        let expected = [
            "x86.rs",
            "arm.rs",
            "wasm.rs",
            "x86_stubs.rs",
            "arm_stubs.rs",
            "wasm_stubs.rs",
            "traits.rs",
            "into_concrete.rs",
            "testing_slots.rs",
            "mod.rs",
        ];
        for exp in &expected {
            assert!(
                names.contains(exp),
                "Missing expected file: {exp}. Got: {names:?}"
            );
        }
        assert_eq!(
            files.len(),
            expected.len(),
            "Unexpected file count. Got: {names:?}"
        );
    }

    #[test]
    fn x86_real_tokens_contain_all_x86_tokens() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);
        let x86_code = &files.iter().find(|(n, _)| n == "x86.rs").unwrap().1;

        let x86_tokens: Vec<&str> = reg
            .token
            .iter()
            .filter(|t| t.arch == "x86")
            .map(|t| t.name.as_str())
            .collect();

        for token_name in &x86_tokens {
            assert!(
                x86_code.contains(&format!("pub struct {token_name}")),
                "x86.rs missing struct definition for {token_name}"
            );
            assert!(
                x86_code.contains(&format!("impl SimdToken for {token_name}")),
                "x86.rs missing SimdToken impl for {token_name}"
            );
        }
    }

    #[test]
    fn arm_real_tokens_contain_all_arm_tokens() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);
        let arm_code = &files.iter().find(|(n, _)| n == "arm.rs").unwrap().1;

        let arm_tokens: Vec<&str> = reg
            .token
            .iter()
            .filter(|t| t.arch == "aarch64")
            .map(|t| t.name.as_str())
            .collect();

        for token_name in &arm_tokens {
            assert!(
                arm_code.contains(&format!("pub struct {token_name}")),
                "arm.rs missing struct definition for {token_name}"
            );
            assert!(
                arm_code.contains(&format!("impl SimdToken for {token_name}")),
                "arm.rs missing SimdToken impl for {token_name}"
            );
        }
    }

    #[test]
    fn stubs_return_none_for_summon() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);

        for (name, code) in &files {
            if name.ends_with("_stubs.rs") {
                // Every stub's summon must return None
                assert!(
                    !code.contains("Some(Self"),
                    "{name} contains Some(Self — stubs must only return None"
                );
            }
        }
    }

    #[test]
    fn traits_file_contains_all_traits() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);
        let traits_code = &files.iter().find(|(n, _)| n == "traits.rs").unwrap().1;

        for trait_def in &reg.traits {
            assert!(
                traits_code.contains(&format!("pub trait {}", trait_def.name)),
                "traits.rs missing trait: {}",
                trait_def.name
            );
        }
    }

    #[test]
    fn real_tokens_have_summon_and_compiled_with() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);

        for (name, code) in &files {
            if name == "x86.rs" || name == "arm.rs" || name == "wasm.rs" {
                // Every real token file must implement summon() and compiled_with()
                let arch_tokens: Vec<&str> = reg
                    .token
                    .iter()
                    .filter(|t| match name.as_str() {
                        "x86.rs" => t.arch == "x86",
                        "arm.rs" => t.arch == "aarch64",
                        "wasm.rs" => t.arch == "wasm",
                        _ => false,
                    })
                    .map(|t| t.name.as_str())
                    .collect();

                for token_name in &arch_tokens {
                    assert!(
                        code.contains("fn summon()"),
                        "{name} missing summon() for {token_name}"
                    );
                    assert!(
                        code.contains("fn compiled_with()"),
                        "{name} missing compiled_with() for {token_name}"
                    );
                }
            }
        }
    }

    #[test]
    fn parent_extraction_methods_generated() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);
        let x86_code = &files.iter().find(|(n, _)| n == "x86.rs").unwrap().1;

        // X64V3Token has parent X64V2Token — should generate extraction method
        let v3 = reg.find_token("X64V3Token").unwrap();
        assert!(
            !v3.parents.is_empty(),
            "X64V3Token should have parents for this test"
        );
        // The short_name of the parent becomes the extraction method
        let v2 = reg.find_token("X64V2Token").unwrap();
        let short = v2.short_name.as_deref().expect("X64V2Token has short_name");
        assert!(
            x86_code.contains(&format!("pub fn {short}(self)")),
            "x86.rs missing parent extraction method {short}() on X64V3Token",
        );
    }

    #[test]
    fn cache_variable_names_are_unique() {
        let reg = load_test_registry();

        let mut cache_names = std::collections::HashSet::new();
        for token in &reg.token {
            if token.arch == "any" {
                continue;
            }
            let name = cache_var_name(&token.name);
            assert!(
                cache_names.insert(name.clone()),
                "Duplicate cache variable: {name} (from {})",
                token.name
            );
        }
    }

    #[test]
    fn mod_rs_routes_all_architectures() {
        let reg = load_test_registry();
        let files = generate_token_files(&reg, 0);
        let mod_code = &files.iter().find(|(n, _)| n == "mod.rs").unwrap().1;

        // Must have cfg routing for all architectures
        assert!(
            mod_code.contains("target_arch = \"x86_64\""),
            "mod.rs missing x86_64 routing"
        );
        assert!(
            mod_code.contains("target_arch = \"aarch64\""),
            "mod.rs missing aarch64 routing"
        );
        assert!(
            mod_code.contains("target_arch = \"wasm32\""),
            "mod.rs missing wasm32 routing"
        );
    }
}
