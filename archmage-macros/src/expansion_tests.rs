//! Exercise the implementation without rustc's proc-macro bridge. The existing
//! tests/expand corpus remains the reviewed, compiled input/output oracle.
//! These tests add cross-architecture and error-path coverage on every host.
use super::*;
use proc_macro2::{Delimiter, Group, Spacing, TokenStream as Tokens, TokenTree};
use quote::{ToTokens, quote};

pub(super) fn expand(name: &str, args: Tokens, item: Tokens) -> syn::Result<Tokens> {
    Ok(match name {
        "arcane" | "simd_fn" | "token_target_features_boundary" => {
            arcane_impl(syn::parse2(item)?, name, syn::parse2(args)?)
        }
        "rite" | "token_target_features" => rite_impl(syn::parse2(item)?, syn::parse2(args)?),
        "attune" => crate::attune::expand(args, item)?,
        "autoversion" => autoversion_impl(syn::parse2(item)?, syn::parse2(args)?),
        "magetypes" => {
            let args: magetypes::MagetypesArgs = syn::parse2(args)?;
            let tiers = if args.tiers.is_empty() {
                default_tiers(true)
            } else {
                resolve_tiers(&args.tiers, proc_macro2::Span::call_site(), true)?
            };
            magetypes::magetypes_impl(
                syn::parse2(item)?,
                &tiers,
                args.rite_flag,
                args.in_impl,
                &args.defines,
            )
        }
        _ => panic!("unrecognized macro {name}"),
    })
}

fn check_item(item: Tokens, count: &mut usize) {
    let Ok(mut fun) = syn::parse2::<LightFn>(item) else {
        return;
    };
    let Some(index) = fun.attrs.iter().position(|a| {
        a.path().segments.last().is_some_and(|s| {
            matches!(
                s.ident.to_string().as_str(),
                "arcane"
                    | "rite"
                    | "magetypes"
                    | "autoversion"
                    | "simd_fn"
                    | "token_target_features"
                    | "token_target_features_boundary"
            )
        })
    }) else {
        return;
    };
    let attr = fun.attrs.remove(index);
    let args = match &attr.meta {
        syn::Meta::List(l) => l.tokens.clone(),
        _ => Tokens::new(),
    };
    let name = attr.path().segments.last().unwrap().ident.to_string();
    let output = expand(&name, args, fun.to_token_stream()).unwrap();
    assert!(!output.is_empty(), "{name}");
    // Both successful expansions and intentional compile_error! outputs must
    // remain valid Rust syntax. Compiler acceptance is checked by macro_expand.
    syn::parse2::<syn::File>(output.clone()).unwrap_or_else(|e| panic!("{name}: {e}\n{output}"));
    *count += 1;
}

fn visit(items: Vec<syn::Item>, count: &mut usize) {
    for item in items {
        match item {
            syn::Item::Fn(f) => check_item(f.into_token_stream(), count),
            syn::Item::Mod(m) => {
                if let Some((_, items)) = m.content {
                    visit(items, count);
                }
            }
            syn::Item::Impl(i) => {
                for item in i.items {
                    if let syn::ImplItem::Fn(f) = item {
                        check_item(f.into_token_stream(), count);
                    }
                }
            }
            _ => {}
        }
    }
}

#[test]
fn existing_input_corpus_exercises_internal_expansion() {
    fn walk(dir: &std::path::Path, count: &mut usize) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(&path, count);
            } else if path.extension().is_some_and(|e| e == "rs")
                && !path.to_string_lossy().ends_with(".expanded.rs")
            {
                let file = syn::parse_file(&std::fs::read_to_string(&path).unwrap()).unwrap();
                visit(file.items, count);
            }
        }
    }
    let mut count = 0;
    walk(
        &std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../tests/expand"),
        &mut count,
    );
    assert!(count >= 100, "vacuous fixture scan: {count}");
}

#[test]
fn every_registered_token_and_trait_expands_on_every_host() {
    for name in generated::ALL_CONCRETE_TOKENS
        .iter()
        .chain(generated::ALL_TRAIT_NAMES)
    {
        let ty: syn::Type = syn::parse_str(name).unwrap();
        for macro_name in ["arcane", "rite"] {
            if !generated::ALL_CONCRETE_TOKENS.contains(name) {
                continue;
            }
            for args in [
                quote!(),
                quote!(cfg(custom)),
                quote!(import_magetypes),
                quote!(import_intrinsics),
            ] {
                let input = quote!(#[allow(unused)] pub fn kernel<'a, const N: usize>(token: archmage::#ty, data: &'a [u8; N]) -> &'a [u8; N] { opaque!(Token, "Token", 'x'); data });
                let out = expand(macro_name, args, input).unwrap();
                let text = out.to_string();
                if !cfg!(feature = "avx512") && text.contains("requires the `avx512` feature") {
                    continue;
                }
                assert!(
                    !text.contains("compile_error"),
                    "{name} {macro_name}: {text}"
                );
                assert!(
                    text.contains("opaque ! (Token , \"Token\" , 'x')"),
                    "{text}"
                );
                assert!(text.contains("target_feature"), "{name}");
                syn::parse2::<syn::File>(out).unwrap();
            }
        }
        // Explicit paths and trait bounds must retain their original spelling.
        for signature in [
            quote!(fn kernel<T: archmage::#ty + Copy>(token: T) {}),
            quote!(fn kernel<T>(token: T) where T: archmage::#ty {}),
            quote!(fn kernel(token: impl archmage::#ty + Copy) {}),
        ] {
            let out = expand("arcane", quote!(), signature).unwrap();
            assert!(!out.to_string().contains("compile_error"), "{name}: {out}");
        }
    }
}

#[test]
fn expansion_modes_preserve_body_and_generated_contracts() {
    for (name, args, input, required) in [
        (
            "arcane",
            quote!(nested, _self = Container),
            quote!(
                fn kernel(&mut self, token: X64V3Token) -> Self {
                    opaque!(_self);
                    todo!()
                }
            ),
            "__simd_inner_kernel",
        ),
        (
            "arcane",
            quote!(_self = X64V3Token),
            quote!(
                fn kernel(self) {
                    opaque!(_self);
                }
            ),
            "__ARCHMAGE_ASSERT_TIER_",
        ),
        (
            "arcane",
            quote!(nested),
            quote!(
                fn kernel(token: X64V3Token, (x, y): (u8, u8), _: u32) {
                    opaque!(x, y);
                }
            ),
            "__archmage_arg_",
        ),
        (
            "arcane",
            quote!(suppress_const_test),
            quote!(
                unsafe fn kernel(token: X64V3Token) {
                    opaque!();
                }
            ),
            "target_feature",
        ),
        (
            "rite",
            quote!(scalar),
            quote!(
                fn kernel() {
                    opaque!();
                }
            ),
            "inline",
        ),
        (
            "rite",
            quote!(v3, neon, wasm128, scalar, cfg(custom)),
            quote!(
                fn kernel() {
                    opaque!();
                }
            ),
            "kernel_neon",
        ),
        (
            "autoversion",
            quote!(v3, neon, default, cfg(custom)),
            quote!(
                pub fn kernel<const N: usize>(data: &[u8; N]) {
                    opaque!(data);
                }
            ),
            "kernel_default",
        ),
        (
            "autoversion",
            quote!(v3, neon, scalar, _self = Container),
            quote!(
                fn kernel(&self, token: SimdToken) {
                    opaque!(_self);
                }
            ),
            "SIMDTOKEN_DEPRECATED",
        ),
        (
            "autoversion",
            quote!(scalar),
            quote!(
                fn kernel(token: ScalarToken) {
                    opaque!();
                }
            ),
            "kernel_scalar",
        ),
        (
            "magetypes",
            quote!(rite, define(f32x8, u8x16), v3, neon, scalar),
            quote!(
                fn kernel(token: Token) {
                    opaque!(Token, "Token");
                }
            ),
            "type f32x8",
        ),
        (
            "magetypes",
            quote!(rite, v3(cfg(custom)), default),
            quote!(
                fn kernel() {
                    opaque!();
                }
            ),
            "kernel_default",
        ),
    ] {
        let out = expand(name, args, input).unwrap();
        let text = out.to_string();
        assert!(!text.contains("compile_error"), "{text}");
        assert!(text.contains(required), "{name} missing {required}: {text}");
        assert!(text.contains("opaque !"), "{name}: {text}");
        syn::parse2::<syn::File>(out).unwrap();
    }
}

#[test]
fn rejected_inputs_keep_actionable_diagnostics() {
    for (name, args, input, expected) in [
        (
            "magetypes",
            quote!(v3(cfg(custom)), default),
            quote!(
                fn kernel() {
                    opaque!();
                }
            ),
            "requires a token parameter",
        ),
        (
            "arcane",
            quote!(stub),
            quote!(
                fn f(t: X64V3Token) {}
            ),
            "`stub` has been removed",
        ),
        (
            "rite",
            quote!(stub),
            quote!(
                fn f(t: X64V3Token) {}
            ),
            "`stub` has been removed",
        ),
        (
            "arcane",
            quote!(nonsense),
            quote!(
                fn f(t: X64V3Token) {}
            ),
            "unknown arcane argument",
        ),
        (
            "arcane",
            quote!(nested),
            quote!(
                fn f(&self, t: X64V3Token) {}
            ),
            "requires `_self = Type`",
        ),
        (
            "arcane",
            quote!(),
            quote!(
                fn f(x: u8) {}
            ),
            "requires a token parameter",
        ),
        (
            "rite",
            quote!(),
            quote!(
                fn f(x: u8) {}
            ),
            "requires a token parameter or a tier name",
        ),
        (
            "arcane",
            quote!(),
            quote!(
                fn f(t: impl SimdToken) {}
            ),
            "doesn't specify any CPU features",
        ),
        (
            "rite",
            quote!(),
            quote!(
                fn f<T: IntoConcreteToken>(t: T) {}
            ),
            "doesn't specify any CPU features",
        ),
        (
            "autoversion",
            quote!(),
            quote!(
                fn f(t: X64V3Token) {}
            ),
            "can't take a concrete token",
        ),
        (
            "magetypes",
            quote!(define("NotAVector")),
            quote!(
                fn f(t: Token) {}
            ),
            "expected identifier",
        ),
    ] {
        let text = match expand(name, args, input) {
            Ok(t) => t.to_string(),
            Err(e) => e.to_string(),
        };
        assert!(
            text.contains(expected),
            "{name}: expected {expected:?}, got {text}"
        );
    }
    for (input, expected) in [
        (
            quote!(f(x) without thing),
            "expected `token` after `without`",
        ),
        (quote!(f(x) without token, [v3]), "takes no tier list"),
        (quote!(f(x) nonsense token), "expected `with <token>`"),
    ] {
        let Err(error) = syn::parse2::<IncantInput>(input) else {
            panic!("accepted invalid input")
        };
        assert!(error.to_string().contains(expected));
    }
    let rejected = incant_impl(syn::parse2(quote!(f(x) without token)).unwrap()).to_string();
    assert!(rejected.contains("only valid inside a tier-macro body"));
}

#[test]
fn dispatch_entry_passthrough_and_cfg_outputs() {
    for input in [
        quote!(module::f::<T, 4>(Token, x), [v3, neon, wasm128, scalar]),
        quote!(f(x, Token), [v4(cfg(custom)), v3, default]),
        quote!(f(x) with token, [v3, neon, scalar]),
        quote!(f(Token, x) with token, [default]),
        quote!(f(x)),
        quote!(f(x), [v3]),
        quote!(f(x), [-scalar, v3]),
        quote!(f(x), [+default]),
    ] {
        let out = incant_impl(syn::parse2(input).unwrap());
        assert!(!out.to_string().contains("compile_error"), "{out}");
        syn::parse2::<syn::Expr>(out).unwrap();
    }
}

#[test]
fn token_transform_preserves_literals_delimiters_and_punctuation() {
    let input = quote!(Token::new([Token], "Token", r#"Token"#, 'T', -1.0); OtherToken; r#Token);
    let out = replace_ident_in_tokens(input, "Token", &quote!(archmage::X64V3Token));
    assert_eq!(out.to_string(), quote!(archmage::X64V3Token::new([archmage::X64V3Token], "Token", r#"Token"#, 'T', -1.0); OtherToken; r#Token).to_string());
    let mut input = Tokens::new();
    input.extend([TokenTree::Group(Group::new(Delimiter::None, quote!(Token)))]);
    let out = replace_ident_in_tokens(input, "Token", &quote!(Replacement));
    let TokenTree::Group(g) = out.into_iter().next().unwrap() else {
        panic!()
    };
    assert_eq!(g.delimiter(), Delimiter::None);
    assert_eq!(g.stream().to_string(), "Replacement");
    let path = replace_ident_in_tokens(quote!(Other::method), "Token", &quote!(Replacement));
    let punctuation: Vec<_> = path
        .into_iter()
        .filter_map(|t| {
            if let TokenTree::Punct(p) = t {
                Some(p.spacing())
            } else {
                None
            }
        })
        .collect();
    assert_eq!(punctuation, [Spacing::Joint, Spacing::Alone]);
}

// Allocation measurements are isolated to the current test thread. Nothing in
// this allocator is compiled into the distributed proc-macro library.
thread_local! {
    static ALLOCS: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
}
struct CountAlloc;
#[global_allocator]
static ALLOCATOR: CountAlloc = CountAlloc;
// SAFETY: allocation and deallocation are forwarded unchanged to System.
unsafe impl std::alloc::GlobalAlloc for CountAlloc {
    unsafe fn alloc(&self, layout: std::alloc::Layout) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| {
            if let Some((n, bytes)) = c.get() {
                c.set(Some((n + 1, bytes + layout.size())));
            }
        });
        unsafe { std::alloc::System.alloc(layout) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: std::alloc::Layout) {
        unsafe { std::alloc::System.dealloc(ptr, layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: std::alloc::Layout, size: usize) -> *mut u8 {
        let _ = ALLOCS.try_with(|c| {
            if let Some((n, bytes)) = c.get() {
                c.set(Some((n + 1, bytes + size)));
            }
        });
        unsafe { std::alloc::System.realloc(ptr, layout, size) }
    }
}

/// Run with `cargo test -p archmage-macros --lib profile_allocations -- --ignored --nocapture`.
/// Counts calls routed through this test allocator, not input lexing. Dynamically
/// linked libstd can bypass it; use heaptrack for complete allocation counts. Uses
/// proc_macro2's standalone backend; confirm wall-time wins in actual consumers.
#[test]
#[ignore = "measurement, not a correctness test"]
fn profile_allocations() {
    let simple = quote!(
        fn kernel(token: X64V3Token, data: &mut [f32], factor: f32) {
            for chunk in data.as_chunks_mut::<8>().0 {
                let a = f32x8::load_t(token, chunk);
                (a * f32x8::splat_t(token, factor)).store(chunk);
            }
        }
    );
    let dispatch = quote!(
        fn kernel(token: X64V3Token, data: &mut [f32]) {
            incant!(helper(data), [v4, v3, neon, scalar]);
        }
    );
    for (name, args, input) in [
        ("arcane", quote!(), simple.clone()),
        ("arcane-dispatch", quote!(), dispatch),
        ("rite", quote!(), simple.clone()),
        ("attune-raw", quote!(v3), simple.clone()),
        ("attune-wrap", quote!(wrap), simple),
        (
            "attune-direct",
            quote!(make(_*)),
            quote!(
                fn kernel(x: u32) -> u32 {
                    x + 1
                }
            ),
        ),
        (
            "attune-all",
            quote!(make(all)),
            quote!(
                fn kernel(x: u32) -> u32 {
                    x + 1
                }
            ),
        ),
        (
            "attune-compose",
            quote!(make(all)),
            quote!(
                fn kernel(x: u32) -> u32 {
                    archmage::attuned!(other(x), [_v3, _neon, _wasm128, _scalar])
                }
            ),
        ),
        (
            "magetypes",
            quote!(define(f32x8)),
            quote!(
                fn kernel(token: Token, data: &mut [f32; 8]) {
                    f32x8::load_t(token, data).sqrt().store(data);
                }
            ),
        ),
        (
            "autoversion",
            quote!(),
            quote!(
                fn kernel(data: &mut [f32]) {
                    for x in data {
                        *x *= 2.0;
                    }
                }
            ),
        ),
    ] {
        let macro_name = if name.starts_with("attune-") {
            "attune"
        } else if name == "arcane-dispatch" {
            "arcane"
        } else {
            name
        };
        let iterations = 1000;
        let start = std::time::Instant::now();
        ALLOCS.with(|c| c.set(Some((0, 0))));
        for _ in 0..iterations {
            std::hint::black_box(expand(macro_name, args.clone(), input.clone()).unwrap());
        }
        let (allocations, bytes) = ALLOCS.with(|c| c.take().unwrap());
        println!(
            "{name}: allocations={} bytes={} ns={}",
            allocations / iterations,
            bytes / iterations,
            start.elapsed().as_nanos() / iterations as u128
        );
    }
}

#[test]
fn default_tiers_are_sorted_unique_and_match_general_resolution() {
    let entries: Vec<ParsedTier> = DEFAULT_TIER_NAMES
        .iter()
        .map(|n| ParsedTier::parse_test_spec(n))
        .collect();
    for gates in [false, true] {
        let general = resolve_tiers(&entries, proc_macro2::Span::call_site(), gates).unwrap();
        let defaults = default_tiers(gates);
        assert_eq!(defaults.len(), general.len());
        assert!(defaults.windows(2).all(|t| t[0].priority >= t[1].priority));
        for (i, (a, b)) in defaults.iter().zip(&general).enumerate() {
            assert_eq!(
                (a.name, &a.feature_gate, a.allow_unexpected_cfg),
                (b.name, &b.feature_gate, b.allow_unexpected_cfg)
            );
            assert!(defaults[..i].iter().all(|t| t.name != a.name));
        }
        assert_eq!(defaults.last().unwrap().name, "scalar");
    }
    // Explicit equal-priority entries retain caller order, including duplicates.
    let entries = ["wasm128", "neon", "v3", "neon", "scalar"].map(ParsedTier::parse_test_spec);
    let resolved = resolve_tiers(&entries, proc_macro2::Span::call_site(), false).unwrap();
    assert_eq!(
        resolved.iter().map(|t| t.name).collect::<Vec<_>>(),
        ["v3", "wasm128", "neon", "neon", "scalar"]
    );
}

#[test]
fn presence_scan_is_conservative_across_all_group_kinds() {
    assert!(!tokens_contain_ident(
        &quote!("incant Token"; r#"dispatch_variant"#; SomeToken; incantation),
        &["incant", "dispatch_variant", "Token"]
    ));
    for delimiter in [
        Delimiter::None,
        Delimiter::Brace,
        Delimiter::Bracket,
        Delimiter::Parenthesis,
    ] {
        for name in ["incant", "dispatch_variant", "Token"] {
            let id = proc_macro2::Ident::new(name, proc_macro2::Span::call_site());
            let group = Group::new(delimiter, quote!(before #id after));
            let tokens: Tokens = std::iter::once(TokenTree::Group(group)).collect();
            assert!(tokens_contain_ident(&tokens, &[name]));
        }
    }
}

#[test]
fn light_parser_preserves_opaque_body_and_rejects_broken_signatures() {
    let input = quote!(#[allow(dead_code)] pub(crate) unsafe extern "C" fn kernel<'a, T: Copy, const N: usize>(token: X64V3Token, data: &'a [T; N]) -> &'a [T; N] where T: 'a {
        // Deliberately not a Rust expression: LightFn must not parse the body.
        opaque DSL => [Token :: { arbitrary : tokens }];
    });
    let parsed: LightFn = syn::parse2(input.clone()).unwrap();
    assert_eq!(parsed.to_token_stream().to_string(), input.to_string());
    for invalid in [
        quote!(fn f(token X64V3Token) {}),
        quote!(fn f<T(token: T) {}),
        quote!(
            fn f();
        ),
        quote!(fn f() {}, trailing),
    ] {
        assert!(syn::parse2::<LightFn>(invalid).is_err());
    }
}

#[test]
fn nested_dispatch_rewrites_have_exact_outputs() {
    let ctx = rewrite::CallerContext {
        tier_suffix: "v3",
        target_arch: Some("x86_64"),
        token_ident: quote::format_ident!("token"),
        has_token: true,
        derive_token: false,
    };
    for (input, expected) in [
        // Rewritten calls are re-emitted through the caller's macro path with
        // the already-expanded marker (common::wrap_expanded).
        (
            quote!(({ incant!(f(Token, x), [v3, scalar]) })),
            quote!(({ incant!(@__archmage_expanded f_v3(token, x)) })),
        ),
        (
            quote!([dispatch_variant!(f(x) without token)]),
            quote!([dispatch_variant!(@__archmage_expanded f_v3(x))]),
        ),
        (
            quote!(|| { incant!(f(x), [v2, scalar]) }),
            quote!(|| { incant!(@__archmage_expanded f_v2(token.v2(), x)) }),
        ),
        (
            quote!(incant!(f(Token, x), [neon, default])),
            quote!(incant!(@__archmage_expanded f_default(x))),
        ),
        (
            quote!(archmage::incant!(f(x) without token) * 2.0),
            quote!(archmage::incant!(@__archmage_expanded f_v3(x)) * 2.0),
        ),
        (
            quote!(incant!(@__archmage_expanded f_v3(x))),
            quote!(incant!(@__archmage_expanded f_v3(x))),
        ),
        (
            quote!(
                fn inner() {
                    incant!(f(x));
                }
            ),
            quote!(
                fn inner() {
                    incant!(f(x));
                }
            ),
        ),
        (quote!(incant!(invalid...)), quote!(incant!(invalid...))),
        (
            quote!(incant!(f(x) with held, [v3, scalar])),
            quote!(incant!(f(x) with held, [v3, scalar])),
        ),
    ] {
        assert_eq!(
            rewrite::rewrite_incant_in_body(input, &ctx).to_string(),
            expected.to_string()
        );
    }
    let ctx = rewrite::CallerContext {
        has_token: false,
        derive_token: true,
        ..ctx
    };
    let output =
        rewrite::rewrite_incant_in_body(quote!(incant!(f(Token, x), [neon, default])), &ctx);
    assert_eq!(
        output.to_string(),
        quote!(incant!(@__archmage_expanded f_default(x))).to_string()
    );
    let output = rewrite::rewrite_incant_in_body(quote!(incant!(f(x))), &ctx).to_string();
    assert!(output.contains("f_v3 (archmage :: X64V3Token :: from_context () , x)"));
}

#[test]
fn receivers_and_generic_modes_keep_feature_checks() {
    for (args, input) in [
        (
            quote!(),
            quote!(
                fn f(&mut self, token: X64V3Token) {
                    self.touch(token);
                }
            ),
        ),
        (
            quote!(inline_always),
            quote!(
                fn f(token: X64V3Token) {}
            ),
        ),
        (
            quote!(_self = Container),
            quote!(
                fn f(&self, token: Wasm128Token) {
                    _self.touch(token);
                }
            ),
        ),
        (
            quote!(nested),
            quote!(
                fn f<T: HasX64V2 + HasNeon>(token: T) {}
            ),
        ),
        (
            quote!(),
            quote!(
                fn f<T: HasX64V2 + HasNeon>(token: T) {}
            ),
        ),
    ] {
        let out = expand("arcane", args, input).unwrap();
        assert!(!out.to_string().contains("compile_error"));
        assert!(out.to_string().contains("target_feature"));
        syn::parse2::<syn::File>(out).unwrap();
    }
    let out = expand(
        "rite",
        quote!(v3, neon, import_magetypes),
        quote!(
            #[allow(dead_code)]
            fn f() {
                opaque!();
            }
        ),
    )
    .unwrap();
    assert!(out.to_string().contains("magetypes :: simd"));
    if !cfg!(feature = "avx512") {
        let out = expand(
            "rite",
            quote!(v4, v3, import_intrinsics),
            quote!(
                fn f() {}
            ),
        )
        .unwrap();
        assert!(out.to_string().contains("requires the `avx512` feature"));
    }
}

#[test]
fn tier_modifiers_and_explicit_fallback_gates_keep_their_meaning() {
    for (names, expected) in [
        (vec!["v3", "neon", "-neon", "scalar"], vec!["v3", "scalar"]),
        (
            vec!["v3", "_neon(custom)", "-_neon", "scalar"],
            vec!["v3", "scalar"],
        ),
        (
            vec!["+arm_v2", "-wasm128", "-neon", "+default"],
            vec!["v4", "arm_v2", "v3", "default"],
        ),
    ] {
        let entries: Vec<ParsedTier> = names.into_iter().map(ParsedTier::parse_test_spec).collect();
        let tiers = resolve_tiers(&entries, proc_macro2::Span::call_site(), true).unwrap();
        assert_eq!(tiers.iter().map(|t| t.name).collect::<Vec<_>>(), expected);
    }
    for name in ["magetypes", "autoversion"] {
        let output = expand(
            name,
            quote!(v4, scalar(cfg(custom))),
            quote!(
                fn kernel() {}
            ),
        )
        .unwrap();
        let text = output.to_string();
        assert!(text.contains("feature = \"custom\""));
        assert!(text.contains("kernel_scalar"));
    }
    // Passthrough must preserve explicit gates as well as the implicit V4 gate.
    for input in [
        quote!(f(Token, x) with token, [v4, v3(custom), scalar]),
        quote!(f(x) with token, [v3, -scalar]),
    ] {
        let output = incant_impl(syn::parse2(input).unwrap());
        syn::parse2::<syn::Expr>(output).unwrap();
    }
    for input in [quote!(f(x), [unknown]), quote!(f(x), [v3(nope(custom))])] {
        let output = match syn::parse2::<IncantInput>(input) {
            Ok(i) => incant_impl(i).to_string(),
            Err(e) => e.to_string(),
        };
        assert!(output.contains("unknown tier") || output.contains("expected `cfg`"));
    }
    let output = expand(
        "autoversion",
        quote!(unknown),
        quote!(
            fn f() {}
        ),
    )
    .unwrap();
    assert!(output.to_string().contains("unknown tier"));
}

#[test]
fn lint_attributes_and_destructured_dispatch_inputs_are_preserved() {
    let output = expand(
        "arcane",
        quote!(),
        quote!(
            #[expect(unused_variables)]
            #[deny(unused_must_use)]
            #[warn(dead_code)]
            #[forbid(unused_unsafe)]
            fn f(token: X64V3Token) {}
        ),
    )
    .unwrap()
    .to_string();
    for lint in ["deny", "warn", "forbid"] {
        assert_eq!(output.matches(&format!("# [{lint}")).count(), 2, "{output}");
    }
    // `#[expect]` is fulfilled by the body, so only the sibling keeps it; the
    // wrapper, which uses every parameter, gets `#[allow]` of the same lints.
    assert_eq!(
        output.matches("# [expect (unused_variables)]").count(),
        1,
        "{output}"
    );
    assert_eq!(
        output.matches("# [allow (unused_variables)]").count(),
        1,
        "{output}"
    );
    let output = expand(
        "autoversion",
        quote!(scalar),
        quote!(
            fn f(&self, _: u8, (x, y): (u8, u8)) {
                opaque!(x, y);
            }
        ),
    )
    .unwrap();
    // The dispatcher names both non-identifier patterns and forwards them;
    // before 2026-10-07 the tuple kept its pattern and was dropped from the
    // call (E0061 in the user's crate).
    let text = output.to_string();
    assert!(
        text.contains(
            "self . f_scalar (archmage :: ScalarToken , __archmage_arg_0 , __archmage_arg_1)"
        ),
        "{text}"
    );
    syn::parse2::<syn::File>(output).unwrap();
}

#[test]
fn registered_features_are_unique_and_have_precomputed_csv() {
    for name in generated::ALL_CONCRETE_TOKENS
        .iter()
        .copied()
        .chain(["ScalarToken"])
    {
        let features = generated::token_to_features(name).unwrap();
        assert_eq!(
            generated::token_to_features_csv(name).unwrap(),
            features.join(",")
        );
        assert!(matches!(
            crate::token_discovery::features_csv(Some(name), features),
            std::borrow::Cow::Borrowed(_)
        ));
    }
    assert!(generated::token_to_features_csv("UnknownToken").is_none());
    // Borrowing a registry list preserves the old deduplication behavior only
    // if lists are unique. Check every token and trait, including aliases.
    for features in generated::ALL_CONCRETE_TOKENS
        .iter()
        .map(|name| generated::token_to_features(name).unwrap())
        .chain(
            generated::ALL_TRAIT_NAMES
                .iter()
                .map(|name| generated::trait_to_features(name).unwrap()),
        )
    {
        for (i, feature) in features.iter().enumerate() {
            assert!(!features[..i].contains(feature), "duplicate {feature}");
        }
    }
}

#[test]
fn combined_trait_features_preserve_first_seen_order() {
    use crate::token_discovery::traits_to_features;
    use proc_macro2::Span;
    use std::borrow::Cow;

    let id = |name: &str| syn::Ident::new(name, Span::call_site());
    let v2 = id("HasX64V2");
    let single = traits_to_features(&[&v2]).unwrap();
    assert!(matches!(single, Cow::Borrowed(_)));
    let redundant = traits_to_features(&[&v2, &v2]).unwrap();
    assert!(matches!(redundant, Cow::Borrowed(_)));
    assert_eq!(single, redundant);

    for names in [
        ["HasX64V2", "HasNeon"],
        ["HasNeon", "HasX64V2"],
        ["HasX64V2", "HasX64V4"],
        ["HasX64V4", "HasX64V2"],
    ] {
        let mut expected = Vec::new();
        for name in names {
            for feature in generated::trait_to_features(name).unwrap() {
                if !expected.contains(feature) {
                    expected.push(*feature);
                }
            }
        }
        let idents = names.map(id);
        let ident_refs: Vec<&syn::Ident> = idents.iter().collect();
        let actual = traits_to_features(&ident_refs).unwrap();
        assert_eq!(actual.as_ref(), expected);
        assert_eq!(
            crate::token_discovery::features_csv(None, &actual),
            expected.join(",")
        );
    }
    let unknown = id("UnknownTrait");
    assert!(traits_to_features(&[&unknown]).is_none());
    let unusual = ["future_feature", "avx2", "future_feature"];
    let csv = crate::token_discovery::features_csv(None, &unusual);
    assert!(matches!(csv, Cow::Owned(_)));
    assert_eq!(csv, unusual.join(","));
}

/// An `unsafe fn` keeps `unsafe` on the half that holds the body: the sibling
/// (or nested inner fn) is callable without `unsafe` from a matching feature
/// context, so a safe one would discard the user's preconditions.
#[test]
fn unsafe_fn_keeps_unsafe_on_both_halves() {
    for (args, inner) in [
        (quote!(), "unsafe fn __arcane_f"),
        (quote!(nested), "unsafe fn __simd_inner_f"),
    ] {
        let output = expand(
            "arcane",
            args,
            quote!(
                unsafe fn f(token: X64V3Token, ptr: *const f32) -> f32 {
                    unsafe { *ptr }
                }
            ),
        )
        .unwrap()
        .to_string()
        .replace("# [", "#[");
        assert!(output.contains(inner), "{output}");
        assert!(output.contains("unsafe fn f"), "{output}");
    }
    // A safe input stays safe on both halves (`#![forbid(unsafe_code)]`).
    let output = expand(
        "arcane",
        quote!(),
        quote!(
            fn f(token: X64V3Token) {}
        ),
    )
    .unwrap()
    .to_string();
    assert!(!output.contains("unsafe fn"), "{output}");
}

/// `#[track_caller]` goes on every function between a panic in the body and
/// the caller it names: the wrapper and the sibling, the dispatcher and each
/// variant.
#[test]
fn track_caller_follows_the_body() {
    let sibling = expand(
        "arcane",
        quote!(),
        quote!(
            #[track_caller]
            fn f(token: X64V3Token) {}
        ),
    )
    .unwrap()
    .to_string();
    assert_eq!(sibling.matches("track_caller").count(), 2, "{sibling}");
    let nested = expand(
        "arcane",
        quote!(nested),
        quote!(
            #[track_caller]
            fn f(token: X64V3Token) {}
        ),
    )
    .unwrap()
    .to_string();
    assert_eq!(nested.matches("track_caller").count(), 2, "{nested}");
    let autoversion = expand(
        "autoversion",
        quote!(v3, scalar),
        quote!(
            #[track_caller]
            fn f(x: f32) -> f32 {
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    // The shared emitter lowers all four functions in this expansion.
    assert_eq!(
        autoversion.matches("track_caller").count(),
        4,
        "{autoversion}"
    );
    let file: syn::File = syn::parse_str(&autoversion).unwrap();
    let names: Vec<_> = file
        .items
        .iter()
        .filter_map(|item| {
            let syn::Item::Fn(function) = item else {
                return None;
            };
            assert!(
                function
                    .attrs
                    .iter()
                    .any(|a| a.path().is_ident("track_caller"))
            );
            Some(function.sig.ident.to_string())
        })
        .collect();
    assert_eq!(names, ["f", "__arcane_f_v3", "f_v3", "f_scalar"]);
}

/// A nested inner fn inherits the wrapper's lint levels, so the wrapper keeps
/// `#[expect]` and the inner fn carries no lint levels of its own; a second
/// `#[expect]` there would leave the wrapper's unfulfilled.
#[test]
fn nested_inner_fn_has_no_lint_levels_of_its_own() {
    let output = expand(
        "arcane",
        quote!(nested),
        quote!(
            #[expect(unused_variables)]
            #[allow(clippy::too_many_arguments)]
            fn f(token: X64V3Token, unused: f32) {}
        ),
    )
    .unwrap()
    .to_string();
    assert_eq!(
        output.matches("# [expect (unused_variables)]").count(),
        1,
        "{output}"
    );
    assert_eq!(output.matches("too_many_arguments").count(), 1, "{output}");
    // The wrapper adds no lint levels of its own: forwarded parameters carry
    // reserved names (no `used_underscore_binding`), and clippy does not
    // report `inline_always` on the macro-spanned wrapper. The only allow is
    // the author's, and the inner fn (the author's body) has none of its own.
    assert_eq!(output.matches("# [allow").count(), 1, "{output}");
    assert!(!output.contains("inline_always"), "{output}");
    assert!(!output.contains("used_underscore_binding"), "{output}");
    let inner = &output[output.find("{ #").expect("nested inner fn")..];
    let inner = &inner[..inner.find("fn __simd_inner_f").expect("inner fn")];
    assert!(
        !inner.contains("allow") && !inner.contains("expect"),
        "{output}"
    );
}

/// Forwarding layers take reserved names for the author's `_name`
/// parameters (clippy exempts `__`-prefixed names), so they need no
/// `used_underscore_binding` allow; the feature bodies keep the author's
/// names.
#[test]
fn forwarding_layers_rename_underscore_params() {
    let arcane = expand(
        "arcane",
        quote!(),
        quote!(
            fn f(_t: X64V3Token, _scale: f32, x: f32) -> f32 {
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        arcane.contains("fn __arcane_f (_t : X64V3Token , _scale : f32 , x : f32)"),
        "{arcane}"
    );
    assert!(
        arcane.contains("fn f (__archmage_t : X64V3Token , __archmage_scale : f32 , x : f32)"),
        "{arcane}"
    );
    assert!(
        arcane.contains("__arcane_f (__archmage_t , __archmage_scale , x)"),
        "{arcane}"
    );

    let attune = expand(
        "attune",
        quote!(_v3, _scalar, dispatch),
        quote!(
            pub fn g(_bias: u32, x: u32) -> u32 {
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        attune.contains("pub fn g_v3 (_bias : u32 , x : u32)"),
        "{attune}"
    );
    assert!(
        attune.contains("pub fn g (__archmage_bias : u32 , x : u32)"),
        "{attune}"
    );
    for output in [&arcane, &attune] {
        assert!(!output.contains("used_underscore_binding"), "{output}");
    }
}

/// Issue #154: coverage tools drop a function whose body braces carry the
/// macro call-site span. Every expansion that places author code in a
/// function body must reuse the author's brace span.
#[test]
fn author_body_braces_keep_their_source_span() {
    fn marker_groups(tokens: Tokens, found: &mut Vec<Group>) {
        for tree in tokens {
            if let TokenTree::Group(group) = tree {
                let direct = group
                    .stream()
                    .into_iter()
                    .any(|t| matches!(&t, TokenTree::Ident(i) if i == "__coverage_marker"));
                if direct && group.delimiter() == Delimiter::Brace {
                    found.push(group.clone());
                }
                marker_groups(group.stream(), found);
            }
        }
    }
    fn body_brace(item: &Tokens) -> proc_macro2::LineColumn {
        let mut found = Vec::new();
        marker_groups(item.clone(), &mut found);
        assert_eq!(found.len(), 1, "fixture must have one marked body");
        found[0].span().start()
    }
    let cases: &[(&str, &str, &str)] = &[
        (
            "arcane",
            "",
            "fn f(_t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "arcane",
            "",
            "fn f(_t: NeonToken, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "arcane",
            "",
            "fn f(_t: Wasm128Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "arcane",
            "",
            "fn f(_t: ScalarToken, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "arcane",
            "nested",
            "fn f(_t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "arcane",
            "_self = S",
            "fn f(&self, _t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "arcane",
            "in_trait, _self = S",
            "fn f(&self, _t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "rite",
            "",
            "fn f(_t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        ("rite", "v3", "fn f(v: &mut [u8]) { __coverage_marker(v); }"),
        (
            "rite",
            "scalar",
            "fn f(v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "rite",
            "v3, neon, wasm128, scalar",
            "fn f(v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "autoversion",
            "v3, neon, scalar",
            "fn f(v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "magetypes",
            "define(f32x8), v3, neon, scalar",
            "fn f(token: Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "attune",
            "_v3, _neon, _scalar, dispatch",
            "fn f(v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "attune",
            "_*_t",
            "fn f(token: Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "attune",
            "v3",
            "fn f(v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "attune",
            "wrap",
            "fn f(_t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
        (
            "attune",
            "",
            "fn f_v3_t(_t: X64V3Token, v: &mut [u8]) { __coverage_marker(v); }",
        ),
    ];
    for &(name, args, source) in cases {
        // Leading lines keep the author's brace away from line 1, column 0.
        let item: Tokens = format!("\n\n    {source}").parse().unwrap();
        let expected = body_brace(&item);
        let args: Tokens = args.parse().unwrap();
        let output = expand(name, args.clone(), item).unwrap();
        let mut found = Vec::new();
        marker_groups(output.clone(), &mut found);
        assert!(
            !found.is_empty(),
            "#[{name}({args})] lost the body\n{output}"
        );
        for group in found {
            let start = group.span().start();
            assert_eq!(
                (start.line, start.column),
                (expected.line, expected.column),
                "#[{name}({args})] rebuilt the author's body braces\n{output}"
            );
        }
    }
}

#[test]
fn x86_variants_and_dispatch_arms_require_baseline_sse2() {
    let token_body = quote!(
        fn kernel(_token: X64V3Token, x: f32) -> f32 {
            x
        }
    );
    let default_body = quote!(
        fn kernel(x: f32) -> f32 {
            x
        }
    );
    let generic_body = quote!(
        fn kernel(_token: Token, x: f32) -> f32 {
            x
        }
    );
    let expansions = [
        ("arcane", expand("arcane", quote!(), token_body).unwrap()),
        (
            "rite",
            expand("rite", quote!(v3), default_body.clone()).unwrap(),
        ),
        (
            "attune",
            expand(
                "attune",
                quote!(make(_v3_t, _scalar_t)),
                default_body.clone(),
            )
            .unwrap(),
        ),
        (
            "magetypes",
            expand("magetypes", quote!(v3, scalar), generic_body).unwrap(),
        ),
        (
            "autoversion",
            expand("autoversion", quote!(v3), default_body).unwrap(),
        ),
        (
            "incant",
            incant_impl(syn::parse_quote!(kernel(x), [v3, scalar])),
        ),
        (
            "attuned",
            syn::parse_quote!(kernel(x), [_v4_t(cfg(avx512)), _v3_t, _scalar_t]),
        ),
    ];
    for (name, tokens) in expansions {
        let tokens = if name == "attuned" {
            let call: crate::attune::call::Call = syn::parse2(tokens).unwrap();
            call.expand(None, false)
        } else {
            tokens
        };
        let output = tokens.to_string();
        let x86 = quote!(target_arch = "x86_64").to_string();
        let guard = quote!(all(target_arch = "x86_64", target_feature = "sse2")).to_string();
        let guarded = guard.strip_suffix(')').unwrap();
        let x86_count = output.matches(&x86).count();
        assert!(
            x86_count > 0,
            "{name} did not emit an x86 variant or arm\n{output}"
        );
        assert_eq!(
            output.matches(guarded).count(),
            x86_count,
            "{name}\n{output}"
        );
    }
}

#[test]
fn x86_cfg_stripping_keeps_independent_user_gates() {
    let legacy_arch: syn::Attribute = syn::parse_quote!(#[cfg(target_arch = "x86_64")]);
    let same_feature: syn::Attribute =
        syn::parse_quote!(#[cfg(all(target_arch = "x86_64", feature = "avx512"))]);
    let other_feature: syn::Attribute =
        syn::parse_quote!(#[cfg(all(target_arch = "x86_64", feature = "other"))]);
    let mut attrs = vec![legacy_arch, same_feature, other_feature.clone()];

    let _ = drop_attrs_equal_to(&mut attrs, Some("x86_64"), Some("avx512"));

    assert_eq!(attrs.len(), 1);
    assert_eq!(
        attrs[0].to_token_stream().to_string(),
        other_feature.to_token_stream().to_string()
    );
}

#[test]
fn aarch64_dispatch_arms_require_little_endian_while_definitions_stay_portable() {
    let token_body = quote!(
        fn kernel(_token: NeonToken, x: f32) -> f32 {
            x
        }
    );
    let default_body = quote!(
        fn kernel(x: f32) -> f32 {
            x
        }
    );
    let generic_body = quote!(
        fn kernel(_token: Token, x: f32) -> f32 {
            x
        }
    );

    let le_guard = quote!(all(target_arch = "aarch64", target_endian = "little")).to_string();
    let le_prefix = le_guard.strip_suffix(')').unwrap();
    let plain_arm = quote!(target_arch = "aarch64").to_string();

    // Dispatch macros must require little-endian on every aarch64 dispatch arm.
    let dispatch_cases = [
        (
            "incant",
            incant_impl(syn::parse_quote!(
                kernel(x),
                [arm_v3, arm_v2, neon_aes, neon_sha3, neon_crc, neon, scalar]
            )),
        ),
        ("attuned", {
            let call: crate::attune::call::Call =
                syn::parse_quote!(kernel(x), [_arm_v2_t, _neon_t, _scalar_t]);
            call.expand(None, false)
        }),
        ("reattune", {
            let call: crate::attune::call::Call =
                syn::parse_quote!(kernel(x), [_arm_v3_t, _neon_t, _scalar_t]);
            call.expand(None, true)
        }),
        (
            "autoversion",
            expand("autoversion", quote!(neon), default_body.clone()).unwrap(),
        ),
        (
            "attune(dispatch)",
            expand("attune", quote!(dispatch), default_body.clone()).unwrap(),
        ),
    ];
    for (name, tokens) in dispatch_cases {
        let output = tokens.to_string();
        assert!(
            output.contains(le_prefix),
            "{name} dispatch arm did not require target_endian = \"little\"\n{output}"
        );
    }

    // Definition macros keep plain `target_arch = "aarch64"` so existing
    // `#[cfg(target_arch = "aarch64")]` downstream callers continue to compile
    // on `aarch64_be` while `summon()` returns `None` at runtime.
    let def_cases = [
        ("arcane", expand("arcane", quote!(), token_body).unwrap()),
        (
            "rite",
            expand("rite", quote!(neon), default_body.clone()).unwrap(),
        ),
        (
            "magetypes",
            expand("magetypes", quote!(neon, scalar), generic_body).unwrap(),
        ),
        (
            "attune(make)",
            expand("attune", quote!(make(_neon_t, _scalar_t)), default_body).unwrap(),
        ),
    ];
    for (name, tokens) in def_cases {
        let output = tokens.to_string();
        assert!(
            output.contains(&plain_arm),
            "{name} did not emit an aarch64 definition guard\n{output}"
        );
        assert!(
            !output.contains(le_prefix),
            "{name} definition guard unexpectedly excluded aarch64_be\n{output}"
        );
    }
}

#[test]
fn aarch64_nested_dispatch_and_attune_dead_code_are_be_safe() {
    let le_only = quote!(target_endian = "little").to_string();
    let be_allow_dead = quote!(cfg_attr(target_endian = "big", allow(dead_code))).to_string();

    // Private #[attune(make(...))] NEON variants allow dead_code on BE only.
    for make_args in [
        quote!(make(_neon_t, _scalar_t)),
        quote!(make(_neon, _scalar)),
    ] {
        let out = expand(
            "attune",
            make_args,
            quote!(
                fn kernel(x: f32) -> f32 {
                    x
                }
            ),
        )
        .unwrap()
        .to_string();
        assert!(
            out.contains(&be_allow_dead),
            "attune(make) missing BE-only dead_code allow:\n{out}"
        );
    }

    // Hidden dispatch-only NEON variants in #[autoversion] and #[attune(dispatch)]
    // are gated on `all(target_arch = "aarch64", target_endian = "little")` so
    // aarch64_be omits unreachable NEON bodies completely (preventing both E0425
    // on LE-only callees and E0308 on token-typed vectors like f32x8<Token>).
    let le_arm = quote!(all(target_arch = "aarch64", target_endian = "little")).to_string();
    let wasm_simd = quote!(all(target_arch = "wasm32", target_feature = "simd128")).to_string();
    let wasm_cfg_tf = quote!(cfg_attr(
        target_feature = "simd128",
        target_feature(enable = "simd128")
    ))
    .to_string();

    let nested_autoversion = expand(
        "autoversion",
        quote!(neon, wasm128),
        quote!(
            fn outer(x: f32) -> f32 {
                incant!(leaf(x), [neon, wasm128, scalar])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        nested_autoversion.matches(&le_arm).count() >= 3,
        "autoversion NEON sibling/wrapper + dispatch arm must require target_endian = little:\n{nested_autoversion}"
    );
    assert!(
        nested_autoversion.contains(&wasm_simd),
        "autoversion WASM128 dispatch arm must require target_feature = simd128:\n{nested_autoversion}"
    );
    assert!(
        nested_autoversion.contains(&wasm_cfg_tf),
        "autoversion WASM128 sibling must guard #[target_feature] with cfg_attr:\n{nested_autoversion}"
    );

    let nested_attune = expand(
        "attune",
        quote!(dispatch),
        quote!(
            fn outer(x: f32) -> f32 {
                attuned!(leaf(x), [_neon, _wasm128, _scalar])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        nested_attune.matches(&le_arm).count() >= 3,
        "attune(dispatch) hidden NEON body/wrapper + dispatch arm must require target_endian = little:\n{nested_attune}"
    );
    assert!(
        nested_attune.matches(&wasm_simd).count() >= 3,
        "attune(dispatch) hidden WASM128 body/wrapper + dispatch arm must require target_feature = simd128:\n{nested_attune}"
    );

    // Explicitly exposed NEON bodies preserve type-consistent direct NEON
    // calls (never switching covered calls to scalar on BE, which would break
    // token-typed vector arguments like f32x8<Token>).
    let exposed_neon = expand(
        "attune",
        quote!(_ * _t),
        quote!(
            fn outer(token: Token, x: f32) -> f32 {
                let _ = token;
                attuned!(leaf(x), [_neon, _scalar])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        exposed_neon.contains("leaf_neon") && !exposed_neon.contains(&le_only),
        "exposed NEON family must keep direct NEON call without BE scalar substitution:\n{exposed_neon}"
    );

    // Without a scalar fallback, nested NEON-only calls keep direct expansion
    // (no compile_error! on aarch64_be).
    let no_fallback_attune = expand(
        "attune",
        quote!(make(_neon)),
        quote!(
            fn outer(x: f32) -> f32 {
                attuned!(leaf(x), [_neon])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        !no_fallback_attune.contains("compile_error") && no_fallback_attune.contains("leaf_neon"),
        "fallback-free attuned! unexpectedly errored:\n{no_fallback_attune}"
    );
}
