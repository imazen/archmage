use proc_macro2::TokenStream;
use quote::{ToTokens, quote};

fn expand(args: TokenStream, item: TokenStream) -> Vec<syn::ItemFn> {
    syn::parse2::<syn::File>(super::expand(args, item).unwrap())
        .unwrap()
        .items
        .into_iter()
        .map(|item| {
            let syn::Item::Fn(function) = item else {
                panic!("expected function")
            };
            function
        })
        .collect()
}

#[test]
fn proof_suffix_adds_a_real_proof_parameter_and_keeps_boundary_policy() {
    let functions = expand(
        quote!(),
        quote!(
            pub fn work_v3_t<T: Copy>(value: T) -> T {
                value
            }
        ),
    );
    let wrapper = functions
        .iter()
        .find(|f| f.sig.ident == "work_v3_t")
        .unwrap();
    assert_eq!(wrapper.sig.inputs.len(), 2);
    assert!(
        wrapper.sig.inputs[0]
            .to_token_stream()
            .to_string()
            .contains("X64V3Token")
    );
    assert!(
        wrapper
            .attrs
            .iter()
            .any(|a| a.to_token_stream().to_string() == "# [inline (always)]")
    );
    assert!(
        !wrapper
            .attrs
            .iter()
            .any(|a| a.path().is_ident("target_feature"))
    );
    let body = functions
        .iter()
        .find(|f| f.sig.ident != "work_v3_t")
        .unwrap();
    assert!(matches!(body.vis, syn::Visibility::Inherited));
    assert!(
        body.attrs
            .iter()
            .any(|a| a.path().is_ident("target_feature"))
    );
    assert!(body.attrs.iter().any(|a| a.path().is_ident("inline")));
}

#[test]
fn proof_suffix_preserves_written_position_and_specializes_placeholder() {
    for ty in [quote!(X64V3Token), quote!(Token)] {
        let functions = expand(
            quote!(),
            quote!(fn work_v3_t(x: u32, proof: #ty) { let _ = (x, proof); }),
        );
        let wrapper = functions
            .iter()
            .find(|f| f.sig.ident == "work_v3_t")
            .unwrap();
        assert_eq!(wrapper.sig.inputs.len(), 2);
        assert!(
            wrapper.sig.inputs[1]
                .to_token_stream()
                .to_string()
                .starts_with("proof :")
        );
        assert!(
            wrapper.sig.inputs[1]
                .to_token_stream()
                .to_string()
                .contains("X64V3Token")
        );
    }
    let error = super::expand(
        quote!(),
        quote!(
            fn work_v3_t(proof: X64V2Token) {}
        ),
    )
    .unwrap_err();
    assert!(error.to_string().contains("does not match"));
    assert_eq!(
        super::infer_suffix(&syn::parse_quote!(work_v3_gfni_crypto_t))
            .unwrap()
            .0
            .name,
        "v3_gfni_crypto"
    );
    assert_eq!(
        super::infer_suffix(&syn::parse_quote!(v3_t))
            .unwrap()
            .0
            .name,
        "v3"
    );
}

#[test]
fn dispatcher_alias_and_modifiers_preserve_private_implementations() {
    let item = quote!(
        pub fn work(x: u32) -> u32 {
            x
        }
    );
    assert_eq!(
        super::expand(quote!(make(_)), item.clone())
            .unwrap()
            .to_string(),
        super::expand(quote!(make(dispatch)), item.clone())
            .unwrap()
            .to_string(),
    );
    for args in [
        quote!(make(dispatch, +v4(avx512), -neon)),
        quote!(make(+v4(avx512), -neon, _)),
    ] {
        let functions = expand(args, item.clone());
        let public: Vec<_> = functions
            .iter()
            .filter(|f| matches!(f.vis, syn::Visibility::Public(_)))
            .collect();
        assert_eq!(public.len(), 1);
        assert_eq!(public[0].sig.ident, "work");
        for tier in ["v3", "v4", "wasm128", "scalar"] {
            let name = format!("__attune_work_{tier}");
            assert!(functions.iter().any(|f| f.sig.ident == name), "{tier}");
        }
        assert!(
            !functions
                .iter()
                .any(|f| f.sig.ident.to_string().contains("neon"))
        );
        let v4 = functions
            .iter()
            .find(|f| f.sig.ident == "__attune_work_v4")
            .unwrap();
        assert!(
            v4.attrs
                .iter()
                .any(|a| a.to_token_stream().to_string().contains("avx512"))
        );
    }
    let functions = expand(quote!(make(dispatch, -v3, -v4)), item);
    assert!(
        !functions
            .iter()
            .any(|f| f.sig.ident.to_string().contains("_v3"))
    );
}

#[test]
fn dispatcher_rejects_duplicates_and_missing_portable_fallback() {
    for args in [
        quote!(make(_, dispatch)),
        quote!(make(dispatch, all)),
        quote!(make(dispatch, -scalar)),
        quote!(make(dispatch, _scalar(optional))),
    ] {
        assert!(
            super::expand(
                args,
                quote!(
                    fn work() {}
                )
            )
            .is_err()
        );
    }
}

#[test]
fn inherited_proof_never_probes_and_keeps_covered_calls_direct() {
    let text = super::expand(
        quote!(scalar),
        quote!(
            fn caller<T: IntoConcreteToken>(proof: T) -> u32 {
                attuned!(work(), [_v3, _scalar])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(text.contains("IntoConcreteToken :: as_x64v3"), "{text}");
    assert!(text.contains("let __attune_parent_proof = proof"), "{text}");
    assert!(!text.contains("summon"), "{text}");
    assert!(text.contains("work_v3_t"), "{text}");
    assert!(text.contains("work_scalar ()"), "{text}");

    let text = super::expand(
        quote!(v3),
        quote!(
            fn caller(proof: X64V3Token) -> u32 {
                attuned!(work(), [_v3])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(text.contains("work_v3 ()"), "{text}");
    assert!(!text.contains("work_v3_t"), "{text}");
    assert!(!text.contains("__attune_parent_proof"), "{text}");
    assert!(!text.contains("summon"), "{text}");
}

#[test]
fn concrete_parent_proves_a_registry_ancestor_without_runtime_selection() {
    let text = super::expand(
        quote!(scalar),
        quote!(
            fn caller(proof: X64V3Token) -> u32 {
                attuned!(work(), [_v2])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(text.contains("__attune_parent_proof . v2 ()"), "{text}");
    assert!(text.contains("work_v2_t"), "{text}");
    assert!(!text.contains("summon"), "{text}");
    assert!(!text.contains("IntoConcreteToken"), "{text}");
}

#[test]
fn ambiguous_parent_requires_explicit_choice_only_when_needed() {
    let item = quote!(
        fn caller(a: X64V2Token, b: X64V3Token) -> u32 {
            attuned!(work(), [_v3, _scalar])
        }
    );
    let text = super::expand(quote!(scalar), item.clone())
        .unwrap()
        .to_string();
    assert!(text.contains("multiple parent proof parameters"), "{text}");
    let covered = super::expand(quote!(v3), item).unwrap().to_string();
    assert!(!covered.contains("compile_error"), "{covered}");
    let explicit = super::expand(
        quote!(scalar),
        quote!(
            fn caller(a: X64V2Token, b: X64V3Token) -> u32 {
                attuned!(work(), [_v3, _scalar], using(b))
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(!explicit.contains("compile_error"), "{explicit}");
    assert!(!explicit.contains("__attune_parent_proof"), "{explicit}");
}

#[test]
fn reattune_still_probes_and_nested_functions_do_not_inherit_parent_proof() {
    let text = super::expand(
        quote!(scalar),
        quote!(
            fn caller(proof: impl IntoConcreteToken) -> u32 {
                fn nested() -> u32 {
                    attuned!(work(), [_v3, _scalar])
                }
                reattune!(work(), [_v3, _scalar])
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(text.contains("summon"), "{text}");
    assert!(text.contains("attuned !"), "{text}");
    assert!(!text.contains("__attune_parent_proof"), "{text}");
}

#[test]
fn suppress_const_test_controls_token_assertion_on_proof_boundaries() {
    let checked_wrap = super::expand(
        quote!(wrap),
        quote!(
            fn work(token: X64V3Token, x: u32) -> u32 {
                let _ = token;
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        checked_wrap.contains("__ARCHMAGE_ASSERT_TIER_F38B284B"),
        "{checked_wrap}"
    );

    let suppressed_wrap = super::expand(
        quote!(wrap, suppress_const_test),
        quote!(
            fn work(token: X64V3Token, x: u32) -> u32 {
                let _ = token;
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        !suppressed_wrap.contains("__ARCHMAGE_ASSERT_TIER_"),
        "{suppressed_wrap}"
    );

    let suppressed_self = super::expand(
        quote!(wrap, suppress_const_test, _self = X64V3Token),
        quote!(
            fn work(self, x: u32) -> u32 {
                let _ = self;
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        !suppressed_self.contains("__ARCHMAGE_ASSERT_TIER_"),
        "{suppressed_self}"
    );

    // Explicit user-written proof type on a `_t` function checks by default,
    // and omits the check when `suppress_const_test` is passed.
    let checked_suffix = super::expand(
        quote!(),
        quote!(
            fn work_v3_t(token: X64V3Token, x: u32) -> u32 {
                let _ = token;
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        checked_suffix.contains("__ARCHMAGE_ASSERT_TIER_F38B284B"),
        "{checked_suffix}"
    );

    let suppressed_suffix = super::expand(
        quote!(suppress_const_test),
        quote!(
            fn work_v3_t(token: X64V3Token, x: u32) -> u32 {
                let _ = token;
                x
            }
        ),
    )
    .unwrap()
    .to_string();
    assert!(
        !suppressed_suffix.contains("__ARCHMAGE_ASSERT_TIER_"),
        "{suppressed_suffix}"
    );

    // Macro-synthesized `::archmage::...` parameters cannot be shadowed, so
    // they automatically omit the redundant const assertion.
    for sig in [
        quote!(
            fn work_v3_t(x: u32) -> u32 {
                x
            }
        ),
        quote!(
            fn work_v3_t(token: Token, x: u32) -> u32 {
                let _ = token;
                x
            }
        ),
    ] {
        let synthesized = super::expand(quote!(), sig).unwrap().to_string();
        assert!(
            !synthesized.contains("__ARCHMAGE_ASSERT_TIER_"),
            "{synthesized}"
        );
    }

    // Direct bodies emit no wrapper and reject `suppress_const_test`.
    let direct_err = super::expand(
        quote!(suppress_const_test),
        quote!(
            fn work_v3(x: u32) -> u32 {
                x
            }
        ),
    )
    .unwrap_err();
    assert!(direct_err.to_string().contains("requires a proof wrapper"));
}

#[test]
fn define_specializes_vector_types_in_direct_and_proof_signatures() {
    let functions = expand(
        quote!(_*, _*_t, define(f32x8, i32x8)),
        quote!(
            fn step(token: Token, v: f32x8, mask: &i32x8) -> (f32x8, Option<f32x8>) {
                let _ = (token, mask);
                (v, Some(v))
            }
        ),
    );
    for (name, token) in [
        ("step_v3", "X64V3Token"),
        ("step_v3_t", "X64V3Token"),
        ("step_neon", "NeonToken"),
        ("step_neon_t", "NeonToken"),
        ("step_wasm128", "Wasm128Token"),
        ("step_wasm128_t", "Wasm128Token"),
        ("step_scalar", "ScalarToken"),
        ("step_scalar_t", "ScalarToken"),
    ] {
        let f = functions
            .iter()
            .find(|f| f.sig.ident == name)
            .unwrap_or_else(|| panic!("missing {name}"));
        let sig = f.sig.to_token_stream().to_string();
        assert!(
            sig.contains(&format!(
                ":: magetypes :: simd :: generic :: f32x8 < :: archmage :: {token} >"
            )),
            "{name}: {sig}"
        );
        assert!(
            sig.contains(&format!(
                "& :: magetypes :: simd :: generic :: i32x8 < :: archmage :: {token} >"
            )),
            "{name}: {sig}"
        );
    }

    // Single concrete direct tier also specializes its signature.
    let single = expand(
        quote!(v3, define(f32x8)),
        quote!(
            fn single_v3(v: f32x8) -> f32x8 {
                v
            }
        ),
    );
    let sig = single[0].sig.to_token_stream().to_string();
    assert!(
        sig.contains(":: magetypes :: simd :: generic :: f32x8 < :: archmage :: X64V3Token >"),
        "{sig}"
    );

    // Already-genericized `f32x8<Token>` is not double-wrapped.
    let explicit = expand(
        quote!(_*, define(f32x8)),
        quote!(
            fn explicit(v: f32x8<Token>) -> f32x8<Token> {
                v
            }
        ),
    );
    let sig = explicit
        .iter()
        .find(|f| f.sig.ident == "explicit_v3")
        .unwrap()
        .sig
        .to_token_stream()
        .to_string();
    assert!(sig.contains("f32x8 < :: archmage :: X64V3Token >"), "{sig}");
    assert!(!sig.contains(":: magetypes :: simd :: generic ::"), "{sig}");

    // Dispatchers cannot expose tier-specific `define(...)` types in their signature.
    let dispatch_err = super::expand(
        quote!(dispatch, define(f32x8)),
        quote!(
            fn bad(v: f32x8) -> f32x8 {
                v
            }
        ),
    )
    .unwrap_err();
    assert!(
        dispatch_err.to_string().contains("tier-specific"),
        "{dispatch_err}"
    );

    // Dispatchers using `define(...)` only in the body continue to expand normally.
    let dispatch_ok = expand(
        quote!(dispatch, define(f32x8)),
        quote!(
            pub fn ok(data: &mut [f32]) {
                let _ = data;
            }
        ),
    );
    assert!(dispatch_ok.iter().any(|f| f.sig.ident == "ok"));

    // Associated-type bounds (`Iterator<Item: Into<f32x8>>`) specialize in
    // helper signatures and are rejected on dispatcher signatures.
    let constraint_items = expand(
        quote!(_*, define(f32x8)),
        quote!(
            fn step<I: Iterator<Item: Into<f32x8>>>(it: I) -> usize {
                it.count()
            }
        ),
    );
    let step_v3 = constraint_items
        .iter()
        .find(|f| f.sig.ident == "step_v3")
        .unwrap()
        .sig
        .to_token_stream()
        .to_string();
    assert!(
        step_v3.contains(
            "Into < :: magetypes :: simd :: generic :: f32x8 < :: archmage :: X64V3Token > >"
        ),
        "{step_v3}"
    );
    let dispatch_constraint_err = super::expand(
        quote!(dispatch, define(f32x8)),
        quote!(
            fn bad_step<I: Iterator<Item: Into<f32x8>>>(it: I) -> usize {
                it.count()
            }
        ),
    )
    .unwrap_err();
    assert!(
        dispatch_constraint_err
            .to_string()
            .contains("tier-specific"),
        "{dispatch_constraint_err}"
    );
}

#[test]
fn cfg_gated_avx512_import_intrinsics_guards_its_diagnostic() {
    let wrapped = super::expand(
        quote!(wrap, cfg(avx512), import_intrinsics),
        quote!(
            fn wide(token: X64V4Token) {
                let _ = token;
            }
        ),
    )
    .unwrap();
    let wrapped_str = wrapped.to_string();
    let direct = super::expand(
        quote!(v4, cfg(avx512), import_intrinsics),
        quote!(
            fn wide_direct() {}
        ),
    )
    .unwrap();
    let direct_str = direct.to_string();
    // Both parse as valid Rust items either way.
    syn::parse2::<syn::File>(wrapped).unwrap();
    syn::parse2::<syn::File>(direct).unwrap();
    if cfg!(feature = "avx512") {
        assert!(!wrapped_str.contains("compile_error"), "{wrapped_str}");
        assert!(!direct_str.contains("compile_error"), "{direct_str}");
    } else {
        // Without archmage/avx512, the compile_error is placed behind the
        // caller's cfg(feature = "avx512") guard so default builds succeed.
        assert!(
            wrapped_str.contains("feature = \"avx512\"") && wrapped_str.contains("compile_error"),
            "{wrapped_str}"
        );
        assert!(
            direct_str.contains("feature = \"avx512\"") && direct_str.contains("compile_error"),
            "{direct_str}"
        );
    }
}
