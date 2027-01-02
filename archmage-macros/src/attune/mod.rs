//! Unified definition and call model. Legacy frontends retain their own syntax
//! contracts; target-feature bodies and proof boundaries share the emitter.
pub(crate) mod call;
#[cfg(test)]
mod convention_tests;
#[cfg(test)]
mod inline_tests;
mod parent;
mod syntax;

use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{FnArg, parse_quote};

use crate::{
    common::*,
    tiers::{TierDescriptor, find_tier},
};
use syntax::{Args, Form, Inline, Selection};

pub(crate) fn expand(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let mut args: Args = syn::parse2(attr)?;
    let mut input: LightFn = syn::parse2(item)?;
    if args.family {
        family(input, args)
    } else if args.options.wrap {
        wrap(input, args)
    } else {
        let inferred = if args.options.tier.is_none() {
            infer_suffix(&input.sig.ident)
        } else {
            None
        };
        if let Some((tier, Form::Proof)) = inferred {
            if !args.options.defines.is_empty() {
                return Err(syn::Error::new_spanned(
                    &input.sig,
                    "define(...) on a proof wrapper requires a generated family",
                ));
            }
            // A suffix is an exact context declaration, not permission to mint
            // proof. Add the concrete proof parameter when none was written;
            // otherwise ensure the existing proof declares the named context.
            let placeholder = input.sig.inputs.iter().any(placeholder_parameter);
            if let Some(proof) = crate::token_discovery::find_token_param(&input.sig) {
                let expected = crate::generated::tier_to_canonical_token(tier.name)
                    .and_then(crate::generated::token_to_features)
                    .expect("registered tier");
                if proof.target_arch != tier.target_arch
                    || proof.features.len() != expected.len()
                    || !expected.iter().all(|f| proof.features.contains(f))
                {
                    return Err(syn::Error::new_spanned(
                        &input.sig,
                        "proof parameter does not match the inferred tier suffix; use the matching token or explicit wrap",
                    ));
                }
            } else {
                // Root-anchored `::archmage::...` paths synthesized here cannot
                // be shadowed by a local alias, so skip the redundant name check.
                args.options.suppress_const_test = true;
                let token = colon_path_tokens(tier.token_path, true);
                if placeholder {
                    specialize_syntax(&mut input.sig, &token)?;
                } else {
                    let position =
                        usize::from(matches!(input.sig.inputs.first(), Some(FnArg::Receiver(_))));
                    input
                        .sig
                        .inputs
                        .insert(position, parse_quote!(__attune_token: #token));
                }
            }
            let output = wrap(input, args)?;
            return Ok(if placeholder {
                let token = colon_path_tokens(tier.token_path, true);
                replace_ident_in_tokens(output, "Token", &token)
            } else {
                output
            });
        }
        let tier = args.options.tier.or_else(|| inferred.map(|(tier, _)| tier)).ok_or_else(|| {
            syn::Error::new_spanned(&input.sig.ident,
                "attune needs a tier, a registered tier suffix (optionally _t), wrap, or make(...)")
        })?;
        if args.options.suppress_const_test {
            return Err(syn::Error::new_spanned(
                &input.sig.ident,
                "suppress_const_test requires a proof wrapper (wrap, a _t suffix, _*_t, or dispatch); direct target-feature bodies emit no token assertion",
            ));
        }
        if args.options.in_trait || args.options.self_type.is_some() {
            return Err(syn::Error::new_spanned(
                &input.sig,
                "direct target features cannot be placed on a safe trait method; move this kernel outside of the impl, or use attune(wrap) with a proof parameter",
            ));
        }
        direct(
            input,
            tier,
            &args,
            None,
            args.options.body_inline,
            false,
            false,
        )
    }
}

fn infer_suffix(name: &syn::Ident) -> Option<(&'static TierDescriptor, Form)> {
    with_ident_str(name, |name| {
        let (stem, form) = name
            .strip_suffix("_t")
            .map_or((name, Form::Direct), |stem| (stem, Form::Proof));
        crate::tiers::ALL_TIERS
            .iter()
            .filter(|tier| {
                tier.name != "default"
                    && stem
                        .strip_suffix(tier.suffix)
                        .is_some_and(|prefix| prefix.is_empty() || prefix.ends_with('_'))
            })
            .max_by_key(|tier| tier.suffix.len())
            .map(|tier| (tier, form))
    })
}

fn direct(
    mut input: LightFn,
    tier: &TierDescriptor,
    args: &Args,
    gate: Option<&str>,
    inline: Option<Inline>,
    allow_unavailable_dead_code: bool,
    dispatch_only: bool,
) -> syn::Result<TokenStream> {
    let token = crate::generated::tier_to_canonical_token(tier.name).expect("registered tier");
    let context =
        crate::engine::feature::FeatureContext::from_tier_token(token).expect("registered context");
    if inline == Some(Inline::Always) && !context.features.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.sig.ident,
            "inline(always) on target-feature bodies requires nightly; use inline(hint) or inline(never)",
        ));
    }
    // Raw functions without aliases need no token path or substitution pass.
    let token_path = (args.family || !args.options.defines.is_empty())
        .then(|| colon_path_tokens(tier.token_path, true));
    let defines = args.options.defines.iter().map(|name| {
        let token_path = token_path.as_ref().expect("defines require token_path");
        quote! {
            #[allow(non_camel_case_types, dead_code)]
            type #name = ::magetypes::simd::generic::#name<#token_path>;
        }
    });
    prepend_to_body(&mut input.body, quote!(#(#defines)*));
    let options = SharedOptions {
        import_intrinsics: args.options.imports.import_intrinsics,
        import_magetypes: args.options.imports.import_magetypes,
        cfg_feature: gate
            .map(str::to_string)
            .or_else(|| args.options.imports.cfg_feature.clone()),
        dispatch_only,
    };
    // Signature proof discovery must see each family's concrete parameter;
    // body Token markers remain intact until contextual calls are rewritten.
    if args.family
        && input
            .sig
            .inputs
            .pairs()
            .any(|arg| placeholder_parameter(arg.value()))
    {
        specialize_syntax(
            &mut input.sig,
            token_path.as_ref().expect("family requires token_path"),
        )?;
    }
    if !args.options.defines.is_empty() {
        specialize_defines_in_sig(
            &mut input.sig,
            &args.options.defines,
            token_path.as_ref().expect("defines require token_path"),
        );
    }
    let function = match crate::engine::feature::emit(input, &options, inline, true, context) {
        Ok(function) if allow_unavailable_dead_code => {
            let allow = crate::common::dispatch_unavailable_allow_dead_code(
                tier.target_arch,
                Some(tier.name),
            );
            quote!(#allow #function)
        }
        Ok(function) | Err(function) => function,
    };
    // A single raw context preserves the written signature and identifiers.
    // Token is a substitution placeholder only for generated families.
    Ok(
        if args.family
            && let Some(token_path) = &token_path
            && tokens_contain_ident(&function, &["Token"])
        {
            replace_ident_in_tokens(function, "Token", token_path)
        } else {
            function
        },
    )
}

fn output_name(
    base: &syn::Ident,
    tier: &TierDescriptor,
    form: Form,
    args: &Args,
) -> syn::Result<syn::Ident> {
    if let Some(rename) = args
        .options
        .names
        .iter()
        .find(|r| r.tier.name == tier.name && r.form == form)
    {
        if rename.path.leading_colon.is_some()
            || rename.path.segments.len() != 1
            || !matches!(rename.path.segments[0].arguments, syn::PathArguments::None)
        {
            return Err(syn::Error::new_spanned(
                &rename.path,
                "definition names must be identifiers; call-site names may be paths",
            ));
        }
        Ok(rename.path.segments[0].ident.clone())
    } else if form == Form::Proof {
        Ok(format_ident!("{}_{}_t", base, tier.suffix))
    } else {
        Ok(format_ident!("{}_{}", base, tier.suffix))
    }
}

fn placeholder_parameter(arg: &FnArg) -> bool {
    matches!(arg, FnArg::Typed(param) if matches!(param.ty.as_ref(), syn::Type::Path(path)
        if path.qself.is_none() && path.path.is_ident("Token")))
}

fn forward(
    sig: &syn::Signature,
    target: &syn::Ident,
    in_impl: bool,
    proof: Option<TokenStream>,
) -> TokenStream {
    let turbofish = build_turbofish(&sig.generics);
    let has_placeholder = sig.inputs.iter().any(placeholder_parameter);
    let arguments = sig.inputs.iter().filter_map(|arg| match arg {
        FnArg::Typed(p) => match p.pat.as_ref() {
            syn::Pat::Ident(p) => {
                let name = &p.ident;
                Some(if placeholder_parameter(arg) {
                    proof.clone().unwrap_or_else(|| quote!(#name))
                } else {
                    quote!(#name)
                })
            }
            _ => unreachable!("normalized forwarding pattern"),
        },
        _ => None,
    });
    let leading = proof
        .as_ref()
        .filter(|_| !has_placeholder)
        .map(|p| quote!(#p,));
    if sig
        .inputs
        .iter()
        .any(|arg| matches!(arg, FnArg::Receiver(_)))
    {
        quote!(self.#target #turbofish(#leading #(#arguments),*))
    } else if in_impl {
        quote!(Self::#target #turbofish(#leading #(#arguments),*))
    } else {
        quote!(#target #turbofish(#leading #(#arguments),*))
    }
}

fn family(mut input: LightFn, args: Args) -> syn::Result<TokenStream> {
    if args.options.in_trait || args.options.self_type.is_some() {
        return Err(syn::Error::new_spanned(
            &input.sig,
            "family generation adds sibling functions; move this kernel outside of the impl for a trait method",
        ));
    }
    if args.dispatcher.is_some()
        && let syn::ReturnType::Type(_, ty) = &input.sig.output
        && matches!(**ty, syn::Type::ImplTrait(_))
    {
        return Err(syn::Error::new_spanned(
            ty,
            "a dispatcher cannot combine distinct opaque return types; return a named type or generate direct variants only",
        ));
    }
    if args.dispatcher.is_some()
        && !args.options.defines.is_empty()
        && let Some(span) = find_define_in_sig(&input.sig, &args.options.defines)
    {
        return Err(syn::Error::new(
            span,
            "define(...) types are tier-specific and cannot appear in a dispatcher signature; take slices or arrays on the dispatcher, or emit _* / _*_t helpers instead",
        ));
    }
    let rebinds = rename_non_ident_params(&mut input.sig);
    prepend_to_body(&mut input.body, quote!(#(#rebinds)*));
    // The dispatcher forwards; it takes reserved names for `_name` params.
    let mut forward_sig = input.sig.clone();
    crate::common::rename_underscore_params(&mut forward_sig);
    let base = input.sig.ident.clone();
    let mut tiers: Vec<_> = args.selections.iter().map(|s| s.tier).collect();
    if args.dispatcher.is_some() && !tiers.iter().any(|t| t.name == "scalar") {
        tiers.push(find_tier("scalar").unwrap());
    }
    tiers.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.name.cmp(b.name)));
    tiers.dedup_by_key(|t| t.name);
    let mut output = TokenStream::new();
    let mut dispatch_arms = Vec::new();
    for tier in tiers {
        let direct_selection = args
            .selections
            .iter()
            .find(|s| s.tier.name == tier.name && s.form == Form::Direct);
        let proof_selection = args
            .selections
            .iter()
            .find(|s| s.tier.name == tier.name && s.form == Form::Proof);
        let implementation = direct_selection.or(proof_selection).or_else(|| {
            args.selections
                .iter()
                .find(|s| s.tier.name == tier.name && s.form == Form::Hidden)
        });
        let gate = implementation.and_then(|s| s.gate.as_deref());
        let direct_name = if direct_selection.is_some() {
            output_name(&base, tier, Form::Direct, &args)?
        } else {
            format_ident!("__attune_{}_{}", base, tier.suffix)
        };
        let mut body = input.clone();
        body.sig.ident = direct_name.clone();
        let dispatch_only = direct_selection.is_none() && proof_selection.is_none();
        // No lint levels here: this function holds the author's body, and an
        // allow would also cover items nested in it. Unused wildcard bodies are
        // not reported anyway: the proof wrappers that call them allow
        // dead_code (they hold no author code), which keeps their callees live.
        // Exception: an explicitly requested direct-only aarch64/wasm32 variant
        // (no proof wrapper and no dispatcher) becomes unreachable on sub-targets
        // where dispatch skips it (aarch64_be, baseline wasm32 without +simd128),
        // so allow dead_code on those sub-targets only.
        let allow_unavailable_dead_code =
            !dispatch_only && proof_selection.is_none() && args.dispatcher.is_none();
        // Direct outputs use their visibility override; hidden implementations
        // retain the source operation's policy before becoming private. Wrapper
        // visibility and inline overrides apply independently to wrappers.
        let operation_vis = direct_selection
            .and_then(|s| s.visibility.as_ref())
            .unwrap_or(&input.vis);
        let body_inline = direct_selection
            .and_then(|s| s.inline)
            .or(args.options.body_inline)
            .map(|policy| policy.resolve(operation_vis));
        body.vis = if direct_selection.is_some() {
            operation_vis.clone()
        } else {
            syn::Visibility::Inherited
        };
        output.extend(direct(
            body,
            tier,
            &args,
            gate,
            body_inline,
            allow_unavailable_dead_code,
            dispatch_only,
        )?);
        if proof_selection.is_some() || args.dispatcher.is_some() {
            let proof_name = if proof_selection.is_some() {
                output_name(&base, tier, Form::Proof, &args)?
            } else {
                format_ident!("__attune_{}_{}_t", base, tier.suffix)
            };
            output.extend(proof_entry(
                &input,
                tier,
                &direct_name,
                &proof_name,
                proof_selection,
                gate,
                &args,
            )?);
            let token = colon_path_tokens(tier.token_path, true);
            let invocation = forward(
                &forward_sig,
                &proof_name,
                args.options.in_impl,
                Some(quote!(__attune_proof)),
            );
            let guard = crate::common::dispatch_guard(tier.target_arch, Some(tier.name), gate);
            dispatch_arms.push(if tier.name == "scalar" {
                let invocation = forward(&forward_sig, &proof_name, args.options.in_impl, Some(quote!(::archmage::ScalarToken)));
                quote!(#guard { break '__attune_dispatch #invocation; })
            } else { quote!(#guard { if let Some(__attune_proof) = <#token as ::archmage::SimdToken>::summon() { break '__attune_dispatch #invocation; } }) });
        }
    }
    if let Some((visibility, inline)) = &args.dispatcher {
        let mut dispatcher = input;
        dispatcher.sig.inputs = forward_sig.inputs;
        // Expectations belong to the user-written operation. Forwarding layers
        // do not repeat that operation and cannot fulfill its expectations.
        dispatcher
            .attrs
            .retain(|attr| !attr.path().is_ident("expect"));
        if let Some(vis) = visibility {
            dispatcher.vis = vis.clone();
        }
        let dispatcher_inline = if let Some(policy) = inline {
            dispatcher
                .attrs
                .retain(|attr| !attr.path().is_ident("inline"));
            policy.tokens(&dispatcher.vis)
        } else {
            TokenStream::new()
        };
        let proofs = dispatcher
            .sig
            .inputs
            .iter()
            .filter(|arg| placeholder_parameter(arg))
            .filter_map(|arg| {
                if let FnArg::Typed(param) = arg {
                    Some(&param.pat)
                } else {
                    None
                }
            });
        dispatcher.body =
            quote! { #(let _ = #proofs;)* '__attune_dispatch: { #(#dispatch_arms)* } };
        specialize_syntax(&mut dispatcher.sig, &quote!(::archmage::ScalarToken))?;
        let attrs = &dispatcher.attrs;
        let vis = &dispatcher.vis;
        let sig = &dispatcher.sig;
        let body = braced_body(&dispatcher.brace_token, &dispatcher.body);
        output.extend(quote! {
            #(#attrs)*
            #dispatcher_inline
            #vis #sig #body
        });
    }
    Ok(output)
}

fn proof_entry(
    input: &LightFn,
    tier: &TierDescriptor,
    direct_name: &syn::Ident,
    name: &syn::Ident,
    selection: Option<&Selection>,
    gate: Option<&str>,
    args: &Args,
) -> syn::Result<TokenStream> {
    let dispatch_only = selection.is_none();
    let mut sig = input.sig.clone();
    crate::common::rename_underscore_params(&mut sig);
    let invocation = forward(&sig, direct_name, args.options.in_impl, None);
    let token = colon_path_tokens(tier.token_path, true);
    let position = usize::from(matches!(sig.inputs.first(), Some(FnArg::Receiver(_))));
    if !sig.inputs.iter().any(placeholder_parameter) {
        sig.inputs
            .insert(position, parse_quote!(__attune_token: #token));
    }
    // Check after `_name` -> `__archmage_name` renaming and `__attune_token`
    // insertion so `names(...)` overrides cannot collide with either binding.
    if let Some(error) =
        crate::engine::boundary::reserved_param_error_ident(&sig, direct_name, "attune")
    {
        return Ok(error);
    }
    specialize_syntax(&mut sig, &token)?;
    if !args.options.defines.is_empty() {
        specialize_defines_in_sig(&mut sig, &args.options.defines, &token);
    }
    sig.ident = name.clone();
    let vis_ref = match selection {
        Some(s) => s.visibility.as_ref().unwrap_or(&input.vis),
        None => &syn::Visibility::Inherited,
    };
    let kept_attrs = input
        .attrs
        .iter()
        .filter(|attr| !attr.path().is_ident("inline") && !attr.path().is_ident("expect"));
    let explicit_inline = selection.and_then(|s| s.inline);
    let inline_tokens = explicit_inline.unwrap_or(Inline::Always).tokens(vis_ref);
    // The wrapper only forwards parameters; its default `inline(always)` is
    // ours, not the author's, so only an explicit policy keeps that lint. An
    // unused wildcard output is not dead code the author wrote. On big-endian
    // aarch64_be, top-level dispatch skips NEON variants, so an aarch64 proof
    // wrapper (and its hidden direct body) stays dead-code-warning-free on BE
    // while keeping normal dead_code checks on little-endian aarch64.
    let is_wildcard = selection.is_some_and(|s| s.wildcard);
    let allow_tokens = match (explicit_inline.is_none(), is_wildcard) {
        (true, true) => quote!(#[allow(clippy::inline_always, dead_code)]),
        (true, false) => quote!(#[allow(clippy::inline_always)]),
        (false, true) => quote!(#[allow(dead_code)]),
        (false, false) => TokenStream::new(),
    };
    let unavailable_allow_dead_code = (!is_wildcard && !dispatch_only).then(|| {
        crate::common::dispatch_unavailable_allow_dead_code(tier.target_arch, Some(tier.name))
    });
    let body = if tier.name == "scalar" || tier.target_arch == Some("wasm32") {
        invocation
    } else {
        // SAFETY: this signature accepts the registry's concrete sealed
        // proof, and the sibling exists in the same definition scope.
        crate::engine::boundary::proof_call(invocation)
    };
    let body = braced_body(&input.brace_token, body);
    let effective_gate = gate.or(args.options.imports.cfg_feature.as_deref());
    let guard = if dispatch_only {
        crate::common::dispatch_guard(tier.target_arch, Some(tier.name), effective_gate)
    } else {
        gen_cfg_guard(tier.target_arch, effective_gate)
    };
    Ok(quote! {
        #guard
        #(#kept_attrs)*
        #inline_tokens
        #allow_tokens
        #unavailable_allow_dead_code
        #vis_ref #sig #body
    })
}

fn wrap(input: LightFn, args: Args) -> syn::Result<TokenStream> {
    let options = crate::engine::boundary::BoundaryOptions {
        body_inline: args.options.body_inline,
        suppress_const_test: args.options.suppress_const_test,
        nested: args.options.in_trait || args.options.self_type.is_some(),
        in_impl: args.options.in_impl,
        self_type: args.options.self_type,
        shared: args.options.imports,
        ..Default::default()
    };
    Ok(crate::engine::boundary::expand(input, "attune", options))
}

fn sig_type_param_names(sig: &syn::Signature) -> Vec<&syn::Ident> {
    sig.generics.type_params().map(|p| &p.ident).collect()
}

fn find_define_in_sig(sig: &syn::Signature, defines: &[syn::Ident]) -> Option<proc_macro2::Span> {
    let shadowed = sig_type_param_names(sig);
    for arg in &sig.inputs {
        if let FnArg::Typed(pat_ty) = arg
            && let Some(span) = find_define_in_type(&pat_ty.ty, defines, &shadowed)
        {
            return Some(span);
        }
    }
    if let syn::ReturnType::Type(_, ty) = &sig.output
        && let Some(span) = find_define_in_type(ty, defines, &shadowed)
    {
        return Some(span);
    }
    for param in &sig.generics.params {
        if let syn::GenericParam::Type(tp) = param {
            for bound in &tp.bounds {
                if let Some(span) = find_define_in_bound(bound, defines, &shadowed) {
                    return Some(span);
                }
            }
            if let Some((_, default)) = &tp.default
                && let Some(span) = find_define_in_type(default, defines, &shadowed)
            {
                return Some(span);
            }
        }
    }
    if let Some(where_clause) = &sig.generics.where_clause {
        for pred in &where_clause.predicates {
            if let syn::WherePredicate::Type(tp) = pred {
                if let Some(span) = find_define_in_type(&tp.bounded_ty, defines, &shadowed) {
                    return Some(span);
                }
                for bound in &tp.bounds {
                    if let Some(span) = find_define_in_bound(bound, defines, &shadowed) {
                        return Some(span);
                    }
                }
            }
        }
    }
    None
}

fn find_define_in_bound(
    bound: &syn::TypeParamBound,
    defines: &[syn::Ident],
    shadowed: &[&syn::Ident],
) -> Option<proc_macro2::Span> {
    if let syn::TypeParamBound::Trait(tb) = bound {
        return find_define_in_path_args(&tb.path, defines, shadowed);
    }
    None
}

fn find_define_in_angle_args(
    ab: &syn::AngleBracketedGenericArguments,
    defines: &[syn::Ident],
    shadowed: &[&syn::Ident],
) -> Option<proc_macro2::Span> {
    for arg in &ab.args {
        match arg {
            syn::GenericArgument::Type(ty) => {
                if let Some(span) = find_define_in_type(ty, defines, shadowed) {
                    return Some(span);
                }
            }
            syn::GenericArgument::AssocType(assoc) => {
                if let Some(generics) = &assoc.generics
                    && let Some(span) = find_define_in_angle_args(generics, defines, shadowed)
                {
                    return Some(span);
                }
                if let Some(span) = find_define_in_type(&assoc.ty, defines, shadowed) {
                    return Some(span);
                }
            }
            syn::GenericArgument::Constraint(constraint) => {
                if let Some(generics) = &constraint.generics
                    && let Some(span) = find_define_in_angle_args(generics, defines, shadowed)
                {
                    return Some(span);
                }
                for bound in &constraint.bounds {
                    if let Some(span) = find_define_in_bound(bound, defines, shadowed) {
                        return Some(span);
                    }
                }
            }
            _ => {}
        }
    }
    None
}

fn find_define_in_path_args(
    path: &syn::Path,
    defines: &[syn::Ident],
    shadowed: &[&syn::Ident],
) -> Option<proc_macro2::Span> {
    for seg in &path.segments {
        match &seg.arguments {
            syn::PathArguments::None => {}
            syn::PathArguments::AngleBracketed(ab) => {
                if let Some(span) = find_define_in_angle_args(ab, defines, shadowed) {
                    return Some(span);
                }
            }
            syn::PathArguments::Parenthesized(p) => {
                for arg in &p.inputs {
                    if let Some(span) = find_define_in_type(&arg.ty, defines, shadowed) {
                        return Some(span);
                    }
                }
                if let syn::ReturnType::Type(_, ty) = &p.output
                    && let Some(span) = find_define_in_type(ty, defines, shadowed)
                {
                    return Some(span);
                }
            }
        }
    }
    None
}

fn find_define_in_type(
    ty: &syn::Type,
    defines: &[syn::Ident],
    shadowed: &[&syn::Ident],
) -> Option<proc_macro2::Span> {
    match ty {
        syn::Type::Path(tp) => {
            if tp.qself.is_none()
                && let Some(ident) = tp.path.get_ident()
                && !shadowed.contains(&ident)
                && defines.iter().any(|d| d == ident)
            {
                return Some(ident.span());
            }
            if let Some(qself) = &tp.qself
                && let Some(span) = find_define_in_type(&qself.ty, defines, shadowed)
            {
                return Some(span);
            }
            find_define_in_path_args(&tp.path, defines, shadowed)
        }
        syn::Type::Reference(r) => find_define_in_type(&r.elem, defines, shadowed),
        syn::Type::Slice(s) => find_define_in_type(&s.elem, defines, shadowed),
        syn::Type::Array(a) => find_define_in_type(&a.elem, defines, shadowed),
        syn::Type::Ptr(p) => find_define_in_type(&p.elem, defines, shadowed),
        syn::Type::Paren(p) => find_define_in_type(&p.elem, defines, shadowed),
        syn::Type::Group(g) => find_define_in_type(&g.elem, defines, shadowed),
        syn::Type::Tuple(t) => t
            .elems
            .iter()
            .find_map(|e| find_define_in_type(e, defines, shadowed)),
        syn::Type::FnPtr(f) => f
            .inputs
            .iter()
            .find_map(|a| find_define_in_type(&a.ty, defines, shadowed))
            .or_else(|| match &f.output {
                syn::ReturnType::Type(_, ty) => find_define_in_type(ty, defines, shadowed),
                syn::ReturnType::Default => None,
            }),
        syn::Type::ImplTrait(i) => i
            .bounds
            .iter()
            .find_map(|b| find_define_in_bound(b, defines, shadowed)),
        syn::Type::TraitObject(t) => t
            .bounds
            .iter()
            .find_map(|b| find_define_in_bound(b, defines, shadowed)),
        _ => None,
    }
}

fn specialize_defines_in_sig(
    sig: &mut syn::Signature,
    defines: &[syn::Ident],
    token: &TokenStream,
) {
    let shadowed: Vec<syn::Ident> = sig
        .generics
        .type_params()
        .map(|p| p.ident.clone())
        .collect();
    for arg in &mut sig.inputs {
        if let FnArg::Typed(pat_ty) = arg {
            specialize_defines_in_type(&mut pat_ty.ty, defines, &shadowed, token);
        }
    }
    if let syn::ReturnType::Type(_, ty) = &mut sig.output {
        specialize_defines_in_type(ty, defines, &shadowed, token);
    }
    for param in &mut sig.generics.params {
        if let syn::GenericParam::Type(tp) = param {
            for bound in &mut tp.bounds {
                specialize_defines_in_bound(bound, defines, &shadowed, token);
            }
            if let Some((_, default)) = &mut tp.default {
                specialize_defines_in_type(default, defines, &shadowed, token);
            }
        }
    }
    if let Some(where_clause) = &mut sig.generics.where_clause {
        for pred in &mut where_clause.predicates {
            if let syn::WherePredicate::Type(tp) = pred {
                specialize_defines_in_type(&mut tp.bounded_ty, defines, &shadowed, token);
                for bound in &mut tp.bounds {
                    specialize_defines_in_bound(bound, defines, &shadowed, token);
                }
            }
        }
    }
}

fn specialize_defines_in_bound(
    bound: &mut syn::TypeParamBound,
    defines: &[syn::Ident],
    shadowed: &[syn::Ident],
    token: &TokenStream,
) {
    if let syn::TypeParamBound::Trait(tb) = bound {
        specialize_defines_in_path_args(&mut tb.path, defines, shadowed, token);
    }
}

fn specialize_defines_in_angle_args(
    ab: &mut syn::AngleBracketedGenericArguments,
    defines: &[syn::Ident],
    shadowed: &[syn::Ident],
    token: &TokenStream,
) {
    for arg in &mut ab.args {
        match arg {
            syn::GenericArgument::Type(ty) => {
                specialize_defines_in_type(ty, defines, shadowed, token);
            }
            syn::GenericArgument::AssocType(assoc) => {
                if let Some(generics) = &mut assoc.generics {
                    specialize_defines_in_angle_args(generics, defines, shadowed, token);
                }
                specialize_defines_in_type(&mut assoc.ty, defines, shadowed, token);
            }
            syn::GenericArgument::Constraint(constraint) => {
                if let Some(generics) = &mut constraint.generics {
                    specialize_defines_in_angle_args(generics, defines, shadowed, token);
                }
                for bound in &mut constraint.bounds {
                    specialize_defines_in_bound(bound, defines, shadowed, token);
                }
            }
            _ => {}
        }
    }
}

fn specialize_defines_in_path_args(
    path: &mut syn::Path,
    defines: &[syn::Ident],
    shadowed: &[syn::Ident],
    token: &TokenStream,
) {
    for seg in &mut path.segments {
        match &mut seg.arguments {
            syn::PathArguments::None => {}
            syn::PathArguments::AngleBracketed(ab) => {
                specialize_defines_in_angle_args(ab, defines, shadowed, token);
            }
            syn::PathArguments::Parenthesized(p) => {
                for arg in &mut p.inputs {
                    specialize_defines_in_type(&mut arg.ty, defines, shadowed, token);
                }
                if let syn::ReturnType::Type(_, ty) = &mut p.output {
                    specialize_defines_in_type(ty, defines, shadowed, token);
                }
            }
        }
    }
}

fn specialize_defines_in_type(
    ty: &mut syn::Type,
    defines: &[syn::Ident],
    shadowed: &[syn::Ident],
    token: &TokenStream,
) {
    match ty {
        syn::Type::Path(tp) => {
            if tp.qself.is_none()
                && let Some(ident) = tp.path.get_ident()
                && !shadowed.contains(ident)
                && defines.iter().any(|d| d == ident)
            {
                let ident = ident.clone();
                *ty = parse_quote!(::magetypes::simd::generic::#ident<#token>);
                return;
            }
            if let Some(qself) = &mut tp.qself {
                specialize_defines_in_type(&mut qself.ty, defines, shadowed, token);
            }
            specialize_defines_in_path_args(&mut tp.path, defines, shadowed, token);
        }
        syn::Type::Reference(r) => {
            specialize_defines_in_type(&mut r.elem, defines, shadowed, token)
        }
        syn::Type::Slice(s) => specialize_defines_in_type(&mut s.elem, defines, shadowed, token),
        syn::Type::Array(a) => specialize_defines_in_type(&mut a.elem, defines, shadowed, token),
        syn::Type::Ptr(p) => specialize_defines_in_type(&mut p.elem, defines, shadowed, token),
        syn::Type::Paren(p) => specialize_defines_in_type(&mut p.elem, defines, shadowed, token),
        syn::Type::Group(g) => specialize_defines_in_type(&mut g.elem, defines, shadowed, token),
        syn::Type::Tuple(t) => {
            for elem in &mut t.elems {
                specialize_defines_in_type(elem, defines, shadowed, token);
            }
        }
        syn::Type::FnPtr(f) => {
            for arg in &mut f.inputs {
                specialize_defines_in_type(&mut arg.ty, defines, shadowed, token);
            }
            if let syn::ReturnType::Type(_, ret) = &mut f.output {
                specialize_defines_in_type(ret, defines, shadowed, token);
            }
        }
        syn::Type::ImplTrait(i) => {
            for bound in &mut i.bounds {
                specialize_defines_in_bound(bound, defines, shadowed, token);
            }
        }
        syn::Type::TraitObject(t) => {
            for bound in &mut t.bounds {
                specialize_defines_in_bound(bound, defines, shadowed, token);
            }
        }
        _ => {}
    }
}
