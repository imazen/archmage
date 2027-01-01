//! Generated from token-registry.toml — DO NOT EDIT.
//!
//! Stub tokens: `summon()` always returns `None`.

use crate::tokens::SimdToken;
#[allow(deprecated)]
use crate::tokens::{Has128BitSimd, HasArm64V2, HasArm64V3, HasNeon, HasNeonAes, HasNeonSha3};

/// Stub for NEON token (not available on this architecture).
///
/// On AArch64, this token is only available on little-endian targets (`target_endian = "little"`);
/// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.
#[derive(Clone, Copy, Debug)]
pub struct NeonToken {
    _private: (),
}

impl crate::tokens::Sealed for NeonToken {}

impl SimdToken for NeonToken {
    const NAME: &'static str = "NEON";
    const TARGET_FEATURES: &'static str = "neon";
    const ENABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=+neon";
    const DISABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=-neon";

    #[inline]
    fn compiled_with() -> Option<bool> {
        Some(false) // Wrong architecture
    }

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    #[inline]
    fn summon() -> Option<Self> {
        None // Not available on this architecture
    }
}

impl NeonToken {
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
        since = "0.9.29",
        note = "Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all"
    )]
    #[inline(always)]
    pub unsafe fn forge_token_dangerously() -> Self {
        Self { _private: () }
    }
}

impl NeonToken {
    /// This token is not available on this architecture.
    pub fn dangerously_disable_token_process_wide(
        _disabled: bool,
    ) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }

    /// This token is not available on this architecture.
    pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }
}

/// Stub for NEON+AES token (not available on this architecture).
///
/// On AArch64, this token is only available on little-endian targets (`target_endian = "little"`);
/// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.
#[derive(Clone, Copy, Debug)]
pub struct NeonAesToken {
    _private: (),
}

impl crate::tokens::Sealed for NeonAesToken {}

impl SimdToken for NeonAesToken {
    const NAME: &'static str = "NEON+AES";
    const TARGET_FEATURES: &'static str = "neon,aes";
    const ENABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=+neon,+aes";
    const DISABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=-neon,-aes";

    #[inline]
    fn compiled_with() -> Option<bool> {
        Some(false) // Wrong architecture
    }

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    #[inline]
    fn summon() -> Option<Self> {
        None // Not available on this architecture
    }
}

impl NeonAesToken {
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
        since = "0.9.29",
        note = "Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all"
    )]
    #[inline(always)]
    pub unsafe fn forge_token_dangerously() -> Self {
        Self { _private: () }
    }
}

impl NeonAesToken {
    /// This token is not available on this architecture.
    pub fn dangerously_disable_token_process_wide(
        _disabled: bool,
    ) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }

    /// This token is not available on this architecture.
    pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }
}

/// Stub for NEON+SHA3 token (not available on this architecture).
///
/// On AArch64, this token is only available on little-endian targets (`target_endian = "little"`);
/// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.
#[derive(Clone, Copy, Debug)]
pub struct NeonSha3Token {
    _private: (),
}

impl crate::tokens::Sealed for NeonSha3Token {}

impl SimdToken for NeonSha3Token {
    const NAME: &'static str = "NEON+SHA3";
    const TARGET_FEATURES: &'static str = "neon,sha3";
    const ENABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=+neon,+sha3";
    const DISABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=-neon,-sha3";

    #[inline]
    fn compiled_with() -> Option<bool> {
        Some(false) // Wrong architecture
    }

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    #[inline]
    fn summon() -> Option<Self> {
        None // Not available on this architecture
    }
}

impl NeonSha3Token {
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
        since = "0.9.29",
        note = "Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all"
    )]
    #[inline(always)]
    pub unsafe fn forge_token_dangerously() -> Self {
        Self { _private: () }
    }
}

impl NeonSha3Token {
    /// This token is not available on this architecture.
    pub fn dangerously_disable_token_process_wide(
        _disabled: bool,
    ) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }

    /// This token is not available on this architecture.
    pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }
}

/// Stub for NEON+CRC token (not available on this architecture).
///
/// On AArch64, this token is only available on little-endian targets (`target_endian = "little"`);
/// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.
#[derive(Clone, Copy, Debug)]
pub struct NeonCrcToken {
    _private: (),
}

impl crate::tokens::Sealed for NeonCrcToken {}

impl SimdToken for NeonCrcToken {
    const NAME: &'static str = "NEON+CRC";
    const TARGET_FEATURES: &'static str = "neon,crc";
    const ENABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=+neon,+crc";
    const DISABLE_TARGET_FEATURES: &'static str = "-Ctarget-feature=-neon,-crc";

    #[inline]
    fn compiled_with() -> Option<bool> {
        Some(false) // Wrong architecture
    }

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    #[inline]
    fn summon() -> Option<Self> {
        None // Not available on this architecture
    }
}

impl NeonCrcToken {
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
        since = "0.9.29",
        note = "Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all"
    )]
    #[inline(always)]
    pub unsafe fn forge_token_dangerously() -> Self {
        Self { _private: () }
    }
}

impl NeonCrcToken {
    /// This token is not available on this architecture.
    pub fn dangerously_disable_token_process_wide(
        _disabled: bool,
    ) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }

    /// This token is not available on this architecture.
    pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }
}

/// Stub for Arm64-v2 token (not available on this architecture).
///
/// On AArch64, this token is only available on little-endian targets (`target_endian = "little"`);
/// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.
#[derive(Clone, Copy, Debug)]
pub struct Arm64V2Token {
    _private: (),
}

impl crate::tokens::Sealed for Arm64V2Token {}

impl SimdToken for Arm64V2Token {
    const NAME: &'static str = "Arm64-v2";
    const TARGET_FEATURES: &'static str = "neon,crc,rdm,dotprod,fp16,aes,sha2";
    const ENABLE_TARGET_FEATURES: &'static str =
        "-Ctarget-feature=+neon,+crc,+rdm,+dotprod,+fp16,+aes,+sha2";
    const DISABLE_TARGET_FEATURES: &'static str =
        "-Ctarget-feature=-neon,-crc,-rdm,-dotprod,-fp16,-aes,-sha2";

    #[inline]
    fn compiled_with() -> Option<bool> {
        Some(false) // Wrong architecture
    }

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    #[inline]
    fn summon() -> Option<Self> {
        None // Not available on this architecture
    }
}

impl Arm64V2Token {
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
        since = "0.9.29",
        note = "Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all"
    )]
    #[inline(always)]
    pub unsafe fn forge_token_dangerously() -> Self {
        Self { _private: () }
    }
}

impl Arm64V2Token {
    /// This token is not available on this architecture.
    pub fn dangerously_disable_token_process_wide(
        _disabled: bool,
    ) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }

    /// This token is not available on this architecture.
    pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }
}

/// Stub for Arm64-v3 token (not available on this architecture).
///
/// On AArch64, this token is only available on little-endian targets (`target_endian = "little"`);
/// on big-endian `aarch64_be`, `summon()` always returns `None` and `compiled_with()` returns `Some(false)`.
#[derive(Clone, Copy, Debug)]
pub struct Arm64V3Token {
    _private: (),
}

impl crate::tokens::Sealed for Arm64V3Token {}

impl SimdToken for Arm64V3Token {
    const NAME: &'static str = "Arm64-v3";
    const TARGET_FEATURES: &'static str =
        "neon,crc,rdm,dotprod,fp16,aes,sha2,fhm,fcma,sha3,i8mm,bf16";
    const ENABLE_TARGET_FEATURES: &'static str =
        "-Ctarget-feature=+neon,+crc,+rdm,+dotprod,+fp16,+aes,+sha2,+fhm,+fcma,+sha3,+i8mm,+bf16";
    const DISABLE_TARGET_FEATURES: &'static str =
        "-Ctarget-feature=-neon,-crc,-rdm,-dotprod,-fp16,-aes,-sha2,-fhm,-fcma,-sha3,-i8mm,-bf16";

    #[inline]
    fn compiled_with() -> Option<bool> {
        Some(false) // Wrong architecture
    }

    // Note: guaranteed() has a default impl in the trait that calls compiled_with()

    #[inline]
    fn summon() -> Option<Self> {
        None // Not available on this architecture
    }
}

impl Arm64V3Token {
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
        since = "0.9.29",
        note = "Renamed to from_context() on native architectures; on a foreign architecture the features cannot exist at all"
    )]
    #[inline(always)]
    pub unsafe fn forge_token_dangerously() -> Self {
        Self { _private: () }
    }
}

impl Arm64V3Token {
    /// This token is not available on this architecture.
    pub fn dangerously_disable_token_process_wide(
        _disabled: bool,
    ) -> Result<(), crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }

    /// This token is not available on this architecture.
    pub fn manually_disabled() -> Result<bool, crate::tokens::CompileTimeGuaranteedError> {
        Err(crate::tokens::CompileTimeGuaranteedError {
            token_name: Self::NAME,
            target_features: Self::TARGET_FEATURES,
            disable_flags: Self::DISABLE_TARGET_FEATURES,
        })
    }
}

/// Type alias for [`NeonToken`].
pub type Arm64 = NeonToken;

impl NeonToken {
    #[doc(hidden)]
    pub const __ARCHMAGE_TIER_TAG: u32 = 0x72CB52B2;

    #[doc(hidden)]
    pub const __ARCHMAGE_ASSERT_TIER_72CB52B2: () =
        [()][!(Self::__ARCHMAGE_TIER_TAG == 0x72CB52B2) as usize];
}

impl NeonAesToken {
    #[doc(hidden)]
    pub const __ARCHMAGE_TIER_TAG: u32 = 0x8C16863D;

    #[doc(hidden)]
    pub const __ARCHMAGE_ASSERT_TIER_8C16863D: () =
        [()][!(Self::__ARCHMAGE_TIER_TAG == 0x8C16863D) as usize];
}

impl NeonSha3Token {
    #[doc(hidden)]
    pub const __ARCHMAGE_TIER_TAG: u32 = 0x8215198F;

    #[doc(hidden)]
    pub const __ARCHMAGE_ASSERT_TIER_8215198F: () =
        [()][!(Self::__ARCHMAGE_TIER_TAG == 0x8215198F) as usize];
}

impl NeonCrcToken {
    #[doc(hidden)]
    pub const __ARCHMAGE_TIER_TAG: u32 = 0x5C2B1B4E;

    #[doc(hidden)]
    pub const __ARCHMAGE_ASSERT_TIER_5C2B1B4E: () =
        [()][!(Self::__ARCHMAGE_TIER_TAG == 0x5C2B1B4E) as usize];
}

impl Arm64V2Token {
    #[doc(hidden)]
    pub const __ARCHMAGE_TIER_TAG: u32 = 0xB0231590;

    #[doc(hidden)]
    pub const __ARCHMAGE_ASSERT_TIER_B0231590: () =
        [()][!(Self::__ARCHMAGE_TIER_TAG == 0xB0231590) as usize];
}

impl Arm64V3Token {
    #[doc(hidden)]
    pub const __ARCHMAGE_TIER_TAG: u32 = 0xB2F6E2D5;

    #[doc(hidden)]
    pub const __ARCHMAGE_ASSERT_TIER_B2F6E2D5: () =
        [()][!(Self::__ARCHMAGE_TIER_TAG == 0xB2F6E2D5) as usize];
}

#[allow(deprecated)]
impl Has128BitSimd for NeonToken {}
#[allow(deprecated)]
impl Has128BitSimd for NeonAesToken {}
#[allow(deprecated)]
impl Has128BitSimd for NeonSha3Token {}
#[allow(deprecated)]
impl Has128BitSimd for NeonCrcToken {}
#[allow(deprecated)]
impl Has128BitSimd for Arm64V2Token {}
#[allow(deprecated)]
impl Has128BitSimd for Arm64V3Token {}
impl HasArm64V2 for Arm64V2Token {}
impl HasArm64V2 for Arm64V3Token {}
impl HasArm64V3 for Arm64V3Token {}
impl HasNeon for NeonToken {}
impl HasNeon for NeonAesToken {}
impl HasNeon for NeonSha3Token {}
impl HasNeon for NeonCrcToken {}
impl HasNeon for Arm64V2Token {}
impl HasNeon for Arm64V3Token {}
impl HasNeonAes for NeonAesToken {}
impl HasNeonAes for Arm64V2Token {}
impl HasNeonAes for Arm64V3Token {}
impl HasNeonSha3 for NeonSha3Token {}
impl HasNeonSha3 for Arm64V3Token {}
