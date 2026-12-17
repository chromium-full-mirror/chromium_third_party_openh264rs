// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Self-contained OpenH264 C++ API generated via `cxx` in the `openh264rs` namespace (`::openh264rs`).
//!
//! `pub mod ffi` defines the C++-facing structs and enums so `cxx-build` generates a
//! 100% self-contained `cxx_api.rs.h` header without any external `.h` dependencies.
//! Placing the bridge in `namespace openh264rs` prevents ODR or linker symbol
//! collisions with upstream OpenH264 headers and libraries.

#![deny(unsafe_code)]
#![allow(
    non_snake_case,
    non_camel_case_types,
    non_upper_case_globals,
    unused_qualifications
)]

use crate::api::decoder::Decoder;
use crate::api::encoder::Encoder;
use crate::api::types::{
    self as rust_types, CM_INIT_PARA_ERROR, CM_MALLOC_MEM_ERROR, CM_RESULT_SUCCESS,
    CM_UNKNOWN_REASON, DECODING_STATE, abi_guard, read_sanitized_decoding_param,
    read_sanitized_enc_param_base, read_sanitized_enc_param_ext, read_sanitized_source_picture,
};
use std::ptr;

// Compile-time layout parity assertions between `ffi` C++ types and `rust_types` native types
const _: () = {
    assert!(size_of::<ffi::OpenH264Version>() == size_of::<rust_types::OpenH264Version>());
    assert!(align_of::<ffi::OpenH264Version>() == align_of::<rust_types::OpenH264Version>());
    assert!(size_of::<ffi::SSliceArgument>() == size_of::<rust_types::SSliceArgument>());
    assert!(align_of::<ffi::SSliceArgument>() == align_of::<rust_types::SSliceArgument>());
    assert!(size_of::<ffi::SSpatialLayerConfig>() == size_of::<rust_types::SSpatialLayerConfig>());
    assert!(
        align_of::<ffi::SSpatialLayerConfig>() == align_of::<rust_types::SSpatialLayerConfig>()
    );
    assert!(size_of::<ffi::SEncParamBase>() == size_of::<rust_types::SEncParamBase>());
    assert!(align_of::<ffi::SEncParamBase>() == align_of::<rust_types::SEncParamBase>());
    assert!(size_of::<ffi::SEncParamExt>() == size_of::<rust_types::SEncParamExt>());
    assert!(align_of::<ffi::SEncParamExt>() == align_of::<rust_types::SEncParamExt>());
    assert!(size_of::<ffi::SSourcePicture>() == size_of::<rust_types::SSourcePicture>());
    assert!(align_of::<ffi::SSourcePicture>() == align_of::<rust_types::SSourcePicture>());
    assert!(size_of::<ffi::SLayerBSInfo>() == size_of::<rust_types::SLayerBSInfo>());
    assert!(align_of::<ffi::SLayerBSInfo>() == align_of::<rust_types::SLayerBSInfo>());
    assert!(size_of::<ffi::SFrameBSInfo>() == size_of::<rust_types::SFrameBSInfo>());
    assert!(align_of::<ffi::SFrameBSInfo>() == align_of::<rust_types::SFrameBSInfo>());
    assert!(size_of::<ffi::SDecodingParam>() == size_of::<rust_types::SDecodingParam>());
    assert!(align_of::<ffi::SDecodingParam>() == align_of::<rust_types::SDecodingParam>());
    assert!(size_of::<ffi::SBufferInfo>() == size_of::<rust_types::SBufferInfo>());
    assert!(align_of::<ffi::SBufferInfo>() == align_of::<rust_types::SBufferInfo>());
    assert!(size_of::<ffi::SParserBsInfo>() == size_of::<rust_types::SParserBsInfo>());
    assert!(align_of::<ffi::SParserBsInfo>() == align_of::<rust_types::SParserBsInfo>());
    assert!(size_of::<ffi::SDecoderCapability>() == size_of::<rust_types::SDecoderCapability>());
    assert!(align_of::<ffi::SDecoderCapability>() == align_of::<rust_types::SDecoderCapability>());
    assert!(size_of::<ffi::SEncoderStatistics>() == size_of::<rust_types::SEncoderStatistics>());
    assert!(align_of::<ffi::SEncoderStatistics>() == align_of::<rust_types::SEncoderStatistics>());
    assert!(size_of::<ffi::SDecoderStatistics>() == size_of::<rust_types::SDecoderStatistics>());
    assert!(align_of::<ffi::SDecoderStatistics>() == align_of::<rust_types::SDecoderStatistics>());
    assert!(size_of::<ffi::SVuiSarInfo>() == size_of::<rust_types::SVuiSarInfo>());
    assert!(align_of::<ffi::SVuiSarInfo>() == align_of::<rust_types::SVuiSarInfo>());
    assert!(size_of::<ffi::SBitrateInfo>() == size_of::<rust_types::SBitrateInfo>());
    assert!(align_of::<ffi::SBitrateInfo>() == align_of::<rust_types::SBitrateInfo>());
    assert!(size_of::<ffi::SLTRRecoverRequest>() == size_of::<rust_types::SLTRRecoverRequest>());
    assert!(align_of::<ffi::SLTRRecoverRequest>() == align_of::<rust_types::SLTRRecoverRequest>());
    assert!(size_of::<ffi::SLTRMarkingFeedback>() == size_of::<rust_types::SLTRMarkingFeedback>());
    assert!(
        align_of::<ffi::SLTRMarkingFeedback>() == align_of::<rust_types::SLTRMarkingFeedback>()
    );
    assert!(size_of::<ffi::SLTRConfig>() == size_of::<rust_types::SLTRConfig>());
    assert!(align_of::<ffi::SLTRConfig>() == align_of::<rust_types::SLTRConfig>());
    assert!(size_of::<ffi::SProfileInfo>() == size_of::<rust_types::SProfileInfo>());
    assert!(align_of::<ffi::SProfileInfo>() == align_of::<rust_types::SProfileInfo>());
    assert!(size_of::<ffi::SLevelInfo>() == size_of::<rust_types::SLevelInfo>());
    assert!(align_of::<ffi::SLevelInfo>() == align_of::<rust_types::SLevelInfo>());
    assert!(size_of::<ffi::SDeliveryStatus>() == size_of::<rust_types::SDeliveryStatus>());
    assert!(align_of::<ffi::SDeliveryStatus>() == align_of::<rust_types::SDeliveryStatus>());
};

// ---------------------------------------------------------------------------
// Safe Conversions Between C++ Bridge Types (`ffi`) and Native Rust Types (`rust_types`)
// ---------------------------------------------------------------------------

impl From<rust_types::EUsageType> for ffi::EUsageType {
    fn from(v: rust_types::EUsageType) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::RC_MODES> for ffi::RC_MODES {
    fn from(v: rust_types::RC_MODES) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::SliceModeEnum> for ffi::SliceModeEnum {
    fn from(v: rust_types::SliceModeEnum) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::EProfileIdc> for ffi::EProfileIdc {
    fn from(v: rust_types::EProfileIdc) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::ELevelIdc> for ffi::ELevelIdc {
    fn from(v: rust_types::ELevelIdc) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::ESampleAspectRatio> for ffi::ESampleAspectRatio {
    fn from(v: rust_types::ESampleAspectRatio) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::ECOMPLEXITY_MODE> for ffi::ECOMPLEXITY_MODE {
    fn from(v: rust_types::ECOMPLEXITY_MODE) -> Self {
        Self { repr: v as i32 }
    }
}

impl From<rust_types::EParameterSetStrategy> for ffi::EParameterSetStrategy {
    fn from(v: rust_types::EParameterSetStrategy) -> Self {
        Self { repr: v as i32 }
    }
}

impl TryFrom<ffi::ENCODER_OPTION> for rust_types::ENCODER_OPTION {
    type Error = i32;

    fn try_from(v: ffi::ENCODER_OPTION) -> Result<Self, Self::Error> {
        Self::from_raw(v.repr).ok_or(CM_INIT_PARA_ERROR)
    }
}

impl TryFrom<ffi::DECODER_OPTION> for rust_types::DECODER_OPTION {
    type Error = i32;

    fn try_from(v: ffi::DECODER_OPTION) -> Result<Self, Self::Error> {
        Self::from_raw(v.repr).ok_or(CM_INIT_PARA_ERROR)
    }
}

impl From<rust_types::SSliceArgument> for ffi::SSliceArgument {
    fn from(v: rust_types::SSliceArgument) -> Self {
        Self {
            uiSliceMode: v.uiSliceMode.into(),
            uiSliceNum: v.uiSliceNum,
            uiSliceMbNum: v.uiSliceMbNum,
            uiSliceSizeConstraint: v.uiSliceSizeConstraint,
        }
    }
}

impl From<rust_types::SSpatialLayerConfig> for ffi::SSpatialLayerConfig {
    fn from(v: rust_types::SSpatialLayerConfig) -> Self {
        Self {
            iVideoWidth: v.iVideoWidth,
            iVideoHeight: v.iVideoHeight,
            fFrameRate: v.fFrameRate,
            iSpatialBitrate: v.iSpatialBitrate,
            iMaxSpatialBitrate: v.iMaxSpatialBitrate,
            uiProfileIdc: v.uiProfileIdc.into(),
            uiLevelIdc: v.uiLevelIdc.into(),
            iDLayerQp: v.iDLayerQp,
            sSliceArgument: v.sSliceArgument.into(),
            bVideoSignalTypePresent: v.bVideoSignalTypePresent,
            uiVideoFormat: v.uiVideoFormat,
            bFullRange: v.bFullRange,
            bColorDescriptionPresent: v.bColorDescriptionPresent,
            uiColorPrimaries: v.uiColorPrimaries,
            uiTransferCharacteristics: v.uiTransferCharacteristics,
            uiColorMatrix: v.uiColorMatrix,
            bAspectRatioPresent: v.bAspectRatioPresent,
            eAspectRatio: v.eAspectRatio.into(),
            sAspectRatioExtWidth: v.sAspectRatioExtWidth,
            sAspectRatioExtHeight: v.sAspectRatioExtHeight,
        }
    }
}

impl From<rust_types::SEncParamExt> for ffi::SEncParamExt {
    fn from(v: rust_types::SEncParamExt) -> Self {
        Self {
            iUsageType: v.iUsageType.into(),
            iPicWidth: v.iPicWidth,
            iPicHeight: v.iPicHeight,
            iTargetBitrate: v.iTargetBitrate,
            iRCMode: v.iRCMode.into(),
            fMaxFrameRate: v.fMaxFrameRate,
            iTemporalLayerNum: v.iTemporalLayerNum,
            iSpatialLayerNum: v.iSpatialLayerNum,
            sSpatialLayers: v.sSpatialLayers.map(Into::into),
            iComplexityMode: v.iComplexityMode.into(),
            uiIntraPeriod: v.uiIntraPeriod,
            iNumRefFrame: v.iNumRefFrame,
            eSpsPpsIdStrategy: v.eSpsPpsIdStrategy.into(),
            bPrefixNalAddingCtrl: v.bPrefixNalAddingCtrl,
            bEnableSSEI: v.bEnableSSEI,
            bSimulcastAVC: v.bSimulcastAVC,
            iPaddingFlag: v.iPaddingFlag,
            iEntropyCodingModeFlag: v.iEntropyCodingModeFlag,
            bEnableFrameSkip: v.bEnableFrameSkip,
            iMaxBitrate: v.iMaxBitrate,
            iMaxQp: v.iMaxQp,
            iMinQp: v.iMinQp,
            uiMaxNalSize: v.uiMaxNalSize,
            bEnableLongTermReference: v.bEnableLongTermReference,
            iLTRRefNum: v.iLTRRefNum,
            iLtrMarkPeriod: v.iLtrMarkPeriod,
            iMultipleThreadIdc: v.iMultipleThreadIdc,
            bUseLoadBalancing: v.bUseLoadBalancing,
            iLoopFilterDisableIdc: v.iLoopFilterDisableIdc,
            iLoopFilterAlphaC0Offset: v.iLoopFilterAlphaC0Offset,
            iLoopFilterBetaOffset: v.iLoopFilterBetaOffset,
            bEnableDenoise: v.bEnableDenoise,
            bEnableBackgroundDetection: v.bEnableBackgroundDetection,
            bEnableAdaptiveQuant: v.bEnableAdaptiveQuant,
            bEnableFrameCroppingFlag: v.bEnableFrameCroppingFlag,
            bEnableSceneChangeDetect: v.bEnableSceneChangeDetect,
            bIsLosslessLink: v.bIsLosslessLink,
            bFixRCOverShoot: v.bFixRCOverShoot,
            iIdrBitrateRatio: v.iIdrBitrateRatio,
            bPsnrY: v.bPsnrY,
            bPsnrU: v.bPsnrU,
            bPsnrV: v.bPsnrV,
        }
    }
}

impl From<rust_types::OpenH264Version> for ffi::OpenH264Version {
    fn from(v: rust_types::OpenH264Version) -> Self {
        Self {
            uMajor: v.uMajor,
            uMinor: v.uMinor,
            uRevision: v.uRevision,
            uReserved: v.uReserved,
        }
    }
}

impl From<rust_types::SDecoderCapability> for ffi::SDecoderCapability {
    fn from(v: rust_types::SDecoderCapability) -> Self {
        Self {
            iProfileIdc: v.iProfileIdc,
            iProfileIop: v.iProfileIop,
            iLevelIdc: v.iLevelIdc,
            iMaxMbps: v.iMaxMbps,
            iMaxFs: v.iMaxFs,
            iMaxCpb: v.iMaxCpb,
            iMaxDpb: v.iMaxDpb,
            iMaxBr: v.iMaxBr,
            bRedPicCap: v.bRedPicCap,
        }
    }
}

#[cfg(all(test, panic = "unwind"))]
thread_local! {
    /// Covering-test hook for [`abi_guard!`], compiled only under `cfg(all(test, panic = "unwind"))`.
    static PANIC_PROBE: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

#[cfg(all(test, panic = "unwind"))]
const PROBE_DECODE_FRAME2: u32 = 1;
#[cfg(all(test, panic = "unwind"))]
const PROBE_ENCODE_FRAME: u32 = 2;

macro_rules! panic_probe {
    ($which:expr) => {
        #[cfg(all(test, panic = "unwind"))]
        if PANIC_PROBE.with(|p| p.get()) == $which {
            panic!("abi_guard covering test: a deliberate panic inside the guarded body");
        }
    };
}

/// Opaque type representing `void` pointer payloads across the `cxx` FFI boundary.
#[repr(C)]
pub struct c_void {
    _priv: [u8; 0],
}

/// H.264 / SVC Encoder instance exposed to C++ via `cxx` (`openh264rs::ISVCEncoder`).
pub struct ISVCEncoder {
    pub(crate) inner: Encoder,
}

impl ISVCEncoder {
    #[inline]
    fn log_ctx(&self) -> Option<crate::common::wels_trace::SLogContext> {
        Some(self.inner.0.m_pWelsTrace.log_context())
    }

    #[allow(unsafe_code)]
    pub unsafe fn initialize(&mut self, param: *const ffi::SEncParamBase) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::Initialize", log, CM_INIT_PARA_ERROR, {
            let param_opt =
                (!param.is_null()).then(|| unsafe { read_sanitized_enc_param_base(param.cast()) });
            self.inner.0.Initialize(param_opt.as_ref())
        })
    }

    #[allow(unsafe_code)]
    pub unsafe fn initialize_ext(&mut self, param: *const ffi::SEncParamExt) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::InitializeExt", log, CM_INIT_PARA_ERROR, {
            let param_opt =
                (!param.is_null()).then(|| unsafe { read_sanitized_enc_param_ext(param.cast()) });
            self.inner.0.InitializeExt(param_opt.as_ref())
        })
    }

    #[allow(unsafe_code)]
    pub unsafe fn get_default_params(&mut self, param: *mut ffi::SEncParamExt) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::GetDefaultParams", log, CM_UNKNOWN_REASON, {
            if param.is_null() {
                return CM_INIT_PARA_ERROR;
            }
            let mut rust_param = rust_types::SEncParamExt::default();
            let rc = self.inner.default_params(&mut rust_param);
            // `param` is a pure out-parameter that may arrive uninitialized from C++
            // (and contains `bool` fields), so write directly without forming `&mut`.
            unsafe { param.write(rust_param.into()) };
            rc
        })
    }

    pub fn uninitialize(&mut self) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::Uninitialize", log, CM_UNKNOWN_REASON, {
            self.inner.uninitialize()
        })
    }

    #[allow(unsafe_code)]
    pub unsafe fn encode_frame(
        &mut self,
        src_pic: *const ffi::SSourcePicture,
        bs_info: *mut ffi::SFrameBSInfo,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::EncodeFrame", log, CM_UNKNOWN_REASON, {
            panic_probe!(PROBE_ENCODE_FRAME);
            if src_pic.is_null() || bs_info.is_null() {
                return CM_INIT_PARA_ERROR;
            }
            let rust_src = unsafe { read_sanitized_source_picture(src_pic.cast()) };
            let src_pic = unsafe { rust_src.as_source_picture() };
            // `bs_info` is a pure out-parameter and may arrive uninitialized from C++.
            // Zeroing all bytes establishes a valid `rust_types::SFrameBSInfo`
            // (`EVideoFrameType::videoFrameTypeInvalid == 0`) without reading uninit memory.
            unsafe { ptr::write_bytes(bs_info, 0, 1) };
            let bs_mut = unsafe { &mut *bs_info.cast::<rust_types::SFrameBSInfo>() };
            self.inner.encode_frame_prezeroed(&src_pic, bs_mut)
        })
    }

    #[allow(unsafe_code)]
    pub unsafe fn encode_parameter_sets(&mut self, bs_info: *mut ffi::SFrameBSInfo) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCEncoder::EncodeParameterSets",
            log,
            CM_UNKNOWN_REASON,
            {
                if bs_info.is_null() {
                    return CM_INIT_PARA_ERROR;
                }
                // Pure out-parameter; zero before forming `&mut rust_types::SFrameBSInfo`.
                unsafe { ptr::write_bytes(bs_info, 0, 1) };
                let bs_mut = unsafe { &mut *bs_info.cast::<rust_types::SFrameBSInfo>() };
                self.inner.encode_parameter_sets_prezeroed(bs_mut)
            }
        )
    }

    pub fn force_intra_frame(&mut self, idr: bool, layer_id: i32) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::ForceIntraFrame", log, CM_UNKNOWN_REASON, {
            self.inner.force_intra_frame(idr, layer_id)
        })
    }

    #[allow(unsafe_code)]
    pub unsafe fn set_option(
        &mut self,
        option_id: ffi::ENCODER_OPTION,
        option: *mut c_void,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::SetOption", log, CM_UNKNOWN_REASON, {
            let Ok(option_id) = rust_types::ENCODER_OPTION::try_from(option_id) else {
                return CM_INIT_PARA_ERROR;
            };
            unsafe {
                self.inner
                    .set_option_raw(option_id, option as *mut std::ffi::c_void)
            }
        })
    }

    #[allow(unsafe_code)]
    pub unsafe fn get_option(
        &mut self,
        option_id: ffi::ENCODER_OPTION,
        option: *mut c_void,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!("ISVCEncoder::GetOption", log, CM_UNKNOWN_REASON, {
            let Ok(option_id) = rust_types::ENCODER_OPTION::try_from(option_id) else {
                return CM_INIT_PARA_ERROR;
            };
            unsafe {
                self.inner
                    .get_option_raw(option_id, option as *mut std::ffi::c_void)
            }
        })
    }
}

#[allow(unsafe_code)]
pub unsafe fn wels_create_svc_encoder(pp_encoder: *mut *mut ISVCEncoder) -> i32 {
    abi_guard!("WelsCreateSVCEncoder", None, CM_MALLOC_MEM_ERROR, {
        if pp_encoder.is_null() {
            return CM_INIT_PARA_ERROR;
        }
        let mut enc = Box::new(ISVCEncoder {
            inner: Encoder::new(),
        });
        let addr = (&*enc as *const ISVCEncoder) as usize;
        enc.inner.0.m_pWelsTrace.SetCodecInstance(addr);
        unsafe {
            *pp_encoder = Box::into_raw(enc);
        }
        CM_RESULT_SUCCESS
    })
}

#[allow(unsafe_code)]
pub unsafe fn wels_destroy_svc_encoder(p_encoder: *mut ISVCEncoder) {
    let Some(enc_ref) = (unsafe { p_encoder.as_ref() }) else {
        return;
    };
    let log = enc_ref.log_ctx();
    abi_guard!("WelsDestroySVCEncoder", log, (), {
        unsafe {
            drop(Box::from_raw(p_encoder));
        }
    })
}

/// H.264 / SVC Decoder instance exposed to C++ via `cxx` (`openh264rs::ISVCDecoder`).
pub struct ISVCDecoder {
    pub(crate) core: Decoder,
}

#[allow(unsafe_code)]
impl ISVCDecoder {
    #[inline]
    fn log_ctx(&self) -> Option<crate::common::wels_trace::SLogContext> {
        Some(self.core.trace.log_context())
    }

    pub unsafe fn initialize(&mut self, param: *const ffi::SDecodingParam) -> isize {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::Initialize",
            log,
            CM_INIT_PARA_ERROR as isize,
            {
                if param.is_null() {
                    return self.core.report_init_null_param() as isize;
                }
                let rust_param = unsafe { read_sanitized_decoding_param(param.cast()) };
                self.core.initialize(&rust_param) as isize
            }
        )
    }

    pub unsafe fn uninitialize(&mut self) -> isize {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::Uninitialize",
            log,
            CM_INIT_PARA_ERROR as isize,
            { self.core.uninitialize() as isize }
        )
    }

    pub unsafe fn decode_frame(
        &mut self,
        src: *const u8,
        src_len: i32,
        dst: *mut *mut u8,
        stride: *mut i32,
        width: *mut i32,
        height: *mut i32,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::DecodeFrame",
            log,
            DECODING_STATE::dsBitstreamError.0,
            {
                let mut buf_info = ffi::SBufferInfo::default();
                let state = unsafe { self.decode_frame2(src, src_len, dst, &mut buf_info) };
                if buf_info.iBufferStatus != 1 {
                    return state;
                }
                let sys = &buf_info.UsrData.sSystemBuffer;
                // `stride`, `width`, and `height` are pure out-parameters and may arrive
                // uninitialized from C++.
                if !stride.is_null() {
                    unsafe {
                        stride.write(sys.iStride[0]);
                        stride.add(1).write(sys.iStride[1]);
                    }
                }
                if !width.is_null() {
                    unsafe { width.write(sys.iWidth) };
                }
                if !height.is_null() {
                    unsafe { height.write(sys.iHeight) };
                }
                state
            }
        )
    }

    pub unsafe fn decode_frame_no_delay(
        &mut self,
        src: *const u8,
        src_len: i32,
        dst: *mut *mut u8,
        dst_info: *mut ffi::SBufferInfo,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::DecodeFrameNoDelay",
            log,
            DECODING_STATE::dsBitstreamError.0,
            {
                let src_slice: Option<&[u8]> = if src.is_null() || src_len <= 0 {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts(src, src_len as usize) })
                };
                if dst.is_null() || dst_info.is_null() {
                    return DECODING_STATE::dsInitialOptExpected.0;
                }
                if !self.core.has_ctx() {
                    return DECODING_STATE::dsInitialOptExpected.0;
                }
                // `dst` is pure out, and C++ callers may initialize only
                // `dst_info->uiInBsTimeStamp` before calling `DecodeFrameNoDelay`. Stage
                // into initialized locals so we never form `&mut` over uninitialized memory.
                let mut dst_planes = [ptr::null(); 3];
                let mut info = rust_types::SBufferInfo {
                    uiInBsTimeStamp: unsafe { ptr::addr_of!((*dst_info).uiInBsTimeStamp).read() },
                    ..rust_types::SBufferInfo::default()
                };
                let rc = self
                    .core
                    .decode_no_delay_raw(src_slice, &mut dst_planes, &mut info)
                    .0;
                unsafe {
                    // C++ OpenH264 ABI uses `unsigned char**` / `*mut u8`, though
                    // pointed-to decoded buffers are read-only internal decoder planes.
                    dst.cast::<[*mut u8; 3]>()
                        .write(dst_planes.map(|p| p.cast_mut()));
                    dst_info.cast::<rust_types::SBufferInfo>().write(info);
                }
                rc
            }
        )
    }

    pub unsafe fn decode_frame2(
        &mut self,
        src: *const u8,
        src_len: i32,
        dst: *mut *mut u8,
        dst_info: *mut ffi::SBufferInfo,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::DecodeFrame2",
            log,
            DECODING_STATE::dsBitstreamError.0,
            {
                panic_probe!(PROBE_DECODE_FRAME2);
                let src_slice: Option<&[u8]> = if src.is_null() || src_len <= 0 {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts(src, src_len as usize) })
                };
                if dst.is_null() || dst_info.is_null() {
                    return DECODING_STATE::dsInitialOptExpected.0;
                }
                if !self.core.has_ctx() {
                    return DECODING_STATE::dsInitialOptExpected.0;
                }
                // `dst` is pure out, and C++ callers may initialize only
                // `dst_info->uiInBsTimeStamp` before calling `DecodeFrame2`. Stage into
                // initialized locals so we never form `&mut` over uninitialized memory.
                let mut dst_planes = [ptr::null(); 3];
                let mut info = rust_types::SBufferInfo {
                    uiInBsTimeStamp: unsafe { ptr::addr_of!((*dst_info).uiInBsTimeStamp).read() },
                    ..rust_types::SBufferInfo::default()
                };
                let rc = self
                    .core
                    .decode_raw(src_slice, &mut dst_planes, &mut info)
                    .0;
                unsafe {
                    // C++ OpenH264 ABI uses `unsigned char**` / `*mut u8`, though
                    // pointed-to decoded buffers are read-only internal decoder planes.
                    dst.cast::<[*mut u8; 3]>()
                        .write(dst_planes.map(|p| p.cast_mut()));
                    dst_info.cast::<rust_types::SBufferInfo>().write(info);
                }
                rc
            }
        )
    }

    pub unsafe fn flush_frame(
        &mut self,
        dst: *mut *mut u8,
        dst_info: *mut ffi::SBufferInfo,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::FlushFrame",
            log,
            DECODING_STATE::dsBitstreamError.0,
            {
                if dst.is_null() || dst_info.is_null() {
                    return DECODING_STATE::dsErrorFree.0;
                }
                // Upstream `FlushFrame` treats both `dst` and `dst_info` as pure
                // out-parameters; stage into initialized locals and write via `ptr::write`.
                let mut dst_planes = [ptr::null(); 3];
                let mut info = rust_types::SBufferInfo::default();
                let rc = self.core.flush_raw(&mut dst_planes, &mut info).0;
                unsafe {
                    // C++ OpenH264 ABI uses `unsigned char**` / `*mut u8`, though
                    // pointed-to decoded buffers are read-only internal decoder planes.
                    dst.cast::<[*mut u8; 3]>()
                        .write(dst_planes.map(|p| p.cast_mut()));
                    dst_info.cast::<rust_types::SBufferInfo>().write(info);
                }
                rc
            }
        )
    }

    pub unsafe fn decode_parser(
        &mut self,
        src: *const u8,
        src_len: i32,
        dst_info: *mut ffi::SParserBsInfo,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::DecodeParser",
            log,
            DECODING_STATE::dsBitstreamError.0,
            {
                let src_slice: Option<&[u8]> = if src.is_null() || src_len <= 0 {
                    None
                } else {
                    Some(unsafe { std::slice::from_raw_parts(src, src_len as usize) })
                };
                if dst_info.is_null() {
                    return DECODING_STATE::dsInitialOptExpected.0;
                }
                // Only `uiInBsTimeStamp` is read as input when parse-only decoding runs;
                // stage into an initialized local and write back via `ptr::write`.
                let mut info = rust_types::SParserBsInfo::default();
                if self.core.is_parse_only() {
                    info.uiInBsTimeStamp =
                        unsafe { ptr::addr_of!((*dst_info).uiInBsTimeStamp).read() };
                }
                let rc = self.core.decode_parser(src_slice, &mut info).0;
                unsafe { dst_info.cast::<rust_types::SParserBsInfo>().write(info) };
                rc
            }
        )
    }

    pub unsafe fn decode_frame_ex(
        &mut self,
        _src: *const u8,
        _src_len: i32,
        _dst: *mut u8,
        _dst_stride: i32,
        _dst_len: *mut i32,
        _width: *mut i32,
        _height: *mut i32,
        _color_format: *mut i32,
    ) -> i32 {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::DecodeFrameEx",
            log,
            DECODING_STATE::dsBitstreamError.0,
            { DECODING_STATE::dsErrorFree.0 }
        )
    }

    pub unsafe fn set_option(
        &mut self,
        option_id: ffi::DECODER_OPTION,
        option: *mut c_void,
    ) -> isize {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::SetOption",
            log,
            CM_INIT_PARA_ERROR as isize,
            {
                let Ok(option_id) = rust_types::DECODER_OPTION::try_from(option_id) else {
                    return CM_INIT_PARA_ERROR as isize;
                };
                unsafe {
                    self.core
                        .set_option_raw(option_id as i32, option as *mut std::ffi::c_void)
                        as isize
                }
            }
        )
    }

    pub unsafe fn get_option(
        &mut self,
        option_id: ffi::DECODER_OPTION,
        option: *mut c_void,
    ) -> isize {
        let log = self.log_ctx();
        abi_guard!(
            "ISVCDecoder::GetOption",
            log,
            CM_INIT_PARA_ERROR as isize,
            {
                let Ok(option_id) = rust_types::DECODER_OPTION::try_from(option_id) else {
                    return CM_INIT_PARA_ERROR as isize;
                };
                unsafe {
                    self.core
                        .get_option_raw(option_id as i32, option as *mut std::ffi::c_void)
                        as isize
                }
            }
        )
    }
}

#[allow(unsafe_code)]
pub unsafe fn wels_create_decoder(pp_decoder: *mut *mut ISVCDecoder) -> isize {
    abi_guard!("WelsCreateDecoder", None, CM_MALLOC_MEM_ERROR as isize, {
        if pp_decoder.is_null() {
            return CM_INIT_PARA_ERROR as isize;
        }
        let mut dec = Box::new(ISVCDecoder {
            core: Decoder::new(),
        });
        let addr = (&*dec as *const ISVCDecoder) as usize;
        dec.core.trace.SetCodecInstance(addr);
        dec.core
            .trace
            .SetTraceLevel(crate::common::wels_trace::WELS_LOG_ERROR as u32);
        unsafe {
            *pp_decoder = Box::into_raw(dec);
        }
        CM_RESULT_SUCCESS as isize
    })
}

#[allow(unsafe_code)]
pub unsafe fn wels_destroy_decoder(p_decoder: *mut ISVCDecoder) {
    let Some(dec_ref) = (unsafe { p_decoder.as_ref() }) else {
        return;
    };
    let log = dec_ref.log_ctx();
    abi_guard!("WelsDestroyDecoder", log, (), {
        let mut dec = unsafe { Box::from_raw(p_decoder) };
        dec.core.uninitialize();
    })
}

#[allow(unsafe_code)]
pub unsafe fn wels_get_decoder_capability(p_dec_capability: *mut ffi::SDecoderCapability) -> i32 {
    abi_guard!("WelsGetDecoderCapability", None, CM_INIT_PARA_ERROR, {
        if p_dec_capability.is_null() {
            return CM_INIT_PARA_ERROR;
        }
        // Pure out-parameter (contains `bRedPicCap: bool`); write without forming `&mut`.
        unsafe { p_dec_capability.write(Decoder::capability().into()) };
        CM_RESULT_SUCCESS
    })
}

pub fn wels_get_codec_version() -> ffi::OpenH264Version {
    crate::api::version::G_ST_CODEC_VERSION.into()
}

#[allow(unsafe_code)]
pub unsafe fn wels_get_codec_version_ex(p_version: *mut ffi::OpenH264Version) {
    if !p_version.is_null() {
        unsafe { p_version.write(crate::api::version::G_ST_CODEC_VERSION.into()) };
    }
}

#[allow(unsafe_code)]
#[cxx::bridge(namespace = "openh264rs")]
pub mod ffi {
    /// Return codes (`CM_RETURN`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum CM_RETURN {
        cmResultSuccess = 0,
        cmInitParaError = 1,
        cmUnknownReason = 2,
        cmMallocMemeError = 3,
        cmInitExpected = 4,
        cmUnsupportedData = 5,
    }

    /// Video format types (`EVideoFormatType`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum EVideoFormatType {
        videoFormatRGB = 1,
        videoFormatRGBA = 2,
        videoFormatRGB555 = 3,
        videoFormatRGB565 = 4,
        videoFormatBGR = 5,
        videoFormatBGRA = 6,
        videoFormatABGR = 7,
        videoFormatARGB = 8,
        videoFormatYUY2 = 20,
        videoFormatYVYU = 21,
        videoFormatUYVY = 22,
        videoFormatI420 = 23,
        videoFormatYV12 = 24,
        videoFormatInternal = 25,
        videoFormatNV12 = 26,
        videoFormatVFlip = -0x80000000,
    }

    /// Video frame types (`EVideoFrameType`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum EVideoFrameType {
        videoFrameTypeInvalid = 0,
        videoFrameTypeIDR = 1,
        videoFrameTypeI = 2,
        videoFrameTypeP = 3,
        videoFrameTypeSkip = 4,
        videoFrameTypeIPMixed = 5,
    }

    /// Decoding state bitmask flags (`DECODING_STATE`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum DECODING_STATE {
        dsErrorFree = 0x00,
        dsFramePending = 0x01,
        dsRefLost = 0x02,
        dsBitstreamError = 0x04,
        dsDepLayerLost = 0x08,
        dsNoParamSets = 0x10,
        dsDataErrorConcealed = 0x20,
        dsRefListNullPtrs = 0x40,
        dsInvalidArgument = 0x1000,
        dsInitialOptExpected = 0x2000,
        dsOutOfMemory = 0x4000,
        dsDstBufNeedExpan = 0x8000,
    }

    /// Trace log levels (`WelsLogLevel`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum WelsLogLevel {
        WELS_LOG_QUIET = 0x00,
        WELS_LOG_ERROR = 0x01,
        WELS_LOG_WARNING = 0x02,
        WELS_LOG_INFO = 0x04,
        WELS_LOG_DEBUG = 0x08,
        WELS_LOG_DETAIL = 0x10,
    }

    /// Encoder option identifiers (`ENCODER_OPTION`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum ENCODER_OPTION {
        ENCODER_OPTION_DATAFORMAT = 0,
        ENCODER_OPTION_IDR_INTERVAL = 1,
        ENCODER_OPTION_SVC_ENCODE_PARAM_BASE = 2,
        ENCODER_OPTION_SVC_ENCODE_PARAM_EXT = 3,
        ENCODER_OPTION_FRAME_RATE = 4,
        ENCODER_OPTION_BITRATE = 5,
        ENCODER_OPTION_MAX_BITRATE = 6,
        ENCODER_OPTION_INTER_SPATIAL_PRED = 7,
        ENCODER_OPTION_RC_MODE = 8,
        ENCODER_OPTION_RC_FRAME_SKIP = 9,
        ENCODER_PADDING_PADDING = 10,
        ENCODER_OPTION_PROFILE = 11,
        ENCODER_OPTION_LEVEL = 12,
        ENCODER_OPTION_NUMBER_REF = 13,
        ENCODER_OPTION_DELIVERY_STATUS = 14,
        ENCODER_LTR_RECOVERY_REQUEST = 15,
        ENCODER_LTR_MARKING_FEEDBACK = 16,
        ENCODER_LTR_MARKING_PERIOD = 17,
        ENCODER_OPTION_LTR = 18,
        ENCODER_OPTION_COMPLEXITY = 19,
        ENCODER_OPTION_ENABLE_SSEI = 20,
        ENCODER_OPTION_ENABLE_PREFIX_NAL_ADDING = 21,
        ENCODER_OPTION_SPS_PPS_ID_STRATEGY = 22,
        ENCODER_OPTION_CURRENT_PATH = 23,
        ENCODER_OPTION_DUMP_FILE = 24,
        ENCODER_OPTION_TRACE_LEVEL = 25,
        ENCODER_OPTION_TRACE_CALLBACK = 26,
        ENCODER_OPTION_TRACE_CALLBACK_CONTEXT = 27,
        ENCODER_OPTION_GET_STATISTICS = 28,
        ENCODER_OPTION_STATISTICS_LOG_INTERVAL = 29,
        ENCODER_OPTION_IS_LOSSLESS_LINK = 30,
        ENCODER_OPTION_BITS_VARY_PERCENTAGE = 31,
    }

    /// Decoder option identifiers (`DECODER_OPTION`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum DECODER_OPTION {
        DECODER_OPTION_END_OF_STREAM = 1,
        DECODER_OPTION_VCL_NAL = 2,
        DECODER_OPTION_TEMPORAL_ID = 3,
        DECODER_OPTION_FRAME_NUM = 4,
        DECODER_OPTION_IDR_PIC_ID = 5,
        DECODER_OPTION_LTR_MARKING_FLAG = 6,
        DECODER_OPTION_LTR_MARKED_FRAME_NUM = 7,
        DECODER_OPTION_ERROR_CON_IDC = 8,
        DECODER_OPTION_TRACE_LEVEL = 9,
        DECODER_OPTION_TRACE_CALLBACK = 10,
        DECODER_OPTION_TRACE_CALLBACK_CONTEXT = 11,
        DECODER_OPTION_GET_STATISTICS = 12,
        DECODER_OPTION_GET_SAR_INFO = 13,
        DECODER_OPTION_PROFILE = 14,
        DECODER_OPTION_LEVEL = 15,
        DECODER_OPTION_STATISTICS_LOG_INTERVAL = 16,
        DECODER_OPTION_IS_REF_PIC = 17,
        DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER = 18,
        /// Configures worker threads (`<= 1`: synchronous ST; `>= 2`: frame-pipelined MT
        /// clamped to `min(GetCPUCount(), 8)`, with up to `N - 1` frames of pipeline latency).
        DECODER_OPTION_NUM_OF_THREADS = 19,
    }

    /// Error concealment modes (`ERROR_CON_IDC`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum ERROR_CON_IDC {
        ERROR_CON_DISABLE = 0,
        ERROR_CON_FRAME_COPY = 1,
        ERROR_CON_SLICE_COPY = 2,
        ERROR_CON_FRAME_COPY_CROSS_IDR = 3,
        ERROR_CON_SLICE_COPY_CROSS_IDR = 4,
        ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE = 5,
        ERROR_CON_SLICE_MV_COPY_CROSS_IDR = 6,
        ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE = 7,
    }

    /// Video bitstream type (`VIDEO_BITSTREAM_TYPE`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum VIDEO_BITSTREAM_TYPE {
        VIDEO_BITSTREAM_AVC = 0,
        VIDEO_BITSTREAM_SVC = 1,
    }

    /// Rate control modes (`RC_MODES`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum RC_MODES {
        RC_OFF_MODE = -1,
        RC_QUALITY_MODE = 0,
        RC_BITRATE_MODE = 1,
        RC_BUFFERBASED_MODE = 2,
        RC_TIMESTAMP_MODE = 3,
        RC_BITRATE_MODE_POST_SKIP = 4,
    }

    /// Profile IDC enumeration (`EProfileIdc`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum EProfileIdc {
        PRO_UNKNOWN = 0,
        PRO_BASELINE = 66,
        PRO_MAIN = 77,
        PRO_EXTENDED = 88,
        PRO_HIGH = 100,
        PRO_HIGH10 = 110,
        PRO_HIGH422 = 122,
        PRO_HIGH444 = 144,
        PRO_CAVLC444 = 244,
        PRO_SCALABLE_BASELINE = 83,
        PRO_SCALABLE_HIGH = 86,
    }

    /// Level IDC enumeration (`ELevelIdc`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum ELevelIdc {
        LEVEL_UNKNOWN = 0,
        LEVEL_1_0 = 10,
        LEVEL_1_B = 9,
        LEVEL_1_1 = 11,
        LEVEL_1_2 = 12,
        LEVEL_1_3 = 13,
        LEVEL_2_0 = 20,
        LEVEL_2_1 = 21,
        LEVEL_2_2 = 22,
        LEVEL_3_0 = 30,
        LEVEL_3_1 = 31,
        LEVEL_3_2 = 32,
        LEVEL_4_0 = 40,
        LEVEL_4_1 = 41,
        LEVEL_4_2 = 42,
        LEVEL_5_0 = 50,
        LEVEL_5_1 = 51,
        LEVEL_5_2 = 52,
    }

    /// Slicing modes (`SliceModeEnum`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum SliceModeEnum {
        SM_SINGLE_SLICE = 0,
        SM_FIXEDSLCNUM_SLICE = 1,
        SM_RASTER_SLICE = 2,
        SM_SIZELIMITED_SLICE = 3,
        SM_RESERVED = 4,
    }

    /// Sample aspect ratio (`ESampleAspectRatio`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum ESampleAspectRatio {
        ASP_UNSPECIFIED = 0,
        ASP_1x1 = 1,
        ASP_12x11 = 2,
        ASP_10x11 = 3,
        ASP_16x11 = 4,
        ASP_40x33 = 5,
        ASP_24x11 = 6,
        ASP_20x11 = 7,
        ASP_32x11 = 8,
        ASP_80x33 = 9,
        ASP_18x11 = 10,
        ASP_15x11 = 11,
        ASP_64x33 = 12,
        ASP_160x99 = 13,
        ASP_EXT_SAR = 255,
    }

    /// Encoder application scenario / usage type (`EUsageType`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum EUsageType {
        CAMERA_VIDEO_REAL_TIME = 0,
        SCREEN_CONTENT_REAL_TIME = 1,
        CAMERA_VIDEO_NON_REAL_TIME = 2,
        SCREEN_CONTENT_NON_REAL_TIME = 3,
        INPUT_CONTENT_TYPE_ALL = 4,
    }

    /// Encoder complexity modes (`ECOMPLEXITY_MODE`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum ECOMPLEXITY_MODE {
        LOW_COMPLEXITY = 0,
        MEDIUM_COMPLEXITY = 1,
        HIGH_COMPLEXITY = 2,
    }

    /// Parameter set strategy (`EParameterSetStrategy`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum EParameterSetStrategy {
        CONSTANT_ID = 0,
        INCREASING_ID = 0x01,
        SPS_LISTING = 0x02,
        SPS_LISTING_AND_PPS_INCREASING = 0x03,
        SPS_PPS_LISTING = 0x06,
    }

    /// Spatial layer index (`LAYER_NUM`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum LAYER_NUM {
        SPATIAL_LAYER_0 = 0,
        SPATIAL_LAYER_1 = 1,
        SPATIAL_LAYER_2 = 2,
        SPATIAL_LAYER_3 = 3,
        SPATIAL_LAYER_ALL = 4,
    }

    /// Keyframe / LTR request and feedback types (`KEY_FRAME_REQUEST_TYPE`).
    #[repr(i32)]
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub enum KEY_FRAME_REQUEST_TYPE {
        NO_RECOVERY_REQUSET = 0,
        LTR_RECOVERY_REQUEST = 1,
        IDR_RECOVERY_REQUEST = 2,
        NO_LTR_MARKING_FEEDBACK = 3,
        LTR_MARKING_SUCCESS = 4,
        LTR_MARKING_FAILED = 5,
    }

    /// OpenH264 version record (`OpenH264Version`).
    #[derive(Debug, Copy, Clone, PartialEq, Eq)]
    pub struct OpenH264Version {
        pub uMajor: u32,
        pub uMinor: u32,
        pub uRevision: u32,
        pub uReserved: u32,
    }

    /// Slice configuration (`SSliceArgument`).
    #[derive(Debug, Copy, Clone)]
    pub struct SSliceArgument {
        pub uiSliceMode: SliceModeEnum,
        pub uiSliceNum: u32,
        pub uiSliceMbNum: [u32; 35],
        pub uiSliceSizeConstraint: u32,
    }

    /// Spatial layer configuration (`SSpatialLayerConfig`).
    #[derive(Debug, Copy, Clone)]
    pub struct SSpatialLayerConfig {
        pub iVideoWidth: i32,
        pub iVideoHeight: i32,
        pub fFrameRate: f32,
        pub iSpatialBitrate: i32,
        pub iMaxSpatialBitrate: i32,
        pub uiProfileIdc: EProfileIdc,
        pub uiLevelIdc: ELevelIdc,
        pub iDLayerQp: i32,

        pub sSliceArgument: SSliceArgument,

        pub bVideoSignalTypePresent: bool,
        pub uiVideoFormat: u8,
        pub bFullRange: bool,
        pub bColorDescriptionPresent: bool,
        pub uiColorPrimaries: u8,
        pub uiTransferCharacteristics: u8,
        pub uiColorMatrix: u8,

        pub bAspectRatioPresent: bool,
        pub eAspectRatio: ESampleAspectRatio,
        pub sAspectRatioExtWidth: u16,
        pub sAspectRatioExtHeight: u16,
    }

    /// Basic encoder parameters (`SEncParamBase`).
    #[derive(Debug, Copy, Clone)]
    pub struct SEncParamBase {
        pub iUsageType: EUsageType,
        pub iPicWidth: i32,
        pub iPicHeight: i32,
        pub iTargetBitrate: i32,
        pub iRCMode: RC_MODES,
        pub fMaxFrameRate: f32,
    }

    /// Extended encoder parameters (`SEncParamExt`).
    #[derive(Debug, Copy, Clone)]
    pub struct SEncParamExt {
        pub iUsageType: EUsageType,
        pub iPicWidth: i32,
        pub iPicHeight: i32,
        pub iTargetBitrate: i32,
        pub iRCMode: RC_MODES,
        pub fMaxFrameRate: f32,

        pub iTemporalLayerNum: i32,
        pub iSpatialLayerNum: i32,
        pub sSpatialLayers: [SSpatialLayerConfig; 4],

        pub iComplexityMode: ECOMPLEXITY_MODE,
        pub uiIntraPeriod: u32,
        pub iNumRefFrame: i32,
        pub eSpsPpsIdStrategy: EParameterSetStrategy,
        pub bPrefixNalAddingCtrl: bool,
        pub bEnableSSEI: bool,
        pub bSimulcastAVC: bool,
        pub iPaddingFlag: i32,
        pub iEntropyCodingModeFlag: i32,

        pub bEnableFrameSkip: bool,
        pub iMaxBitrate: i32,
        pub iMaxQp: i32,
        pub iMinQp: i32,
        pub uiMaxNalSize: u32,

        pub bEnableLongTermReference: bool,
        pub iLTRRefNum: i32,
        pub iLtrMarkPeriod: u32,

        pub iMultipleThreadIdc: u16,
        pub bUseLoadBalancing: bool,

        pub iLoopFilterDisableIdc: i32,
        pub iLoopFilterAlphaC0Offset: i32,
        pub iLoopFilterBetaOffset: i32,

        pub bEnableDenoise: bool,
        pub bEnableBackgroundDetection: bool,
        pub bEnableAdaptiveQuant: bool,
        pub bEnableFrameCroppingFlag: bool,
        pub bEnableSceneChangeDetect: bool,

        pub bIsLosslessLink: bool,
        pub bFixRCOverShoot: bool,
        pub iIdrBitrateRatio: i32,
        pub bPsnrY: bool,
        pub bPsnrU: bool,
        pub bPsnrV: bool,
    }

    /// Uncompressed input picture (`SSourcePicture`).
    #[derive(Debug, Copy, Clone)]
    pub struct SSourcePicture {
        pub iColorFormat: i32,
        pub iStride: [i32; 4],
        pub pData: [*mut u8; 4],
        pub iPicWidth: i32,
        pub iPicHeight: i32,
        pub uiTimeStamp: i64,
        pub bPsnrY: bool,
        pub bPsnrU: bool,
        pub bPsnrV: bool,
    }

    /// Bitstream layer output descriptor (`SLayerBSInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SLayerBSInfo {
        pub uiTemporalId: u8,
        pub uiSpatialId: u8,
        pub uiQualityId: u8,
        pub eFrameType: EVideoFrameType,
        pub uiLayerType: u8,
        pub iSubSeqId: i32,
        pub iNalCount: i32,
        pub pNalLengthInByte: *mut i32,
        pub pBsBuf: *mut u8,
        pub rPsnr: [f32; 3],
    }

    /// Bitstream frame output descriptor (`SFrameBSInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SFrameBSInfo {
        pub iLayerNum: i32,
        pub sLayerInfo: [SLayerBSInfo; 128],
        pub eFrameType: EVideoFrameType,
        pub iFrameSizeInBytes: i32,
        pub uiTimeStamp: i64,
    }

    /// Video bitstream property descriptor (`SVideoProperty`).
    #[derive(Debug, Copy, Clone)]
    pub struct SVideoProperty {
        pub size: u32,
        pub eVideoBsType: VIDEO_BITSTREAM_TYPE,
    }

    /// Decoder initialization parameters (`SDecodingParam`).
    #[derive(Debug, Copy, Clone)]
    pub struct SDecodingParam {
        pub pFileNameRestructed: *mut c_char,
        pub uiCpuLoad: u32,
        pub uiTargetDqLayer: u8,
        pub eEcActiveIdc: ERROR_CON_IDC,
        pub bParseOnly: bool,
        pub sVideoProperty: SVideoProperty,
    }

    /// System memory buffer information (`SSysMEMBuffer`).
    #[derive(Debug, Copy, Clone)]
    pub struct SSysMEMBuffer {
        pub iWidth: i32,
        pub iHeight: i32,
        pub iFormat: i32,
        pub iStride: [i32; 2],
    }

    /// Decoded frame destination buffer information payload (`SBufferInfoUsrData`).
    #[derive(Debug, Copy, Clone)]
    pub struct SBufferInfoUsrData {
        pub sSystemBuffer: SSysMEMBuffer,
    }

    /// Decoded frame destination buffer metadata (`SBufferInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SBufferInfo {
        pub iBufferStatus: i32,
        pub uiInBsTimeStamp: u64,
        pub uiOutYuvTimeStamp: u64,
        pub UsrData: SBufferInfoUsrData,
        pub pDst: [*mut u8; 3],
    }

    /// Parsed bitstream output descriptor (`SParserBsInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SParserBsInfo {
        pub iNalNum: i32,
        pub pNalLenInByte: *mut i32,
        pub pDstBuff: *mut u8,
        pub iSpsWidthInPixel: i32,
        pub iSpsHeightInPixel: i32,
        pub uiInBsTimeStamp: u64,
        pub uiOutBsTimeStamp: u64,
    }

    /// Decoder capability descriptor (`SDecoderCapability`).
    #[derive(Debug, Copy, Clone)]
    pub struct SDecoderCapability {
        pub iProfileIdc: i32,
        pub iProfileIop: i32,
        pub iLevelIdc: i32,
        pub iMaxMbps: i32,
        pub iMaxFs: i32,
        pub iMaxCpb: i32,
        pub iMaxDpb: i32,
        pub iMaxBr: i32,
        pub bRedPicCap: bool,
    }

    /// Video encoder runtime statistics (`SEncoderStatistics`).
    #[derive(Debug, Copy, Clone)]
    pub struct SEncoderStatistics {
        pub uiWidth: u32,
        pub uiHeight: u32,
        pub fAverageFrameSpeedInMs: f32,
        pub fAverageFrameRate: f32,
        pub fLatestFrameRate: f32,
        pub uiBitRate: u32,
        pub uiAverageFrameQP: u32,
        pub uiInputFrameCount: u32,
        pub uiSkippedFrameCount: u32,
        pub uiResolutionChangeTimes: u32,
        pub uiIDRReqNum: u32,
        pub uiIDRSentNum: u32,
        pub uiLTRSentNum: u32,
        pub iStatisticsTs: i64,
        pub iTotalEncodedBytes: u64,
        pub iLastStatisticsBytes: u64,
        pub iLastStatisticsFrameCount: u64,
    }

    /// Video decoder runtime statistics (`SDecoderStatistics`).
    #[derive(Debug, Copy, Clone)]
    pub struct SDecoderStatistics {
        pub uiWidth: u32,
        pub uiHeight: u32,
        pub fAverageFrameSpeedInMs: f32,
        pub fActualAverageFrameSpeedInMs: f32,
        pub uiDecodedFrameCount: u32,
        pub uiResolutionChangeTimes: u32,
        pub uiIDRCorrectNum: u32,
        pub uiAvgEcRatio: u32,
        pub uiAvgEcPropRatio: u32,
        pub uiEcIDRNum: u32,
        pub uiEcFrameNum: u32,
        pub uiIDRLostNum: u32,
        pub uiFreezingIDRNum: u32,
        pub uiFreezingNonIDRNum: u32,
        pub iAvgLumaQp: i32,
        pub iSpsReportErrorNum: i32,
        pub iSubSpsReportErrorNum: i32,
        pub iPpsReportErrorNum: i32,
        pub iSpsNoExistNalNum: i32,
        pub iSubSpsNoExistNalNum: i32,
        pub iPpsNoExistNalNum: i32,
        pub uiProfile: u32,
        pub uiLevel: u32,
        pub iCurrentActiveSpsId: i32,
        pub iCurrentActivePpsId: i32,
        pub iStatisticsLogInterval: u32,
    }

    /// VUI sample aspect ratio metadata (`SVuiSarInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SVuiSarInfo {
        pub uiSarWidth: u32,
        pub uiSarHeight: u32,
        pub bOverscanAppropriateFlag: bool,
    }

    /// Bitrate info per layer (`SBitrateInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SBitrateInfo {
        pub iLayer: LAYER_NUM,
        pub iBitrate: i32,
    }

    /// Long-term reference recovery request (`SLTRRecoverRequest`).
    #[derive(Debug, Copy, Clone)]
    pub struct SLTRRecoverRequest {
        pub uiFeedbackType: u32,
        pub uiIDRPicId: u32,
        pub iLastCorrectFrameNum: i32,
        pub iCurrentFrameNum: i32,
        pub iLayerId: i32,
    }

    /// Long-term reference marking feedback (`SLTRMarkingFeedback`).
    #[derive(Debug, Copy, Clone)]
    pub struct SLTRMarkingFeedback {
        pub uiFeedbackType: u32,
        pub uiIDRPicId: u32,
        pub iLTRFrameNum: i32,
        pub iLayerId: i32,
    }

    /// Long-term reference configuration (`SLTRConfig`).
    #[derive(Debug, Copy, Clone)]
    pub struct SLTRConfig {
        pub bEnableLongTermReference: bool,
        pub iLTRRefNum: i32,
    }

    /// Layer profile configuration (`SProfileInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SProfileInfo {
        pub iLayer: i32,
        pub uiProfileIdc: EProfileIdc,
    }

    /// Layer level configuration (`SLevelInfo`).
    #[derive(Debug, Copy, Clone)]
    pub struct SLevelInfo {
        pub iLayer: i32,
        pub uiLevelIdc: ELevelIdc,
    }

    /// Frame delivery status (`SDeliveryStatus`).
    #[derive(Debug, Copy, Clone)]
    pub struct SDeliveryStatus {
        pub bDeliveryFlag: bool,
        pub iDropFrameType: i32,
        pub iDropFrameSize: i32,
    }

    extern "Rust" {
        type c_void;
        type ISVCEncoder;
        type ISVCDecoder;

        // ISVCEncoder methods
        #[cxx_name = "Initialize"]
        unsafe fn initialize(self: &mut ISVCEncoder, param: *const SEncParamBase) -> i32;

        #[cxx_name = "InitializeExt"]
        unsafe fn initialize_ext(self: &mut ISVCEncoder, param: *const SEncParamExt) -> i32;

        #[cxx_name = "GetDefaultParams"]
        unsafe fn get_default_params(self: &mut ISVCEncoder, param: *mut SEncParamExt) -> i32;

        #[cxx_name = "Uninitialize"]
        fn uninitialize(self: &mut ISVCEncoder) -> i32;

        #[cxx_name = "EncodeFrame"]
        unsafe fn encode_frame(
            self: &mut ISVCEncoder,
            src_pic: *const SSourcePicture,
            bs_info: *mut SFrameBSInfo,
        ) -> i32;

        #[cxx_name = "EncodeParameterSets"]
        unsafe fn encode_parameter_sets(self: &mut ISVCEncoder, bs_info: *mut SFrameBSInfo) -> i32;

        #[cxx_name = "ForceIntraFrame"]
        fn force_intra_frame(self: &mut ISVCEncoder, idr: bool, layer_id: i32) -> i32;

        #[cxx_name = "SetOption"]
        unsafe fn set_option(
            self: &mut ISVCEncoder,
            option_id: ENCODER_OPTION,
            option: *mut c_void,
        ) -> i32;

        #[cxx_name = "GetOption"]
        unsafe fn get_option(
            self: &mut ISVCEncoder,
            option_id: ENCODER_OPTION,
            option: *mut c_void,
        ) -> i32;

        // ISVCDecoder methods
        #[cxx_name = "Initialize"]
        unsafe fn initialize(self: &mut ISVCDecoder, param: *const SDecodingParam) -> isize;

        #[cxx_name = "Uninitialize"]
        unsafe fn uninitialize(self: &mut ISVCDecoder) -> isize;

        /// Decodes into read-only internal YUV plane buffers.
        #[cxx_name = "DecodeFrame"]
        unsafe fn decode_frame(
            self: &mut ISVCDecoder,
            src: *const u8,
            src_len: i32,
            dst: *mut *mut u8,
            stride: *mut i32,
            width: *mut i32,
            height: *mut i32,
        ) -> i32;

        /// Forces immediate slice reconstruction into read-only internal buffers; when
        /// `DECODER_OPTION_NUM_OF_THREADS >= 2`, output still has up to `N - 1` calls of MT pipeline latency.
        #[cxx_name = "DecodeFrameNoDelay"]
        unsafe fn decode_frame_no_delay(
            self: &mut ISVCDecoder,
            src: *const u8,
            src_len: i32,
            dst: *mut *mut u8,
            dst_info: *mut SBufferInfo,
        ) -> i32;

        /// Decodes one access unit into read-only internal buffers (when
        /// `DECODER_OPTION_NUM_OF_THREADS >= 2`, up to `N - 1` frames of pipeline latency).
        #[cxx_name = "DecodeFrame2"]
        unsafe fn decode_frame2(
            self: &mut ISVCDecoder,
            src: *const u8,
            src_len: i32,
            dst: *mut *mut u8,
            dst_info: *mut SBufferInfo,
        ) -> i32;

        /// Drains pending reordered / MT-pipelined read-only frames after EOS.
        #[cxx_name = "FlushFrame"]
        unsafe fn flush_frame(
            self: &mut ISVCDecoder,
            dst: *mut *mut u8,
            dst_info: *mut SBufferInfo,
        ) -> i32;

        #[cxx_name = "DecodeParser"]
        unsafe fn decode_parser(
            self: &mut ISVCDecoder,
            src: *const u8,
            src_len: i32,
            dst_info: *mut SParserBsInfo,
        ) -> i32;

        #[cxx_name = "DecodeFrameEx"]
        unsafe fn decode_frame_ex(
            self: &mut ISVCDecoder,
            src: *const u8,
            src_len: i32,
            dst: *mut u8,
            dst_stride: i32,
            dst_len: *mut i32,
            width: *mut i32,
            height: *mut i32,
            color_format: *mut i32,
        ) -> i32;

        #[cxx_name = "SetOption"]
        unsafe fn set_option(
            self: &mut ISVCDecoder,
            option_id: DECODER_OPTION,
            option: *mut c_void,
        ) -> isize;

        #[cxx_name = "GetOption"]
        unsafe fn get_option(
            self: &mut ISVCDecoder,
            option_id: DECODER_OPTION,
            option: *mut c_void,
        ) -> isize;

        // Global lifecycle & query functions
        #[cxx_name = "WelsCreateSVCEncoder"]
        unsafe fn wels_create_svc_encoder(pp_encoder: *mut *mut ISVCEncoder) -> i32;

        #[cxx_name = "WelsDestroySVCEncoder"]
        unsafe fn wels_destroy_svc_encoder(p_encoder: *mut ISVCEncoder);

        #[cxx_name = "WelsCreateDecoder"]
        unsafe fn wels_create_decoder(pp_decoder: *mut *mut ISVCDecoder) -> isize;

        #[cxx_name = "WelsDestroyDecoder"]
        unsafe fn wels_destroy_decoder(p_decoder: *mut ISVCDecoder);

        #[cxx_name = "WelsGetDecoderCapability"]
        unsafe fn wels_get_decoder_capability(p_dec_capability: *mut SDecoderCapability) -> i32;

        #[cxx_name = "WelsGetCodecVersion"]
        fn wels_get_codec_version() -> OpenH264Version;

        #[cxx_name = "WelsGetCodecVersionEx"]
        unsafe fn wels_get_codec_version_ex(p_version: *mut OpenH264Version);
    }
}

impl Default for ffi::SSysMEMBuffer {
    fn default() -> Self {
        Self {
            iWidth: 0,
            iHeight: 0,
            iFormat: 0,
            iStride: [0; 2],
        }
    }
}

impl Default for ffi::SBufferInfoUsrData {
    fn default() -> Self {
        Self {
            sSystemBuffer: ffi::SSysMEMBuffer::default(),
        }
    }
}

impl Default for ffi::SBufferInfo {
    fn default() -> Self {
        Self {
            iBufferStatus: 0,
            uiInBsTimeStamp: 0,
            uiOutYuvTimeStamp: 0,
            UsrData: ffi::SBufferInfoUsrData::default(),
            pDst: [ptr::null_mut(); 3],
        }
    }
}

#[cfg(test)]
impl Default for ffi::SEncParamExt {
    fn default() -> Self {
        rust_types::SEncParamExt::default().into()
    }
}

#[cfg(test)]
impl Default for ffi::SSourcePicture {
    fn default() -> Self {
        Self {
            iColorFormat: rust_types::EVideoFormatType::videoFormatI420 as i32,
            iStride: [0; 4],
            pData: [ptr::null_mut(); 4],
            iPicWidth: 0,
            iPicHeight: 0,
            uiTimeStamp: 0,
            bPsnrY: false,
            bPsnrU: false,
            bPsnrV: false,
        }
    }
}

#[cfg(test)]
impl Default for ffi::SLayerBSInfo {
    fn default() -> Self {
        Self {
            uiTemporalId: 0,
            uiSpatialId: 0,
            uiQualityId: 0,
            eFrameType: ffi::EVideoFrameType::videoFrameTypeInvalid,
            uiLayerType: 0,
            iSubSeqId: 0,
            iNalCount: 0,
            pNalLengthInByte: ptr::null_mut(),
            pBsBuf: ptr::null_mut(),
            rPsnr: [0.0; 3],
        }
    }
}

#[cfg(test)]
impl Default for ffi::SFrameBSInfo {
    fn default() -> Self {
        Self {
            iLayerNum: 0,
            sLayerInfo: [ffi::SLayerBSInfo::default(); rust_types::MAX_LAYER_NUM_OF_FRAME],
            eFrameType: ffi::EVideoFrameType::videoFrameTypeInvalid,
            iFrameSizeInBytes: 0,
            uiTimeStamp: 0,
        }
    }
}

#[cfg(test)]
impl Default for ffi::SVideoProperty {
    fn default() -> Self {
        Self {
            size: 0,
            eVideoBsType: ffi::VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_AVC,
        }
    }
}

#[cfg(test)]
impl Default for ffi::SDecodingParam {
    fn default() -> Self {
        Self {
            pFileNameRestructed: ptr::null_mut(),
            uiCpuLoad: 0,
            uiTargetDqLayer: 0,
            eEcActiveIdc: ffi::ERROR_CON_IDC::ERROR_CON_DISABLE,
            bParseOnly: false,
            sVideoProperty: ffi::SVideoProperty::default(),
        }
    }
}

#[cfg(test)]
impl Default for ffi::SEncoderStatistics {
    fn default() -> Self {
        Self {
            uiWidth: 0,
            uiHeight: 0,
            fAverageFrameSpeedInMs: 0.0,
            fAverageFrameRate: 0.0,
            fLatestFrameRate: 0.0,
            uiBitRate: 0,
            uiAverageFrameQP: 0,
            uiInputFrameCount: 0,
            uiSkippedFrameCount: 0,
            uiResolutionChangeTimes: 0,
            uiIDRReqNum: 0,
            uiIDRSentNum: 0,
            uiLTRSentNum: 0,
            iStatisticsTs: 0,
            iTotalEncodedBytes: 0,
            iLastStatisticsBytes: 0,
            iLastStatisticsFrameCount: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(unsafe_code)]
    fn cxx_encoder_and_decoder_lifecycle() {
        unsafe {
            let mut encoder: *mut ISVCEncoder = ptr::null_mut();
            assert_eq!(wels_create_svc_encoder(&mut encoder), CM_RESULT_SUCCESS);
            assert!(!encoder.is_null());

            let enc = &mut *encoder;
            let mut param = ffi::SEncParamExt::default();
            assert_eq!(enc.get_default_params(&mut param), CM_RESULT_SUCCESS);

            param.iPicWidth = 320;
            param.iPicHeight = 192;
            param.iTargetBitrate = 500_000;
            param.fMaxFrameRate = 30.0;
            param.sSpatialLayers[0].iVideoWidth = 320;
            param.sSpatialLayers[0].iVideoHeight = 192;
            param.sSpatialLayers[0].fFrameRate = 30.0;
            param.sSpatialLayers[0].iSpatialBitrate = 500_000;

            assert_eq!(enc.initialize_ext(&param), CM_RESULT_SUCCESS);
            assert_eq!(enc.force_intra_frame(true, -1), CM_RESULT_SUCCESS);

            let width = 320usize;
            let height = 192usize;
            let mut y_plane = vec![128u8; width * height];
            let mut u_plane = vec![128u8; (width / 2) * (height / 2)];
            let mut v_plane = vec![128u8; (width / 2) * (height / 2)];

            let mut src_pic = ffi::SSourcePicture::default();
            src_pic.iPicWidth = width as i32;
            src_pic.iPicHeight = height as i32;
            src_pic.iStride = [width as i32, (width / 2) as i32, (width / 2) as i32, 0];
            src_pic.pData = [
                y_plane.as_mut_ptr(),
                u_plane.as_mut_ptr(),
                v_plane.as_mut_ptr(),
                ptr::null_mut(),
            ];

            let mut bs_info = ffi::SFrameBSInfo::default();
            assert_eq!(enc.encode_frame(&src_pic, &mut bs_info), CM_RESULT_SUCCESS);
            assert!(bs_info.iFrameSizeInBytes > 0);
            assert!(bs_info.iLayerNum > 0);

            let mut enc_stats = ffi::SEncoderStatistics::default();
            assert_eq!(
                enc.get_option(
                    ffi::ENCODER_OPTION::ENCODER_OPTION_GET_STATISTICS,
                    (&mut enc_stats as *mut ffi::SEncoderStatistics) as *mut c_void,
                ),
                CM_RESULT_SUCCESS
            );
            assert_eq!(enc_stats.uiWidth, width as u32);
            assert_eq!(enc_stats.uiHeight, height as u32);
            assert_eq!(enc_stats.uiInputFrameCount, 1);

            let mut bitstream = Vec::new();
            for i in 0..bs_info.iLayerNum as usize {
                let layer = &bs_info.sLayerInfo[i];
                let nal_lens =
                    std::slice::from_raw_parts(layer.pNalLengthInByte, layer.iNalCount as usize);
                let total_bytes: usize = nal_lens.iter().map(|&n| n as usize).sum();
                let bytes = std::slice::from_raw_parts(layer.pBsBuf, total_bytes);
                bitstream.extend_from_slice(bytes);
            }

            assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);
            wels_destroy_svc_encoder(encoder);

            let mut decoder: *mut ISVCDecoder = ptr::null_mut();
            assert_eq!(
                wels_create_decoder(&mut decoder),
                CM_RESULT_SUCCESS as isize
            );
            assert!(!decoder.is_null());

            let dec = &mut *decoder;
            let mut dec_param = ffi::SDecodingParam::default();
            dec_param.uiTargetDqLayer = u8::MAX;
            assert_eq!(dec.initialize(&dec_param), CM_RESULT_SUCCESS as isize);

            let mut dst_planes: [*mut u8; 3] = [ptr::null_mut(); 3];
            let mut dst_info = ffi::SBufferInfo::default();
            assert_eq!(
                dec.decode_frame_no_delay(
                    bitstream.as_ptr(),
                    bitstream.len() as i32,
                    dst_planes.as_mut_ptr(),
                    &mut dst_info,
                ),
                ffi::DECODING_STATE::dsErrorFree.repr
            );
            assert_eq!(dst_info.iBufferStatus, 1);
            assert_eq!(dst_info.UsrData.sSystemBuffer.iWidth, width as i32);
            assert_eq!(dst_info.UsrData.sSystemBuffer.iHeight, height as i32);

            assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS as isize);
            wels_destroy_decoder(decoder);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_invalid_encoder_and_decoder_options_return_error() {
        assert_eq!(
            rust_types::ENCODER_OPTION::try_from(ffi::ENCODER_OPTION { repr: -1 }),
            Err(CM_INIT_PARA_ERROR)
        );
        assert_eq!(
            rust_types::ENCODER_OPTION::try_from(ffi::ENCODER_OPTION { repr: 32 }),
            Err(CM_INIT_PARA_ERROR)
        );
        assert_eq!(
            rust_types::DECODER_OPTION::try_from(ffi::DECODER_OPTION { repr: 0 }),
            Err(CM_INIT_PARA_ERROR)
        );
        assert_eq!(
            rust_types::DECODER_OPTION::try_from(ffi::DECODER_OPTION { repr: 20 }),
            Err(CM_INIT_PARA_ERROR)
        );

        unsafe {
            let mut encoder: *mut ISVCEncoder = ptr::null_mut();
            assert_eq!(wels_create_svc_encoder(&mut encoder), CM_RESULT_SUCCESS);
            let enc = &mut *encoder;
            let mut dummy: i32 = 0;
            let dummy_ptr = (&mut dummy as *mut i32) as *mut c_void;
            assert_eq!(
                enc.set_option(ffi::ENCODER_OPTION { repr: 999 }, dummy_ptr),
                CM_INIT_PARA_ERROR
            );
            assert_eq!(
                enc.get_option(ffi::ENCODER_OPTION { repr: -5 }, dummy_ptr),
                CM_INIT_PARA_ERROR
            );
            wels_destroy_svc_encoder(encoder);

            let mut decoder: *mut ISVCDecoder = ptr::null_mut();
            assert_eq!(
                wels_create_decoder(&mut decoder),
                CM_RESULT_SUCCESS as isize
            );
            let dec = &mut *decoder;
            assert_eq!(
                dec.set_option(ffi::DECODER_OPTION { repr: 0 }, dummy_ptr),
                CM_INIT_PARA_ERROR as isize
            );
            assert_eq!(
                dec.get_option(ffi::DECODER_OPTION { repr: 999 }, dummy_ptr),
                CM_INIT_PARA_ERROR as isize
            );
            wels_destroy_decoder(decoder);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_error_con_idc_out_of_range_is_clamped_at_initialize() {
        let mut param = ffi::SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.sVideoProperty.eVideoBsType = ffi::VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_SVC;
        unsafe {
            for (raw, want) in [(99i32, 7i32), (-3, 0), (7, 7), (0, 0), (2, 2)] {
                let mut decoder: *mut ISVCDecoder = ptr::null_mut();
                assert_eq!(
                    wels_create_decoder(&mut decoder),
                    CM_RESULT_SUCCESS as isize
                );
                let dec = &mut *decoder;

                let mut buf = std::mem::MaybeUninit::<ffi::SDecodingParam>::uninit();
                ptr::copy_nonoverlapping(
                    ptr::from_ref(&param).cast::<u8>(),
                    buf.as_mut_ptr().cast::<u8>(),
                    size_of::<ffi::SDecodingParam>(),
                );
                ptr::addr_of_mut!((*buf.as_mut_ptr()).eEcActiveIdc)
                    .cast::<i32>()
                    .write(raw);
                assert_eq!(dec.initialize(buf.as_ptr()), CM_RESULT_SUCCESS as isize);

                let mut v = -1i32;
                assert_eq!(
                    dec.get_option(
                        ffi::DECODER_OPTION::DECODER_OPTION_ERROR_CON_IDC,
                        ptr::from_mut(&mut v).cast(),
                    ),
                    CM_RESULT_SUCCESS as isize
                );
                assert_eq!(v, want, "eEcActiveIdc = {raw} was not clamped to {want}");

                assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS as isize);
                wels_destroy_decoder(decoder);
            }
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_encoder_and_decoder_options_null_and_invalid_raw_values() {
        unsafe {
            let mut encoder: *mut ISVCEncoder = ptr::null_mut();
            assert_eq!(wels_create_svc_encoder(&mut encoder), CM_RESULT_SUCCESS);
            let enc = &mut *encoder;

            let mut trace_level = 0i32;
            enc.set_option(
                ffi::ENCODER_OPTION::ENCODER_OPTION_TRACE_LEVEL,
                ptr::from_mut(&mut trace_level).cast(),
            );

            let param = ffi::SEncParamBase {
                iUsageType: ffi::EUsageType::CAMERA_VIDEO_REAL_TIME,
                iPicWidth: 320,
                iPicHeight: 240,
                iTargetBitrate: 500_000,
                iRCMode: ffi::RC_MODES::RC_BITRATE_MODE,
                fMaxFrameRate: 30.0,
            };
            assert_eq!(enc.initialize(&param), CM_RESULT_SUCCESS);

            // Null pointer for every option ID (0..=31) and out-of-range IDs (-1, 32).
            for id in -1..=32 {
                assert_eq!(
                    enc.set_option(ffi::ENCODER_OPTION { repr: id }, ptr::null_mut()),
                    CM_INIT_PARA_ERROR
                );
                assert_eq!(
                    enc.get_option(ffi::ENCODER_OPTION { repr: id }, ptr::null_mut()),
                    CM_INIT_PARA_ERROR
                );
            }

            // Non-zero raw bool bytes are treated as true without UB.
            for opt in [
                ffi::ENCODER_OPTION::ENCODER_OPTION_RC_FRAME_SKIP,
                ffi::ENCODER_OPTION::ENCODER_OPTION_IS_LOSSLESS_LINK,
                ffi::ENCODER_OPTION::ENCODER_OPTION_ENABLE_SSEI,
                ffi::ENCODER_OPTION::ENCODER_OPTION_ENABLE_PREFIX_NAL_ADDING,
            ] {
                let mut raw_bool: u8 = 2;
                assert_eq!(
                    enc.set_option(opt, ptr::from_mut(&mut raw_bool).cast()),
                    CM_RESULT_SUCCESS
                );
            }

            // Out-of-range raw SBitrateInfo.iLayer (-1, 99) is rejected.
            for bad_layer in [-1i32, 99] {
                let mut raw = [bad_layer, 200_000];
                assert_eq!(
                    enc.set_option(
                        ffi::ENCODER_OPTION::ENCODER_OPTION_BITRATE,
                        raw.as_mut_ptr().cast(),
                    ),
                    CM_INIT_PARA_ERROR
                );
                assert_eq!(
                    enc.get_option(
                        ffi::ENCODER_OPTION::ENCODER_OPTION_BITRATE,
                        raw.as_mut_ptr().cast(),
                    ),
                    CM_INIT_PARA_ERROR
                );
            }

            // Set-only options reject GetOption.
            let mut rc_mode = 0i32;
            assert_eq!(
                enc.get_option(
                    ffi::ENCODER_OPTION::ENCODER_OPTION_RC_MODE,
                    ptr::from_mut(&mut rc_mode).cast(),
                ),
                CM_INIT_PARA_ERROR
            );

            assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);
            wels_destroy_svc_encoder(encoder);

            let mut decoder: *mut ISVCDecoder = ptr::null_mut();
            assert_eq!(
                wels_create_decoder(&mut decoder),
                CM_RESULT_SUCCESS as isize
            );
            let dec = &mut *decoder;
            dec.set_option(
                ffi::DECODER_OPTION::DECODER_OPTION_TRACE_LEVEL,
                ptr::from_mut(&mut trace_level).cast(),
            );
            let mut dec_param = ffi::SDecodingParam::default();
            dec_param.uiTargetDqLayer = u8::MAX;
            assert_eq!(dec.initialize(&dec_param), CM_RESULT_SUCCESS as isize);

            for id in 0..=20 {
                assert_ne!(
                    dec.set_option(ffi::DECODER_OPTION { repr: id }, ptr::null_mut()),
                    CM_RESULT_SUCCESS as isize
                );
                assert_ne!(
                    dec.get_option(ffi::DECODER_OPTION { repr: id }, ptr::null_mut()),
                    CM_RESULT_SUCCESS as isize
                );
            }

            assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS as isize);
            wels_destroy_decoder(decoder);
        }
    }

    #[cfg(panic = "unwind")]
    #[test]
    #[allow(unsafe_code)]
    fn a_panic_inside_a_decoder_entry_becomes_dsbitstreamerror() {
        unsafe {
            let mut decoder: *mut ISVCDecoder = ptr::null_mut();
            assert_eq!(
                wels_create_decoder(&mut decoder),
                CM_RESULT_SUCCESS as isize
            );
            let dec = &mut *decoder;
            let param = ffi::SDecodingParam {
                uiTargetDqLayer: u8::MAX,
                ..ffi::SDecodingParam::default()
            };
            assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS as isize);

            let mut p_dst: [*mut u8; 3] = [ptr::null_mut(); 3];
            let mut info = ffi::SBufferInfo::default();
            let bytes = [0u8, 0, 0, 1, 0x67];

            PANIC_PROBE.with(|p| p.set(PROBE_DECODE_FRAME2));
            let state = dec.decode_frame2(
                bytes.as_ptr(),
                bytes.len() as i32,
                p_dst.as_mut_ptr(),
                &mut info,
            );
            PANIC_PROBE.with(|p| p.set(0));

            assert_eq!(
                state,
                DECODING_STATE::dsBitstreamError.0,
                "a caught panic must be reported as this slot's failure code"
            );

            dec.uninitialize();
            wels_destroy_decoder(decoder);
        }
    }

    #[cfg(panic = "unwind")]
    #[test]
    #[allow(unsafe_code)]
    fn a_panic_inside_an_encoder_entry_becomes_cm_unknown_reason() {
        unsafe {
            let mut encoder: *mut ISVCEncoder = ptr::null_mut();
            assert_eq!(wels_create_svc_encoder(&mut encoder), CM_RESULT_SUCCESS);
            let enc = &mut *encoder;
            let base = ffi::SEncParamBase {
                iUsageType: ffi::EUsageType::CAMERA_VIDEO_REAL_TIME,
                iPicWidth: 176,
                iPicHeight: 144,
                iTargetBitrate: 128_000,
                iRCMode: ffi::RC_MODES::RC_QUALITY_MODE,
                fMaxFrameRate: 30.0,
            };
            assert_eq!(enc.initialize(&base), CM_RESULT_SUCCESS);

            let mut plane = vec![0u8; 176 * 144 * 3 / 2];
            let mut pic = ffi::SSourcePicture::default();
            pic.iColorFormat = rust_types::EVideoFormatType::videoFormatI420 as i32;
            pic.iPicWidth = 176;
            pic.iPicHeight = 144;
            pic.iStride = [176, 88, 88, 0];
            pic.pData = [
                plane.as_mut_ptr(),
                plane.as_mut_ptr().add(176 * 144),
                plane.as_mut_ptr().add(176 * 144 * 5 / 4),
                ptr::null_mut(),
            ];
            let mut bs = ffi::SFrameBSInfo::default();

            PANIC_PROBE.with(|p| p.set(PROBE_ENCODE_FRAME));
            let rc = enc.encode_frame(&pic, &mut bs);
            PANIC_PROBE.with(|p| p.set(0));

            assert_eq!(
                rc, CM_UNKNOWN_REASON,
                "a caught panic must be reported as this slot's failure code"
            );

            enc.uninitialize();
            wels_destroy_svc_encoder(encoder);
        }
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn the_probe_does_not_leak_to_other_threads() {
        PANIC_PROBE.with(|p| p.set(PROBE_DECODE_FRAME2));
        let seen = std::thread::spawn(|| PANIC_PROBE.with(|p| p.get()))
            .join()
            .unwrap();
        PANIC_PROBE.with(|p| p.set(0));
        assert_eq!(seen, 0);
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_decoder_lifecycle_and_null_handling() {
        unsafe {
            assert_ne!(
                wels_create_decoder(ptr::null_mut()),
                CM_RESULT_SUCCESS as isize
            );
            let mut d: *mut ISVCDecoder = ptr::null_mut();
            assert_eq!(wels_create_decoder(&mut d), CM_RESULT_SUCCESS as isize);
            assert!(!d.is_null());
            let dec = &mut *d;

            assert_ne!(dec.initialize(ptr::null()), CM_RESULT_SUCCESS as isize);
            let mut param = ffi::SDecodingParam::default();
            param.uiTargetDqLayer = u8::MAX;
            assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS as isize);

            let mut p_dst: [*mut u8; 3] = [ptr::null_mut(); 3];
            let mut stride = [0i32; 2];
            let mut w = 0i32;
            let mut h = 0i32;
            assert_eq!(
                dec.decode_frame(
                    ptr::null(),
                    0,
                    p_dst.as_mut_ptr(),
                    stride.as_mut_ptr(),
                    &mut w,
                    &mut h,
                ),
                DECODING_STATE::dsErrorFree.0
            );
            let mut bi = ffi::SBufferInfo::default();
            assert_eq!(
                dec.decode_frame_no_delay(ptr::null(), 0, p_dst.as_mut_ptr(), &mut bi),
                DECODING_STATE::dsErrorFree.0
            );
            assert_eq!(
                dec.decode_frame2(ptr::null(), 0, p_dst.as_mut_ptr(), &mut bi),
                DECODING_STATE::dsErrorFree.0
            );
            assert_eq!(
                dec.flush_frame(p_dst.as_mut_ptr(), &mut bi),
                DECODING_STATE::dsErrorFree.0
            );
            assert_eq!(
                dec.flush_frame(ptr::null_mut(), &mut bi),
                DECODING_STATE::dsErrorFree.0
            );
            assert_eq!(
                dec.flush_frame(p_dst.as_mut_ptr(), ptr::null_mut()),
                DECODING_STATE::dsErrorFree.0
            );
            let mut pi: ffi::SParserBsInfo = std::mem::zeroed();
            assert_eq!(
                dec.decode_parser(ptr::null(), 0, &mut pi),
                DECODING_STATE::dsInvalidArgument.0
            );
            let mut dst_len = 0i32;
            let mut fmt = 0i32;
            assert_eq!(
                dec.decode_frame_ex(
                    ptr::null(),
                    0,
                    ptr::null_mut(),
                    0,
                    &mut dst_len,
                    &mut w,
                    &mut h,
                    &mut fmt,
                ),
                DECODING_STATE::dsErrorFree.0
            );

            // Null output pointers
            assert_eq!(
                dec.decode_frame2(ptr::null(), 0, ptr::null_mut(), &mut bi),
                DECODING_STATE::dsInitialOptExpected.0
            );
            assert_eq!(
                dec.decode_frame2(ptr::null(), 0, p_dst.as_mut_ptr(), ptr::null_mut()),
                DECODING_STATE::dsInitialOptExpected.0
            );
            assert_eq!(
                dec.decode_parser(ptr::null(), 0, ptr::null_mut()),
                DECODING_STATE::dsInitialOptExpected.0
            );

            let mut trace_level = 0i32;
            assert_eq!(
                dec.set_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_TRACE_LEVEL,
                    ptr::from_mut(&mut trace_level).cast(),
                ),
                CM_RESULT_SUCCESS as isize
            );
            assert_eq!(
                dec.get_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_TRACE_LEVEL,
                    ptr::from_mut(&mut trace_level).cast(),
                ),
                CM_INIT_PARA_ERROR as isize
            );

            assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS as isize);
            wels_destroy_decoder(d);
            wels_destroy_decoder(ptr::null_mut());
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_encoder_lifecycle_and_null_handling() {
        unsafe {
            assert_ne!(wels_create_svc_encoder(ptr::null_mut()), CM_RESULT_SUCCESS);
            let mut e: *mut ISVCEncoder = ptr::null_mut();
            assert_eq!(wels_create_svc_encoder(&mut e), CM_RESULT_SUCCESS);
            assert!(!e.is_null());
            let enc = &mut *e;

            assert_ne!(enc.initialize(ptr::null()), CM_RESULT_SUCCESS);
            assert_ne!(enc.initialize_ext(ptr::null()), CM_RESULT_SUCCESS);
            assert_ne!(enc.get_default_params(ptr::null_mut()), CM_RESULT_SUCCESS);

            let param = ffi::SEncParamBase {
                iUsageType: ffi::EUsageType::CAMERA_VIDEO_REAL_TIME,
                iPicWidth: 320,
                iPicHeight: 240,
                iTargetBitrate: 500_000,
                iRCMode: ffi::RC_MODES::RC_QUALITY_MODE,
                fMaxFrameRate: 30.0,
            };
            assert_eq!(enc.initialize(&param), CM_RESULT_SUCCESS);

            let mut dp = ffi::SEncParamExt::default();
            assert_eq!(enc.get_default_params(&mut dp), CM_RESULT_SUCCESS);

            let mut bs = ffi::SFrameBSInfo::default();
            let pic = ffi::SSourcePicture::default();
            assert_eq!(enc.encode_frame(ptr::null(), &mut bs), CM_INIT_PARA_ERROR);
            assert_eq!(enc.encode_frame(&pic, ptr::null_mut()), CM_INIT_PARA_ERROR);
            assert_eq!(
                enc.encode_parameter_sets(ptr::null_mut()),
                CM_INIT_PARA_ERROR
            );

            let mut invalid_fmt: i32 = 0;
            assert_eq!(
                enc.set_option(
                    ffi::ENCODER_OPTION::ENCODER_OPTION_DATAFORMAT,
                    ptr::from_mut(&mut invalid_fmt).cast(),
                ),
                CM_INIT_PARA_ERROR
            );
            let mut strat: i32 = 99;
            assert_eq!(
                enc.set_option(
                    ffi::ENCODER_OPTION::ENCODER_OPTION_SPS_PPS_ID_STRATEGY,
                    ptr::from_mut(&mut strat).cast(),
                ),
                CM_RESULT_SUCCESS
            );

            assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);
            wels_destroy_svc_encoder(e);
            wels_destroy_svc_encoder(ptr::null_mut());
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_capability_and_version_exports() {
        unsafe {
            assert_eq!(
                wels_get_decoder_capability(ptr::null_mut()),
                CM_INIT_PARA_ERROR
            );
            let mut cap: ffi::SDecoderCapability = std::mem::zeroed();
            assert_eq!(wels_get_decoder_capability(&mut cap), CM_RESULT_SUCCESS);
            let expected = Decoder::capability();
            assert_eq!(cap.iProfileIdc, expected.iProfileIdc);
            assert_eq!(cap.iProfileIop, expected.iProfileIop);
            assert_eq!(cap.iLevelIdc, expected.iLevelIdc);
            assert_eq!(cap.iMaxMbps, expected.iMaxMbps);
            assert_eq!(cap.iMaxFs, expected.iMaxFs);
            assert_eq!(cap.iMaxCpb, expected.iMaxCpb);
            assert_eq!(cap.iMaxDpb, expected.iMaxDpb);
            assert_eq!(cap.iMaxBr, expected.iMaxBr);
            assert_eq!(cap.bRedPicCap, expected.bRedPicCap);

            let v = wels_get_codec_version();
            let mut vx: ffi::OpenH264Version = std::mem::zeroed();
            wels_get_codec_version_ex(&mut vx);
            wels_get_codec_version_ex(ptr::null_mut());
            assert_eq!(
                (v.uMajor, v.uMinor, v.uRevision, v.uReserved),
                (vx.uMajor, vx.uMinor, vx.uRevision, vx.uReserved)
            );
            assert_eq!((v.uMajor, v.uMinor, v.uRevision), (2, 6, 0));
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_decoder_num_of_threads_pre_init_set_post_init_reject_and_reinit() {
        unsafe {
            let mut decoder: *mut ISVCDecoder = ptr::null_mut();
            assert_eq!(
                wels_create_decoder(&mut decoder),
                CM_RESULT_SUCCESS as isize
            );
            let dec = &mut *decoder;

            let mut req: i32 = 4;
            assert_eq!(
                dec.set_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                    ptr::from_mut(&mut req).cast(),
                ),
                CM_RESULT_SUCCESS as isize
            );
            let mut readback: i32 = -1;
            assert_eq!(
                dec.get_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                    ptr::from_mut(&mut readback).cast(),
                ),
                CM_RESULT_SUCCESS as isize
            );
            let expected = crate::decoder::thread_pool::clamp_requested_threads(4);
            assert_eq!(readback, expected);

            let param = ffi::SDecodingParam {
                uiTargetDqLayer: u8::MAX,
                ..ffi::SDecodingParam::default()
            };
            assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS as isize);

            let mut post_init_req: i32 = 2;
            assert_eq!(
                dec.set_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                    ptr::from_mut(&mut post_init_req).cast(),
                ),
                CM_INIT_PARA_ERROR as isize
            );
            let mut after_reject: i32 = -1;
            assert_eq!(
                dec.get_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                    ptr::from_mut(&mut after_reject).cast(),
                ),
                CM_RESULT_SUCCESS as isize
            );
            assert_eq!(after_reject, expected);

            assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS as isize);
            let mut reset_req: i32 = 0;
            assert_eq!(
                dec.set_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                    ptr::from_mut(&mut reset_req).cast(),
                ),
                CM_RESULT_SUCCESS as isize
            );
            assert_eq!(
                dec.get_option(
                    ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                    ptr::from_mut(&mut readback).cast(),
                ),
                CM_RESULT_SUCCESS as isize
            );
            assert_eq!(readback, 0);

            wels_destroy_decoder(decoder);
        }
    }

    #[test]
    #[allow(unsafe_code)]
    fn cxx_decode_frame_no_delay_mt_alternating_resolutions_no_drops() {
        fn encode_segment(w: usize, h: usize, count: usize, qp: i32) -> Vec<Vec<u8>> {
            let mut enc = Encoder::new();
            let mut param = rust_types::SEncParamExt::default();
            assert_eq!(enc.default_params(&mut param), CM_RESULT_SUCCESS);
            param.iUsageType = rust_types::EUsageType::CAMERA_VIDEO_REAL_TIME;
            param.iPicWidth = w as i32;
            param.iPicHeight = h as i32;
            param.fMaxFrameRate = 30.0;
            param.iRCMode = rust_types::RC_MODES::RC_OFF_MODE;
            param.uiIntraPeriod = 3;
            param.iSpatialLayerNum = 1;
            param.sSpatialLayers[0].iVideoWidth = w as i32;
            param.sSpatialLayers[0].iVideoHeight = h as i32;
            param.sSpatialLayers[0].fFrameRate = 30.0;
            param.sSpatialLayers[0].iDLayerQp = qp;
            param.sSpatialLayers[0].iSpatialBitrate = 400_000;
            assert_eq!(enc.initialize_ext(&param), CM_RESULT_SUCCESS);

            let mut yuv = vec![128u8; w * h * 3 / 2];
            let aus = (0..count)
                .map(|f| {
                    for py in 0..h {
                        for px in 0..w {
                            yuv[py * w + px] = ((px * 7 + py * 11 + f * 23) & 0xFF) as u8;
                        }
                    }
                    yuv[w * h..].fill((80 + ((f * 13) & 0x7F)) as u8);
                    let pic = rust_types::SourcePicture::from_i420(&yuv, w as i32, h as i32);
                    let mut bs = rust_types::SFrameBSInfo::default();
                    assert_eq!(enc.encode_frame(&pic, &mut bs), CM_RESULT_SUCCESS);
                    bs.layers()
                        .iter()
                        .flat_map(|l| l.bs_buf(&enc).iter().copied())
                        .collect()
                })
                .collect();
            assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);
            aus
        }

        fn copy_yuv_planes(
            dst: &[*mut u8; 3],
            info: &ffi::SBufferInfo,
        ) -> (i32, i32, u64, Vec<u8>) {
            unsafe {
                let sys = &info.UsrData.sSystemBuffer;
                let w = sys.iWidth as usize;
                let h = sys.iHeight as usize;
                let mut out = Vec::with_capacity(w * h * 3 / 2);
                for r in 0..h {
                    out.extend_from_slice(std::slice::from_raw_parts(
                        dst[0].add(r * sys.iStride[0] as usize),
                        w,
                    ));
                }
                for plane in [1usize, 2usize] {
                    let stride = sys.iStride[1] as usize;
                    for r in 0..(h / 2) {
                        out.extend_from_slice(std::slice::from_raw_parts(
                            dst[plane].add(r * stride),
                            w / 2,
                        ));
                    }
                }
                (sys.iWidth, sys.iHeight, info.uiOutYuvTimeStamp, out)
            }
        }

        unsafe {
            let seg_a = encode_segment(64, 64, 6, 22);
            let seg_b = encode_segment(32, 32, 6, 26);
            let mut aus = Vec::with_capacity(36);
            for idx in 0..6 {
                let seg = if idx % 2 == 0 { &seg_a } else { &seg_b };
                aus.extend(seg.iter().cloned());
            }
            assert_eq!(aus.len(), 36);

            let run_cxx = |req_threads: i32| {
                let mut decoder: *mut ISVCDecoder = ptr::null_mut();
                assert_eq!(
                    wels_create_decoder(&mut decoder),
                    CM_RESULT_SUCCESS as isize
                );
                let dec = &mut *decoder;
                let mut t = req_threads;
                assert_eq!(
                    dec.set_option(
                        ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS,
                        ptr::from_mut(&mut t).cast(),
                    ),
                    CM_RESULT_SUCCESS as isize
                );
                let mut dparam = ffi::SDecodingParam::default();
                dparam.uiTargetDqLayer = u8::MAX;
                dparam.sVideoProperty.eVideoBsType = ffi::VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_SVC;
                assert_eq!(dec.initialize(&dparam), CM_RESULT_SUCCESS as isize);

                let mut frames = Vec::new();
                for (i, au) in aus.iter().enumerate() {
                    let mut dst = [ptr::null_mut(); 3];
                    let mut info = ffi::SBufferInfo::default();
                    info.uiInBsTimeStamp = (i as u64 + 1) * 100;
                    assert_eq!(
                        dec.decode_frame_no_delay(
                            au.as_ptr(),
                            au.len() as i32,
                            dst.as_mut_ptr(),
                            &mut info,
                        ),
                        ffi::DECODING_STATE::dsErrorFree.repr
                    );
                    if info.iBufferStatus == 1 {
                        frames.push(copy_yuv_planes(&dst, &info));
                    }
                }

                let mut eos_flag: i32 = 1;
                assert_eq!(
                    dec.set_option(
                        ffi::DECODER_OPTION::DECODER_OPTION_END_OF_STREAM,
                        ptr::from_mut(&mut eos_flag).cast(),
                    ),
                    CM_RESULT_SUCCESS as isize
                );
                let mut dst = [ptr::null_mut(); 3];
                let mut info = ffi::SBufferInfo::default();
                assert_eq!(
                    dec.decode_frame_no_delay(ptr::null(), 0, dst.as_mut_ptr(), &mut info),
                    ffi::DECODING_STATE::dsErrorFree.repr
                );
                if info.iBufferStatus == 1 {
                    frames.push(copy_yuv_planes(&dst, &info));
                }
                let mut rem = 0i32;
                assert_eq!(
                    dec.get_option(
                        ffi::DECODER_OPTION::DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER,
                        ptr::from_mut(&mut rem).cast(),
                    ),
                    CM_RESULT_SUCCESS as isize
                );
                for _ in 0..rem {
                    let mut fdst = [ptr::null_mut(); 3];
                    let mut finfo = ffi::SBufferInfo::default();
                    assert_eq!(
                        dec.flush_frame(fdst.as_mut_ptr(), &mut finfo),
                        ffi::DECODING_STATE::dsErrorFree.repr
                    );
                    if finfo.iBufferStatus == 1 {
                        frames.push(copy_yuv_planes(&fdst, &finfo));
                    }
                }
                assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS as isize);
                wels_destroy_decoder(decoder);
                frames
            };

            let st_frames = run_cxx(1);
            let mt_frames = run_cxx(4);
            assert_eq!(st_frames.len(), 36);
            assert_eq!(mt_frames.len(), 36);
            assert_eq!(mt_frames, st_frames);
        }
    }
}
