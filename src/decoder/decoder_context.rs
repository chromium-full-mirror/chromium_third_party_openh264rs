// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

// Copyright (c) 2013, Cisco Systems
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without modification,
// are permitted provided that the following conditions are met:
//
// * Redistributions of source code must retain the above copyright notice, this
//   list of conditions and the following disclaimer.
//
// * Redistributions in binary form must reproduce the above copyright notice, this
//   list of conditions and the following disclaimer in the documentation and/or
//   other materials provided with the distribution.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
// ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
// WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
// DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR
// ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
// LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON
// ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
// (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
// SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

//! Master decoder execution context, function dispatch tables, DPB memory pool management,
//! bitstream demuxing, and statistics aggregation.

use std::sync::Arc;

use crate::decoder::bit_stream::BsReader;
use crate::decoder::decode_slice::IntraPredConstraint;
use crate::decoder::error_concealment::ERROR_CON_IDC;
use crate::decoder::frame_job::{InlinePartialPic, SliceJob, WorkerState};
use crate::decoder::parse_mb_syn_cavlc::SVlcTable;
use crate::decoder::pic_queue::{DpbEntry, ProgressivePicPool};
use crate::decoder::progressive_pic::ColocMetaCache;
use crate::decoder::reorder_queue::{FrameDpbSnapshot, OutputHandle, ReorderQueue};
use crate::decoder::slice::EWelsSliceType;
use crate::safe::plane::PlaneCursorMut;

// ---------------------------------------------------------------------------
// Constants & Defines
// ---------------------------------------------------------------------------

pub const IMinInt32: i32 = -0x7FFFFFFF;

pub const SPS_PPS_BS_SIZE: usize = 128;

pub const MAX_REF_PIC_COUNT: usize = 16;
pub const MAX_DPB_COUNT: usize = MAX_REF_PIC_COUNT + 1; // 17
pub const MAX_SPS_COUNT: usize = 32;
pub const MAX_PPS_COUNT: usize = 256;
pub const MAX_LAYER_NUM: usize = 8;
pub const LIST_0: usize = 0;
pub const LIST_A: usize = 2;
pub const WELS_CONTEXT_COUNT: usize = 460;

// Prediction Mode Index Identifiers
pub const I16_PRED_V: usize = 0;
pub const I16_PRED_H: usize = 1;
pub const I16_PRED_DC: usize = 2;
pub const I16_PRED_P: usize = 3;
pub const I16_PRED_DC_L: usize = 4;
pub const I16_PRED_DC_T: usize = 5;
pub const I16_PRED_DC_128: usize = 6;

pub const I4_PRED_V: usize = 0;
pub const I4_PRED_H: usize = 1;
pub const I4_PRED_DC: usize = 2;
pub const I4_PRED_DDL: usize = 3;
pub const I4_PRED_DDR: usize = 4;
pub const I4_PRED_VR: usize = 5;
pub const I4_PRED_HD: usize = 6;
pub const I4_PRED_VL: usize = 7;
pub const I4_PRED_HU: usize = 8;

pub const C_PRED_DC: usize = 0;
pub const C_PRED_H: usize = 1;
pub const C_PRED_V: usize = 2;
pub const C_PRED_P: usize = 3;
pub const C_PRED_DC_T: usize = 5;

// `FEEDBACK_VCL_NAL_IN_AU` — `codec_app_def.h:190-194`, values reported by
// `DECODER_OPTION_VCL_NAL`.
pub const FEEDBACK_VCL_NAL: i32 = 1;
pub const FEEDBACK_UNKNOWN_NAL: i32 = 2;

// ---------------------------------------------------------------------------
// CABAC & Bitstream Data Structures
// ---------------------------------------------------------------------------

pub use crate::decoder::cabac_decoder::{SWelsCabacCtx, SWelsCabacDecEngine};

pub use crate::decoder::bit_stream::RawDataBuffer;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SSpsBsInfo {
    pub pSpsBsBuf: [u8; SPS_PPS_BS_SIZE],
    pub iSpsId: i32,
    pub uiSpsBsLen: u16,
}

impl Default for SSpsBsInfo {
    fn default() -> Self {
        Self {
            pSpsBsBuf: [0u8; SPS_PPS_BS_SIZE],
            iSpsId: 0,
            uiSpsBsLen: 0,
        }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub struct SPpsBsInfo {
    pub pPpsBsBuf: [u8; SPS_PPS_BS_SIZE],
    pub iPpsId: i32,
    pub uiPpsBsLen: u16,
}

impl Default for SPpsBsInfo {
    fn default() -> Self {
        Self {
            pPpsBsBuf: [0u8; SPS_PPS_BS_SIZE],
            iPpsId: 0,
            uiPpsBsLen: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// Function Pointer Dispatch Types
// ---------------------------------------------------------------------------

pub type PGetIntraPredFunc = Option<fn(pred: &mut PlaneCursorMut<'_>)>;
pub type PIdctResAddPredFunc = Option<fn(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16])>;
pub type PIdctResAddPred8x8Func = Option<fn(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64])>;
pub type PIdctFourResAddPredFunc =
    Option<fn(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6])>;
pub type PGetIntraPred8x8Func =
    Option<fn(pred: &mut PlaneCursorMut<'_>, bTLAvail: bool, bTRAvail: bool)>;

// ---------------------------------------------------------------------------
// Auxiliary Data Structures
// ---------------------------------------------------------------------------

pub use crate::decoder::error_concealment::SCopyFunc;

/// The per-slice deblocking scratch — C++ `SDeblockingFilter`
/// (`decoder_context.h:214-223`).
#[derive(Copy, Clone, Default)]
pub struct SDeblockingFilter {
    pub eSliceType: i32,
    pub iSliceAlphaC0Offset: i8,
    pub iSliceBetaOffset: i8,
    pub iChromaQP: [i8; 2],
    pub iLumaQP: i8,
}

pub use crate::decoder::parameter_sets::SPosOffset;

pub use crate::decoder::parameter_sets::{SPps, SSps, SSubsetSps};

pub use crate::decoder::nalu::{SNalUnit, SNalUnitHeader, SNalUnitHeaderExt};

pub use crate::decoder::slice::SSliceHeader;

/// Allocates `[val; N]` directly on the heap via `Vec`, avoiding an `N`-element
/// temporary array on the caller's stack.
fn boxed_array<T: Clone, const N: usize>(val: T) -> Box<[T; N]> {
    let Ok(arr) = vec![val; N].into_boxed_slice().try_into() else {
        unreachable!()
    };
    arr
}

pub struct SWelsDecoderSpsPpsCTX {
    pub sSpsBuffer: Box<[Option<Arc<SSps>>; MAX_SPS_COUNT + 1]>,
    pub sPpsBuffer: Box<[Option<Arc<SPps>>; MAX_PPS_COUNT + 1]>,
    pub sSubsetSpsBuffer: Box<[Option<Arc<SSubsetSps>>; MAX_SPS_COUNT + 1]>,
    pub sPrefixNal: SNalUnit,
    /// Which SPS each dependency layer activated, as an id. Distinct [`SpsRef`]s
    /// name distinct slots, so `SpsRef` equality is SPS identity.
    pub pActiveLayerSps: [Option<SpsRef>; MAX_LAYER_NUM],
    pub bAvcBasedFlag: bool,
    pub bSpsExistAheadFlag: bool,
    pub bSubspsExistAheadFlag: bool,
    pub bPpsExistAheadFlag: bool,
    pub bSpsAvailFlags: [bool; MAX_SPS_COUNT],
    pub bSubspsAvailFlags: [bool; MAX_SPS_COUNT],
    pub bPpsAvailFlags: [bool; MAX_PPS_COUNT],
    pub iOverwriteFlags: i32,
    /// Monotonic counter bumped whenever an SPS, SubsetSPS, or PPS slot in
    /// `sSpsBuffer` / `sSubsetSpsBuffer` / `sPpsBuffer` is written or reset, so
    /// cached dequantization tables invalidate even when a parameter set is
    /// replaced under the same id.
    pub uiParamSetGeneration: u64,
}

impl SWelsDecoderSpsPpsCTX {
    #[inline]
    pub fn bump_generation(&mut self) {
        self.uiParamSetGeneration = self.uiParamSetGeneration.wrapping_add(1);
    }

    #[inline]
    pub fn sps_arc(&self, r: Option<SpsRef>) -> Option<Arc<SSps>> {
        let r = r?;
        if r.id < 0 || r.id as usize >= MAX_SPS_COUNT + 1 {
            return None;
        }
        let i = r.id as usize;
        if r.subset {
            self.sSubsetSpsBuffer[i]
                .as_ref()
                .map(|sub| Arc::new(sub.sSps))
        } else {
            self.sSpsBuffer[i].clone()
        }
    }

    #[inline]
    pub fn pps_arc(&self, id: Option<i32>) -> Option<Arc<SPps>> {
        let id = id?;
        if id < 0 || id as usize >= MAX_PPS_COUNT + 1 {
            return None;
        }
        self.sPpsBuffer[id as usize].clone()
    }

    #[inline]
    pub fn set_sps(&mut self, id: usize, sps: SSps) {
        self.sSpsBuffer[id] = Some(Arc::new(sps));
    }

    #[inline]
    pub fn set_pps(&mut self, id: usize, pps: SPps) {
        self.sPpsBuffer[id] = Some(Arc::new(pps));
    }

    #[inline]
    pub fn set_subset_sps(&mut self, id: usize, sub: SSubsetSps) {
        self.sSubsetSpsBuffer[id] = Some(Arc::new(sub));
    }

    #[cfg(test)]
    pub fn sps_mut(&mut self, id: usize) -> &mut SSps {
        Arc::make_mut(self.sSpsBuffer[id].get_or_insert_with(|| Arc::new(SSps::default())))
    }

    #[cfg(test)]
    pub fn pps_mut(&mut self, id: usize) -> &mut SPps {
        Arc::make_mut(self.sPpsBuffer[id].get_or_insert_with(|| Arc::new(SPps::default())))
    }

    #[cfg(test)]
    pub fn subset_sps_mut(&mut self, id: usize) -> &mut SSubsetSps {
        Arc::make_mut(
            self.sSubsetSpsBuffer[id].get_or_insert_with(|| Arc::new(SSubsetSps::default())),
        )
    }

    /// The all-zero parameter-set context, distinct from
    /// [`SWelsDecoderSpsPpsCTX::default`], where `bAvcBasedFlag` is `true`.
    pub fn memset_zero() -> Self {
        Self {
            sSpsBuffer: boxed_array(None),
            sPpsBuffer: boxed_array(None),
            sSubsetSpsBuffer: boxed_array(None),
            sPrefixNal: SNalUnit::default(),
            pActiveLayerSps: [None; MAX_LAYER_NUM],
            bAvcBasedFlag: false,
            bSpsExistAheadFlag: false,
            bSubspsExistAheadFlag: false,
            bPpsExistAheadFlag: false,
            bSpsAvailFlags: [false; MAX_SPS_COUNT],
            bSubspsAvailFlags: [false; MAX_SPS_COUNT],
            bPpsAvailFlags: [false; MAX_PPS_COUNT],
            iOverwriteFlags: 0,
            uiParamSetGeneration: 0,
        }
    }
}

impl Default for SWelsDecoderSpsPpsCTX {
    fn default() -> Self {
        Self {
            sSpsBuffer: boxed_array(None),
            sPpsBuffer: boxed_array(None),
            sSubsetSpsBuffer: boxed_array(None),
            sPrefixNal: SNalUnit::default(),
            pActiveLayerSps: [None; MAX_LAYER_NUM],
            bAvcBasedFlag: true,
            bSpsExistAheadFlag: false,
            bSubspsExistAheadFlag: false,
            bPpsExistAheadFlag: false,
            bSpsAvailFlags: [false; MAX_SPS_COUNT],
            bSubspsAvailFlags: [false; MAX_SPS_COUNT],
            bPpsAvailFlags: [false; MAX_PPS_COUNT],
            iOverwriteFlags: 0,
            uiParamSetGeneration: 0,
        }
    }
}

/// The decoder picture buffer's reference lists, storing frontend [`DpbEntry`]
/// handles (which own a [`PicReader`](crate::decoder::progressive_pic::PicReader)
/// pinning the underlying progressive picture).
#[derive(Debug, Clone)]
pub struct SRefPic {
    pub pRefList: [[Option<DpbEntry>; MAX_DPB_COUNT]; LIST_A],
    pub pShortRefList: [[Option<DpbEntry>; MAX_DPB_COUNT]; LIST_A],
    pub pLongRefList: [[Option<DpbEntry>; MAX_DPB_COUNT]; LIST_A],
    pub uiRefCount: [u8; LIST_A],
    pub uiShortRefCount: [u8; LIST_A],
    pub uiLongRefCount: [u8; LIST_A],
    pub iMaxLongTermFrameIdx: i32,
}

impl SRefPic {
    /// The all-zero reference-list set, distinct from [`SRefPic::default`], whose
    /// `iMaxLongTermFrameIdx` is `-1`.
    pub fn memset_zero() -> Self {
        Self {
            pRefList: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            pShortRefList: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            pLongRefList: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            uiRefCount: [0; LIST_A],
            uiShortRefCount: [0; LIST_A],
            uiLongRefCount: [0; LIST_A],
            iMaxLongTermFrameIdx: 0,
        }
    }
}

impl Default for SRefPic {
    fn default() -> Self {
        Self {
            pRefList: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            pShortRefList: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            pLongRefList: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            uiRefCount: [0; LIST_A],
            uiShortRefCount: [0; LIST_A],
            uiLongRefCount: [0; LIST_A],
            iMaxLongTermFrameIdx: -1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct SWelsLastDecPicInfo {
    pub sLastNalHdrExt: SNalUnitHeaderExt,
    pub sLastSliceHeader: SSliceHeader,
    pub iPrevPicOrderCntMsb: i32,
    pub iPrevPicOrderCntLsb: i32,
    /// `FrameNumOffset` of the previous picture in decoding order (8.2.1.2 / 8.2.1.3).
    pub iPrevFrameNumOffset: i32,
    /// `frame_num` of the previous picture in decoding order for 8.2.1 (`prevFrameNum`),
    /// distinct from `iPrevFrameNum` (`PrevRefFrameNum`, updated only on reference pictures).
    pub iPrevPocFrameNum: i32,
    /// Current picture's derived 8.2.1 POC values, committed to `prev*` after picture decode.
    pub iCurPicOrderCntMsb: i32,
    pub iCurTopFieldOrderCnt: i32,
    pub iCurBottomFieldOrderCnt: i32,
    pub iCurFrameNumOffset: i32,
    pub iCurFramePoc: i32,
    pub iCurPicFrameNum: i32,
    pub iCurPicRawPocLsb: i32,
    pub uiCurPicNalRefIdc: u8,
    pub bCurPicIsIdr: bool,
    pub bPrevRefHasMmco5: bool,
    pub bPrevPicHasMmco5: bool,
    /// The last picture handed to the DPB, pinned via [`DpbEntry`].
    pub pPreviousDecodedPictureInDpb: Option<DpbEntry>,
    pub iPrevFrameNum: i32,
    pub bLastHasMmco5: bool,
}

impl Default for SWelsLastDecPicInfo {
    fn default() -> Self {
        Self {
            sLastNalHdrExt: SNalUnitHeaderExt::default(),
            sLastSliceHeader: SSliceHeader::default(),
            iPrevPicOrderCntMsb: 0,
            iPrevPicOrderCntLsb: 0,
            iPrevFrameNumOffset: 0,
            iPrevPocFrameNum: 0,
            iCurPicOrderCntMsb: 0,
            iCurTopFieldOrderCnt: 0,
            iCurBottomFieldOrderCnt: 0,
            iCurFrameNumOffset: 0,
            iCurFramePoc: 0,
            iCurPicFrameNum: 0,
            iCurPicRawPocLsb: 0,
            uiCurPicNalRefIdc: 0,
            bCurPicIsIdr: false,
            bPrevRefHasMmco5: false,
            bPrevPicHasMmco5: false,
            pPreviousDecodedPictureInDpb: None,
            iPrevFrameNum: -1,
            bLastHasMmco5: false,
        }
    }
}

pub use crate::api::codec_api::{SBufferInfo, SBufferInfoUsrData};

/// The value half of [`SBufferInfo`] stored while a decoded picture waits in
/// [`ReorderQueue`] for display reordering or FIFO flush.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct SBufferedBufferInfo {
    pub iBufferStatus: i32,
    pub uiInBsTimeStamp: u64,
    pub uiOutYuvTimeStamp: u64,
    pub UsrData: SBufferInfoUsrData,
}

impl SBufferedBufferInfo {
    #[inline]
    pub fn from_buffer_info(info: &SBufferInfo) -> Self {
        Self {
            iBufferStatus: info.iBufferStatus,
            uiInBsTimeStamp: info.uiInBsTimeStamp,
            uiOutYuvTimeStamp: info.uiOutYuvTimeStamp,
            UsrData: info.UsrData,
        }
    }

    #[inline]
    pub fn into_buffer_info(self) -> SBufferInfo {
        SBufferInfo {
            iBufferStatus: self.iBufferStatus,
            uiInBsTimeStamp: self.uiInBsTimeStamp,
            uiOutYuvTimeStamp: self.uiOutYuvTimeStamp,
            UsrData: self.UsrData,
            pDst: [std::ptr::null(); 3],
        }
    }
}

/// The parse-only output buffers, owned.
#[repr(C)]
#[derive(Debug, Default, Clone)]
pub struct ParseOnlyBsBuffers {
    pub iNalNum: i32,
    /// Per-NAL lengths, `iNalNum` used of `len()` allocated. `ExpandBsLenBuffer`
    /// grows it.
    pub pNalLenInByte: Vec<i32>,
    /// The parse-only destination buffer, initialized to `MAX_ACCESS_UNIT_CAPACITY`
    /// bytes and populated by `ParseOnly` decoding (`SParserBsInfo::dst_buf` reads it).
    pub pDstBuff: Vec<u8>,
    pub iSpsWidthInPixel: i32,
    pub iSpsHeightInPixel: i32,
    pub uiInBsTimeStamp: u64,
    pub uiOutBsTimeStamp: u64,
}

pub use crate::api::codec_api::SDecoderStatistics;

pub use crate::common::wels_trace::SLogContext;

pub use crate::api::codec_api::VIDEO_BITSTREAM_TYPE;

pub use crate::api::codec_api::SDecodingParam;

pub use crate::decoder::nalu::SAccessUnit;

/// The access unit under construction. `None` before `WelsInitStaticMemory` and
/// after `WelsFreeStaticMemory`.
#[inline]
pub fn cur_au(au: &mut Option<Box<SAccessUnit>>) -> Option<&mut SAccessUnit> {
    au.as_deref_mut()
}

/// Returns a reference to the [`ProgressivePicPool`] if allocated.
#[inline]
pub fn pic_pool_mut(pCtx: &mut SWelsDecoderContext) -> Option<&mut ProgressivePicPool> {
    pCtx.pPicBuff.as_deref_mut()
}

/// Which SPS buffer an id names, and the id.
///
/// Two arrays hold them: `sSpsBuffer` for AVC and `sSubsetSpsBuffer` for SVC,
/// selected by the NAL's extension flag.
#[repr(C)]
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub struct SpsRef {
    pub id: i32,
    /// `true` when the entry is `sSubsetSpsBuffer[id].sSps`.
    pub subset: bool,
}

/// The SPS an [`SpsRef`] names, or `None` when there is none.
#[inline]
pub fn sps_of(ps: &SWelsDecoderSpsPpsCTX, r: Option<SpsRef>) -> Option<&SSps> {
    let r = r?;
    if r.id < 0 || r.id as usize >= MAX_SPS_COUNT + 1 {
        return None;
    }
    let i = r.id as usize;
    if r.subset {
        ps.sSubsetSpsBuffer[i].as_deref().map(|sub| &sub.sSps)
    } else {
        ps.sSpsBuffer[i].as_deref()
    }
}

/// The [`SpsRef`] an id resolves to, or `None` where [`sps_of`] answers `None`.
#[inline]
pub fn sps_ref_of(ps: &SWelsDecoderSpsPpsCTX, r: Option<SpsRef>) -> Option<SpsRef> {
    if sps_of(ps, r).is_some() { r } else { None }
}

/// The PPS an id names, or `None` when there is none. [`sps_of`]'s shape.
#[inline]
pub fn pps_of(ps: &SWelsDecoderSpsPpsCTX, id: Option<i32>) -> Option<&SPps> {
    let id = id?;
    if id < 0 || id as usize >= MAX_PPS_COUNT + 1 {
        return None;
    }
    ps.sPpsBuffer[id as usize].as_deref()
}

/// The subset SPS an id names, or `None` when there is none. [`sps_of`]'s shape.
#[inline]
pub fn subset_sps_of(ps: &SWelsDecoderSpsPpsCTX, id: Option<i32>) -> Option<&SSubsetSps> {
    let id = id?;
    if id < 0 || id as usize >= MAX_SPS_COUNT + 1 {
        return None;
    }
    ps.sSubsetSpsBuffer[id as usize].as_deref()
}

/// The active SPS.
#[inline]
pub fn active_sps(ps: &SWelsDecoderSpsPpsCTX, active: Option<SpsRef>) -> Option<&SSps> {
    sps_of(ps, active)
}

/// The active PPS.
#[inline]
pub fn active_pps(ps: &SWelsDecoderSpsPpsCTX, active: Option<i32>) -> Option<&SPps> {
    pps_of(ps, active)
}

/// `pCtx->pParam->bParseOnly`.
#[inline]
pub fn parse_only(pParam: &SDecodingParam) -> bool {
    pParam.bParseOnly
}

/// `pCtx->pParam->eEcActiveIdc`.
#[inline]
pub fn ec_active_idc(pParam: &SDecodingParam) -> ERROR_CON_IDC {
    pParam.eEcActiveIdc
}

/// Returns a mutable reference to parse-only buffers, or `None` when not in parse-only mode.
#[inline]
pub fn parser_bs(bs: &mut Option<Box<ParseOnlyBsBuffers>>) -> Option<&mut ParseOnlyBsBuffers> {
    bs.as_deref_mut()
}

/// The slice header the decode loop last started on, resolved from
/// [`SWelsDecoderContext::slice_hdr_nal`].
#[cfg(test)]
#[inline]
pub fn slice_header_of(pCtx: &SWelsDecoderContext) -> Option<&SSliceHeader> {
    let i = pCtx.slice_hdr_nal?;
    pCtx.access_unit
        .as_deref()
        .and_then(|au| au.node(i))
        .map(|nal| &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader)
}

/// Whether an access unit exists and has at least one NAL queued in it.
#[inline]
pub fn au_has_nals(pCtx: &mut SWelsDecoderContext) -> bool {
    matches!(cur_au(&mut pCtx.access_unit), Some(au) if au.uiAvailUnitsNum > 0)
}

/// Ends the access unit at the last NAL parsed and flags it ready for decode.
/// Returns whether there was an access unit to end.
#[inline]
pub fn mark_au_ready(pCtx: &mut SWelsDecoderContext) -> bool {
    match cur_au(&mut pCtx.access_unit) {
        Some(au) if au.uiAvailUnitsNum > 0 => {
            au.uiEndPos = au.uiAvailUnitsNum - 1;
            pCtx.bAuReadyFlag = true;
            true
        }
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// The slice's view of the worker state
// ---------------------------------------------------------------------------

/// Coded-MB coefficient slots buffered between entropy decode and sample
/// reconstruction in slice decode (128 × 768 B = 96 KiB, L2-resident).
pub const RECON_COEFF_BATCH: usize = 128;

/// Everything the per-macroblock tree reads and mutates during slice decoding,
/// completely decoupled from frontend [`SWelsDecoderContext`] and [`SWelsDecoderSpsPpsCTX`].
///
/// Parameter sets (`sps`, `pps`) are pinned immutable borrows from the job's `Arc`s.
pub struct SliceCtx<'a> {
    pub sRawData: &'a RawDataBuffer,
    pub rbsp: &'a [u8],
    pub sCabacDecEngine: &'a mut SWelsCabacDecEngine,
    pub pCabacCtx: &'a mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    pub bMbRefConcealed: &'a mut bool,
    pub iErrorCode: &'a mut i32,
    pub iTotalNumMbRec: &'a mut i32,
    pub sps: &'a SSps,
    pub pps: &'a SPps,
    pub pVlcTable: &'a SVlcTable,
    pub pDequant_coeff_buffer4x4: &'a [[[u32; 16]; 52]; 6],
    pub pDequant_coeff_buffer8x8: &'a [[[u16; 64]; 6]; 6],
    pub pGetI16x16LumaPredFunc: &'a [PGetIntraPredFunc; 7],
    pub pGetI4x4LumaPredFunc: &'a [PGetIntraPredFunc; 14],
    pub pGetIChromaPredFunc: &'a [PGetIntraPredFunc; 7],
    pub pGetI8x8LumaPredFunc: &'a [PGetIntraPred8x8Func; 14],
    pub pIdctResAddPredFunc: PIdctResAddPredFunc,
    pub pIdctFourResAddPredFunc: PIdctFourResAddPredFunc,
    pub pIdctResAddPredFunc8x8: PIdctResAddPred8x8Func,
    pub eSliceType: EWelsSliceType,
    pub eIntraPredConstraint: IntraPredConstraint,
    pub bAvcBasedFlag: bool,
    pub bUseScalingList: bool,
    pub bDequantCoeff4x4Init: bool,
    pub bRPLRError: bool,
    pub bParseOnly: bool,
    pub bEcActive: bool,
    pub iCurSeqIntervalMaxPicWidth: i32,
    pub(crate) coloc_cache: ColocMetaCache<'a>,
}

impl<'a> SliceCtx<'a> {
    /// The pinned SPS's `uiChromaFormatIdc`.
    #[inline(always)]
    pub fn uiChromaFormatIdc(&self) -> u8 {
        self.sps.uiChromaFormatIdc
    }

    /// The pinned PPS's `bTransform8x8ModeFlag`.
    #[inline(always)]
    pub fn bTransform8x8ModeFlag(&self) -> bool {
        self.pps.bTransform8x8ModeFlag
    }
}

// ---------------------------------------------------------------------------
// Master Decoder Context
// ---------------------------------------------------------------------------

pub struct SWelsDecoderContext {
    pub sLogCtx: SLogContext,
    pub sRawData: RawDataBuffer,
    pub sSavedData: RawDataBuffer,
    /// The decoding parameters, owned.
    ///
    /// Written by [`DecoderConfigParam`](crate::decoder::decoder_core::DecoderConfigParam)
    /// from `Initialize`; `SetOption(DECODER_OPTION_ERROR_CON_IDC)` writes
    /// `eEcActiveIdc` alone.
    pub pParam: SDecodingParam,
    pub uiCpuFlag: u32,
    pub eVideoType: VIDEO_BITSTREAM_TYPE,
    pub bHaveGotMemory: bool,
    pub iImgWidthInPixel: i32,
    pub iImgHeightInPixel: i32,
    pub iLastImgWidthInPixel: i32,
    pub iLastImgHeightInPixel: i32,
    pub bFreezeOutput: bool,
    pub sCurNalHead: SNalUnitHeader,
    pub eSliceType: EWelsSliceType,

    pub bUsedAsRef: bool,
    pub iFrameNum: i32,
    pub iErrorCode: i32,
    /// Most recently emitted output picture handle (pinning its `Arc<ProgressivePic>`).
    pub last_output_pic: Option<OutputHandle>,
    pub sRefPic: SRefPic,
    pub sBs: BsReader,
    pub sSpsPpsCtx: SWelsDecoderSpsPpsCTX,
    pub sFrameCrop: SPosOffset,
    /// Progressive picture pool owned by the frontend.
    pub pPicBuff: Option<Box<ProgressivePicPool>>,
    pub iPicQueueNumber: i32,
    /// The access unit under construction, owned. Reach it with [`cur_au`].
    pub access_unit: Option<Box<SAccessUnit>>,
    /// The active parameter sets, as ids into the two buffers. `None` before the
    /// first slice header; [`active_sps`] and [`active_pps`] resolve them.
    pub active_sps: Option<SpsRef>,
    pub active_pps: Option<i32>,
    /// The NAL whose slice header the decode loop last started on.
    /// `None` before the first slice decode.
    pub slice_hdr_nal: Option<usize>,
    pub uiNalRefIdc: u8,
    pub iPicWidthReq: i32,
    pub iPicHeightReq: i32,
    pub uiTargetDqId: u8,
    pub bEndOfStreamFlag: bool,
    pub bInstantDecFlag: bool,
    pub bInitialDqLayersMem: bool,
    pub bOnlyOneLayerInCurAuFlag: bool,
    pub iTotalNumMbRec: i32,
    pub bParamSetsLostFlag: bool,
    pub bCurAuContainLtrMarkSeFlag: bool,
    pub iFrameNumOfAuMarkedLtr: i32,
    pub uiCurIdrPicId: u16,
    pub bNewSeqBegin: bool,
    pub bNextNewSeqBegin: bool,
    /// `CWelsDecoderImpl::iStreamSeqNum`, owned.
    pub pStreamSeqNum: i32,
    pub iSeqNum: i32,
    pub bFramePending: bool,
    pub bFrameFinish: bool,
    pub sSpsBsInfo: Box<[SSpsBsInfo; MAX_SPS_COUNT]>,
    pub sSubsetSpsBsInfo: Box<[SSpsBsInfo; MAX_SPS_COUNT]>,
    pub sPpsBsInfo: Box<[SPpsBsInfo; MAX_PPS_COUNT]>,
    /// The parse-only descriptor, **owned** and reached through [`parser_bs`].
    /// `None` outside parse-only mode.
    pub pParserBsInfo: Option<Box<ParseOnlyBsBuffers>>,
    pub sCopyFunc: SCopyFunc,
    pub iCurSeqIntervalTargetDependId: i32,
    pub iCurSeqIntervalMaxPicWidth: i32,
    pub iCurSeqIntervalMaxPicHeight: i32,
    pub iFeedbackVclNalInAu: i32,
    pub iFeedbackTidInAu: i32,
    pub iFeedbackNalRefIdc: i32,
    pub bAuReadyFlag: bool,
    pub bPrintFrameErrorTraceFlag: bool,
    pub iIgnoredErrorInfoPacketCount: i32,
    /// `CWelsDecoderImpl::sLastDecPicInfo`, owned. Initialised at context
    /// construction to `SWelsLastDecPicInfo::default()`.
    pub pLastDecPicInfo: SWelsLastDecPicInfo,
    pub dDecTime: f64,
    /// `CWelsDecoderImpl::sDecoderStatistics`, owned. Handed out whole by
    /// `DECODER_OPTION_GET_STATISTICS`.
    pub pDecoderStatistics: SDecoderStatistics,
    pub iMbEcedNum: i32,
    pub iMbEcedPropNum: i32,
    pub iMbNum: i32,
    pub bRPLRError: bool,
    pub uiTimeStamp: u64,
    /// Inline synchronous worker execution state (`threads <= 1`).
    pub inline_worker: Box<WorkerState>,
    /// Open partial picture across split `decode_no_delay` / `decode(None)` calls.
    pub inline_partial: Option<InlinePartialPic>,
    /// Reusable slice-job builder buffer for each frame dispatch.
    pub slice_jobs_scratch: Vec<SliceJob>,
    /// Dynamic display-reordering and FIFO emission queue.
    pub reorder_queue: ReorderQueue,
    /// Pre-`DecodeFinishUpdate` DPB/SPS snapshot captured immediately after
    /// completing a frame (used by `ReorderPicturesInDisplay` / inline commit
    /// so a same-ID SPS overwrite on the next AU cannot retroactively alter it).
    pub last_frame_dpb_snapshot: Option<FrameDpbSnapshot>,
    /// Configured frame-pipelined worker count (`0`/`1` = synchronous inline,
    /// `2..=8` = persistent worker pool).
    pub pipeline_threads: i32,
}

impl Default for SWelsDecoderContext {
    fn default() -> Self {
        Self {
            sLogCtx: SLogContext::default(),
            sRawData: RawDataBuffer::default(),
            sSavedData: RawDataBuffer::default(),
            pParam: SDecodingParam::default(),
            uiCpuFlag: 0,
            eVideoType: VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_AVC,
            bHaveGotMemory: false,
            iImgWidthInPixel: 0,
            iImgHeightInPixel: 0,
            iLastImgWidthInPixel: 0,
            iLastImgHeightInPixel: 0,
            bFreezeOutput: false,
            sCurNalHead: SNalUnitHeader::default(),
            eSliceType: EWelsSliceType::P_SLICE,
            bUsedAsRef: false,
            iFrameNum: 0,
            iErrorCode: 0,
            last_output_pic: None,
            sRefPic: SRefPic::memset_zero(),
            sBs: BsReader::default(),
            sSpsPpsCtx: SWelsDecoderSpsPpsCTX::memset_zero(),
            sFrameCrop: SPosOffset::default(),
            pPicBuff: None,
            iPicQueueNumber: 0,
            access_unit: None,
            active_sps: None,
            active_pps: None,
            slice_hdr_nal: None,
            uiNalRefIdc: 0,
            iPicWidthReq: 0,
            iPicHeightReq: 0,
            uiTargetDqId: 0,
            bEndOfStreamFlag: false,
            bInstantDecFlag: false,
            bInitialDqLayersMem: false,
            bOnlyOneLayerInCurAuFlag: false,
            iTotalNumMbRec: 0,
            bParamSetsLostFlag: false,
            bCurAuContainLtrMarkSeFlag: false,
            iFrameNumOfAuMarkedLtr: 0,
            uiCurIdrPicId: 0,
            bNewSeqBegin: false,
            bNextNewSeqBegin: false,
            pStreamSeqNum: 0,
            iSeqNum: 0,
            bFramePending: false,
            bFrameFinish: false,
            sSpsBsInfo: boxed_array(SSpsBsInfo::default()),
            sSubsetSpsBsInfo: boxed_array(SSpsBsInfo::default()),
            sPpsBsInfo: boxed_array(SPpsBsInfo::default()),
            pParserBsInfo: None,
            sCopyFunc: SCopyFunc::memset_zero(),
            iCurSeqIntervalTargetDependId: 0,
            iCurSeqIntervalMaxPicWidth: 0,
            iCurSeqIntervalMaxPicHeight: 0,
            iFeedbackVclNalInAu: 0,
            iFeedbackTidInAu: 0,
            iFeedbackNalRefIdc: 0,
            bAuReadyFlag: false,
            bPrintFrameErrorTraceFlag: false,
            iIgnoredErrorInfoPacketCount: 0,
            pLastDecPicInfo: SWelsLastDecPicInfo::default(),
            dDecTime: 0.0,
            pDecoderStatistics: SDecoderStatistics::default(),
            iMbEcedNum: 0,
            iMbEcedPropNum: 0,
            iMbNum: 0,
            bRPLRError: false,
            uiTimeStamp: 0,
            inline_worker: WorkerState::new_empty_boxed(),
            inline_partial: None,
            slice_jobs_scratch: Vec::new(),
            reorder_queue: ReorderQueue::new(),
            last_frame_dpb_snapshot: None,
            pipeline_threads: 0,
        }
    }
}

impl SWelsDecoderContext {
    /// The context on the heap — it is far too large to want on the stack.
    pub fn new_boxed() -> Box<Self> {
        Box::new(Self::default())
    }

    /// Clears `is_complete` for any live DPB slot matching `frame_id`.
    pub fn mark_dpb_entry_incomplete(&mut self, frame_id: u64) {
        if frame_id == 0 {
            return;
        }
        for i in 0..(self.sRefPic.uiShortRefCount[LIST_0] as usize).min(MAX_DPB_COUNT) {
            if let Some(entry) = &mut self.sRefPic.pShortRefList[LIST_0][i]
                && entry.frame_id == frame_id
            {
                entry.is_complete = false;
            }
        }
        for i in 0..(self.sRefPic.uiLongRefCount[LIST_0] as usize).min(MAX_DPB_COUNT) {
            if let Some(entry) = &mut self.sRefPic.pLongRefList[LIST_0][i]
                && entry.frame_id == frame_id
            {
                entry.is_complete = false;
            }
        }
        if let Some(prev) = &mut self.pLastDecPicInfo.pPreviousDecodedPictureInDpb
            && prev.frame_id == frame_id
        {
            prev.is_complete = false;
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decode_mb_aux::idct_res_add_pred;

    #[test]
    fn test_decoder_constants() {
        assert_eq!(IMinInt32, -0x7FFFFFFF);
        assert_eq!(MAX_DPB_COUNT, 17);
    }

    #[test]
    fn test_idct_res_add_pred_c() {
        let mut pred = [128u8; 16];
        let rs = [0i16; 16];
        idct_res_add_pred(&mut PlaneCursorMut::new(&mut pred, 0, 4), &rs);
        for &val in &pred {
            assert_eq!(val, 128);
        }
    }

    /// The context is born with no active SPS.
    #[test]
    fn the_context_is_born_with_no_active_sps() {
        let ctx = SWelsDecoderContext::new_boxed();
        assert!(
            ctx.active_sps.is_none(),
            "active_sps was {:?}; the C's memset leaves a null SSps*",
            ctx.active_sps
        );
        // The prefix NAL's VCL arm, which nothing writes and nothing reads.
        assert!(
            ctx.sSpsPpsCtx
                .sPrefixNal
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .sps_ref
                .is_none()
        );
    }

    #[test]
    fn test_sps_pps_defaults() {
        let sps_pps_ctx = SWelsDecoderSpsPpsCTX::default();
        assert!(sps_pps_ctx.bAvcBasedFlag);
    }

    #[test]
    fn test_pic_buff_creation_and_destruction() {
        let mut ctx = SWelsDecoderContext::new_boxed();

        ctx.pPicBuff = ProgressivePicPool::try_new(false, 4, 64, 64).map(Box::new);
        assert!(ctx.pPicBuff.is_some());
        assert_eq!(pic_pool_mut(&mut ctx).map(|pool| pool.capacity()), Some(4));

        ctx.pPicBuff = None;
        assert!(ctx.pPicBuff.is_none());
    }
}
