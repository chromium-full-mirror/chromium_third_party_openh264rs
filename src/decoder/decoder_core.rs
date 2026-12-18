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

#![forbid(unsafe_code)]
/*
 *      decoder_core.rs: Wels decoder framework core implementation in Rust
 */
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]

use std::ffi::c_void;

// Constants
pub const MIN_ACCESS_UNIT_CAPACITY: usize = 262144;
pub const MAX_ACCESS_UNIT_CAPACITY: usize = 4194304;
/// Hard ceiling on single-AU raw RBSP buffer growth shared across ST and MT (10 MiB).
pub const MAX_AU_RAW_BYTES: usize = 10 * 1024 * 1024;
pub const MAX_BUFFERED_NUM: usize = 8;
pub use crate::decoder::nalu::MAX_NAL_UNIT_NUM_IN_AU;
pub const MAX_NAL_UNITS_IN_LAYER: usize = 128;
pub const MAX_MB_SIZE: i32 = 36864;
pub const MAX_REF_PIC_COUNT: usize = 16;
pub const MAX_DPB_COUNT: usize = 17;
pub const MAX_MMCO_COUNT: usize = 66;
pub const MAX_PPS_COUNT: usize = 256;
pub const MAX_SPS_COUNT: usize = 32;
pub const MAX_LAYER_NUM: usize = 8;
pub const BASE_QUALITY_ID: u8 = 0;

pub const SLICE_HEADER_IDR_PIC_ID_MAX: u32 = 65535;
pub const SLICE_HEADER_REDUNDANT_PIC_CNT_MAX: u32 = 127;
pub const SLICE_HEADER_ALPHAC0_BETA_OFFSET_MIN: i32 = -12;
pub const SLICE_HEADER_ALPHAC0_BETA_OFFSET_MAX: i32 = 12;
pub const SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MIN: i32 = -12;
pub const SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MAX: i32 = 12;
pub const MAX_NUM_REF_IDX_L0_ACTIVE_MINUS1: u32 = 15;
pub const MAX_NUM_REF_IDX_L1_ACTIVE_MINUS1: u32 = 15;
pub const SLICE_HEADER_CABAC_INIT_IDC_MAX: u32 = 2;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

// Error Codes & Decoding Status Flags
pub use crate::decoder::error_code::ERR_NONE;
use crate::decoder::error_code::*;

// MMCO Types
pub const MMCO_END: u32 = 0;
pub const MMCO_SHORT2UNUSED: u32 = 1;
pub const MMCO_LONG2UNUSED: u32 = 2;
pub const MMCO_SHORT2LONG: u32 = 3;
pub const MMCO_SET_MAX_LONG: u32 = 4;
pub const MMCO_RESET: u32 = 5;
pub const MMCO_LONG: u32 = 6;

// Overwrite Flags
pub const OVERWRITE_NONE: i32 = 0;
pub const OVERWRITE_PPS: i32 = 1;
pub const OVERWRITE_SPS: i32 = 2;
pub const OVERWRITE_SUBSETSPS: i32 = 4;

pub use crate::decoder::error_concealment::ERROR_CON_IDC::*;

// Log levels
pub use crate::common::wels_trace::{
    WELS_LOG_DEBUG, WELS_LOG_ERROR, WELS_LOG_INFO, WELS_LOG_WARNING,
};

pub const videoFormatI420: i32 = 23;

pub use crate::common::macros::{WELS_ABS, WELS_CLIP3, WELS_MIN};

#[inline]
pub fn IS_VCL_NAL(t: EWelsNalUnitType, _unused: i32) -> bool {
    matches!(
        t,
        NAL_UNIT_CODED_SLICE
            | NAL_UNIT_CODED_SLICE_DPA
            | NAL_UNIT_CODED_SLICE_DPB
            | NAL_UNIT_CODED_SLICE_DPC
            | NAL_UNIT_CODED_SLICE_IDR
            | NAL_UNIT_CODED_SLICE_EXT
    )
}

pub use crate::decoder::slice::EWelsSliceType::*;

pub use crate::decoder::nalu::EWelsNalUnitType;
pub use crate::decoder::nalu::EWelsNalUnitType::*;

// Data Structures

use crate::decoder::decoder_context::{IMinInt32, ec_active_idc};

pub use crate::decoder::decoder_context::ParseOnlyBsBuffers;

use crate::decoder::parameter_sets::SPosOffset;
pub use crate::decoder::parameter_sets::{SPps, SSps};

pub use crate::decoder::slice::SPredWeightTable;

pub use crate::decoder::slice::{SRefPicListReorderSyn, SRefPicMarking};

pub use crate::decoder::bit_stream::RawDataBuffer;
use crate::decoder::bit_stream::{READER_SLOP, RESERVED_NAL_BYTES};
pub use crate::decoder::decoder_context::{FEEDBACK_UNKNOWN_NAL, FEEDBACK_VCL_NAL};
pub use crate::decoder::decoder_context::{SNalUnitHeader, SNalUnitHeaderExt};
pub use crate::decoder::slice::{SSlice, SSliceHeader, SSliceHeaderExt};
use crate::safe::bits::BsCursor;
pub use crate::safe::mb_grid::{MbDims, MbGrid};

use crate::decoder::decoder_context::{
    SRefPic, SpsRef, active_pps, active_sps, au_has_nals, cur_au, parser_bs, pps_of, sps_of,
    sps_ref_of, subset_sps_of,
};
use crate::decoder::frame_job::{
    EcSnapshot, FrameQpStats, FrameRefTagMap, FrontendCheckpoint, InlinePartialPic, SliceJob,
    SliceRefBindings, WorkerState, compute_frame_qp_stats,
};
pub use crate::decoder::nalu::SAccessUnit;
use crate::decoder::pic_queue::{AcquireError, DpbEntry, ProgressivePicPool};
use crate::decoder::reorder_queue::{FrameDpbSnapshot, stamp_dst_planes_reader};

#[repr(C)]
#[derive(Debug, Copy, Clone, Default)]
pub struct SLayerInfo {
    pub sNalHeaderExt: SNalUnitHeaderExt,
    pub sSliceInLayer: SSlice,
}

/// The decoder's DQ-layer state.
#[repr(C)]
#[derive(Debug, Clone)]
pub struct DqLayerState {
    /// Every per-macroblock array the layer owns, dimensioned by the allocation (not
    /// the current slice) and indexed with bounds checks. Sized once at
    /// [`InitialDqLayersContext`] and dropped with the layer.
    pub grid: MbGrid,
    pub sLayerInfo: SLayerInfo,
    pub iMbX: i32,
    pub iMbY: i32,
    pub iMbXyIndex: i32,
    pub iMbWidth: i32,
    pub iMbHeight: i32,

    pub sPredWeightTable: Option<SPredWeightTable>,

    pub iColocMv: [[[i16; 2]; 16]; 2],
    pub iColocRefIndex: [[i8; 16]; 2],
    pub iColocIntra: [i8; 16],
    pub coloc_is_long_ref: bool,
    pub col_to_l0_map: [i8; MAX_DPB_COUNT],

    pub bUseWeightPredictionFlag: bool,
    pub bUseWeightedBiPredIdc: bool,
    pub uiLayerDqId: u8,
    /// 16-byte-aligned 384-byte scratchpad for B-slice LIST_1 bi-prediction.
    pub bi_pred_scratch: crate::decoder::decode_slice::BiPredScratch,
    /// Frame-scoped bijective reference tags (`0` if unused, `1..=64` via
    /// [`FrameRefTagMap`]) for each 8x8 block of each macroblock, resolved through the
    /// owning slice's reference lists for deblocking boundary-strength calculation.
    pub ref_picture: [crate::safe::mb_grid::MbArray<[u8; 4]>; LIST_A],
    /// Tracks whether `ref_picture[l]` may hold stale tags from an earlier frame
    /// that have not yet been cleared or fully overwritten for the current picture.
    pub ref_pic_dirty: [bool; LIST_A],
    /// Tracks whether at least one slice of the current picture wrote into
    /// `ref_picture[l]`.
    pub ref_pic_written: [bool; LIST_A],
    /// Per-frame incremental slice metadata, contiguous reconstruction frontier,
    /// and 1-/2-row-lag deblocking & padding progress.
    pub row_state: FrameRowState,
}

/// Deblocking parameters captured once per slice in `WelsDecodeSlice` so row-level
/// deblocking handles mixed-slice frames cleanly without touching slice headers again.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SliceDeblockParams {
    pub filter_idc: i8,
    pub slice_type: u8,
    pub alpha_offset: i8,
    pub beta_offset: i8,
}

/// Per-frame state shared across slices of one picture for row-batched decoding,
/// 1-row-lag deblocking, and 2-row-lag border padding.
#[derive(Debug, Clone)]
pub struct FrameRowState {
    pub slice_params: Vec<SliceDeblockParams>,
    pub mb_slice_idx: crate::safe::mb_grid::MbArray<u16>,
    pub contiguous_recon_end_mb: usize,
    pub deblocked_rows: usize,
    pub padded_rows: usize,
}

impl FrameRowState {
    pub fn new(dims: MbDims) -> Self {
        Self {
            slice_params: Vec::with_capacity(16),
            mb_slice_idx: crate::safe::mb_grid::MbArray::new(dims, 0),
            contiguous_recon_end_mb: 0,
            deblocked_rows: 0,
            padded_rows: 0,
        }
    }

    /// Resets per-frame counters in O(1) without memset-clearing `mb_slice_idx`
    /// (`mb_slice_idx` is only read for MBs decoded in the current frame:
    /// `mb_y < contiguous_recon_end_mb / mb_w` in `deblock_mb_row_bands`, or
    /// `mb_correctly_decoded_flag == true` in `finalize_frame_deblocking_bands`).
    #[inline]
    pub fn reset(&mut self) {
        self.slice_params.clear();
        self.contiguous_recon_end_mb = 0;
        self.deblocked_rows = 0;
        self.padded_rows = 0;
    }
}

impl DqLayerState {
    #[inline(always)]
    pub fn map_col_to_list0(&self, coloc_ref_idx_l0: i8) -> i8 {
        if coloc_ref_idx_l0 >= 0 && (coloc_ref_idx_l0 as usize) < MAX_DPB_COUNT {
            self.col_to_l0_map[coloc_ref_idx_l0 as usize]
        } else {
            0
        }
    }

    /// A layer whose [`grid`](Self::grid) covers `dims`, every other field zeroed.
    pub fn for_grid(dims: MbDims) -> Self {
        use crate::safe::mb_grid::MbArray;
        Self {
            grid: MbGrid::new(dims),
            sLayerInfo: SLayerInfo::default(),
            iMbX: 0,
            iMbY: 0,
            iMbXyIndex: 0,
            // Not the allocation's dimensions: the *current slice's*, zero until
            // `InitDqLayerInfo` writes them.
            iMbWidth: 0,
            iMbHeight: 0,
            sPredWeightTable: None,
            iColocMv: [[[0; 2]; 16]; 2],
            iColocRefIndex: [[0; 16]; 2],
            iColocIntra: [0; 16],
            coloc_is_long_ref: false,
            col_to_l0_map: [0; MAX_DPB_COUNT],
            bUseWeightPredictionFlag: false,
            bUseWeightedBiPredIdc: false,
            uiLayerDqId: 0,
            bi_pred_scratch: crate::decoder::decode_slice::BiPredScratch::new(),
            ref_picture: [MbArray::new(dims, [0; 4]), MbArray::new(dims, [0; 4])],
            ref_pic_dirty: [false; LIST_A],
            ref_pic_written: [false; LIST_A],
            row_state: FrameRowState::new(dims),
        }
    }
}

pub use crate::api::codec_api::SBufferInfo;

pub use crate::decoder::decoder_context::SDecoderStatistics;

pub use crate::decoder::decoder_context::{SDecodingParam, SLogContext};

pub use crate::decoder::decoder_context::SWelsDecoderContext;

// Logging and Bitstream Reading Helpers

pub use crate::common::wels_trace::WelsLog;

#[inline]
pub fn BsGetBits(buf: &[u8], pBs: &mut BsCursor, n: u32, pOut: &mut u32) -> i32 {
    crate::decoder::dec_golomb::BsGetBits(buf, pBs, n as i32, pOut)
}

#[inline]
pub fn BsGetOneBit(buf: &[u8], pBs: &mut BsCursor, pOut: &mut u32) -> i32 {
    crate::decoder::dec_golomb::BsGetBits(buf, pBs, 1, pOut)
}

#[inline]
pub fn BsGetUe(buf: &[u8], pBs: &mut BsCursor, pOut: &mut u32) -> i32 {
    crate::decoder::dec_golomb::BsGetUe(buf, pBs, pOut) as i32
}

#[inline]
pub fn BsGetSe(buf: &[u8], pBs: &mut BsCursor, pOut: &mut i32) -> i32 {
    crate::decoder::dec_golomb::BsGetSe(buf, pBs, pOut)
}

// External and Internal Helper Stubs

pub fn ResetDecStatNums(pDecStat: &mut SDecoderStatistics) {
    let width = pDecStat.uiWidth;
    let height = pDecStat.uiHeight;
    let avg_luma_qp = pDecStat.iAvgLumaQp;
    let profile = pDecStat.uiProfile;
    let level = pDecStat.uiLevel;
    *pDecStat = SDecoderStatistics::default();
    pDecStat.uiWidth = width;
    pDecStat.uiHeight = height;
    pDecStat.iAvgLumaQp = avg_luma_qp;
    pDecStat.uiProfile = profile;
    pDecStat.uiLevel = level;
}

fn UpdateDecStatFreezingInfo(idr_flag: bool, pDecStat: &mut SDecoderStatistics) {
    if idr_flag {
        pDecStat.uiFreezingIDRNum += 1;
    } else {
        pDecStat.uiFreezingNonIDRNum += 1;
    }
}

#[inline]
pub(crate) fn update_dec_stat_from_qp_stats(
    pDecStat: &mut SDecoderStatistics,
    bEcDisabled: bool,
    bFreezeOutput: bool,
    qp_stats: Option<FrameQpStats>,
    bOutput: bool,
    bIsComplete: bool,
) {
    let Some(qp_stats) = qp_stats else {
        return;
    };
    if bFreezeOutput {
        UpdateDecStatFreezingInfo(qp_stats.idr_flag, pDecStat);
        return;
    }
    if !bOutput {
        return;
    }

    if pDecStat.iAvgLumaQp == -1 {
        pDecStat.iAvgLumaQp = 0;
    }

    let iTotalQp = match qp_stats.frame_avg_qp {
        Some(q) => q as i64,
        None => pDecStat.iAvgLumaQp as i64,
    };

    if pDecStat.uiDecodedFrameCount == u32::MAX {
        ResetDecStatNums(pDecStat);
        pDecStat.iAvgLumaQp = iTotalQp as i32;
    } else {
        let count = pDecStat.uiDecodedFrameCount as i64;
        pDecStat.iAvgLumaQp =
            ((pDecStat.iAvgLumaQp as i64 * count + iTotalQp) / (count + 1)) as i32;
    }

    if qp_stats.idr_flag {
        if bIsComplete {
            pDecStat.uiIDRCorrectNum += 1;
        } else if !bEcDisabled {
            pDecStat.uiEcIDRNum += 1;
        }
    }
}

#[inline]
pub fn WelsInitRefList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    iPoc: i32,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsInitRefList(pCtx, sh, iPoc)
}

#[inline]
pub fn WelsInitBSliceRefList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    iPoc: i32,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsInitBSliceRefList(pCtx, sh, iPoc)
}

#[inline]
pub fn WelsReorderRefList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    reorder_syn: Option<&SRefPicListReorderSyn>,
    uiQualityId: u8,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsReorderRefList(pCtx, sh, reorder_syn, uiQualityId)
}

#[inline]
pub fn WelsReorderRefList2(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    reorder_syn: Option<&SRefPicListReorderSyn>,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsReorderRefList2(pCtx, sh, reorder_syn)
}

#[inline]
pub(crate) fn WelsMarkAsRef(
    pCtx: &mut SWelsDecoderContext,
    cur_entry: &mut DpbEntry,
    marking: &SRefPicMarking,
    nal_hdr: &SNalUnitHeaderExt,
    sps_ref: Option<SpsRef>,
) -> i32 {
    crate::decoder::manage_dec_ref::WelsMarkAsRef(pCtx, cur_entry, marking, nal_hdr, sps_ref)
}

#[inline]
pub(crate) fn check_ref_pics(
    sRefPic: &SRefPic,
    slice_type: crate::decoder::slice::EWelsSliceType,
) -> bool {
    let list_count = if slice_type == B_SLICE { 2 } else { 1 };
    for list in 0..list_count {
        let short_count = sRefPic.uiShortRefCount[list] as usize;
        if !(0..short_count).all(|i| {
            sRefPic.pShortRefList[list]
                .get(i)
                .is_some_and(Option::is_some)
        }) {
            return false;
        }
        let long_count = sRefPic.uiLongRefCount[list] as usize;
        if !(0..long_count).all(|i| {
            sRefPic.pLongRefList[list]
                .get(i)
                .is_some_and(Option::is_some)
        }) {
            return false;
        }
    }
    true
}

#[inline]
pub(crate) fn capture_ec_snapshot(
    pCtx: &SWelsDecoderContext,
    cur_frame_poc: i32,
    cur_idr_flag: bool,
    allow_ec: bool,
) -> EcSnapshot {
    let ec_mode = if allow_ec {
        ec_active_idc(&pCtx.pParam)
    } else {
        ERROR_CON_DISABLE
    };
    if ec_mode == ERROR_CON_DISABLE {
        return EcSnapshot {
            cur_frame_poc,
            cur_idr_flag,
            ..EcSnapshot::default()
        };
    }
    EcSnapshot {
        ec_mode,
        prev_pic: pCtx
            .pLastDecPicInfo
            .pPreviousDecodedPictureInDpb
            .as_ref()
            .map(|e| (e.pic.clone(), e.frame_poc)),
        ec_ref_l0: std::array::from_fn(|i| {
            pCtx.sRefPic.pRefList[LIST_0][i]
                .as_ref()
                .map(|e| (e.pic.clone(), e.frame_poc))
        }),
        frame_crop: active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| s.sFrameCrop),
        cur_frame_poc,
        cur_idr_flag,
        copy_installed: pCtx.sCopyFunc.bInstalled,
    }
}

pub(crate) fn capture_frame_dpb_snapshot(pCtx: &SWelsDecoderContext) -> Option<FrameDpbSnapshot> {
    let sps = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)?;
    let mut snap = FrameDpbSnapshot {
        dpb_ref_frame_ids: [0; 2 * MAX_DPB_COUNT],
        dpb_ref_count: 0,
        reorder_pictures: NeedsPictureReordering(sps),
        dpb_size: GetDpbSize(sps),
        max_num_reorder_frames: if sps.sVui.bBitstreamRestrictionFlag {
            sps.sVui.uiMaxNumReorderFrames as i32
        } else {
            -1
        },
        core_seq_num: pCtx.iSeqNum,
        frame_poc: pCtx
            .pLastDecPicInfo
            .pPreviousDecodedPictureInDpb
            .as_ref()
            .map(|e| e.frame_poc)
            .unwrap_or(pCtx.pLastDecPicInfo.sLastSliceHeader.iPicOrderCnt),
        has_mmco5: pCtx.pLastDecPicInfo.bLastHasMmco5,
        no_output_of_prior_pics: {
            let sh = &pCtx.pLastDecPicInfo.sLastSliceHeader;
            sh.bIdrFlag && sh.sRefMarking.bNoOutputOfPriorPicsFlag
        },
        frame_crop: pCtx.sFrameCrop,
    };
    for i in 0..(pCtx.sRefPic.uiShortRefCount[LIST_0] as usize).min(MAX_DPB_COUNT) {
        if let Some(e) = &pCtx.sRefPic.pShortRefList[LIST_0][i] {
            snap.add_ref_frame_id(e.frame_id);
        }
    }
    for i in 0..(pCtx.sRefPic.uiLongRefCount[LIST_0] as usize).min(MAX_DPB_COUNT) {
        if let Some(e) = &pCtx.sRefPic.pLongRefList[LIST_0][i] {
            snap.add_ref_frame_id(e.frame_id);
        }
    }
    Some(snap)
}

/// Applies single-threaded error classification, `bParamSetsLostFlag` updates,
/// error-trace throttling, and statistics accounting after decoding one AU.
///
/// Returns `Some(reset_code)` (`dsOutOfMemory` or `dsRefListNullPtrs`) if the
/// caller must reset the decoder session; otherwise returns `None`.
pub(crate) fn apply_st_error_and_stats_side_effects(
    pCtx: &mut SWelsDecoderContext,
    nal_type: EWelsNalUnitType,
    pDstInfo: &mut SBufferInfo,
) -> Option<i32> {
    if pCtx.iErrorCode != 0 {
        if (pCtx.iErrorCode & dsOutOfMemory) != 0 {
            return Some(dsOutOfMemory);
        }
        if (pCtx.iErrorCode & dsRefListNullPtrs) != 0 {
            return Some(dsRefListNullPtrs);
        }

        // On an AVC bitstream, or on an error in a parameter set or IDR NAL,
        // the upper layer is notified of key frame loss. `bParamSetsLostFlag`
        // stays clear for non-IDR slices on default Annex-B streams under
        // `ERROR_CON_DISABLE`.
        if IS_PARAM_SETS_NALS(nal_type)
            || nal_type == NAL_UNIT_CODED_SLICE_IDR
            || pCtx.eVideoType == crate::api::codec_api::VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_AVC
        {
            if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                pCtx.bParamSetsLostFlag = true;
            }
        }

        if pCtx.bPrintFrameErrorTraceFlag {
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_INFO,
                &format!("decode failed, failure type:{} \n", pCtx.iErrorCode),
            );
            pCtx.bPrintFrameErrorTraceFlag = false;
        } else {
            pCtx.iIgnoredErrorInfoPacketCount = pCtx.iIgnoredErrorInfoPacketCount.wrapping_add(1);
            if pCtx.iIgnoredErrorInfoPacketCount == i32::MAX {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "continuous error reached INT_MAX! Restart as 0.",
                );
                pCtx.iIgnoredErrorInfoPacketCount = 0;
            }
        }

        if pCtx.pParam.eEcActiveIdc != ERROR_CON_DISABLE && pDstInfo.iBufferStatus == 1 {
            pCtx.iErrorCode |= dsDataErrorConcealed;

            let iMbConcealedNum = pCtx.iMbEcedNum.wrapping_add(pCtx.iMbEcedPropNum);
            let iMbNum = pCtx.iMbNum;
            let iMbEcedPropNum = pCtx.iMbEcedPropNum;
            let stat = &mut pCtx.pDecoderStatistics;

            stat.uiDecodedFrameCount = stat.uiDecodedFrameCount.wrapping_add(1);
            if stat.uiDecodedFrameCount == 0 {
                ResetDecStatNums(stat);
                stat.uiDecodedFrameCount = stat.uiDecodedFrameCount.wrapping_add(1);
            }
            stat.uiAvgEcRatio = if iMbNum == 0 {
                stat.uiAvgEcRatio.wrapping_mul(stat.uiEcFrameNum)
            } else {
                stat.uiAvgEcRatio
                    .wrapping_mul(stat.uiEcFrameNum)
                    .wrapping_add((iMbConcealedNum.wrapping_mul(100) / iMbNum) as u32)
            };
            stat.uiAvgEcPropRatio = if iMbNum == 0 {
                stat.uiAvgEcPropRatio.wrapping_mul(stat.uiEcFrameNum)
            } else {
                stat.uiAvgEcPropRatio
                    .wrapping_mul(stat.uiEcFrameNum)
                    .wrapping_add((iMbEcedPropNum.wrapping_mul(100) / iMbNum) as u32)
            };
            stat.uiEcFrameNum = stat
                .uiEcFrameNum
                .wrapping_add(u32::from(iMbConcealedNum != 0));
            stat.uiAvgEcRatio = if stat.uiEcFrameNum == 0 {
                0
            } else {
                stat.uiAvgEcRatio / stat.uiEcFrameNum
            };
            stat.uiAvgEcPropRatio = if stat.uiEcFrameNum == 0 {
                0
            } else {
                stat.uiAvgEcPropRatio / stat.uiEcFrameNum
            };
        }
    } else if pDstInfo.iBufferStatus == 1 {
        let stat = &mut pCtx.pDecoderStatistics;
        stat.uiDecodedFrameCount = stat.uiDecodedFrameCount.wrapping_add(1);
        if stat.uiDecodedFrameCount == 0 {
            ResetDecStatNums(stat);
            stat.uiDecodedFrameCount = stat.uiDecodedFrameCount.wrapping_add(1);
        }
    }
    None
}

/// Captures a [`FrontendCheckpoint`] of speculative dispatch-time frontend state
/// prior to dispatching a frame.
pub(crate) fn capture_frontend_checkpoint(pCtx: &SWelsDecoderContext) -> FrontendCheckpoint {
    FrontendCheckpoint {
        s_ref_pic: pCtx.sRefPic.clone(),
        last_dec_pic_info: pCtx.pLastDecPicInfo.clone(),
        b_param_sets_lost_flag: pCtx.bParamSetsLostFlag,
        i_error_code: pCtx.iErrorCode,
        p_stream_seq_num: pCtx.pStreamSeqNum,
        i_seq_num: pCtx.iSeqNum,
        b_new_seq_begin: pCtx.bNewSeqBegin,
        b_next_new_seq_begin: pCtx.bNextNewSeqBegin,
        b_frame_pending: pCtx.bFramePending,
        b_frame_finish: pCtx.bFrameFinish,
        s_frame_crop: pCtx.sFrameCrop,
        active_sps: pCtx.active_sps,
        active_pps: pCtx.active_pps,
        slice_hdr_nal: pCtx.slice_hdr_nal,
        active_layer_sps: pCtx.sSpsPpsCtx.pActiveLayerSps,
        b_avc_based_flag: pCtx.sSpsPpsCtx.bAvcBasedFlag,
        stat_active_sps_id: pCtx.pDecoderStatistics.iCurrentActiveSpsId,
        stat_active_pps_id: pCtx.pDecoderStatistics.iCurrentActivePpsId,
        stat_profile: pCtx.pDecoderStatistics.uiProfile,
        stat_level: pCtx.pDecoderStatistics.uiLevel,
        stat_idr_lost_num: pCtx.pDecoderStatistics.uiIDRLostNum,
        s_cur_nal_head: pCtx.sCurNalHead,
        e_slice_type: pCtx.eSliceType,
        b_used_as_ref: pCtx.bUsedAsRef,
        ui_nal_ref_idc: pCtx.uiNalRefIdc,
        ui_target_dq_id: pCtx.uiTargetDqId,
        b_only_one_layer_in_cur_au_flag: pCtx.bOnlyOneLayerInCurAuFlag,
        i_total_num_mb_rec: pCtx.iTotalNumMbRec,
        i_cur_seq_interval_target_depend_id: pCtx.iCurSeqIntervalTargetDependId,
        i_cur_seq_interval_max_pic_width: pCtx.iCurSeqIntervalMaxPicWidth,
        i_cur_seq_interval_max_pic_height: pCtx.iCurSeqIntervalMaxPicHeight,
        i_feedback_vcl_nal_in_au: pCtx.iFeedbackVclNalInAu,
        i_feedback_tid_in_au: pCtx.iFeedbackTidInAu,
        i_feedback_nal_ref_idc: pCtx.iFeedbackNalRefIdc,
        i_frame_num: pCtx.iFrameNum,
        ui_cur_idr_pic_id: pCtx.uiCurIdrPicId,
        b_cur_au_contain_ltr_mark_se_flag: pCtx.bCurAuContainLtrMarkSeFlag,
        i_frame_num_of_au_marked_ltr: pCtx.iFrameNumOfAuMarkedLtr,
        b_rplr_error: pCtx.bRPLRError,
        ui_time_stamp: pCtx.uiTimeStamp,
    }
}

/// Restores speculative dispatch-time state from `ckpt` while preserving live
/// parameter-set tables, `reorder_queue`, `pPicBuff`, and authoritative
/// retirement-time state finalized prior to rollback (`bFreezeOutput`,
/// `iLastImg*`, error-trace throttling, EC counts, and retirement stats).
pub(crate) fn restore_frontend_checkpoint(
    pCtx: &mut SWelsDecoderContext,
    ckpt: FrontendCheckpoint,
) {
    pCtx.sRefPic = ckpt.s_ref_pic;
    pCtx.pLastDecPicInfo = ckpt.last_dec_pic_info;
    pCtx.bParamSetsLostFlag = ckpt.b_param_sets_lost_flag;
    pCtx.iErrorCode = ckpt.i_error_code;
    pCtx.pStreamSeqNum = ckpt.p_stream_seq_num;
    pCtx.iSeqNum = ckpt.i_seq_num;
    pCtx.bNewSeqBegin = ckpt.b_new_seq_begin;
    pCtx.bNextNewSeqBegin = ckpt.b_next_new_seq_begin;
    pCtx.bFramePending = ckpt.b_frame_pending;
    pCtx.bFrameFinish = ckpt.b_frame_finish;
    pCtx.sFrameCrop = ckpt.s_frame_crop;
    pCtx.active_sps = ckpt.active_sps;
    pCtx.active_pps = ckpt.active_pps;
    pCtx.slice_hdr_nal = ckpt.slice_hdr_nal;
    pCtx.sSpsPpsCtx.pActiveLayerSps = ckpt.active_layer_sps;
    pCtx.sSpsPpsCtx.bAvcBasedFlag = ckpt.b_avc_based_flag;
    pCtx.pDecoderStatistics.iCurrentActiveSpsId = ckpt.stat_active_sps_id;
    pCtx.pDecoderStatistics.iCurrentActivePpsId = ckpt.stat_active_pps_id;
    pCtx.pDecoderStatistics.uiProfile = ckpt.stat_profile;
    pCtx.pDecoderStatistics.uiLevel = ckpt.stat_level;
    pCtx.pDecoderStatistics.uiIDRLostNum = ckpt.stat_idr_lost_num;
    pCtx.sCurNalHead = ckpt.s_cur_nal_head;
    pCtx.eSliceType = ckpt.e_slice_type;
    pCtx.bUsedAsRef = ckpt.b_used_as_ref;
    pCtx.uiNalRefIdc = ckpt.ui_nal_ref_idc;
    pCtx.uiTargetDqId = ckpt.ui_target_dq_id;
    pCtx.bOnlyOneLayerInCurAuFlag = ckpt.b_only_one_layer_in_cur_au_flag;
    pCtx.iTotalNumMbRec = ckpt.i_total_num_mb_rec;
    pCtx.iCurSeqIntervalTargetDependId = ckpt.i_cur_seq_interval_target_depend_id;
    pCtx.iCurSeqIntervalMaxPicWidth = ckpt.i_cur_seq_interval_max_pic_width;
    pCtx.iCurSeqIntervalMaxPicHeight = ckpt.i_cur_seq_interval_max_pic_height;
    pCtx.iFeedbackVclNalInAu = ckpt.i_feedback_vcl_nal_in_au;
    pCtx.iFeedbackTidInAu = ckpt.i_feedback_tid_in_au;
    pCtx.iFeedbackNalRefIdc = ckpt.i_feedback_nal_ref_idc;
    pCtx.iFrameNum = ckpt.i_frame_num;
    pCtx.uiCurIdrPicId = ckpt.ui_cur_idr_pic_id;
    pCtx.bCurAuContainLtrMarkSeFlag = ckpt.b_cur_au_contain_ltr_mark_se_flag;
    pCtx.iFrameNumOfAuMarkedLtr = ckpt.i_frame_num_of_au_marked_ltr;
    pCtx.bRPLRError = ckpt.b_rplr_error;
    pCtx.uiTimeStamp = ckpt.ui_time_stamp;
    pCtx.inline_partial = None;
    clear_slice_jobs_scratch(&mut pCtx.slice_jobs_scratch);
    pCtx.last_output_pic = None;
}

/// Maximum `Vec<SliceJob>` capacity retained in scratch/freelist buffers so
/// an extreme multi-slice frame does not permanently pin high-water-mark heap.
pub(crate) const MAX_RECYCLED_SLICE_JOBS_CAP: usize = 64;

/// Clears `scratch` and drops oversized backing capacity above
/// [`MAX_RECYCLED_SLICE_JOBS_CAP`].
#[inline]
pub(crate) fn clear_slice_jobs_scratch(scratch: &mut Vec<SliceJob>) {
    scratch.clear();
    if scratch.capacity() > MAX_RECYCLED_SLICE_JOBS_CAP {
        *scratch = Vec::new();
    }
}

pub(crate) fn compute_colocated_temporal_scaling(
    sRefPic: &SRefPic,
    sh: &SSliceHeader,
    bindings: &mut SliceRefBindings,
) {
    if sh.iDirectSpatialMvPredFlag == 0
        && let Some(pic1) = sRefPic.pRefList[LIST_1][0].as_ref()
    {
        let uiRefCount = sh.uiRefCount[LIST_0].clamp(0, MAX_DPB_COUNT as i32) as usize;
        for i in 0..uiRefCount {
            if let Some(pic0) = sRefPic.pRefList[LIST_0][i].as_ref() {
                let poc0 = pic0.frame_poc;
                let poc1 = pic1.frame_poc;
                let poc = sh.iPicOrderCnt;
                let td = ((poc1 as i64) - (poc0 as i64)).clamp(-128, 127) as i32;
                if td == 0 {
                    bindings.mv_scale_l0[i] = 1 << 8;
                } else {
                    let tb = ((poc as i64) - (poc0 as i64)).clamp(-128, 127) as i32;
                    let tx = (16384 + (td.abs() >> 1)) / td;
                    bindings.mv_scale_l0[i] = WELS_CLIP3((tb * tx + 32) >> 6, -1024, 1023) as i16;
                }
            }
        }
    }
}

/// Derives the ITU-T H.264 8.4.3 implicit bi-predictive weights for `uiWeightedBipredIdc == 2`.
///
/// Must run **after** [`InitRefPicList`] applies `ref_pic_list_modification` (clause 8.2.4.3)
/// so `iImplicitWeight[iRef0][iRef1]` indexes the final `RefPicList0[refIdxL0]` and
/// `RefPicList1[refIdxL1]` entries required by ITU-T H.264 8.4.3 (intentional spec-compliance
/// fix over upstream OpenH264's pre-RPLR order).
pub(crate) fn create_implicit_weight_table(
    sRefPic: &SRefPic,
    uiWeightedBipredIdc: u8,
    sh: &SSliceHeader,
    bindings: &mut SliceRefBindings,
) {
    let iPoc = sh.iPicOrderCnt;
    let uiRefCount = sh.uiRefCount;
    if bindings.use_weighted_bipred && uiWeightedBipredIdc == 2 {
        let ref0 = sRefPic.pRefList[LIST_0][0].as_ref();
        let ref1 = sRefPic.pRefList[LIST_1][0].as_ref();
        if let (Some(ref0), Some(ref1)) = (ref0, ref1) {
            if uiRefCount[0] == 1
                && uiRefCount[1] == 1
                && (ref0.frame_poc as i64 + ref1.frame_poc as i64 == 2 * (iPoc as i64))
            {
                bindings.use_weighted_bipred = false;
                return;
            }
        }

        if let Some(pred_weight_table) = bindings.pred_weight_table.as_mut() {
            pred_weight_table.uiLumaLog2WeightDenom = 5;
            pred_weight_table.uiChromaLog2WeightDenom = 5;
            for iRef0 in 0..(uiRefCount[0] as usize).min(MAX_DPB_COUNT) {
                if let Some((iPoc0, bIsLongRef0)) = sRefPic.pRefList[LIST_0][iRef0]
                    .as_ref()
                    .map(|p| (p.frame_poc, p.is_long_ref))
                {
                    for iRef1 in 0..(uiRefCount[1] as usize).min(MAX_DPB_COUNT) {
                        if let Some((iPoc1, bIsLongRef1)) = sRefPic.pRefList[LIST_1][iRef1]
                            .as_ref()
                            .map(|p| (p.frame_poc, p.is_long_ref))
                        {
                            pred_weight_table.iImplicitWeight[iRef0][iRef1] = 32;
                            if !bIsLongRef0 && !bIsLongRef1 {
                                let iTd = ((iPoc1 as i64) - (iPoc0 as i64)).clamp(-128, 127) as i32;
                                if iTd != 0 {
                                    let iTb =
                                        ((iPoc as i64) - (iPoc0 as i64)).clamp(-128, 127) as i32;
                                    let iTx = (16384 + (WELS_ABS(iTd) >> 1)) / iTd;
                                    let iDistScaleFactor = (iTb * iTx + 32) >> 8;
                                    if iDistScaleFactor >= -64 && iDistScaleFactor <= 128 {
                                        pred_weight_table.iImplicitWeight[iRef0][iRef1] =
                                            64 - iDistScaleFactor;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn prepare_b_slice_direct_tables(
    pCtx: &SWelsDecoderContext,
    sh: &SSliceHeader,
    bindings: &mut SliceRefBindings,
) {
    bindings.coloc_is_long_ref = false;
    bindings.col_to_l0_map = [0; MAX_DPB_COUNT];
    let Some(pic1) = pCtx.sRefPic.pRefList[LIST_1][0].as_ref() else {
        return;
    };
    bindings.coloc_is_long_ref = pic1.is_long_ref;
    if sh.iDirectSpatialMvPredFlag == 0 {
        compute_colocated_temporal_scaling(&pCtx.sRefPic, sh, bindings);
        if (pCtx.iErrorCode & dsRefLost) != dsRefLost {
            let ref0_count = sh.uiRefCount[LIST_0]
                .min(pCtx.sRefPic.uiRefCount[LIST_0] as i32)
                .clamp(0, MAX_DPB_COUNT as i32) as usize;
            for col_idx in 0..MAX_DPB_COUNT {
                if let Some(frame_poc) = pic1.ref_list_l0_pocs[col_idx] {
                    for i in 0..ref0_count {
                        if pCtx.sRefPic.pRefList[LIST_0][i]
                            .as_ref()
                            .is_some_and(|r| r.frame_poc == frame_poc)
                        {
                            bindings.col_to_l0_map[col_idx] = i as i8;
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Whether this SPS needs the Annex C bumping process to put pictures into output
/// order — `NeedsPictureReordering` in `decoder_core.cpp`.
///
/// Decoding order is already output order, so pictures go out directly at zero
/// latency, for three families:
///
/// * the baseline and scalable-baseline profiles, which are emitted in decode order
///   by design;
/// * `pic_order_cnt_type == 2`, whose output order equals decoding order by
///   definition (ITU-T H.264 8.2.1.3 — upstream C++ also excluded type 1 because
///   it did not derive type 1 POCs);
/// * a VUI whose `max_num_reorder_frames` is 0 (E.2.1): the encoder has stated that
///   no picture precedes another in output order that follows it in decoding order.
pub fn NeedsPictureReordering(kpSps: &SSps) -> bool {
    if kpSps.uiProfileIdc == 66 || kpSps.uiProfileIdc == 83 {
        return false;
    }
    if kpSps.uiPocType == 2 {
        return false;
    }
    if kpSps.sVui.bBitstreamRestrictionFlag && kpSps.sVui.uiMaxNumReorderFrames == 0 {
        return false;
    }
    true
}

/// Derives `(TopFieldOrderCnt, BottomFieldOrderCnt, PicOrderCnt)` for one picture per
/// ITU-T H.264 clause 8.2.1 (types 0, 1, and 2), staging the current picture's POC
/// state onto `info` without committing `prev*` until [`FinishPictureOrderCount`] runs
/// after decoding and reference picture marking (handling MMCO 5 per 8.2.1 Note 1).
///
/// Departs from upstream C++ (`decoder_core.cpp`), which derived POC only for type 0
/// during slice-header parsing and added `delta_pic_order_cnt_bottom` without `Min`.
pub fn DerivePictureOrderCount(
    kpSps: &SSps,
    kpSh: &SSliceHeader,
    bIsIdr: bool,
    uiNalRefIdc: u8,
    info: &mut crate::decoder::decoder_context::SWelsLastDecPicInfo,
) -> (i32, i32, i32) {
    // Reserve `<= IMinInt32` (`-0x7FFFFFFF`) to stay strictly above the
    // `IMinInt32` sentinel invariant used by frame-reordering queues.
    let clamp_poc = |v: i64| v.clamp((IMinInt32 + 1) as i64, i32::MAX as i64) as i32;
    let clamp_i32 = |v: i64| v.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

    info.bCurPicIsIdr = bIsIdr;
    info.uiCurPicNalRefIdc = uiNalRefIdc;
    info.iCurPicFrameNum = kpSh.iFrameNum;
    info.iCurPicRawPocLsb = kpSh.iPicOrderCntLsb;

    let mut poc_msb_i64 = 0i64;
    let mut fn_offset_i64 = 0i64;
    let (top_i64, bottom_i64) = match kpSps.uiPocType {
        0 => {
            let (prev_msb, prev_lsb) = if bIsIdr {
                (0i64, 0i64)
            } else if info.bPrevRefHasMmco5 {
                (0i64, info.iPrevPicOrderCntLsb as i64)
            } else {
                (
                    info.iPrevPicOrderCntMsb as i64,
                    info.iPrevPicOrderCntLsb as i64,
                )
            };
            let max_poc_lsb = 1i64 << (kpSps.iLog2MaxPocLsb.clamp(4, 16) as u32);
            let poc_lsb = kpSh.iPicOrderCntLsb as i64;
            poc_msb_i64 = if poc_lsb < prev_lsb && (prev_lsb - poc_lsb) >= (max_poc_lsb / 2) {
                prev_msb.saturating_add(max_poc_lsb)
            } else if poc_lsb > prev_lsb && (poc_lsb - prev_lsb) > (max_poc_lsb / 2) {
                prev_msb.saturating_sub(max_poc_lsb)
            } else {
                prev_msb
            };
            let top = poc_msb_i64.saturating_add(poc_lsb);
            let bottom = if !kpSh.bFieldPicFlag {
                top.saturating_add(kpSh.iDeltaPicOrderCntBottom as i64)
            } else {
                top
            };
            (top, bottom)
        }
        1 => {
            let max_frame_num = 1i64 << kpSps.uiLog2MaxFrameNum.clamp(4, 16);
            let prev_fn_offset = if info.bPrevPicHasMmco5 {
                0i64
            } else {
                info.iPrevFrameNumOffset as i64
            };
            let prev_fn = if info.bPrevPicHasMmco5 {
                0
            } else {
                info.iPrevPocFrameNum
            };
            fn_offset_i64 = if bIsIdr {
                0
            } else if prev_fn > kpSh.iFrameNum {
                prev_fn_offset.saturating_add(max_frame_num)
            } else {
                prev_fn_offset
            };

            let cycle_len = kpSps.iNumRefFramesInPocCycle.clamp(0, 256) as usize;
            let mut abs_frame_num = if cycle_len != 0 {
                fn_offset_i64.saturating_add(kpSh.iFrameNum as i64)
            } else {
                0
            };
            if uiNalRefIdc == 0 && abs_frame_num > 0 {
                abs_frame_num -= 1;
            }

            let mut expected_poc = if abs_frame_num > 0 && cycle_len > 0 {
                let mut expected_delta_per_cycle = 0i64;
                for &off in &kpSps.iOffsetForRefFrame[..cycle_len] {
                    expected_delta_per_cycle = expected_delta_per_cycle.saturating_add(off as i64);
                }
                let poc_cycle_cnt = (abs_frame_num - 1) / (cycle_len as i64);
                let fn_in_cycle = ((abs_frame_num - 1) % (cycle_len as i64)) as usize;
                let mut acc = poc_cycle_cnt.saturating_mul(expected_delta_per_cycle);
                for &off in &kpSps.iOffsetForRefFrame[..=fn_in_cycle] {
                    acc = acc.saturating_add(off as i64);
                }
                acc
            } else {
                0
            };
            if uiNalRefIdc == 0 {
                expected_poc = expected_poc.saturating_add(kpSps.iOffsetForNonRefPic as i64);
            }

            let top = expected_poc.saturating_add(kpSh.iDeltaPicOrderCnt[0] as i64);
            let bottom = if !kpSh.bFieldPicFlag {
                top.saturating_add(kpSps.iOffsetForTopToBottomField as i64)
                    .saturating_add(kpSh.iDeltaPicOrderCnt[1] as i64)
            } else if !kpSh.bBottomFiledFlag {
                top
            } else {
                expected_poc
                    .saturating_add(kpSps.iOffsetForTopToBottomField as i64)
                    .saturating_add(kpSh.iDeltaPicOrderCnt[0] as i64)
            };
            (top, bottom)
        }
        2 => {
            let max_frame_num = 1i64 << kpSps.uiLog2MaxFrameNum.clamp(4, 16);
            let prev_fn_offset = if info.bPrevPicHasMmco5 {
                0i64
            } else {
                info.iPrevFrameNumOffset as i64
            };
            let prev_fn = if info.bPrevPicHasMmco5 {
                0
            } else {
                info.iPrevPocFrameNum
            };
            fn_offset_i64 = if bIsIdr {
                0
            } else if prev_fn > kpSh.iFrameNum {
                prev_fn_offset.saturating_add(max_frame_num)
            } else {
                prev_fn_offset
            };

            let sum = fn_offset_i64.saturating_add(kpSh.iFrameNum as i64);
            let temp_poc = if bIsIdr {
                0
            } else if uiNalRefIdc == 0 {
                2i64.saturating_mul(sum).saturating_sub(1)
            } else {
                2i64.saturating_mul(sum)
            };
            (temp_poc, temp_poc)
        }
        _ => (0, 0),
    };

    let top = clamp_poc(top_i64);
    let bottom = clamp_poc(bottom_i64);
    let frame_poc = top.min(bottom);
    info.iCurPicOrderCntMsb = clamp_i32(poc_msb_i64);
    info.iCurTopFieldOrderCnt = top;
    info.iCurBottomFieldOrderCnt = bottom;
    info.iCurFrameNumOffset = clamp_i32(fn_offset_i64);
    info.iCurFramePoc = frame_poc;
    (top, bottom, frame_poc)
}

/// Commits the current picture's POC state to the "previous picture" fields of `info`
/// after decoding and reference picture marking complete, applying the MMCO 5 post-decode
/// adjustment in ITU-T H.264 8.2.1 (and Note 1).
pub fn FinishPictureOrderCount(info: &mut crate::decoder::decoder_context::SWelsLastDecPicInfo) {
    if info.bLastHasMmco5 {
        let temp_poc = (info.iCurTopFieldOrderCnt as i64).min(info.iCurBottomFieldOrderCnt as i64);
        let top_after = ((info.iCurTopFieldOrderCnt as i64) - temp_poc)
            .clamp(i32::MIN as i64, i32::MAX as i64) as i32;
        info.iPrevPicOrderCntMsb = 0;
        info.iPrevPicOrderCntLsb = top_after;
        info.iPrevFrameNumOffset = 0;
        info.iPrevPocFrameNum = 0;
        info.iCurFramePoc = 0;
        info.bPrevRefHasMmco5 = true;
        info.bPrevPicHasMmco5 = true;
    } else {
        if info.uiCurPicNalRefIdc != 0 {
            info.iPrevPicOrderCntMsb = info.iCurPicOrderCntMsb;
            info.iPrevPicOrderCntLsb = info.iCurPicRawPocLsb;
            info.bPrevRefHasMmco5 = false;
        }
        info.iPrevFrameNumOffset = info.iCurFrameNumOffset;
        info.iPrevPocFrameNum = if info.bCurPicIsIdr {
            0
        } else {
            info.iCurPicFrameNum
        };
        info.bPrevPicHasMmco5 = false;
    }
}

pub(crate) fn DerivePictureOrderCountForNal(
    pCtx: &mut SWelsDecoderContext,
    nal_idx: Option<usize>,
) -> i32 {
    let Some((sps_ref, sh, is_idr, nal_ref_idc)) = nal_idx
        .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
        .map(|nal| {
            let sh = nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            let is_idr = nal.sNalHeaderExt.bIdrFlag
                || nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR;
            let nal_ref_idc = nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc;
            (sh.sps_ref, sh, is_idr, nal_ref_idc)
        })
    else {
        return 0;
    };
    let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, sps_ref).copied() else {
        return 0;
    };
    let (_, _, frame_poc) =
        DerivePictureOrderCount(&sps, &sh, is_idr, nal_ref_idc, &mut pCtx.pLastDecPicInfo);
    frame_poc
}

/// Size of the decoded picture buffer in frames — A.3.1 over Table A-1.
/// `GetDpbSize` in `decoder_core.cpp`.
///
/// `MaxDpbMbs / (PicWidthInMbs * FrameHeightInMbs)`, capped at 16 frames, unless the
/// VUI carries `max_dec_frame_buffering`, which replaces it; then never below
/// `max_num_ref_frames`, and never below one frame.
///
/// The Table A-1 row is resolved here by [`crate::decoder::nalu::GetLevelLimits`], which
/// maps `level_idc` 9 — and 11 with `constraint_set3_flag` — to level 1b. `ParseSps`
/// rejects an unknown `level_idc`, so the `None` arm (the 16-frame maximum) is
/// unreachable in decoding.
pub fn GetDpbSize(kpSps: &SSps) -> i32 {
    let mut iDpbFrames = MAX_REF_PIC_COUNT as i32;
    if let Some(kpLevelLimits) =
        crate::decoder::nalu::GetLevelLimits(kpSps.uiLevelIdc as i32, kpSps.bLevel1b)
    {
        if kpSps.uiTotalMbCount > 0 {
            iDpbFrames = (kpLevelLimits.uiMaxDPBMbs / kpSps.uiTotalMbCount) as i32;
            iDpbFrames = iDpbFrames.min(MAX_REF_PIC_COUNT as i32);
        }
    }
    if kpSps.sVui.bBitstreamRestrictionFlag {
        iDpbFrames = (kpSps.sVui.uiMaxDecFrameBuffering as i32).clamp(1, MAX_REF_PIC_COUNT as i32);
    }
    iDpbFrames.max(kpSps.iNumRefFrames).max(1)
}

/// Computes the adaptive picture-queue capacity for `sps` and `pipeline_threads`:
/// `iNumRefFrames + 2` (or `GetDpbSize() + iNumRefFrames + 3` when reordering),
/// plus `pipeline_threads + 2` in frame-pipelined mode, clamped to at least 2.
pub(crate) fn target_pool_capacity_for_sps(sps: Option<&SSps>, pipeline_threads: i32) -> i32 {
    let mut cap = match sps {
        None => MAX_REF_PIC_COUNT as i32 + 2,
        Some(kpSps) => {
            if NeedsPictureReordering(kpSps) {
                // A stream that reorders holds pictures past the point they stop
                // being references: the display layer keeps up to `GetDpbSize()` of
                // them and lags the specification's bumping by at most one reference
                // frame plus one, since it emits one picture per completed picture.
                // Plus the picture being decoded, plus the two for the EC exchange.
                GetDpbSize(kpSps) + kpSps.iNumRefFrames + 3
            } else {
                kpSps.iNumRefFrames + 2
            }
        }
    };
    if pipeline_threads >= 2 {
        cap += pipeline_threads + 2;
    }
    if cap < 2 {
        cap = 2;
    }
    cap
}

/// Resolved picture-pool dimensions and target slot count for a sequence boundary.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SeqPoolGeometry {
    pub active_sps: Option<SpsRef>,
    pub mb_w: u32,
    pub mb_h: u32,
    pub target_cap: usize,
}

/// Resolves the active SPS (via fallback scan across active layers and SPS tables),
/// maximum macroblock dimensions across `layer_sps` and `au[start..=end]`, and
/// target pool capacity for a sequence start or resolution/capacity check.
pub(crate) fn resolve_seq_pool_geometry(
    pCtx: &SWelsDecoderContext,
    preferred_active: Option<SpsRef>,
    layer_sps: &[Option<SpsRef>; MAX_LAYER_NUM],
    au: Option<&SAccessUnit>,
    start: usize,
    end: usize,
) -> Option<SeqPoolGeometry> {
    // The fallback scan yields the *id* of the first initialized entry.
    let active = preferred_active
        .or_else(|| layer_sps.iter().rev().flatten().copied().next())
        .or_else(|| {
            pCtx.sSpsPpsCtx
                .sSpsBuffer
                .iter()
                .position(|sps| sps.as_deref().is_some_and(|s| s.uiTotalMbCount > 0))
                .map(|i| SpsRef {
                    id: i as i32,
                    subset: false,
                })
        })
        .or_else(|| {
            pCtx.sSpsPpsCtx
                .sSubsetSpsBuffer
                .iter()
                .position(|sub| sub.as_deref().is_some_and(|s| s.sSps.uiTotalMbCount > 0))
                .map(|i| SpsRef {
                    id: i as i32,
                    subset: true,
                })
        });

    let active_sps_val = sps_of(&pCtx.sSpsPpsCtx, active)?;
    let mut mb_w = active_sps_val.iMbWidth;
    let mut mb_h = active_sps_val.iMbHeight;
    for lsps in layer_sps.iter().flatten().copied() {
        if let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, Some(lsps)) {
            mb_w = mb_w.max(sps.iMbWidth);
            mb_h = mb_h.max(sps.iMbHeight);
        }
    }
    if let Some(au) = au {
        for i in start..=end {
            if let Some(nal) = au.node(i)
                && let Some(sps) = sps_of(
                    &pCtx.sSpsPpsCtx,
                    nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref,
                )
            {
                mb_w = mb_w.max(sps.iMbWidth);
                mb_h = mb_h.max(sps.iMbHeight);
            }
        }
    }
    let target_cap =
        target_pool_capacity_for_sps(Some(active_sps_val), pCtx.pipeline_threads).max(1) as usize;
    Some(SeqPoolGeometry {
        active_sps: active,
        mb_w,
        mb_h,
        target_cap,
    })
}

/// Adaptive picture-queue size, `iNumRefFrames + 2` (the extra two are the EC MV copy
/// exchange buffers) — or, for a stream that reorders, `GetDpbSize() +
/// iNumRefFrames + 3`. `GetTargetRefListSize` in `decoder.cpp`.
pub fn GetTargetRefListSize(pCtx: &mut SWelsDecoderContext) -> i32 {
    let kpSps = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps);
    target_pool_capacity_for_sps(kpSps, pCtx.pipeline_threads)
}

pub fn SyncPictureResolutionExt(pCtx: &mut SWelsDecoderContext, iWidth: u32, iHeight: u32) -> i32 {
    let iPicWidth = (iWidth << 4) as i32;
    let iPicHeight = (iHeight << 4) as i32;
    let iPicBufSize = GetTargetRefListSize(pCtx);
    pCtx.iPicQueueNumber = iPicBufSize;

    // `WelsRequestMem` (`decoder.cpp`). The caller (`AllocPicBuffOnNewSeqBegin`)
    // has already run `WelsResetRefPic`, so the reference lists are clear of the
    // pool being dropped or reordered here.
    let size_changed = pCtx.bHaveGotMemory
        && (iPicWidth != pCtx.iImgWidthInPixel || iPicHeight != pCtx.iImgHeightInPixel);
    let prev_next_frame_id = if size_changed {
        let next_id = pCtx.pPicBuff.as_deref().map(|pool| pool.next_frame_id());
        pCtx.pPicBuff = None;
        pCtx.inline_partial = None;
        pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = None;
        // Keep `pCtx.last_output_pic` intact: it holds an `Arc`-backed `OutputHandle`
        // independent of `pPicBuff`, so if an earlier AU in the same `WelsDecodeBs`
        // call stamped `ppDst` and this resolution-changing AU exits early, the
        // output planes stay pinned until `decode_raw` takes or clears them.
        next_id
    } else {
        None
    };

    if pCtx.pPicBuff.is_none() {
        let Some(mut pool) = ProgressivePicPool::try_new(
            crate::decoder::decoder_context::parse_only(&pCtx.pParam),
            iPicBufSize.max(1) as usize,
            iPicWidth,
            iPicHeight,
        ) else {
            pCtx.bHaveGotMemory = false;
            pCtx.iErrorCode |= dsOutOfMemory;
            return ERR_INFO_OUT_OF_MEMORY;
        };
        if let Some(id) = prev_next_frame_id {
            pool.set_next_frame_id(id);
        }
        pCtx.pPicBuff = Some(Box::new(pool));
        pCtx.iImgWidthInPixel = iPicWidth;
        pCtx.iImgHeightInPixel = iPicHeight;
        pCtx.bHaveGotMemory = true;
        pCtx.inline_partial = None;
    } else {
        // Same resolution, different queue size: a stream that changes
        // `num_ref_frames` without changing resolution.
        let capacity = pCtx
            .pPicBuff
            .as_deref()
            .map_or(0, |pool| pool.capacity() as i32);
        if capacity != iPicBufSize {
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_INFO,
                &format!(
                    "WelsRequestMem(): memory re-alloc for no resolution change (size = {} * {}), ref list size change from {} to {}",
                    iPicWidth, iPicHeight, capacity, iPicBufSize
                ),
            );
            let Some(pool) = pCtx.pPicBuff.as_deref_mut() else {
                pCtx.iErrorCode |= dsOutOfMemory;
                return ERR_INFO_INVALID_PARAM;
            };
            let ok = if capacity < iPicBufSize {
                pool.grow(iPicBufSize as usize)
            } else {
                pool.shrink(iPicBufSize.max(1) as usize)
            };
            if !ok {
                pCtx.iErrorCode |= dsOutOfMemory;
                return ERR_INFO_OUT_OF_MEMORY;
            }
            pCtx.iImgWidthInPixel = iPicWidth;
            pCtx.iImgHeightInPixel = iPicHeight;
            pCtx.bHaveGotMemory = true;
            pCtx.inline_partial = None;
        }
        let capacity = pCtx
            .pPicBuff
            .as_deref()
            .map_or(0, |pool| pool.capacity() as i32);
        pCtx.iPicQueueNumber = capacity;
    }
    let iErr = InitialDqLayersContext(pCtx, iPicWidth, iPicHeight);
    if iErr != ERR_NONE {
        pCtx.iErrorCode |= dsBitstreamError;
        return iErr;
    }
    ERR_NONE
}

#[inline]
pub fn WelsResetRefPic(pCtx: &mut SWelsDecoderContext) {
    crate::decoder::manage_dec_ref::WelsResetRefPic(pCtx)
}

use crate::decoder::error_concealment::need_error_con;

#[inline]
/// `ResetActiveSPSForEachLayer` in `decoder_context.h`.
pub fn ResetActiveSPSForEachLayer(pCtx: &mut SWelsDecoderContext) {
    if pCtx.iTotalNumMbRec == 0 {
        for i in 0..MAX_LAYER_NUM {
            pCtx.sSpsPpsCtx.pActiveLayerSps[i] = None;
        }
    }
}

/// Reads the three feedback fields `DECODER_OPTION_VCL_NAL`,
/// `DECODER_OPTION_TEMPORAL_ID` and `DECODER_OPTION_IS_REF_PIC` from the access unit's
/// **first** NAL (`uiStartPos`, not the last — the AU is ordered and the base layer
/// leads it). With no AU available the three fields keep their per-call reset values.
pub fn GetVclNalTemporalId(pCtx: &mut SWelsDecoderContext) {
    let Some(pAccessUnit) = cur_au(&mut pCtx.access_unit) else {
        return;
    };
    let idx = pAccessUnit.uiStartPos as usize;
    let Some(nal) = pAccessUnit.node(idx) else {
        return;
    };
    let uiTemporalId = nal.sNalHeaderExt.uiTemporalId;
    let uiNalRefIdc = nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc;
    pCtx.iFeedbackVclNalInAu = FEEDBACK_VCL_NAL;
    pCtx.iFeedbackTidInAu = i32::from(uiTemporalId);
    pCtx.iFeedbackNalRefIdc = i32::from(uiNalRefIdc);
}

use crate::common::cpu_core::{GetCPUCount, WELS_CPU_SSE2};
use crate::decoder::decode_mb_aux::{
    idct_four_res_add_pred_c, idct_res_add_pred_c, idct_res_add_pred8x8_c,
};
use crate::decoder::error_concealment::InitErrorCon;
use crate::decoder::get_intra_predictor::{
    chroma_pred_dc, chroma_pred_dc_left, chroma_pred_dc_na, chroma_pred_dc_top, chroma_pred_h,
    chroma_pred_plane, chroma_pred_v, i4x4_luma_pred_dc, i4x4_luma_pred_dc_left,
    i4x4_luma_pred_dc_na, i4x4_luma_pred_dc_top, i4x4_luma_pred_ddl, i4x4_luma_pred_ddl_top,
    i4x4_luma_pred_ddr, i4x4_luma_pred_h, i4x4_luma_pred_hd, i4x4_luma_pred_hu, i4x4_luma_pred_v,
    i4x4_luma_pred_vl, i4x4_luma_pred_vl_top, i4x4_luma_pred_vr, i8x8_luma_pred_dc,
    i8x8_luma_pred_dc_left, i8x8_luma_pred_dc_na, i8x8_luma_pred_dc_top, i8x8_luma_pred_ddl,
    i8x8_luma_pred_ddl_top, i8x8_luma_pred_ddr, i8x8_luma_pred_h, i8x8_luma_pred_hd,
    i8x8_luma_pred_hu, i8x8_luma_pred_v, i8x8_luma_pred_vl, i8x8_luma_pred_vl_top,
    i8x8_luma_pred_vr, i16x16_luma_pred_dc, i16x16_luma_pred_dc_left, i16x16_luma_pred_dc_na,
    i16x16_luma_pred_dc_top, i16x16_luma_pred_h, i16x16_luma_pred_plane, i16x16_luma_pred_v,
};
use crate::decoder::nalu::{CheckAccessUnitBoundaryExt, IS_PARAM_SETS_NALS, ParseNonVclNal};
use crate::decoder::parse_mb_syn_cavlc::InitVlcTable;
/// The kernel set the dispatch sites below call: `simd::x86_64` or `simd::aarch64` by
/// default, `simd::scalar` under `--features scalar` or on a target with neither. The
/// kernels share their names with the scalars in this module, so the module qualifier
/// has to stay at each site.
use crate::simd::{detect_cpu_features, kernels};

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_frame_construction_common(
    pCtx: &mut SWelsDecoderContext,
    entry: &mut DpbEntry,
    mb_w: usize,
    mb_h: usize,
    qp_stats: FrameQpStats,
    b_new_seq_begin: bool,
    update_ctx_crop: Option<SPosOffset>,
    effective_crop: Option<SPosOffset>,
    idr_flag: bool,
    total_mb_rec: i32,
    mb_eced_num: i32,
    mb_eced_prop_num: i32,
    slice_recon_damaged: bool,
    stamp_planes: bool,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    let kiWidth = (mb_w as i32) << 4;
    let kiHeight = (mb_h as i32) << 4;
    let kiTotalNumMbInCurLayer = (mb_w * mb_h) as i32;
    let mut bFrameCompleteFlag = true;

    if b_new_seq_begin {
        if let Some(crop) = update_ctx_crop {
            pCtx.sFrameCrop = crop;
        }
        // Clear `bParamSetsLostFlag` once an IDR or complete picture is reconstructed.
        pCtx.bParamSetsLostFlag = false;
        if total_mb_rec == kiTotalNumMbInCurLayer {
            pCtx.bPrintFrameErrorTraceFlag = true;
            pCtx.iIgnoredErrorInfoPacketCount = 0;
        }
    }

    let crop = effective_crop.unwrap_or(pCtx.sFrameCrop);
    let kiActualWidth = kiWidth.saturating_sub(
        crop.iLeftOffset
            .saturating_add(crop.iRightOffset)
            .saturating_mul(2),
    );
    let kiActualHeight = kiHeight.saturating_sub(
        crop.iTopOffset
            .saturating_add(crop.iBottomOffset)
            .saturating_mul(2),
    );
    if crop.iLeftOffset < 0
        || crop.iRightOffset < 0
        || crop.iTopOffset < 0
        || crop.iBottomOffset < 0
        || kiActualWidth <= 0
        || kiActualHeight <= 0
    {
        pCtx.iTotalNumMbRec = 0;
        pCtx.last_output_pic = None;
        *ppDst = [std::ptr::null(); 3];
        pDstInfo.pDst = [std::ptr::null(); 3];
        pDstInfo.iBufferStatus = 0;
        pCtx.iErrorCode |= dsBitstreamError;
        return ERR_INFO_INVALID_PARAM;
    }

    if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
        {
            let stat = &mut pCtx.pDecoderStatistics;
            if stat.uiWidth != kiActualWidth as u32 || stat.uiHeight != kiActualHeight as u32 {
                stat.uiResolutionChangeTimes += 1;
                stat.uiWidth = kiActualWidth as u32;
                stat.uiHeight = kiActualHeight as u32;
            }
        }
        update_dec_stat_from_qp_stats(
            &mut pCtx.pDecoderStatistics,
            true,
            false,
            Some(qp_stats),
            true,
            entry.is_complete,
        );
    }

    if total_mb_rec != kiTotalNumMbInCurLayer {
        bFrameCompleteFlag = false;
        if pCtx.bInstantDecFlag {
            return ERR_INFO_MB_NUM_INADEQUATE;
        }
    } else if idr_flag && pCtx.iErrorCode == dsErrorFree && !slice_recon_damaged {
        entry.is_complete = true;
        pCtx.bFreezeOutput = false;
    }

    pCtx.iTotalNumMbRec = 0;

    pDstInfo.uiOutYuvTimeStamp = entry.timestamp;
    pDstInfo.UsrData.sys_mut().iFormat = videoFormatI420;
    pDstInfo.UsrData.sys_mut().iWidth = kiActualWidth;
    pDstInfo.UsrData.sys_mut().iHeight = kiActualHeight;
    pDstInfo.UsrData.sys_mut().iStride[0] = entry.pic.linesize(0);
    pDstInfo.UsrData.sys_mut().iStride[1] = entry.pic.linesize(1);
    if stamp_planes {
        let out_ref = stamp_dst_planes_reader(&entry.pic, &crop, ppDst, pDstInfo);
        pCtx.last_output_pic = out_ref;
        if pCtx.last_output_pic.is_none() {
            pCtx.iErrorCode |= dsBitstreamError;
            return ERR_INFO_INVALID_PARAM;
        }
    }
    pDstInfo.iBufferStatus = 1;

    let bOutResChange = pCtx.iLastImgWidthInPixel != pDstInfo.UsrData.sys().iWidth
        || pCtx.iLastImgHeightInPixel != pDstInfo.UsrData.sys().iHeight;
    pCtx.iLastImgWidthInPixel = pDstInfo.UsrData.sys().iWidth;
    pCtx.iLastImgHeightInPixel = pDstInfo.UsrData.sys().iHeight;

    if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
        pDstInfo.iBufferStatus = (bFrameCompleteFlag && entry.is_complete) as i32;
    } else if pCtx.pParam.eEcActiveIdc == ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
        || pCtx.pParam.eEcActiveIdc == ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE
            && pCtx.iErrorCode != dsErrorFree
            && bOutResChange
    {
        pCtx.bFreezeOutput = true;
    }

    if pDstInfo.iBufferStatus == 0 {
        if !bFrameCompleteFlag {
            pCtx.iErrorCode |= dsBitstreamError;
        }
        return ERR_INFO_MB_NUM_INADEQUATE;
    }

    if pCtx.bFreezeOutput {
        pDstInfo.iBufferStatus = 0;
    }

    pCtx.iMbEcedNum = mb_eced_num;
    pCtx.iMbNum = entry.mb_num;
    pCtx.iMbEcedPropNum = mb_eced_prop_num;

    if pCtx.pParam.eEcActiveIdc != ERROR_CON_DISABLE {
        if pDstInfo.iBufferStatus != 0 {
            let stat = &mut pCtx.pDecoderStatistics;
            if stat.uiWidth != kiActualWidth as u32 || stat.uiHeight != kiActualHeight as u32 {
                stat.uiResolutionChangeTimes += 1;
                stat.uiWidth = kiActualWidth as u32;
                stat.uiHeight = kiActualHeight as u32;
            }
        }
        update_dec_stat_from_qp_stats(
            &mut pCtx.pDecoderStatistics,
            false,
            pCtx.bFreezeOutput,
            Some(qp_stats),
            pDstInfo.iBufferStatus != 0,
            entry.is_complete,
        );
    }

    ERR_NONE
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_frame_construction(
    pCtx: &mut SWelsDecoderContext,
    entry: &mut DpbEntry,
    last_sps_ref: Option<SpsRef>,
    idr_flag: bool,
    mb_eced_num: i32,
    mb_eced_prop_num: i32,
    slice_recon_damaged: bool,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    if pCtx.pParam.bParseOnly {
        let (kiWidth, kiHeight, kiTotalNumMbInCurLayer) = {
            let pCurDq = &pCtx.inline_worker.dq;
            (
                pCurDq.iMbWidth << 4,
                pCurDq.iMbHeight << 4,
                pCurDq.iMbWidth * pCurDq.iMbHeight,
            )
        };
        if pCtx.bNewSeqBegin {
            let sFrameCrop = sps_of(&pCtx.sSpsPpsCtx, last_sps_ref).map(|sps| sps.sFrameCrop);
            if let Some(sFrameCrop) = sFrameCrop {
                pCtx.sFrameCrop = sFrameCrop;
            }
            pCtx.bParamSetsLostFlag = false;
            if pCtx.iTotalNumMbRec == kiTotalNumMbInCurLayer {
                pCtx.bPrintFrameErrorTraceFlag = true;
                pCtx.iIgnoredErrorInfoPacketCount = 0;
            }
        }
        let kiActualWidth =
            kiWidth - (pCtx.sFrameCrop.iLeftOffset + pCtx.sFrameCrop.iRightOffset) * 2;
        let kiActualHeight =
            kiHeight - (pCtx.sFrameCrop.iTopOffset + pCtx.sFrameCrop.iBottomOffset) * 2;
        let qp_stats = compute_frame_qp_stats(
            pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE,
            &pCtx.inline_worker.dq,
        );
        if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
            {
                let stat = &mut pCtx.pDecoderStatistics;
                if stat.uiWidth != kiActualWidth as u32 || stat.uiHeight != kiActualHeight as u32 {
                    stat.uiResolutionChangeTimes += 1;
                    stat.uiWidth = kiActualWidth as u32;
                    stat.uiHeight = kiActualHeight as u32;
                }
            }
            update_dec_stat_from_qp_stats(
                &mut pCtx.pDecoderStatistics,
                true,
                false,
                Some(qp_stats),
                true,
                entry.is_complete,
            );
        }
        if pCtx.iErrorCode == dsErrorFree {
            let sps_dims = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|sps| {
                (
                    (sps.iMbWidth as i32) * 16
                        - ((sps.sFrameCrop.iLeftOffset + sps.sFrameCrop.iRightOffset) << 1),
                    (sps.iMbHeight as i32) * 16
                        - ((sps.sFrameCrop.iTopOffset + sps.sFrameCrop.iBottomOffset) << 1),
                )
            });
            // The IDR SPS/PPS prepend, the two capacity checks, `ExpandBsLenBuffer`,
            // and the per-NAL copy out of `sSavedData`. Both capacity checks are
            // hoisted above the copies: they are functions only of `iNalNum` and the
            // access unit's index range, which no copy changes.
            let (iIdx0, iEndIdx0) = match cur_au(&mut pCtx.access_unit) {
                Some(au) => (au.uiStartPos as i32, au.uiEndPos as i32),
                None => (0, -1),
            };
            let (bIdrFlag, bSubSps) =
                match cur_au(&mut pCtx.access_unit).and_then(|au| au.node(iIdx0 as usize)) {
                    Some(nal) => (
                        nal.sNalHeaderExt.bIdrFlag,
                        nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_EXT,
                    ),
                    None => (false, false),
                };
            let bDoPrepend = bIdrFlag && pCtx.bFrameFinish;
            let iSpsId = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .map(|sps| sps.iSpsId)
                .unwrap_or(-1);
            let iPpsId = active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps)
                .map(|pps| pps.iPpsId)
                .unwrap_or(-1);
            let mut iNalNumAfter = parser_bs(&mut pCtx.pParserBsInfo)
                .map(|p| p.iNalNum)
                .unwrap_or(0);
            let iMaxNalNum = |pCtx: &SWelsDecoderContext| -> i32 {
                pCtx.pParserBsInfo
                    .as_deref()
                    .map(|p| p.pNalLenInByte.len() as i32)
                    .unwrap_or(0)
            };
            if bDoPrepend {
                // 2 reserved for sps+pps.
                if iNalNumAfter > iMaxNalNum(pCtx) - 2 {
                    WelsLog(
                        pCtx.sLogCtx,
                        WELS_LOG_INFO,
                        &format!(
                            "DecodeFrameConstruction(): current NAL num ({}) plus sps & pps exceeds permitted num ({}). Will expand",
                            iNalNumAfter,
                            iMaxNalNum(pCtx)
                        ),
                    );
                    if ExpandBsLenBuffer(pCtx, iNalNumAfter + 2) != ERR_NONE {
                        return ERR_INFO_OUT_OF_MEMORY;
                    }
                }
                iNalNumAfter += 2;
            }
            let iNalTotal = iNalNumAfter + iEndIdx0 - iIdx0 + 1;
            if iNalTotal > iMaxNalNum(pCtx) {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_INFO,
                    &format!(
                        "DecodeFrameConstruction(): current NAL num ({}) exceeds permitted num ({}). Will expand",
                        iNalTotal,
                        iMaxNalNum(pCtx)
                    ),
                );
                if ExpandBsLenBuffer(pCtx, iNalTotal) != ERR_NONE {
                    return ERR_INFO_OUT_OF_MEMORY;
                }
            }

            let SWelsDecoderContext {
                access_unit,
                pParserBsInfo,
                sSavedData,
                sSpsBsInfo,
                sSubsetSpsBsInfo,
                sPpsBsInfo,
                bFrameFinish,
                bParamSetsLostFlag,
                iErrorCode,
                ..
            } = &mut *pCtx;
            if let (Some(pCurAu), Some(pParser)) =
                (access_unit.as_deref_mut(), parser_bs(pParserBsInfo))
            {
                let mut iTotalNalLen: i32 = 0;
                for i in 0..pParser.iNalNum {
                    if let Some(len) = pParser.pNalLenInByte.as_slice().get(i as usize) {
                        iTotalNalLen += *len;
                    }
                }
                let mut iDstPos = iTotalNalLen.max(0) as usize;
                let mut iIdx = pCurAu.uiStartPos as i32;
                let iEndIdx = pCurAu.uiEndPos as i32;
                if let Some(nal) = pCurAu.node(iIdx as usize) {
                    pParser.uiOutBsTimeStamp = nal.uiTimeStamp;
                }
                if let Some((w, h)) = sps_dims {
                    pParser.iSpsWidthInPixel = w;
                    pParser.iSpsHeightInPixel = h;
                }

                // An IDR that opens a frame gets the active SPS and PPS written in
                // front of it, from the caches `ParseSps`/`ParsePps` fill, whether or
                // not the source stream repeated them. This makes the parse-only
                // output independently decodable.
                if bDoPrepend {
                    *bParamSetsLostFlag = false;
                    let sps_row = if bSubSps {
                        sSubsetSpsBsInfo.get(iSpsId.max(0) as usize)
                    } else {
                        sSpsBsInfo.get(iSpsId.max(0) as usize)
                    };
                    let pps_row = sPpsBsInfo.get(iPpsId.max(0) as usize);
                    if let (Some(sps_row), Some(pps_row)) = (sps_row, pps_row) {
                        let kSpsLen = sps_row.uiSpsBsLen as usize;
                        let kPpsLen = pps_row.uiPpsBsLen as usize;
                        if iDstPos + kSpsLen + kPpsLen >= MAX_ACCESS_UNIT_CAPACITY {
                            *iErrorCode |= dsOutOfMemory;
                            pParser.iNalNum = 0;
                            return ERR_INFO_OUT_OF_MEMORY;
                        }
                        pParser.pDstBuff[iDstPos..iDstPos + kSpsLen]
                            .copy_from_slice(&sps_row.pSpsBsBuf[..kSpsLen]);
                        let iSlot = pParser.iNalNum as usize;
                        if let Some(slot) = pParser.pNalLenInByte.get_mut(iSlot) {
                            *slot = kSpsLen as i32;
                            pParser.iNalNum += 1;
                        }
                        iDstPos += kSpsLen;
                        pParser.pDstBuff[iDstPos..iDstPos + kPpsLen]
                            .copy_from_slice(&pps_row.pPpsBsBuf[..kPpsLen]);
                        let iSlot = pParser.iNalNum as usize;
                        if let Some(slot) = pParser.pNalLenInByte.get_mut(iSlot) {
                            *slot = kPpsLen as i32;
                            pParser.iNalNum += 1;
                        }
                        iDstPos += kPpsLen;
                    }
                    *bFrameFinish = false;
                }

                while iIdx <= iEndIdx {
                    let pCurNal = pCurAu.node(iIdx as usize);
                    if let Some(pCurNal) = pCurNal {
                        let iNalLen = pCurNal.sNalData.sVclNal.iNalLength;
                        let iNalPos = pCurNal.sNalData.sVclNal.iNalPos;
                        let iSlot = pParser.iNalNum as usize;
                        let lens = pParser.pNalLenInByte.as_mut_slice();
                        if let Some(slot) = lens.get_mut(iSlot) {
                            *slot = iNalLen;
                            pParser.iNalNum += 1;
                        }
                        // The source is `sSavedData`, the EBSP copy `ParseNalHeader`
                        // made; `sRawData` holds the de-escaped RBSP and is the wrong
                        // bytes to hand out.
                        if iDstPos + iNalLen.max(0) as usize >= MAX_ACCESS_UNIT_CAPACITY {
                            *iErrorCode |= dsOutOfMemory;
                            pParser.iNalNum = 0;
                            return ERR_INFO_OUT_OF_MEMORY;
                        }
                        if iNalLen > 0 {
                            let kLen = iNalLen as usize;
                            if let Some(src) = sSavedData.bytes().get(iNalPos..iNalPos + kLen) {
                                pParser.pDstBuff[iDstPos..iDstPos + kLen].copy_from_slice(src);
                                iDstPos += kLen;
                            }
                        }
                    }
                    iIdx += 1;
                }

                if pCtx.iTotalNumMbRec == kiTotalNumMbInCurLayer {
                    pCtx.iTotalNumMbRec = 0;
                    pCtx.bFramePending = false;
                    pCtx.bFrameFinish = true;
                } else if pCtx.iTotalNumMbRec != 0 {
                    pCtx.bFramePending = true;
                    entry.is_complete = false;
                    pCtx.bFrameFinish = false;
                    pCtx.iErrorCode |= dsFramePending;
                    return ERR_INFO_PARSEONLY_PENDING;
                }
            }
        } else {
            if let Some(pParser) = parser_bs(&mut pCtx.pParserBsInfo) {
                pParser.uiOutBsTimeStamp = 0;
                pParser.iNalNum = 0;
                pParser.iSpsWidthInPixel = 0;
                pParser.iSpsHeightInPixel = 0;
            }
            return ERR_INFO_PARSEONLY_ERROR;
        }
        return ERR_NONE;
    }

    let (mb_w, mb_h) = (
        pCtx.inline_worker.dq.iMbWidth.max(0) as usize,
        pCtx.inline_worker.dq.iMbHeight.max(0) as usize,
    );
    let qp_stats = compute_frame_qp_stats(
        pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE,
        &pCtx.inline_worker.dq,
    );
    let b_new_seq_begin = pCtx.bNewSeqBegin;
    let update_ctx_crop = if b_new_seq_begin {
        sps_of(&pCtx.sSpsPpsCtx, last_sps_ref).map(|sps| sps.sFrameCrop)
    } else {
        None
    };
    let total_mb_rec = pCtx.iTotalNumMbRec;
    finish_frame_construction_common(
        pCtx,
        entry,
        mb_w,
        mb_h,
        qp_stats,
        b_new_seq_begin,
        update_ctx_crop,
        None,
        idr_flag,
        total_mb_rec,
        mb_eced_num,
        mb_eced_prop_num,
        slice_recon_damaged,
        true,
        ppDst,
        pDstInfo,
    )
}

#[inline]
pub fn CheckSliceNeedReconstruct(uiLayerDqId: u8, uiTargetDqId: u8) -> bool {
    uiLayerDqId == uiTargetDqId
}

#[inline]
pub fn GetTargetDqId(uiTargetDqId: u8, psParam: &SDecodingParam) -> u8 {
    WELS_MIN(uiTargetDqId, psParam.uiTargetDqLayer)
}

/// The header of NAL `i` of the access unit under construction, or `None`.
#[inline]
fn nal_hdr(pCtx: &SWelsDecoderContext, i: Option<usize>) -> Option<&SNalUnitHeaderExt> {
    let i = i?;
    pCtx.access_unit
        .as_deref()
        .and_then(|au| au.node(i))
        .map(|nal| &nal.sNalHeaderExt)
}

#[inline]
pub fn HandleReferenceLostL0(pCtx: &mut SWelsDecoderContext) {
    pCtx.iErrorCode |= dsBitstreamError;
}

#[inline]
pub fn HandleReferenceLost(pCtx: &mut SWelsDecoderContext) {
    pCtx.iErrorCode |= dsRefLost;
}

pub fn ParsePredWeightedTable(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    pSh: &mut SSliceHeader,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(kiRbspStart);
        let mut uiCode: u32 = 0;
        let mut iCode: i32 = 0;

        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        if uiCode > 7 {
            return GENERATE_ERROR_NO(
                ERR_LEVEL_SLICE_HEADER,
                ERR_INFO_INVALID_LUMA_LOG2_WEIGHT_DENOM,
            );
        }
        pSh.sPredWeightTable.uiLumaLog2WeightDenom = uiCode;

        // `Option`, not a defaulted scalar: the two arms below need "no SPS" and
        // "monochrome SPS" kept apart, and they treat them in opposite directions —
        // the first parses nothing without an SPS, the second parses chroma weights
        // because there is none. Collapsing them desynchronises the slice header.
        let uiChromaArrayType =
            sps_of(&pCtx.sSpsPpsCtx, pSh.sps_ref).map(|sps| sps.uiChromaArrayType);

        if uiChromaArrayType.is_some_and(|t| t != 0) {
            if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            if uiCode > 7 {
                return GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_CHROMA_LOG2_WEIGHT_DENOM,
                );
            }
            pSh.sPredWeightTable.uiChromaLog2WeightDenom = uiCode;
        }

        if (pSh.sPredWeightTable.uiLumaLog2WeightDenom
            | pSh.sPredWeightTable.uiChromaLog2WeightDenom)
            > 7
        {
            return ERR_NONE;
        }

        let mut iList = 0;
        while iList < LIST_A {
            for i in 0..(pSh.uiRefCount[iList] as usize) {
                if i >= MAX_REF_PIC_COUNT {
                    break;
                }
                if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode != 0 {
                    if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    if iCode < -128 || iCode > 127 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_LUMA_WEIGHT,
                        );
                    }
                    pSh.sPredWeightTable.sPredList[iList].iLumaWeight[i] = iCode;

                    if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    if iCode < -128 || iCode > 127 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_LUMA_OFFSET,
                        );
                    }
                    pSh.sPredWeightTable.sPredList[iList].iLumaOffset[i] = iCode;
                } else {
                    pSh.sPredWeightTable.sPredList[iList].iLumaWeight[i] =
                        1 << pSh.sPredWeightTable.uiLumaLog2WeightDenom;
                    pSh.sPredWeightTable.sPredList[iList].iLumaOffset[i] = 0;
                }

                if uiChromaArrayType == Some(0) {
                    continue;
                }

                if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode != 0 {
                    for j in 0..2 {
                        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if iCode < -128 || iCode > 127 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_CHROMA_WEIGHT,
                            );
                        }
                        pSh.sPredWeightTable.sPredList[iList].iChromaWeight[i][j] = iCode;

                        if BsGetSe(buf, pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if iCode < -128 || iCode > 127 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_CHROMA_OFFSET,
                            );
                        }
                        pSh.sPredWeightTable.sPredList[iList].iChromaOffset[i][j] = iCode;
                    }
                } else {
                    for j in 0..2 {
                        pSh.sPredWeightTable.sPredList[iList].iChromaWeight[i][j] =
                            1 << pSh.sPredWeightTable.uiChromaLog2WeightDenom;
                        pSh.sPredWeightTable.sPredList[iList].iChromaOffset[i][j] = 0;
                    }
                }
            }
            iList += 1;
            if pSh.eSliceType != B_SLICE {
                break;
            }
        }
        ERR_NONE
    }
}

pub fn ParseRefPicListReordering(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    pSh: &mut SSliceHeader,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(kiRbspStart);
        let keSt = pSh.eSliceType;
        if keSt == I_SLICE || keSt == SI_SLICE {
            return ERR_NONE;
        }
        let pRefPicListReordering = &mut pSh.pRefPicListReordering;
        let Some(pSps) = sps_of(&pCtx.sSpsPpsCtx, pSh.sps_ref) else {
            return ERR_INFO_INVALID_PTR;
        };

        let mut iList = 0;
        let mut uiCode: u32 = 0;
        loop {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pRefPicListReordering.bRefPicListReorderingFlag[iList] = uiCode != 0;

            if pRefPicListReordering.bRefPicListReorderingFlag[iList] {
                let mut iIdx = 0;
                loop {
                    if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    let kuiIdc = uiCode;
                    if (iIdx >= MAX_REF_PIC_COUNT && kuiIdc != 3) || kuiIdc > 3 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_REF_REORDERING,
                        );
                    }
                    pRefPicListReordering.sReorderingSyn[iList][iIdx].uiReorderingOfPicNumsIdc =
                        kuiIdc as _;

                    if kuiIdc == 3 {
                        break;
                    }
                    if iIdx >= pSh.uiRefCount[iList] as usize || iIdx >= MAX_REF_PIC_COUNT {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_REF_REORDERING,
                        );
                    }
                    if kuiIdc == 0 || kuiIdc == 1 {
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if uiCode >= (1u32 << pSps.uiLog2MaxFrameNum) {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_REF_REORDERING,
                            );
                        }
                        pRefPicListReordering.sReorderingSyn[iList][iIdx].uiAbsDiffPicNumMinus1 =
                            uiCode;
                    } else if kuiIdc == 2 {
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        if uiCode >= MAX_REF_PIC_COUNT as u32 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_REF_REORDERING,
                            );
                        }
                        pRefPicListReordering.sReorderingSyn[iList][iIdx].uiLongTermPicNum =
                            uiCode as u16;
                    }
                    iIdx += 1;
                }
            }
            if keSt != B_SLICE {
                break;
            }
            iList += 1;
            if iList >= LIST_A {
                break;
            }
        }
        ERR_NONE
    }
}

pub fn ParseDecRefPicMarking(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    pSh: &mut SSliceHeader,
    sps_ref: Option<SpsRef>,
    kbIdrFlag: bool,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(kiRbspStart);
        let Some((uiLog2MaxFrameNum, iNumRefFrames)) =
            sps_of(&pCtx.sSpsPpsCtx, sps_ref).map(|sps| (sps.uiLog2MaxFrameNum, sps.iNumRefFrames))
        else {
            return ERR_INFO_INVALID_PTR;
        };
        let kpRefMarking = &mut pSh.sRefMarking;
        let mut uiCode: u32 = 0;

        if kbIdrFlag {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            kpRefMarking.bNoOutputOfPriorPicsFlag = uiCode != 0;
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            kpRefMarking.bLongTermRefFlag = uiCode != 0;
        } else {
            if BsGetOneBit(buf, pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            kpRefMarking.bAdaptiveRefPicMarkingModeFlag = uiCode != 0;
            if kpRefMarking.bAdaptiveRefPicMarkingModeFlag {
                let mut iIdx = 0;
                let mut bAllowMmco5 = true;
                let mut bMmco4Exist = false;
                let mut bMmco5Exist = false;
                let mut bMmco6Exist = false;

                while iIdx < MAX_MMCO_COUNT {
                    if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    let kuiMmco = uiCode;
                    kpRefMarking.sMmcoRef[iIdx].uiMmcoType = kuiMmco;
                    if kuiMmco == MMCO_END {
                        break;
                    }
                    if kuiMmco == MMCO_SHORT2UNUSED || kuiMmco == MMCO_SHORT2LONG {
                        bAllowMmco5 = false;
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        // Mask `difference_of_pic_nums_minus1` modulo `MaxFrameNum` so
                        // `iDiffOfPicNum` stays in `1..=MaxFrameNum` and
                        // `iFrameNum - iDiffOfPicNum` cannot overflow.
                        let mask = (1u32 << uiLog2MaxFrameNum) - 1;
                        kpRefMarking.sMmcoRef[iIdx].iDiffOfPicNum = ((uiCode & mask) + 1) as i32;
                        kpRefMarking.sMmcoRef[iIdx].iShortFrameNum = (pSh.iFrameNum
                            - kpRefMarking.sMmcoRef[iIdx].iDiffOfPicNum)
                            & (mask as i32);
                    } else if kuiMmco == MMCO_LONG2UNUSED {
                        bAllowMmco5 = false;
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        kpRefMarking.sMmcoRef[iIdx].uiLongTermPicNum = uiCode;
                    }
                    if kuiMmco == MMCO_SHORT2LONG || kuiMmco == MMCO_LONG {
                        if kuiMmco == MMCO_LONG {
                            if bMmco6Exist {
                                return -1;
                            }
                            bMmco6Exist = true;
                        }
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        kpRefMarking.sMmcoRef[iIdx].iLongTermFrameIdx =
                            uiCode.min(i32::MAX as u32) as i32;
                    } else if kuiMmco == MMCO_SET_MAX_LONG {
                        if bMmco4Exist {
                            return -1;
                        }
                        bMmco4Exist = true;
                        if BsGetUe(buf, pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        let iMaxLongTermFrameIdx = (uiCode as i64) - 1;
                        if iMaxLongTermFrameIdx > iNumRefFrames as i64 {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_REF_MARKING,
                            );
                        }
                        kpRefMarking.sMmcoRef[iIdx].iMaxLongTermFrameIdx =
                            iMaxLongTermFrameIdx as i32;
                    } else if kuiMmco == MMCO_RESET {
                        if !bAllowMmco5 || bMmco5Exist {
                            return -1;
                        }
                        bMmco5Exist = true;
                        // Do not zero `prevPicOrderCnt*` or `iPicOrderCntLsb` while
                        // parsing the slice header: ITU-T H.264 7.4.1.2.4 needs the
                        // coded `pic_order_cnt_lsb` for AU boundary checks, and 8.2.1
                        // Note 1 updates POC state only after decoding the picture
                        // (`FinishPictureOrderCount` + `WelsMarkAsRef`).
                    }
                    iIdx += 1;
                }
            }
        }
        ERR_NONE
    }
}

pub fn FillDefaultSliceHeaderExt(
    pShExt: &mut SSliceHeaderExt,
    pNalExt: &SNalUnitHeaderExt,
) -> bool {
    {
        pShExt.bBasePredWeightTableFlag =
            !(pNalExt.bNoInterLayerPredFlag || pNalExt.uiQualityId > 0);
        pShExt.uiRefLayerDqId = 255;
        pShExt.uiDisableInterLayerDeblockingFilterIdc = 0;
        pShExt.iInterLayerSliceAlphaC0Offset = 0;
        pShExt.iInterLayerSliceBetaOffset = 0;
        pShExt.bConstrainedIntraResamplingFlag = false;
        pShExt.uiRefLayerChromaPhaseXPlus1Flag = 0;
        pShExt.uiRefLayerChromaPhaseYPlus1 = 1;
        pShExt.iScaledRefLayerPicWidthInSampleLuma = pShExt.sSliceHeader.iMbWidth << 4;
        pShExt.iScaledRefLayerPicHeightInSampleLuma = pShExt.sSliceHeader.iMbHeight << 4;
        pShExt.bSliceSkipFlag = false;
        pShExt.bAdaptiveBaseModeFlag = false;
        pShExt.bDefaultBaseModeFlag = false;
        pShExt.bAdaptiveMotionPredFlag = false;
        pShExt.bDefaultMotionPredFlag = false;
        pShExt.bAdaptiveResidualPredFlag = false;
        pShExt.bDefaultResidualPredFlag = false;
        pShExt.bTCoeffLevelPredFlag = false;
        pShExt.uiScanIdxStart = 0;
        pShExt.uiScanIdxEnd = 15;
        true
    }
}

pub fn InitBsBuffer(pCtx: &mut SWelsDecoderContext) -> i32 {
    match RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY * MAX_BUFFERED_NUM) {
        Ok(raw) => pCtx.sRawData = raw,
        Err(()) => return ERR_INFO_OUT_OF_MEMORY,
    }

    if pCtx.pParam.bParseOnly {
        pCtx.pParserBsInfo = Some(Box::new(ParseOnlyBsBuffers {
            pDstBuff: vec![0u8; MAX_ACCESS_UNIT_CAPACITY],
            pNalLenInByte: vec![0i32; MAX_NAL_UNITS_IN_LAYER + 2],
            ..Default::default()
        }));

        match RawDataBuffer::try_new_zeroed(pCtx.sRawData.len()) {
            Ok(saved) => pCtx.sSavedData = saved,
            Err(()) => return ERR_INFO_OUT_OF_MEMORY,
        }
    }
    ERR_NONE
}

pub fn ExpandBsLenBuffer(pCtx: &mut SWelsDecoderContext, kiCurrLen: i32) -> i32 {
    if !parser_bs(&mut pCtx.pParserBsInfo).is_some_and(|p| !p.pNalLenInByte.as_slice().is_empty()) {
        return ERR_INFO_INVALID_ACCESS;
    }
    if kiCurrLen >= MAX_MB_SIZE + 2 {
        pCtx.iErrorCode |= dsOutOfMemory;
        return ERR_INFO_OUT_OF_MEMORY;
    }
    let Some(pParser) = parser_bs(&mut pCtx.pParserBsInfo) else {
        return ERR_INFO_INVALID_ACCESS;
    };
    let mut iNewLen = kiCurrLen << 1;
    iNewLen = WELS_MIN(iNewLen, MAX_MB_SIZE + 2);
    pParser.pNalLenInByte.resize(iNewLen as usize, 0);
    ERR_NONE
}

pub(crate) fn init_worker_funcs(ws: &mut WorkerState, cpu_flag: u32) {
    // 3. IDCT Inverse Transform
    ws.idct_res_add_pred_func = Some(idct_res_add_pred_c);
    ws.idct_res_add_pred_func8x8 = Some(idct_res_add_pred8x8_c);
    ws.idct_four_res_add_pred_func = Some(idct_four_res_add_pred_c);

    if (cpu_flag & WELS_CPU_SSE2) != 0 {
        ws.idct_res_add_pred_func = Some(kernels::dct::idct_res_add_pred);
        ws.idct_res_add_pred_func8x8 = Some(kernels::dct::idct_res_add_pred8x8);
        ws.idct_four_res_add_pred_func = Some(kernels::dct::idct_four_res_add_pred);
    }

    // 4. Intra Prediction
    ws.i4x4_luma_pred_func = [
        Some(i4x4_luma_pred_v),
        Some(i4x4_luma_pred_h),
        Some(i4x4_luma_pred_dc),
        Some(i4x4_luma_pred_ddl),
        Some(i4x4_luma_pred_ddr),
        Some(i4x4_luma_pred_vr),
        Some(i4x4_luma_pred_hd),
        Some(i4x4_luma_pred_vl),
        Some(i4x4_luma_pred_hu),
        Some(i4x4_luma_pred_dc_left),
        Some(i4x4_luma_pred_dc_top),
        Some(i4x4_luma_pred_dc_na),
        Some(i4x4_luma_pred_ddl_top),
        Some(i4x4_luma_pred_vl_top),
    ];

    ws.i16x16_luma_pred_func = [
        Some(i16x16_luma_pred_v),
        Some(i16x16_luma_pred_h),
        Some(i16x16_luma_pred_dc),
        Some(i16x16_luma_pred_plane),
        Some(i16x16_luma_pred_dc_left),
        Some(i16x16_luma_pred_dc_top),
        Some(i16x16_luma_pred_dc_na),
    ];

    ws.ichroma_pred_func = [
        Some(chroma_pred_dc),
        Some(chroma_pred_h),
        Some(chroma_pred_v),
        Some(chroma_pred_plane),
        Some(chroma_pred_dc_left),
        Some(chroma_pred_dc_top),
        Some(chroma_pred_dc_na),
    ];

    ws.i8x8_luma_pred_func = [
        Some(i8x8_luma_pred_v),
        Some(i8x8_luma_pred_h),
        Some(i8x8_luma_pred_dc),
        Some(i8x8_luma_pred_ddl),
        Some(i8x8_luma_pred_ddr),
        Some(i8x8_luma_pred_vr),
        Some(i8x8_luma_pred_hd),
        Some(i8x8_luma_pred_vl),
        Some(i8x8_luma_pred_hu),
        Some(i8x8_luma_pred_dc_left),
        Some(i8x8_luma_pred_dc_top),
        Some(i8x8_luma_pred_dc_na),
        Some(i8x8_luma_pred_ddl_top),
        Some(i8x8_luma_pred_vl_top),
    ];

    // The vector predictors, for the slots that have one. `WELS_CPU_SSE2` names the
    // slot, not the instruction set: the aarch64 kernel set reports it too, so this
    // one test installs the SSE2 kernels on x86_64 and the NEON kernels on aarch64.
    //
    // The slots left scalar are the ones with nothing to vectorize — the DC fills
    // with no neighbour to average (`DC_128`, chroma `DC_L`) and the 4x4 `*_TOP`
    // variants, which upstream also leaves in C on x86.
    if (cpu_flag & WELS_CPU_SSE2) != 0 {
        use crate::decoder::decoder_context::{
            C_PRED_DC, C_PRED_DC_T, C_PRED_H, C_PRED_P, C_PRED_V, I4_PRED_DC, I4_PRED_DDL,
            I4_PRED_DDR, I4_PRED_H, I4_PRED_HD, I4_PRED_HU, I4_PRED_V, I4_PRED_VL, I4_PRED_VR,
            I16_PRED_DC, I16_PRED_DC_128, I16_PRED_DC_L, I16_PRED_DC_T, I16_PRED_H, I16_PRED_P,
            I16_PRED_V,
        };
        use kernels::intra_pred::*;

        ws.i16x16_luma_pred_func[I16_PRED_V] = Some(dec_i16x16_luma_pred_v);
        ws.i16x16_luma_pred_func[I16_PRED_H] = Some(dec_i16x16_luma_pred_h);
        ws.i16x16_luma_pred_func[I16_PRED_DC] = Some(dec_i16x16_luma_pred_dc);
        ws.i16x16_luma_pred_func[I16_PRED_P] = Some(dec_i16x16_luma_pred_plane);
        ws.i16x16_luma_pred_func[I16_PRED_DC_T] = Some(dec_i16x16_luma_pred_dc_top);
        ws.i16x16_luma_pred_func[I16_PRED_DC_L] = Some(dec_i16x16_luma_pred_dc_left);
        ws.i16x16_luma_pred_func[I16_PRED_DC_128] = Some(dec_i16x16_luma_pred_dc_na);

        ws.ichroma_pred_func[C_PRED_DC] = Some(dec_chroma_pred_dc);
        ws.ichroma_pred_func[C_PRED_H] = Some(dec_chroma_pred_h);
        ws.ichroma_pred_func[C_PRED_V] = Some(dec_chroma_pred_v);
        ws.ichroma_pred_func[C_PRED_P] = Some(dec_chroma_pred_plane);
        ws.ichroma_pred_func[C_PRED_DC_T] = Some(dec_chroma_pred_dc_top);

        ws.i4x4_luma_pred_func[I4_PRED_V] = Some(dec_i4x4_luma_pred_v);
        ws.i4x4_luma_pred_func[I4_PRED_H] = Some(dec_i4x4_luma_pred_h);
        ws.i4x4_luma_pred_func[I4_PRED_DC] = Some(dec_i4x4_luma_pred_dc);
        ws.i4x4_luma_pred_func[I4_PRED_DDL] = Some(dec_i4x4_luma_pred_ddl);
        ws.i4x4_luma_pred_func[I4_PRED_DDR] = Some(dec_i4x4_luma_pred_ddr);
        ws.i4x4_luma_pred_func[I4_PRED_VR] = Some(dec_i4x4_luma_pred_vr);
        ws.i4x4_luma_pred_func[I4_PRED_HD] = Some(dec_i4x4_luma_pred_hd);
        ws.i4x4_luma_pred_func[I4_PRED_VL] = Some(dec_i4x4_luma_pred_vl);
        ws.i4x4_luma_pred_func[I4_PRED_HU] = Some(dec_i4x4_luma_pred_hu);
    }
}

/// Detects SIMD hardware capabilities. `WelsCPUFeatureDetect` in `decoder.cpp`.
pub fn WelsCPUFeatureDetect(pCpuCores: &mut i32) -> u32 {
    *pCpuCores = GetCPUCount();
    detect_cpu_features()
}

/// Fills the decoder context's default field values. `WelsDecoderDefaults` in
/// `decoder.cpp`.
pub fn WelsDecoderDefaults(pCtx: &mut SWelsDecoderContext, pLogCtx: Option<&SLogContext>) {
    if let Some(pLogCtx) = pLogCtx {
        pCtx.sLogCtx = *pLogCtx;
    }
    let mut iCpuCores = 1i32;
    pCtx.bHaveGotMemory = false;
    pCtx.uiCpuFlag = 0;
    pCtx.bAuReadyFlag = false;
    pCtx.uiCpuFlag = WelsCPUFeatureDetect(&mut iCpuCores);
    pCtx.iImgWidthInPixel = 0;
    pCtx.iImgHeightInPixel = 0;
    pCtx.iLastImgWidthInPixel = 0;
    pCtx.iLastImgHeightInPixel = 0;
    pCtx.bFreezeOutput = true;
    pCtx.iFrameNum = -1;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.iPrevFrameNum = -1;
    }
    pCtx.iErrorCode = ERR_NONE;
    pCtx.inline_partial = None;
    pCtx.last_output_pic = None;
    WelsResetRefPic(pCtx);
    pCtx.pPicBuff = None;
    pCtx.reorder_queue.reset();
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.pPreviousDecodedPictureInDpb = None;
    }
    {
        let stat = &mut pCtx.pDecoderStatistics;
        stat.iAvgLumaQp = -1;
        stat.iStatisticsLogInterval = 1000;
    }
    pCtx.inline_worker.use_scaling_list = false;
    pCtx.iFeedbackNalRefIdc = -1;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.iPrevPicOrderCntMsb = 0;
        info.iPrevPicOrderCntLsb = 0;
        info.iPrevFrameNumOffset = 0;
        info.iPrevPocFrameNum = 0;
        info.iCurPicOrderCntMsb = 0;
        info.iCurTopFieldOrderCnt = 0;
        info.iCurBottomFieldOrderCnt = 0;
        info.iCurFrameNumOffset = 0;
        info.iCurFramePoc = 0;
        info.iCurPicFrameNum = 0;
        info.iCurPicRawPocLsb = 0;
        info.uiCurPicNalRefIdc = 0;
        info.bCurPicIsIdr = false;
        info.bPrevRefHasMmco5 = false;
        info.bPrevPicHasMmco5 = false;
    }
}

/// Fills the SPS/PPS context's default field values. `WelsDecoderSpsPpsDefaults` in
/// `decoder.cpp`.
pub fn WelsDecoderSpsPpsDefaults(
    sSpsPpsCtx: &mut crate::decoder::decoder_context::SWelsDecoderSpsPpsCTX,
) {
    sSpsPpsCtx.bSpsExistAheadFlag = false;
    sSpsPpsCtx.bSubspsExistAheadFlag = false;
    sSpsPpsCtx.bPpsExistAheadFlag = false;
    sSpsPpsCtx.bAvcBasedFlag = true;
    sSpsPpsCtx.bump_generation();
}

/// Fills last-decoded-picture info defaults. `WelsDecoderLastDecPicInfoDefaults` in
/// `decoder.cpp`.
pub fn WelsDecoderLastDecPicInfoDefaults(
    sLastDecPicInfo: &mut crate::decoder::decoder_context::SWelsLastDecPicInfo,
) {
    sLastDecPicInfo.iPrevPicOrderCntMsb = 0;
    sLastDecPicInfo.iPrevPicOrderCntLsb = 0;
    sLastDecPicInfo.iPrevFrameNumOffset = 0;
    sLastDecPicInfo.iPrevPocFrameNum = 0;
    sLastDecPicInfo.iCurPicOrderCntMsb = 0;
    sLastDecPicInfo.iCurTopFieldOrderCnt = 0;
    sLastDecPicInfo.iCurBottomFieldOrderCnt = 0;
    sLastDecPicInfo.iCurFrameNumOffset = 0;
    sLastDecPicInfo.iCurFramePoc = 0;
    sLastDecPicInfo.iCurPicFrameNum = 0;
    sLastDecPicInfo.iCurPicRawPocLsb = 0;
    sLastDecPicInfo.uiCurPicNalRefIdc = 0;
    sLastDecPicInfo.bCurPicIsIdr = false;
    sLastDecPicInfo.bPrevRefHasMmco5 = false;
    sLastDecPicInfo.bPrevPicHasMmco5 = false;
    sLastDecPicInfo.pPreviousDecodedPictureInDpb = None;
    sLastDecPicInfo.iPrevFrameNum = -1;
    sLastDecPicInfo.bLastHasMmco5 = false;
}

/// `CWelsDecoder::OutputStatisticsLog` — `welsDecoderExt.cpp`.
///
/// One line every `iStatisticsLogInterval` decoded frames (1000 by default). The
/// interval is a modulus over `uiDecodedFrameCount`, so that counter must advance on
/// both of `DecodeFrame2`'s tails: a counter that never moves prints nothing and
/// divides by zero in `DECODER_OPTION_GET_STATISTICS`'s two speed fields.
pub fn OutputStatisticsLog(pCtx: &mut SWelsDecoderContext) {
    let s = pCtx.pDecoderStatistics;
    if s.uiDecodedFrameCount == 0
        || s.iStatisticsLogInterval == 0
        || s.uiDecodedFrameCount % s.iStatisticsLogInterval != 0
    {
        return;
    }
    WelsLog(
        pCtx.sLogCtx,
        WELS_LOG_INFO,
        &format!(
            "DecoderStatistics: uiWidth={}, uiHeight={}, fAverageFrameSpeedInMs={:.1}, \
             fActualAverageFrameSpeedInMs={:.1}, uiDecodedFrameCount={}, \
             uiResolutionChangeTimes={}, uiIDRCorrectNum={}, uiAvgEcRatio={}, \
             uiAvgEcPropRatio={}, uiEcIDRNum={}, uiEcFrameNum={}, uiIDRLostNum={}, \
             uiFreezingIDRNum={}, uiFreezingNonIDRNum={}, iAvgLumaQp={}, \
             iSpsReportErrorNum={}, iSubSpsReportErrorNum={}, iPpsReportErrorNum={}, \
             iSpsNoExistNalNum={}, iSubSpsNoExistNalNum={}, iPpsNoExistNalNum={}, \
             uiProfile={}, uiLevel={}, iCurrentActiveSpsId={}, iCurrentActivePpsId={},",
            s.uiWidth,
            s.uiHeight,
            s.fAverageFrameSpeedInMs,
            s.fActualAverageFrameSpeedInMs,
            s.uiDecodedFrameCount,
            s.uiResolutionChangeTimes,
            s.uiIDRCorrectNum,
            s.uiAvgEcRatio,
            s.uiAvgEcPropRatio,
            s.uiEcIDRNum,
            s.uiEcFrameNum,
            s.uiIDRLostNum,
            s.uiFreezingIDRNum,
            s.uiFreezingNonIDRNum,
            s.iAvgLumaQp,
            s.iSpsReportErrorNum,
            s.iSubSpsReportErrorNum,
            s.iPpsReportErrorNum,
            s.iSpsNoExistNalNum,
            s.iSubSpsNoExistNalNum,
            s.iPpsNoExistNalNum,
            s.uiProfile,
            s.uiLevel,
            s.iCurrentActiveSpsId,
            s.iCurrentActivePpsId,
        ),
    );
}

pub fn DecoderConfigParam(pCtx: &mut SWelsDecoderContext, kpParam: &SDecodingParam) {
    pCtx.pParam = *kpParam;
    // Parse-only decoding disables concealment.
    if pCtx.pParam.bParseOnly {
        pCtx.pParam.eEcActiveIdc = ERROR_CON_DISABLE;
    }
    InitErrorCon(pCtx);
    pCtx.eVideoType = pCtx.pParam.sVideoProperty.eVideoBsType;
    WelsLog(
        pCtx.sLogCtx,
        WELS_LOG_INFO,
        &format!("eVideoType: {}", pCtx.eVideoType as i32),
    );
}

pub fn WelsOpenDecoder(pCtx: &mut SWelsDecoderContext) -> i32 {
    let mut cpu_cores = 0i32;
    pCtx.uiCpuFlag = WelsCPUFeatureDetect(&mut cpu_cores);
    init_worker_funcs(&mut pCtx.inline_worker, pCtx.uiCpuFlag);
    InitVlcTable(&mut pCtx.inline_worker.vlc_table);
    pCtx.bParamSetsLostFlag = true;
    pCtx.bNewSeqBegin = true;
    pCtx.bPrintFrameErrorTraceFlag = true;
    pCtx.iIgnoredErrorInfoPacketCount = 0;
    pCtx.bFrameFinish = true;
    pCtx.iSeqNum = 0;
    ERR_NONE
}

/// Frees dynamically-grown decoder memory (DQ layers, reference pictures,
/// picture buffer, CABAC engine). `WelsFreeDynamicMemory` in `decoder.cpp`.
pub fn WelsFreeDynamicMemory(pCtx: &mut SWelsDecoderContext) {
    UninitialDqLayersContext(pCtx);
    WelsResetRefPic(pCtx);

    pCtx.inline_partial = None;
    pCtx.pPicBuff = None;
    pCtx.reorder_queue.discard_all();
    pCtx.last_output_pic = None;

    pCtx.iImgWidthInPixel = 0;
    pCtx.iImgHeightInPixel = 0;
    pCtx.iLastImgWidthInPixel = 0;
    pCtx.iLastImgHeightInPixel = 0;
    pCtx.bFreezeOutput = true;
    pCtx.bHaveGotMemory = false;
}

/// Cleans up the decoding context and frees active decoder resources.
pub fn WelsEndDecoder(pCtx: &mut SWelsDecoderContext) {
    {
        WelsFreeDynamicMemory(pCtx);
        WelsFreeStaticMemory(pCtx);
        pCtx.bParamSetsLostFlag = false;
        pCtx.bNewSeqBegin = false;
        pCtx.bPrintFrameErrorTraceFlag = false;
        pCtx.iIgnoredErrorInfoPacketCount = 0;
        pCtx.bFrameFinish = false;
    }
}

pub fn WelsInitStaticMemory(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        WelsOpenDecoder(pCtx);
        pCtx.access_unit = Some(SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU));
        if { InitBsBuffer(pCtx) } != 0 {
            pCtx.iErrorCode |= dsOutOfMemory;
            return ERR_INFO_OUT_OF_MEMORY;
        }
        pCtx.uiTargetDqId = 255;
        pCtx.bEndOfStreamFlag = false;
        ERR_NONE
    }
}

pub fn WelsFreeStaticMemory(pCtx: &mut SWelsDecoderContext) {
    pCtx.access_unit = None;

    pCtx.sRawData.reset();

    if pCtx.pParam.bParseOnly {
        pCtx.sSavedData.reset();
    }
    pCtx.pParserBsInfo = None;
}

pub fn UpdateDecoderStatisticsForActiveParaset(
    pDecoderStatistics: Option<&mut SDecoderStatistics>,
    pSps: Option<&SSps>,
    pPps: Option<&SPps>,
) {
    let (Some(pDecoderStatistics), Some(pSps), Some(pPps)) = (pDecoderStatistics, pSps, pPps)
    else {
        return;
    };
    pDecoderStatistics.iCurrentActiveSpsId = pSps.iSpsId;
    pDecoderStatistics.iCurrentActivePpsId = pPps.iPpsId;
    pDecoderStatistics.uiProfile = pSps.uiProfileIdc as u32;
    pDecoderStatistics.uiLevel = pSps.uiLevelIdc as u32;
}

/// The header is parsed into a scratch and written back to the NAL once, at the
/// single exit. Nothing between the two copies reads that node: the sub-parsers take
/// the scratch, and `ParseDecRefPicMarking`'s second POC write targets a different
/// NAL, the decode loop's, through `slice_hdr_nal`.
pub fn ParseSliceHeaderSyntaxs(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    kbExtensionFlag: bool,
) -> i32 {
    let last = match pCtx.access_unit.as_deref() {
        None => return ERR_INFO_INVALID_PTR,
        Some(au) if au.uiAvailUnitsNum == 0 => return ERR_INFO_OUT_OF_MEMORY,
        Some(au) => (au.uiAvailUnitsNum - 1) as usize,
    };
    let (mut ext, mut hdr) = match cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(last)) {
        Some(nal) => {
            nal.sNalData.sVclNal.bSliceHeaderExtFlag = kbExtensionFlag;
            (nal.sNalData.sVclNal.sSliceHeaderExt, nal.sNalHeaderExt)
        }
        None => return ERR_INFO_INVALID_PTR,
    };
    let iRet = parse_slice_header_into(pCtx, kiRbspStart, pBs, kbExtensionFlag, &mut ext, &mut hdr);
    // Unconditional on `iRet`: `WelsParseOneNal`'s error arms read the node
    // afterwards and expect the fields written before the failure.
    if let Some(nal) = cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(last)) {
        nal.sNalData.sVclNal.sSliceHeaderExt = ext;
        nal.sNalHeaderExt = hdr;
    }
    iRet
}

fn parse_slice_header_into(
    pCtx: &mut SWelsDecoderContext,
    kiRbspStart: usize,
    pBs: &mut BsCursor,
    kbExtensionFlag: bool,
    pSliceHeadExt: &mut SSliceHeaderExt,
    pNalHeaderExt: &mut SNalUnitHeaderExt,
) -> i32 {
    {
        // The window is re-derived per read, not bound.
        macro_rules! win {
            () => {
                pCtx.sRawData.window_from(kiRbspStart)
            };
        }

        let eNalType = pNalHeaderExt.sNalUnitHeader.eNalUnitType;

        let mut uiCode: u32 = 0;
        let mut iCode: i32 = 0;

        if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        if uiCode > 36863 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_FIRST_MB_IN_SLICE);
        }
        pSliceHeadExt.sSliceHeader.iFirstMbInSlice = uiCode as i32;

        if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        let mut uiSliceType = uiCode;
        if uiSliceType > 9 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }
        if uiSliceType > 4 {
            uiSliceType -= 5;
        }
        if eNalType == NAL_UNIT_CODED_SLICE_IDR && uiSliceType != 2 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }
        if kbExtensionFlag && uiSliceType > 2 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }

        pSliceHeadExt.sSliceHeader.eSliceType = match uiSliceType {
            0 => P_SLICE,
            1 => B_SLICE,
            2 => I_SLICE,
            3 => SP_SLICE,
            _ => SI_SLICE,
        };

        if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        if uiCode >= MAX_PPS_COUNT as u32 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_PPS_ID_OVERFLOW);
        }
        let iPpsId = uiCode as i32;

        if !pCtx.sSpsPpsCtx.bPpsAvailFlags[iPpsId as usize] {
            {
                let stat = &mut pCtx.pDecoderStatistics;
                stat.iPpsReportErrorNum += 1;
            }
            pCtx.iErrorCode |= dsNoParamSets;
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_PPS_ID);
        }

        let pps_idx = iPpsId as usize;
        let Some(pps_arc) = pCtx.sSpsPpsCtx.sPpsBuffer[pps_idx].clone() else {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_PPS_ID);
        };
        macro_rules! pps {
            () => {
                *pps_arc
            };
        }

        let sps_ref = Some(SpsRef {
            id: pps!().iSpsId,
            subset: kbExtensionFlag,
        });
        macro_rules! sps {
            () => {
                match sps_of(&pCtx.sSpsPpsCtx, sps_ref) {
                    Some(sps) => sps,
                    None => {
                        return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SPS_ID)
                    }
                }
            };
        }

        if sps!().iNumRefFrames == 0
            && pSliceHeadExt.sSliceHeader.eSliceType != I_SLICE
            && pSliceHeadExt.sSliceHeader.eSliceType != SI_SLICE
        {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SLICE_TYPE);
        }

        pSliceHeadExt.sSliceHeader.iPpsId = iPpsId;
        pSliceHeadExt.sSliceHeader.iSpsId = pps!().iSpsId;
        pSliceHeadExt.sSliceHeader.pps_id = Some(iPpsId);
        pSliceHeadExt.sSliceHeader.sps_ref = Some(SpsRef {
            id: pps!().iSpsId,
            subset: kbExtensionFlag,
        });
        if kbExtensionFlag {
            pSliceHeadExt.subset_sps_id = Some(pps!().iSpsId);
        }

        let bIdrFlag = (!kbExtensionFlag && eNalType == NAL_UNIT_CODED_SLICE_IDR)
            || (kbExtensionFlag && pNalHeaderExt.bIdrFlag);
        pSliceHeadExt.sSliceHeader.bIdrFlag = bIdrFlag;

        if sps!().uiLog2MaxFrameNum == 0 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_NO_PARAM_SETS);
        }
        if (pSliceHeadExt.sSliceHeader.iFirstMbInSlice as u32) > sps!().uiTotalMbCount - 1 {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_FIRST_MB_IN_SLICE);
        }
        if BsGetBits(win!(), pBs, sps!().uiLog2MaxFrameNum, &mut uiCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        pSliceHeadExt.sSliceHeader.iFrameNum = uiCode as i32;
        if !sps!().bFrameMbsOnlyFlag {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_MBAFF);
        }
        pSliceHeadExt.sSliceHeader.iMbWidth = sps!().iMbWidth as i32;
        pSliceHeadExt.sSliceHeader.iMbHeight = sps!().iMbHeight as i32;

        if bIdrFlag {
            if pSliceHeadExt.sSliceHeader.iFrameNum != 0 {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_FRAME_NUM);
            }
            if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            if uiCode > SLICE_HEADER_IDR_PIC_ID_MAX {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_IDR_PIC_ID);
            }
            pSliceHeadExt.sSliceHeader.uiIdrPicId = uiCode as u16;
            pCtx.uiCurIdrPicId = uiCode as u16;
        }

        pSliceHeadExt.sSliceHeader.iPicOrderCntLsb = 0;
        pSliceHeadExt.sSliceHeader.iPicOrderCnt = 0;
        pSliceHeadExt.sSliceHeader.iDeltaPicOrderCntBottom = 0;
        pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[0] = 0;
        pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[1] = 0;
        if sps!().uiPocType == 0 {
            if BsGetBits(win!(), pBs, sps!().iLog2MaxPocLsb as u32, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            // Store the raw `pic_order_cnt_lsb` syntax element for 7.4.1.2.4 AU
            // boundary detection; full 8.2.1 POC derivation runs once per picture in
            // `DerivePictureOrderCount`.
            pSliceHeadExt.sSliceHeader.iPicOrderCntLsb = uiCode as i32;
            if pps!().bPicOrderPresentFlag && !pSliceHeadExt.sSliceHeader.bFieldPicFlag {
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iDeltaPicOrderCntBottom = iCode;
            }
        } else if sps!().uiPocType == 1 && !sps!().bDeltaPicOrderAlwaysZeroFlag {
            if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[0] = iCode;
            if pps!().bPicOrderPresentFlag && !pSliceHeadExt.sSliceHeader.bFieldPicFlag {
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.sSliceHeader.iDeltaPicOrderCnt[1] = iCode;
            }
        }

        pSliceHeadExt.sSliceHeader.iRedundantPicCnt = 0;
        if pps!().bRedundantPicCntPresentFlag {
            if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            if uiCode > SLICE_HEADER_REDUNDANT_PIC_CNT_MAX {
                return GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_REDUNDANT_PIC_CNT,
                );
            }
            pSliceHeadExt.sSliceHeader.iRedundantPicCnt = uiCode as i32;
            if pSliceHeadExt.sSliceHeader.iRedundantPicCnt > 0 {
                return GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_REDUNDANT_PIC_CNT,
                );
            }
        }

        if pSliceHeadExt.sSliceHeader.eSliceType == B_SLICE {
            if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.iDirectSpatialMvPredFlag = uiCode as i32;
        }

        pSliceHeadExt.sSliceHeader.uiRefCount[0] = pps!().uiNumRefIdxL0Active as i32;
        pSliceHeadExt.sSliceHeader.uiRefCount[1] = pps!().uiNumRefIdxL1Active as i32;

        let mut bReadNumRefFlag = pSliceHeadExt.sSliceHeader.eSliceType == P_SLICE
            || pSliceHeadExt.sSliceHeader.eSliceType == B_SLICE;
        if kbExtensionFlag {
            bReadNumRefFlag &= pNalHeaderExt.uiQualityId == BASE_QUALITY_ID;
        }
        if bReadNumRefFlag {
            if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.bNumRefIdxActiveOverrideFlag = uiCode != 0;
            if pSliceHeadExt.sSliceHeader.bNumRefIdxActiveOverrideFlag {
                if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode > MAX_NUM_REF_IDX_L0_ACTIVE_MINUS1 {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_INVALID_NUM_REF_IDX_L0_ACTIVE_MINUS1,
                    );
                }
                pSliceHeadExt.sSliceHeader.uiRefCount[0] = (1 + uiCode) as i32;
                if pSliceHeadExt.sSliceHeader.eSliceType == B_SLICE {
                    if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    if uiCode > MAX_NUM_REF_IDX_L1_ACTIVE_MINUS1 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_NUM_REF_IDX_L1_ACTIVE_MINUS1,
                        );
                    }
                    pSliceHeadExt.sSliceHeader.uiRefCount[1] = (1 + uiCode) as i32;
                }
            }
        }
        if (pSliceHeadExt.sSliceHeader.uiRefCount[0] as usize) > MAX_REF_PIC_COUNT
            || (pSliceHeadExt.sSliceHeader.uiRefCount[1] as usize) > MAX_REF_PIC_COUNT
        {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_REF_COUNT_OVERFLOW);
        }

        if pNalHeaderExt.uiQualityId == BASE_QUALITY_ID {
            let iRet =
                ParseRefPicListReordering(pCtx, kiRbspStart, pBs, &mut pSliceHeadExt.sSliceHeader);
            if iRet != ERR_NONE {
                return iRet;
            }

            // pred_weight_table(): present for weighted P slices and for B slices
            // when weighted_bipred_idc == 1. Skipping it desynchronises the rest of
            // the slice header.
            if (pps!().bWeightedPredFlag && uiSliceType == P_SLICE as u32)
                || (pps!().uiWeightedBipredIdc == 1 && uiSliceType == B_SLICE as u32)
            {
                let iRet =
                    ParsePredWeightedTable(pCtx, kiRbspStart, pBs, &mut pSliceHeadExt.sSliceHeader);
                if iRet != ERR_NONE {
                    return iRet;
                }
            }

            if kbExtensionFlag {
                pSliceHeadExt.bBasePredWeightTableFlag =
                    !(pNalHeaderExt.bNoInterLayerPredFlag || pNalHeaderExt.uiQualityId > 0);
            }

            if pNalHeaderExt.sNalUnitHeader.uiNalRefIdc != 0 {
                let iRet = ParseDecRefPicMarking(
                    pCtx,
                    kiRbspStart,
                    pBs,
                    &mut pSliceHeadExt.sSliceHeader,
                    sps_ref,
                    bIdrFlag,
                );
                if iRet != ERR_NONE {
                    return iRet;
                }
                if kbExtensionFlag {
                    let subset_idx = pps!().iSpsId as usize;
                    if pCtx.sSpsPpsCtx.sSubsetSpsBuffer[subset_idx]
                        .as_deref()
                        .is_some_and(|sub| !sub.sSpsSvcExt.bSliceHeaderRestrictionFlag)
                    {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        pSliceHeadExt.bStoreRefBasePicFlag = uiCode != 0;
                        if (pNalHeaderExt.bUseRefBasePicFlag || pSliceHeadExt.bStoreRefBasePicFlag)
                            && !bIdrFlag
                        {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_UNSUPPORTED_ILP,
                            );
                        }
                    }
                }
            }
        }

        if pps!().bEntropyCodingModeFlag {
            if pSliceHeadExt.sSliceHeader.eSliceType != I_SLICE
                && pSliceHeadExt.sSliceHeader.eSliceType != SI_SLICE
            {
                if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if uiCode > SLICE_HEADER_CABAC_INIT_IDC_MAX {
                    return ERR_INFO_INVALID_CABAC_INIT_IDC;
                }
                pSliceHeadExt.sSliceHeader.iCabacInitIdc = uiCode as i32;
            } else {
                pSliceHeadExt.sSliceHeader.iCabacInitIdc = 0;
            }
        }

        if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
            return ERR_INFO_INVALID_ACCESS;
        }
        pSliceHeadExt.sSliceHeader.iSliceQpDelta = iCode;
        let Some(slice_qp) = pps!().iPicInitQp.checked_add(iCode) else {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_QP);
        };
        if !(0..=51).contains(&slice_qp) {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_QP);
        }
        pSliceHeadExt.sSliceHeader.iSliceQp = slice_qp;

        pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc = 0;
        pSliceHeadExt.sSliceHeader.iSliceAlphaC0Offset = 0;
        pSliceHeadExt.sSliceHeader.iSliceBetaOffset = 0;
        if pps!().bDeblockingFilterControlPresentFlag {
            if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                return ERR_INFO_INVALID_ACCESS;
            }
            pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc = uiCode;
            if pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc > 6 {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_DBLOCKING_IDC);
            }
            if pSliceHeadExt.sSliceHeader.uiDisableDeblockingFilterIdc != 1 {
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if iCode < SLICE_HEADER_ALPHAC0_BETA_OFFSET_MIN / 2
                    || iCode > SLICE_HEADER_ALPHAC0_BETA_OFFSET_MAX / 2
                {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2,
                    );
                }
                pSliceHeadExt.sSliceHeader.iSliceAlphaC0Offset = iCode * 2;
                if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                if iCode < SLICE_HEADER_ALPHAC0_BETA_OFFSET_MIN / 2
                    || iCode > SLICE_HEADER_ALPHAC0_BETA_OFFSET_MAX / 2
                {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2,
                    );
                }
                pSliceHeadExt.sSliceHeader.iSliceBetaOffset = iCode * 2;
            }
        }

        if !kbExtensionFlag {
            FillDefaultSliceHeaderExt(pSliceHeadExt, pNalHeaderExt);
        } else {
            // Extra syntax elements from G.7.3.3.4. These bits are part of the slice
            // header, so skipping them desynchronises the slice-data parse.
            pSliceHeadExt.subset_sps_id = Some(pps!().iSpsId);
            // The `None` arm is unreachable: the id is the PPS's own `iSpsId`, which
            // `ParsePps` bounds to `< MAX_SPS_COUNT` before the PPS is ever stored.
            let Some(pSubsetSps) = subset_sps_of(&pCtx.sSpsPpsCtx, pSliceHeadExt.subset_sps_id)
            else {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_SPS_ID);
            };

            if !pNalHeaderExt.bNoInterLayerPredFlag && BASE_QUALITY_ID == pNalHeaderExt.uiQualityId
            {
                if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.uiRefLayerDqId = uiCode as u8; //ref_layer_dq_id
                if pSubsetSps
                    .sSpsSvcExt
                    .bInterLayerDeblockingFilterCtrlPresentFlag
                {
                    if BsGetUe(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    //disable_inter_layer_deblocking_filter_idc
                    pSliceHeadExt.uiDisableInterLayerDeblockingFilterIdc = uiCode;
                    if pSliceHeadExt.uiDisableInterLayerDeblockingFilterIdc > 6 {
                        return GENERATE_ERROR_NO(
                            ERR_LEVEL_SLICE_HEADER,
                            ERR_INFO_INVALID_DBLOCKING_IDC,
                        );
                    }
                    if pSliceHeadExt.uiDisableInterLayerDeblockingFilterIdc != 1 {
                        if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //inter_layer_slice_alpha_c0_offset_div2
                        if iCode < SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MIN / 2
                            || iCode > SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MAX / 2
                        {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2,
                            );
                        }
                        pSliceHeadExt.iInterLayerSliceAlphaC0Offset = iCode * 2;
                        if BsGetSe(win!(), pBs, &mut iCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //inter_layer_slice_beta_offset_div2
                        if iCode < SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MIN / 2
                            || iCode > SLICE_HEADER_INTER_LAYER_ALPHAC0_BETA_OFFSET_MAX / 2
                        {
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2,
                            );
                        }
                        pSliceHeadExt.iInterLayerSliceBetaOffset = iCode * 2;
                    }
                }

                pSliceHeadExt.uiRefLayerChromaPhaseXPlus1Flag =
                    pSubsetSps.sSpsSvcExt.uiSeqRefLayerChromaPhaseXPlus1Flag;
                pSliceHeadExt.uiRefLayerChromaPhaseYPlus1 =
                    pSubsetSps.sSpsSvcExt.uiSeqRefLayerChromaPhaseYPlus1;

                if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.bConstrainedIntraResamplingFlag = uiCode != 0;

                {
                    let scaled = &pSubsetSps.sSpsSvcExt.sSeqScaledRefLayer;
                    let iLeftOffset = scaled.iLeftOffset;
                    let iTopOffset = scaled.iTopOffset * (2 - sps!().bFrameMbsOnlyFlag as i32);
                    let iRightOffset = scaled.iRightOffset;
                    let iBottomOffset =
                        scaled.iBottomOffset * (2 - sps!().bFrameMbsOnlyFlag as i32);
                    pSliceHeadExt.iScaledRefLayerPicWidthInSampleLuma =
                        (pSliceHeadExt.sSliceHeader.iMbWidth << 4) - (iLeftOffset + iRightOffset);
                    pSliceHeadExt.iScaledRefLayerPicHeightInSampleLuma =
                        (pSliceHeadExt.sSliceHeader.iMbHeight << 4)
                            - (iTopOffset + iBottomOffset)
                                / (1 + pSliceHeadExt.sSliceHeader.bFieldPicFlag as i32);
                }
            } else if pNalHeaderExt.uiQualityId > BASE_QUALITY_ID {
                // MGS not supported.
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_MGS);
            } else {
                pSliceHeadExt.uiRefLayerDqId = u8::MAX;
            }

            pSliceHeadExt.bSliceSkipFlag = false;
            pSliceHeadExt.bAdaptiveBaseModeFlag = false;
            pSliceHeadExt.bDefaultBaseModeFlag = false;
            pSliceHeadExt.bAdaptiveMotionPredFlag = false;
            pSliceHeadExt.bDefaultMotionPredFlag = false;
            pSliceHeadExt.bAdaptiveResidualPredFlag = false;
            pSliceHeadExt.bDefaultResidualPredFlag = false;
            pSliceHeadExt.bTCoeffLevelPredFlag = if pNalHeaderExt.bNoInterLayerPredFlag {
                false
            } else {
                pSubsetSps.sSpsSvcExt.bSeqTCoeffLevelPredFlag
            };

            if !pNalHeaderExt.bNoInterLayerPredFlag {
                if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.bSliceSkipFlag = uiCode != 0; //slice_skip_flag
                if pSliceHeadExt.bSliceSkipFlag {
                    return GENERATE_ERROR_NO(
                        ERR_LEVEL_SLICE_HEADER,
                        ERR_INFO_UNSUPPORTED_SLICESKIP,
                    );
                } else {
                    if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    pSliceHeadExt.bAdaptiveBaseModeFlag = uiCode != 0; //adaptive_base_mode_flag
                    if !pSliceHeadExt.bAdaptiveBaseModeFlag {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        pSliceHeadExt.bDefaultBaseModeFlag = uiCode != 0; //default_base_mode_flag
                    }
                    if !pSliceHeadExt.bDefaultBaseModeFlag {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //adaptive_motion_prediction_flag
                        pSliceHeadExt.bAdaptiveMotionPredFlag = uiCode != 0;
                        if !pSliceHeadExt.bAdaptiveMotionPredFlag {
                            if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                                return ERR_INFO_INVALID_ACCESS;
                            }
                            //default_motion_prediction_flag
                            pSliceHeadExt.bDefaultMotionPredFlag = uiCode != 0;
                        }
                    }

                    if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    //adaptive_residual_prediction_flag
                    pSliceHeadExt.bAdaptiveResidualPredFlag = uiCode != 0;
                    if !pSliceHeadExt.bAdaptiveResidualPredFlag {
                        if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                            return ERR_INFO_INVALID_ACCESS;
                        }
                        //default_residual_prediction_flag
                        pSliceHeadExt.bDefaultResidualPredFlag = uiCode != 0;
                    }
                }
                if pSubsetSps.sSpsSvcExt.bAdaptiveTCoeffLevelPredFlag {
                    if BsGetOneBit(win!(), pBs, &mut uiCode) != ERR_NONE {
                        return ERR_INFO_INVALID_ACCESS;
                    }
                    //tcoeff_level_prediction_flag
                    pSliceHeadExt.bTCoeffLevelPredFlag = uiCode != 0;
                }
            }

            if !pSubsetSps.sSpsSvcExt.bSliceHeaderRestrictionFlag {
                if BsGetBits(win!(), pBs, 4, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.uiScanIdxStart = uiCode as u8; //scan_idx_start
                if BsGetBits(win!(), pBs, 4, &mut uiCode) != ERR_NONE {
                    return ERR_INFO_INVALID_ACCESS;
                }
                pSliceHeadExt.uiScanIdxEnd = uiCode as u8; //scan_idx_end
                if pSliceHeadExt.uiScanIdxStart != 0 || pSliceHeadExt.uiScanIdxEnd != 15 {
                    return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_MGS);
                }
            } else {
                pSliceHeadExt.uiScanIdxStart = 0;
                pSliceHeadExt.uiScanIdxEnd = 15;
            }
        }

        ERR_NONE
    }
}

pub fn UpdateAccessUnit(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return ERR_INFO_INVALID_PTR;
        };
        let iIdx = pCurAu.uiEndPos as usize;
        let dq_id = if iIdx < pCurAu.count() as usize {
            pCurAu.node(iIdx).map(|n| n.sNalHeaderExt.uiLayerDqId)
        } else {
            None
        };
        pCurAu.uiActualUnitsNum = pCurAu.uiEndPos + 1;
        pCurAu.bCompletedAuFlag = true;
        if let Some(dq_id) = dq_id {
            pCtx.uiTargetDqId = dq_id;
        }

        // Mosaic avoidance: an access unit that arrives while the decoder is still
        // waiting for a key frame, and that contains no IDR, means the references this
        // AU predicts from are gone — `dsRefLost`. `bParamSetsLostFlag` stays true from
        // `WelsOpenDecoder` on every non-parse-only path; the only clear is inside
        // `DecodeFrameConstruction`'s `bParseOnly` arm.
        let waiting_for_key = pCtx.bParamSetsLostFlag || pCtx.bNewSeqBegin;
        if waiting_for_key {
            let mut uiActualIdx = 0u32;
            while uiActualIdx < pCurAu.uiActualUnitsNum {
                let Some(nal) = pCurAu.node(uiActualIdx as usize) else {
                    break;
                };
                let hdr = &nal.sNalHeaderExt;
                if hdr.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR || hdr.bIdrFlag {
                    break;
                }
                uiActualIdx += 1;
            }
            if uiActualIdx == pCurAu.uiActualUnitsNum {
                // No IDR in this access unit.
                {
                    let stat = &mut pCtx.pDecoderStatistics;
                    stat.uiIDRLostNum += 1;
                }
                if !pCtx.bParamSetsLostFlag {
                    WelsLog(
                        pCtx.sLogCtx,
                        WELS_LOG_WARNING,
                        "UpdateAccessUnit():::::Key frame lost.....CAN NOT find IDR from current AU.",
                    );
                }
                pCtx.iErrorCode |= dsRefLost;
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                    pCtx.iErrorCode |= dsNoParamSets;
                    return dsNoParamSets;
                }
            }
        }

        ERR_NONE
    }
}

pub fn InitialDqLayersContext(
    pCtx: &mut SWelsDecoderContext,
    kiMaxWidth: i32,
    kiMaxHeight: i32,
) -> i32 {
    if kiMaxWidth <= 0 || kiMaxHeight <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }

    if pCtx.bInitialDqLayersMem
        && kiMaxWidth <= pCtx.iPicWidthReq
        && kiMaxHeight <= pCtx.iPicHeightReq
    {
        return ERR_NONE;
    }

    UninitialDqLayersContext(pCtx);

    // The allocation's dimensions, from the negotiated maximum. The layer's
    // `iMbWidth`/`iMbHeight` are the current slice's and can be smaller.
    let dims = MbDims::new(
        ((kiMaxWidth + 15) >> 4) as usize,
        ((kiMaxHeight + 15) >> 4) as usize,
    );

    pCtx.inline_worker.ensure_dims(dims);

    pCtx.bInitialDqLayersMem = true;
    pCtx.iPicWidthReq = kiMaxWidth;
    pCtx.iPicHeightReq = kiMaxHeight;
    ERR_NONE
}

pub fn UninitialDqLayersContext(pCtx: &mut SWelsDecoderContext) {
    *pCtx.inline_worker.dq = DqLayerState::for_grid(MbDims::none());
    pCtx.iPicWidthReq = 0;
    pCtx.iPicHeightReq = 0;
    pCtx.bInitialDqLayersMem = false;
}

/// Swaps two access-unit nodes, carrying [`SWelsDecoderContext::slice_hdr_nal`]
/// with them: it holds a node *index*, which the swap moves even though the boxed
/// nodes stay put.
#[inline]
fn swap_au_nodes(pAu: &mut SAccessUnit, slice_hdr_nal: &mut Option<usize>, a: usize, b: usize) {
    pAu.nal_units.swap(a, b);
    match *slice_hdr_nal {
        Some(i) if i == a => *slice_hdr_nal = Some(b),
        Some(i) if i == b => *slice_hdr_nal = Some(a),
        _ => {}
    }
}

pub fn ResetCurrentAccessUnit(pCtx: &mut SWelsDecoderContext) {
    pCtx.bAuReadyFlag = false;
    let SWelsDecoderContext {
        access_unit,
        slice_hdr_nal,
        ..
    } = pCtx;
    let Some(pCurAu) = cur_au(access_unit) else {
        return;
    };
    pCurAu.uiStartPos = 0;
    pCurAu.uiEndPos = 0;
    pCurAu.bCompletedAuFlag = false;
    if pCurAu.uiActualUnitsNum > 0 {
        let kuiActualNum = pCurAu.uiActualUnitsNum;
        let kuiAvailNum = pCurAu.uiAvailUnitsNum;
        // Guard: counter mismatch after timeout-early-return can cause unsigned underflow.
        if kuiActualNum > kuiAvailNum {
            pCurAu.uiActualUnitsNum = 0;
            pCurAu.uiAvailUnitsNum = 0;
            return;
        }
        let kuiLeftNum = kuiAvailNum - kuiActualNum;
        // Guard: swap must stay within allocated list capacity.
        let kuiSwapLimit = if (kuiAvailNum as usize) <= pCurAu.nal_units.len() {
            kuiLeftNum
        } else {
            0
        };
        let cap = pCurAu.nal_units.len();
        for iIdx in 0..kuiSwapLimit as usize {
            if kuiActualNum as usize + iIdx < cap {
                swap_au_nodes(pCurAu, slice_hdr_nal, kuiActualNum as usize + iIdx, iIdx);
            }
        }
        pCurAu.uiActualUnitsNum = kuiSwapLimit;
        pCurAu.uiAvailUnitsNum = kuiSwapLimit;
    }
}

/// Takes the slice-header node index alongside the access unit, because the
/// rotation moves it (see `swap_au_nodes`).
pub fn ForceResetCurrentAccessUnit(pAu: &mut SAccessUnit, slice_hdr_nal: &mut Option<usize>) {
    let mut uiSucAuIdx = pAu.uiEndPos + 1;
    let mut uiCurAuIdx = 0;
    while uiSucAuIdx < pAu.uiAvailUnitsNum {
        swap_au_nodes(pAu, slice_hdr_nal, uiSucAuIdx as usize, uiCurAuIdx as usize);
        uiSucAuIdx += 1;
        uiCurAuIdx += 1;
    }
    if pAu.uiAvailUnitsNum > pAu.uiEndPos {
        pAu.uiAvailUnitsNum -= pAu.uiEndPos + 1;
    } else {
        pAu.uiAvailUnitsNum = 0;
    }
    pAu.uiActualUnitsNum = 0;
    pAu.uiStartPos = 0;
    pAu.uiEndPos = 0;
    pAu.bCompletedAuFlag = false;
}

pub fn CheckAvailNalUnitsListContinuity(
    pCtx: &mut SWelsDecoderContext,
    iStartIdx: i32,
    iEndIdx: i32,
) {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return;
        };
        let Some(start_nal) = pCurAu.node(iStartIdx as usize) else {
            return;
        };
        let mut uiLastNuDependencyId = start_nal.sNalHeaderExt.uiDependencyId;
        let mut uiLastNuLayerDqId = start_nal.sNalHeaderExt.uiLayerDqId;
        let mut iCurNalUnitIdx = iStartIdx + 1;

        while iCurNalUnitIdx <= iEndIdx {
            let Some(pNal) = pCurAu.node(iCurNalUnitIdx as usize) else {
                return;
            };
            let uiCurNuDependencyId = pNal.sNalHeaderExt.uiDependencyId;
            let uiCurNuQualityId = pNal.sNalHeaderExt.uiQualityId;
            let uiCurNuLayerDqId = pNal.sNalHeaderExt.uiLayerDqId;
            let uiCurNuRefLayerDqId = pNal.sNalData.sVclNal.sSliceHeaderExt.uiRefLayerDqId;

            if uiCurNuDependencyId == uiLastNuDependencyId {
                uiLastNuLayerDqId = uiCurNuLayerDqId;
                iCurNalUnitIdx += 1;
            } else {
                if uiCurNuQualityId == 0 {
                    uiLastNuDependencyId = uiCurNuDependencyId;
                    if uiCurNuRefLayerDqId == uiLastNuLayerDqId {
                        uiLastNuLayerDqId = uiCurNuLayerDqId;
                        iCurNalUnitIdx += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
        }
        iCurNalUnitIdx -= 1;
        pCurAu.uiEndPos = iCurNalUnitIdx as u32;
        let Some(cur_nal) = pCurAu.node(iCurNalUnitIdx as usize) else {
            return;
        };
        let dq_id = cur_nal.sNalHeaderExt.uiLayerDqId;
        pCtx.uiTargetDqId = dq_id;
    }
}
pub fn RefineIdxNoInterLayerPred(pCurAu: &SAccessUnit, pIdxNoInterLayerPred: &mut i32) {
    {
        let idx = *pIdxNoInterLayerPred as usize;
        let Some(pNal) = pCurAu.node(idx) else {
            return;
        };
        let iLastNalDependId = pNal.sNalHeaderExt.uiDependencyId;
        let iLastNalQualityId = pNal.sNalHeaderExt.uiQualityId;
        let uiLastNalTId = pNal.sNalHeaderExt.uiTemporalId;
        let iLastNalSh = &pNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
        let iLastNalFrameNum = iLastNalSh.iFrameNum;
        let iLastNalPocSyntax = (
            iLastNalSh.iPicOrderCntLsb,
            iLastNalSh.iDeltaPicOrderCntBottom,
            iLastNalSh.iDeltaPicOrderCnt,
        );
        let iLastNalFirstMb = iLastNalSh.iFirstMbInSlice;

        let mut bMultiSliceFind = false;
        let mut iFinalIdxNoInterLayerPred = 0;
        let mut iCurIdx = (*pIdxNoInterLayerPred) - 1;

        while iCurIdx >= 0 {
            let pCurNal = pCurAu.node(iCurIdx as usize);
            if let Some(pCurNal) = pCurNal.filter(|n| n.sNalHeaderExt.bNoInterLayerPredFlag) {
                let iCurNalDependId = pCurNal.sNalHeaderExt.uiDependencyId;
                let iCurNalQualityId = pCurNal.sNalHeaderExt.uiQualityId;
                let iCurNalTId = pCurNal.sNalHeaderExt.uiTemporalId;
                let iCurNalSh = &pCurNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                let iCurNalFrameNum = iCurNalSh.iFrameNum;
                let iCurNalPocSyntax = (
                    iCurNalSh.iPicOrderCntLsb,
                    iCurNalSh.iDeltaPicOrderCntBottom,
                    iCurNalSh.iDeltaPicOrderCnt,
                );
                let iCurNalFirstMb = iCurNalSh.iFirstMbInSlice;

                if iCurNalDependId == iLastNalDependId
                    && iCurNalQualityId == iLastNalQualityId
                    && iCurNalTId == uiLastNalTId
                    && iCurNalFrameNum == iLastNalFrameNum
                    && iCurNalPocSyntax == iLastNalPocSyntax
                    && iCurNalFirstMb != iLastNalFirstMb
                {
                    bMultiSliceFind = true;
                    iFinalIdxNoInterLayerPred = iCurIdx;
                    iCurIdx -= 1;
                    continue;
                } else {
                    break;
                }
            }
            iCurIdx -= 1;
        }

        if bMultiSliceFind && *pIdxNoInterLayerPred != iFinalIdxNoInterLayerPred {
            *pIdxNoInterLayerPred = iFinalIdxNoInterLayerPred;
        }
    }
}

pub fn CheckPocOfCurValidNalUnits(pCurAu: &SAccessUnit, pIdxNoInterLayerPred: i32) -> bool {
    {
        let iEndIdx = pCurAu.uiEndPos as i32;
        let Some(iCurAuPoc) = pCurAu.node(pIdxNoInterLayerPred as usize).map(|n| {
            let sh = &n.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            (
                sh.iPicOrderCntLsb,
                sh.iDeltaPicOrderCntBottom,
                sh.iDeltaPicOrderCnt,
            )
        }) else {
            return true;
        };

        for i in (pIdxNoInterLayerPred + 1)..iEndIdx {
            let Some(iTmpPoc) = pCurAu.node(i as usize).map(|n| {
                let sh = &n.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                (
                    sh.iPicOrderCntLsb,
                    sh.iDeltaPicOrderCntBottom,
                    sh.iDeltaPicOrderCnt,
                )
            }) else {
                continue;
            };
            if iTmpPoc != iCurAuPoc {
                return false;
            }
        }
        true
    }
}

pub fn CheckIntegrityNalUnitsList(pCtx: &mut SWelsDecoderContext) -> bool {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return false;
        };
        let kiEndPos = pCurAu.uiEndPos as i32;

        if !pCurAu.bCompletedAuFlag {
            return false;
        }

        // TODO: upstream `decoder_core.cpp` also has an `else` branch for non-IDR
        // multi-layer SVC P-frames that updates `au.uiStartPos` using
        // `iCurSeqIntervalTargetDependId`; currently only the `bNewSeqBegin` (IDR)
        // branch is implemented.
        if pCtx.bNewSeqBegin {
            pCurAu.uiStartPos = 0;
            let mut iIdxNoInterLayerPred = kiEndPos;
            while iIdxNoInterLayerPred >= 0 {
                let Some(nal) = pCurAu.node(iIdxNoInterLayerPred as usize) else {
                    return false;
                };
                if nal.sNalHeaderExt.bNoInterLayerPredFlag {
                    break;
                }
                iIdxNoInterLayerPred -= 1;
            }
            if iIdxNoInterLayerPred < 0 {
                return false;
            }
            RefineIdxNoInterLayerPred(pCurAu, &mut iIdxNoInterLayerPred);
            pCurAu.uiStartPos = iIdxNoInterLayerPred as u32;

            // `CheckAvailNalUnitsListContinuity` writes `uiEndPos` through its own
            // borrow of the access unit, so everything below re-derives it.
            CheckAvailNalUnitsListContinuity(pCtx, iIdxNoInterLayerPred, kiEndPos);

            let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
                return false;
            };
            if !CheckPocOfCurValidNalUnits(pCurAu, iIdxNoInterLayerPred) {
                return false;
            }
            let endIdx = pCurAu.uiEndPos as usize;
            let Some(pEndNal) = pCurAu.node(endIdx) else {
                return false;
            };
            pCtx.iCurSeqIntervalTargetDependId = pEndNal.sNalHeaderExt.uiDependencyId as i32;
            pCtx.iCurSeqIntervalMaxPicWidth = pEndNal
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .iMbWidth
                << 4;
            pCtx.iCurSeqIntervalMaxPicHeight = pEndNal
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .iMbHeight
                << 4;
        }
        true
    }
}

pub fn CheckOnlyOneLayerInAu(pCtx: &mut SWelsDecoderContext) {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return;
        };
        let iEndIdx = pCurAu.uiEndPos as usize;
        let mut iCurIdx = pCurAu.uiStartPos as usize;
        let Some(first_nal) = pCurAu.node(iCurIdx) else {
            return;
        };
        let uiDId = first_nal.sNalHeaderExt.uiDependencyId;
        let uiQId = first_nal.sNalHeaderExt.uiQualityId;
        let uiTId = first_nal.sNalHeaderExt.uiTemporalId;

        pCtx.bOnlyOneLayerInCurAuFlag = true;
        if iEndIdx == iCurIdx {
            return;
        }
        iCurIdx += 1;
        while iCurIdx <= iEndIdx {
            let Some(cur_nal) = pCurAu.node(iCurIdx) else {
                return;
            };
            let uiCurDId = cur_nal.sNalHeaderExt.uiDependencyId;
            let uiCurQId = cur_nal.sNalHeaderExt.uiQualityId;
            let uiCurTId = cur_nal.sNalHeaderExt.uiTemporalId;
            if uiDId != uiCurDId || uiQId != uiCurQId || uiTId != uiCurTId {
                pCtx.bOnlyOneLayerInCurAuFlag = false;
                return;
            }
            iCurIdx += 1;
        }
    }
}

pub fn WelsDecodeAccessUnitStart(pCtx: &mut SWelsDecoderContext) -> i32 {
    {
        let iRet = { UpdateAccessUnit(pCtx) };
        if iRet != ERR_NONE {
            return iRet;
        }
        if let Some(au) = cur_au(&mut pCtx.access_unit) {
            au.uiStartPos = 0;
        }
        if !pCtx.sSpsPpsCtx.bAvcBasedFlag && !{ CheckIntegrityNalUnitsList(pCtx) } {
            pCtx.iErrorCode |= dsBitstreamError;
            {
                return dsBitstreamError;
            }
        }
        if !pCtx.sSpsPpsCtx.bAvcBasedFlag {
            CheckOnlyOneLayerInAu(pCtx);
        }
        ERR_NONE
    }
}

pub fn WelsDecodeAccessUnitEnd(pCtx: &mut SWelsDecoderContext) {
    {
        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return;
        };
        let endIdx = pCurAu.uiEndPos as usize;
        if let Some(pCurNal) = pCurAu.node(endIdx) {
            let last = (
                pCurNal.sNalHeaderExt,
                pCurNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader,
            );
            {
                let info = &mut pCtx.pLastDecPicInfo;
                info.sLastNalHdrExt = last.0;
                info.sLastSliceHeader = last.1;
            }
        }
        ResetCurrentAccessUnit(pCtx);
    }
}

pub fn CheckNewSeqBeginAndUpdateActiveLayerSps(pCtx: &mut SWelsDecoderContext) -> bool {
    {
        let mut bNewSeq = false;
        let mut pTmpLayerSps: [Option<SpsRef>; MAX_LAYER_NUM] = [None; MAX_LAYER_NUM];

        let Some(pCurAu) = cur_au(&mut pCtx.access_unit) else {
            return false;
        };
        let start = pCurAu.uiStartPos as usize;
        let end = pCurAu.uiEndPos as usize;
        for i in start..=end {
            if let Some(pNal) = pCurAu.node(i) {
                let uiDid = pNal.sNalHeaderExt.uiDependencyId as usize;
                if uiDid < MAX_LAYER_NUM {
                    pTmpLayerSps[uiDid] = sps_ref_of(
                        &pCtx.sSpsPpsCtx,
                        pNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref,
                    );
                }
                if pNal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR
                    || pNal.sNalHeaderExt.bIdrFlag
                {
                    bNewSeq = true;
                }
            }
        }

        let mut iMaxActiveLayer = 0;
        let mut iMaxCurrentLayer = 0;
        for i in (0..MAX_LAYER_NUM).rev() {
            if pCtx.sSpsPpsCtx.pActiveLayerSps[i].is_some() {
                iMaxActiveLayer = i;
                break;
            }
        }
        for i in (0..MAX_LAYER_NUM).rev() {
            if pTmpLayerSps[i].is_some() {
                iMaxCurrentLayer = i;
                break;
            }
        }
        if iMaxCurrentLayer != iMaxActiveLayer
            || pTmpLayerSps[iMaxCurrentLayer] != pCtx.sSpsPpsCtx.pActiveLayerSps[iMaxActiveLayer]
        {
            bNewSeq = true;
        }
        for i in 0..MAX_LAYER_NUM {
            if pCtx.sSpsPpsCtx.pActiveLayerSps[i].is_some()
                && pTmpLayerSps[i].is_some()
                && pCtx.sSpsPpsCtx.pActiveLayerSps[i] != pTmpLayerSps[i]
            {
                bNewSeq = true;
            }
            if let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, pTmpLayerSps[i]) {
                let w = (sps.iMbWidth << 4) as i32;
                let h = (sps.iMbHeight << 4) as i32;
                if w > pCtx.iImgWidthInPixel
                    || h > pCtx.iImgHeightInPixel
                    || w > pCtx.iPicWidthReq
                    || h > pCtx.iPicHeightReq
                {
                    bNewSeq = true;
                }
            }
        }
        if !bNewSeq {
            for i in 0..MAX_LAYER_NUM {
                if pCtx.sSpsPpsCtx.pActiveLayerSps[i].is_none() && pTmpLayerSps[i].is_some() {
                    pCtx.sSpsPpsCtx.pActiveLayerSps[i] = pTmpLayerSps[i];
                }
            }
        } else {
            pCtx.sSpsPpsCtx
                .pActiveLayerSps
                .copy_from_slice(&pTmpLayerSps);
        }
        bNewSeq
    }
}

pub fn WriteBackActiveParameters(pCtx: &mut SWelsDecoderContext) {
    let mut updated = false;
    if (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_PPS) != 0
        && let Some(staged) = pCtx.sSpsPpsCtx.sPpsBuffer[MAX_PPS_COUNT].take()
    {
        let ppsId = staged.iPpsId as usize;
        if ppsId < MAX_PPS_COUNT {
            pCtx.sSpsPpsCtx.sPpsBuffer[ppsId] = Some(staged);
            updated = true;
        }
    }
    if (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SPS) != 0
        && let Some(staged) = pCtx.sSpsPpsCtx.sSpsBuffer[MAX_SPS_COUNT].take()
    {
        let spsId = staged.iSpsId as usize;
        if spsId < MAX_SPS_COUNT {
            pCtx.sSpsPpsCtx.sSpsBuffer[spsId] = Some(staged);
            pCtx.bNewSeqBegin = true;
            updated = true;
        }
    }
    if (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SUBSETSPS) != 0
        && let Some(staged) = pCtx.sSpsPpsCtx.sSubsetSpsBuffer[MAX_SPS_COUNT].take()
    {
        let spsId = staged.sSps.iSpsId as usize;
        if spsId < MAX_SPS_COUNT {
            pCtx.sSpsPpsCtx.sSubsetSpsBuffer[spsId] = Some(staged);
            pCtx.bNewSeqBegin = true;
            updated = true;
        }
    }
    if updated {
        pCtx.sSpsPpsCtx.bump_generation();
    }
    pCtx.sSpsPpsCtx.iOverwriteFlags = OVERWRITE_NONE;
}

pub fn DecodeFinishUpdate(pCtx: &mut SWelsDecoderContext) {
    pCtx.bNewSeqBegin = false;
    WriteBackActiveParameters(pCtx);
    pCtx.bNewSeqBegin = pCtx.bNewSeqBegin || pCtx.bNextNewSeqBegin;
    pCtx.bNextNewSeqBegin = false;
    if pCtx.bNewSeqBegin {
        ResetActiveSPSForEachLayer(pCtx);
    }
}

pub(crate) fn init_access_unit_start(
    pCtx: &mut SWelsDecoderContext,
    pDstInfo: &mut SBufferInfo,
    reset_au_on_err: bool,
) -> i32 {
    pCtx.bAuReadyFlag = false;
    {
        let info = &mut pCtx.pLastDecPicInfo;
        info.bLastHasMmco5 = false;
    }
    let bTmpNewSeqBegin = CheckNewSeqBeginAndUpdateActiveLayerSps(pCtx);
    if bTmpNewSeqBegin {
        pCtx.pStreamSeqNum += 1;
    }
    pCtx.bNewSeqBegin = pCtx.bNewSeqBegin || bTmpNewSeqBegin;
    pCtx.iSeqNum = pCtx.pStreamSeqNum;
    let iErr = WelsDecodeAccessUnitStart(pCtx);
    GetVclNalTemporalId(pCtx);

    if iErr != ERR_NONE {
        if reset_au_on_err {
            let SWelsDecoderContext {
                access_unit,
                slice_hdr_nal,
                ..
            } = &mut *pCtx;
            if let Some(au) = cur_au(access_unit) {
                ForceResetCurrentAccessUnit(au, slice_hdr_nal);
            }
        }
        if !pCtx.pParam.bParseOnly {
            pDstInfo.iBufferStatus = 0;
        }
        pCtx.bNewSeqBegin = pCtx.bNewSeqBegin || pCtx.bNextNewSeqBegin;
        pCtx.bNextNewSeqBegin = false;
        if pCtx.bNewSeqBegin {
            ResetActiveSPSForEachLayer(pCtx);
        }
        return iErr;
    }

    // Derived here, not at the head: `WelsDecodeAccessUnitStart` moves `uiStartPos`.
    let pNal = match cur_au(&mut pCtx.access_unit) {
        Some(au) => au.node(au.uiStartPos as usize).map(|nal| {
            (
                nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref,
                nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.pps_id,
            )
        }),
        _ => None,
    };
    if let Some((sps_ref, pps_id)) = pNal {
        pCtx.active_sps = sps_ref;
        pCtx.active_pps = pps_id;
    }
    iErr
}

pub fn WelsDecodeInitAccessUnitStart(
    pCtx: &mut SWelsDecoderContext,
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    init_access_unit_start(pCtx, pDstInfo, true)
}

pub fn AllocPicBuffOnNewSeqBegin(pCtx: &mut SWelsDecoderContext) -> i32 {
    let (start, end) = pCtx
        .access_unit
        .as_deref()
        .map_or((0, 0), |au| (au.uiStartPos as usize, au.uiEndPos as usize));
    let Some(geom) = resolve_seq_pool_geometry(
        pCtx,
        pCtx.active_sps,
        &pCtx.sSpsPpsCtx.pActiveLayerSps,
        pCtx.access_unit.as_deref(),
        start,
        end,
    ) else {
        pCtx.iErrorCode |= dsNoParamSets;
        return ERR_INFO_INVALID_PTR;
    };
    pCtx.active_sps = geom.active_sps;
    pCtx.sFrameCrop = active_sps(&pCtx.sSpsPpsCtx, geom.active_sps)
        .map_or(SPosOffset::default(), |sps| sps.sFrameCrop);

    WelsResetRefPic(pCtx);

    SyncPictureResolutionExt(pCtx, geom.mb_w, geom.mb_h)
}

pub fn InitConstructAccessUnit(pCtx: &mut SWelsDecoderContext, pDstInfo: &mut SBufferInfo) -> i32 {
    let mut iErr = { WelsDecodeInitAccessUnitStart(pCtx, pDstInfo) };
    if iErr != ERR_NONE {
        return iErr;
    }
    if pCtx.bNewSeqBegin {
        iErr = AllocPicBuffOnNewSeqBegin(pCtx);
        if iErr != ERR_NONE {
            return iErr;
        }
    }
    iErr
}

pub fn ConstructAccessUnit(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    let iErr = InitConstructAccessUnit(pCtx, pDstInfo);
    if iErr != ERR_NONE {
        return iErr;
    }
    let prev_out_id = pCtx.last_output_pic.as_ref().map(|h| h.pic.frame_id());
    let iErr = { DecodeCurrentAccessUnit(pCtx, ppDst, pDstInfo) };
    WelsDecodeAccessUnitEnd(pCtx);
    let produced_new_output = pDstInfo.iBufferStatus == 1
        && pCtx.last_output_pic.as_ref().map(|h| h.pic.frame_id()) != prev_out_id;
    // Capture before `DecodeFinishUpdate` (`WriteBackActiveParameters`).
    // When no earlier AU in this call already produced output (`prev_out_id.is_none()`),
    // also capture completed/MMCO-5 non-output frames (e.g. frozen/dropped IDRs) so
    // MT-inline `commit_inline_output` can still apply `has_mmco5` /
    // `no_output_of_prior_pics` to `reorder_queue` with pre-overwrite state.
    if produced_new_output
        || (prev_out_id.is_none()
            && ((iErr == ERR_NONE && pCtx.inline_partial.is_none())
                || pCtx.pLastDecPicInfo.bLastHasMmco5))
    {
        pCtx.last_frame_dpb_snapshot = capture_frame_dpb_snapshot(pCtx);
    }
    iErr
}

/// Returns false if writing `[write_start, write_start + write_len)` overlaps any
/// queued NAL's bit-reader range (`start .. start + cursor.len() + READER_SLOP`).
pub fn raw_data_write_range_is_clean(
    pCtx: &SWelsDecoderContext,
    write_start: usize,
    write_len: usize,
) -> bool {
    let Some(au) = pCtx.access_unit.as_deref() else {
        return true;
    };
    let avail = au.uiAvailUnitsNum as usize;
    if avail == 0 {
        return true;
    }
    let write_end = write_start.saturating_add(write_len);
    for nal in &au.nal_units[..avail.min(au.nal_units.len())] {
        let reader = &nal.sNalData.sVclNal.sSliceBitsRead;
        let is_active = !reader.cursor.is_empty() || reader.cursor.bits() > 0 || reader.start > 0;
        let read_end = reader
            .start
            .saturating_add(reader.cursor.len())
            .saturating_add(READER_SLOP);
        if is_active && reader.start < write_end && write_start < read_end {
            return false;
        }
    }
    true
}

/// Returns false if wrapping `sRawData` to head would overwrite bytes still referenced
/// by a queued NAL's slice bit-reader, indicating the wrap is unsafe.
/// Matches `RawDataWrapIsClean` in `decoder.cpp`.
pub fn raw_data_wrap_is_clean(pCtx: &SWelsDecoderContext, new_bytes: usize) -> bool {
    raw_data_write_range_is_clean(pCtx, 0, new_bytes)
}

/// Core decoding loop: demultiplexes Annex B NAL units and decodes them into an
/// access unit. `WelsDecodeBs` in `decoder.cpp`.
pub fn WelsDecodeBs(
    pCtx: &mut SWelsDecoderContext,
    kpBsBuf: &[u8],
    kiBsLen: i32,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
    _pDstBsInfo: *mut c_void,
) -> i32 {
    pDstInfo.iBufferStatus = 0;
    pCtx.last_frame_dpb_snapshot = None;

    if !kpBsBuf.is_empty() && kiBsLen > 0 {
        pCtx.bEndOfStreamFlag = false;
        let input_slice = &kpBsBuf[..kiBsLen as usize];
        let units = crate::split_annexb_units(input_slice);

        // A buffer with no start code is an error, not an empty loop.
        if units.is_empty() {
            pCtx.iErrorCode |= dsBitstreamError;
            return dsBitstreamError;
        }

        // The raw-data buffer can be rewound once no pending NAL units
        // reference it (slices stay queued until their access unit completes).
        if !au_has_nals(pCtx) {
            pCtx.sRawData.rewind();
        }

        let total_need = (kiBsLen as usize) + RESERVED_NAL_BYTES;
        if pCtx.sRawData.remaining() < total_need {
            if !raw_data_wrap_is_clean(pCtx, total_need) {
                pCtx.iErrorCode |= dsOutOfMemory;
                return pCtx.iErrorCode;
            }
            pCtx.sRawData.rewind();
        }

        let mut remaining_src = input_slice.len();
        for unit in units {
            let mut payload_slice = unit;
            if payload_slice.starts_with(&[0, 0, 0, 1]) {
                payload_slice = &payload_slice[4..];
            } else if payload_slice.starts_with(&[0, 0, 1]) {
                payload_slice = &payload_slice[3..];
            }
            // Parse-only expects the escaped NAL with a 3-byte start code (`sSavedData`).
            let src_nal: &[u8] = if unit.starts_with(&[0, 0, 0, 1]) {
                &unit[1..]
            } else {
                unit
            };

            // Copy the NAL into `sRawData`, stripping emulation-prevention bytes
            // (`00 00 03` -> `00 00`) and reserving 4 trailing zero guard bytes.
            let need_bytes = payload_slice.len() + RESERVED_NAL_BYTES;
            let wrap_check_bytes = need_bytes.max(remaining_src + RESERVED_NAL_BYTES);
            if pCtx.sRawData.remaining() < need_bytes {
                if !raw_data_wrap_is_clean(pCtx, wrap_check_bytes) {
                    pCtx.iErrorCode |= dsOutOfMemory;
                    return pCtx.iErrorCode;
                }
                pCtx.sRawData.rewind();
                if pCtx.sRawData.len() < need_bytes {
                    if pCtx.sRawData.grow(payload_slice.len()).is_err() {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        return pCtx.iErrorCode;
                    }
                    if pCtx.pParam.bParseOnly
                        && pCtx.sSavedData.grow_to(pCtx.sRawData.len()).is_err()
                    {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        return pCtx.iErrorCode;
                    }
                    pCtx.sRawData.rewind();
                }
            } else if !raw_data_write_range_is_clean(pCtx, pCtx.sRawData.cur(), need_bytes) {
                pCtx.iErrorCode |= dsOutOfMemory;
                return pCtx.iErrorCode;
            }
            remaining_src = remaining_src.saturating_sub(unit.len());
            let (payload_start, payload_len) = pCtx.sRawData.append_ebsp_stripped(payload_slice);
            pCtx.sRawData.zero_reserved();

            let mut consumed_bytes = 0i32;
            let mut nal_header = SNalUnitHeader::default();
            let p_payload = crate::decoder::nalu::ParseNalHeader(
                pCtx,
                &mut nal_header,
                payload_start,
                payload_len as i32,
                src_nal,
                &mut consumed_bytes,
            );
            if (pCtx.iErrorCode & dsOutOfMemory) != 0 {
                return pCtx.iErrorCode;
            }

            if let Some(nal_start) = p_payload {
                let nal_type = nal_header.eNalUnitType;
                if IS_PARAM_SETS_NALS(nal_type) {
                    ParseNonVclNal(
                        pCtx,
                        nal_start,
                        (payload_len as i32) - consumed_bytes,
                        src_nal,
                    );
                }
                CheckAndFinishLastPic(pCtx, ppDst, pDstInfo);
                // Decode a completed access unit as soon as the parser marks the
                // boundary; `ConstructAccessUnit` runs frame construction internally.
                if pCtx.bAuReadyFlag && au_has_nals(pCtx) {
                    ConstructAccessUnit(pCtx, ppDst, pDstInfo);
                }
            }
            DecodeFinishUpdate(pCtx);
        }
    } else if pCtx.bEndOfStreamFlag {
        // End of stream: flush the pending (final) access unit. Not `mark_au_ready`
        // — the flush ends the access unit without setting `bAuReadyFlag`, since it is
        // decoded here rather than on the parser's say-so.
        let bHasPending = match cur_au(&mut pCtx.access_unit) {
            Some(au) if au.uiAvailUnitsNum > 0 => {
                au.uiEndPos = au.uiAvailUnitsNum - 1;
                true
            }
            _ => false,
        };
        if bHasPending {
            ConstructAccessUnit(pCtx, ppDst, pDstInfo);
        }
        DecodeFinishUpdate(pCtx);
    }
    pCtx.iErrorCode
}

pub fn WelsDqLayerDecodeStart(
    pCtx: &mut SWelsDecoderContext,
    nal_idx: Option<usize>,
    sps_ref: Option<SpsRef>,
    pps_id: Option<i32>,
) {
    let Some(nal_idx) = nal_idx else {
        return;
    };
    let Some((eSliceType, iFrameNum)) = pCtx
        .access_unit
        .as_deref()
        .and_then(|au| au.node(nal_idx))
        .map(|nal| {
            let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            (sh.eSliceType, sh.iFrameNum)
        })
    else {
        return;
    };
    pCtx.eSliceType = eSliceType;
    pCtx.bUsedAsRef = false;
    pCtx.iFrameNum = iFrameNum;
    pCtx.slice_hdr_nal = Some(nal_idx);
    let SWelsDecoderContext {
        pDecoderStatistics,
        sSpsPpsCtx,
        ..
    } = &mut *pCtx;
    UpdateDecoderStatisticsForActiveParaset(
        Some(pDecoderStatistics),
        sps_of(sSpsPpsCtx, sps_ref),
        pps_of(sSpsPpsCtx, pps_id),
    );
}

pub fn InitRefPicList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    reorder_syn: Option<&SRefPicListReorderSyn>,
    uiQualityId: u8,
    iPoc: i32,
) -> i32 {
    let iRet = if pCtx.eSliceType == B_SLICE {
        WelsInitBSliceRefList(pCtx, sh, iPoc)
    } else {
        WelsInitRefList(pCtx, sh, iPoc)
    };
    if iRet != ERR_NONE {
        return iRet;
    }
    if pCtx.eSliceType != I_SLICE && pCtx.eSliceType != SI_SLICE {
        if active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).is_some_and(|sps| sps.uiProfileIdc != 66)
            && active_pps(&pCtx.sSpsPpsCtx, pCtx.active_pps)
                .is_some_and(|pps| pps.bEntropyCodingModeFlag)
        {
            return WelsReorderRefList2(pCtx, sh, reorder_syn);
        } else {
            return WelsReorderRefList(pCtx, sh, reorder_syn, uiQualityId);
        }
    }
    iRet
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_decoded_frame_tail(
    pCtx: &mut SWelsDecoderContext,
    entry: &mut DpbEntry,
    is_ref_pic: bool,
    marking: &SRefPicMarking,
    nal_hdr: &SNalUnitHeaderExt,
    sps_ref: Option<SpsRef>,
    frame_num_for_prev: i32,
    ec_null_ptr_is_fatal: bool,
    rewrite_au_poc_on_mmco5: bool,
    stamp_dst: Option<(&mut [*const u8; 3], &mut SBufferInfo)>,
) -> Result<(), i32> {
    if is_ref_pic {
        for i in 0..MAX_DPB_COUNT {
            if let Some(ref e) = pCtx.sRefPic.pRefList[LIST_0][i] {
                entry.ref_list_l0_pocs[i] = Some(e.frame_poc);
            }
        }
    }
    for list in &mut pCtx.sRefPic.pRefList {
        for slot in list.iter_mut() {
            *slot = None;
        }
    }
    if is_ref_pic {
        let mark_ret = WelsMarkAsRef(pCtx, entry, marking, nal_hdr, sps_ref);
        if ec_null_ptr_is_fatal && mark_ret == ERR_INFO_INVALID_PTR {
            pCtx.iErrorCode |= dsRefListNullPtrs;
            pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(entry.clone());
            return Err(mark_ret);
        }
        if mark_ret != ERR_NONE && !ec_null_ptr_is_fatal {
            if mark_ret == ERR_INFO_DUPLICATE_FRAME_NUM {
                pCtx.iErrorCode |= dsBitstreamError;
            }
            if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(entry.clone());
                return Err(mark_ret);
            }
        }
        if let Some((ppDst, pDstInfo)) = stamp_dst {
            pCtx.last_output_pic =
                stamp_dst_planes_reader(&entry.pic, &pCtx.sFrameCrop, ppDst, pDstInfo);
        }
    }

    pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(entry.clone());

    let bStartNalIsRef = cur_au(&mut pCtx.access_unit)
        .and_then(|au| au.node(au.uiStartPos as usize))
        .is_some_and(|nal| nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc > 0);
    if bStartNalIsRef {
        pCtx.pLastDecPicInfo.iPrevFrameNum = frame_num_for_prev;
    }
    let has_mmco5 = {
        let info = &mut pCtx.pLastDecPicInfo;
        info.iCurPicFrameNum = frame_num_for_prev;
        FinishPictureOrderCount(info);
        if info.bLastHasMmco5 {
            info.iPrevFrameNum = 0;
        }
        info.bLastHasMmco5
    };
    if rewrite_au_poc_on_mmco5 && has_mmco5 {
        if let Some(au) = cur_au(&mut pCtx.access_unit) {
            let start = au.uiStartPos as usize;
            let end = au.uiEndPos as usize;
            for idx in start..=end {
                if let Some(nal) = au.node_mut(idx) {
                    nal.sNalData
                        .sVclNal
                        .sSliceHeaderExt
                        .sSliceHeader
                        .iPicOrderCnt = 0;
                }
            }
        }
    }
    Ok(())
}

pub fn DecodeCurrentAccessUnit(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> i32 {
    let (iIdx, iEndIdx) = match cur_au(&mut pCtx.access_unit) {
        None => return ERR_INFO_INVALID_PTR,
        Some(au) => (au.uiStartPos as i32, au.uiEndPos as i32),
    };

    let kuiTargetLayerDqId = GetTargetDqId(pCtx.uiTargetDqId, &pCtx.pParam);
    let kuiDependencyIdMax = (kuiTargetLayerDqId & 0x7F) >> 4;
    pCtx.uiNalRefIdc = 0;

    if cur_au(&mut pCtx.access_unit).is_none() {
        return ERR_INFO_INVALID_PTR;
    }
    let mut pNalCur: Option<usize> = Some(iIdx as usize);
    let mut iIdx = iIdx;

    let mut iRet;
    let mut iLastIdD: i16 = -1;
    let mut iLastIdQ: i16;
    let mut iLastSliceFrameNum: i32 = 0;

    while iIdx <= iEndIdx {
        if pCtx.inline_partial.is_none() || pCtx.iTotalNumMbRec == 0 {
            pCtx.inline_partial = None;
            clear_slice_jobs_scratch(&mut pCtx.slice_jobs_scratch);
            for list in &mut pCtx.sRefPic.pRefList {
                for slot in list.iter_mut() {
                    *slot = None;
                }
            }

            if let Some((sps_ref, iFrameNum, bIdr)) = pNalCur
                .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                .map(|nal| {
                    let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                    let idr = nal.sNalHeaderExt.bIdrFlag
                        || nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType
                            == NAL_UNIT_CODED_SLICE_IDR;
                    (sh.sps_ref, sh.iFrameNum, idr)
                })
                && !bIdr
            {
                let _ =
                    crate::decoder::manage_dec_ref::WelsFillFrameNumGaps(pCtx, sps_ref, iFrameNum);
            }

            if pCtx.iTotalNumMbRec != 0 {
                pCtx.iTotalNumMbRec = 0;
            }

            let _ = DerivePictureOrderCountForNal(pCtx, pNalCur);

            let first_nal = pNalCur
                .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                .copied();
            let (mb_w, mb_h, ts, first_hdr_ext, first_frame_num, first_marking, first_sps_ref) =
                if let Some(ref nal) = first_nal {
                    let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                    (
                        sh.iMbWidth.max(0) as usize,
                        sh.iMbHeight.max(0) as usize,
                        nal.uiTimeStamp,
                        nal.sNalHeaderExt,
                        sh.iFrameNum,
                        sh.sRefMarking,
                        sh.sps_ref,
                    )
                } else {
                    (
                        0,
                        0,
                        0,
                        SNalUnitHeaderExt::default(),
                        0,
                        SRefPicMarking::default(),
                        None,
                    )
                };

            let has_reorder_queued = !pCtx.reorder_queue.is_empty();
            let (pic_writer, pic_reader) = match pCtx.pPicBuff.as_deref_mut() {
                Some(pool) => match pool.acquire(true) {
                    Ok(pair) => pair,
                    Err(AcquireError::Full) if has_reorder_queued => {
                        let Some(pair) = pool.alloc_detached(true) else {
                            pCtx.iErrorCode |= dsOutOfMemory;
                            return ERR_INFO_OUT_OF_MEMORY;
                        };
                        pair
                    }
                    Err(AcquireError::Full) => {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        return ERR_INFO_REF_COUNT_OVERFLOW;
                    }
                    Err(AcquireError::OutOfMemory) => {
                        pCtx.iErrorCode |= dsOutOfMemory;
                        return ERR_INFO_OUT_OF_MEMORY;
                    }
                },
                None => {
                    pCtx.iErrorCode |= dsOutOfMemory;
                    return ERR_INFO_REF_COUNT_OVERFLOW;
                }
            };

            let mut entry = DpbEntry::from_reader(pic_reader);
            if let Some((sps_mb_w, sps_mb_h)) =
                active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| (s.iMbWidth, s.iMbHeight))
            {
                entry.mb_num = (sps_mb_w * sps_mb_h) as i32;
                pCtx.inline_worker.prepare_frame_dq(
                    sps_mb_w as usize,
                    sps_mb_h as usize,
                    pCtx.iPicWidthReq,
                    pCtx.iPicHeightReq,
                );
            } else {
                pCtx.inline_worker.prepare_frame_dq(
                    mb_w,
                    mb_h,
                    pCtx.iPicWidthReq,
                    pCtx.iPicHeightReq,
                );
            }
            entry.frame_num = first_frame_num;
            entry.frame_poc = pCtx.pLastDecPicInfo.iCurFramePoc;
            entry.idr_flag = first_hdr_ext.bIdrFlag;
            entry.timestamp = ts;

            pCtx.inline_partial = Some(InlinePartialPic {
                pic_writer,
                entry,
                mb_w,
                mb_h,
                alloc_w_px: pCtx.iImgWidthInPixel,
                alloc_h_px: pCtx.iImgHeightInPixel,
                total_mb_rec: 0,
                mb_eced_num: 0,
                mb_eced_prop_num: 0,
                all_ref_complete: true,
                slice_recon_damaged: false,
                ec: EcSnapshot::default(),
                last_ref_pic_marking: Some(first_marking),
                last_nal_header_ext: first_hdr_ext,
                last_layer_dq_id: first_hdr_ext.uiLayerDqId,
                last_sps_ref: first_sps_ref,
                used_l0_incomplete: false,
                list0_empty_on_inter: false,
                frame_ref_tags: FrameRefTagMap::default(),
            });
        }

        if let Some(ref mut partial) = pCtx.inline_partial {
            if let Some(ts) = pNalCur
                .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                .map(|nal| nal.uiTimeStamp)
            {
                partial.entry.timestamp = ts;
            }
        }

        pCtx.bRPLRError = false;

        if nal_hdr(pCtx, pNalCur).is_some_and(|h| h.uiLayerDqId > kuiTargetLayerDqId) {
            break;
        }

        clear_slice_jobs_scratch(&mut pCtx.slice_jobs_scratch);
        let mut batch_layer_dq_id = None;
        let mut batch_last_nal_ext = None;
        let mut batch_last_marking = None;
        let mut batch_last_sps_ref = None;
        let mut batch_early_err: Option<i32> = None;

        while iIdx <= iEndIdx {
            let iCurFramePoc = pCtx.pLastDecPicInfo.iCurFramePoc;
            if let Some(nal_mut) =
                pNalCur.and_then(|i| cur_au(&mut pCtx.access_unit).and_then(|au| au.node_mut(i)))
            {
                nal_mut
                    .sNalData
                    .sVclNal
                    .sSliceHeaderExt
                    .sSliceHeader
                    .iPicOrderCnt = iCurFramePoc;
            }
            let Some(nal) = pNalCur
                .and_then(|i| pCtx.access_unit.as_deref().and_then(|au| au.node(i)))
                .copied()
            else {
                break;
            };
            let hdr_ext = nal.sNalHeaderExt;
            let pShExt = nal.sNalData.sVclNal.sSliceHeaderExt;
            let pSh = pShExt.sSliceHeader;

            let iCurrIdQ = hdr_ext.uiQualityId as i16;
            let iCurrIdD = hdr_ext.uiDependencyId as i16;
            iLastSliceFrameNum = pSh.iFrameNum;
            pCtx.pLastDecPicInfo.iCurPicFrameNum = pSh.iFrameNum;
            pCtx.bRPLRError = false;
            let bReconstructSlice =
                CheckSliceNeedReconstruct(hdr_ext.uiLayerDqId, kuiTargetLayerDqId);

            pCtx.uiNalRefIdc = hdr_ext.sNalUnitHeader.uiNalRefIdc;
            WelsDqLayerDecodeStart(pCtx, pNalCur, pSh.sps_ref, pSh.pps_id);

            if iLastIdD < 0 || iLastIdD == iCurrIdD {
                let mb_w = pSh.iMbWidth.max(0) as usize;
                let mb_h = pSh.iMbHeight.max(0) as usize;
                let mb_total = mb_w.saturating_mul(mb_h);
                let parse_only = pCtx.pParam.bParseOnly;
                let dq_dims = pCtx.inline_worker.dq.grid.dims();
                let grid_ok = pSh.iMbWidth > 0
                    && pSh.iMbHeight > 0
                    && mb_w <= dq_dims.mb_width()
                    && mb_h <= dq_dims.mb_height()
                    && mb_total <= pCtx.inline_worker.dq.grid.slice_idc.as_slice().len();
                let pic_ok = pCtx.inline_partial.as_ref().is_some_and(|p| {
                    let dims = p.entry.pic.pic().mb_dims();
                    mb_w <= dims.mb_width()
                        && mb_h <= dims.mb_height()
                        && mb_total <= dims.count()
                        && (parse_only
                            || ((pSh.iMbWidth << 4) <= p.alloc_w_px
                                && (pSh.iMbHeight << 4) <= p.alloc_h_px))
                });
                let sps_pps = if grid_ok && pic_ok {
                    pCtx.sSpsPpsCtx
                        .sps_arc(pSh.sps_ref)
                        .zip(pCtx.sSpsPpsCtx.pps_arc(pSh.pps_id))
                        .filter(|(sps, _)| {
                            sps.iMbWidth == pSh.iMbWidth as u32
                                && sps.iMbHeight == pSh.iMbHeight as u32
                        })
                } else {
                    None
                };
                let Some((sps, pps)) = sps_pps else {
                    pCtx.iErrorCode |= dsBitstreamError;
                    if !pCtx.slice_jobs_scratch.is_empty() {
                        batch_early_err = Some(ERR_INFO_INVALID_PARAM);
                        break;
                    }
                    if pCtx.iTotalNumMbRec == 0 {
                        pCtx.inline_partial = None;
                    }
                    return ERR_INFO_INVALID_PARAM;
                };

                if !sps.bGapsInFrameNumValueAllowedFlag {
                    let uiLog2MaxFrameNum = sps.uiLog2MaxFrameNum;
                    let kbIdrFlag = hdr_ext.bIdrFlag
                        || hdr_ext.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR;
                    let iPrevFrameNum = pCtx.pLastDecPicInfo.iPrevFrameNum;
                    let wrap = (1i32 << uiLog2MaxFrameNum.clamp(4, 16)) - 1;
                    if !kbIdrFlag
                        && pSh.iFrameNum != iPrevFrameNum
                        && pSh.iFrameNum != ((iPrevFrameNum + 1) & wrap)
                    {
                        WelsLog(
                            pCtx.sLogCtx,
                            WELS_LOG_WARNING,
                            "referencing pictures lost due frame gaps exist",
                        );
                        if let Some(ref mut p) = pCtx.inline_partial {
                            p.all_ref_complete = false;
                        }
                        pCtx.iErrorCode |= dsRefLost;
                        if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                            pCtx.bParamSetsLostFlag = true;
                            clear_slice_jobs_scratch(&mut pCtx.slice_jobs_scratch);
                            if pCtx.iTotalNumMbRec == 0 {
                                pCtx.inline_partial = None;
                            }
                            return GENERATE_ERROR_NO(
                                ERR_LEVEL_SLICE_HEADER,
                                ERR_INFO_REFERENCE_PIC_LOST,
                            );
                        }
                    }
                }

                if iCurrIdD == (kuiDependencyIdMax as i16) && iCurrIdQ == (BASE_QUALITY_ID as i16) {
                    iRet = InitRefPicList(
                        pCtx,
                        Some(&pSh),
                        Some(&pSh.pRefPicListReordering),
                        hdr_ext.uiQualityId,
                        pSh.iPicOrderCnt,
                    );
                    if iRet != ERR_NONE {
                        pCtx.bRPLRError = true;
                        if let Some(ref mut p) = pCtx.inline_partial {
                            p.all_ref_complete = false;
                        }
                        HandleReferenceLost(pCtx);
                        if pCtx.sLogCtx.is_enabled(WELS_LOG_DEBUG) {
                            WelsLog(
                                pCtx.sLogCtx,
                                WELS_LOG_DEBUG,
                                &format!(
                                    "reference picture introduced by this frame is lost during transmission! uiTId: {}",
                                    hdr_ext.uiTemporalId
                                ),
                            );
                        }
                        if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                            clear_slice_jobs_scratch(&mut pCtx.slice_jobs_scratch);
                            if pCtx.iTotalNumMbRec == 0 {
                                pCtx.inline_partial = None;
                            }
                            return iRet;
                        }
                    }
                }

                let ref_pics_ok = check_ref_pics(&pCtx.sRefPic, pSh.eSliceType);
                let mut fallback_tags = FrameRefTagMap::default();
                let mut bindings = {
                    let SWelsDecoderContext {
                        sRefPic,
                        inline_partial,
                        ..
                    } = &mut *pCtx;
                    let tag_map = inline_partial
                        .as_mut()
                        .map_or(&mut fallback_tags, |p| &mut p.frame_ref_tags);
                    SliceRefBindings::from_dpb_lists_with_tags(
                        &sRefPic.pRefList,
                        sRefPic.uiRefCount,
                        pSh.uiRefCount,
                        pSh.eSliceType,
                        ref_pics_ok,
                        tag_map,
                    )
                };
                bindings.rplr_error = pCtx.bRPLRError;
                if hdr_ext.uiQualityId == BASE_QUALITY_ID {
                    bindings.use_weighted_pred = pps.bWeightedPredFlag;
                    bindings.use_weighted_bipred = pps.uiWeightedBipredIdc != 0;
                    if pps.bWeightedPredFlag || pps.uiWeightedBipredIdc != 0 {
                        bindings.pred_weight_table = Some(pSh.sPredWeightTable);
                    }
                    if pSh.eSliceType == B_SLICE {
                        // ITU-T H.264 8.4.3: implicit weights index modified
                        // RefPicList0/1 (post-RPLR, clause 8.2.4.3), after `InitRefPicList`.
                        create_implicit_weight_table(
                            &pCtx.sRefPic,
                            pps.uiWeightedBipredIdc,
                            &pSh,
                            &mut bindings,
                        );
                    }
                }
                if pSh.eSliceType == B_SLICE {
                    prepare_b_slice_direct_tables(pCtx, &pSh, &mut bindings);
                }

                batch_layer_dq_id = Some(hdr_ext.uiLayerDqId);
                batch_last_nal_ext = Some(hdr_ext);
                if hdr_ext.uiQualityId == BASE_QUALITY_ID {
                    batch_last_marking = Some(pSh.sRefMarking);
                }
                batch_last_sps_ref = Some(pSh.sps_ref);

                pCtx.slice_jobs_scratch.push(SliceJob {
                    nal_header_ext: hdr_ext,
                    slice_header_ext: pShExt,
                    bits_read: nal.sNalData.sVclNal.sSliceBitsRead,
                    sps,
                    pps,
                    param_set_generation: pCtx.sSpsPpsCtx.uiParamSetGeneration,
                    refs: bindings,
                    need_reconstruct: bReconstructSlice,
                    layer_dq_id: hdr_ext.uiLayerDqId,
                    sps_ref: pSh.sps_ref,
                });
            }

            iLastIdD = iCurrIdD;
            iLastIdQ = iCurrIdQ;

            iIdx += 1;
            pNalCur = if iIdx <= iEndIdx {
                Some(iIdx as usize)
            } else {
                None
            };

            match nal_hdr(pCtx, pNalCur) {
                Some(h)
                    if iLastIdD == (h.uiDependencyId as i16)
                        && iLastIdQ == (h.uiQualityId as i16) => {}
                _ => break,
            }
        }

        let Some(mut partial) = pCtx.inline_partial.take() else {
            break;
        };

        if let Some(dq_id) = batch_layer_dq_id {
            partial.last_layer_dq_id = dq_id;
        }
        if let Some(ext) = batch_last_nal_ext {
            partial.last_nal_header_ext = ext;
        }
        if let Some(m) = batch_last_marking {
            partial.last_ref_pic_marking = Some(m);
        }
        if let Some(s) = batch_last_sps_ref {
            partial.last_sps_ref = s;
        }
        partial.entry.frame_num = iLastSliceFrameNum;
        partial.entry.frame_poc = pCtx.pLastDecPicInfo.iCurFramePoc;
        partial.entry.idr_flag = partial.last_nal_header_ext.bIdrFlag;

        if !pCtx.slice_jobs_scratch.is_empty() {
            let mut slice_err = 0i32;
            let slice_ret = pCtx.inline_worker.execute_slices_into(
                &pCtx.sRawData,
                &mut partial.pic_writer,
                &mut pCtx.slice_jobs_scratch,
                pCtx.sSpsPpsCtx.bAvcBasedFlag,
                pCtx.iCurSeqIntervalMaxPicWidth,
                pCtx.pParam.eEcActiveIdc,
                pCtx.pParam.bParseOnly,
                pCtx.bInstantDecFlag,
                false,
                partial.mb_w,
                partial.mb_h,
                &mut partial.total_mb_rec,
                &mut partial.mb_eced_prop_num,
                &mut partial.slice_recon_damaged,
                &mut slice_err,
            );
            pCtx.iTotalNumMbRec = partial.total_mb_rec;
            pCtx.iErrorCode |= slice_err;
            for slice in &pCtx.slice_jobs_scratch {
                partial.used_l0_incomplete |= slice.refs.used_l0_incomplete();
                partial.list0_empty_on_inter |= slice.refs.list0_empty_on_inter;
            }
            clear_slice_jobs_scratch(&mut pCtx.slice_jobs_scratch);
            if (slice_err & dsBitstreamError) != 0 {
                partial.all_ref_complete = false;
            }
            if slice_ret != ERR_NONE {
                partial.all_ref_complete = false;
                if partial.slice_recon_damaged {
                    partial.entry.is_complete = false;
                    if pCtx.iTotalNumMbRec != 0 {
                        pCtx.inline_partial = Some(partial);
                    }
                    return slice_ret;
                }
                HandleReferenceLostL0(pCtx);
                if pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                    if pCtx.iTotalNumMbRec != 0 {
                        pCtx.inline_partial = Some(partial);
                    }
                    return slice_ret;
                }
            }
        }

        if let Some(err) = batch_early_err {
            partial.all_ref_complete = false;
            partial.entry.is_complete = false;
            if pCtx.iTotalNumMbRec != 0 {
                pCtx.inline_partial = Some(partial);
            }
            return err;
        }

        if partial.all_ref_complete && (partial.list0_empty_on_inter || partial.used_l0_incomplete)
        {
            partial.all_ref_complete = false;
        }
        partial.entry.is_complete = partial.all_ref_complete && !partial.slice_recon_damaged;
        if !partial.all_ref_complete {
            pCtx.iErrorCode |= dsDataErrorConcealed;
        }

        if partial.last_layer_dq_id == kuiTargetLayerDqId {
            let total_mbs = partial.mb_w * partial.mb_h;
            let is_ref_pic = pCtx.uiNalRefIdc > 0;
            pCtx.bUsedAsRef = is_ref_pic;
            let marking = partial.last_ref_pic_marking.unwrap_or_default();
            let nal_hdr_ext = partial.last_nal_header_ext;
            let sps_ref = partial.last_sps_ref;

            if pCtx.pParam.bParseOnly {
                iRet = decode_frame_construction(
                    pCtx,
                    &mut partial.entry,
                    sps_ref,
                    nal_hdr_ext.bIdrFlag,
                    partial.mb_eced_num,
                    partial.mb_eced_prop_num,
                    partial.slice_recon_damaged,
                    ppDst,
                    pDstInfo,
                );
                if iRet != ERR_NONE {
                    pCtx.inline_partial = Some(partial);
                    return iRet;
                }
                partial.pic_writer.finish();
                if let Err(err) = finish_decoded_frame_tail(
                    pCtx,
                    &mut partial.entry,
                    is_ref_pic,
                    &marking,
                    &nal_hdr_ext,
                    sps_ref,
                    iLastSliceFrameNum,
                    false,
                    true,
                    None,
                ) {
                    return err;
                }
            } else if pCtx.bInstantDecFlag && (partial.total_mb_rec as usize) != total_mbs {
                iRet = decode_frame_construction(
                    pCtx,
                    &mut partial.entry,
                    sps_ref,
                    nal_hdr_ext.bIdrFlag,
                    partial.mb_eced_num,
                    partial.mb_eced_prop_num,
                    partial.slice_recon_damaged,
                    ppDst,
                    pDstInfo,
                );
                pCtx.inline_partial = Some(partial);
                return iRet;
            } else {
                partial.ec = capture_ec_snapshot(
                    pCtx,
                    partial.entry.frame_poc,
                    partial.entry.idr_flag,
                    !pCtx.bInstantDecFlag,
                );
                let (ec_mb_w, ec_mb_h) = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                    .map_or((partial.mb_w, partial.mb_h), |sps| {
                        (sps.iMbWidth as usize, sps.iMbHeight as usize)
                    });
                let mut ec_ran = false;
                pCtx.inline_worker.finalize_frame_into(
                    partial.pic_writer,
                    &partial.ec,
                    ec_mb_w,
                    ec_mb_h,
                    is_ref_pic,
                    false,
                    &mut partial.total_mb_rec,
                    &mut partial.mb_eced_num,
                    &mut pCtx.iErrorCode,
                    &mut ec_ran,
                );
                pCtx.iTotalNumMbRec = partial.total_mb_rec;
                if ec_ran {
                    partial.entry.is_complete = false;
                    if let Some((iMbWidth, iMbHeight, iSpsId)) =
                        active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                            .map(|sps| (sps.iMbWidth, sps.iMbHeight, sps.iSpsId))
                    {
                        partial.entry.mb_num = (iMbWidth * iMbHeight) as i32;
                        partial.entry.sps_id = iSpsId;
                    }
                }
                iRet = decode_frame_construction(
                    pCtx,
                    &mut partial.entry,
                    sps_ref,
                    nal_hdr_ext.bIdrFlag,
                    partial.mb_eced_num,
                    partial.mb_eced_prop_num,
                    partial.slice_recon_damaged,
                    ppDst,
                    pDstInfo,
                );
                if iRet != ERR_NONE {
                    return iRet;
                }
                if let Err(err) = finish_decoded_frame_tail(
                    pCtx,
                    &mut partial.entry,
                    is_ref_pic,
                    &marking,
                    &nal_hdr_ext,
                    sps_ref,
                    iLastSliceFrameNum,
                    false,
                    true,
                    Some((ppDst, pDstInfo)),
                ) {
                    return err;
                }
            }
        } else {
            pCtx.inline_partial = Some(partial);
        }

        if pNalCur.is_none() {
            break;
        }
    }
    ERR_NONE
}

pub fn CheckAndFinishLastPic(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> bool {
    if pCtx.access_unit.is_none() {
        return false;
    }
    let mut bAuBoundaryFlag = false;

    if IS_VCL_NAL(pCtx.sCurNalHead.eNalUnitType, 1) {
        let sps_ref = match pCtx.access_unit.as_deref() {
            Some(au) => au
                .node(au.uiEndPos as usize)
                .and_then(|n| n.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref),
            None => return false,
        };
        let cur_nal = pCtx
            .access_unit
            .as_deref()
            .and_then(|au| au.node(au.uiEndPos as usize))
            .copied();
        let last = Some((
            pCtx.pLastDecPicInfo.sLastNalHdrExt,
            pCtx.pLastDecPicInfo.sLastSliceHeader,
        ));
        if let (Some(pCurNal), Some((last_hdr, last_sh))) = (cur_nal.as_ref(), last) {
            bAuBoundaryFlag = pCtx.iTotalNumMbRec != 0
                && CheckAccessUnitBoundaryExt(
                    sps_of(&pCtx.sSpsPpsCtx, sps_ref),
                    &last_hdr,
                    &pCurNal.sNalHeaderExt,
                    &last_sh,
                    &pCurNal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader,
                );
        }
    } else {
        if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_AU_DELIMITER
            || pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_SEI
        {
            bAuBoundaryFlag = true;
        } else if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_SPS {
            bAuBoundaryFlag = (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SPS) != 0;
        } else if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_SUBSET_SPS {
            bAuBoundaryFlag = (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SUBSETSPS) != 0;
        } else if pCtx.sCurNalHead.eNalUnitType == NAL_UNIT_PPS {
            bAuBoundaryFlag = (pCtx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_PPS) != 0;
        }
        if bAuBoundaryFlag && au_has_nals(pCtx) {
            ConstructAccessUnit(pCtx, ppDst, pDstInfo);
        }
    }

    if bAuBoundaryFlag && pCtx.iTotalNumMbRec != 0 {
        return finish_inline_partial_pic(pCtx, ppDst, pDstInfo);
    }
    true
}

/// Finalizes, error-conceals, and finishes any non-empty open `inline_partial`
/// picture in `pCtx`.
///
/// Called both at AU boundaries in [`CheckAndFinishLastPic`] and after inline
/// fallback in [`crate::decoder::thread_pool::MtPipeline`] so damaged partial
/// pictures are concealed and committed consistently.
pub(crate) fn finish_inline_partial_pic(
    pCtx: &mut SWelsDecoderContext,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) -> bool {
    let (ec_mb_w, ec_mb_h) = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
        .map(|sps| (sps.iMbWidth as usize, sps.iMbHeight as usize))
        .unwrap_or_else(|| {
            pCtx.inline_partial
                .as_ref()
                .map_or((0, 0), |p| (p.mb_w, p.mb_h))
        });
    let needs_ec = pCtx
        .inline_partial
        .as_ref()
        .is_some_and(|_| need_error_con(&pCtx.inline_worker.dq, ec_mb_w, ec_mb_h));
    if needs_ec && let Some(mut partial) = pCtx.inline_partial.take() {
        if pCtx.pParam.eEcActiveIdc != ERROR_CON_DISABLE {
            partial.ec =
                capture_ec_snapshot(pCtx, partial.entry.frame_poc, partial.entry.idr_flag, true);
            let nal_hdr_ext = partial.last_nal_header_ext;
            let is_ref_pic = nal_hdr_ext.sNalUnitHeader.uiNalRefIdc > 0;
            let mut ec_ran = false;
            pCtx.inline_worker.finalize_frame_into(
                partial.pic_writer,
                &partial.ec,
                ec_mb_w,
                ec_mb_h,
                is_ref_pic,
                pCtx.pParam.bParseOnly,
                &mut partial.total_mb_rec,
                &mut partial.mb_eced_num,
                &mut pCtx.iErrorCode,
                &mut ec_ran,
            );
            if ec_ran {
                partial.entry.is_complete = false;
            }
            pCtx.iTotalNumMbRec = partial.total_mb_rec;
            if let Some((iMbWidth, iMbHeight, iSpsId)) =
                active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                    .map(|sps| (sps.iMbWidth, sps.iMbHeight, sps.iSpsId))
            {
                partial.entry.mb_num = (iMbWidth * iMbHeight) as i32;
                partial.entry.sps_id = iSpsId;
            }
            let sps_ref = partial.last_sps_ref;
            let _ = decode_frame_construction(
                pCtx,
                &mut partial.entry,
                sps_ref,
                partial.last_nal_header_ext.bIdrFlag,
                partial.mb_eced_num,
                partial.mb_eced_prop_num,
                partial.slice_recon_damaged,
                ppDst,
                pDstInfo,
            );
            let marking = partial
                .last_ref_pic_marking
                .unwrap_or(pCtx.pLastDecPicInfo.sLastSliceHeader.sRefMarking);
            let last_sps_ref = partial.last_sps_ref;
            let last_fn = partial.entry.frame_num;
            let stamp = if !pCtx.pParam.bParseOnly {
                Some((ppDst, pDstInfo))
            } else {
                None
            };
            if finish_decoded_frame_tail(
                pCtx,
                &mut partial.entry,
                is_ref_pic,
                &marking,
                &nal_hdr_ext,
                last_sps_ref,
                last_fn,
                true,
                false,
                stamp,
            )
            .is_err()
            {
                return false;
            }
        } else if pCtx.pParam.bParseOnly {
            if let Some(pParser) = parser_bs(&mut pCtx.pParserBsInfo) {
                pParser.iNalNum = 0;
            }
            pCtx.bFrameFinish = true;
        } else {
            let total_mbs = partial.mb_w * partial.mb_h;
            let sps_ref = partial.last_sps_ref;
            let dfc_ret = if pCtx.bInstantDecFlag && (pCtx.iTotalNumMbRec as usize) != total_mbs {
                decode_frame_construction(
                    pCtx,
                    &mut partial.entry,
                    sps_ref,
                    partial.last_nal_header_ext.bIdrFlag,
                    partial.mb_eced_num,
                    partial.mb_eced_prop_num,
                    partial.slice_recon_damaged,
                    ppDst,
                    pDstInfo,
                )
            } else {
                let mut ec_ran = false;
                let ec_disabled = EcSnapshot::default();
                pCtx.inline_worker.finalize_frame_into(
                    partial.pic_writer,
                    &ec_disabled,
                    ec_mb_w,
                    ec_mb_h,
                    false,
                    false,
                    &mut partial.total_mb_rec,
                    &mut partial.mb_eced_num,
                    &mut pCtx.iErrorCode,
                    &mut ec_ran,
                );
                decode_frame_construction(
                    pCtx,
                    &mut partial.entry,
                    sps_ref,
                    partial.last_nal_header_ext.bIdrFlag,
                    partial.mb_eced_num,
                    partial.mb_eced_prop_num,
                    partial.slice_recon_damaged,
                    ppDst,
                    pDstInfo,
                )
            };
            if dfc_ret != ERR_NONE {
                if partial.last_nal_header_ext.sNalUnitHeader.uiNalRefIdc > 0
                    && partial.last_nal_header_ext.uiTemporalId == 0
                {
                    pCtx.iErrorCode |= dsNoParamSets;
                } else {
                    pCtx.iErrorCode |= dsBitstreamError;
                }
                pCtx.inline_partial = None;
                return false;
            }
        }
        if !pCtx.pParam.bParseOnly && pCtx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
            let bStartNalIsRef = cur_au(&mut pCtx.access_unit)
                .and_then(|au| au.node(au.uiStartPos as usize))
                .is_some_and(|nal| nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc > 0);
            if bStartNalIsRef {
                let info = &mut pCtx.pLastDecPicInfo;
                info.iPrevFrameNum = info.sLastSliceHeader.iFrameNum;
            }
            let info = &mut pCtx.pLastDecPicInfo;
            FinishPictureOrderCount(info);
            if info.bLastHasMmco5 {
                info.iPrevFrameNum = 0;
            }
        } else if pCtx.pParam.bParseOnly {
            let bStartNalIsRef = cur_au(&mut pCtx.access_unit)
                .and_then(|au| au.node(au.uiStartPos as usize))
                .is_some_and(|nal| nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc > 0);
            if bStartNalIsRef {
                let info = &mut pCtx.pLastDecPicInfo;
                info.iPrevFrameNum = info.sLastSliceHeader.iFrameNum;
            }
            let info = &mut pCtx.pLastDecPicInfo;
            FinishPictureOrderCount(info);
            if info.bLastHasMmco5 {
                info.iPrevFrameNum = 0;
            }
        }
        pCtx.last_frame_dpb_snapshot = capture_frame_dpb_snapshot(pCtx);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::nalu::SNalUnit;
    use crate::safe::mb_grid::LIST_COUNT;

    /// `safe/mb_grid.rs` declares its own `LIST_COUNT`; this is the one place it and
    /// `decoder_context::LIST_A` are both in scope, so the identity is checked here.
    #[test]
    fn mb_grid_list_count_matches_list_a() {
        assert_eq!(LIST_COUNT, LIST_A);
        let g = MbGrid::new(MbDims::new(2, 2));
        assert_eq!(g.mvd.len(), LIST_A);
    }

    /// The grid is fully sized and every other field reads zero.
    #[test]
    fn for_grid_constructs_a_layer_whose_grid_is_valid_and_whose_rest_is_zero() {
        {
            let dims = MbDims::new(5, 3);
            let layer = DqLayerState::for_grid(dims);

            assert_eq!(layer.grid.dims(), dims);
            assert_eq!(layer.grid.slice_idc.as_slice().len(), dims.count());
            assert!(
                layer
                    .grid
                    .nzc
                    .as_slice()
                    .iter()
                    .all(|mb| mb.iter().all(|&c| c == 0))
            );

            assert_eq!(layer.iMbWidth, 0);
            assert_eq!(layer.iMbHeight, 0);
            assert!(!layer.bUseWeightPredictionFlag);
        }
    }

    /// The grid is sized from the allocation's dimensions; the layer's
    /// `iMbWidth`/`iMbHeight` are the current slice's.
    #[test]
    fn the_grid_outlives_a_narrower_slice() {
        {
            let mut layer = DqLayerState::for_grid(MbDims::from_pixels(1920, 1080));
            assert_eq!(layer.grid.dims().count(), 120 * 68);
            // a stream decoding below the negotiated maximum
            layer.iMbWidth = 11;
            layer.iMbHeight = 9;
            assert_eq!(
                layer.grid.slice_idc.as_slice().len(),
                120 * 68,
                "the grid is the allocation's, not the slice's"
            );
        }
    }

    #[test]
    fn test_update_dec_stat_null_layer() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        update_dec_stat_from_qp_stats(&mut ctx.pDecoderStatistics, false, false, None, true, false);
        assert_eq!(ctx.pDecoderStatistics.uiDecodedFrameCount, 0);
    }

    #[test]
    fn test_update_dec_stat_freezing() {
        {
            {
                let mut stat = SDecoderStatistics::default();
                UpdateDecStatFreezingInfo(true, &mut stat);
                assert_eq!(stat.uiFreezingIDRNum, 1);
                assert_eq!(stat.uiFreezingNonIDRNum, 0);
                UpdateDecStatFreezingInfo(false, &mut stat);
                assert_eq!(stat.uiFreezingNonIDRNum, 1);
            }
        }
    }

    #[test]
    fn test_reset_dec_stat_nums() {
        {
            {
                let mut stat = SDecoderStatistics::default();
                stat.uiWidth = 1920;
                stat.uiHeight = 1080;
                stat.iAvgLumaQp = 26;
                stat.uiProfile = 66;
                stat.uiLevel = 31;
                stat.uiDecodedFrameCount = 100;
                stat.uiIDRCorrectNum = 5;
                ResetDecStatNums(&mut stat);
                assert_eq!(stat.uiWidth, 1920);
                assert_eq!(stat.uiHeight, 1080);
                assert_eq!(stat.iAvgLumaQp, 26);
                assert_eq!(stat.uiProfile, 66);
                assert_eq!(stat.uiLevel, 31);
                assert_eq!(stat.uiDecodedFrameCount, 0);
                assert_eq!(stat.uiIDRCorrectNum, 0);
            }
        }
    }

    fn make_test_dpb_entry(frame_id: u64, poc: i32) -> DpbEntry {
        let mut pic =
            crate::decoder::progressive_pic::ProgressivePic::try_new(16, 16).expect("test pic");
        let (pw, pr) =
            crate::decoder::progressive_pic::ProgressivePic::open(&mut pic, frame_id, true)
                .expect("open");
        pw.finish();
        let mut e = DpbEntry::from_reader(pr);
        e.frame_id = frame_id;
        e.frame_poc = poc;
        e
    }

    #[test]
    fn test_inline_delegation_stubs_null_layer() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let pCtx = &mut *ctx;
        assert_eq!(WelsInitRefList(pCtx, None, 0), ERR_NONE);
        assert_eq!(WelsInitBSliceRefList(pCtx, None, 0), ERR_NONE);
        assert_eq!(
            WelsReorderRefList(pCtx, None, None, 0),
            ERR_INFO_INVALID_PTR
        );
        assert_eq!(WelsReorderRefList2(pCtx, None, None), ERR_INFO_INVALID_PTR);
        let mut entry = make_test_dpb_entry(1, 0);
        assert_eq!(
            WelsMarkAsRef(
                pCtx,
                &mut entry,
                &SRefPicMarking::default(),
                &SNalUnitHeaderExt::default(),
                None
            ),
            ERR_NONE
        );
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        WelsResetRefPic(pCtx);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 0);
    }

    #[test]
    fn test_decoder_open_end_and_init_static_memory_state_flags() {
        {
            {
                let mut ctx = SWelsDecoderContext::new_boxed();
                assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);
                assert!(ctx.bParamSetsLostFlag);
                assert!(ctx.bNewSeqBegin);
                assert!(ctx.bPrintFrameErrorTraceFlag);
                assert_eq!(ctx.iIgnoredErrorInfoPacketCount, 0);
                assert!(ctx.bFrameFinish);
                assert_eq!(ctx.iSeqNum, 0);

                WelsEndDecoder(&mut ctx);
                assert!(!ctx.bParamSetsLostFlag);
                assert!(!ctx.bNewSeqBegin);
                assert!(!ctx.bPrintFrameErrorTraceFlag);
                assert!(!ctx.bFrameFinish);
            }
        }
    }

    #[test]
    fn test_chapter_7_frame_finalization() {
        {
            {
                let mut ppDst = [std::ptr::null(); 3];
                let mut dst_info = SBufferInfo::default();
                assert!(!CheckAndFinishLastPic(
                    &mut SWelsDecoderContext::new_boxed(),
                    &mut ppDst,
                    &mut dst_info
                ));
                WelsDecodeAccessUnitEnd(&mut SWelsDecoderContext::new_boxed());

                let mut stat = SDecoderStatistics::default();
                let mut sps = SSps::default();
                sps.iSpsId = 3;
                sps.uiProfileIdc = 66;
                sps.uiLevelIdc = 31;
                let mut pps = SPps::default();
                pps.iPpsId = 5;

                UpdateDecoderStatisticsForActiveParaset(Some(&mut stat), Some(&sps), Some(&pps));
                assert_eq!(stat.iCurrentActiveSpsId, 3);
                assert_eq!(stat.iCurrentActivePpsId, 5);
                assert_eq!(stat.uiProfile, 66);
                assert_eq!(stat.uiLevel, 31);
            }
        }
    }

    /// `ResetCurrentAccessUnit`'s rotation moves the access unit's slots, so the node
    /// indices naming the current slice header have to move with it. Without the remap
    /// the index keeps naming slot 0, which the rotation has just filled with the next
    /// access unit's NAL, and readers get a slice header one access unit ahead of the
    /// picture it describes.
    ///
    /// The shape here is one decoded slice at slot 0, the successor AU's already-parsed
    /// NAL at slot 1, `uiActualUnitsNum` 1 and `uiAvailUnitsNum` 2.
    #[test]
    fn the_au_rotation_carries_the_two_node_indices_with_it() {
        use crate::decoder::decoder_context::slice_header_of;

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.access_unit = Some(SAccessUnit::with_nodes(4));
        {
            let au = cur_au(&mut ctx.access_unit).unwrap();
            let decoded = &mut au
                .node_mut(0)
                .unwrap()
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader;
            decoded.eSliceType = B_SLICE;
            decoded.iPicOrderCntLsb = 41;
            let successor = &mut au
                .node_mut(1)
                .unwrap()
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader;
            successor.eSliceType = P_SLICE;
            successor.iPicOrderCntLsb = 99;
            au.uiActualUnitsNum = 1;
            au.uiAvailUnitsNum = 2;
        }
        ctx.slice_hdr_nal = Some(0);

        ResetCurrentAccessUnit(&mut ctx);

        assert_eq!(
            slice_header_of(&ctx).map(|sh| (sh.eSliceType, sh.iPicOrderCntLsb)),
            Some((B_SLICE, 41)),
            "the decoded slice's header, not the successor AU's"
        );
        assert_eq!(ctx.slice_hdr_nal, Some(1), "the index followed its node");
        assert_eq!(
            cur_au(&mut ctx.access_unit)
                .and_then(|au| au.node(0))
                .map(|n| n
                    .sNalData
                    .sVclNal
                    .sSliceHeaderExt
                    .sSliceHeader
                    .iPicOrderCntLsb),
            Some(99),
            "slot 0 is the successor's, which is the point of the rotation"
        );
    }

    /// The same rule for [`ForceResetCurrentAccessUnit`], the error path's rotation,
    /// driven from `uiEndPos` instead of `uiActualUnitsNum`.
    #[test]
    fn the_error_path_rotation_carries_them_too() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.access_unit = Some(SAccessUnit::with_nodes(4));
        {
            let au = cur_au(&mut ctx.access_unit).unwrap();
            au.node_mut(0).unwrap().uiTimeStamp = 10;
            au.node_mut(2).unwrap().uiTimeStamp = 12;
            au.uiEndPos = 1;
            au.uiAvailUnitsNum = 3;
        }
        ctx.slice_hdr_nal = Some(0);

        let SWelsDecoderContext {
            access_unit,
            slice_hdr_nal,
            ..
        } = &mut *ctx;
        ForceResetCurrentAccessUnit(cur_au(access_unit).unwrap(), slice_hdr_nal);

        // The one swap is (2, 0): `uiSucAuIdx` starts at `uiEndPos + 1` = 2 and
        // `uiCurAuIdx` at 0, and the loop stops at `uiAvailUnitsNum` = 3.
        assert_eq!(ctx.slice_hdr_nal, Some(2));
        assert_eq!(
            cur_au(&mut ctx.access_unit)
                .and_then(|au| au.node(0))
                .map(|n| n.uiTimeStamp),
            Some(12)
        );
    }

    /// `AllocPicBuffOnNewSeqBegin` takes the active SPS, or else the first initialized
    /// entry of `sSpsBuffer`. `WelsDecodeInitAccessUnitStart` writes `active_sps` from
    /// the start NAL's slice header before it runs, so in decoding the first arm is
    /// always taken; this exercises the fallback scan directly.
    #[test]
    fn the_fallback_scan_takes_the_first_initialized_sps() {
        use crate::decoder::decoder_context::SpsRef;

        let mut ctx = SWelsDecoderContext::new_boxed();
        assert!(
            ctx.active_sps.is_none(),
            "the context is born with no active SPS"
        );

        // Entries 0 and 1 are the zeroed buffer; 2 is the first one a `ParseSps` has
        // filled. `uiTotalMbCount > 0` is the initialized test.
        {
            let sps2 = ctx.sSpsPpsCtx.sps_mut(2);
            sps2.iSpsId = 2;
            sps2.iMbWidth = 5;
            sps2.iMbHeight = 3;
            sps2.uiTotalMbCount = 15;
            // A later entry, to show the scan stops at the first rather than the last.
            let sps7 = ctx.sSpsPpsCtx.sps_mut(7);
            sps7.iSpsId = 7;
            sps7.uiTotalMbCount = 99;
        }

        // `CreatePicBuff` returns `None` on a bare context with zero dimensions, so
        // `SyncPictureResolutionExt` returns 1 at its own guard — after the scan has run
        // and stored its answer, the step under test.
        let _ = AllocPicBuffOnNewSeqBegin(&mut ctx);
        assert_eq!(
            ctx.active_sps,
            Some(SpsRef {
                id: 2,
                subset: false
            })
        );

        // With nothing initialized the scan finds nothing.
        let mut empty = SWelsDecoderContext::new_boxed();
        assert_eq!(AllocPicBuffOnNewSeqBegin(&mut empty), ERR_INFO_INVALID_PTR);
        assert!(empty.active_sps.is_none());
    }

    #[test]
    fn test_parse_slice_header_syntaxs_no_access_unit() {
        {
            {
                // No access unit in flight, so no NAL to read a header out of.
                let mut cursor = BsCursor::default();
                let mut ctx = SWelsDecoderContext::new_boxed();
                let res = ParseSliceHeaderSyntaxs(&mut ctx, 0, &mut cursor, false);
                assert_eq!(res, ERR_INFO_INVALID_PTR);
            }
        }
    }

    #[test]
    fn test_raw_data_wrap_is_clean() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        assert!(raw_data_wrap_is_clean(&ctx, 64), "no access unit is clean");

        let mut au = SAccessUnit::with_nodes(4);
        au.uiAvailUnitsNum = 0;
        ctx.access_unit = Some(au);
        assert!(raw_data_wrap_is_clean(&ctx, 64), "0 avail units is clean");

        let au = ctx.access_unit.as_mut().unwrap();
        au.uiAvailUnitsNum = 1;
        let buf = [0xffu8; 32];
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.start = 8;
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.cursor = BsCursor::init(&buf, 128).unwrap();

        // Wrap would overwrite bytes [0..16], which includes start = 8: dirty
        assert!(!raw_data_wrap_is_clean(&ctx, 16));
        // Wrap with new_bytes <= 8: start = 8 is not overwritten: clean
        assert!(raw_data_wrap_is_clean(&ctx, 8));
        assert!(raw_data_wrap_is_clean(&ctx, 4));
    }

    #[test]
    fn test_wels_decode_bs_rejects_wrap_into_queued_slice() {
        // C++ test: DecoderParseSyntaxTest.WelsDecodeBsRejectsWrapIntoQueuedSlice
        let mut ctx = SWelsDecoderContext::new_boxed();
        WelsInitStaticMemory(&mut ctx);
        assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);

        let mut au = SAccessUnit::with_nodes(4);
        let buf = [0x42u8; 16];
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.start = 8;
        au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.cursor = BsCursor::init(&buf, 128).unwrap();
        au.uiAvailUnitsNum = 1;
        ctx.access_unit = Some(au);

        // Position write cursor near the buffer end to force a wrap
        let mut raw = RawDataBuffer::try_new_zeroed(64).unwrap();
        let mut filler = [0u8; 62];
        filler[8..16].copy_from_slice(&[0x5a; 8]);
        raw.append_raw(&filler);
        ctx.sRawData = raw;

        let k_filler: [u8; 16] = [0, 0, 0, 1, 0x0c, 0x80, 0, 0, 0, 1, 0x0c, 0x80, 0, 0, 0, 1];
        let mut dst = [std::ptr::null(); 3];
        let mut dst_info = SBufferInfo::default();
        let ret = WelsDecodeBs(
            &mut ctx,
            &k_filler,
            k_filler.len() as i32,
            &mut dst,
            &mut dst_info,
            std::ptr::null_mut(),
        );

        assert_ne!(ret & dsOutOfMemory, 0);
        // The queued slice reader start offset and its bytes in sRawData were not overwritten
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.nal_units[0].sNalData.sVclNal.sSliceBitsRead.start, 8);
        assert_eq!(&ctx.sRawData.window_from(8)[..8], &[0x5a; 8]);
    }

    #[test]
    fn test_reset_current_access_unit_bounds_guards() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut au = SAccessUnit::with_nodes(4);

        // Case 1: kuiActualNum > kuiAvailNum (counter mismatch)
        au.uiActualUnitsNum = 5;
        au.uiAvailUnitsNum = 3;
        ctx.access_unit = Some(au);
        ctx.bAuReadyFlag = true;

        ResetCurrentAccessUnit(&mut ctx);
        assert!(!ctx.bAuReadyFlag);
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.uiActualUnitsNum, 0);
        assert_eq!(au.uiAvailUnitsNum, 0);

        // Case 2: kuiAvailNum > nal_units.len() (capacity overflow)
        let mut au = SAccessUnit::with_nodes(4);
        au.uiActualUnitsNum = 2;
        au.uiAvailUnitsNum = 10; // > 4
        ctx.access_unit = Some(au);

        ResetCurrentAccessUnit(&mut ctx);
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.uiActualUnitsNum, 0);
        assert_eq!(au.uiAvailUnitsNum, 0);

        // Case 3: normal in-bounds swap
        let mut au = SAccessUnit::with_nodes(4);
        au.nal_units[0].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 1;
        au.nal_units[1].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 2;
        au.nal_units[2].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 3;
        au.uiActualUnitsNum = 1;
        au.uiAvailUnitsNum = 3; // left = 2, total = 3 <= 4
        ctx.access_unit = Some(au);

        ResetCurrentAccessUnit(&mut ctx);
        let au = ctx.access_unit.as_ref().unwrap();
        assert_eq!(au.uiActualUnitsNum, 2);
        assert_eq!(au.uiAvailUnitsNum, 2);
        // Node 1 swapped to 0 (idc 2), Node 2 swapped to 1 (idc 3)
        assert_eq!(au.nal_units[0].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc, 2);
        assert_eq!(au.nal_units[1].sNalHeaderExt.sNalUnitHeader.uiNalRefIdc, 3);
    }

    #[test]
    fn test_alloc_pic_buff_uses_max_layer_resolution() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        // Base layer SPS 0: 1x1 MB (16x16)
        {
            let sps0 = ctx.sSpsPpsCtx.sps_mut(0);
            sps0.iSpsId = 0;
            sps0.iMbWidth = 1;
            sps0.iMbHeight = 1;
            sps0.uiTotalMbCount = 1;
        }
        ctx.sSpsPpsCtx.bSpsAvailFlags[0] = true;

        // Spatial enhancement Subset SPS 0: 4x3 MB (64x48)
        {
            let sub0 = ctx.sSpsPpsCtx.subset_sps_mut(0);
            sub0.sSps.iSpsId = 0;
            sub0.sSps.iMbWidth = 4;
            sub0.sSps.iMbHeight = 3;
            sub0.sSps.uiTotalMbCount = 12;
        }
        ctx.sSpsPpsCtx.bSubspsAvailFlags[0] = true;

        ctx.active_sps = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.sSpsPpsCtx.pActiveLayerSps[0] = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.sSpsPpsCtx.pActiveLayerSps[1] = Some(SpsRef {
            id: 0,
            subset: true,
        });

        assert_eq!(AllocPicBuffOnNewSeqBegin(&mut ctx), ERR_NONE);
        assert_eq!(ctx.iImgWidthInPixel, 64);
        assert_eq!(ctx.iImgHeightInPixel, 48);
        let dq = &ctx.inline_worker.dq;
        assert_eq!(dq.grid.dims().mb_width(), 4);
        assert_eq!(dq.grid.dims().mb_height(), 3);
    }

    #[test]
    fn test_derive_poc_type_0_wrap_min_field_and_mmco5() {
        let mut sps = SSps::default();
        sps.uiPocType = 0;
        sps.iLog2MaxPocLsb = 4; // MaxPicOrderCntLsb = 16
        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();
        let mut sh = SSliceHeader::default();

        // IDR: POC = 0.
        sh.iPicOrderCntLsb = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, true, 3, &mut info),
            (0, 0, 0)
        );
        FinishPictureOrderCount(&mut info);

        // Step within MaxPicOrderCntLsb / 2 (8): ref frame at lsb = 6 => poc = 6.
        sh.iPicOrderCntLsb = 6;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (6, 6, 6)
        );
        FinishPictureOrderCount(&mut info);

        // Ref frame at lsb = 12, negative delta_bottom = -1 => top = 12, bottom = 11, frame = 11.
        sh.iPicOrderCntLsb = 12;
        sh.iDeltaPicOrderCntBottom = -1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (12, 11, 11)
        );
        FinishPictureOrderCount(&mut info);
        sh.iDeltaPicOrderCntBottom = 0;

        // Forward wrap across 16: prev_lsb = 12, poc_lsb = 2 => diff = 10 >= 8 => msb = 16, poc = 18.
        // Non-ref picture does NOT update prev_lsb / prev_msb.
        sh.iPicOrderCntLsb = 2;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (18, 18, 18)
        );
        FinishPictureOrderCount(&mut info);
        assert_eq!(
            (info.iPrevPicOrderCntMsb, info.iPrevPicOrderCntLsb),
            (0, 12)
        );

        // Commit the wrap on a ref picture at lsb = 2 => msb = 16, poc = 18.
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (18, 18, 18)
        );
        FinishPictureOrderCount(&mut info);
        assert_eq!(
            (info.iPrevPicOrderCntMsb, info.iPrevPicOrderCntLsb),
            (16, 2)
        );

        // Backward wrap: prev_lsb = 2, poc_lsb = 14 => (14 - 2) = 12 > 8 => msb = 0, poc = 14.
        sh.iPicOrderCntLsb = 14;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (14, 14, 14)
        );
        FinishPictureOrderCount(&mut info);

        // Ref picture at lsb = 6 with MMCO 5 => during decode poc = 22, after MMCO 5 prev resets to (0, 0).
        sh.iPicOrderCntLsb = 6;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (22, 22, 22)
        );
        info.bLastHasMmco5 = true;
        FinishPictureOrderCount(&mut info);
        info.bLastHasMmco5 = false;
        assert_eq!((info.iPrevPicOrderCntMsb, info.iPrevPicOrderCntLsb), (0, 0));

        // Non-ref B picture right after MMCO 5 at lsb = 14 => wraps below 0 to -2, and
        // preserves bPrevRefHasMmco5 for the next picture.
        sh.iPicOrderCntLsb = 14;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (-2, -2, -2)
        );
        FinishPictureOrderCount(&mut info);
        assert!(info.bPrevRefHasMmco5);
    }

    #[test]
    fn test_derive_poc_type_1_large_offsets_wrap_and_mmco5() {
        let mut sps = SSps::default();
        sps.uiPocType = 1;
        sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        sps.iNumRefFramesInPocCycle = 2;
        sps.iOffsetForRefFrame[0] = 300; // > i8::MAX
        sps.iOffsetForRefFrame[1] = 500; // cycle delta = 800
        sps.iOffsetForNonRefPic = -150;
        sps.iOffsetForTopToBottomField = 1;

        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();
        let mut sh = SSliceHeader::default();

        // IDR (frame_num = 0): expected = 0 => top = 0, bottom = 1, frame = 0.
        sh.iFrameNum = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, true, 3, &mut info),
            (0, 1, 0)
        );
        FinishPictureOrderCount(&mut info);

        // Ref frame_num = 1: abs_fn = 1 => cycle 0, idx 0 => expected = 300.
        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (300, 301, 300)
        );
        FinishPictureOrderCount(&mut info);

        // Non-ref B at frame_num = 2: abs_fn = 2 - 1 = 1 => expected = 300 + (-150) = 150.
        sh.iFrameNum = 2;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (150, 151, 150)
        );
        FinishPictureOrderCount(&mut info);

        // Jump to frame_num = 15 (ref), then wrap to frame_num = 1 (ref => abs_fn = 17):
        // (17 - 1) / 2 = 8 cycles * 800 + offset[0] (300) = 6700.
        sh.iFrameNum = 15;
        let _ = DerivePictureOrderCount(&sps, &sh, false, 2, &mut info);
        FinishPictureOrderCount(&mut info);

        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (6700, 6701, 6700)
        );
        // Apply MMCO 5 on this picture => resets FrameNumOffset and prevFrameNum to 0.
        info.bLastHasMmco5 = true;
        FinishPictureOrderCount(&mut info);
        info.bLastHasMmco5 = false;

        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (300, 301, 300)
        );
    }

    #[test]
    fn test_derive_poc_type_2_wrap_and_mmco5() {
        let mut sps = SSps::default();
        sps.uiPocType = 2;
        sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();
        let mut sh = SSliceHeader::default();

        // IDR: tempPicOrderCnt = 0.
        sh.iFrameNum = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, true, 3, &mut info),
            (0, 0, 0)
        );
        FinishPictureOrderCount(&mut info);

        // Non-ref frame_num = 1 => 2*(0 + 1) - 1 = 1.
        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 0, &mut info),
            (1, 1, 1)
        );
        FinishPictureOrderCount(&mut info);

        // Ref frame_num = 15 => 2*15 = 30.
        sh.iFrameNum = 15;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (30, 30, 30)
        );
        FinishPictureOrderCount(&mut info);

        // Wrap to ref frame_num = 0 => FrameNumOffset = 16 => 2*(16 + 0) = 32.
        sh.iFrameNum = 0;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (32, 32, 32)
        );
        info.bLastHasMmco5 = true;
        FinishPictureOrderCount(&mut info);
        info.bLastHasMmco5 = false;

        // After MMCO 5, ref frame_num = 1 => FrameNumOffset = 0 => 2*(0 + 1) = 2.
        sh.iFrameNum = 1;
        assert_eq!(
            DerivePictureOrderCount(&sps, &sh, false, 2, &mut info),
            (2, 2, 2)
        );
    }

    #[test]
    fn test_needs_picture_reordering_admits_poc_type_1() {
        let mut sps = SSps::default();
        sps.uiProfileIdc = 100; // High
        sps.uiPocType = 0;
        assert!(NeedsPictureReordering(&sps));

        sps.uiPocType = 1;
        assert!(NeedsPictureReordering(&sps));

        sps.uiPocType = 2;
        assert!(!NeedsPictureReordering(&sps));

        sps.uiPocType = 1;
        sps.uiProfileIdc = 66; // Baseline
        assert!(!NeedsPictureReordering(&sps));
    }

    #[test]
    fn test_temporal_scaling_and_implicit_weights_do_not_overflow_on_wide_pocs() {
        let ref0 = make_test_dpb_entry(1, i32::MIN + 10);
        let ref1 = make_test_dpb_entry(2, i32::MAX - 10);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.sRefPic.pRefList[LIST_0][0] = Some(ref0);
        ctx.sRefPic.pRefList[LIST_1][0] = Some(ref1);
        ctx.sRefPic.uiRefCount = [1, 1];

        let mut sh = SSliceHeader::default();
        sh.pps_id = Some(0);
        sh.iDirectSpatialMvPredFlag = 0;
        sh.uiRefCount = [1, 1];
        sh.iPicOrderCnt = 100; // `100 - (i32::MIN + 10)` exceeds `i32::MAX`

        let mut bindings = SliceRefBindings::default();
        bindings.use_weighted_bipred = true;
        bindings.pred_weight_table = Some(SPredWeightTable::default());

        compute_colocated_temporal_scaling(&ctx.sRefPic, &sh, &mut bindings);
        assert_eq!(bindings.mv_scale_l0[0], 256);

        create_implicit_weight_table(&ctx.sRefPic, 2, &sh, &mut bindings);
        assert_eq!(
            bindings.pred_weight_table.as_ref().unwrap().iImplicitWeight[0][0],
            0
        );
    }

    #[test]
    fn test_derive_poc_clamps_above_reordering_empty_slot_sentinel() {
        let mut info = crate::decoder::decoder_context::SWelsLastDecPicInfo::default();

        // POC type 0: IDR with `delta_pic_order_cnt_bottom == IMinInt32` must not land on `IMinInt32`.
        let mut sps0 = SSps::default();
        sps0.uiPocType = 0;
        sps0.iLog2MaxPocLsb = 4;
        let mut sh0 = SSliceHeader::default();
        sh0.iDeltaPicOrderCntBottom = IMinInt32;
        let (top0, bottom0, poc0) = DerivePictureOrderCount(&sps0, &sh0, true, 3, &mut info);
        assert_eq!((top0, bottom0, poc0), (0, IMinInt32 + 1, IMinInt32 + 1));
        assert!(poc0 > IMinInt32);

        // POC type 1: saturating negative sum below `i32::MIN` must stay `> IMinInt32`
        // so `ReorderQueue` always receives POCs strictly above the sentinel bound.
        let mut sps1 = SSps::default();
        sps1.uiPocType = 1;
        sps1.uiLog2MaxFrameNum = 4;
        sps1.iOffsetForNonRefPic = i32::MIN;
        let mut sh1 = SSliceHeader::default();
        sh1.iDeltaPicOrderCnt = [-100, -100];
        let (top1, bottom1, poc1) = DerivePictureOrderCount(&sps1, &sh1, false, 0, &mut info);
        assert_eq!(
            (top1, bottom1, poc1),
            (IMinInt32 + 1, IMinInt32 + 1, IMinInt32 + 1)
        );
        assert!(poc1 > IMinInt32);
    }

    #[test]
    fn test_reused_prefetched_pdec_derives_poc_fills_gaps_and_reprefetches_claimed_slot() {
        let mut pool = ProgressivePicPool::try_new(false, 4, 16, 16).unwrap();

        let mut ctx = SWelsDecoderContext::new_boxed();
        let (pw0, reader0) = pool.acquire(true).unwrap();
        pw0.finish();
        ctx.pPicBuff = Some(Box::new(pool));
        ctx.pParam.bParseOnly = true;
        ctx.pParam.eEcActiveIdc = ERROR_CON_DISABLE;
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;
        ctx.active_pps = Some(0);
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.iSpsId = 0;
            sps.uiPocType = 2;
            sps.uiLog2MaxFrameNum = 4;
            sps.bGapsInFrameNumValueAllowedFlag = true;
            sps.iNumRefFrames = 3;
            sps.iMbWidth = 1;
            sps.iMbHeight = 1;
            sps.uiTotalMbCount = 1;
        }
        ctx.sSpsPpsCtx.bSpsAvailFlags[0] = true;
        ctx.sSpsPpsCtx.pps_mut(0).iPpsId = 0;
        ctx.sSpsPpsCtx.bPpsAvailFlags[0] = true;

        // Seed `reader0` as short-term reference `frame_num == 0`.
        let mut e0 = DpbEntry::from_reader(reader0);
        e0.frame_num = 0;
        e0.frame_poc = 0;
        crate::decoder::manage_dec_ref::AddShortTermToList(&mut ctx, e0);
        ctx.pLastDecPicInfo.iPrevFrameNum = 0;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 0;
        // Simulate an aborted picture that left `iTotalNumMbRec == 0` and a stale `iCurFramePoc`.
        ctx.iTotalNumMbRec = 0;
        ctx.pLastDecPicInfo.iCurFramePoc = 999;
        ctx.inline_worker.ensure_dims(MbDims::new(1, 1));

        let mut au = Box::new(SAccessUnit::default());
        let mut nal = SNalUnit::default();
        nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType = NAL_UNIT_CODED_SLICE;
        nal.sNalHeaderExt.sNalUnitHeader.uiNalRefIdc = 2;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref = sps_ref;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.pps_id = Some(0);
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.iFrameNum = 3;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.iMbWidth = 1;
        nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.iMbHeight = 1;
        au.nal_units.push(Box::new(nal));
        au.uiAvailUnitsNum = 1;
        au.uiStartPos = 0;
        au.uiEndPos = 0;
        ctx.access_unit = Some(au);

        let mut dst = [std::ptr::null(); 3];
        let mut dst_info = SBufferInfo::default();
        let _ = DecodeCurrentAccessUnit(&mut ctx, &mut dst, &mut dst_info);

        // Missing frames 1 and 2 must be generated into DPB with POCs 2 and 4,
        // and the incoming frame 3 must derive POC 6 (not stale 999).
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 3);
        let gap2 = ctx.sRefPic.pShortRefList[LIST_0][0].as_ref().unwrap();
        let gap1 = ctx.sRefPic.pShortRefList[LIST_0][1].as_ref().unwrap();
        assert_eq!(gap1.frame_num, 1);
        assert_eq!(gap1.frame_poc, 2);
        assert_eq!(gap2.frame_num, 2);
        assert_eq!(gap2.frame_poc, 4);
        assert_eq!(ctx.pLastDecPicInfo.iCurFramePoc, 6);
    }

    #[test]
    fn slice_header_and_mmco_extreme_values_do_not_overflow() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.uiLog2MaxFrameNum = 4;
            sps.uiPocType = 2;
            sps.iNumRefFrames = 4;
            sps.iMbWidth = 2;
            sps.iMbHeight = 2;
            sps.uiTotalMbCount = 4;
            sps.bFrameMbsOnlyFlag = true;
        }
        ctx.sSpsPpsCtx.bSpsAvailFlags[0] = true;
        {
            let pps = ctx.sSpsPpsCtx.pps_mut(0);
            pps.iPicInitQp = 26;
            pps.bDeblockingFilterControlPresentFlag = true;
        }
        ctx.sSpsPpsCtx.bPpsAvailFlags[0] = true;

        use crate::decoder::bit_stream::TestBitWriter;

        let mut parse_i = |qp_delta: i32, alpha_div2: i32, beta_div2: i32| -> i32 {
            let mut bs = TestBitWriter::new();
            bs.write_ue(0); // first_mb_in_slice
            bs.write_ue(2); // slice_type = I
            bs.write_ue(0); // pps_id
            bs.write_bits(4, 0); // frame_num
            bs.write_ue(0); // idr_pic_id
            bs.write_bits(2, 0); // no_output_of_prior_pics, long_term_ref
            bs.write_se(qp_delta);
            bs.write_ue(0); // disable_deblocking_filter_idc
            bs.write_se(alpha_div2);
            bs.write_se(beta_div2);
            bs.write_bit(1);
            let mut cur = bs.into_cursor(&mut ctx.sRawData);
            let (mut ext, mut hdr) = (SSliceHeaderExt::default(), SNalUnitHeaderExt::default());
            hdr.sNalUnitHeader.eNalUnitType = NAL_UNIT_CODED_SLICE_IDR;
            hdr.sNalUnitHeader.uiNalRefIdc = 3;
            hdr.bIdrFlag = true;
            parse_slice_header_into(&mut ctx, 0, &mut cur, false, &mut ext, &mut hdr)
        };

        // `iPicInitQp + iSliceQpDelta` and `slice_{alpha_c0,beta}_offset_div2` validate before
        // computing instead of overflowing or wrapping back into range.
        assert_eq!(
            parse_i(i32::MAX, 0, 0),
            GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_QP)
        );
        for bad in [-i32::MAX, -1_073_741_825, -7, 7, 1_073_741_824, i32::MAX] {
            assert_eq!(
                parse_i(0, bad, 0),
                GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2
                )
            );
            assert_eq!(
                parse_i(0, 0, bad),
                GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2
                )
            );
        }

        // Same validate-before-scale check for SVC inter-layer deblocking offsets.
        {
            let subset = ctx.sSpsPpsCtx.subset_sps_mut(0);
            subset.sSps.uiLog2MaxFrameNum = 4;
            subset.sSps.uiPocType = 2;
            subset.sSps.iNumRefFrames = 4;
            subset.sSps.iMbWidth = 2;
            subset.sSps.iMbHeight = 2;
            subset.sSps.uiTotalMbCount = 4;
            subset.sSps.bFrameMbsOnlyFlag = true;
            subset.sSpsSvcExt.bInterLayerDeblockingFilterCtrlPresentFlag = true;
            subset.sSpsSvcExt.bSliceHeaderRestrictionFlag = true;
        }
        ctx.sSpsPpsCtx.bSubspsAvailFlags[0] = true;

        let mut parse_svc_ext = |il_alpha_div2: i32, il_beta_div2: i32| -> (i32, SSliceHeaderExt) {
            let mut bs = TestBitWriter::new();
            bs.write_ue(0); // first_mb_in_slice
            bs.write_ue(2); // slice_type = I
            bs.write_ue(0); // pps_id
            bs.write_bits(4, 0); // frame_num
            bs.write_ue(0); // idr_pic_id
            bs.write_bits(2, 0); // no_output_of_prior_pics, long_term_ref
            bs.write_se(0); // slice_qp_delta
            bs.write_ue(0); // disable_deblocking_filter_idc
            bs.write_se(0); // slice_alpha_c0_offset_div2
            bs.write_se(0); // slice_beta_offset_div2
            bs.write_ue(0); // ref_layer_dq_id
            bs.write_ue(0); // disable_inter_layer_deblocking_filter_idc
            bs.write_se(il_alpha_div2);
            bs.write_se(il_beta_div2);
            // constrained_intra_resampling, slice_skip, adaptive/default base/motion/residual flags
            bs.write_bits(8, 0);
            bs.write_bit(1);
            let mut cur = bs.into_cursor(&mut ctx.sRawData);
            let (mut ext, mut hdr) = (SSliceHeaderExt::default(), SNalUnitHeaderExt::default());
            hdr.sNalUnitHeader.eNalUnitType = NAL_UNIT_CODED_SLICE_EXT;
            hdr.sNalUnitHeader.uiNalRefIdc = 3;
            hdr.bIdrFlag = true;
            let ret = parse_slice_header_into(&mut ctx, 0, &mut cur, true, &mut ext, &mut hdr);
            (ret, ext)
        };
        for bad in [-i32::MAX, -1_073_741_825, -7, 7, 1_073_741_824, i32::MAX] {
            assert_eq!(
                parse_svc_ext(bad, 0).0,
                GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2
                )
            );
            assert_eq!(
                parse_svc_ext(0, bad).0,
                GENERATE_ERROR_NO(
                    ERR_LEVEL_SLICE_HEADER,
                    ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2
                )
            );
        }
        let (ret, ext) = parse_svc_ext(-6, 6);
        assert_eq!(
            (
                ret,
                ext.iInterLayerSliceAlphaC0Offset,
                ext.iInterLayerSliceBetaOffset
            ),
            (ERR_NONE, -12, 12)
        );

        let mut parse_mmco = |ops: &[(u32, u32)]| -> (i32, SSliceHeader) {
            let mut bs = TestBitWriter::new();
            bs.write_bit(1); // adaptive_ref_pic_marking_mode_flag
            for &(op, arg) in ops {
                bs.write_ue(op);
                bs.write_ue(arg);
            }
            bs.write_ue(MMCO_END);
            bs.write_bit(1);
            let mut cur = bs.into_cursor(&mut ctx.sRawData);
            let mut sh = SSliceHeader {
                iFrameNum: 3,
                ..Default::default()
            };
            let sps_ref = Some(SpsRef {
                id: 0,
                subset: false,
            });
            let ret = ParseDecRefPicMarking(&mut ctx, 0, &mut cur, &mut sh, sps_ref, false);
            (ret, sh)
        };

        // MMCO `difference_of_pic_nums_minus1` masks modulo `MaxFrameNum` (`16`, `iFrameNum = 3`):
        // `18 -> (3 - 3) & 15 = 0`, `i32::MAX -> (3 - 16) & 15 = 3`, `u32::MAX - 1 -> (3 - 15) & 15 = 4`.
        let (ret, sh) = parse_mmco(&[
            (MMCO_SHORT2UNUSED, 18),
            (MMCO_SHORT2UNUSED, i32::MAX as u32),
            (MMCO_SHORT2UNUSED, u32::MAX - 1),
        ]);
        assert_eq!(
            (
                ret,
                sh.sRefMarking.sMmcoRef[0].iShortFrameNum,
                sh.sRefMarking.sMmcoRef[1].iShortFrameNum,
                sh.sRefMarking.sMmcoRef[2].iShortFrameNum,
            ),
            (ERR_NONE, 0, 3, 4)
        );
        for bad in [0x8000_0000u32, u32::MAX - 1] {
            assert_eq!(
                parse_mmco(&[(MMCO_SET_MAX_LONG, bad)]).0,
                GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_INVALID_REF_MARKING)
            );
        }
        let (ret, sh) = parse_mmco(&[(MMCO_LONG, u32::MAX - 1)]);
        assert_eq!(
            (ret, sh.sRefMarking.sMmcoRef[0].iLongTermFrameIdx),
            (ERR_NONE, i32::MAX)
        );
    }

    fn init_replay_test_ctx() -> Box<SWelsDecoderContext> {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut param = SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = ERROR_CON_DISABLE;
        param.sVideoProperty.eVideoBsType =
            crate::api::codec_api::VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_SVC;
        ctx.pParam = param;
        WelsDecoderLastDecPicInfoDefaults(&mut ctx.pLastDecPicInfo);
        ctx.reorder_queue.reset();
        WelsDecoderDefaults(&mut ctx, None);
        WelsDecoderSpsPpsDefaults(&mut ctx.sSpsPpsCtx);
        assert_eq!(WelsInitStaticMemory(&mut ctx), 0);
        DecoderConfigParam(&mut ctx, &param);
        ctx
    }

    #[test]
    fn st_error_side_effects_sets_param_sets_lost_only_when_matching_st() {
        let mut dst_info = SBufferInfo::default();

        // Default Annex-B non-IDR under ERROR_CON_DISABLE: bParamSetsLostFlag stays false.
        let mut ctx = init_replay_test_ctx();
        ctx.bParamSetsLostFlag = false;
        ctx.iErrorCode = dsBitstreamError;
        assert_eq!(
            apply_st_error_and_stats_side_effects(&mut ctx, NAL_UNIT_CODED_SLICE, &mut dst_info),
            None
        );
        assert!(!ctx.bParamSetsLostFlag);

        // IDR under ERROR_CON_DISABLE: sets bParamSetsLostFlag.
        let mut ctx = init_replay_test_ctx();
        ctx.bParamSetsLostFlag = false;
        ctx.iErrorCode = dsBitstreamError;
        assert_eq!(
            apply_st_error_and_stats_side_effects(
                &mut ctx,
                NAL_UNIT_CODED_SLICE_IDR,
                &mut dst_info
            ),
            None
        );
        assert!(ctx.bParamSetsLostFlag);

        // Param-set NAL under ERROR_CON_DISABLE: sets bParamSetsLostFlag.
        let mut ctx = init_replay_test_ctx();
        ctx.bParamSetsLostFlag = false;
        ctx.iErrorCode = dsBitstreamError;
        assert_eq!(
            apply_st_error_and_stats_side_effects(&mut ctx, NAL_UNIT_SPS, &mut dst_info),
            None
        );
        assert!(ctx.bParamSetsLostFlag);

        // VIDEO_BITSTREAM_AVC non-IDR under ERROR_CON_DISABLE: sets bParamSetsLostFlag.
        let mut ctx = init_replay_test_ctx();
        ctx.bParamSetsLostFlag = false;
        ctx.eVideoType = crate::api::codec_api::VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_AVC;
        ctx.iErrorCode = dsBitstreamError;
        assert_eq!(
            apply_st_error_and_stats_side_effects(&mut ctx, NAL_UNIT_CODED_SLICE, &mut dst_info),
            None
        );
        assert!(ctx.bParamSetsLostFlag);

        // Concealed frame under EC: keeps bParamSetsLostFlag false, marks dsDataErrorConcealed.
        let mut ctx = init_replay_test_ctx();
        ctx.bParamSetsLostFlag = false;
        ctx.pParam.eEcActiveIdc = ERROR_CON_SLICE_COPY;
        ctx.iErrorCode = dsBitstreamError;
        ctx.iMbNum = 4;
        ctx.iMbEcedNum = 1;
        dst_info.iBufferStatus = 1;
        assert_eq!(
            apply_st_error_and_stats_side_effects(
                &mut ctx,
                NAL_UNIT_CODED_SLICE_IDR,
                &mut dst_info
            ),
            None
        );
        assert!(!ctx.bParamSetsLostFlag);
        assert_ne!(ctx.iErrorCode & dsDataErrorConcealed, 0);
        assert_eq!(ctx.pDecoderStatistics.uiDecodedFrameCount, 1);
    }

    #[test]
    fn decode_current_au_preserves_prior_slices_for_ec_on_later_slice_validation_error() {
        use crate::decoder::bit_stream::TestBitWriter;

        let mut ctx = init_replay_test_ctx();
        ctx.pParam.eEcActiveIdc = ERROR_CON_SLICE_COPY;
        ctx.pParam.sVideoProperty.eVideoBsType = crate::api::codec_api::VIDEO_BITSTREAM_DEFAULT;
        let param = ctx.pParam;
        DecoderConfigParam(&mut ctx, &param);

        let mut sps_w = TestBitWriter::new();
        sps_w.write_bits(8, 66); // Baseline
        sps_w.write_bits(8, 0xC0);
        sps_w.write_bits(8, 30);
        sps_w.write_ue(0); // sps_id
        sps_w.write_ue(0); // log2_max_frame_num_minus4
        sps_w.write_ue(2); // poc_type = 2
        sps_w.write_ue(1); // max_num_ref_frames = 1
        sps_w.write_bit(0); // gaps_in_frame_num_value_allowed_flag = 0
        sps_w.write_ue(1); // pic_width_in_mbs_minus1 = 1 -> 2 MBs wide
        sps_w.write_ue(0); // pic_height_in_map_units_minus1 = 0 -> 1 MB tall
        sps_w.write_bits(4, 0b1100); // frame_mbs_only=1, direct_8x8=1, crop=0, vui=0

        let mut pps_w = TestBitWriter::new();
        pps_w.write_ue(0); // pps_id
        pps_w.write_ue(0); // sps_id
        pps_w.write_bits(2, 0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_bits(3, 0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_bits(3, 0);

        let make_idr_slice = |first_mb: u32, y_val: u8| {
            let mut w = TestBitWriter::new();
            w.write_ue(first_mb);
            w.write_ue(7); // I_SLICE
            w.write_ue(0); // pps_id
            w.write_bits(4, 0); // frame_num
            w.write_ue(0); // idr_pic_id
            w.write_bits(2, 0); // no_output=0, ltr=0
            w.write_ue(0); // slice_qp_delta
            w.write_ue(25); // I_PCM
            w.byte_align_zero();
            w.write_bytes(&[y_val; 256]);
            w.write_bytes(&[128u8; 128]);
            w.into_annexb(0x65)
        };

        let mut stream = Vec::new();
        stream.extend_from_slice(&sps_w.into_annexb(0x67));
        stream.extend_from_slice(&pps_w.into_annexb(0x68));
        stream.extend_from_slice(&make_idr_slice(0, 77));
        stream.extend_from_slice(&make_idr_slice(1, 99));

        let mut pp_dst = [std::ptr::null(); 3];
        let mut dst_info = SBufferInfo::default();
        let st = WelsDecodeBs(
            &mut ctx,
            &stream,
            stream.len() as i32,
            &mut pp_dst,
            &mut dst_info,
            std::ptr::null_mut(),
        );
        assert_eq!(st, dsErrorFree);

        {
            let au = ctx.access_unit.as_deref_mut().expect("queued AU");
            assert_eq!(au.uiAvailUnitsNum, 2);
            au.uiEndPos = 1;
            au.node_mut(1)
                .unwrap()
                .sNalData
                .sVclNal
                .sSliceHeaderExt
                .sSliceHeader
                .iMbWidth = 999;
        }
        ctx.bAuReadyFlag = true;

        let ret = ConstructAccessUnit(&mut ctx, &mut pp_dst, &mut dst_info);
        assert_eq!(ret, ERR_INFO_INVALID_PARAM);
        assert_eq!(ctx.iTotalNumMbRec, 1);
        assert!(ctx.inline_partial.is_some());

        assert!(finish_inline_partial_pic(
            &mut ctx,
            &mut pp_dst,
            &mut dst_info
        ));
        assert_eq!(dst_info.iBufferStatus, 1);
        assert_ne!(ctx.iErrorCode & dsDataErrorConcealed, 0);
    }

    #[test]
    fn finish_frame_construction_does_not_set_buffer_status_when_stamp_fails() {
        use crate::decoder::progressive_pic::ProgressivePic;
        let mut ctx = init_replay_test_ctx();
        ctx.pParam.eEcActiveIdc = ERROR_CON_SLICE_COPY;
        let mut pic = ProgressivePic::try_new(32, 32).expect("alloc");
        let (writer, reader) = ProgressivePic::open(&mut pic, 1, true).expect("open");
        writer.abort();

        let mut entry = DpbEntry::from_reader(reader);
        entry.is_complete = true;
        let mut pp_dst = [std::ptr::dangling(); 3];
        let mut dst_info = SBufferInfo::default();
        dst_info.pDst = pp_dst;

        let ret = finish_frame_construction_common(
            &mut ctx,
            &mut entry,
            2,
            2,
            FrameQpStats::default(),
            false,
            None,
            None,
            true,
            4,
            0,
            0,
            false,
            true,
            &mut pp_dst,
            &mut dst_info,
        );
        assert_eq!(ret, ERR_INFO_INVALID_PARAM);
        assert_eq!(dst_info.iBufferStatus, 0);
        assert_eq!(pp_dst, [std::ptr::null(); 3]);
        assert_eq!(dst_info.pDst, [std::ptr::null(); 3]);
        assert!(ctx.last_output_pic.is_none());
    }
}
