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

//! Reference picture buffer management, list construction, reordering, and DPB lifecycle.
//!
//! `codec/decoder/core/inc/manage_dec_ref.h`, `codec/decoder/core/src/manage_dec_ref.cpp`.

#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::common::wels_common_defs::MB_TYPE_INTRA16x16;
pub use crate::decoder::error_concealment::ERROR_CON_IDC::*;
pub use crate::decoder::nalu::EWelsNalUnitType::*;
pub use crate::decoder::slice::{
    EWelsSliceType::*, MMCO_END, MMCO_LONG, MMCO_LONG2UNUSED, MMCO_RESET, MMCO_SET_MAX_LONG,
    MMCO_SHORT2LONG, MMCO_SHORT2UNUSED, SRefPicListReorderSyn,
};
pub const MAX_REF_PIC_COUNT: usize = 16;
pub const MAX_DPB_COUNT: usize = MAX_REF_PIC_COUNT + 1; // 17
pub const MAX_MMCO_COUNT: usize = 66;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

// Error Codes & Decoding Status Flags
use crate::decoder::error_code::*;

// Log levels — the bit mask at `codec_app_def.h:323-331`.
pub use crate::common::wels_trace::{WELS_LOG_ERROR, WELS_LOG_INFO, WELS_LOG_WARNING, WelsLog};

// ============================================================================
// Data Structures
// ============================================================================

pub use crate::decoder::decoder_context::SWelsDecoderContext;
use crate::decoder::decoder_context::{
    SNalUnitHeaderExt, SpsRef, active_sps, cur_au, ec_active_idc, pic_pool_mut, sps_of,
};
use crate::decoder::pic_queue::AcquireError;
pub use crate::decoder::pic_queue::DpbEntry;
pub use crate::decoder::slice::SRefPicMarking;
pub use crate::decoder::slice::SSliceHeader;

// ============================================================================
// Core Reference Management Implementation
// ============================================================================

/// Shifts `len` entries of one DPB list from `src` to `dst`, overlap-safe.
///
/// `len` is clamped to the list bounds, so a shift that would run past the end drops
/// the overflowing entries. `uiShortRefCount` and `iMaxRefIdx` are bitstream-derived and
/// unclamped on the way in, so they can reach `MAX_DPB_COUNT`.
#[inline]
fn shift_dpb_entries(list: &mut [Option<DpbEntry>], src: usize, dst: usize, len: usize) {
    let len = len
        .min(list.len().saturating_sub(src))
        .min(list.len().saturating_sub(dst));
    if len == 0 || src == dst {
        return;
    }
    if dst < src {
        for i in 0..len {
            list[dst + i] = list[src + i].take();
        }
    } else {
        for i in (0..len).rev() {
            list[dst + i] = list[src + i].take();
        }
    }
}

/// Flushes all reference pictures from short-term, long-term, and active reference lists.
///
/// Dropping each [`DpbEntry`] releases its frontend [`PicReader`](crate::decoder::progressive_pic::PicReader)
/// clone without disturbing background workers that still hold [`JobRefReader`](crate::decoder::progressive_pic::JobRefReader)s.
pub fn WelsResetRefPic(pCtx: &mut SWelsDecoderContext) {
    pCtx.sRefPic.uiLongRefCount[LIST_0] = 0;
    pCtx.sRefPic.uiShortRefCount[LIST_0] = 0;
    pCtx.sRefPic.uiRefCount[LIST_0] = 0;
    pCtx.sRefPic.uiRefCount[LIST_1] = 0;
    for list in 0..LIST_A {
        for i in 0..MAX_DPB_COUNT {
            pCtx.sRefPic.pRefList[list][i] = None;
        }
    }
    for i in 0..MAX_DPB_COUNT {
        pCtx.sRefPic.pShortRefList[LIST_0][i] = None;
        pCtx.sRefPic.pLongRefList[LIST_0][i] = None;
    }
}

/// Deletes a short-term reference picture with `iFrameNum` from `pShortRefList[0]`.
pub fn WelsDelShortFromList(pCtx: &mut SWelsDecoderContext, iFrameNum: i32) -> Option<DpbEntry> {
    let count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;

    for i in 0..count {
        let matched = pCtx.sRefPic.pShortRefList[LIST_0][i]
            .as_ref()
            .is_some_and(|e| e.frame_num == iFrameNum);
        if matched {
            let entry = pCtx.sRefPic.pShortRefList[LIST_0][i].take();
            let iMoveSize = count - i - 1;
            if iMoveSize > 0 {
                shift_dpb_entries(&mut pCtx.sRefPic.pShortRefList[LIST_0], i + 1, i, iMoveSize);
            }
            pCtx.sRefPic.uiShortRefCount[LIST_0] -= 1;
            let new_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
            pCtx.sRefPic.pShortRefList[LIST_0][new_count] = None;
            return entry;
        }
    }
    None
}

/// Deletes a long-term reference picture with `uiLongTermFrameIdx` from `pLongRefList[0]`.
pub fn WelsDelLongFromList(
    pCtx: &mut SWelsDecoderContext,
    uiLongTermFrameIdx: u32,
) -> Option<DpbEntry> {
    let count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;

    for i in 0..count {
        let matched = pCtx.sRefPic.pLongRefList[LIST_0][i]
            .as_ref()
            .is_some_and(|e| e.long_term_frame_idx == uiLongTermFrameIdx as i32);
        if matched {
            let mut entry = pCtx.sRefPic.pLongRefList[LIST_0][i].take();
            if let Some(ref mut e) = entry {
                e.is_long_ref = false;
            }
            let iMoveSize = count - i - 1;
            if iMoveSize > 0 {
                shift_dpb_entries(&mut pCtx.sRefPic.pLongRefList[LIST_0], i + 1, i, iMoveSize);
            }
            pCtx.sRefPic.uiLongRefCount[LIST_0] -= 1;
            let new_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
            pCtx.sRefPic.pLongRefList[LIST_0][new_count] = None;
            return entry;
        }
    }
    None
}

/// Inserts a decoded picture at index 0 of `pShortRefList[0]`.
pub fn AddShortTermToList(pCtx: &mut SWelsDecoderContext, mut entry: DpbEntry) -> i32 {
    entry.is_long_ref = false;
    entry.long_term_frame_idx = -1;
    let iPicFrameNum = entry.frame_num;

    let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;

    if short_count > 0 {
        for iPos in 0..short_count {
            let Some(cur) = &pCtx.sRefPic.pShortRefList[LIST_0][iPos] else {
                return ERR_INFO_INVALID_PTR;
            };
            if iPicFrameNum == cur.frame_num {
                pCtx.sRefPic.pShortRefList[LIST_0][iPos] = Some(entry);
                return ERR_INFO_DUPLICATE_FRAME_NUM;
            }
        }
        shift_dpb_entries(&mut pCtx.sRefPic.pShortRefList[LIST_0], 0, 1, short_count);
    }
    pCtx.sRefPic.pShortRefList[LIST_0][0] = Some(entry);
    pCtx.sRefPic.uiShortRefCount[LIST_0] += 1;
    ERR_NONE
}

/// Inserts a decoded picture into `pLongRefList[0]`, keeping it sorted in ascending order of `long_term_frame_idx`.
pub fn AddLongTermToList(
    pCtx: &mut SWelsDecoderContext,
    mut entry: DpbEntry,
    iLongTermFrameIdx: i32,
    uiLongTermPicNum: u32,
) -> i32 {
    entry.is_long_ref = true;
    entry.long_term_frame_idx = iLongTermFrameIdx;
    entry.long_term_pic_num = uiLongTermPicNum;

    let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;

    if long_count == 0 {
        pCtx.sRefPic.pLongRefList[LIST_0][0] = Some(entry);
    } else {
        let mut insert_idx = long_count.min(MAX_REF_PIC_COUNT);
        for i in 0..insert_idx {
            let Some(cur) = &pCtx.sRefPic.pLongRefList[LIST_0][i] else {
                return ERR_INFO_INVALID_PTR;
            };
            if cur.long_term_frame_idx > iLongTermFrameIdx {
                insert_idx = i;
                break;
            }
        }
        let move_count = long_count - insert_idx;
        if move_count > 0 {
            shift_dpb_entries(
                &mut pCtx.sRefPic.pLongRefList[LIST_0],
                insert_idx,
                insert_idx + 1,
                move_count,
            );
        }
        pCtx.sRefPic.pLongRefList[LIST_0][insert_idx] = Some(entry);
    }

    if (pCtx.sRefPic.uiLongRefCount[LIST_0] as usize) < MAX_REF_PIC_COUNT {
        pCtx.sRefPic.uiLongRefCount[LIST_0] += 1;
    }
    ERR_NONE
}

/// Converts a short-term reference picture (already detached from `pShortRefList`)
/// into a long-term reference picture.
pub fn MarkAsLongTerm(
    pCtx: &mut SWelsDecoderContext,
    entry: DpbEntry,
    iLongTermFrameIdx: i32,
    uiLongTermPicNum: u32,
) -> i32 {
    let _ = WelsDelLongFromList(pCtx, iLongTermFrameIdx as u32);
    AddLongTermToList(pCtx, entry, iLongTermFrameIdx, uiLongTermPicNum)
}

/// Locates the long-term frame index corresponding to `iAncLTRFrameNum`.
pub fn GetLTRFrameIndex(pCtx: &SWelsDecoderContext, iAncLTRFrameNum: i32) -> i32 {
    let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
    for i in 0..long_count {
        if let Some(entry) = &pCtx.sRefPic.pLongRefList[LIST_0][i]
            && entry.frame_num == iAncLTRFrameNum
        {
            return entry.long_term_frame_idx;
        }
    }
    -1
}

/// Evaluates short-term frame number wrapping modulo `1 << uiLog2MaxFrameNum`.
pub fn WrapShortRefPicNum(pCtx: &mut SWelsDecoderContext, sh: Option<&SSliceHeader>) {
    let Some(sh) = sh else {
        return;
    };
    let Some(pSps) = sps_of(&pCtx.sSpsPpsCtx, sh.sps_ref) else {
        return;
    };

    let iMaxPicNum = 1i32 << pSps.uiLog2MaxFrameNum;
    let iShortRefCount = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    let iSliceFrameNum = sh.iFrameNum;

    for i in 0..iShortRefCount {
        if let Some(entry) = &mut pCtx.sRefPic.pShortRefList[LIST_0][i] {
            entry.frame_wrap_num = if entry.frame_num > iSliceFrameNum {
                entry.frame_num - iMaxPicNum
            } else {
                entry.frame_num
            };
        }
    }
}

/// Evicts the oldest short-term reference picture when DPB reaches capacity.
pub fn SlidingWindow(pCtx: &mut SWelsDecoderContext) -> i32 {
    let num_ref_frames =
        active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map_or(1, |sps| sps.iNumRefFrames as u8);

    let uiShort = pCtx.sRefPic.uiShortRefCount[LIST_0];
    let uiLong = pCtx.sRefPic.uiLongRefCount[LIST_0];
    if uiShort + uiLong >= num_ref_frames {
        if uiShort == 0 {
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_ERROR,
                "No reference picture in short term list when sliding window",
            );
            return ERR_INFO_INVALID_MMCO_REF_NUM_NOT_ENOUGH;
        }
        let short_count = uiShort as isize;
        for i in (0..short_count).rev() {
            let iCurFrameNum = pCtx.sRefPic.pShortRefList[LIST_0][i as usize]
                .as_ref()
                .map(|e| e.frame_num);
            if let Some(iCurFrameNum) = iCurFrameNum {
                if WelsDelShortFromList(pCtx, iCurFrameNum).is_none() {
                    return ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW;
                }
                break;
            }
        }
    }
    ERR_NONE
}

/// Ensures at least 1 free slot in the DPB for error concealment operations.
pub fn RemainOneBufferInDpbForEC(pCtx: &mut SWelsDecoderContext) -> i32 {
    let num_ref_frames =
        active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map_or(1, |sps| sps.iNumRefFrames as u8);

    if pCtx.sRefPic.uiShortRefCount[0] + pCtx.sRefPic.uiLongRefCount[0] < num_ref_frames {
        return ERR_NONE;
    }

    let mut iRet = ERR_NONE;
    if pCtx.sRefPic.uiShortRefCount[0] > 0 {
        iRet = SlidingWindow(pCtx);
    } else {
        let mut iLongTermFrameIdx = 0i32;
        let iMaxLongTermFrameIdx = pCtx.sRefPic.iMaxLongTermFrameIdx;
        let iCurrLTRFrameIdx = GetLTRFrameIndex(pCtx, pCtx.iFrameNumOfAuMarkedLtr);

        while (pCtx.sRefPic.uiLongRefCount[0] >= num_ref_frames)
            && (iLongTermFrameIdx <= iMaxLongTermFrameIdx)
        {
            if iLongTermFrameIdx == iCurrLTRFrameIdx {
                iLongTermFrameIdx += 1;
                continue;
            }
            let _ = WelsDelLongFromList(pCtx, iLongTermFrameIdx as u32);
            iLongTermFrameIdx += 1;
        }
    }

    if pCtx.sRefPic.uiShortRefCount[0] + pCtx.sRefPic.uiLongRefCount[0] >= num_ref_frames {
        WelsLog(
            pCtx.sLogCtx,
            WELS_LOG_WARNING,
            "RemainOneBufferInDpbForEC(): empty one DPB failed for EC!",
        );
        iRet = ERR_INFO_REF_COUNT_OVERFLOW;
    }
    iRet
}

/// Detects missing IDR frames during error concealment and constructs a synthetic reference frame.
#[allow(clippy::absurd_extreme_comparisons)]
pub fn WelsCheckAndRecoverForFutureDecoding(pCtx: &mut SWelsDecoderContext) -> i32 {
    if (pCtx.sRefPic.uiShortRefCount[LIST_0] + pCtx.sRefPic.uiLongRefCount[LIST_0] <= 0)
        && (pCtx.eSliceType != I_SLICE && pCtx.eSliceType != SI_SLICE)
    {
        let ec_mode = ec_active_idc(&pCtx.pParam);

        if ec_mode != ERROR_CON_DISABLE {
            let sps_id = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| s.iSpsId);
            let has_reorder_queued = !pCtx.reorder_queue.is_empty();
            let acquire_res = match pic_pool_mut(pCtx) {
                Some(pool) => match pool.acquire(true) {
                    Ok(pair) => Ok(pair),
                    Err(AcquireError::Full) if has_reorder_queued => {
                        pool.alloc_detached(true).ok_or(AcquireError::OutOfMemory)
                    }
                    Err(err) => Err(err),
                },
                None => Err(AcquireError::Full),
            };
            let (mut writer, reader) = match acquire_res {
                Ok(pair) => pair,
                Err(AcquireError::OutOfMemory) => {
                    pCtx.iErrorCode |= dsOutOfMemory;
                    return ERR_INFO_OUT_OF_MEMORY;
                }
                Err(AcquireError::Full) => {
                    WelsLog(
                        pCtx.sLogCtx,
                        WELS_LOG_ERROR,
                        "WelsInitRefList()::PrefetchPic for EC errors.",
                    );
                    pCtx.iErrorCode |= dsOutOfMemory;
                    return ERR_INFO_REF_COUNT_OVERFLOW;
                }
            };

            pCtx.iErrorCode |= dsDataErrorConcealed;

            let bCrossIdr = ec_mode == ERROR_CON_FRAME_COPY_CROSS_IDR
                || ec_mode == ERROR_CON_SLICE_COPY_CROSS_IDR
                || ec_mode == ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
                || ec_mode == ERROR_CON_SLICE_MV_COPY_CROSS_IDR
                || ec_mode == ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE;

            if let Some(prev) = pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb.as_ref() {
                debug_assert!(!writer.same_pic(&prev.pic));
                if bCrossIdr
                    && writer.pic().width_px() == prev.pic.width_px()
                    && writer.pic().height_px() == prev.pic.height_px()
                    && prev.pic.wait_complete().is_ok()
                {
                    if !writer.copy_active_planes_from(&prev.pic) {
                        writer.fill_active_planes(128);
                    }
                } else {
                    writer.fill_active_planes(128);
                }
            } else {
                writer.fill_active_planes(128);
            }
            writer.fill_all_mb_type(MB_TYPE_INTRA16x16);
            writer.expand_all_planes_as_reference();
            writer.finish();

            let mut entry = DpbEntry::from_reader(reader);
            entry.is_complete = false;
            entry.is_non_existing = false;
            if let Some(id) = sps_id {
                entry.sps_id = id;
            }
            entry.frame_num = 0;
            entry.frame_poc = 0;
            entry.quality_id = 0;
            let _ = AddShortTermToList(pCtx, entry);
        }
    }
    ERR_NONE
}

/// Processes an individual MMCO memory management command.
#[allow(clippy::too_many_arguments)]
pub fn MMCOProcess(
    pCtx: &mut SWelsDecoderContext,
    cur_entry: Option<&mut DpbEntry>,
    uiMmcoType: u32,
    iShortFrameNum: i32,
    uiLongTermPicNum: u32,
    iLongTermFrameIdx: i32,
    iMaxLongTermFrameIdx: i32,
) -> i32 {
    let mut iRet = ERR_NONE;

    match uiMmcoType {
        MMCO_SHORT2UNUSED => {
            if WelsDelShortFromList(pCtx, iShortFrameNum).is_none() {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_SHORT2UNUSED: delete an empty entry from short term list",
                );
            }
        }
        MMCO_LONG2UNUSED => {
            if WelsDelLongFromList(pCtx, uiLongTermPicNum).is_none() {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_LONG2UNUSED: delete an empty entry from long term list",
                );
            }
        }
        MMCO_SHORT2LONG => {
            if iLongTermFrameIdx > pCtx.sRefPic.iMaxLongTermFrameIdx {
                return ERR_INFO_INVALID_MMCO_LONG_TERM_IDX_EXCEED_MAX;
            }
            let Some(short_entry) = WelsDelShortFromList(pCtx, iShortFrameNum) else {
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_LONG2LONG: delete an empty entry from short term list",
                );
                return ERR_NONE;
            };
            if short_entry.is_non_existing {
                // ITU-T H.264 8.2.5.4.3: a non-existing frame cannot be marked as long-term.
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_WARNING,
                    "MMCO_SHORT2LONG: cannot mark a non-existing gap frame as long-term",
                );
            } else {
                pCtx.bCurAuContainLtrMarkSeFlag = true;
                pCtx.iFrameNumOfAuMarkedLtr = iShortFrameNum;
                WelsLog(
                    pCtx.sLogCtx,
                    WELS_LOG_INFO,
                    &format!(
                        "ex_mark_avc():::MMCO_SHORT2LONG:::LTR marking....iFrameNum: {}",
                        pCtx.iFrameNumOfAuMarkedLtr
                    ),
                );
                iRet = MarkAsLongTerm(pCtx, short_entry, iLongTermFrameIdx, uiLongTermPicNum);
            }
        }
        MMCO_SET_MAX_LONG => {
            pCtx.sRefPic.iMaxLongTermFrameIdx = iMaxLongTermFrameIdx;
            let mut i = 0;
            while i < (pCtx.sRefPic.uiLongRefCount[LIST_0] as usize) {
                let idx = pCtx.sRefPic.pLongRefList[LIST_0][i]
                    .as_ref()
                    .map(|e| e.long_term_frame_idx);
                match idx {
                    Some(idx) if idx > pCtx.sRefPic.iMaxLongTermFrameIdx => {
                        let _ = WelsDelLongFromList(pCtx, idx as u32);
                    }
                    _ => i += 1,
                }
            }
        }
        MMCO_RESET => {
            WelsResetRefPic(pCtx);
            pCtx.pLastDecPicInfo.bLastHasMmco5 = true;
        }
        MMCO_LONG => {
            if iLongTermFrameIdx > pCtx.sRefPic.iMaxLongTermFrameIdx {
                return ERR_INFO_INVALID_MMCO_LONG_TERM_IDX_EXCEED_MAX;
            }
            let _ = WelsDelLongFromList(pCtx, iLongTermFrameIdx as u32);
            let num_ref_frames = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .map_or(1, |sps| sps.iNumRefFrames as u8);
            if pCtx.sRefPic.uiLongRefCount[LIST_0] + pCtx.sRefPic.uiShortRefCount[LIST_0]
                >= num_ref_frames.max(1)
            {
                return ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW;
            }
            let Some(entry) = cur_entry else {
                return ERR_INFO_INVALID_PTR;
            };
            entry.is_long_ref = true;
            entry.long_term_frame_idx = iLongTermFrameIdx;
            entry.long_term_pic_num = uiLongTermPicNum;
            pCtx.bCurAuContainLtrMarkSeFlag = true;
            pCtx.iFrameNumOfAuMarkedLtr = pCtx.iFrameNum;
            WelsLog(
                pCtx.sLogCtx,
                WELS_LOG_INFO,
                &format!(
                    "ex_mark_avc():::MMCO_LONG:::LTR marking....iFrameNum: {}",
                    pCtx.iFrameNum
                ),
            );
            iRet = AddLongTermToList(pCtx, entry.clone(), iLongTermFrameIdx, uiLongTermPicNum);
        }
        _ => {}
    }
    iRet
}

/// Executes all parsed MMCO memory management commands in sequence.
pub fn MMCO(
    pCtx: &mut SWelsDecoderContext,
    mut cur_entry: Option<&mut DpbEntry>,
    sps_ref: Option<SpsRef>,
    marking: &SRefPicMarking,
) -> i32 {
    let ps = &pCtx.sSpsPpsCtx;
    let uiLog2MaxFrameNum = sps_of(ps, sps_ref)
        .or_else(|| active_sps(ps, pCtx.active_sps))
        .map_or(4, |sps| sps.uiLog2MaxFrameNum);

    let mut i = 0usize;
    while i < MAX_MMCO_COUNT && marking.sMmcoRef[i].uiMmcoType != MMCO_END {
        let uiMmcoType = marking.sMmcoRef[i].uiMmcoType;
        let iShortFrameNum = (pCtx.iFrameNum - marking.sMmcoRef[i].iDiffOfPicNum)
            & ((1i32 << uiLog2MaxFrameNum) - 1);
        let uiLongTermPicNum = marking.sMmcoRef[i].uiLongTermPicNum;
        let iLongTermFrameIdx = marking.sMmcoRef[i].iLongTermFrameIdx;
        let iMaxLongTermFrameIdx = marking.sMmcoRef[i].iMaxLongTermFrameIdx;

        if uiMmcoType > MMCO_LONG {
            return ERR_INFO_INVALID_MMCO_OPCODE_BASE;
        }
        let iRet = MMCOProcess(
            pCtx,
            cur_entry.as_deref_mut(),
            uiMmcoType,
            iShortFrameNum,
            uiLongTermPicNum,
            iLongTermFrameIdx,
            iMaxLongTermFrameIdx,
        );
        if iRet != ERR_NONE {
            return iRet;
        }
        i += 1;
    }
    if i == MAX_MMCO_COUNT {
        return ERR_INFO_INVALID_MMCO_NUM;
    }
    ERR_NONE
}

/// ITU-T H.264 8.2.5.2: decoding process for gaps in `frame_num` when
/// `gaps_in_frame_num_value_allowed_flag == 1`.
pub fn WelsFillFrameNumGaps(
    pCtx: &mut SWelsDecoderContext,
    sps_ref: Option<SpsRef>,
    target_frame_num: i32,
) -> i32 {
    let Some(sps) = sps_of(&pCtx.sSpsPpsCtx, sps_ref).copied() else {
        return ERR_NONE;
    };
    let (bGapsAllowed, uiLog2MaxFrameNum, iSpsId, iNumRefFrames) = (
        sps.bGapsInFrameNumValueAllowedFlag,
        sps.uiLog2MaxFrameNum,
        sps.iSpsId,
        sps.iNumRefFrames,
    );
    if !bGapsAllowed {
        return ERR_NONE;
    }

    let prev = pCtx.pLastDecPicInfo.iPrevFrameNum;
    if prev < 0 {
        return ERR_NONE;
    }
    let max_frame_num = 1i32 << uiLog2MaxFrameNum;
    let wrap = max_frame_num - 1;
    let target = target_frame_num & wrap;
    let prev_wrapped = prev & wrap;
    if target == prev_wrapped || target == ((prev_wrapped + 1) & wrap) {
        return ERR_NONE;
    }

    let gap_len = (target - prev_wrapped - 1) & wrap;
    let mut unused_fn = (prev_wrapped + 1) & wrap;

    // Bound work on large `frame_num` gaps: only the final `max_kept` non-existing
    // frames can survive sliding-window eviction.
    let long_cnt = pCtx.sRefPic.uiLongRefCount[LIST_0] as i32;
    let max_kept = (iNumRefFrames - long_cnt).clamp(0, MAX_REF_PIC_COUNT as i32);
    if gap_len > max_kept {
        while pCtx.sRefPic.uiShortRefCount[LIST_0] > 0 {
            let last_idx = (pCtx.sRefPic.uiShortRefCount[LIST_0] - 1) as usize;
            if let Some(fnum) = pCtx.sRefPic.pShortRefList[LIST_0][last_idx]
                .as_ref()
                .map(|e| e.frame_num)
            {
                let _ = WelsDelShortFromList(pCtx, fnum);
            } else {
                break;
            }
        }
        unused_fn = (target - max_kept) & wrap;
        let skipped_last_fn = (unused_fn - 1) & wrap;
        pCtx.pLastDecPicInfo.iPrevFrameNum = skipped_last_fn;
        if sps.uiPocType != 0 {
            let prev_poc_fn = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0
            } else {
                pCtx.pLastDecPicInfo.iPrevPocFrameNum
            };
            let prev_off = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0i64
            } else {
                pCtx.pLastDecPicInfo.iPrevFrameNumOffset as i64
            };
            let new_off = if prev_poc_fn > skipped_last_fn {
                prev_off.saturating_add(max_frame_num as i64)
            } else {
                prev_off
            };
            pCtx.pLastDecPicInfo.iPrevFrameNumOffset =
                new_off.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            pCtx.pLastDecPicInfo.iPrevPocFrameNum = skipped_last_fn;
            pCtx.pLastDecPicInfo.bPrevPicHasMmco5 = false;
        }
    }

    while unused_fn != target {
        let _ = WelsDelShortFromList(pCtx, unused_fn);
        if SlidingWindow(pCtx) != ERR_NONE {
            break;
        }
        let gap_poc = if sps.uiPocType != 0 {
            let gap_sh = SSliceHeader {
                iFrameNum: unused_fn,
                ..SSliceHeader::default()
            };
            let (_, _, poc) = crate::decoder::decoder_core::DerivePictureOrderCount(
                &sps,
                &gap_sh,
                false,
                1,
                &mut pCtx.pLastDecPicInfo,
            );
            pCtx.pLastDecPicInfo.bLastHasMmco5 = false;
            crate::decoder::decoder_core::FinishPictureOrderCount(&mut pCtx.pLastDecPicInfo);
            poc
        } else {
            0
        };
        let has_reorder_queued = !pCtx.reorder_queue.is_empty();
        let Some((mut writer, reader)) =
            pic_pool_mut(pCtx).and_then(|pool| match pool.acquire(true) {
                Ok(pair) => Some(pair),
                Err(AcquireError::Full) if has_reorder_queued => pool.alloc_detached(true),
                Err(_) => None,
            })
        else {
            break;
        };

        if let Some(prev_entry) = pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb.as_ref() {
            debug_assert!(!writer.same_pic(&prev_entry.pic));
            if writer.pic().width_px() == prev_entry.pic.width_px()
                && writer.pic().height_px() == prev_entry.pic.height_px()
                && prev_entry.pic.wait_complete().is_ok()
            {
                if !writer.copy_active_planes_from(&prev_entry.pic) {
                    writer.fill_active_planes(128);
                }
            } else {
                writer.fill_active_planes(128);
            }
        } else {
            writer.fill_active_planes(128);
        }
        writer.fill_all_mb_type(MB_TYPE_INTRA16x16);
        writer.expand_all_planes_as_reference();
        writer.finish();

        let mut entry = DpbEntry::from_reader(reader);
        entry.is_complete = false;
        entry.is_non_existing = true;
        entry.sps_id = iSpsId;
        entry.frame_num = unused_fn;
        entry.frame_poc = gap_poc;
        entry.quality_id = 0;
        entry.idr_flag = false;

        if AddShortTermToList(pCtx, entry) != ERR_NONE {
            break;
        }
        pCtx.pLastDecPicInfo.iPrevFrameNum = unused_fn;
        unused_fn = (unused_fn + 1) & wrap;
    }

    if unused_fn != target {
        let last_gap_fn = (target - 1) & wrap;
        pCtx.pLastDecPicInfo.iPrevFrameNum = last_gap_fn;
        if sps.uiPocType != 0 {
            let prev_poc_fn = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0
            } else {
                pCtx.pLastDecPicInfo.iPrevPocFrameNum
            };
            let prev_off = if pCtx.pLastDecPicInfo.bPrevPicHasMmco5 {
                0i64
            } else {
                pCtx.pLastDecPicInfo.iPrevFrameNumOffset as i64
            };
            let new_off = if prev_poc_fn > last_gap_fn {
                prev_off.saturating_add(max_frame_num as i64)
            } else {
                prev_off
            };
            pCtx.pLastDecPicInfo.iPrevFrameNumOffset =
                new_off.clamp(i32::MIN as i64, i32::MAX as i64) as i32;
            pCtx.pLastDecPicInfo.iPrevPocFrameNum = last_gap_fn;
            pCtx.pLastDecPicInfo.bPrevPicHasMmco5 = false;
        }
    }

    ERR_NONE
}

/// Populates `pRefList[LIST_0]` for standard P-slices.
pub fn WelsInitRefList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    _iPoc: i32,
) -> i32 {
    let err = WelsCheckAndRecoverForFutureDecoding(pCtx);
    if err != ERR_NONE {
        return err;
    }
    WrapShortRefPicNum(pCtx, sh);

    for list in 0..LIST_A {
        for i in 0..MAX_DPB_COUNT {
            pCtx.sRefPic.pRefList[list][i] = None;
        }
    }
    pCtx.sRefPic.uiRefCount[LIST_1] = 0;

    let mut iCount = 0usize;
    let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    for i in 0..short_count {
        if iCount < MAX_REF_PIC_COUNT {
            pCtx.sRefPic.pRefList[LIST_0][iCount] = pCtx.sRefPic.pShortRefList[LIST_0][i].clone();
            iCount += 1;
        }
    }

    let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
    for i in 0..long_count {
        if iCount < MAX_REF_PIC_COUNT {
            pCtx.sRefPic.pRefList[LIST_0][iCount] = pCtx.sRefPic.pLongRefList[LIST_0][i].clone();
            iCount += 1;
        }
    }
    pCtx.sRefPic.uiRefCount[LIST_0] = iCount as u8;
    ERR_NONE
}

/// Populates dual reference picture lists (`pRefList[0]` and `pRefList[1]`) for B-slices.
pub fn WelsInitBSliceRefList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    iPoc: i32,
) -> i32 {
    let err = WelsCheckAndRecoverForFutureDecoding(pCtx);
    if err != ERR_NONE {
        return err;
    }
    // ITU-T H.264 8.2.4.2.3: when `pic_order_cnt_type == 0`, non-existing gap frames
    // have no derived POC and are excluded from both initial B-slice reference lists.
    let exclude_non_existing = sh
        .and_then(|s| sps_of(&pCtx.sSpsPpsCtx, s.sps_ref))
        .or_else(|| active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps))
        .is_some_and(|sps| sps.uiPocType == 0);
    WrapShortRefPicNum(pCtx, sh);

    for list in 0..LIST_A {
        for i in 0..MAX_DPB_COUNT {
            pCtx.sRefPic.pRefList[list][i] = None;
        }
    }

    let mut iLSCurrPocCount = 0usize;
    let mut iLTCurrPocCount = 0usize;
    let mut pLSCurrPocList0: [Option<DpbEntry>; MAX_DPB_COUNT] = std::array::from_fn(|_| None);
    let mut pLTCurrPocList0: [Option<DpbEntry>; MAX_DPB_COUNT] = std::array::from_fn(|_| None);

    let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    for i in 0..short_count {
        if let Some(entry) = pCtx.sRefPic.pShortRefList[LIST_0][i].as_ref()
            && !(exclude_non_existing && entry.is_non_existing)
            && entry.frame_poc < iPoc
        {
            pLSCurrPocList0[iLSCurrPocCount] = Some(entry.clone());
            iLSCurrPocCount += 1;
        }
    }
    for i in (0..short_count).rev() {
        if let Some(entry) = pCtx.sRefPic.pShortRefList[LIST_0][i].as_ref()
            && !(exclude_non_existing && entry.is_non_existing)
            && entry.frame_poc > iPoc
        {
            pLTCurrPocList0[iLTCurrPocCount] = Some(entry.clone());
            iLTCurrPocCount += 1;
        }
    }

    let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
    let iCurrPocCount = iLSCurrPocCount + iLTCurrPocCount;
    let mut iCount = 0usize;

    // LIST_0 assembly
    for i in 0..iLSCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_0][iCount] = pLSCurrPocList0[i].clone();
        iCount += 1;
    }
    if iLSCurrPocCount > 1 {
        for i in 0..iLSCurrPocCount {
            for j in (i + 1)..iLSCurrPocCount {
                let pj = pCtx.sRefPic.pRefList[LIST_0][j]
                    .as_ref()
                    .map(|e| e.frame_poc);
                let pi = pCtx.sRefPic.pRefList[LIST_0][i]
                    .as_ref()
                    .map(|e| e.frame_poc);
                if matches!((pj, pi), (Some(pj), Some(pi)) if pj > pi) {
                    pCtx.sRefPic.pRefList[LIST_0].swap(i, j);
                }
            }
        }
    }
    for i in 0..iLTCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_0][iCount] = pLTCurrPocList0[i].clone();
        iCount += 1;
    }
    if iLTCurrPocCount > 1 {
        for i in iLSCurrPocCount..iCurrPocCount {
            for j in (i + 1)..iCurrPocCount {
                let pj = pCtx.sRefPic.pRefList[LIST_0][j]
                    .as_ref()
                    .map(|e| e.frame_poc);
                let pi = pCtx.sRefPic.pRefList[LIST_0][i]
                    .as_ref()
                    .map(|e| e.frame_poc);
                if matches!((pj, pi), (Some(pj), Some(pi)) if pj < pi) {
                    pCtx.sRefPic.pRefList[LIST_0].swap(i, j);
                }
            }
        }
    }
    for i in 0..long_count {
        pCtx.sRefPic.pRefList[LIST_0][iCount] = pCtx.sRefPic.pLongRefList[LIST_0][i].clone();
        iCount += 1;
    }
    pCtx.sRefPic.uiRefCount[LIST_0] = iCount as u8;

    // LIST_1 assembly
    iCount = 0;
    for i in 0..iLTCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_1][iCount] = pLTCurrPocList0[i].take();
        iCount += 1;
    }
    if iLTCurrPocCount > 1 {
        for i in 0..iLTCurrPocCount {
            for j in (i + 1)..iLTCurrPocCount {
                let pj = pCtx.sRefPic.pRefList[LIST_1][j]
                    .as_ref()
                    .map(|e| e.frame_poc);
                let pi = pCtx.sRefPic.pRefList[LIST_1][i]
                    .as_ref()
                    .map(|e| e.frame_poc);
                if matches!((pj, pi), (Some(pj), Some(pi)) if pj < pi) {
                    pCtx.sRefPic.pRefList[LIST_1].swap(i, j);
                }
            }
        }
    }
    for i in 0..iLSCurrPocCount {
        pCtx.sRefPic.pRefList[LIST_1][iCount] = pLSCurrPocList0[i].take();
        iCount += 1;
    }
    if iLSCurrPocCount > 1 {
        for i in iLTCurrPocCount..iCurrPocCount {
            for j in (i + 1)..iCurrPocCount {
                let pj = pCtx.sRefPic.pRefList[LIST_1][j]
                    .as_ref()
                    .map(|e| e.frame_poc);
                let pi = pCtx.sRefPic.pRefList[LIST_1][i]
                    .as_ref()
                    .map(|e| e.frame_poc);
                if matches!((pj, pi), (Some(pj), Some(pi)) if pj > pi) {
                    pCtx.sRefPic.pRefList[LIST_1].swap(i, j);
                }
            }
        }
    }
    for i in 0..long_count {
        pCtx.sRefPic.pRefList[LIST_1][iCount] = pCtx.sRefPic.pLongRefList[LIST_0][i].clone();
        iCount += 1;
    }
    pCtx.sRefPic.uiRefCount[LIST_1] = iCount as u8;

    // H.264 8.2.4.2.3 step 3: when RefPicList1 has more than one entry and is identical to
    // RefPicList0, switch RefPicList1[0] and RefPicList1[1].
    if iCount > 1
        && (0..iCount).all(|k| {
            pCtx.sRefPic.pRefList[LIST_1][k]
                .as_ref()
                .map(|e| e.frame_id)
                == pCtx.sRefPic.pRefList[LIST_0][k]
                    .as_ref()
                    .map(|e| e.frame_id)
        })
    {
        pCtx.sRefPic.pRefList[LIST_1].swap(0, 1);
    }

    ERR_NONE
}

/// Modifies the active reference picture lists based on parsed RPLR commands.
pub fn WelsReorderRefList(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    reorder_syn: Option<&SRefPicListReorderSyn>,
    uiQualityId: u8,
) -> i32 {
    if pCtx.eSliceType == I_SLICE || pCtx.eSliceType == SI_SLICE {
        return ERR_NONE;
    }
    let Some(sh) = sh else {
        return ERR_INFO_INVALID_PTR;
    };
    let Some(reorder_syn) = reorder_syn else {
        return ERR_INFO_INVALID_PTR;
    };
    let Some(pSps) = sps_of(&pCtx.sSpsPpsCtx, sh.sps_ref) else {
        return ERR_INFO_INVALID_PTR;
    };

    let list_count = if pCtx.eSliceType == B_SLICE { 2 } else { 1 };

    for listIdx in 0..list_count {
        let iRefCount = sh.uiRefCount[listIdx];
        let iMaxRefIdx = (pCtx.iPicQueueNumber as usize)
            .max(iRefCount.max(0) as usize)
            .min(MAX_REF_PIC_COUNT);
        let mut iPredFrameNum = sh.iFrameNum;
        let iMaxPicNum = 1i32 << pSps.uiLog2MaxFrameNum;
        let mut iReorderingIndex = 0usize;

        if iRefCount <= 0 {
            pCtx.iErrorCode = dsNoParamSets;
            return ERR_INFO_REFERENCE_PIC_LOST;
        }

        if reorder_syn.bRefPicListReorderingFlag[listIdx] {
            let short_count = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
            let long_count = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
            while iReorderingIndex < MAX_REF_PIC_COUNT
                && iReorderingIndex <= iMaxRefIdx
                && reorder_syn.sReorderingSyn[listIdx][iReorderingIndex].uiReorderingOfPicNumsIdc
                    != 3
            {
                let uiReorderingOfPicNumsIdc =
                    reorder_syn.sReorderingSyn[listIdx][iReorderingIndex].uiReorderingOfPicNumsIdc;
                let mut target_entry: Option<DpbEntry> = None;

                if uiReorderingOfPicNumsIdc < 2 {
                    let iAbsDiffPicNum = (reorder_syn.sReorderingSyn[listIdx][iReorderingIndex]
                        .uiAbsDiffPicNumMinus1
                        + 1) as i32;
                    if uiReorderingOfPicNumsIdc == 0 {
                        iPredFrameNum -= iAbsDiffPicNum;
                    } else {
                        iPredFrameNum += iAbsDiffPicNum;
                    }
                    iPredFrameNum &= iMaxPicNum - 1;

                    for i in 0..short_count {
                        if let Some(c) = pCtx.sRefPic.pShortRefList[LIST_0][i].as_ref()
                            && c.frame_num == iPredFrameNum
                            && !c.is_long_ref
                            && !c.is_non_existing
                        {
                            if uiQualityId == c.quality_id && sh.iSpsId != c.sps_id {
                                WelsLog(
                                    pCtx.sLogCtx,
                                    WELS_LOG_WARNING,
                                    &format!(
                                        "WelsReorderRefList()::::BASE LAYER::::iSpsId:{}, ref_sps_id:{}",
                                        sh.iSpsId, c.sps_id
                                    ),
                                );
                                pCtx.iErrorCode = dsNoParamSets;
                                return ERR_INFO_REFERENCE_PIC_LOST;
                            }
                            target_entry = Some(c.clone());
                            break;
                        }
                    }
                } else if uiReorderingOfPicNumsIdc == 2 {
                    let target_long = reorder_syn.sReorderingSyn[listIdx][iReorderingIndex]
                        .uiLongTermPicNum as i32;
                    for i in 0..long_count {
                        if let Some(c) = pCtx.sRefPic.pLongRefList[LIST_0][i].as_ref()
                            && c.is_long_ref
                            && c.long_term_frame_idx == target_long
                        {
                            if uiQualityId == c.quality_id && sh.iSpsId != c.sps_id {
                                WelsLog(
                                    pCtx.sLogCtx,
                                    WELS_LOG_WARNING,
                                    &format!(
                                        "WelsReorderRefList()::::BASE LAYER::::iSpsId:{}, ref_sps_id:{}",
                                        sh.iSpsId, c.sps_id
                                    ),
                                );
                                pCtx.iErrorCode = dsNoParamSets;
                                return ERR_INFO_REFERENCE_PIC_LOST;
                            }
                            target_entry = Some(c.clone());
                            break;
                        }
                    }
                }

                let Some(entry) = target_entry else {
                    return ERR_INFO_REFERENCE_PIC_LOST;
                };
                let target_fid = entry.frame_id;

                shift_dpb_entries(
                    &mut pCtx.sRefPic.pRefList[listIdx],
                    iReorderingIndex,
                    iReorderingIndex + 1,
                    MAX_REF_PIC_COUNT - iReorderingIndex,
                );
                pCtx.sRefPic.pRefList[listIdx][iReorderingIndex] = Some(entry);
                iReorderingIndex += 1;

                let mut n_idx = iReorderingIndex;
                for c_idx in iReorderingIndex..=MAX_REF_PIC_COUNT {
                    if let Some(cur) = pCtx.sRefPic.pRefList[listIdx][c_idx].take()
                        && cur.frame_id != target_fid
                    {
                        pCtx.sRefPic.pRefList[listIdx][n_idx] = Some(cur);
                        n_idx += 1;
                    }
                }
                for clear_idx in n_idx..=MAX_REF_PIC_COUNT {
                    pCtx.sRefPic.pRefList[listIdx][clear_idx] = None;
                }
            }
        }
    }
    ERR_NONE
}

/// Reference picture list reordering used in production by `InitRefPicList` for
/// non-Baseline CABAC slices (upstream `manage_dec_ref.cpp` still labels it "test code").
pub fn WelsReorderRefList2(
    pCtx: &mut SWelsDecoderContext,
    sh: Option<&SSliceHeader>,
    reorder_syn: Option<&SRefPicListReorderSyn>,
) -> i32 {
    if pCtx.eSliceType == I_SLICE || pCtx.eSliceType == SI_SLICE {
        return ERR_NONE;
    }
    let Some(sh) = sh else {
        return ERR_INFO_INVALID_PTR;
    };
    let Some(reorder_syn) = reorder_syn else {
        return ERR_INFO_INVALID_PTR;
    };
    let Some(pSps) = sps_of(&pCtx.sSpsPpsCtx, sh.sps_ref) else {
        return ERR_INFO_INVALID_PTR;
    };

    let iShortRefCount = pCtx.sRefPic.uiShortRefCount[LIST_0] as usize;
    let iLongRefCount = pCtx.sRefPic.uiLongRefCount[LIST_0] as usize;
    let iCurFrameNum = sh.iFrameNum;
    let iMaxPicNum = 1i32 << pSps.uiLog2MaxFrameNum;
    let iListCount = if pCtx.eSliceType == B_SLICE { 2 } else { 1 };

    for listIdx in 0..iListCount {
        let mut iCount = 0usize;
        let iRefCount = (sh.uiRefCount[listIdx] as usize).min(MAX_REF_PIC_COUNT);
        if iRefCount == 0 {
            pCtx.iErrorCode = dsNoParamSets;
            return ERR_INFO_REFERENCE_PIC_LOST;
        }

        if reorder_syn.bRefPicListReorderingFlag[listIdx] {
            let mut iPredFrameNum = iCurFrameNum;
            let mut i = 0usize;
            while i < MAX_REF_PIC_COUNT
                && reorder_syn.sReorderingSyn[listIdx][i].uiReorderingOfPicNumsIdc != 3
            {
                if iCount >= iRefCount {
                    break;
                }

                let uiReorderingOfPicNumsIdc =
                    reorder_syn.sReorderingSyn[listIdx][i].uiReorderingOfPicNumsIdc;
                let mut target_entry: Option<DpbEntry> = None;
                if uiReorderingOfPicNumsIdc < 2 {
                    let iAbsDiffPicNum =
                        (reorder_syn.sReorderingSyn[listIdx][i].uiAbsDiffPicNumMinus1 + 1) as i32;
                    if uiReorderingOfPicNumsIdc == 0 {
                        if iPredFrameNum - iAbsDiffPicNum < 0 {
                            iPredFrameNum -= iAbsDiffPicNum - iMaxPicNum;
                        } else {
                            iPredFrameNum -= iAbsDiffPicNum;
                        }
                    } else if iPredFrameNum + iAbsDiffPicNum >= iMaxPicNum {
                        iPredFrameNum += iAbsDiffPicNum - iMaxPicNum;
                    } else {
                        iPredFrameNum += iAbsDiffPicNum;
                    }
                    if iPredFrameNum > iCurFrameNum {
                        iPredFrameNum -= iMaxPicNum;
                    }
                    for j in 0..iShortRefCount {
                        if let Some(c) = pCtx.sRefPic.pShortRefList[LIST_0][j].as_ref()
                            && !c.is_long_ref
                            && !c.is_non_existing
                            && c.frame_wrap_num == iPredFrameNum
                        {
                            target_entry = Some(c.clone());
                            break;
                        }
                    }
                } else if uiReorderingOfPicNumsIdc == 2 {
                    let target_long =
                        reorder_syn.sReorderingSyn[listIdx][i].uiLongTermPicNum as i32;
                    for j in 0..iLongRefCount {
                        if let Some(c) = pCtx.sRefPic.pLongRefList[LIST_0][j].as_ref()
                            && c.is_long_ref
                            && c.long_term_frame_idx == target_long
                        {
                            target_entry = Some(c.clone());
                            break;
                        }
                    }
                }

                let Some(entry) = target_entry else {
                    return ERR_INFO_REFERENCE_PIC_LOST;
                };
                let target_fid = entry.frame_id;

                for j in (iCount + 1..=iRefCount).rev() {
                    pCtx.sRefPic.pRefList[listIdx][j] =
                        pCtx.sRefPic.pRefList[listIdx][j - 1].take();
                }
                pCtx.sRefPic.pRefList[listIdx][iCount] = Some(entry);
                iCount += 1;

                let mut k_write = iCount;
                for j in iCount..=iRefCount {
                    if let Some(cur) = pCtx.sRefPic.pRefList[listIdx][j].take()
                        && cur.frame_id != target_fid
                    {
                        pCtx.sRefPic.pRefList[listIdx][k_write] = Some(cur);
                        k_write += 1;
                    }
                }
                for clear_idx in k_write..=iRefCount {
                    pCtx.sRefPic.pRefList[listIdx][clear_idx] = None;
                }
                i += 1;
            }
            for clear_idx in iRefCount..MAX_DPB_COUNT {
                pCtx.sRefPic.pRefList[listIdx][clear_idx] = None;
            }
        }

        let start_fill = (1usize).max(iCount.max(pCtx.sRefPic.uiRefCount[listIdx] as usize));
        for i in start_fill..iRefCount {
            pCtx.sRefPic.pRefList[listIdx][i] = pCtx.sRefPic.pRefList[listIdx][i - 1].clone();
        }
        pCtx.sRefPic.uiRefCount[listIdx] =
            (iCount.max(pCtx.sRefPic.uiRefCount[listIdx] as usize)).min(iRefCount) as u8;
    }
    ERR_NONE
}

/// Commits the newly reconstructed picture into the reference picture buffer pool.
pub fn WelsMarkAsRef(
    pCtx: &mut SWelsDecoderContext,
    cur_entry: &mut DpbEntry,
    marking: &SRefPicMarking,
    nal_hdr: &SNalUnitHeaderExt,
    sps_ref: Option<SpsRef>,
) -> i32 {
    cur_entry.is_non_existing = false;
    cur_entry.quality_id = nal_hdr.uiQualityId;
    if let Some(iSpsId) = active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(|s| s.iSpsId) {
        cur_entry.sps_id = iSpsId;
    }

    let mut bIsIDRAU = false;
    if let Some(au) = cur_au(&mut pCtx.access_unit) {
        for j in au.uiStartPos..=au.uiEndPos {
            if let Some(nal) = au.node(j as usize)
                && (nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR
                    || nal.sNalHeaderExt.bIdrFlag)
            {
                bIsIDRAU = true;
                break;
            }
        }
    }

    let mut iRet = ERR_NONE;
    if bIsIDRAU {
        if marking.bLongTermRefFlag {
            pCtx.sRefPic.iMaxLongTermFrameIdx = 0;
            cur_entry.is_long_ref = true;
            cur_entry.long_term_frame_idx = 0;
            cur_entry.long_term_pic_num = 0;
            AddLongTermToList(pCtx, cur_entry.clone(), 0, 0);
        } else {
            pCtx.sRefPic.iMaxLongTermFrameIdx = -1;
        }
    } else if marking.bAdaptiveRefPicMarkingModeFlag {
        iRet = MMCO(pCtx, Some(cur_entry), sps_ref, marking);
        if iRet != ERR_NONE {
            let ec_mode = ec_active_idc(&pCtx.pParam);
            if ec_mode != ERROR_CON_DISABLE {
                iRet = RemainOneBufferInDpbForEC(pCtx);
                if iRet != ERR_NONE {
                    return iRet;
                }
            } else {
                return iRet;
            }
        }
        if pCtx.pLastDecPicInfo.bLastHasMmco5 {
            cur_entry.frame_num = 0;
            cur_entry.frame_poc = 0;
            for slot in &mut pCtx.sRefPic.pLongRefList[LIST_0] {
                if let Some(e) = slot.as_mut()
                    && e.frame_id == cur_entry.frame_id
                {
                    e.frame_num = 0;
                    e.frame_poc = 0;
                }
            }
        }
    } else {
        iRet = SlidingWindow(pCtx);
        if iRet != ERR_NONE {
            let ec_mode = ec_active_idc(&pCtx.pParam);
            if ec_mode != ERROR_CON_DISABLE {
                iRet = RemainOneBufferInDpbForEC(pCtx);
                if iRet != ERR_NONE {
                    return iRet;
                }
            } else {
                return iRet;
            }
        }
    }

    if !cur_entry.is_long_ref {
        let num_ref_frames =
            active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map_or(1, |sps| sps.iNumRefFrames as u8);
        let bDpbFull = pCtx.sRefPic.uiLongRefCount[LIST_0] + pCtx.sRefPic.uiShortRefCount[LIST_0]
            >= num_ref_frames.max(1);
        if bDpbFull {
            let ec_mode = ec_active_idc(&pCtx.pParam);
            if ec_mode != ERROR_CON_DISABLE {
                iRet = RemainOneBufferInDpbForEC(pCtx);
                if iRet != ERR_NONE {
                    return iRet;
                }
            } else {
                return ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW;
            }
        }
        iRet = AddShortTermToList(pCtx, cur_entry.clone());
    }

    iRet
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::pic_queue::ProgressivePicPool;
    use crate::decoder::slice::SRefPicListReorderSyn;

    fn make_entry(pool: &mut ProgressivePicPool, frame_num: i32, frame_poc: i32) -> DpbEntry {
        let (pw, pr) = pool.acquire(true).expect("free pool slot");
        pw.finish();
        let mut entry = DpbEntry::from_reader(pr);
        entry.frame_num = frame_num;
        entry.frame_poc = frame_poc;
        entry
    }

    #[test]
    fn test_add_short_term_to_list_and_delete() {
        let mut pool = ProgressivePicPool::try_new(true, 4, 16, 16).unwrap();
        let e1 = make_entry(&mut pool, 10, 0);
        let e2 = make_entry(&mut pool, 12, 2);
        let (id1, id2) = (e1.frame_id, e2.frame_id);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        assert_eq!(AddShortTermToList(pCtx, e1), ERR_NONE);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        assert_eq!(
            pCtx.sRefPic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );

        assert_eq!(AddShortTermToList(pCtx, e2), ERR_NONE);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 2);
        assert_eq!(
            pCtx.sRefPic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id2)
        );
        assert_eq!(
            pCtx.sRefPic.pShortRefList[LIST_0][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );

        let deleted = WelsDelShortFromList(pCtx, 10);
        assert_eq!(deleted.as_ref().map(|e| e.frame_id), Some(id1));
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        assert_eq!(
            pCtx.sRefPic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id2)
        );
    }

    #[test]
    fn test_add_long_term_sorted_order() {
        let mut pool = ProgressivePicPool::try_new(true, 4, 16, 16).unwrap();
        let e1 = make_entry(&mut pool, 0, 0);
        let e2 = make_entry(&mut pool, 1, 2);
        let (id1, id2) = (e1.frame_id, e2.frame_id);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        AddLongTermToList(pCtx, e1, 5, 5);
        AddLongTermToList(pCtx, e2, 2, 2);

        assert_eq!(pCtx.sRefPic.uiLongRefCount[LIST_0], 2);
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id2)
        );
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );
    }

    #[test]
    fn test_wels_reset_ref_pic() {
        let mut pool = ProgressivePicPool::try_new(true, 2, 16, 16).unwrap();
        let e = make_entry(&mut pool, 1, 0);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, e);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        WelsResetRefPic(pCtx);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 0);
        assert!(pCtx.sRefPic.pShortRefList[LIST_0][0].is_none());
    }

    #[test]
    fn test_b_slice_ref_list_swaps_l1_when_identical_to_l0() {
        let mut pool = ProgressivePicPool::try_new(true, 4, 16, 16).unwrap();
        let e0 = make_entry(&mut pool, 0, 0);
        let e1 = make_entry(&mut pool, 1, 2);
        let (id0, id1) = (e0.frame_id, e1.frame_id);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, e0);
        AddShortTermToList(pCtx, e1);

        // Current B-slice POC = 4 (both short-term refs have POC < 4):
        // L0 = [id1 (POC 2), id0 (POC 0)]; L1 must swap to [id0 (POC 0), id1 (POC 2)].
        assert_eq!(WelsInitBSliceRefList(pCtx, None, 4), ERR_NONE);
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_0][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id0)
        );
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_1][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id0)
        );
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_1][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );

        // Current B-slice POC = 1 (id0 has POC 0 < 1, id1 has POC 2 > 1):
        // L0 = [id0, id1], L1 = [id1, id0] (already distinct, so no swap).
        assert_eq!(WelsInitBSliceRefList(pCtx, None, 1), ERR_NONE);
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id0)
        );
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_0][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_1][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );
        assert_eq!(
            pCtx.sRefPic.pRefList[LIST_1][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id0)
        );
    }

    #[test]
    fn test_mmco5_reset_clears_dpb_and_active_ref_lists() {
        let mut pool = ProgressivePicPool::try_new(true, 2, 16, 16).unwrap();
        let e = make_entry(&mut pool, 999, 0);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        pCtx.sRefPic.pRefList[LIST_0][0] = Some(e.clone());
        pCtx.sRefPic.pRefList[LIST_1][0] = Some(e.clone());
        pCtx.sRefPic.uiRefCount = [1, 1];
        AddShortTermToList(pCtx, e);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);

        let ret = MMCOProcess(pCtx, None, MMCO_RESET, 0, 0, 0, 0);
        assert_eq!(ret, ERR_NONE);
        assert!(pCtx.pLastDecPicInfo.bLastHasMmco5);

        // `sRefPic` must be cleared by `WelsResetRefPic` (including `pRefList[LIST_0/1]`).
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 0);
        assert_eq!(pCtx.sRefPic.uiLongRefCount[LIST_0], 0);
        assert!(pCtx.sRefPic.pShortRefList[LIST_0][0].is_none());
        assert!(pCtx.sRefPic.pLongRefList[LIST_0][0].is_none());
        assert!(pCtx.sRefPic.pRefList[LIST_0].iter().all(Option::is_none));
        assert!(pCtx.sRefPic.pRefList[LIST_1].iter().all(Option::is_none));
        assert_eq!(pCtx.sRefPic.uiRefCount, [0, 0]);
    }

    #[test]
    fn test_b_slice_long_term_refs_ordered_by_long_term_idx_not_poc() {
        let mut pool = ProgressivePicPool::try_new(true, 6, 16, 16).unwrap();
        let st_before = make_entry(&mut pool, 0, 2);
        let st_after = make_entry(&mut pool, 1, 10);
        let lt_idx0 = make_entry(&mut pool, 2, 20);
        let lt_idx1 = make_entry(&mut pool, 3, 4);
        let (id_before, id_after, id_lt0, id_lt1) = (
            st_before.frame_id,
            st_after.frame_id,
            lt_idx0.frame_id,
            lt_idx1.frame_id,
        );

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, st_before);
        AddShortTermToList(pCtx, st_after);
        AddLongTermToList(pCtx, lt_idx1, 1, 2);
        AddLongTermToList(pCtx, lt_idx0, 0, 2);

        // Stored long-term list is in ascending LongTermFrameIdx order: [lt_idx0, lt_idx1].
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id_lt0)
        );
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id_lt1)
        );

        assert_eq!(WelsInitBSliceRefList(pCtx, None, 6), ERR_NONE);

        let list_ids = |list: usize, n: usize| -> Vec<Option<u64>> {
            (0..n)
                .map(|k| pCtx.sRefPic.pRefList[list][k].as_ref().map(|e| e.frame_id))
                .collect()
        };
        assert_eq!(
            list_ids(LIST_0, 4),
            vec![Some(id_before), Some(id_after), Some(id_lt0), Some(id_lt1)]
        );
        assert_eq!(
            list_ids(LIST_1, 4),
            vec![Some(id_after), Some(id_before), Some(id_lt0), Some(id_lt1)]
        );

        // Stored long-term list must remain unchanged afterwards.
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id_lt0)
        );
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][1]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id_lt1)
        );
    }

    #[test]
    fn test_mmco_short_to_long_works_when_short_ref_is_outside_active_ref_list() {
        let mut pool = ProgressivePicPool::try_new(true, 4, 16, 16).unwrap();
        let e0 = make_entry(&mut pool, 5, 0);
        let e1 = make_entry(&mut pool, 6, 2);
        let (id0, id1) = (e0.frame_id, e1.frame_id);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        let pCtx = &mut *ctx;

        pCtx.sRefPic.pRefList[LIST_0][0] = Some(e1.clone());
        pCtx.sRefPic.uiRefCount[LIST_0] = 1;
        AddShortTermToList(pCtx, e0);
        AddShortTermToList(pCtx, e1);
        pCtx.sRefPic.iMaxLongTermFrameIdx = 1;

        assert_eq!(
            MMCOProcess(pCtx, None, MMCO_SHORT2LONG, 5, 0, 0, 0),
            ERR_NONE
        );
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 1);
        assert_eq!(
            pCtx.sRefPic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id1)
        );
        assert_eq!(pCtx.sRefPic.uiLongRefCount[LIST_0], 1);
        assert_eq!(
            pCtx.sRefPic.pLongRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(id0)
        );
    }

    #[test]
    fn test_fill_frame_num_gaps_inserts_non_existing_short_term_refs_with_sliding_window() {
        let mut pool = ProgressivePicPool::try_new(true, 6, 16, 16).unwrap();
        let initial = make_entry(&mut pool, 14, 0);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.iSpsId = 0;
            sps.bGapsInFrameNumValueAllowedFlag = true;
            sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
            sps.iNumRefFrames = 3;
        }
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;
        let pCtx = &mut *ctx;

        AddShortTermToList(pCtx, initial);
        pCtx.pLastDecPicInfo.iPrevFrameNum = 14;

        // Jump from 14 to 2 (mod 16): missing frame_nums are 15, 0, 1.
        // With max_num_ref_frames == 3, frame 14 is evicted and [1, 0, 15] remain.
        assert_eq!(WelsFillFrameNumGaps(pCtx, sps_ref, 2), ERR_NONE);
        assert_eq!(pCtx.pLastDecPicInfo.iPrevFrameNum, 1);
        assert_eq!(pCtx.sRefPic.uiShortRefCount[LIST_0], 3);
        let fnums: Vec<i32> = (0..3)
            .map(|i| {
                pCtx.sRefPic.pShortRefList[LIST_0][i]
                    .as_ref()
                    .unwrap()
                    .frame_num
            })
            .collect();
        assert_eq!(fnums, vec![1, 0, 15]);
    }

    #[test]
    fn test_reorder_ref_list2_long_term_idx_preserves_pred_pic_num_and_reports_missing() {
        let mut pool = ProgressivePicPool::try_new(true, 5, 16, 16).unwrap();
        let st0 = make_entry(&mut pool, 3, 6);
        let lt0 = make_entry(&mut pool, 1, 2);
        let lt1 = make_entry(&mut pool, 2, 4);
        let (id_st0, id_lt0, id_lt1) = (st0.frame_id, lt0.frame_id, lt1.frame_id);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        ctx.eSliceType = P_SLICE;
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.iSpsId = 0;
            sps.uiLog2MaxFrameNum = 4;
        }
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        let mut sh = SSliceHeader {
            sps_ref,
            iFrameNum: 4,
            ..SSliceHeader::default()
        };
        sh.uiRefCount[LIST_0] = 3;

        let pCtx = &mut *ctx;
        AddShortTermToList(pCtx, st0);
        // `uiLongTermPicNum` is 0 on both entries while `long_term_frame_idx` distinguishes 0 vs 1.
        AddLongTermToList(pCtx, lt0, 0, 0);
        AddLongTermToList(pCtx, lt1, 1, 0);

        assert_eq!(WelsInitRefList(pCtx, Some(&sh), 8), ERR_NONE);
        let list0_ids = |ctx: &SWelsDecoderContext| -> Vec<Option<u64>> {
            (0..3)
                .map(|i| ctx.sRefPic.pRefList[LIST_0][i].as_ref().map(|e| e.frame_id))
                .collect()
        };
        assert_eq!(
            list0_ids(pCtx),
            vec![Some(id_st0), Some(id_lt0), Some(id_lt1)]
        );

        let mut syn = SRefPicListReorderSyn::default();
        syn.bRefPicListReorderingFlag[LIST_0] = true;
        syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 2;
        syn.sReorderingSyn[LIST_0][0].uiLongTermPicNum = 1;
        syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 0;
        syn.sReorderingSyn[LIST_0][1].uiAbsDiffPicNumMinus1 = 0;
        syn.sReorderingSyn[LIST_0][2].uiReorderingOfPicNumsIdc = 3;

        assert_eq!(WelsReorderRefList2(pCtx, Some(&sh), Some(&syn)), ERR_NONE);
        assert_eq!(
            list0_ids(pCtx),
            vec![Some(id_lt1), Some(id_st0), Some(id_lt0)]
        );
        assert!(pCtx.sRefPic.pRefList[LIST_0][3].is_none());

        let mut bad_syn = SRefPicListReorderSyn::default();
        bad_syn.bRefPicListReorderingFlag[LIST_0] = true;
        bad_syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 2;
        bad_syn.sReorderingSyn[LIST_0][0].uiLongTermPicNum = 5;
        bad_syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 3;
        assert_eq!(
            WelsReorderRefList2(pCtx, Some(&sh), Some(&bad_syn)),
            ERR_INFO_REFERENCE_PIC_LOST
        );
    }

    #[test]
    fn test_fill_frame_num_gaps_full_long_term_dpb_and_clean_gap_slot_state() {
        let mut pool = ProgressivePicPool::try_new(false, 4, 16, 16).unwrap();
        let e0 = make_entry(&mut pool, 0, 0);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.iSpsId = 0;
            sps.bGapsInFrameNumValueAllowedFlag = true;
            sps.uiLog2MaxFrameNum = 6; // MaxFrameNum = 64
            sps.iNumRefFrames = 1;
            sps.uiPocType = 2;
        }
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        AddLongTermToList(&mut ctx, e0.clone(), 0, 0);
        ctx.pLastDecPicInfo.iPrevFrameNum = 10;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 10;
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 50), ERR_NONE);
        assert_eq!(ctx.pLastDecPicInfo.iPrevFrameNum, 49);
        assert_eq!(ctx.pLastDecPicInfo.iPrevPocFrameNum, 49);

        ctx.pLastDecPicInfo.iPrevFrameNum = 62;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 62;
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 2), ERR_NONE);
        assert_eq!(ctx.pLastDecPicInfo.iPrevFrameNum, 1);
        assert_eq!(ctx.pLastDecPicInfo.iPrevFrameNumOffset, 64);

        let _ = WelsDelLongFromList(&mut ctx, 0);
        AddShortTermToList(&mut ctx, e0);
        ctx.pLastDecPicInfo.iPrevFrameNum = 5;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 5;
        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 7), ERR_NONE);
        let gap_entry = ctx.sRefPic.pShortRefList[LIST_0][0].as_ref().unwrap();
        assert_eq!(gap_entry.frame_num, 6);
        assert!(gap_entry.is_non_existing);
        assert!(!gap_entry.is_complete);
        assert!(gap_entry.ref_list_l0_pocs[0].is_none());
        let meta = gap_entry
            .pic
            .finalized_mb_meta()
            .expect("finalized gap meta");
        assert!(meta.mb_type.iter().all(|&t| t == MB_TYPE_INTRA16x16));
    }

    #[test]
    fn test_non_existing_gap_frames_rejected_by_rplr_and_excluded_from_b_poc0_lists() {
        let mut pool = ProgressivePicPool::try_new(false, 6, 16, 16).unwrap();
        let mut e0 = make_entry(&mut pool, 0, 0);
        e0.is_complete = true;
        let mut e1 = make_entry(&mut pool, 1, 8);
        e1.is_complete = true;
        let (id0, id1) = (e0.frame_id, e1.frame_id);

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.iSpsId = 0;
            sps.bGapsInFrameNumValueAllowedFlag = true;
            sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
            sps.iNumRefFrames = 4;
            sps.uiPocType = 0;
        }
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        AddShortTermToList(&mut ctx, e0);
        AddShortTermToList(&mut ctx, e1);
        ctx.pLastDecPicInfo.iPrevFrameNum = 1;

        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 3), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 3);
        let gap_entry = ctx.sRefPic.pShortRefList[LIST_0][0].as_ref().unwrap();
        assert_eq!(gap_entry.frame_num, 2);
        assert!(gap_entry.is_non_existing);
        assert!(!gap_entry.is_complete);

        let mut sh = SSliceHeader {
            sps_ref,
            iFrameNum: 3,
            ..SSliceHeader::default()
        };
        sh.uiRefCount = [2, 2];
        ctx.eSliceType = B_SLICE;

        assert_eq!(WelsInitBSliceRefList(&mut ctx, Some(&sh), 4), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiRefCount[LIST_0], 2);
        assert_eq!(ctx.sRefPic.uiRefCount[LIST_1], 2);
        assert_eq!(
            (
                ctx.sRefPic.pRefList[LIST_0][0].as_ref().map(|e| e.frame_id),
                ctx.sRefPic.pRefList[LIST_0][1].as_ref().map(|e| e.frame_id),
            ),
            (Some(id0), Some(id1))
        );
        assert_eq!(
            (
                ctx.sRefPic.pRefList[LIST_1][0].as_ref().map(|e| e.frame_id),
                ctx.sRefPic.pRefList[LIST_1][1].as_ref().map(|e| e.frame_id),
            ),
            (Some(id1), Some(id0))
        );

        ctx.eSliceType = P_SLICE;
        assert_eq!(WelsInitRefList(&mut ctx, Some(&sh), 4), ERR_NONE);
        assert!(
            ctx.sRefPic.pRefList[LIST_1].iter().all(Option::is_none),
            "WelsInitRefList must clear stale LIST_1 handles left by a prior B-slice"
        );
        assert_eq!(ctx.sRefPic.uiRefCount[LIST_1], 0);
        let mut syn = SRefPicListReorderSyn::default();
        syn.bRefPicListReorderingFlag[LIST_0] = true;
        syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 0;
        syn.sReorderingSyn[LIST_0][0].uiAbsDiffPicNumMinus1 = 0; // diff = 1 -> frame_num 2
        syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 3;

        assert_eq!(
            WelsReorderRefList(&mut ctx, Some(&sh), Some(&syn), 0),
            ERR_INFO_REFERENCE_PIC_LOST
        );
        assert_eq!(
            WelsReorderRefList2(&mut ctx, Some(&sh), Some(&syn)),
            ERR_INFO_REFERENCE_PIC_LOST
        );

        let mut ok_syn = SRefPicListReorderSyn::default();
        ok_syn.bRefPicListReorderingFlag[LIST_0] = true;
        ok_syn.sReorderingSyn[LIST_0][0].uiReorderingOfPicNumsIdc = 0;
        ok_syn.sReorderingSyn[LIST_0][0].uiAbsDiffPicNumMinus1 = 1; // diff = 2 -> frame_num 1
        ok_syn.sReorderingSyn[LIST_0][1].uiReorderingOfPicNumsIdc = 3;

        assert_eq!(
            WelsReorderRefList(&mut ctx, Some(&sh), Some(&ok_syn), 0),
            ERR_NONE
        );
        assert_eq!(
            ctx.sRefPic.pRefList[LIST_0][0].as_ref().map(|e| e.frame_id),
            Some(id1)
        );
    }

    #[test]
    fn test_fill_frame_num_gaps_tight_bound_and_duplicate_frame_num_unrefs_old_slot() {
        let mut pool = ProgressivePicPool::try_new(false, 5, 16, 16).unwrap();
        let mut e0 = make_entry(&mut pool, 6, 0);
        e0.is_complete = true;
        let stale_fid = e0.frame_id;

        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pPicBuff = Some(Box::new(pool));
        {
            let sps = ctx.sSpsPpsCtx.sps_mut(0);
            sps.iSpsId = 0;
            sps.bGapsInFrameNumValueAllowedFlag = true;
            sps.uiLog2MaxFrameNum = 4; // MaxFrameNum = 16
            sps.iNumRefFrames = 2;
            sps.uiPocType = 2;
        }
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        ctx.active_sps = sps_ref;

        AddShortTermToList(&mut ctx, e0);
        ctx.pLastDecPicInfo.iPrevFrameNum = 5;
        ctx.pLastDecPicInfo.iPrevPocFrameNum = 5;

        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 7), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 1);
        assert_ne!(
            ctx.sRefPic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.frame_id),
            Some(stale_fid)
        );

        assert_eq!(WelsFillFrameNumGaps(&mut ctx, sps_ref, 13), ERR_NONE);
        assert_eq!(ctx.sRefPic.uiShortRefCount[LIST_0], 2);
        let fnums: Vec<i32> = (0..2)
            .map(|i| {
                ctx.sRefPic.pShortRefList[LIST_0][i]
                    .as_ref()
                    .unwrap()
                    .frame_num
            })
            .collect();
        assert_eq!(fnums, vec![12, 11]);
    }
}
