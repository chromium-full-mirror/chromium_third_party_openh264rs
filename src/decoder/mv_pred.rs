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

//! # Motion Vector Prediction and Motion Info Caching (`mv_pred.h` / `mv_pred.cpp`)
//!
//! Implements motion vector prediction (MVP), directional match selection, component-wise
//! median calculation, P-skip and B-direct mode derivations (Spatial Direct and Temporal Direct),
//! collocated macroblock synchronization, POC reference remapping, and macroblock motion
//! vector and reference index cache propagation.

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

// ============================================================================
// Constants & Error Codes
// ============================================================================

pub const REF_NOT_AVAIL: i8 = -2;
pub const REF_NOT_IN_LIST: i8 = -1;

pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;

use crate::decoder::error_code::{
    ERR_INFO_REFERENCE_PIC_LOST, ERR_LEVEL_SLICE_DATA, ERR_NONE, GENERATE_ERROR_NO,
};

// Macroblock type bitmasks
use crate::common::wels_common_defs::{
    MB_TYPE_8x8, MB_TYPE_8x8_REF0, MB_TYPE_16x16, MB_TYPE_DIRECT, MB_TYPE_INTER, MB_TYPE_INTRA,
    MB_TYPE_L0, MB_TYPE_L1, MB_TYPE_P0L0, MB_TYPE_P0L1, MB_TYPE_P1L0, MB_TYPE_SKIP,
};

pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;
pub const SUB_MB_TYPE_4x4: u32 = 0x00000008;

pub type MbType = u32;
pub type SubMbType = u32;

#[inline(always)]
pub fn IS_INTRA(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTRA) != 0
}

#[inline(always)]
pub fn IS_INTER(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTER) != 0
}

#[inline(always)]
pub fn IS_INTER_16x16(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_16x16) != 0
}

#[inline(always)]
pub fn IS_SKIP(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_SKIP) != 0
}

#[inline(always)]
pub fn IS_DIRECT(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_DIRECT) != 0
}

#[inline(always)]
pub fn IS_Inter_8x8(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_8x8) != 0
}

#[inline(always)]
pub fn IS_TYPE_L1(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_L1) != 0
}

#[inline(always)]
pub fn IS_SUB_8x8(sub_mb_type: u32) -> bool {
    (sub_mb_type & SUB_MB_TYPE_8x8) != 0
}

#[inline(always)]
pub fn IS_SUB_4x4(sub_mb_type: u32) -> bool {
    (sub_mb_type & SUB_MB_TYPE_4x4) != 0
}

// ============================================================================
// Lookup Tables
// ============================================================================

// ============================================================================
// Data Structures
// ============================================================================

pub use crate::decoder::decoder_core::DqLayerState;

pub use crate::decoder::decode_slice::g_ksInterBSubMbTypeInfo;
pub use crate::decoder::decode_slice::{g_kuiCache30ScanIdx, g_kuiScan4};
use crate::decoder::decoder_context::SliceCtx;
use crate::decoder::progressive_pic::{MbMetaRef, PicWriter};

// ============================================================================
// Block Fill/Copy Primitives, in the grid's own units
// ============================================================================

/// Fills the 2x2 4x4-block square whose top-left is `origin` with one reference index,
/// including the sign extension of the broadcast.
///
/// `SetRectBlock`'s 1-byte path broadcasts through `val * 0x0101` in `uint32_t` and
/// truncates to 16 bits, and every caller here passes a sign-extended `int8_t`: for
/// `val = -1` the product is `0xFFFFFEFF`, so the pair written is `{-1, -2}`, not
/// `{-1, -1}`. The two `(uint8_t)REF_NOT_IN_LIST` sites are not this — the cast is to
/// unsigned there — so those are plain fills.
#[inline(always)]
pub fn set_rect_ref(block: &mut [i8; 16], origin: usize, val: i8) {
    let broadcast = (val as i32 as u32).wrapping_mul(0x0101);
    let pair = [broadcast as u8 as i8, (broadcast >> 8) as u8 as i8];
    block[origin] = pair[0];
    block[origin + 1] = pair[1];
    block[origin + 4] = pair[0];
    block[origin + 5] = pair[1];
}

/// Fills the 2x2 4x4-block square whose top-left is `origin` with one motion vector.
#[inline(always)]
pub fn set_rect_mv(block: &mut [[i16; 2]; 16], origin: usize, val: [i16; 2]) {
    block[origin] = val;
    block[origin + 1] = val;
    block[origin + 4] = val;
    block[origin + 5] = val;
}

// ============================================================================
// Mathematical Helper Functions
// ============================================================================

pub use crate::common::macros::WelsMedian;

/// Returns the minimum positive reference index (>= 0), or the other value if negative.
#[inline(always)]
pub fn WELS_MIN_POSITIVE(a: i8, b: i8) -> i8 {
    if a < 0 {
        b
    } else if b < 0 {
        a
    } else {
        std::cmp::min(a, b)
    }
}

// ============================================================================
// Motion Vector Predictor Implementations
// ============================================================================

/// Calculates the predicted motion vector for a P_SKIP macroblock from its spatial neighbors.
pub fn PredPSkipMvFromNeighbor(
    pCurDqLayer: &mut DqLayerState,
    pDec: &PicWriter,
    iMvp: &mut [i16; 2],
) {
    let bTopAvail: bool;
    let bLeftTopAvail: bool;
    let bRightTopAvail: bool;
    let bLeftAvail: bool;

    let iCurXy = pCurDqLayer.iMbXyIndex;
    let iCurX = pCurDqLayer.iMbX;
    let iCurY = pCurDqLayer.iMbY;
    let iCurSliceIdc = *pCurDqLayer.grid.slice_idc.get(iCurXy as usize);

    let mut iLeftXy = 0;
    let mut iTopXy = 0;
    let mut iLeftTopXy = 0;
    let mut iRightTopXy = 0;

    if iCurX != 0 {
        iLeftXy = iCurXy - 1;
        let iLeftSliceIdc = *pCurDqLayer.grid.slice_idc.get(iLeftXy as usize);
        bLeftAvail = iLeftSliceIdc == iCurSliceIdc;
    } else {
        bLeftAvail = false;
    }

    if iCurY != 0 {
        iTopXy = iCurXy - pCurDqLayer.iMbWidth;
        let iTopSliceIdc = *pCurDqLayer.grid.slice_idc.get(iTopXy as usize);
        bTopAvail = iTopSliceIdc == iCurSliceIdc;
        if iCurX != 0 {
            iLeftTopXy = iTopXy - 1;
            let iLeftTopSliceIdc = *pCurDqLayer.grid.slice_idc.get(iLeftTopXy as usize);
            bLeftTopAvail = iLeftTopSliceIdc == iCurSliceIdc;
        } else {
            bLeftTopAvail = false;
        }
        if iCurX != (pCurDqLayer.iMbWidth - 1) {
            iRightTopXy = iTopXy + 1;
            let iRightTopSliceIdc = *pCurDqLayer.grid.slice_idc.get(iRightTopXy as usize);
            bRightTopAvail = iRightTopSliceIdc == iCurSliceIdc;
        } else {
            bRightTopAvail = false;
        }
    } else {
        bTopAvail = false;
        bLeftTopAvail = false;
        bRightTopAvail = false;
    }

    let pMbType = pDec.mb_type_slice();
    let iLeftType = if iCurX != 0 && bLeftAvail {
        pMbType[iLeftXy as usize]
    } else {
        0
    };
    let iTopType = if iCurY != 0 && bTopAvail {
        pMbType[iTopXy as usize]
    } else {
        0
    };
    let iLeftTopType = if iCurX != 0 && iCurY != 0 && bLeftTopAvail {
        pMbType[iLeftTopXy as usize]
    } else {
        0
    };
    let iRightTopType = if iCurX != (pCurDqLayer.iMbWidth - 1) && iCurY != 0 && bRightTopAvail {
        pMbType[iRightTopXy as usize]
    } else {
        0
    };

    let iMvA: [i16; 2];
    let iMvB: [i16; 2];
    let mut iMvC: [i16; 2];
    let iMvD: [i16; 2];
    let iLeftRef: i8;
    let iTopRef: i8;
    let iRightTopRef: i8;
    let iLeftTopRef: i8;

    let mv0_slice = pDec.mv_slice(0);
    let ref0_slice = pDec.ref_index_slice(0);

    // left
    if bLeftAvail && IS_INTER(iLeftType) {
        iMvA = mv0_slice[iLeftXy as usize][3];
        iLeftRef = ref0_slice[iLeftXy as usize][3];
    } else {
        iMvA = [0, 0];
        iLeftRef = if !bLeftAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }
    if iLeftRef == REF_NOT_AVAIL || (iLeftRef == 0 && (iMvA[0] == 0 && iMvA[1] == 0)) {
        *iMvp = [0, 0];
        return;
    }

    // top
    if bTopAvail && IS_INTER(iTopType) {
        iMvB = mv0_slice[iTopXy as usize][12];
        iTopRef = ref0_slice[iTopXy as usize][12];
    } else {
        iMvB = [0, 0];
        iTopRef = if !bTopAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }
    if iTopRef == REF_NOT_AVAIL || (iTopRef == 0 && (iMvB[0] == 0 && iMvB[1] == 0)) {
        *iMvp = [0, 0];
        return;
    }

    // right_top
    if bRightTopAvail && IS_INTER(iRightTopType) {
        iMvC = mv0_slice[iRightTopXy as usize][12];
        iRightTopRef = ref0_slice[iRightTopXy as usize][12];
    } else {
        iMvC = [0, 0];
        iRightTopRef = if !bRightTopAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }

    // left_top
    if bLeftTopAvail && IS_INTER(iLeftTopType) {
        iMvD = mv0_slice[iLeftTopXy as usize][15];
        iLeftTopRef = ref0_slice[iLeftTopXy as usize][15];
    } else {
        iMvD = [0, 0];
        iLeftTopRef = if !bLeftTopAvail {
            REF_NOT_AVAIL
        } else {
            REF_NOT_IN_LIST
        };
    }

    let mut iDiagonalRef = iRightTopRef;
    if iDiagonalRef == REF_NOT_AVAIL {
        iDiagonalRef = iLeftTopRef;
        iMvC = iMvD;
    }

    if iTopRef == REF_NOT_AVAIL && iDiagonalRef == REF_NOT_AVAIL && iLeftRef >= REF_NOT_IN_LIST {
        *iMvp = iMvA;
        return;
    }

    let iMatchRef = (0 == iLeftRef) as i32 + (0 == iTopRef) as i32 + (0 == iDiagonalRef) as i32;
    if 1 == iMatchRef {
        if 0 == iLeftRef {
            *iMvp = iMvA;
        } else if 0 == iTopRef {
            *iMvp = iMvB;
        } else {
            *iMvp = iMvC;
        }
    } else {
        iMvp[0] = WelsMedian(iMvA[0], iMvB[0], iMvC[0]);
        iMvp[1] = WelsMedian(iMvA[1], iMvB[1], iMvC[1]);
    }
}

/// General median motion vector prediction kernel returning the predicted MV by value
/// in registers (`eax` on x86_64) while staying out-of-line to keep
/// `ParseInter{P,B}MotionInfoCabac` compact in L1I.
#[inline(never)]
pub fn pred_mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iPartWidth: usize,
    iRef: i8,
) -> [i16; 2] {
    let kuiLeftIdx = (g_kuiCache30ScanIdx[iPartIdx] - 1) as usize;
    let kuiTopIdx = (g_kuiCache30ScanIdx[iPartIdx] - 6) as usize;
    let kuiRightTopIdx = kuiTopIdx + iPartWidth;
    let kuiLeftTopIdx = kuiTopIdx - 1;

    let kiLeftRef = iRefIndex[listIdx][kuiLeftIdx];
    let kiTopRef = iRefIndex[listIdx][kuiTopIdx];
    let kiRightTopRef = iRefIndex[listIdx][kuiRightTopIdx];
    let kiLeftTopRef = iRefIndex[listIdx][kuiLeftTopIdx];
    let mut iDiagonalRef = kiRightTopRef;

    let iAMV = iMotionVector[listIdx][kuiLeftIdx];
    let iBMV = iMotionVector[listIdx][kuiTopIdx];
    let mut iCMV = iMotionVector[listIdx][kuiRightTopIdx];

    if REF_NOT_AVAIL == iDiagonalRef {
        iDiagonalRef = kiLeftTopRef;
        iCMV = iMotionVector[listIdx][kuiLeftTopIdx];
    }

    let iMatchRef =
        (iRef == kiLeftRef) as i32 + (iRef == kiTopRef) as i32 + (iRef == iDiagonalRef) as i32;

    if REF_NOT_AVAIL == kiTopRef && REF_NOT_AVAIL == iDiagonalRef && kiLeftRef >= REF_NOT_IN_LIST {
        return iAMV;
    }

    if 1 == iMatchRef {
        if iRef == kiLeftRef {
            iAMV
        } else if iRef == kiTopRef {
            iBMV
        } else {
            iCMV
        }
    } else {
        [
            WelsMedian(iAMV[0], iBMV[0], iCMV[0]),
            WelsMedian(iAMV[1], iBMV[1], iCMV[1]),
        ]
    }
}

/// General median motion vector prediction kernel for 4x4, 8x8, or 16x16 block partitions.
#[inline]
pub fn PredMv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iPartWidth: usize,
    iRef: i8,
    iMVP: &mut [i16; 2],
) {
    *iMVP = pred_mv(
        iMotionVector,
        iRefIndex,
        listIdx,
        iPartIdx,
        iPartWidth,
        iRef,
    );
}

/// Motion vector predictor for 8x16 macroblock partitions, returning by value.
#[inline]
pub fn pred_inter_8x16_mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
) -> [i16; 2] {
    if 0 == iPartIdx {
        let kiLeftRef = iRefIndex[listIdx][6];
        if iRef == kiLeftRef {
            return iMotionVector[listIdx][6];
        }
    } else {
        let mut iDiagonalRef = iRefIndex[listIdx][5];
        let mut index = 5;
        if REF_NOT_AVAIL == iDiagonalRef {
            iDiagonalRef = iRefIndex[listIdx][2];
            index = 2;
        }
        if iRef == iDiagonalRef {
            return iMotionVector[listIdx][index];
        }
    }

    pred_mv(iMotionVector, iRefIndex, listIdx, iPartIdx, 2, iRef)
}

/// Motion vector predictor for 8x16 macroblock partitions.
#[inline]
pub fn PredInter8x16Mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
    iMVP: &mut [i16; 2],
) {
    *iMVP = pred_inter_8x16_mv(iMotionVector, iRefIndex, listIdx, iPartIdx, iRef);
}

/// Motion vector predictor for 16x8 macroblock partitions, returning by value.
#[inline]
pub fn pred_inter_16x8_mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
) -> [i16; 2] {
    if 0 == iPartIdx {
        let kiTopRef = iRefIndex[listIdx][1];
        if iRef == kiTopRef {
            return iMotionVector[listIdx][1];
        }
    } else {
        let kiLeftRef = iRefIndex[listIdx][18];
        if iRef == kiLeftRef {
            return iMotionVector[listIdx][18];
        }
    }

    pred_mv(iMotionVector, iRefIndex, listIdx, iPartIdx, 4, iRef)
}

/// Motion vector predictor for 16x8 macroblock partitions.
#[inline]
pub fn PredInter16x8Mv(
    iMotionVector: &[[[i16; 2]; 30]; 2],
    iRefIndex: &[[i8; 30]; 2],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
    iMVP: &mut [i16; 2],
) {
    *iMVP = pred_inter_16x8_mv(iMotionVector, iRefIndex, listIdx, iPartIdx, iRef);
}

// ============================================================================
// B-Slice Direct Mode Implementations
// ============================================================================

/// Retrieves collocated macroblock parameters from a metadata reference for
/// spatial and temporal direct modes.
#[inline]
pub(crate) fn get_colocated_mb_from_ref(
    bDirect8x8InferenceFlag: bool,
    pCurDqLayer: &mut DqLayerState,
    cur_mb_type: MbType,
    coloc_meta: &MbMetaRef<'_>,
    mb_xy: usize,
    mbType: &mut MbType,
    subMbType: &mut SubMbType,
) -> i32 {
    let is8x8 = IS_Inter_8x8(cur_mb_type);
    *mbType = cur_mb_type;

    let mut coloc_mbType = coloc_meta.mb_type[mb_xy];
    if coloc_mbType == MB_TYPE_SKIP {
        coloc_mbType |= MB_TYPE_16x16 | MB_TYPE_P0L0 | MB_TYPE_P1L0;
    }

    // A co-located P_8x8ref0 is stored as MB_TYPE_8x8_REF0 (`g_ksInterPMbTypeInfo[4]`) and is
    // 8x8-partitioned just like MB_TYPE_8x8, so with direct_8x8_inference_flag = 0 it takes the
    // per-4x4 derivation of 8.4.1.2.2 / 8.4.1.2.3 rather than the 8x8-corner branch below.
    // `IS_Inter_8x8` tests only MB_TYPE_8x8 and is not used here; its other call sites mean
    // MB_TYPE_8x8 by it.
    if (coloc_mbType & (MB_TYPE_8x8 | MB_TYPE_8x8_REF0)) != 0 && !bDirect8x8InferenceFlag {
        *subMbType = SUB_MB_TYPE_4x4 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT;
        *mbType |= MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1;
    } else if !is8x8 && (IS_INTER_16x16(coloc_mbType) || IS_INTRA(coloc_mbType)) {
        *subMbType = SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT;
        *mbType |= MB_TYPE_16x16 | MB_TYPE_L0 | MB_TYPE_L1;
    } else {
        *subMbType = SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_DIRECT;
        *mbType |= MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1;
    }

    if IS_INTRA(coloc_mbType) {
        pCurDqLayer.iColocIntra.fill(1);
        return ERR_NONE;
    }
    pCurDqLayer.iColocIntra.fill(0);

    let coloc_mv0 = &coloc_meta.mv[LIST_0][mb_xy];
    let coloc_mv1 = &coloc_meta.mv[LIST_1][mb_xy];
    let coloc_ref0 = &coloc_meta.ref_index[LIST_0][mb_xy];
    let coloc_ref1 = &coloc_meta.ref_index[LIST_1][mb_xy];

    if IS_INTER_16x16(*mbType) {
        let pMv = if IS_TYPE_L1(coloc_mbType) {
            coloc_mv1[0]
        } else {
            [0i16; 2]
        };
        pCurDqLayer.iColocMv[LIST_0][0] = coloc_mv0[0];
        pCurDqLayer.iColocMv[LIST_1][0] = pMv;
        pCurDqLayer.iColocRefIndex[LIST_0][0] = coloc_ref0[0];
        pCurDqLayer.iColocRefIndex[LIST_1][0] = if IS_TYPE_L1(coloc_mbType) {
            coloc_ref1[0]
        } else {
            REF_NOT_IN_LIST
        };
    } else {
        if !bDirect8x8InferenceFlag {
            pCurDqLayer.iColocMv[LIST_0] = *coloc_mv0;
            pCurDqLayer.iColocRefIndex[LIST_0] = *coloc_ref0;
            if IS_TYPE_L1(coloc_mbType) {
                pCurDqLayer.iColocMv[LIST_1] = *coloc_mv1;
                pCurDqLayer.iColocRefIndex[LIST_1] = *coloc_ref1;
            } else {
                // The cast is to `uint8_t` here, so this fill is the plain value.
                pCurDqLayer.iColocRefIndex[LIST_1].fill(REF_NOT_IN_LIST);
            }
        } else {
            let maxList = 1
                + (if (coloc_mbType & MB_TYPE_L1) != 0 {
                    1
                } else {
                    0
                });
            for listIdx in 0..maxList {
                let colocMvPtr = if listIdx == LIST_0 {
                    coloc_mv0
                } else {
                    coloc_mv1
                };
                set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 0, colocMvPtr[0]);
                set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 2, colocMvPtr[3]);
                set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 8, colocMvPtr[12]);
                set_rect_mv(&mut pCurDqLayer.iColocMv[listIdx], 10, colocMvPtr[15]);

                // Sign-extending fill: a negative ref index writes {-1, -2}, not
                // {-1, -1}. See [`set_rect_ref`].
                let colocRefPtr = if listIdx == LIST_0 {
                    coloc_ref0
                } else {
                    coloc_ref1
                };
                set_rect_ref(&mut pCurDqLayer.iColocRefIndex[listIdx], 0, colocRefPtr[0]);
                set_rect_ref(&mut pCurDqLayer.iColocRefIndex[listIdx], 2, colocRefPtr[3]);
                set_rect_ref(&mut pCurDqLayer.iColocRefIndex[listIdx], 8, colocRefPtr[12]);
                set_rect_ref(
                    &mut pCurDqLayer.iColocRefIndex[listIdx],
                    10,
                    colocRefPtr[15],
                );
            }
            if (coloc_mbType & MB_TYPE_L1) == 0 {
                pCurDqLayer.iColocRefIndex[1].fill(REF_NOT_IN_LIST);
            }
        }
    }

    ERR_NONE
}

/// Progressive-reference wrapper for [`get_colocated_mb_from_ref`], waiting until
/// row `iMbY` of the collocated reference picture is published.
#[inline(always)]
pub(crate) fn get_colocated_mb_progressive(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    cur_mb_type: MbType,
    mbType: &mut MbType,
    subMbType: &mut SubMbType,
) -> i32 {
    let needed_rows = (pCurDqLayer.iMbY as usize).saturating_add(1);
    let mb_xy = pCurDqLayer.iMbXyIndex as usize;
    let Ok(meta) = pCtx.coloc_cache.ensure_meta(needed_rows, mb_xy) else {
        *mbType = cur_mb_type;
        return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST);
    };
    let direct_8x8 = pCtx.sps.bDirect8x8InferenceFlag;
    get_colocated_mb_from_ref(
        direct_8x8,
        pCurDqLayer,
        cur_mb_type,
        &meta,
        mb_xy,
        mbType,
        subMbType,
    )
}

/// Derives motion predictors and reference indices for B-slice spatial direct mode.
pub fn PredMvBDirectSpatial(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iMvp: &mut [[i16; 2]; 2],
    ref_idx: &mut [i8; 2],
    subMbType: &mut SubMbType,
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let curMbType = pDec.mb_type(iMbXy);
    let bSkipOrDirect = IS_SKIP(curMbType) || IS_DIRECT(curMbType);

    let mut mbType: MbType = 0;
    let mut sub_mb_type = *subMbType;
    let bIsLongRef = pCurDqLayer.coloc_is_long_ref;
    let ret = get_colocated_mb_progressive(
        pCtx,
        pCurDqLayer,
        curMbType,
        &mut mbType,
        &mut sub_mb_type,
    );
    if ret != ERR_NONE {
        *subMbType = sub_mb_type;
        return ret;
    }

    let (mut mvp, mut ridx) = {
        let slice_idc = pCurDqLayer.grid.slice_idc.as_slice();
        let mb_types = pDec.mb_type_slice();

        let iCurXy = pCurDqLayer.iMbXyIndex;
        let iCurX = pCurDqLayer.iMbX;
        let iCurY = pCurDqLayer.iMbY;
        let iCurSliceIdc = slice_idc[iCurXy as usize];

        let iLeftXy = iCurXy.wrapping_sub(1) as usize;
        let iTopXy = iCurXy.wrapping_sub(pCurDqLayer.iMbWidth) as usize;
        let iRightTopXy = iTopXy.wrapping_add(1);
        let iLeftTopXy = iTopXy.wrapping_sub(1);

        let bLeftAvail = iCurX != 0 && slice_idc[iLeftXy] == iCurSliceIdc;
        let bTopAvail = iCurY != 0 && slice_idc[iTopXy] == iCurSliceIdc;
        let bRightTopAvail = iCurY != 0
            && iCurX != (pCurDqLayer.iMbWidth - 1)
            && slice_idc[iRightTopXy] == iCurSliceIdc;

        let left_inter = bLeftAvail && IS_INTER(mb_types[iLeftXy]);
        let top_inter = bTopAvail && IS_INTER(mb_types[iTopXy]);
        let rt_inter = bRightTopAvail && IS_INTER(mb_types[iRightTopXy]);

        let mut mvp = [[0i16; 2]; 2];
        let mut ridx = [0i8; 2];

        for listIdx in 0..2 {
            let mv_slice = pDec.mv_slice(listIdx);
            let ref_slice = pDec.ref_index_slice(listIdx);

            let (iMvA, iLeftRef) = if left_inter {
                (mv_slice[iLeftXy][3], ref_slice[iLeftXy][3])
            } else {
                (
                    [0, 0],
                    if !bLeftAvail {
                        REF_NOT_AVAIL
                    } else {
                        REF_NOT_IN_LIST
                    },
                )
            };

            let (iMvB, iTopRef) = if top_inter {
                (mv_slice[iTopXy][12], ref_slice[iTopXy][12])
            } else {
                (
                    [0, 0],
                    if !bTopAvail {
                        REF_NOT_AVAIL
                    } else {
                        REF_NOT_IN_LIST
                    },
                )
            };

            let (mut iMvC, mut iDiagonalRef) = if rt_inter {
                (mv_slice[iRightTopXy][12], ref_slice[iRightTopXy][12])
            } else {
                (
                    [0, 0],
                    if !bRightTopAvail {
                        REF_NOT_AVAIL
                    } else {
                        REF_NOT_IN_LIST
                    },
                )
            };

            if REF_NOT_AVAIL == iDiagonalRef {
                let bLeftTopAvail =
                    iCurY != 0 && iCurX != 0 && slice_idc[iLeftTopXy] == iCurSliceIdc;
                if bLeftTopAvail && IS_INTER(mb_types[iLeftTopXy]) {
                    iMvC = mv_slice[iLeftTopXy][15];
                    iDiagonalRef = ref_slice[iLeftTopXy][15];
                } else {
                    iMvC = [0, 0];
                    iDiagonalRef = if !bLeftTopAvail {
                        REF_NOT_AVAIL
                    } else {
                        REF_NOT_IN_LIST
                    };
                }
            }

            let ref_temp = WELS_MIN_POSITIVE(iTopRef, iDiagonalRef);
            let r = WELS_MIN_POSITIVE(iLeftRef, ref_temp);

            if r >= 0 {
                ridx[listIdx] = r;
                let match_count =
                    (iLeftRef == r) as u32 + (iTopRef == r) as u32 + (iDiagonalRef == r) as u32;
                if match_count == 1 {
                    mvp[listIdx] = if iLeftRef == r {
                        iMvA
                    } else if iTopRef == r {
                        iMvB
                    } else {
                        iMvC
                    };
                } else {
                    mvp[listIdx] = [
                        WelsMedian(iMvA[0], iMvB[0], iMvC[0]),
                        WelsMedian(iMvA[1], iMvB[1], iMvC[1]),
                    ];
                }
            } else {
                mvp[listIdx] = [0, 0];
                ridx[listIdx] = REF_NOT_IN_LIST;
            }
        }
        (mvp, ridx)
    };

    // The macroblock-level flags are cleared only under bSkipOrDirect. For B_Skip and
    // B_Direct_16x16 every sub-block is direct, so the macroblock word is the direct result.
    // This function also runs for a B_8x8 with at least one B_Direct_8x8 sub-block, where it
    // derives those sub-blocks only and the macroblock word (g_ksInterBMbTypeInfo[22]:
    // MB_TYPE_8x8 | P0L0 | P0L1 | P1L0 | P1L1) is the union over all four - an explicit
    // B_L1_8x8 beside an L0-only direct sub-block still uses list 1 - and GetColocatedMb()
    // trusts that word when this picture is later some other picture's co-located picture
    // (8.4.1.2.1), where the colZero test of 8.4.1.2.2 and the fallback of 8.4.1.2.3 read it.
    // The per-4x4 reference indices still decide per block: the parsers write REF_NOT_IN_LIST
    // into the unused list of every explicit sub-block. IS_Inter_8x8(mbType) cannot serve as
    // the discriminator, because GetColocatedMb() ORs the direct shape into mbType, so a
    // B_Direct_16x16 over an 8x8-partitioned co-located macroblock carries MB_TYPE_8x8 here
    // too. The subMbType clears are unconditional: that word is what the direct sub-blocks
    // themselves get.
    if ridx[LIST_0] <= REF_NOT_IN_LIST && ridx[LIST_1] <= REF_NOT_IN_LIST {
        ridx[LIST_0] = 0;
        ridx[LIST_1] = 0;
    } else if ridx[LIST_1] < 0 {
        if bSkipOrDirect {
            mbType &= !MB_TYPE_L1;
        }
        sub_mb_type &= !MB_TYPE_L1;
    } else if ridx[LIST_0] < 0 {
        if bSkipOrDirect {
            mbType &= !MB_TYPE_L0;
        }
        sub_mb_type &= !MB_TYPE_L0;
    }
    *pDec.mb_type_mut(iMbXy) = mbType;

    let pMvd = [0i16; 2];

    if IS_INTER_16x16(mbType) {
        if mvp[LIST_0] != [0, 0] || mvp[LIST_1] != [0, 0] {
            if 0 == pCurDqLayer.iColocIntra[0]
                && !bIsLongRef
                && ((pCurDqLayer.iColocRefIndex[LIST_0][0] == 0
                    && (pCurDqLayer.iColocMv[LIST_0][0][0] as i32 + 1) as u32 <= 2
                    && (pCurDqLayer.iColocMv[LIST_0][0][1] as i32 + 1) as u32 <= 2)
                    || (pCurDqLayer.iColocRefIndex[LIST_0][0] < 0
                        && pCurDqLayer.iColocRefIndex[LIST_1][0] == 0
                        && (pCurDqLayer.iColocMv[LIST_1][0][0] as i32 + 1) as u32 <= 2
                        && (pCurDqLayer.iColocMv[LIST_1][0][1] as i32 + 1) as u32 <= 2))
            {
                if 0 >= ridx[0] {
                    mvp[LIST_0] = [0, 0];
                }
                if 0 >= ridx[1] {
                    mvp[LIST_1] = [0, 0];
                }
            }
        }
        UpdateP16x16DirectCabac(pCurDqLayer);
        for listIdx in 0..2 {
            UpdateP16x16MotionInfo(
                pCurDqLayer,
                &mut *pDec,
                listIdx,
                ridx[listIdx],
                &mvp[listIdx],
            );
            UpdateP16x16MvdCabac(pCurDqLayer, &pMvd, listIdx as i32);
        }
    } else if bSkipOrDirect {
        let mut pSubPartCount = [0i8; 4];
        let mut pPartW = [0i8; 4];
        for i in 0..4 {
            let iIdx8 = (i << 2) as i16;
            pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i as usize] = sub_mb_type;
            UpdateP8x8RefIdxCabac(
                pCurDqLayer,
                &mut *pDec,
                iIdx8 as i32,
                ridx[LIST_0],
                LIST_0 as i8,
            );
            UpdateP8x8RefIdxCabac(
                pCurDqLayer,
                &mut *pDec,
                iIdx8 as i32,
                ridx[LIST_1],
                LIST_1 as i8,
            );
            UpdateP8x8DirectCabac(pCurDqLayer, iIdx8 as i32);

            pSubPartCount[i as usize] = g_ksInterBSubMbTypeInfo[0].iPartCount;
            pPartW[i as usize] = g_ksInterBSubMbTypeInfo[0].iPartWidth;

            if IS_SUB_4x4(sub_mb_type) {
                pSubPartCount[i as usize] = 4;
                pPartW[i as usize] = 1;
            }
            FillSpatialDirect8x8Mv(
                pCurDqLayer,
                &mut *pDec,
                iIdx8,
                pSubPartCount[i as usize],
                pPartW[i as usize],
                sub_mb_type,
                bIsLongRef,
                &mvp,
                &ridx,
                None,
                None,
            );
        }
    }

    *iMvp = mvp;
    *ref_idx = ridx;
    *subMbType = sub_mb_type;

    ret
}

/// Derives motion predictors for B-slice temporal direct mode using POC distance scaling.
pub fn PredBDirectTemporal(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iMvp: &mut [[i16; 2]; 2],
    ref_idx: &mut [i8; 2],
    subMbType: &mut SubMbType,
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let curMbType = pDec.mb_type(iMbXy);
    let bSkipOrDirect = IS_SKIP(curMbType) || IS_DIRECT(curMbType);

    let mut mbType: MbType = 0;
    let ret = get_colocated_mb_progressive(
        pCtx,
        pCurDqLayer,
        curMbType,
        &mut mbType,
        subMbType,
    );
    if ret != ERR_NONE {
        return ret;
    }

    *pDec.mb_type_mut(iMbXy) = mbType;
    let pMvd = [0i16; 2];

    if IS_INTER_16x16(mbType) {
        ref_idx[LIST_0] = 0;
        ref_idx[LIST_1] = 0;
        UpdateP16x16DirectCabac(pCurDqLayer);
        UpdateP16x16RefIdx(pCurDqLayer, &mut *pDec, LIST_1 as i32, ref_idx[LIST_1]);
        *iMvp = [[0, 0]; 2];
        if pCurDqLayer.iColocIntra[0] != 0 {
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_0 as i32, &iMvp[LIST_0]);
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_1 as i32, &iMvp[LIST_1]);
            UpdateP16x16RefIdx(pCurDqLayer, &mut *pDec, LIST_0 as i32, ref_idx[LIST_0]);
        } else {
            ref_idx[LIST_0] = 0;
            let colocRefIndexL0 = pCurDqLayer.iColocRefIndex[LIST_0][0];
            let colocList = if colocRefIndexL0 >= 0 {
                ref_idx[LIST_0] = pCurDqLayer.map_col_to_list0(colocRefIndexL0);
                LIST_0
            } else {
                LIST_1
            };
            let mv = pCurDqLayer.iColocMv[colocList][0];
            UpdateP16x16RefIdx(pCurDqLayer, &mut *pDec, LIST_0 as i32, ref_idx[LIST_0]);

            let scale = pCurDqLayer.sLayerInfo.sSliceInLayer.iMvScale[LIST_0]
                [ref_idx[LIST_0] as usize] as i32;
            iMvp[LIST_0][0] = ((scale * (mv[0] as i32) + 128) >> 8) as i16;
            iMvp[LIST_0][1] = ((scale * (mv[1] as i32) + 128) >> 8) as i16;
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_0 as i32, &iMvp[LIST_0]);
            iMvp[LIST_1][0] = iMvp[LIST_0][0].wrapping_sub(mv[0]);
            iMvp[LIST_1][1] = iMvp[LIST_0][1].wrapping_sub(mv[1]);
            UpdateP16x16MotionOnly(pCurDqLayer, &mut *pDec, LIST_1 as i32, &iMvp[LIST_1]);
        }
        UpdateP16x16MvdCabac(pCurDqLayer, &pMvd, LIST_0 as i32);
        UpdateP16x16MvdCabac(pCurDqLayer, &pMvd, LIST_1 as i32);
    } else {
        if bSkipOrDirect {
            let mut pSubPartCount = [0i8; 4];
            let mut pPartW = [0i8; 4];
            for i in 0..4 {
                let iIdx8 = (i << 2) as i16;
                let iScan4Idx = g_kuiScan4[iIdx8 as usize] as usize;
                pCurDqLayer.grid.sub_mb_type.get_mut(iMbXy)[i as usize] = *subMbType;
                let mut colocList = LIST_0;

                ref_idx[LIST_1] = 0;
                UpdateP8x8RefIdxCabac(
                    pCurDqLayer,
                    &mut *pDec,
                    iIdx8 as i32,
                    ref_idx[LIST_1],
                    LIST_1 as i8,
                );
                if pCurDqLayer.iColocIntra[iScan4Idx] != 0 {
                    ref_idx[LIST_0] = 0;
                    UpdateP8x8RefIdxCabac(
                        pCurDqLayer,
                        &mut *pDec,
                        iIdx8 as i32,
                        ref_idx[LIST_0],
                        LIST_0 as i8,
                    );
                    *iMvp = [[0, 0]; 2];
                } else {
                    ref_idx[LIST_0] = 0;
                    let colocRefIndexL0 = pCurDqLayer.iColocRefIndex[LIST_0][iScan4Idx];
                    if colocRefIndexL0 >= 0 {
                        ref_idx[LIST_0] = pCurDqLayer.map_col_to_list0(colocRefIndexL0);
                    } else {
                        colocList = LIST_1;
                    }
                    UpdateP8x8RefIdxCabac(
                        pCurDqLayer,
                        &mut *pDec,
                        iIdx8 as i32,
                        ref_idx[LIST_0],
                        LIST_0 as i8,
                    );
                }
                UpdateP8x8DirectCabac(pCurDqLayer, iIdx8 as i32);

                pSubPartCount[i as usize] = g_ksInterBSubMbTypeInfo[0].iPartCount;
                pPartW[i as usize] = g_ksInterBSubMbTypeInfo[0].iPartWidth;

                if IS_SUB_4x4(*subMbType) {
                    pSubPartCount[i as usize] = 4;
                    pPartW[i as usize] = 1;
                }
                FillTemporalDirect8x8Mv(
                    pCurDqLayer,
                    &mut *pDec,
                    iIdx8,
                    pSubPartCount[i as usize],
                    pPartW[i as usize],
                    *subMbType,
                    ref_idx,
                    colocList,
                    None,
                    None,
                );
            }
        }
    }
    ret
}

// ============================================================================
// Macroblock Motion Cache & Buffer Update Routines
// ============================================================================

/// Updates motion vector and reference index cache for a 16x16 macroblock.
#[inline(always)]
pub fn UpdateP16x16MotionInfo(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    listIdx: usize,
    iRef: i8,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    *pDec.ref_index_mut(listIdx, iMbXy) = [iRef; 16];
    *pDec.mv_mut(listIdx, iMbXy) = [kiMV; 16];
}

/// Updates reference index cache for a 16x16 macroblock.
#[inline(always)]
pub fn UpdateP16x16RefIdx(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    listIdx: i32,
    iRef: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    *pDec.ref_index_mut(listIdx as usize, iMbXy) = [iRef; 16];
}

/// Updates motion vector only cache for a 16x16 macroblock.
#[inline(always)]
pub fn UpdateP16x16MotionOnly(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    listIdx: i32,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    *pDec.mv_mut(listIdx as usize, iMbXy) = [kiMV; 16];
}

/// Updates reference index and motion vector caches for a 16x8 macroblock partition.
#[inline(always)]
pub fn UpdateP16x8MotionInfo(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIndex: &mut [[i8; 30]; LIST_A],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    {
        let mut part_idx = iPartIdx;
        let ref_ptr = pDec.ref_index_mut(listIdx, iMbXy);
        let ref_cache_ptr = &mut iRefIndex[listIdx];
        for _ in 0..2 {
            let kuiScan4Idx = g_kuiScan4[part_idx] as usize;
            let kuiScan4IdxPlus4 = 4 + kuiScan4Idx;
            let kuiCacheIdx = g_kuiCache30ScanIdx[part_idx] as usize;
            let kuiCacheIdxPlus6 = 6 + kuiCacheIdx;

            ref_ptr[kuiScan4Idx] = iRef;
            ref_ptr[kuiScan4Idx + 1] = iRef;
            ref_ptr[kuiScan4IdxPlus4] = iRef;
            ref_ptr[kuiScan4IdxPlus4 + 1] = iRef;

            ref_cache_ptr[kuiCacheIdx] = iRef;
            ref_cache_ptr[kuiCacheIdx + 1] = iRef;
            ref_cache_ptr[kuiCacheIdxPlus6] = iRef;
            ref_cache_ptr[kuiCacheIdxPlus6 + 1] = iRef;

            part_idx += 4;
        }
    }
    let mut part_idx = iPartIdx;
    let mv_ptr = pDec.mv_mut(listIdx, iMbXy);
    let mv_cache_ptr = &mut iMotionVector[listIdx];
    for _ in 0..2 {
        let kuiScan4Idx = g_kuiScan4[part_idx] as usize;
        let kuiScan4IdxPlus4 = 4 + kuiScan4Idx;
        let kuiCacheIdx = g_kuiCache30ScanIdx[part_idx] as usize;
        let kuiCacheIdxPlus6 = 6 + kuiCacheIdx;

        mv_ptr[kuiScan4Idx] = kiMV;
        mv_ptr[1 + kuiScan4Idx] = kiMV;
        mv_ptr[kuiScan4IdxPlus4] = kiMV;
        mv_ptr[1 + kuiScan4IdxPlus4] = kiMV;

        mv_cache_ptr[kuiCacheIdx] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdx] = kiMV;
        mv_cache_ptr[kuiCacheIdxPlus6] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdxPlus6] = kiMV;

        part_idx += 4;
    }
}

/// Updates reference index and motion vector caches for an 8x16 macroblock partition.
#[inline(always)]
pub fn UpdateP8x16MotionInfo(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iMotionVector: &mut [[[i16; 2]; 30]; LIST_A],
    iRefIndex: &mut [[i8; 30]; LIST_A],
    listIdx: usize,
    iPartIdx: usize,
    iRef: i8,
    iMVs: &[i16; 2],
) {
    let kiMV = *iMVs;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    {
        let mut part_idx = iPartIdx;
        let ref_ptr = pDec.ref_index_mut(listIdx, iMbXy);
        let ref_cache_ptr = &mut iRefIndex[listIdx];
        for _ in 0..2 {
            let kuiScan4Idx = g_kuiScan4[part_idx] as usize;
            let kuiCacheIdx = g_kuiCache30ScanIdx[part_idx] as usize;
            let kuiScan4IdxPlus4 = 4 + kuiScan4Idx;
            let kuiCacheIdxPlus6 = 6 + kuiCacheIdx;

            ref_ptr[kuiScan4Idx] = iRef;
            ref_ptr[kuiScan4Idx + 1] = iRef;
            ref_ptr[kuiScan4IdxPlus4] = iRef;
            ref_ptr[kuiScan4IdxPlus4 + 1] = iRef;

            ref_cache_ptr[kuiCacheIdx] = iRef;
            ref_cache_ptr[kuiCacheIdx + 1] = iRef;
            ref_cache_ptr[kuiCacheIdxPlus6] = iRef;
            ref_cache_ptr[kuiCacheIdxPlus6 + 1] = iRef;

            part_idx += 8;
        }
    }
    let mut part_idx = iPartIdx;
    let mv_ptr = pDec.mv_mut(listIdx, iMbXy);
    let mv_cache_ptr = &mut iMotionVector[listIdx];
    for _ in 0..2 {
        let kuiScan4Idx = g_kuiScan4[part_idx] as usize;
        let kuiCacheIdx = g_kuiCache30ScanIdx[part_idx] as usize;
        let kuiScan4IdxPlus4 = 4 + kuiScan4Idx;
        let kuiCacheIdxPlus6 = 6 + kuiCacheIdx;

        mv_ptr[kuiScan4Idx] = kiMV;
        mv_ptr[1 + kuiScan4Idx] = kiMV;
        mv_ptr[kuiScan4IdxPlus4] = kiMV;
        mv_ptr[1 + kuiScan4IdxPlus4] = kiMV;

        mv_cache_ptr[kuiCacheIdx] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdx] = kiMV;
        mv_cache_ptr[kuiCacheIdxPlus6] = kiMV;
        mv_cache_ptr[1 + kuiCacheIdxPlus6] = kiMV;

        part_idx += 8;
    }
}

/// Updates reference index cache for an 8x8 macroblock partition.
#[inline(always)]
pub fn Update8x8RefIdx(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iPartIdx: i16,
    listIdx: usize,
    iRef: i8,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    let pDecRef = pDec.ref_index_mut(listIdx, iMbXy);
    pDecRef[iScan4Idx] = iRef;
    pDecRef[iScan4Idx + 1] = iRef;
    pDecRef[iScan4Idx + 4] = iRef;
    pDecRef[iScan4Idx + 5] = iRef;
}

// ============================================================================
// CABAC Cache Update Helpers
// ============================================================================

pub use crate::decoder::parse_mb_syn_cabac::UpdateP8x8RefIdxCabac;

#[inline(always)]
pub fn UpdateP8x8DirectCabac(pCurDqLayer: &mut DqLayerState, iPartIdx: i32) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let iScan4Idx = g_kuiScan4[iPartIdx as usize] as usize;
    {
        let direct_ptr = pCurDqLayer.grid.direct.get_mut(iMbXy);
        direct_ptr[iScan4Idx] = 1;
        direct_ptr[iScan4Idx + 1] = 1;
        direct_ptr[iScan4Idx + 4] = 1;
        direct_ptr[iScan4Idx + 5] = 1;
    }
}

#[inline(always)]
pub fn UpdateP16x16DirectCabac(pCurDqLayer: &mut DqLayerState) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    *pCurDqLayer.grid.direct.get_mut(iMbXy) = [1; 16];
}

#[inline(always)]
pub fn UpdateP16x16MvdCabac(pCurDqLayer: &mut DqLayerState, pMvd: &[i16; 2], iListIdx: i32) {
    let kMvd = *pMvd;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    *pCurDqLayer.grid.mvd[iListIdx as usize].get_mut(iMbXy) = [kMvd; 16];
}

// ============================================================================
// Direct 8x8 Motion Vector Fill Routines
// ============================================================================

/// Populates motion vectors and clears MVDs for spatial direct 8x8 and 4x4 sub-partitions.
pub fn FillSpatialDirect8x8Mv(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iIdx8: i16,
    iPartCount: i8,
    iPartW: i8,
    subMbType: SubMbType,
    bIsLongRef: bool,
    pMvDirect: &[[i16; 2]; 2],
    iRef: &[i8; 2],
    mut pMotionVector: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
    mut pMvdCache: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
) {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let check_col_zero = pMvDirect[LIST_0] != [0, 0] || pMvDirect[LIST_1] != [0, 0];

    for j in 0..iPartCount as i32 {
        let iPartIdx = (iIdx8 as i32 + j * iPartW as i32) as usize;
        let iScan4Idx = g_kuiScan4[iPartIdx] as usize;
        let iColocIdx = iScan4Idx;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;

        let mut mv_l0 = pMvDirect[LIST_0];
        let mut mv_l1 = pMvDirect[LIST_1];

        if check_col_zero {
            let uiColZeroFlag = (0 == pCurDqLayer.iColocIntra[iColocIdx])
                && !bIsLongRef
                && (pCurDqLayer.iColocRefIndex[LIST_0][iColocIdx] == 0
                    || (pCurDqLayer.iColocRefIndex[LIST_0][iColocIdx] < 0
                        && pCurDqLayer.iColocRefIndex[LIST_1][iColocIdx] == 0));
            if uiColZeroFlag {
                let colocList = if 0 == pCurDqLayer.iColocRefIndex[LIST_0][iColocIdx] {
                    LIST_0
                } else {
                    LIST_1
                };
                let mv = pCurDqLayer.iColocMv[colocList][iColocIdx];
                if (mv[0] as i32 + 1) as u32 <= 2 && (mv[1] as i32 + 1) as u32 <= 2 {
                    if iRef[LIST_0] == 0 {
                        mv_l0 = [0, 0];
                    }
                    if iRef[LIST_1] == 0 {
                        mv_l1 = [0, 0];
                    }
                }
            }
        }

        if IS_SUB_8x8(subMbType) {
            {
                let dec_mv_l0 = pDec.mv_mut(LIST_0, iMbXy);
                dec_mv_l0[iScan4Idx] = mv_l0;
                dec_mv_l0[iScan4Idx + 1] = mv_l0;
                dec_mv_l0[iScan4Idx + 4] = mv_l0;
                dec_mv_l0[iScan4Idx + 4 + 1] = mv_l0;

                let dec_mv_l1 = pDec.mv_mut(LIST_1, iMbXy);
                dec_mv_l1[iScan4Idx] = mv_l1;
                dec_mv_l1[iScan4Idx + 1] = mv_l1;
                dec_mv_l1[iScan4Idx + 4] = mv_l1;
                dec_mv_l1[iScan4Idx + 4 + 1] = mv_l1;
            }
            {
                let mvd_l0 = pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy);
                mvd_l0[iScan4Idx] = [0, 0];
                mvd_l0[iScan4Idx + 1] = [0, 0];
                mvd_l0[iScan4Idx + 4] = [0, 0];
                mvd_l0[iScan4Idx + 4 + 1] = [0, 0];

                let mvd_l1 = pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy);
                mvd_l1[iScan4Idx] = [0, 0];
                mvd_l1[iScan4Idx + 1] = [0, 0];
                mvd_l1[iScan4Idx + 4] = [0, 0];
                mvd_l1[iScan4Idx + 4 + 1] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l0 = &mut pMotionVector[LIST_0];
                mv_cache_l0[iCacheIdx] = mv_l0;
                mv_cache_l0[iCacheIdx + 1] = mv_l0;
                mv_cache_l0[iCacheIdx + 6] = mv_l0;
                mv_cache_l0[iCacheIdx + 6 + 1] = mv_l0;

                let mv_cache_l1 = &mut pMotionVector[LIST_1];
                mv_cache_l1[iCacheIdx] = mv_l1;
                mv_cache_l1[iCacheIdx + 1] = mv_l1;
                mv_cache_l1[iCacheIdx + 6] = mv_l1;
                mv_cache_l1[iCacheIdx + 6 + 1] = mv_l1;
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l0 = &mut pMvdCache[LIST_0];
                mvd_cache_l0[iCacheIdx] = [0, 0];
                mvd_cache_l0[iCacheIdx + 1] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6 + 1] = [0, 0];

                let mvd_cache_l1 = &mut pMvdCache[LIST_1];
                mvd_cache_l1[iCacheIdx] = [0, 0];
                mvd_cache_l1[iCacheIdx + 1] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6 + 1] = [0, 0];
            }
        } else {
            pDec.mv_mut(LIST_0, iMbXy)[iScan4Idx] = mv_l0;
            pDec.mv_mut(LIST_1, iMbXy)[iScan4Idx] = mv_l1;
            {
                pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy)[iScan4Idx] = [0, 0];
                pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy)[iScan4Idx] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                pMotionVector[LIST_0][iCacheIdx] = mv_l0;
                pMotionVector[LIST_1][iCacheIdx] = mv_l1;
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                pMvdCache[LIST_0][iCacheIdx] = [0, 0];
                pMvdCache[LIST_1][iCacheIdx] = [0, 0];
            }
        }
    }
}

/// Calculates and populates temporal direct motion vectors for 8x8 or 4x4 direct sub-partitions.
pub fn FillTemporalDirect8x8Mv(
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    iIdx8: i16,
    iPartCount: i8,
    iPartW: i8,
    subMbType: SubMbType,
    iRef: &[i8; 2],
    colocList: usize,
    mut pMotionVector: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
    mut pMvdCache: Option<&mut [[[i16; 2]; 30]; LIST_A]>,
) {
    let pSlice = &mut pCurDqLayer.sLayerInfo.sSliceInLayer;
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;
    let mut pMvDirect = [[0i16; 2]; 2];

    for j in 0..iPartCount as i32 {
        let iPartIdx = (iIdx8 as i32 + j * iPartW as i32) as usize;
        let iScan4Idx = g_kuiScan4[iPartIdx] as usize;
        let iColocIdx = g_kuiScan4[iPartIdx] as usize;
        let iCacheIdx = g_kuiCache30ScanIdx[iPartIdx] as usize;

        let mv = pCurDqLayer.iColocMv[colocList][iColocIdx];

        let mut pMV = [[0i16; 2]; 2];
        if IS_SUB_8x8(subMbType) {
            if pCurDqLayer.iColocIntra[iColocIdx] == 0 {
                let ref0 = iRef[LIST_0] as usize;
                let scale = pSlice.iMvScale[LIST_0][ref0] as i32;
                pMvDirect[LIST_0][0] = ((scale * (mv[0] as i32) + 128) >> 8) as i16;
                pMvDirect[LIST_0][1] = ((scale * (mv[1] as i32) + 128) >> 8) as i16;
            }
            pMV[0] = pMvDirect[LIST_0];
            pMV[1] = pMV[0];
            {
                let dec_mv_l0 = pDec.mv_mut(LIST_0, iMbXy);
                dec_mv_l0[iScan4Idx] = pMV[0];
                dec_mv_l0[iScan4Idx + 1] = pMV[1];
                dec_mv_l0[iScan4Idx + 4] = pMV[0];
                dec_mv_l0[iScan4Idx + 4 + 1] = pMV[1];
            }
            {
                let mvd_l0 = pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy);
                mvd_l0[iScan4Idx] = [0, 0];
                mvd_l0[iScan4Idx + 1] = [0, 0];
                mvd_l0[iScan4Idx + 4] = [0, 0];
                mvd_l0[iScan4Idx + 4 + 1] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l0 = &mut pMotionVector[LIST_0];
                mv_cache_l0[iCacheIdx] = pMV[0];
                mv_cache_l0[iCacheIdx + 1] = pMV[1];
                mv_cache_l0[iCacheIdx + 6] = pMV[0];
                mv_cache_l0[iCacheIdx + 6 + 1] = pMV[1];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l0 = &mut pMvdCache[LIST_0];
                mvd_cache_l0[iCacheIdx] = [0, 0];
                mvd_cache_l0[iCacheIdx + 1] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6] = [0, 0];
                mvd_cache_l0[iCacheIdx + 6 + 1] = [0, 0];
            }

            if pCurDqLayer.iColocIntra[g_kuiScan4[iIdx8 as usize] as usize] == 0 {
                pMvDirect[LIST_1][0] = pMvDirect[LIST_0][0].wrapping_sub(mv[0]);
                pMvDirect[LIST_1][1] = pMvDirect[LIST_0][1].wrapping_sub(mv[1]);
            }
            pMV[0] = pMvDirect[LIST_1];
            pMV[1] = pMV[0];
            {
                let dec_mv_l1 = pDec.mv_mut(LIST_1, iMbXy);
                dec_mv_l1[iScan4Idx] = pMV[0];
                dec_mv_l1[iScan4Idx + 1] = pMV[1];
                dec_mv_l1[iScan4Idx + 4] = pMV[0];
                dec_mv_l1[iScan4Idx + 4 + 1] = pMV[1];
            }
            {
                let mvd_l1 = pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy);
                mvd_l1[iScan4Idx] = [0, 0];
                mvd_l1[iScan4Idx + 1] = [0, 0];
                mvd_l1[iScan4Idx + 4] = [0, 0];
                mvd_l1[iScan4Idx + 4 + 1] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l1 = &mut pMotionVector[LIST_1];
                mv_cache_l1[iCacheIdx] = pMV[0];
                mv_cache_l1[iCacheIdx + 1] = pMV[1];
                mv_cache_l1[iCacheIdx + 6] = pMV[0];
                mv_cache_l1[iCacheIdx + 6 + 1] = pMV[1];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l1 = &mut pMvdCache[LIST_1];
                mvd_cache_l1[iCacheIdx] = [0, 0];
                mvd_cache_l1[iCacheIdx + 1] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6] = [0, 0];
                mvd_cache_l1[iCacheIdx + 6 + 1] = [0, 0];
            }
        } else {
            if pCurDqLayer.iColocIntra[iColocIdx] == 0 {
                let ref0 = iRef[LIST_0] as usize;
                let scale = pSlice.iMvScale[LIST_0][ref0] as i32;
                pMvDirect[LIST_0][0] = ((scale * (mv[0] as i32) + 128) >> 8) as i16;
                pMvDirect[LIST_0][1] = ((scale * (mv[1] as i32) + 128) >> 8) as i16;
            }
            pMV[0] = pMvDirect[LIST_0];
            pDec.mv_mut(LIST_0, iMbXy)[iScan4Idx] = pMV[0];
            {
                let mvd_l0 = pCurDqLayer.grid.mvd[LIST_0].get_mut(iMbXy);
                mvd_l0[iScan4Idx] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l0 = &mut pMotionVector[LIST_0];
                mv_cache_l0[iCacheIdx] = pMV[0];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l0 = &mut pMvdCache[LIST_0];
                mvd_cache_l0[iCacheIdx] = [0, 0];
            }

            if pCurDqLayer.iColocIntra[iColocIdx] == 0 {
                pMvDirect[LIST_1][0] = pMvDirect[LIST_0][0].wrapping_sub(mv[0]);
                pMvDirect[LIST_1][1] = pMvDirect[LIST_0][1].wrapping_sub(mv[1]);
            }
            pMV[0] = pMvDirect[LIST_1];
            pDec.mv_mut(LIST_1, iMbXy)[iScan4Idx] = pMV[0];
            {
                let mvd_l1 = pCurDqLayer.grid.mvd[LIST_1].get_mut(iMbXy);
                mvd_l1[iScan4Idx] = [0, 0];
            }
            if let Some(pMotionVector) = pMotionVector.as_deref_mut() {
                let mv_cache_l1 = &mut pMotionVector[LIST_1];
                mv_cache_l1[iCacheIdx] = pMV[0];
            }
            if let Some(pMvdCache) = pMvdCache.as_deref_mut() {
                let mvd_cache_l1 = &mut pMvdCache[LIST_1];
                mvd_cache_l1[iCacheIdx] = [0, 0];
            }
        }
    }
}
