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

use crate::decoder::bit_stream::BsReader;
use crate::decoder::decoder_context::{MAX_DPB_COUNT, RECON_COEFF_BATCH, SliceCtx};
use crate::decoder::frame_job::SliceRefBindings;
use crate::decoder::progressive_pic::{MbMetaRef, PicWriter, mc_needed_rows};
use crate::safe::bits::BsCursor;
use crate::safe::plane::{PlaneBandMut, PlaneCursor, PlaneCursorMut, YuvPlaneBands};

// ============================================================================
// Constants & Error Codes
// ============================================================================

use crate::decoder::error_code::*;

pub use crate::common::macros::WELS_CLIP3;

// Reference List Indices
pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;
pub const MV_A: usize = 2;

// Macroblock Types
pub use crate::common::wels_common_defs::{
    MB_TYPE_8x8, MB_TYPE_8x8_REF0, MB_TYPE_8x16, MB_TYPE_16x8, MB_TYPE_16x16, MB_TYPE_DIRECT,
    MB_TYPE_INTER, MB_TYPE_INTRA, MB_TYPE_INTRA_BL, MB_TYPE_INTRA_PCM, MB_TYPE_INTRA4x4,
    MB_TYPE_INTRA8x8, MB_TYPE_INTRA16x16, MB_TYPE_L0, MB_TYPE_L1, MB_TYPE_P0L0, MB_TYPE_P0L1,
    MB_TYPE_P1L0, MB_TYPE_P1L1, MB_TYPE_SKIP,
};
pub const I_PCM_MB_SIZE_IN_BYTE: usize = 16 * 16 + 2 * (8 * 8);

pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;
pub const SUB_MB_TYPE_8x4: u32 = 0x00000002;
pub const SUB_MB_TYPE_4x8: u32 = 0x00000004;
pub const SUB_MB_TYPE_4x4: u32 = 0x00000008;

#[inline(always)]
pub fn IS_INTRA4x4(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA4x4
}

#[inline(always)]
pub fn IS_INTRA8x8(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA8x8
}

#[inline(always)]
pub fn IS_INTRANxN(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA4x4 || mb_type == MB_TYPE_INTRA8x8
}

#[inline(always)]
pub fn IS_INTRA16x16(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA16x16
}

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
pub fn IS_INTER_16x8(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_16x8) != 0
}

#[inline(always)]
pub fn IS_INTER_8x16(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_8x16) != 0
}

#[inline(always)]
pub fn IS_DIRECT(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_DIRECT) != 0
}

#[inline(always)]
pub fn IS_Inter_8x8(mb_type: u32) -> bool {
    (mb_type & (MB_TYPE_8x8 | MB_TYPE_8x8_REF0)) != 0
}

#[inline(always)]
pub fn IS_TYPE_L0(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_L0) != 0
}

#[inline(always)]
pub fn IS_TYPE_L1(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_L1) != 0
}

#[inline(always)]
pub fn IS_DIR(a: u32, part: usize, list: usize) -> bool {
    (a & (MB_TYPE_P0L0 << (part + 2 * list))) != 0
}

#[inline(always)]
pub fn IS_SUB_8x8(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_8x8) != 0
}

#[inline(always)]
pub fn IS_SUB_8x4(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_8x4) != 0
}

#[inline(always)]
pub fn IS_SUB_4x8(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_4x8) != 0
}

#[inline(always)]
pub fn IS_SUB_4x4(sub_type: u32) -> bool {
    (sub_type & SUB_MB_TYPE_4x4) != 0
}

// Residual Properties
pub const I16_LUMA_DC: i32 = 1;
pub const I16_LUMA_AC: i32 = 2;
pub const CHROMA_DC_U: i32 = 7;
pub const CHROMA_DC_V: i32 = 8;
pub const CHROMA_AC_U: i32 = 9;
pub const CHROMA_AC_V: i32 = 10;
pub const LUMA_DC_AC_INTRA: i32 = 11;
pub const LUMA_DC_AC_INTER: i32 = 12;
pub const CHROMA_DC_U_INTER: i32 = 13;
pub const CHROMA_DC_V_INTER: i32 = 14;
pub const CHROMA_AC_U_INTER: i32 = 15;
pub const CHROMA_AC_V_INTER: i32 = 16;
pub const LUMA_DC_AC_INTRA_8: i32 = 17;
pub const LUMA_DC_AC_INTER_8: i32 = 18;

pub const C_PRED_DC: u8 = 0;
pub const MAX_PRED_MODE_ID_CHROMA: i32 = 3;

// ============================================================================
// Lookup Tables
// ============================================================================

pub static g_kuiScan4: [u8; 16] = [0, 1, 4, 5, 2, 3, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15];

pub use crate::common::common_tables::{
    g_kuiCache30ScanIdx, g_kuiCache30ScanIdx as g_kCache30ScanIdx, g_kuiCache48CountScan4Idx,
    g_kuiCache48CountScan4Idx as g_kuiScan8, g_kuiChromaQpTable, g_kuiDequantCoeff,
    g_kuiMbCountScan4Idx,
};

pub static g_kCacheNzcScanIdx: [u8; 27] = [
    9, 10, 17, 18, 11, 12, 19, 20, 25, 26, 33, 34, 27, 28, 35, 36, 14, 15, 22, 23, 38, 39, 46, 47,
    41, 42, 43,
];

pub static g_kuiZigzagScan: [u8; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

pub static g_kuiZigzagScan8x8: [u8; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub static g_kuiLumaDcZigzagScan: [u8; 16] = [
    0, 16, 32, 128, 48, 64, 80, 96, 144, 160, 176, 192, 112, 208, 224, 240,
];

pub static g_kuiChromaDcScan: [u8; 4] = [0, 16, 32, 48];

pub static g_kuiI16CbpTable: [u8; 6] = [0, 16, 32, 15, 31, 47];

/// `g_kuiMatrixV` — `common_tables.cpp:64`. The 8x8 level-scale matrix (Rec.
/// Table 8-15, generated from equations 8-317/8-318) that
/// `WelsCalcDeqCoeffScalingList` multiplies a custom 8x8 scaling list by, at
/// `decode_slice.cpp:1503`.
pub static g_kuiMatrixV: [[[u8; 8]; 8]; 6] = [
    [
        [20, 19, 25, 19, 20, 19, 25, 19],
        [19, 18, 24, 18, 19, 18, 24, 18],
        [25, 24, 32, 24, 25, 24, 32, 24],
        [19, 18, 24, 18, 19, 18, 24, 18],
        [20, 19, 25, 19, 20, 19, 25, 19],
        [19, 18, 24, 18, 19, 18, 24, 18],
        [25, 24, 32, 24, 25, 24, 32, 24],
        [19, 18, 24, 18, 19, 18, 24, 18],
    ],
    [
        [22, 21, 28, 21, 22, 21, 28, 21],
        [21, 19, 26, 19, 21, 19, 26, 19],
        [28, 26, 35, 26, 28, 26, 35, 26],
        [21, 19, 26, 19, 21, 19, 26, 19],
        [22, 21, 28, 21, 22, 21, 28, 21],
        [21, 19, 26, 19, 21, 19, 26, 19],
        [28, 26, 35, 26, 28, 26, 35, 26],
        [21, 19, 26, 19, 21, 19, 26, 19],
    ],
    [
        [26, 24, 33, 24, 26, 24, 33, 24],
        [24, 23, 31, 23, 24, 23, 31, 23],
        [33, 31, 42, 31, 33, 31, 42, 31],
        [24, 23, 31, 23, 24, 23, 31, 23],
        [26, 24, 33, 24, 26, 24, 33, 24],
        [24, 23, 31, 23, 24, 23, 31, 23],
        [33, 31, 42, 31, 33, 31, 42, 31],
        [24, 23, 31, 23, 24, 23, 31, 23],
    ],
    [
        [28, 26, 35, 26, 28, 26, 35, 26],
        [26, 25, 33, 25, 26, 25, 33, 25],
        [35, 33, 45, 33, 35, 33, 45, 33],
        [26, 25, 33, 25, 26, 25, 33, 25],
        [28, 26, 35, 26, 28, 26, 35, 26],
        [26, 25, 33, 25, 26, 25, 33, 25],
        [35, 33, 45, 33, 35, 33, 45, 33],
        [26, 25, 33, 25, 26, 25, 33, 25],
    ],
    [
        [32, 30, 40, 30, 32, 30, 40, 30],
        [30, 28, 38, 28, 30, 28, 38, 28],
        [40, 38, 51, 38, 40, 38, 51, 38],
        [30, 28, 38, 28, 30, 28, 38, 28],
        [32, 30, 40, 30, 32, 30, 40, 30],
        [30, 28, 38, 28, 30, 28, 38, 28],
        [40, 38, 51, 38, 40, 38, 51, 38],
        [30, 28, 38, 28, 30, 28, 38, 28],
    ],
    [
        [36, 34, 46, 34, 36, 34, 46, 34],
        [34, 32, 43, 32, 34, 32, 43, 32],
        [46, 43, 58, 43, 46, 43, 58, 43],
        [34, 32, 43, 32, 34, 32, 43, 32],
        [36, 34, 46, 34, 36, 34, 46, 34],
        [34, 32, 43, 32, 34, 32, 43, 32],
        [46, 43, 58, 43, 46, 43, 58, 43],
        [34, 32, 43, 32, 34, 32, 43, 32],
    ],
];

/// `TagPartMbInfo` — `codec/decoder/core/inc/wels_common_basis.h:235`.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SPartMbInfo {
    pub iType: u32,
    pub iPartCount: i8,
    pub iPartWidth: i8,
}

pub static g_ksInterPMbTypeInfo: [SPartMbInfo; 5] = [
    SPartMbInfo {
        iType: MB_TYPE_16x16,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x8,
        iPartCount: 4,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x8_REF0,
        iPartCount: 4,
        iPartWidth: 4,
    },
];

pub static g_ksInterBMbTypeInfo: [SPartMbInfo; 23] = [
    SPartMbInfo {
        iType: MB_TYPE_DIRECT,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x16 | MB_TYPE_P0L0,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x16 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 4,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x16 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1 | MB_TYPE_P1L0 | MB_TYPE_P1L1,
        iPartCount: 4,
        iPartWidth: 4,
    },
];

/// Table 7.17 — sub-macroblock type values for P slices.
/// `codec/decoder/core/inc/wels_common_basis.h:279`.
pub static g_ksInterPSubMbTypeInfo: [SPartMbInfo; 4] = [
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4,
        iPartCount: 4,
        iPartWidth: 1,
    },
];

/// Table 7.18 — sub-macroblock type values for B slices.
/// `codec/decoder/core/inc/wels_common_basis.h:287`.
pub static g_ksInterBSubMbTypeInfo: [SPartMbInfo; 13] = [
    SPartMbInfo {
        iType: MB_TYPE_DIRECT,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8 | MB_TYPE_P0L0,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 1,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4 | MB_TYPE_P0L0,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8 | MB_TYPE_P0L0,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_8x4 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 2,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x8 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 2,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4 | MB_TYPE_P0L0,
        iPartCount: 4,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4 | MB_TYPE_P0L1,
        iPartCount: 4,
        iPartWidth: 1,
    },
    SPartMbInfo {
        iType: SUB_MB_TYPE_4x4 | MB_TYPE_P0L0 | MB_TYPE_P0L1,
        iPartCount: 4,
        iPartWidth: 1,
    },
];

// ============================================================================
// Function Pointer Types & Block Structures
// ============================================================================

pub type PWelsDecMbFunc = fn(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32;

// ============================================================================
// Core Decoder Structures
// ============================================================================

pub use crate::decoder::parse_mb_syn_cavlc::SWelsNeighAvail;
pub use crate::decoder::slice::EWelsSliceType;

pub use crate::decoder::decoder_core::{DqLayerState, SPredWeightTable};

// ============================================================================
// Neighbor Availability Mapping
// ============================================================================

/// `bConstainedIntraPredFlag`, as a type. (The misspelling is the PPS field's, and the
/// `Constrain0`/`Constrain1` function names'.)
///
/// `Constrain0 = 0` matches the H.264 specification and C OpenH264 enum definitions.
#[repr(u8)]
#[derive(Copy, Clone, PartialEq, Eq, Debug, Default)]
pub enum IntraPredConstraint {
    /// `bConstainedIntraPredFlag == false` — `WelsFillCacheConstrain0IntraNxN`,
    /// `WelsMapNxNNeighToSampleNormal`, `WelsMap16x16NeighToSampleNormal`.
    #[default]
    Constrain0 = 0,
    /// `bConstainedIntraPredFlag == true` — the `Constrain1` trio.
    Constrain1 = 1,
}

impl IntraPredConstraint {
    /// `pPps->bConstainedIntraPredFlag`, the one `if` this type replaces.
    #[inline]
    pub fn from_flag(bConstainedIntraPredFlag: bool) -> Self {
        if bConstainedIntraPredFlag {
            IntraPredConstraint::Constrain1
        } else {
            IntraPredConstraint::Constrain0
        }
    }

    /// `pCtx->pFillInfoCacheIntraNxNFunc (…)`.
    #[inline]
    pub fn FillCacheIntraNxN(
        self,
        pNeighAvail: &SWelsNeighAvail,
        pNonZeroCount: &mut [u8; 48],
        pIntraPredMode: &mut [i8; 48],
        pCurDqLayer: &DqLayerState,
    ) {
        match self {
            IntraPredConstraint::Constrain0 => {
                crate::decoder::parse_mb_syn_cavlc::WelsFillCacheConstrain0IntraNxN(
                    pNeighAvail,
                    pNonZeroCount,
                    pIntraPredMode,
                    pCurDqLayer,
                )
            }
            IntraPredConstraint::Constrain1 => WelsFillCacheConstrain1IntraNxN(
                pNeighAvail,
                pNonZeroCount,
                pIntraPredMode,
                pCurDqLayer,
            ),
        }
    }

    /// `pCtx->pMapNxNNeighToSampleFunc (…)`.
    #[inline]
    pub fn MapNxNNeighToSample(
        self,
        pNeighAvail: &mut SWelsNeighAvail,
        pSampleAvail: &mut [i32; 30],
    ) {
        match self {
            IntraPredConstraint::Constrain0 => {
                WelsMapNxNNeighToSampleNormal(pNeighAvail, pSampleAvail)
            }
            IntraPredConstraint::Constrain1 => {
                WelsMapNxNNeighToSampleConstrain1(pNeighAvail, pSampleAvail)
            }
        }
    }

    /// `pCtx->pMap16x16NeighToSampleFunc (…)`.
    #[inline]
    pub fn Map16x16NeighToSample(self, pNeighAvail: &mut SWelsNeighAvail, pSampleAvail: &mut u8) {
        match self {
            IntraPredConstraint::Constrain0 => {
                WelsMap16x16NeighToSampleNormal(pNeighAvail, pSampleAvail)
            }
            IntraPredConstraint::Constrain1 => {
                WelsMap16x16NeighToSampleConstrain1(pNeighAvail, pSampleAvail)
            }
        }
    }
}

pub extern "C" fn WelsMapNxNNeighToSampleNormal(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut [i32; 30],
) {
    let avail = &*pNeighAvail;
    if avail.iLeftAvail != 0 {
        pSampleAvail[6] = 1;
        pSampleAvail[12] = 1;
        pSampleAvail[18] = 1;
        pSampleAvail[24] = 1;
    }
    if avail.iLeftTopAvail != 0 {
        pSampleAvail[0] = 1;
    }
    if avail.iTopAvail != 0 {
        pSampleAvail[1] = 1;
        pSampleAvail[2] = 1;
        pSampleAvail[3] = 1;
        pSampleAvail[4] = 1;
    }
    if avail.iRightTopAvail != 0 {
        pSampleAvail[5] = 1;
    }
}

pub extern "C" fn WelsMapNxNNeighToSampleConstrain1(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut [i32; 30],
) {
    let avail = &*pNeighAvail;
    if avail.iLeftAvail != 0 && IS_INTRA(avail.iLeftType) {
        pSampleAvail[6] = 1;
        pSampleAvail[12] = 1;
        pSampleAvail[18] = 1;
        pSampleAvail[24] = 1;
    }
    if avail.iLeftTopAvail != 0 && IS_INTRA(avail.iLeftTopType) {
        pSampleAvail[0] = 1;
    }
    if avail.iTopAvail != 0 && IS_INTRA(avail.iTopType) {
        pSampleAvail[1] = 1;
        pSampleAvail[2] = 1;
        pSampleAvail[3] = 1;
        pSampleAvail[4] = 1;
    }
    if avail.iRightTopAvail != 0 && IS_INTRA(avail.iRightTopType) {
        pSampleAvail[5] = 1;
    }
}

pub extern "C" fn WelsMap16x16NeighToSampleNormal(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut u8,
) {
    let avail = &*pNeighAvail;
    let mut mask: u8 = 0;
    if avail.iLeftAvail != 0 {
        mask |= 1 << 2;
    }
    if avail.iLeftTopAvail != 0 {
        mask |= 1 << 1;
    }
    if avail.iTopAvail != 0 {
        mask |= 1;
    }
    *pSampleAvail = mask;
}

pub extern "C" fn WelsMap16x16NeighToSampleConstrain1(
    pNeighAvail: &mut SWelsNeighAvail,
    pSampleAvail: &mut u8,
) {
    let avail = &*pNeighAvail;
    let mut mask: u8 = 0;
    if avail.iLeftAvail != 0 && IS_INTRA(avail.iLeftType) {
        mask |= 1 << 2;
    }
    if avail.iLeftTopAvail != 0 && IS_INTRA(avail.iLeftTopType) {
        mask |= 1 << 1;
    }
    if avail.iTopAvail != 0 && IS_INTRA(avail.iTopType) {
        mask |= 1;
    }
    *pSampleAvail = mask;
}

// ============================================================================
// Macroblock Reconstruction Functions
// ============================================================================

#[inline]
fn slice_array<T, const N: usize>(slice: &[T], offset: usize) -> Option<&[T; N]> {
    slice.get(offset..offset.checked_add(N)?)?.try_into().ok()
}

pub fn WelsMbInterSampleConstruction(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    tcoeff: &[i16; 384],
) -> i32 {
    let ctx = &*pCtx;
    let dq: &mut DqLayerState = pCurDqLayer;
    let iMbXy = dq.iMbXyIndex as usize;
    let (mb_x, mb_y) = (dq.iMbX as isize, dq.iMbY as isize);

    let cbp = *dq.grid.cbp.get(iMbXy) as u8;
    let cbp_luma = cbp & 15;
    let cbp_chroma = cbp >> 4;
    let pTransformSize8x8 = *dq.grid.transform_size8x8_flag.get(iMbXy);
    let pNzc = *dq.grid.nzc.get(iMbXy);

    if cbp_luma != 0 {
        if pTransformSize8x8 {
            if let Some(idct8x8) = ctx.pIdctResAddPredFunc8x8 {
                for i in 0..4 {
                    if (cbp_luma & (1 << i)) != 0 {
                        let iIndex = g_kuiMbCountScan4Idx[i << 2] as usize;
                        if pNzc[iIndex] != 0
                            || pNzc[iIndex + 1] != 0
                            || pNzc[iIndex + 4] != 0
                            || pNzc[iIndex + 5] != 0
                        {
                            let (dx, dy) =
                                (((iIndex % 4) << 2) as isize, ((iIndex >> 2) << 2) as isize);
                            if let Some(rs) = slice_array::<i16, 64>(tcoeff, i << 6) {
                                idct8x8(
                                    &mut dst_planes[0]
                                        .cursor_mut((mb_x << 4) + dx, (mb_y << 4) + dy),
                                    rs,
                                );
                            }
                        }
                    }
                }
            }
        } else if let Some(idct4x4) = ctx.pIdctFourResAddPredFunc {
            for (q, (dx, dy, nz)) in [(0, 0, 0usize), (8, 0, 2), (0, 8, 8), (8, 8, 10)]
                .into_iter()
                .enumerate()
            {
                if (cbp_luma & (1 << q)) != 0 {
                    if let (Some(rs), Some(nzc)) = (
                        slice_array::<i16, 64>(tcoeff, q << 6),
                        slice_array::<i8, 6>(&pNzc, nz),
                    ) {
                        idct4x4(
                            &mut dst_planes[0].cursor_mut((mb_x << 4) + dx, (mb_y << 4) + dy),
                            rs,
                            nzc,
                        );
                    }
                }
            }
        }
    }

    if cbp_chroma != 0 {
        if let Some(idct4x4) = ctx.pIdctFourResAddPredFunc {
            for (plane, (coeff, nz)) in [(256usize, 16usize), (320, 18)].into_iter().enumerate() {
                if let (Some(rs), Some(nzc)) = (
                    slice_array::<i16, 64>(tcoeff, coeff),
                    slice_array::<i8, 6>(&pNzc, nz),
                ) {
                    idct4x4(
                        &mut dst_planes[plane + 1].cursor_mut(mb_x << 3, mb_y << 3),
                        rs,
                        nzc,
                    );
                }
            }
        }
    }

    ERR_NONE
}

// ============================================================================
// Inter prediction — `rec_mb.cpp`
// ============================================================================

/// Where a partition's prediction lands in luma coordinates (`chroma = luma >> 1`),
/// packed into a single 8-byte `#[repr(C)]` register value across MC calls.
#[repr(C)]
#[derive(Clone, Copy)]
struct McDst {
    x: i32,
    y: i32,
}

impl McDst {
    /// The macroblock's own top-left sample.
    #[inline(always)]
    fn mb(iMbX: i32, iMbY: i32) -> Self {
        Self {
            x: iMbX << 4,
            y: iMbY << 4,
        }
    }

    /// A sub-block step in luma coordinates.
    #[inline(always)]
    fn blk(self, x: isize, y: isize) -> Self {
        Self {
            x: self.x + x as i32,
            y: self.y + y as i32,
        }
    }

    #[inline(always)]
    fn luma(self) -> (isize, isize) {
        (self.x as isize, self.y as isize)
    }

    #[inline(always)]
    fn chroma(self) -> (isize, isize) {
        ((self.x as isize) >> 1, (self.y as isize) >> 1)
    }
}

/// Frame dimensions in pixels, packed into one 8-byte register value.
#[repr(C)]
#[derive(Clone, Copy)]
struct McGeom {
    w: i32,
    h: i32,
}

/// Partition origin in pixels, packed into one 8-byte register value.
#[repr(C)]
#[derive(Clone, Copy)]
struct McOff {
    x: i32,
    y: i32,
}

/// LIST_1 bi-prediction MV paired with LIST_0/LIST_1 reference indices (6 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct BiPredRefsMv {
    mv: [i16; 2],
    r0: i8,
    r1: i8,
}

/// `ERR_INFO_REFERENCE_PIC_LOST`, which all three of `GetRefPic`'s failure arms
/// return.
#[inline]
fn ref_pic_lost() -> i32 {
    GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST)
}

#[derive(Clone, Copy)]
enum McError {
    Code(i32),
    RefFailed,
}

/// Pre-resolved reference plane status hoisted once per reconstruction batch.
#[derive(Clone, Copy)]
enum BatchRef<'a> {
    Missing,
    Failed,
    Ready(YuvPlaneBands<'a>),
}

/// Reference plane bands cached across reconstruction batches so completed
/// references resolve once per slice and in-flight entries update incrementally.
struct BatchRefPlanes<'a> {
    refs: [[BatchRef<'a>; MAX_DPB_COUNT]; LIST_A],
    complete_mask: [u32; LIST_A],
}

impl<'a> BatchRefPlanes<'a> {
    #[inline]
    const fn empty() -> Self {
        Self {
            refs: [[BatchRef::Missing; MAX_DPB_COUNT]; LIST_A],
            complete_mask: [0; LIST_A],
        }
    }

    /// Populates any not-yet-complete active reference slots from completed
    /// (zero-atomic cached) references (`in_flight_mask == [0, 0]`).
    #[inline(never)]
    fn fill_cached_full(&mut self, pRefs: &'a SliceRefBindings, is_p: bool, is_b: bool) {
        let active_lists = if is_b {
            LIST_A
        } else if is_p {
            1
        } else {
            0
        };
        for list in 0..active_lists {
            let count = (pRefs.active_counts[list] as usize).min(MAX_DPB_COUNT);
            for idx in 0..count {
                let bit = 1u32 << idx;
                if (self.complete_mask[list] & bit) != 0 {
                    continue;
                }
                self.complete_mask[list] |= bit;
                if let Some(reader) = &pRefs.ref_list[list][idx]
                    && reader.has_planes()
                {
                    if let Some(bands) = reader.cached_full_plane_bands() {
                        self.refs[list][idx] = BatchRef::Ready(YuvPlaneBands::from_bands(bands));
                    } else {
                        let mb_h = reader.pic().mb_dims().mb_height();
                        self.refs[list][idx] = match reader.wait_and_planes(mb_h) {
                            Ok((_, bands)) => BatchRef::Ready(YuvPlaneBands::from_bands(bands)),
                            Err(_) => BatchRef::Failed,
                        };
                    }
                } else {
                    self.refs[list][idx] = BatchRef::Missing;
                }
            }
        }
    }

    /// Updates incomplete reference slots for this batch: already-complete
    /// slots in `complete_mask` are untouched, newly completed slots switch to
    /// full-plane bands once, and active in-flight entries in `in_flight_mask`
    /// wait up to `req_rows[list][idx]`.
    #[inline(never)]
    fn update_for_batch(
        &mut self,
        pRefs: &'a SliceRefBindings,
        req_rows: &[[u16; MAX_DPB_COUNT]; LIST_A],
        in_flight_mask: &[u32; LIST_A],
        is_p: bool,
        is_b: bool,
    ) {
        let active_lists = if is_b {
            LIST_A
        } else if is_p {
            1
        } else {
            0
        };
        for list in 0..active_lists {
            let count = (pRefs.active_counts[list] as usize).min(MAX_DPB_COUNT);
            let mask = in_flight_mask[list];
            for idx in 0..count {
                let bit = 1u32 << idx;
                if (self.complete_mask[list] & bit) != 0 {
                    continue;
                }
                let Some(reader) = &pRefs.ref_list[list][idx] else {
                    self.refs[list][idx] = BatchRef::Missing;
                    self.complete_mask[list] |= bit;
                    continue;
                };
                if !reader.has_planes() {
                    self.refs[list][idx] = BatchRef::Missing;
                    self.complete_mask[list] |= bit;
                    continue;
                }
                if (mask & bit) == 0 {
                    if let Some(bands) = reader.cached_full_plane_bands() {
                        self.refs[list][idx] = BatchRef::Ready(YuvPlaneBands::from_bands(bands));
                    } else {
                        self.refs[list][idx] = BatchRef::Missing;
                    }
                    self.complete_mask[list] |= bit;
                    continue;
                }
                let need = req_rows[list][idx] as usize;
                if need == 0 {
                    // Clear any earlier partial band without marking complete so a
                    // later transition to `!track_in_flight` resolves full bands.
                    self.refs[list][idx] = BatchRef::Missing;
                    continue;
                }
                if let Some(bands) = reader.cached_full_plane_bands() {
                    self.refs[list][idx] = BatchRef::Ready(YuvPlaneBands::from_bands(bands));
                    self.complete_mask[list] |= bit;
                } else {
                    self.refs[list][idx] = match reader.wait_and_planes(need) {
                        Ok((ready, bands)) => {
                            if ready == reader.pic().mb_dims().mb_height() {
                                self.complete_mask[list] |= bit;
                            }
                            BatchRef::Ready(YuvPlaneBands::from_bands(bands))
                        }
                        Err(_) => {
                            self.complete_mask[list] |= bit;
                            BatchRef::Failed
                        }
                    };
                }
            }
        }
    }
}

#[inline(always)]
fn resolve_batch_ref<'a>(
    batch_refs: &'a BatchRefPlanes<'a>,
    listIdx: usize,
    iRefIdx: i8,
) -> Result<&'a YuvPlaneBands<'a>, McError> {
    if iRefIdx < 0 || listIdx >= LIST_A || (iRefIdx as usize) >= MAX_DPB_COUNT {
        return Err(McError::Code(ref_pic_lost()));
    }
    match &batch_refs.refs[listIdx][iRefIdx as usize] {
        BatchRef::Ready(bands) => Ok(bands),
        BatchRef::Failed => Err(McError::RefFailed),
        BatchRef::Missing => Err(McError::Code(ref_pic_lost())),
    }
}

/// Records the maximum quarter-pel bottom coordinate `(full_y + block_h * 4)`
/// for one MC block targeting an in-flight reference in `in_flight_mask`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn note_mc_ref_qpel(
    in_flight_mask: &[u32; LIST_A],
    max_clip_y: i32,
    max_qpel: &mut [[i32; MAX_DPB_COUNT]; LIST_A],
    list: usize,
    ref_idx: i8,
    off_y: i32,
    block_h: i32,
    mv_y: i16,
) {
    let idx = ref_idx as u8 as usize;
    if idx >= MAX_DPB_COUNT || (in_flight_mask[list] & (1u32 << idx)) == 0 {
        return;
    }
    let full_y = ((off_y << 2) + mv_y as i32).min(max_clip_y);
    let end_qpel = full_y + (block_h << 2);
    if end_qpel > max_qpel[list][idx] {
        max_qpel[list][idx] = end_qpel;
    }
}

/// Converts per-batch `max_qpel` maxima into exact `req_rows` once per batch
/// (only visiting bits set in `in_flight_mask`).
#[inline]
fn finalize_batch_req_rows(
    pRefs: &SliceRefBindings,
    in_flight_mask: &[u32; LIST_A],
    max_qpel: &[[i32; MAX_DPB_COUNT]; LIST_A],
) -> [[u16; MAX_DPB_COUNT]; LIST_A] {
    let mut req_rows = [[0u16; MAX_DPB_COUNT]; LIST_A];
    for list in 0..LIST_A {
        let mut m = in_flight_mask[list];
        while m != 0 {
            let idx = m.trailing_zeros() as usize;
            m &= m - 1;
            let end_qpel = max_qpel[list][idx];
            if end_qpel == i32::MIN {
                continue;
            }
            if let Some(reader) = &pRefs.ref_list[list][idx] {
                let pic = reader.pic();
                let ref_mb_h = pic.mb_dims().mb_height();
                let (_, ref_pic_h) = pic.plane_dims(0);
                if ref_mb_h > 0 && ref_pic_h > 0 {
                    req_rows[list][idx] = mc_needed_rows(end_qpel, ref_pic_h, ref_mb_h) as u16;
                }
            }
        }
    }
    req_rows
}

/// Accumulates the exact maximum quarter-pel bottom coordinates for one parsed
/// macroblock into `max_qpel`, skipping already-complete references via
/// `in_flight_mask` and mirroring `GetInterPred` / `GetInterBPred` 1-to-1.
#[inline]
#[allow(clippy::too_many_arguments)]
fn accumulate_mb_ref_qpel(
    in_flight_mask: &[u32; LIST_A],
    max_clip_y: i32,
    dq: &DqLayerState,
    meta: &MbMetaRef<'_>,
    is_p_slice: bool,
    ref_pics_ok: bool,
    mb_xy: usize,
    mb_y: i32,
    max_qpel: &mut [[i32; MAX_DPB_COUNT]; LIST_A],
) {
    let mb_type = meta.mb_type[mb_xy];
    if !IS_INTER(mb_type) {
        return;
    }
    if !ref_pics_ok && *dq.grid.cbp.get(mb_xy) == 0 {
        return;
    }
    let y0 = mb_y << 4;

    if is_p_slice {
        if in_flight_mask[LIST_0] == 0 {
            return;
        }
        let mvs = &meta.mv[LIST_0][mb_xy];
        let rfs = &meta.ref_index[LIST_0][mb_xy];
        match mb_type {
            MB_TYPE_SKIP | MB_TYPE_16x16 => {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rfs[0],
                    y0,
                    16,
                    mvs[0][1],
                );
            }
            MB_TYPE_16x8 => {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rfs[0],
                    y0,
                    8,
                    mvs[0][1],
                );
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rfs[8],
                    y0 + 8,
                    8,
                    mvs[8][1],
                );
            }
            MB_TYPE_8x16 => {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rfs[0],
                    y0,
                    16,
                    mvs[0][1],
                );
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rfs[2],
                    y0,
                    16,
                    mvs[2][1],
                );
            }
            MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
                let subs = *dq.grid.sub_mb_type.get(mb_xy);
                for i in 0..4usize {
                    let sub = subs[i];
                    let y8 = y0 + ((i >> 1) << 3) as i32;
                    let idx8 = ((i >> 1) << 3) + ((i & 1) << 1);
                    let r = rfs[idx8];
                    let r_u = r as u8 as usize;
                    if r_u >= MAX_DPB_COUNT || (in_flight_mask[LIST_0] & (1u32 << r_u)) == 0 {
                        continue;
                    }
                    match sub {
                        SUB_MB_TYPE_8x8 => {
                            note_mc_ref_qpel(
                                in_flight_mask,
                                max_clip_y,
                                max_qpel,
                                LIST_0,
                                r,
                                y8,
                                8,
                                mvs[idx8][1],
                            );
                        }
                        SUB_MB_TYPE_8x4 => {
                            note_mc_ref_qpel(
                                in_flight_mask,
                                max_clip_y,
                                max_qpel,
                                LIST_0,
                                r,
                                y8,
                                4,
                                mvs[idx8][1],
                            );
                            note_mc_ref_qpel(
                                in_flight_mask,
                                max_clip_y,
                                max_qpel,
                                LIST_0,
                                r,
                                y8 + 4,
                                4,
                                mvs[idx8 + 4][1],
                            );
                        }
                        SUB_MB_TYPE_4x8 => {
                            note_mc_ref_qpel(
                                in_flight_mask,
                                max_clip_y,
                                max_qpel,
                                LIST_0,
                                r,
                                y8,
                                8,
                                mvs[idx8][1],
                            );
                            note_mc_ref_qpel(
                                in_flight_mask,
                                max_clip_y,
                                max_qpel,
                                LIST_0,
                                r,
                                y8,
                                8,
                                mvs[idx8 + 1][1],
                            );
                        }
                        SUB_MB_TYPE_4x4 => {
                            for j in 0..4usize {
                                let j_idx = ((j >> 1) << 2) + (j & 1);
                                let y4 = y8 + ((j >> 1) << 2) as i32;
                                note_mc_ref_qpel(
                                    in_flight_mask,
                                    max_clip_y,
                                    max_qpel,
                                    LIST_0,
                                    r,
                                    y4,
                                    4,
                                    mvs[idx8 + j_idx][1],
                                );
                            }
                        }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        return;
    }

    // B-slice inter macroblocks (mirrors `GetInterBPred` 1-to-1).
    let mv0 = &meta.mv[LIST_0][mb_xy];
    let mv1 = &meta.mv[LIST_1][mb_xy];
    let rf0 = &meta.ref_index[LIST_0][mb_xy];
    let rf1 = &meta.ref_index[LIST_1][mb_xy];

    if IS_INTER_16x16(mb_type) {
        if IS_TYPE_L0(mb_type) && IS_TYPE_L1(mb_type) {
            note_mc_ref_qpel(
                in_flight_mask,
                max_clip_y,
                max_qpel,
                LIST_0,
                rf0[0],
                y0,
                16,
                mv0[0][1],
            );
            note_mc_ref_qpel(
                in_flight_mask,
                max_clip_y,
                max_qpel,
                LIST_1,
                rf1[0],
                y0,
                16,
                mv1[0][1],
            );
        } else if (mb_type & MB_TYPE_P0L0) != 0 {
            note_mc_ref_qpel(
                in_flight_mask,
                max_clip_y,
                max_qpel,
                LIST_0,
                rf0[0],
                y0,
                16,
                mv0[0][1],
            );
        } else {
            note_mc_ref_qpel(
                in_flight_mask,
                max_clip_y,
                max_qpel,
                LIST_1,
                rf1[0],
                y0,
                16,
                mv1[0][1],
            );
        }
    } else if IS_INTER_16x8(mb_type) {
        for i in 0..2usize {
            let idx = i << 3;
            let yi = y0 + ((i as i32) << 3);
            if IS_DIR(mb_type, i, LIST_0) {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rf0[idx],
                    yi,
                    8,
                    mv0[idx][1],
                );
            }
            if IS_DIR(mb_type, i, LIST_1) {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_1,
                    rf1[idx],
                    yi,
                    8,
                    mv1[idx][1],
                );
            }
        }
    } else if IS_INTER_8x16(mb_type) {
        for i in 0..2usize {
            let idx = i << 1;
            if IS_DIR(mb_type, i, LIST_0) {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_0,
                    rf0[idx],
                    y0,
                    16,
                    mv0[idx][1],
                );
            }
            if IS_DIR(mb_type, i, LIST_1) {
                note_mc_ref_qpel(
                    in_flight_mask,
                    max_clip_y,
                    max_qpel,
                    LIST_1,
                    rf1[idx],
                    y0,
                    16,
                    mv1[idx][1],
                );
            }
        }
    } else if IS_Inter_8x8(mb_type) {
        let subs = *dq.grid.sub_mb_type.get(mb_xy);
        for i in 0..4usize {
            let sub = subs[i];
            let y8 = y0 + ((i >> 1) << 3) as i32;
            let idx8 = ((i >> 1) << 3) + ((i & 1) << 1);
            let check_list =
                |list: usize,
                 rf: &[i8; 16],
                 mv: &[[i16; 2]; 16],
                 mq: &mut [[i32; MAX_DPB_COUNT]; LIST_A]| {
                    let r = rf[idx8];
                    let r_u = r as u8 as usize;
                    if r_u >= MAX_DPB_COUNT || (in_flight_mask[list] & (1u32 << r_u)) == 0 {
                        return;
                    }
                    if IS_SUB_8x8(sub) {
                        note_mc_ref_qpel(
                            in_flight_mask,
                            max_clip_y,
                            mq,
                            list,
                            r,
                            y8,
                            8,
                            mv[idx8][1],
                        );
                    } else if IS_SUB_8x4(sub) {
                        note_mc_ref_qpel(
                            in_flight_mask,
                            max_clip_y,
                            mq,
                            list,
                            r,
                            y8,
                            4,
                            mv[idx8][1],
                        );
                        note_mc_ref_qpel(
                            in_flight_mask,
                            max_clip_y,
                            mq,
                            list,
                            r,
                            y8 + 4,
                            4,
                            mv[idx8 + 4][1],
                        );
                    } else if IS_SUB_4x8(sub) {
                        note_mc_ref_qpel(
                            in_flight_mask,
                            max_clip_y,
                            mq,
                            list,
                            r,
                            y8,
                            8,
                            mv[idx8][1],
                        );
                        note_mc_ref_qpel(
                            in_flight_mask,
                            max_clip_y,
                            mq,
                            list,
                            r,
                            y8,
                            8,
                            mv[idx8 + 1][1],
                        );
                    } else if IS_SUB_4x4(sub) {
                        for j in 0..4usize {
                            let j_idx = ((j >> 1) << 2) + (j & 1);
                            let y4 = y8 + ((j >> 1) << 2) as i32;
                            note_mc_ref_qpel(
                                in_flight_mask,
                                max_clip_y,
                                mq,
                                list,
                                r,
                                y4,
                                4,
                                mv[idx8 + j_idx][1],
                            );
                        }
                    }
                };
            if IS_TYPE_L0(sub) && in_flight_mask[LIST_0] != 0 {
                check_list(LIST_0, rf0, mv0, max_qpel);
            }
            if IS_TYPE_L1(sub) && in_flight_mask[LIST_1] != 0 {
                check_list(LIST_1, rf1, mv1, max_qpel);
            }
        }
    }
}

/// 384-byte, 16-byte-aligned scratchpad for the LIST_1 hypothesis in B-slice bi-prediction.
///
/// Embedded by value on [`DqLayerState`] so it stays hot in L1 without per-MB zeroing or
/// the heap `SPicture` allocation (`pCtx->pTempDec`) upstream uses.
#[repr(C, align(16))]
#[derive(Debug, Clone)]
pub struct BiPredScratch {
    y: [u8; 16 * 16],
    u: [u8; 8 * 8],
    v: [u8; 8 * 8],
}

impl Default for BiPredScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BiPredScratch {
    #[inline]
    pub const fn new() -> Self {
        Self {
            y: [0; 16 * 16],
            u: [0; 8 * 8],
            v: [0; 8 * 8],
        }
    }

    #[inline(always)]
    fn cursor_y(&self) -> PlaneCursor<'_> {
        PlaneCursor::new(&self.y, 0, 16)
    }

    #[inline(always)]
    fn cursor_u(&self) -> PlaneCursor<'_> {
        PlaneCursor::new(&self.u, 0, 8)
    }

    #[inline(always)]
    fn cursor_v(&self) -> PlaneCursor<'_> {
        PlaneCursor::new(&self.v, 0, 8)
    }

    #[inline(always)]
    fn cursor_y_mut(&mut self) -> PlaneCursorMut<'_> {
        PlaneCursorMut::new(&mut self.y, 0, 16)
    }

    #[inline(always)]
    fn cursors_uv_mut(&mut self) -> (PlaneCursorMut<'_>, PlaneCursorMut<'_>) {
        (
            PlaneCursorMut::new(&mut self.u, 0, 8),
            PlaneCursorMut::new(&mut self.v, 0, 8),
        )
    }
}

#[inline(always)]
fn clip_mc_mv(
    geom: McGeom,
    off: McOff,
    iMVs: [i16; 2],
) -> ((isize, isize), (isize, isize), (i16, i16)) {
    const PADDING_LENGTH: i32 = 32;
    let mut iFullMVx = (off.x << 2) + iMVs[0] as i32;
    let mut iFullMVy = (off.y << 2) + iMVs[1] as i32;
    iFullMVx = WELS_CLIP3(
        iFullMVx,
        (-PADDING_LENGTH + 2) * 4,
        (geom.w + PADDING_LENGTH - 19) * 4,
    );
    iFullMVy = WELS_CLIP3(
        iFullMVy,
        (-PADDING_LENGTH + 2) * 4,
        (geom.h + PADDING_LENGTH - 19) * 4,
    );

    // The luma source coordinate is the quarter-pel vector's integer part. Chroma is
    // the same expression at `>> 3`, the eighth-pel vector's integer part — not half
    // the luma one, because the two shifts round differently on negatives.
    let (sy_luma, sx_luma) = ((iFullMVy >> 2) as isize, (iFullMVx >> 2) as isize);
    let (sy_chroma, sx_chroma) = ((iFullMVy >> 3) as isize, (iFullMVx >> 3) as isize);
    (
        (sx_luma, sy_luma),
        (sx_chroma, sy_chroma),
        (iFullMVx as i16, iFullMVy as i16),
    )
}

/// Cursor-based motion compensation core for disjoint reference and destination planes.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_from_cursors<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    src_y: &PlaneCursor<'_>,
    src_u: &PlaneCursor<'_>,
    src_v: &PlaneCursor<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    at: McDst,
    mvx: i16,
    mvy: i16,
) {
    let (dlx, dly) = at.luma();
    let (dcx, dcy) = at.chroma();
    kernels::mc::mc_luma_const::<W, H, _>(src_y, &mut dst_planes[0].cursor_mut(dlx, dly), mvx, mvy);
    let [_, du_band, dv_band] = dst_planes;
    let (mut du, mut dv) = PlaneBandMut::cursor_mut_pair(du_band, dv_band, dcx, dcy);
    kernels::mc::mc_chroma_uv::<CW, CH, _>(src_u, &mut du, src_v, &mut dv, mvx, mvy);
}

/// Batch-hoisted motion compensation reading directly from pre-waited [`YuvPlaneBands`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn base_mc_batch<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    geom: McGeom,
    src_bands: &YuvPlaneBands<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    at: McDst,
    off: McOff,
    iMVs: [i16; 2],
) {
    let ((sx_luma, sy_luma), (sx_chroma, sy_chroma), (mvx, mvy)) = clip_mc_mv(geom, off, iMVs);
    let (src_y, src_u, src_v) = src_bands.cursors(sx_luma, sy_luma, sx_chroma, sy_chroma);
    mc_from_cursors::<W, H, CW, CH>(&src_y, &src_u, &src_v, dst_planes, at, mvx, mvy);
}

/// Slice-level bi-prediction weighting mode passed into [`base_mc_bipred_batch`].
#[derive(Clone, Copy)]
struct BiPredMode<'a> {
    geom: McGeom,
    pwt: Option<&'a SPredWeightTable>,
    use_weighted: bool,
    idc_is_1: bool,
}

impl BiPredMode<'_> {
    #[inline(always)]
    fn is_equal_avg(&self, r0: i8, r1: i8) -> bool {
        !self.use_weighted
            || (!self.idc_is_1
                && self.pwt.is_some_and(|p| {
                    p.uiLumaLog2WeightDenom == 5
                        && p.uiChromaLog2WeightDenom == 5
                        && r0 >= 0
                        && r1 >= 0
                        && p.iImplicitWeight
                            .get(r0 as usize)
                            .and_then(|row| row.get(r1 as usize))
                            == Some(&32)
                }))
    }
}

/// Cursor-based unweighted/equal-weight bi-prediction blend into `dst_planes` (LIST_0).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn mc_bipred_avg_from_cursors<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    src_y: &PlaneCursor<'_>,
    src_u: &PlaneCursor<'_>,
    src_v: &PlaneCursor<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    at: McDst,
    scratch: &mut BiPredScratch,
    mvx: i16,
    mvy: i16,
) {
    let (dlx, dly) = at.luma();
    let (dcx, dcy) = at.chroma();
    let mut dst_y = dst_planes[0].cursor_mut(dlx, dly);
    if ((mvx | mvy) & 0x03) == 0 {
        kernels::mc::pixel_avg_in_place::<W, H>(&mut dst_y, src_y);
    } else {
        kernels::mc::mc_luma_const::<W, H, _>(src_y, &mut scratch.cursor_y_mut(), mvx, mvy);
        kernels::mc::pixel_avg_in_place::<W, H>(&mut dst_y, &scratch.cursor_y());
    }
    let [_, du_band, dv_band] = dst_planes;
    let (mut du, mut dv) = PlaneBandMut::cursor_mut_pair(du_band, dv_band, dcx, dcy);
    kernels::mc::mc_chroma_uv_avg::<CW, CH, _>(src_u, &mut du, src_v, &mut dv, mvx, mvy);
}

/// Batch-hoisted bi-prediction reading directly from pre-waited [`YuvPlaneBands`].
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn base_mc_bipred_batch<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    src_bands: &YuvPlaneBands<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    at: McDst,
    scratch: &mut BiPredScratch,
    mode: &BiPredMode<'_>,
    off: McOff,
    refs_mv: BiPredRefsMv,
) {
    let ((sx_luma, sy_luma), (sx_chroma, sy_chroma), (mvx, mvy)) =
        clip_mc_mv(mode.geom, off, refs_mv.mv);
    let (src_y, src_u, src_v) = src_bands.cursors(sx_luma, sy_luma, sx_chroma, sy_chroma);
    if mode.is_equal_avg(refs_mv.r0, refs_mv.r1) {
        mc_bipred_avg_from_cursors::<W, H, CW, CH>(
            &src_y, &src_u, &src_v, dst_planes, at, scratch, mvx, mvy,
        );
    } else {
        mc_to_scratch_from_cursors::<W, H, CW, CH>(&src_y, &src_u, &src_v, scratch, mvx, mvy);
        bi_weight_prediction_bands::<W, H, CW, CH>(
            mode.pwt,
            dst_planes,
            at,
            scratch,
            refs_mv.r0 as i32,
            refs_mv.r1 as i32,
            mode.idc_is_1,
        );
    }
}

/// Cursor-based motion compensation of one block into `(0, 0)` of `dst`.
#[inline(always)]
fn mc_to_scratch_from_cursors<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    src_y: &PlaneCursor<'_>,
    src_u: &PlaneCursor<'_>,
    src_v: &PlaneCursor<'_>,
    dst: &mut BiPredScratch,
    mvx: i16,
    mvy: i16,
) {
    kernels::mc::mc_luma_const::<W, H, _>(src_y, &mut dst.cursor_y_mut(), mvx, mvy);
    let (mut du, mut dv) = dst.cursors_uv_mut();
    kernels::mc::mc_chroma_uv::<CW, CH, _>(src_u, &mut du, src_v, &mut dv, mvx, mvy);
}

use crate::simd::kernels;

#[inline(always)]
fn avg_span<const W: usize, const H: usize>(dst: &mut PlaneCursorMut<'_>, src: &PlaneCursor<'_>) {
    kernels::mc::pixel_avg_in_place::<W, H>(dst, src);
}

#[inline(always)]
fn weight_span<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    iLog2denom: i32,
    iWoc: i32,
    iOoc: i32,
) {
    kernels::mc::weight_in_place::<W, H>(dst, iLog2denom, iWoc, iOoc);
}

/// Matches `WeightPrediction` in `rec_mb.cpp`.
#[inline(never)]
fn weight_prediction_bands<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    pwt: Option<&SPredWeightTable>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    at: McDst,
    listIdx: usize,
    iRefIdx: i32,
) {
    let Some(pwt) = pwt.filter(|_| iRefIdx >= 0) else {
        return;
    };
    let ref_idx = iRefIdx as usize;
    let (dlx, dly) = at.luma();
    let (dcx, dcy) = at.chroma();
    // luma
    let iLog2denom = pwt.uiLumaLog2WeightDenom as i32;
    let iWoc = pwt.sPredList[listIdx].iLumaWeight[ref_idx];
    let iOoc = pwt.sPredList[listIdx].iLumaOffset[ref_idx];
    weight_span::<W, H>(
        &mut dst_planes[0].cursor_mut(dlx, dly),
        iLog2denom,
        iWoc,
        iOoc,
    );
    // chroma
    let iLog2denom = pwt.uiChromaLog2WeightDenom as i32;
    for plane in 0..2usize {
        let iWoc = pwt.sPredList[listIdx].iChromaWeight[ref_idx][plane];
        let iOoc = pwt.sPredList[listIdx].iChromaOffset[ref_idx][plane];
        weight_span::<CW, CH>(
            &mut dst_planes[plane + 1].cursor_mut(dcx, dcy),
            iLog2denom,
            iWoc,
            iOoc,
        );
    }
}

#[inline(always)]
fn bi_weight_span<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    iLog2denom: i32,
    iWoc1: i32,
    iOoc1: i32,
    iWoc2: i32,
    iOoc2: i32,
) {
    let offset = (iOoc1 + iOoc2 + 1) >> 1;
    kernels::mc::bi_weight_in_place::<W, H>(dst, src, iLog2denom, iWoc1, iWoc2, offset);
}

/// Band-based weighted bi-prediction blending `tmp` (LIST_1) into `dst_planes` (LIST_0).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn bi_weight_prediction_bands<const W: usize, const H: usize, const CW: usize, const CH: usize>(
    pwt: Option<&SPredWeightTable>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    at: McDst,
    tmp: &BiPredScratch,
    iRefIdx1: i32,
    iRefIdx2: i32,
    bWeightedBipredIdcIs1: bool,
) {
    let Some(pwt) = pwt else {
        return;
    };
    let r1 = iRefIdx1 as usize;
    let r2 = iRefIdx2 as usize;

    let luma_ld = pwt.uiLumaLog2WeightDenom as i32;
    let chroma_ld = pwt.uiChromaLog2WeightDenom as i32;
    let (dlx, dly) = at.luma();
    let (dcx, dcy) = at.chroma();
    let [py, pu, pv] = dst_planes;
    if !bWeightedBipredIdcIs1 {
        // Implicit weighted bi-prediction (weighted_bipred_idc == 2): same weights across Y/U/V,
        // zero offsets. Check equal-weight (32, 32) once for all three planes.
        let w0 = pwt.iImplicitWeight[r1][r2];
        let w1 = 64 - w0;
        let (mut cu, mut cv) = PlaneBandMut::cursor_mut_pair(pu, pv, dcx, dcy);
        if w0 == 32 && luma_ld == 5 && chroma_ld == 5 {
            avg_span::<W, H>(&mut py.cursor_mut(dlx, dly), &tmp.cursor_y());
            avg_span::<CW, CH>(&mut cu, &tmp.cursor_u());
            avg_span::<CW, CH>(&mut cv, &tmp.cursor_v());
        } else {
            kernels::mc::bi_weight_in_place::<W, H>(
                &mut py.cursor_mut(dlx, dly),
                &tmp.cursor_y(),
                luma_ld,
                w0,
                w1,
                0,
            );
            kernels::mc::bi_weight_in_place::<CW, CH>(
                &mut cu,
                &tmp.cursor_u(),
                chroma_ld,
                w0,
                w1,
                0,
            );
            kernels::mc::bi_weight_in_place::<CW, CH>(
                &mut cv,
                &tmp.cursor_v(),
                chroma_ld,
                w0,
                w1,
                0,
            );
        }
        return;
    }

    let (mut cu, mut cv) = PlaneBandMut::cursor_mut_pair(pu, pv, dcx, dcy);
    bi_weight_span::<W, H>(
        &mut py.cursor_mut(dlx, dly),
        &tmp.cursor_y(),
        luma_ld,
        pwt.sPredList[LIST_0].iLumaWeight[r1],
        pwt.sPredList[LIST_0].iLumaOffset[r1],
        pwt.sPredList[LIST_1].iLumaWeight[r2],
        pwt.sPredList[LIST_1].iLumaOffset[r2],
    );
    bi_weight_span::<CW, CH>(
        &mut cu,
        &tmp.cursor_u(),
        chroma_ld,
        pwt.sPredList[LIST_0].iChromaWeight[r1][0],
        pwt.sPredList[LIST_0].iChromaOffset[r1][0],
        pwt.sPredList[LIST_1].iChromaWeight[r2][0],
        pwt.sPredList[LIST_1].iChromaOffset[r2][0],
    );
    bi_weight_span::<CW, CH>(
        &mut cv,
        &tmp.cursor_v(),
        chroma_ld,
        pwt.sPredList[LIST_0].iChromaWeight[r1][1],
        pwt.sPredList[LIST_0].iChromaOffset[r1][1],
        pwt.sPredList[LIST_1].iChromaWeight[r2][1],
        pwt.sPredList[LIST_1].iChromaOffset[r2][1],
    );
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn inter_p_sub8x8_small(
    geom: McGeom,
    src: &YuvPlaneBands<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    blk8: McDst,
    iXOffset: i32,
    iYOffset: i32,
    iSubMBType: u32,
    mv_mb: &[[i16; 2]; 16],
    iIIdx: usize,
    bWeight: bool,
    pwt: Option<&SPredWeightTable>,
    iRefIndex: i8,
) {
    macro_rules! mc_resolved {
        ($at:expr, $x:expr, $y:expr, $w:expr, $h:expr, $mvs:expr) => {{
            let at = $at;
            base_mc_batch::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                geom,
                src,
                dst_planes,
                at,
                McOff { x: $x, y: $y },
                $mvs,
            );
            if bWeight {
                weight_prediction_bands::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                    pwt,
                    dst_planes,
                    at,
                    LIST_0,
                    iRefIndex as i32,
                );
            }
        }};
    }
    match iSubMBType {
        SUB_MB_TYPE_8x4 => {
            mc_resolved!(blk8, iXOffset, iYOffset, 8, 4, mv_mb[iIIdx]);
            mc_resolved!(
                blk8.blk(0, 4),
                iXOffset,
                iYOffset + 4,
                8,
                4,
                mv_mb[iIIdx + 4]
            );
        }
        SUB_MB_TYPE_4x8 => {
            mc_resolved!(blk8, iXOffset, iYOffset, 4, 8, mv_mb[iIIdx]);
            mc_resolved!(
                blk8.blk(4, 0),
                iXOffset + 4,
                iYOffset,
                4,
                8,
                mv_mb[iIIdx + 1]
            );
        }
        SUB_MB_TYPE_4x4 => {
            for j in 0..4usize {
                let iJIdx = ((j >> 1) << 2) + (j & 1);
                let iBlk4X = ((j & 1) << 2) as i32;
                let iBlk4Y = ((j >> 1) << 2) as i32;
                mc_resolved!(
                    blk8.blk(iBlk4X as isize, iBlk4Y as isize),
                    iXOffset + iBlk4X,
                    iYOffset + iBlk4Y,
                    4,
                    4,
                    mv_mb[iIIdx + iJIdx]
                );
            }
        }
        _ => {}
    }
}

/// Inter (motion-compensated) prediction of one P-slice macroblock.
/// Matches `GetInterPred` in `rec_mb.cpp`.
#[inline(never)]
fn GetInterPred(
    batch_refs: &BatchRefPlanes<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    pCurDqLayer: &mut DqLayerState,
) -> Result<(), McError> {
    let iMBXY = pCurDqLayer.iMbXyIndex as usize;
    let iMBType = meta.mb_type[iMBXY];

    let iMBOffsetX = pCurDqLayer.iMbX << 4;
    let iMBOffsetY = pCurDqLayer.iMbY << 4;

    let sh = &pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader;
    let geom = McGeom {
        w: sh.iMbWidth << 4,
        h: sh.iMbHeight << 4,
    };
    let pwt = pCurDqLayer.sPredWeightTable.as_ref();
    let bWeight = pCurDqLayer.bUseWeightPredictionFlag;
    let mb = McDst::mb(pCurDqLayer.iMbX, pCurDqLayer.iMbY);

    macro_rules! mc {
        ($at:expr, $iref:expr, $x:expr, $y:expr, $w:expr, $h:expr, $mvs:expr) => {{
            let src = resolve_batch_ref(batch_refs, LIST_0, $iref)?;
            let at = $at;
            base_mc_batch::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                geom,
                src,
                dst_planes,
                at,
                McOff { x: $x, y: $y },
                $mvs,
            );
            if bWeight {
                weight_prediction_bands::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                    pwt,
                    dst_planes,
                    at,
                    LIST_0,
                    $iref as i32,
                );
            }
        }};
    }

    match iMBType {
        MB_TYPE_SKIP | MB_TYPE_16x16 => {
            let mv0 = meta.mv[0][iMBXY][0];
            let ref0 = meta.ref_index[0][iMBXY][0];
            mc!(mb, ref0, iMBOffsetX, iMBOffsetY, 16, 16, mv0);
        }
        MB_TYPE_16x8 => {
            let mvs = &meta.mv[0][iMBXY];
            let refs = &meta.ref_index[0][iMBXY];
            let (mv0, mv1) = (mvs[0], mvs[8]);
            let (ref0, ref1) = (refs[0], refs[8]);
            mc!(mb, ref0, iMBOffsetX, iMBOffsetY, 16, 8, mv0);
            mc!(mb.blk(0, 8), ref1, iMBOffsetX, iMBOffsetY + 8, 16, 8, mv1);
        }
        MB_TYPE_8x16 => {
            let mvs = &meta.mv[0][iMBXY];
            let refs = &meta.ref_index[0][iMBXY];
            let (mv0, mv1) = (mvs[0], mvs[2]);
            let (ref0, ref1) = (refs[0], refs[2]);
            mc!(mb, ref0, iMBOffsetX, iMBOffsetY, 8, 16, mv0);
            mc!(mb.blk(8, 0), ref1, iMBOffsetX + 8, iMBOffsetY, 8, 16, mv1);
        }
        MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
            let mv_mb = &meta.mv[0][iMBXY];
            let ref_mb = &meta.ref_index[0][iMBXY];
            let pSubMbType = *pCurDqLayer.grid.sub_mb_type.get(iMBXY);
            for i in 0..4usize {
                let iSubMBType = pSubMbType[i];
                let iBlk8X = ((i & 1) << 3) as i32;
                let iBlk8Y = ((i >> 1) << 3) as i32;
                let iXOffset = iMBOffsetX + iBlk8X;
                let iYOffset = iMBOffsetY + iBlk8Y;

                let iIIdx = ((i >> 1) << 3) + ((i & 1) << 1);
                let iRefIndex = ref_mb[iIIdx];
                let blk8 = mb.blk(iBlk8X as isize, iBlk8Y as isize);

                if iSubMBType == SUB_MB_TYPE_8x8 {
                    mc!(blk8, iRefIndex, iXOffset, iYOffset, 8, 8, mv_mb[iIIdx]);
                } else if matches!(
                    iSubMBType,
                    SUB_MB_TYPE_8x4 | SUB_MB_TYPE_4x8 | SUB_MB_TYPE_4x4
                ) {
                    let src = resolve_batch_ref(batch_refs, LIST_0, iRefIndex)?;
                    inter_p_sub8x8_small(
                        geom, src, dst_planes, blk8, iXOffset, iYOffset, iSubMBType, mv_mb, iIIdx,
                        bWeight, pwt, iRefIndex,
                    );
                }
            }
        }
        _ => {}
    }
    Ok(())
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn inter_b_sub8x8_small(
    batch_refs: &BatchRefPlanes<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    scratch: &mut BiPredScratch,
    bi_mode: &BiPredMode<'_>,
    pwt: Option<&SPredWeightTable>,
    bWeightedBipredIdcIs1: bool,
    blk8: McDst,
    iXOffset: i32,
    iYOffset: i32,
    iSubMBType: u32,
    mv: [&[[i16; 2]; 16]; 2],
    rf: [&[i8; 16]; 2],
    iIIdx: usize,
) -> Result<(), McError> {
    let geom = bi_mode.geom;
    macro_rules! mc1_blend {
        ($at:expr, $r0:expr, $r1:expr, $x:expr, $y:expr, $w:expr, $h:expr, $mvs:expr) => {{
            let src1 = resolve_batch_ref(batch_refs, LIST_1, $r1)?;
            base_mc_bipred_batch::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                src1,
                dst_planes,
                $at,
                scratch,
                bi_mode,
                McOff { x: $x, y: $y },
                BiPredRefsMv {
                    mv: $mvs,
                    r0: $r0,
                    r1: $r1,
                },
            );
        }};
    }

    if IS_TYPE_L0(iSubMBType) && IS_TYPE_L1(iSubMBType) {
        let iRefIndex0 = rf[LIST_0][iIIdx];
        let iRefIndex1 = rf[LIST_1][iIIdx];
        let src0 = resolve_batch_ref(batch_refs, LIST_0, iRefIndex0)?;
        if IS_SUB_8x4(iSubMBType) {
            base_mc_batch::<8, 4, 4, 2>(
                geom,
                src0,
                dst_planes,
                blk8,
                McOff {
                    x: iXOffset,
                    y: iYOffset,
                },
                mv[LIST_0][iIIdx],
            );
            mc1_blend!(
                blk8,
                iRefIndex0,
                iRefIndex1,
                iXOffset,
                iYOffset,
                8,
                4,
                mv[LIST_1][iIIdx]
            );
            let lower = blk8.blk(0, 4);
            base_mc_batch::<8, 4, 4, 2>(
                geom,
                src0,
                dst_planes,
                lower,
                McOff {
                    x: iXOffset,
                    y: iYOffset + 4,
                },
                mv[LIST_0][iIIdx + 4],
            );
            mc1_blend!(
                lower,
                iRefIndex0,
                iRefIndex1,
                iXOffset,
                iYOffset + 4,
                8,
                4,
                mv[LIST_1][iIIdx + 4]
            );
        } else if IS_SUB_4x8(iSubMBType) {
            base_mc_batch::<4, 8, 2, 4>(
                geom,
                src0,
                dst_planes,
                blk8,
                McOff {
                    x: iXOffset,
                    y: iYOffset,
                },
                mv[LIST_0][iIIdx],
            );
            mc1_blend!(
                blk8,
                iRefIndex0,
                iRefIndex1,
                iXOffset,
                iYOffset,
                4,
                8,
                mv[LIST_1][iIIdx]
            );
            let right = blk8.blk(4, 0);
            base_mc_batch::<4, 8, 2, 4>(
                geom,
                src0,
                dst_planes,
                right,
                McOff {
                    x: iXOffset + 4,
                    y: iYOffset,
                },
                mv[LIST_0][iIIdx + 1],
            );
            mc1_blend!(
                right,
                iRefIndex0,
                iRefIndex1,
                iXOffset + 4,
                iYOffset,
                4,
                8,
                mv[LIST_1][iIIdx + 1]
            );
        } else if IS_SUB_4x4(iSubMBType) {
            for j in 0..4usize {
                let iJIdx = ((j >> 1) << 2) + (j & 1);
                let iBlk4X = ((j & 1) << 2) as i32;
                let iBlk4Y = ((j >> 1) << 2) as i32;
                let at = blk8.blk(iBlk4X as isize, iBlk4Y as isize);
                base_mc_batch::<4, 4, 2, 2>(
                    geom,
                    src0,
                    dst_planes,
                    at,
                    McOff {
                        x: iXOffset + iBlk4X,
                        y: iYOffset + iBlk4Y,
                    },
                    mv[LIST_0][iIIdx + iJIdx],
                );
                mc1_blend!(
                    at,
                    iRefIndex0,
                    iRefIndex1,
                    iXOffset + iBlk4X,
                    iYOffset + iBlk4Y,
                    4,
                    4,
                    mv[LIST_1][iIIdx + iJIdx]
                );
            }
        }
    } else {
        let listIdx = if IS_TYPE_L0(iSubMBType) {
            LIST_0
        } else {
            LIST_1
        };
        let iRefIndex = rf[listIdx][iIIdx];
        let src = resolve_batch_ref(batch_refs, listIdx, iRefIndex)?;
        if IS_SUB_8x4(iSubMBType) {
            base_mc_batch::<8, 4, 4, 2>(
                geom,
                src,
                dst_planes,
                blk8,
                McOff {
                    x: iXOffset,
                    y: iYOffset,
                },
                mv[listIdx][iIIdx],
            );
            if bWeightedBipredIdcIs1 {
                weight_prediction_bands::<8, 4, 4, 2>(
                    pwt,
                    dst_planes,
                    blk8,
                    listIdx,
                    iRefIndex as i32,
                );
            }
            let lower = blk8.blk(0, 4);
            base_mc_batch::<8, 4, 4, 2>(
                geom,
                src,
                dst_planes,
                lower,
                McOff {
                    x: iXOffset,
                    y: iYOffset + 4,
                },
                mv[listIdx][iIIdx + 4],
            );
            if bWeightedBipredIdcIs1 {
                weight_prediction_bands::<8, 4, 4, 2>(
                    pwt,
                    dst_planes,
                    lower,
                    listIdx,
                    iRefIndex as i32,
                );
            }
        } else if IS_SUB_4x8(iSubMBType) {
            base_mc_batch::<4, 8, 2, 4>(
                geom,
                src,
                dst_planes,
                blk8,
                McOff {
                    x: iXOffset,
                    y: iYOffset,
                },
                mv[listIdx][iIIdx],
            );
            if bWeightedBipredIdcIs1 {
                weight_prediction_bands::<4, 8, 2, 4>(
                    pwt,
                    dst_planes,
                    blk8,
                    listIdx,
                    iRefIndex as i32,
                );
            }
            let right = blk8.blk(4, 0);
            base_mc_batch::<4, 8, 2, 4>(
                geom,
                src,
                dst_planes,
                right,
                McOff {
                    x: iXOffset + 4,
                    y: iYOffset,
                },
                mv[listIdx][iIIdx + 1],
            );
            if bWeightedBipredIdcIs1 {
                weight_prediction_bands::<4, 8, 2, 4>(
                    pwt,
                    dst_planes,
                    right,
                    listIdx,
                    iRefIndex as i32,
                );
            }
        } else if IS_SUB_4x4(iSubMBType) {
            for j in 0..4usize {
                let iJIdx = ((j >> 1) << 2) + (j & 1);
                let iBlk4X = ((j & 1) << 2) as i32;
                let iBlk4Y = ((j >> 1) << 2) as i32;
                let at = blk8.blk(iBlk4X as isize, iBlk4Y as isize);
                base_mc_batch::<4, 4, 2, 2>(
                    geom,
                    src,
                    dst_planes,
                    at,
                    McOff {
                        x: iXOffset + iBlk4X,
                        y: iYOffset + iBlk4Y,
                    },
                    mv[listIdx][iIIdx + iJIdx],
                );
                if bWeightedBipredIdcIs1 {
                    weight_prediction_bands::<4, 4, 2, 2>(
                        pwt,
                        dst_planes,
                        at,
                        listIdx,
                        iRefIndex as i32,
                    );
                }
            }
        }
    }
    Ok(())
}

/// Inter (motion-compensated) prediction of one B-slice macroblock.
/// Matches `GetInterBPred` in `rec_mb.cpp`.
#[inline(never)]
fn GetInterBPred(
    batch_refs: &BatchRefPlanes<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    pCurDqLayer: &mut DqLayerState,
    bWeightedBipredIdcIs1: bool,
) -> Result<(), McError> {
    let iMBXY = pCurDqLayer.iMbXyIndex as usize;
    let iMBType = meta.mb_type[iMBXY];

    let iMBOffsetX = pCurDqLayer.iMbX << 4;
    let iMBOffsetY = pCurDqLayer.iMbY << 4;

    let sh = &pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader;
    let geom = McGeom {
        w: sh.iMbWidth << 4,
        h: sh.iMbHeight << 4,
    };
    let pwt = pCurDqLayer.sPredWeightTable.as_ref();
    let bi_mode = BiPredMode {
        geom,
        pwt,
        use_weighted: pCurDqLayer.bUseWeightedBiPredIdc,
        idc_is_1: bWeightedBipredIdcIs1,
    };
    let mb = McDst::mb(pCurDqLayer.iMbX, pCurDqLayer.iMbY);
    let scratch = &mut pCurDqLayer.bi_pred_scratch;

    /// LIST_0's hypothesis, into `dst_planes`.
    macro_rules! mc0 {
        ($at:expr, $list:expr, $iref:expr, $x:expr, $y:expr, $w:expr, $h:expr, $mvs:expr) => {{
            let src = resolve_batch_ref(batch_refs, $list, $iref)?;
            base_mc_batch::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                geom,
                src,
                dst_planes,
                $at,
                McOff { x: $x, y: $y },
                $mvs,
            );
        }};
    }
    /// LIST_0's hypothesis followed by explicit weighting, holding a single tail borrow.
    macro_rules! mc0_weighted {
        ($at:expr, $list:expr, $iref:expr, $x:expr, $y:expr, $w:expr, $h:expr, $mvs:expr) => {{
            let src = resolve_batch_ref(batch_refs, $list, $iref)?;
            base_mc_batch::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                geom,
                src,
                dst_planes,
                $at,
                McOff { x: $x, y: $y },
                $mvs,
            );
            if bWeightedBipredIdcIs1 {
                weight_prediction_bands::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                    pwt,
                    dst_planes,
                    $at,
                    $list,
                    $iref as i32,
                );
            }
        }};
    }
    /// LIST_1's hypothesis + blend into `dst_planes` for a bi-predicted partition.
    macro_rules! mc1_blend {
        ($at:expr, $r0:expr, $r1:expr, $x:expr, $y:expr, $w:expr, $h:expr, $mvs:expr) => {{
            let src1 = resolve_batch_ref(batch_refs, LIST_1, $r1)?;
            base_mc_bipred_batch::<$w, $h, { $w >> 1 }, { $h >> 1 }>(
                src1,
                dst_planes,
                $at,
                scratch,
                &bi_mode,
                McOff { x: $x, y: $y },
                BiPredRefsMv {
                    mv: $mvs,
                    r0: $r0,
                    r1: $r1,
                },
            );
        }};
    }

    if IS_INTER_16x16(iMBType) {
        if IS_TYPE_L0(iMBType) && IS_TYPE_L1(iMBType) {
            let mv0 = meta.mv[LIST_0][iMBXY][0];
            let iRefIndex0 = meta.ref_index[LIST_0][iMBXY][0];
            let mv1 = meta.mv[LIST_1][iMBXY][0];
            let iRefIndex1 = meta.ref_index[LIST_1][iMBXY][0];
            mc0!(mb, LIST_0, iRefIndex0, iMBOffsetX, iMBOffsetY, 16, 16, mv0);
            mc1_blend!(
                mb, iRefIndex0, iRefIndex1, iMBOffsetX, iMBOffsetY, 16, 16, mv1
            );
        } else {
            let listIdx = if (iMBType & MB_TYPE_P0L0) != 0 {
                LIST_0
            } else {
                LIST_1
            };
            let mv0 = meta.mv[listIdx][iMBXY][0];
            let iRefIndex = meta.ref_index[listIdx][iMBXY][0];
            mc0_weighted!(mb, listIdx, iRefIndex, iMBOffsetX, iMBOffsetY, 16, 16, mv0);
        }
    } else if IS_INTER_16x8(iMBType) {
        let mv0 = [meta.mv[LIST_0][iMBXY][0], meta.mv[LIST_0][iMBXY][8]];
        let mv1 = [meta.mv[LIST_1][iMBXY][0], meta.mv[LIST_1][iMBXY][8]];
        let rf0 = [
            meta.ref_index[LIST_0][iMBXY][0],
            meta.ref_index[LIST_0][iMBXY][8],
        ];
        let rf1 = [
            meta.ref_index[LIST_1][iMBXY][0],
            meta.ref_index[LIST_1][iMBXY][8],
        ];
        for i in 0..2usize {
            let at = mb.blk(0, (i as isize) << 3);
            let iYOffset = iMBOffsetY + ((i as i32) << 3);
            let bL0 = IS_DIR(iMBType, i, LIST_0);
            let bL1 = IS_DIR(iMBType, i, LIST_1);
            let iRefIndex0 = rf0[i];
            let iRefIndex1 = rf1[i];
            if bL0 && bL1 {
                mc0!(at, LIST_0, iRefIndex0, iMBOffsetX, iYOffset, 16, 8, mv0[i]);
                mc1_blend!(
                    at, iRefIndex0, iRefIndex1, iMBOffsetX, iYOffset, 16, 8, mv1[i]
                );
            } else if bL0 {
                mc0_weighted!(at, LIST_0, iRefIndex0, iMBOffsetX, iYOffset, 16, 8, mv0[i]);
            } else if bL1 {
                mc0_weighted!(at, LIST_1, iRefIndex1, iMBOffsetX, iYOffset, 16, 8, mv1[i]);
            }
        }
    } else if IS_INTER_8x16(iMBType) {
        let mv0 = [meta.mv[LIST_0][iMBXY][0], meta.mv[LIST_0][iMBXY][2]];
        let mv1 = [meta.mv[LIST_1][iMBXY][0], meta.mv[LIST_1][iMBXY][2]];
        let rf0 = [
            meta.ref_index[LIST_0][iMBXY][0],
            meta.ref_index[LIST_0][iMBXY][2],
        ];
        let rf1 = [
            meta.ref_index[LIST_1][iMBXY][0],
            meta.ref_index[LIST_1][iMBXY][2],
        ];
        for i in 0..2usize {
            let at = mb.blk((i as isize) << 3, 0);
            let iXOffset = iMBOffsetX + if i != 0 { 8 } else { 0 };
            let bL0 = IS_DIR(iMBType, i, LIST_0);
            let bL1 = IS_DIR(iMBType, i, LIST_1);
            let iRefIndex0 = rf0[i];
            let iRefIndex1 = rf1[i];
            if bL0 && bL1 {
                mc0!(at, LIST_0, iRefIndex0, iXOffset, iMBOffsetY, 8, 16, mv0[i]);
                mc1_blend!(
                    at, iRefIndex0, iRefIndex1, iXOffset, iMBOffsetY, 8, 16, mv1[i]
                );
            } else if bL0 {
                mc0_weighted!(at, LIST_0, iRefIndex0, iXOffset, iMBOffsetY, 8, 16, mv0[i]);
            } else if bL1 {
                mc0_weighted!(at, LIST_1, iRefIndex1, iXOffset, iMBOffsetY, 8, 16, mv1[i]);
            }
        }
    } else if IS_Inter_8x8(iMBType) {
        let mv = [&meta.mv[LIST_0][iMBXY], &meta.mv[LIST_1][iMBXY]];
        let rf = [
            &meta.ref_index[LIST_0][iMBXY],
            &meta.ref_index[LIST_1][iMBXY],
        ];
        let pSubMbType = *pCurDqLayer.grid.sub_mb_type.get(iMBXY);
        for i in 0..4usize {
            let iSubMBType = pSubMbType[i];
            let iBlk8X = ((i & 1) << 3) as i32;
            let iBlk8Y = ((i >> 1) << 3) as i32;
            let iXOffset = iMBOffsetX + iBlk8X;
            let iYOffset = iMBOffsetY + iBlk8Y;

            let iIIdx = ((i >> 1) << 3) + ((i & 1) << 1);
            let blk8 = mb.blk(iBlk8X as isize, iBlk8Y as isize);

            if IS_SUB_8x8(iSubMBType) {
                if IS_TYPE_L0(iSubMBType) && IS_TYPE_L1(iSubMBType) {
                    let iRefIndex0 = rf[LIST_0][iIIdx];
                    let iRefIndex1 = rf[LIST_1][iIIdx];
                    mc0!(
                        blk8,
                        LIST_0,
                        iRefIndex0,
                        iXOffset,
                        iYOffset,
                        8,
                        8,
                        mv[LIST_0][iIIdx]
                    );
                    mc1_blend!(
                        blk8,
                        iRefIndex0,
                        iRefIndex1,
                        iXOffset,
                        iYOffset,
                        8,
                        8,
                        mv[LIST_1][iIIdx]
                    );
                } else {
                    let listIdx = if IS_TYPE_L0(iSubMBType) {
                        LIST_0
                    } else {
                        LIST_1
                    };
                    let iRefIndex = rf[listIdx][iIIdx];
                    mc0_weighted!(
                        blk8,
                        listIdx,
                        iRefIndex,
                        iXOffset,
                        iYOffset,
                        8,
                        8,
                        mv[listIdx][iIIdx]
                    );
                }
            } else if IS_SUB_8x4(iSubMBType) || IS_SUB_4x8(iSubMBType) || IS_SUB_4x4(iSubMBType) {
                inter_b_sub8x8_small(
                    batch_refs,
                    dst_planes,
                    scratch,
                    &bi_mode,
                    pwt,
                    bWeightedBipredIdcIs1,
                    blk8,
                    iXOffset,
                    iYOffset,
                    iSubMBType,
                    mv,
                    rf,
                    iIIdx,
                )?;
            }
        }
    }
    Ok(())
}

/// Pre-resolved slice-constant flags hoisted out of the per-MB reconstruction loop.
#[derive(Clone, Copy)]
struct SliceReconFlags {
    is_p_slice: bool,
    weighted_bipred_idc_is_1: bool,
    ref_pics_ok: bool,
}

#[inline]
fn inter_pred(
    flags: SliceReconFlags,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    batch_refs: &BatchRefPlanes<'_>,
    pCurDqLayer: &mut DqLayerState,
) -> Result<(), McError> {
    if flags.is_p_slice {
        return GetInterPred(batch_refs, dst_planes, meta, pCurDqLayer);
    }
    GetInterBPred(
        batch_refs,
        dst_planes,
        meta,
        pCurDqLayer,
        flags.weighted_bipred_idc_is_1,
    )
}

fn WelsMbInterConstruction(
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    batch_refs: &BatchRefPlanes<'_>,
    pCurDqLayer: &mut DqLayerState,
    flags: SliceReconFlags,
    tcoeff: &[i16; 384],
) -> Result<(), McError> {
    inter_pred(flags, dst_planes, meta, batch_refs, pCurDqLayer)?;

    // Do not clamp `dq.grid.nzc` to 0/1 here: fused per-MB reconstruction runs
    // during entropy decoding while CAVLC still reads neighbor `TotalCoeff` values
    // to compute `nC`, and deblocking tests `nzc != 0` directly.
    WelsMbInterSampleConstruction(pCtx, pCurDqLayer, dst_planes, tcoeff);

    Ok(())
}

/// MC-only reconstruction for inter macroblocks with cbp == 0 (incl. skip).
/// Matches `WelsMbInterPrediction` in `decode_slice.cpp`.
fn WelsMbInterPrediction(
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    batch_refs: &BatchRefPlanes<'_>,
    pCurDqLayer: &mut DqLayerState,
    flags: SliceReconFlags,
) -> Result<(), McError> {
    inter_pred(flags, dst_planes, meta, batch_refs, pCurDqLayer)
}

/// Sample coordinates of 4x4 block `i` inside its macroblock — `iDecBlockOffsetArray`
/// with the stride factored out (`i4_luma_ichroma_addr_table`'s `(x, y)` before it
/// multiplied `y` by the stride and shifted).
#[inline]
pub(crate) fn blk4_xy(i: usize) -> (isize, isize) {
    let a = g_kuiScan8[i] as usize - g_kuiScan8[0] as usize;
    (((a & 0x07) << 2) as isize, ((a >> 3) << 2) as isize)
}

pub fn RecChroma(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    let pIdctFourResAddPredFunc = pCtx.pIdctFourResAddPredFunc;
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let uiCbpC = if pCtx.uiChromaFormatIdc() != 0 {
        ((*pDqLayer.grid.cbp.get(iMBXY as usize)) as u8) >> 4
    } else {
        0
    };

    if uiCbpC == 1 || uiCbpC == 2 {
        if let Some(func) = pIdctFourResAddPredFunc {
            let pNzc = *pDqLayer.grid.nzc.get(iMBXY as usize);
            for i in 0..2 {
                if let (Some(rs), Some(nzc)) = (
                    slice_array::<i16, 64>(tcoeff, 256 + (i << 6)),
                    slice_array::<i8, 6>(&pNzc, 16 + 2 * i),
                ) {
                    func(
                        &mut dst_planes[i + 1].cursor_mut(mb_x << 3, mb_y << 3),
                        rs,
                        nzc,
                    );
                }
            }
        }
    }
    ERR_NONE
}

pub fn RecI4x4Luma(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    let pIntra4x4PredMode = *pDqLayer.grid.intra4x4_final_mode.get(iMBXY as usize);
    let pNzc = *pDqLayer.grid.nzc.get(iMBXY as usize);
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let pIdctResAddPredFunc = pCtx.pIdctResAddPredFunc;

    for i in 0..16 {
        let (dx, dy) = blk4_xy(i);
        let (x, y) = ((mb_x << 4) + dx, (mb_y << 4) + dy);
        let uiMode = pIntra4x4PredMode[g_kuiMbCountScan4Idx[i] as usize] as usize;

        if let Some(func) = pCtx.pGetI4x4LumaPredFunc[uiMode] {
            func(&mut dst_planes[0].cursor_mut(x, y));
        }

        let nzc_idx = g_kuiMbCountScan4Idx[i] as usize;
        if pNzc[nzc_idx] != 0 {
            if let Some(idct_func) = pIdctResAddPredFunc {
                if let Some(rs) = slice_array::<i16, 16>(tcoeff, i << 4) {
                    idct_func(&mut dst_planes[0].cursor_mut(x, y), rs);
                }
            }
        }
    }
    ERR_NONE
}

pub fn RecI4x4Chroma(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    let iChromaPredMode = *pDqLayer.grid.chroma_pred_mode.get(iMBXY as usize) as usize;
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);

    if let Some(func) = pCtx.pGetIChromaPredFunc[iChromaPredMode] {
        func(&mut dst_planes[1].cursor_mut(mb_x << 3, mb_y << 3));
        func(&mut dst_planes[2].cursor_mut(mb_x << 3, mb_y << 3));
    }

    RecChroma(iMBXY, pCtx, dst_planes, pDqLayer, tcoeff)
}

pub fn RecI4x4Mb(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    RecI4x4Luma(iMBXY, pCtx, dst_planes, pDqLayer, tcoeff);
    RecI4x4Chroma(iMBXY, pCtx, dst_planes, pDqLayer, tcoeff);
    ERR_NONE
}

pub fn RecI8x8Luma(
    iMbXy: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    let pIntra8x8PredMode = *pDqLayer.grid.intra4x4_final_mode.get(iMbXy as usize);
    let pNzc = *pDqLayer.grid.nzc.get(iMbXy as usize);
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let pIdctResAddPredFunc = pCtx.pIdctResAddPredFunc8x8;

    let avail = *pDqLayer.grid.intra_nxn_avail_flag.get(iMbXy as usize);
    let bTLAvail: [bool; 4] = [
        (avail & 0x02) != 0,
        (avail & 0x01) != 0,
        (avail & 0x04) != 0,
        true,
    ];
    let bTRAvail: [bool; 4] = [(avail & 0x01) != 0, (avail & 0x08) != 0, true, false];

    for i in 0..4 {
        let (dx, dy) = blk4_xy(i << 2);
        let (x, y) = ((mb_x << 4) + dx, (mb_y << 4) + dy);
        let uiMode = pIntra8x8PredMode[g_kuiMbCountScan4Idx[i << 2] as usize] as usize;

        if let Some(func) = pCtx.pGetI8x8LumaPredFunc[uiMode] {
            func(
                &mut dst_planes[0].cursor_mut(x, y),
                bTLAvail[i],
                bTRAvail[i],
            );
        }

        let iIndex = g_kuiMbCountScan4Idx[i << 2] as usize;
        if pNzc[iIndex] != 0
            || pNzc[iIndex + 1] != 0
            || pNzc[iIndex + 4] != 0
            || pNzc[iIndex + 5] != 0
        {
            if let Some(idct_func) = pIdctResAddPredFunc {
                if let Some(rs) = slice_array::<i16, 64>(tcoeff, i << 6) {
                    idct_func(&mut dst_planes[0].cursor_mut(x, y), rs);
                }
            }
        }
    }
    ERR_NONE
}

pub fn RecI8x8Mb(
    iMbXy: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    RecI8x8Luma(iMbXy, pCtx, dst_planes, pDqLayer, tcoeff);
    RecI4x4Chroma(iMbXy, pCtx, dst_planes, pDqLayer, tcoeff);
    ERR_NONE
}

pub fn RecI16x16Mb(
    iMBXY: i32,
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    pDqLayer: &mut DqLayerState,
    tcoeff: &[i16; 384],
) -> i32 {
    let iI16x16PredMode = pDqLayer.grid.intra_pred_mode.get(iMBXY as usize)[7] as usize;
    let iChromaPredMode = *pDqLayer.grid.chroma_pred_mode.get(iMBXY as usize) as usize;
    let (mb_x, mb_y) = (pDqLayer.iMbX as isize, pDqLayer.iMbY as isize);
    let pIdctFourResAddPredFunc = pCtx.pIdctFourResAddPredFunc;
    let pNzc = *pDqLayer.grid.nzc.get(iMBXY as usize);

    if let Some(func) = pCtx.pGetI16x16LumaPredFunc[iI16x16PredMode] {
        func(&mut dst_planes[0].cursor_mut(mb_x << 4, mb_y << 4));
    }

    if let Some(idct_func) = pIdctFourResAddPredFunc {
        for (q, (dx, dy, nz)) in [(0isize, 0isize, 0usize), (8, 0, 2), (0, 8, 8), (8, 8, 10)]
            .into_iter()
            .enumerate()
        {
            if let (Some(rs), Some(nzc)) = (
                slice_array::<i16, 64>(tcoeff, q << 6),
                slice_array::<i8, 6>(&pNzc, nz),
            ) {
                idct_func(
                    &mut dst_planes[0].cursor_mut((mb_x << 4) + dx, (mb_y << 4) + dy),
                    rs,
                    nzc,
                );
            }
        }
    }

    if let Some(chroma_func) = pCtx.pGetIChromaPredFunc[iChromaPredMode] {
        chroma_func(&mut dst_planes[1].cursor_mut(mb_x << 3, mb_y << 3));
        chroma_func(&mut dst_planes[2].cursor_mut(mb_x << 3, mb_y << 3));
    }

    RecChroma(iMBXY, pCtx, dst_planes, pDqLayer, tcoeff);
    ERR_NONE
}

pub fn WelsMbIntraPredictionConstruction(
    pCtx: &mut SliceCtx<'_>,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    pCurDqLayer: &mut DqLayerState,
    _bOutput: bool,
    tcoeff: &[i16; 384],
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex;
    let mb_type = meta.mb_type[iMbXy as usize];

    if IS_INTRA16x16(mb_type) {
        RecI16x16Mb(iMbXy, pCtx, dst_planes, pCurDqLayer, tcoeff);
    } else if IS_INTRA8x8(mb_type) {
        RecI8x8Mb(iMbXy, pCtx, dst_planes, pCurDqLayer, tcoeff);
    } else if IS_INTRA4x4(mb_type) {
        RecI4x4Mb(iMbXy, pCtx, dst_planes, pCurDqLayer, tcoeff);
    }
    ERR_NONE
}

fn WelsTargetMbConstruction(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    has_planes: bool,
    dst_planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    batch_refs: &BatchRefPlanes<'_>,
    flags: SliceReconFlags,
    tcoeff: &[i16; 384],
) -> i32 {
    let iMbXy = pCurDqLayer.iMbXyIndex as usize;

    if !has_planes || meta.mb_type.is_empty() {
        return ERR_NONE;
    }
    let mb_type = meta.mb_type[iMbXy];

    if mb_type == MB_TYPE_INTRA_PCM {
        ERR_NONE
    } else if IS_INTRA(mb_type) {
        WelsMbIntraPredictionConstruction(pCtx, dst_planes, meta, pCurDqLayer, true, tcoeff);
        ERR_NONE
    } else if IS_INTER(mb_type) {
        let cbp = *pCurDqLayer.grid.cbp.get(iMbXy);
        if cbp == 0 {
            if !flags.ref_pics_ok {
                return ERR_INFO_MB_RECON_FAIL;
            }
            match WelsMbInterPrediction(dst_planes, meta, batch_refs, pCurDqLayer, flags) {
                Ok(()) => ERR_NONE,
                Err(McError::Code(c)) => c,
                Err(McError::RefFailed) => {
                    *pCtx.iErrorCode |= dsRefLost;
                    ref_pic_lost()
                }
            }
        } else {
            match WelsMbInterConstruction(
                pCtx,
                dst_planes,
                meta,
                batch_refs,
                pCurDqLayer,
                flags,
                tcoeff,
            ) {
                Ok(()) | Err(McError::Code(_)) => ERR_NONE,
                Err(McError::RefFailed) => {
                    *pCtx.iErrorCode |= dsRefLost;
                    ref_pic_lost()
                }
            }
        }
    } else {
        ERR_INFO_MB_RECON_FAIL
    }
}

/// Commits decoded-MB bookkeeping, records per-8x8 reference pictures, and runs
/// slice deblocking / border padding inside a worker after [`decode_slice_worker`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn construct_slice_worker(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    mb_eced_prop_num: &mut i32,
    max_inline_deblock_row: usize,
    allow_progressive_publish: bool,
    is_ref_nal: bool,
    single_slice: bool,
    any_slice_deblocks: bool,
    instant_dec_flag: bool,
) -> i32 {
    if dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .sps_ref
        .is_none()
    {
        return ERR_NONE;
    }

    let iTotalMbTargetLayer = pCtx.sps.uiTotalMbCount as i32;

    let iCurLayerWidth = dq.iMbWidth << 4;
    let iFirstMbInSlice = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iFirstMbInSlice;
    let mut iNextMbXyIndex = iFirstMbInSlice;
    let iTotalNumMb = dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
    let iReconFailMbCount = dq.sLayerInfo.sSliceInLayer.iReconFailMbCount;
    let mut iCountNumMb = 0;

    if !pCtx.bAvcBasedFlag && iCurLayerWidth != pCtx.iCurSeqIntervalMaxPicWidth {
        return ERR_INFO_WIDTH_MISMATCH;
    }

    if dq.iMbWidth > 0 {
        dq.iMbX = iNextMbXyIndex % dq.iMbWidth;
        dq.iMbY = iNextMbXyIndex / dq.iMbWidth;
    }
    dq.iMbXyIndex = iNextMbXyIndex;

    let bParseOnly = pCtx.bParseOnly;

    // Sample reconstruction already ran inside `decode_slice_worker` via its L2
    // micro-batch (`bReconstruct = true` when `!bParseOnly`); commit the
    // decoded-MB bookkeeping here so mid-slice failure under
    // `ERROR_CON_DISABLE` still leaves it untouched.
    loop {
        if iCountNumMb >= iTotalNumMb {
            break;
        }

        if !bParseOnly && iCountNumMb == iReconFailMbCount {
            return ERR_INFO_MB_RECON_FAIL;
        }

        iCountNumMb += 1;
        let idx = iNextMbXyIndex as usize;
        if !*dq.grid.mb_correctly_decoded_flag.get(idx) {
            *dq.grid.mb_correctly_decoded_flag.get_mut(idx) = true;
            if *dq.grid.mb_ref_concealed_flag.get(idx) {
                *mb_eced_prop_num += 1;
            }
            *pCtx.iTotalNumMbRec += 1;
        }

        if *pCtx.iTotalNumMbRec > iTotalMbTargetLayer {
            return ERR_INFO_MB_NUM_EXCEED_FAIL;
        }

        iNextMbXyIndex += 1;
        if iNextMbXyIndex >= iTotalMbTargetLayer {
            break;
        }
        if dq.iMbWidth > 0 {
            dq.iMbX += 1;
            if dq.iMbX >= dq.iMbWidth {
                dq.iMbX = 0;
                dq.iMbY += 1;
            }
        }
        dq.iMbXyIndex = iNextMbXyIndex;
    }

    let covers_whole_pic =
        iFirstMbInSlice == 0 && iTotalMbTargetLayer > 0 && iTotalNumMb >= iTotalMbTargetLayer;

    if dq.sLayerInfo.sSliceInLayer.eSliceType != EWelsSliceType::I_SLICE as u8
        && dq.sLayerInfo.sSliceInLayer.eSliceType != EWelsSliceType::P_SLICE as u8
        && dq.sLayerInfo.sSliceInLayer.eSliceType != EWelsSliceType::B_SLICE as u8
    {
        return ERR_NONE;
    }

    if bParseOnly {
        return ERR_NONE;
    }

    let iFilterIdc = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .uiDisableDeblockingFilterIdc;
    let disable_deblock = iFilterIdc == 1;
    if disable_deblock {
        // Even when deblocking is disabled (`uiDisableDeblockingFilterIdc == 1`), record
        // this slice's per-8x8 reference pictures if a neighbouring slice may deblock
        // across slice boundaries (8.7.2.1).
        let need_record_ref_pics = should_record_ref_pics(
            dq.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice,
            disable_deblock,
            covers_whole_pic,
            instant_dec_flag,
            single_slice,
            any_slice_deblocks,
        );
        if need_record_ref_pics {
            let meta = pDec.all_mb_meta();
            WelsRecordRefPicturesSlice(dq, &meta, &pRefs.ref_tag_lut);
        }
    }

    let mb_w = dq.iMbWidth.max(0) as usize;
    let mb_h = dq.iMbHeight.max(0) as usize;
    let total_mbs = mb_w.saturating_mul(mb_h);
    {
        let flags = dq.grid.mb_correctly_decoded_flag.as_slice();
        let mut frontier = dq.row_state.contiguous_recon_end_mb.min(total_mbs);
        while frontier < total_mbs && flags[frontier] {
            frontier += 1;
        }
        dq.row_state.contiguous_recon_end_mb = frontier;
    }

    if mb_w > 0 && mb_h > 0 && pDec.pic().has_planes() {
        advance_inline_rows(
            dq,
            pDec,
            dq.row_state.contiguous_recon_end_mb,
            mb_w,
            mb_h,
            iFilterIdc,
            max_inline_deblock_row,
            is_ref_nal,
            allow_progressive_publish,
        );
    }

    ERR_NONE
}

/// Advances row-level inline deblocking, reference border padding, and
/// progressive row publication behind `recon_end_mb`.
///
/// Inline padding and progressive publication require exact slice-to-picture
/// dimensions (`dim_w == pic_w && dim_h == pic_h`) because [`PicWriter::publish_up_to`]
/// freezes metadata rows at the picture's MB width while slice writers index at
/// the slice's MB width.
#[allow(clippy::too_many_arguments)]
fn advance_inline_rows(
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    recon_end_mb: usize,
    mb_w: usize,
    mb_h: usize,
    filter_idc: u32,
    max_inline_deblock_row: usize,
    is_ref_nal: bool,
    allow_progressive_publish: bool,
) {
    let row_limit = max_inline_deblock_row.min(mb_h);
    while dq.row_state.deblocked_rows < row_limit
        && recon_end_mb >= (dq.row_state.deblocked_rows + 2).saturating_mul(mb_w)
    {
        let row = dq.row_state.deblocked_rows;
        if !(filter_idc == 1 && dq.row_state.slice_params.len() == 1) {
            let (mut planes, meta) = pDec.tail_planes_and_all_mb_meta();
            deblock_mb_row_bands(dq, &mut planes, &meta, row);
        }
        dq.row_state.deblocked_rows = row + 1;
    }
    let pic_w = mb_w << 4;
    let pic_h = mb_h << 4;
    let (dim_w, dim_h) = pDec.pic().plane_dims(0);
    if is_ref_nal && dim_w == pic_w && dim_h == pic_h {
        while dq.row_state.deblocked_rows >= dq.row_state.padded_rows + 2 {
            let row = dq.row_state.padded_rows;
            let mut planes = pDec.tail_planes_mut();
            expand_mb_row_planes(&mut planes, row, mb_h, pic_w, pic_h);
            dq.row_state.padded_rows = row + 1;
        }
        if allow_progressive_publish && dq.row_state.padded_rows > pDec.published_rows() {
            pDec.publish_up_to(dq.row_state.padded_rows);
        }
    }
}

/// Decides whether `WelsRecordRefPicturesSlice` must run for the current slice.
///
/// Per H.264 8.7.2.1, a deblocking sibling slice reads across slice boundaries
/// even into a neighbor slice whose own `disable_deblocking_filter_idc == 1`.
/// Under incremental decoding (`instant_dec == true`), later slices for the same
/// picture may arrive in subsequent calls with `idc != 1`, so only skip when this
/// single slice already covers the whole picture or the complete AU has `idc == 1`
/// on every slice.
fn should_record_ref_pics(
    total_mb_in_slice: i32,
    disable_deblock: bool,
    covers_whole_pic: bool,
    instant_dec: bool,
    single_slice: bool,
    any_slice_deblocks: bool,
) -> bool {
    if total_mb_in_slice <= 0 {
        return false;
    }
    if !disable_deblock {
        return true;
    }
    if covers_whole_pic && single_slice {
        return false;
    }
    instant_dec || any_slice_deblocks
}

// ============================================================================
// Entropy Slice Decoding (CAVLC / CABAC Dispatch)
// ============================================================================

/// Copy an I_PCM macroblock's 384 raw bytes (256 luma + 64 Cb + 64 Cr)
/// into macroblock `(mb_x, mb_y)` of the three destination picture bands.
pub(crate) fn write_ipcm_to_bands(
    planes: &mut [PlaneBandMut<'_>; 3],
    mb_x: i32,
    mb_y: i32,
    pcm: &[u8],
) {
    debug_assert!(pcm.len() >= 384);
    let mut c_y = planes[0].cursor_mut((mb_x as isize) << 4, (mb_y as isize) << 4);
    for r in 0..16 {
        c_y.row_mut(r as isize, 0, 16)
            .copy_from_slice(&pcm[r * 16..][..16]);
    }
    let [_, cb, cr] = planes;
    let (mut c_cb, mut c_cr) =
        PlaneBandMut::cursor_mut_pair(cb, cr, (mb_x as isize) << 3, (mb_y as isize) << 3);
    for r in 0..8 {
        c_cb.row_mut(r as isize, 0, 8)
            .copy_from_slice(&pcm[256 + r * 8..][..8]);
        c_cr.row_mut(r as isize, 0, 8)
            .copy_from_slice(&pcm[320 + r * 8..][..8]);
    }
}

/// Copy an I_PCM macroblock's raw samples from the bitstream into the decoded
/// picture and update QP/NZC state. Shared by the I- and P-slice CAVLC paths.
/// Matches the `25 == uiMbType` branch of `WelsActualDecodeMbCavlcISlice` /
/// `WelsActualDecodeMbCavlcPSlice` in `decode_slice.cpp`.
fn DecodeMbCavlcPcm(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
) -> i32 {
    {
        let iMbX = dq.iMbX;
        let iMbY = dq.iMbY;
        let iMbXy = dq.iMbXyIndex as usize;

        let iIndex = ((-pBs.left_bits()) >> 3) + 2;

        *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA_PCM;

        // step 1: locate the bit-stream position (must align to an integer byte).
        let pcm_start = pBs.pos() as isize - iIndex as isize;

        // bounds check: I_PCM copies I_PCM_MB_SIZE_IN_BYTE (256 luma + 128 chroma) bytes
        // directly from the bitstream buffer; reject when fewer bytes remain to avoid
        // an out-of-bounds read (mirrors ParseIPCMInfoCabac).
        if pcm_start < 0 || (pBs.len() as isize - pcm_start) < I_PCM_MB_SIZE_IN_BYTE as isize {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }

        let iPcmStart = pcm_start as usize;
        pBs.set_pos(iPcmStart);

        // step 2: copy pixels from the bit-stream into the decoded picture.
        let bParseOnly = pCtx.bParseOnly;
        if !bParseOnly {
            if let Some(pcm) = buf.get(iPcmStart..iPcmStart + 384) {
                let mut planes = pDec.tail_planes_mut();
                write_ipcm_to_bands(&mut planes, iMbX, iMbY, pcm);
            }
        }

        pBs.set_pos(iPcmStart + 384);

        // step 3: update QP and non-zero counts (Rec. 9.2.1: for PCM, nzc = 16)
        *dq.grid.luma_qp.get_mut(iMbXy) = 0;
        dq.grid.chroma_qp.get_mut(iMbXy)[0] = 0;
        dq.grid.chroma_qp.get_mut(iMbXy)[1] = 0;
        let pNzc = dq.grid.nzc.get_mut(iMbXy);
        pNzc.fill(16);
        let ret = crate::decoder::bit_stream::InitReadBits(buf, pBs, 0);
        if ret != 0 {
            return ret;
        }
        ERR_NONE
    }
}

/// Resets the per-macroblock 8x8 partition and transform flags to their H.264 7.3.5
/// defaults (`noSubMbPartSizeLessThan8x8Flag = 1`, `transform_size_8x8_flag = 0`).
///
/// Both arrays persist across pictures in `DqLayerState::grid`, so every macroblock
/// entry point resets them before parsing or skipping the macroblock
/// (`decode_slice.cpp:2470-2471`).
#[inline]
fn reset_mb_8x8_flags(dq: &mut DqLayerState, iMbXy: usize) {
    *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
    *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
}

/// ITU-T H.264 7.3.5: whether `transform_size_8x8_flag` is present in the macroblock
/// residual header after `coded_block_pattern` is parsed.
///
/// Departs from upstream (`decode_slice.cpp:950, 1190, 2292, 2846`), which omits the
/// `mb_type != B_Direct_16x16 || direct_8x8_inference_flag` term and uses numeric
/// comparisons on bitmask `mb_type` values in CAVLC.
#[inline]
fn should_parse_transform_size_8x8_flag(
    transform_8x8_mode_flag: bool,
    cbp_luma: u32,
    mb_type: u32,
    no_sub_mb_part_size_less_than_8x8: bool,
    direct_8x8_inference_flag: bool,
) -> bool {
    transform_8x8_mode_flag
        && cbp_luma > 0
        && !IS_INTRANxN(mb_type)
        && !IS_INTRA16x16(mb_type)
        && mb_type != MB_TYPE_INTRA_PCM
        && no_sub_mb_part_size_less_than_8x8
        && (!IS_DIRECT(mb_type) || direct_8x8_inference_flag)
}

/// Stores `luma_qp` for macroblock `iMbXy` and derives both chroma QPs via the active
/// slice PPS's `iChromaQpIndexOffset` and `g_kuiChromaQpTable`.
#[inline(always)]
fn set_mb_luma_and_chroma_qp(
    pCtx: &SliceCtx<'_>,
    dq: &mut DqLayerState,
    iMbXy: usize,
    luma_qp: i32,
) {
    *dq.grid.luma_qp.get_mut(iMbXy) = luma_qp as i8;
    let offsets = pCtx.pps.iChromaQpIndexOffset;
    let chroma_qp = dq.grid.chroma_qp.get_mut(iMbXy);
    for i in 0..2 {
        let idx = WELS_CLIP3(luma_qp + offsets[i], 0, 51);
        chroma_qp[i] = g_kuiChromaQpTable[idx as usize] as i8;
    }
}

enum CavlcIntraOutcome {
    Pcm,
    IntraNxN,
    Intra16x16 { cbp_l: u32, cbp_c: u32 },
}

/// Decodes CAVLC intra MB syntax for `uiMbType` in `0..=25` (shared across I, P, and B slices).
#[inline(always)]
fn decode_mb_cavlc_intra_syntax(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    sNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    uiMbType: u32,
) -> Result<CavlcIntraOutcome, i32> {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiCode = 0u32;

    if uiMbType > 25 {
        return Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_INFO_INVALID_MB_TYPE,
        ));
    }
    if pCtx.uiChromaFormatIdc() == 0
        && ((uiMbType >= 5 && uiMbType <= 12) || (uiMbType >= 17 && uiMbType <= 24))
    {
        return Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_INFO_INVALID_MB_TYPE,
        ));
    }

    if 25 == uiMbType {
        let ret = DecodeMbCavlcPcm(pCtx, buf, pBs, dq, pDec);
        return if ret == ERR_NONE {
            Ok(CavlcIntraOutcome::Pcm)
        } else {
            Err(ret)
        };
    }

    if 0 == uiMbType {
        let mut pIntraPredMode = [0i8; 48];
        *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA4x4;
        if pCtx.bTransform8x8ModeFlag() {
            let ret = BsGetOneBit(buf, pBs, &mut uiCode);
            if ret != 0 {
                return Err(ret as i32);
            }
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = uiCode != 0;
            if uiCode != 0 {
                *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA8x8;
            }
        }
        pCtx.eIntraPredConstraint.FillCacheIntraNxN(
            sNeighAvail,
            pNonZeroCount,
            &mut pIntraPredMode,
            dq,
        );
        let ret = if !*dq.grid.transform_size8x8_flag.get(iMbXy) {
            ParseIntra4x4Mode(pCtx, pDec, sNeighAvail, &mut pIntraPredMode, buf, pBs, dq)
        } else {
            ParseIntra8x8Mode(pCtx, pDec, sNeighAvail, &mut pIntraPredMode, buf, pBs, dq)
        };
        if ret != ERR_NONE {
            return Err(ret);
        }
        Ok(CavlcIntraOutcome::IntraNxN)
    } else {
        *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA16x16;
        *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
        *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
        dq.grid.intra_pred_mode.get_mut(iMbXy)[7] = ((uiMbType - 1) & 3) as i8;
        *dq.grid.cbp.get_mut(iMbXy) = g_kuiI16CbpTable[((uiMbType - 1) >> 2) as usize] as i8;
        let cbp_c = if pCtx.uiChromaFormatIdc() != 0 {
            (*dq.grid.cbp.get(iMbXy) as u32) >> 4
        } else {
            0
        };
        let cbp_l = (*dq.grid.cbp.get(iMbXy) as u32) & 15;
        WelsFillCacheNonZeroCount(sNeighAvail, pNonZeroCount, Some(&*dq));
        let ret = ParseIntra16x16Mode(pCtx, pDec, sNeighAvail, buf, pBs, dq);
        if ret != ERR_NONE {
            return Err(ret);
        }
        Ok(CavlcIntraOutcome::Intra16x16 { cbp_l, cbp_c })
    }
}

/// Clears MB NZC, updates MB luma/chroma QP, and decodes CAVLC residual coefficients when present.
#[inline(always)]
fn decode_mb_cavlc_qp_and_residual(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pNonZeroCount: &mut [u8; 48],
    scaled_tcoeff_mb: &mut [i16; 384],
    uiCbpL: u32,
    uiCbpC: u32,
) -> i32 {
    let pVlcTable = pCtx.pVlcTable;
    let iScanIdxStart = dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.uiScanIdxStart as usize;
    let iScanIdxEnd = dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.uiScanIdxEnd as usize;
    let iMbXy = dq.iMbXyIndex as usize;

    dq.grid.nzc.get_mut(iMbXy).fill(0);

    let mb_type = pDec.mb_type(iMbXy);
    if *dq.grid.cbp.get(iMbXy) == 0 && !IS_INTRA16x16(mb_type) && mb_type != MB_TYPE_INTRA_BL {
        let last_qp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
        set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, last_qp);
    }

    if *dq.grid.cbp.get(iMbXy) != 0 || MB_TYPE_INTRA16x16 == mb_type {
        let mut iCode = 0i32;
        let ret = BsGetSe(buf, pBs, &mut iCode);
        if ret != 0 {
            return ret;
        }
        let iQpDelta = iCode;
        if iQpDelta > 25 || iQpDelta < -26 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_QP);
        }
        let new_qp = (dq.sLayerInfo.sSliceInLayer.iLastMbQp + iQpDelta + 52) % 52;
        dq.sLayerInfo.sSliceInLayer.iLastMbQp = new_qp;
        set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, new_qp);

        pBs.start_cavlc();

        let ret = WelsDecodeMbCavlcResidual(
            pCtx,
            buf,
            pBs,
            dq,
            pDec,
            pVlcTable,
            pNonZeroCount,
            scaled_tcoeff_mb,
            iScanIdxStart,
            iScanIdxEnd,
            uiCbpL,
            uiCbpC,
        );
        pBs.end_cavlc(buf);
        if ret != ERR_NONE {
            return ret;
        }
    }

    ERR_NONE
}

/// Matches `WelsActualDecodeMbCavlcISlice` in `decode_slice.cpp`.
pub fn WelsActualDecodeMbCavlcISlice(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    scaled_tcoeff_mb: &mut [i16; 384],
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiCode = 0u32;

    let mut sNeighAvail = compute_neighbor_avail(dq, pDec);
    let mut pNonZeroCount = [0u8; 48];

    reset_mb_8x8_flags(dq, iMbXy);

    let ret = BsGetUe(buf, pBs, &mut uiCode);
    if ret != 0 {
        return ret as i32;
    }

    let (uiCbpL, uiCbpC) = match decode_mb_cavlc_intra_syntax(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        &mut sNeighAvail,
        &mut pNonZeroCount,
        uiCode,
    ) {
        Ok(CavlcIntraOutcome::Pcm) => return ERR_NONE,
        Ok(CavlcIntraOutcome::Intra16x16 { cbp_l, cbp_c }) => (cbp_l, cbp_c),
        Ok(CavlcIntraOutcome::IntraNxN) => {
            let ret = BsGetUe(buf, pBs, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            let mut uiCbp = uiCode;
            if pCtx.uiChromaFormatIdc() != 0 && uiCbp > 47 {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_CBP);
            }
            if pCtx.uiChromaFormatIdc() == 0 && uiCbp > 15 {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_CBP);
            }
            uiCbp = if pCtx.uiChromaFormatIdc() != 0 {
                g_kuiIntra4x4CbpTable[uiCbp as usize] as u32
            } else {
                g_kuiIntra4x4CbpTable400[uiCbp as usize] as u32
            };
            *dq.grid.cbp.get_mut(iMbXy) = uiCbp as i8;
            (uiCbp & 15, uiCbp >> 4)
        }
        Err(ret) => return ret,
    };

    decode_mb_cavlc_qp_and_residual(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        &mut pNonZeroCount,
        scaled_tcoeff_mb,
        uiCbpL,
        uiCbpC,
    )
}

/// Shared CAVLC residual decode for luma + chroma blocks of one macroblock.
/// Matches the residual sections of `WelsActualDecodeMbCavlcISlice` /
/// `WelsActualDecodeMbCavlcPSlice` in `decode_slice.cpp` (after `BsStartCavlc`,
/// up to `BsEndCavlc`).
fn WelsDecodeMbCavlcResidual(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pVlcTable: &SVlcTable,
    pNonZeroCount: &mut [u8; 48],
    scaled_tcoeff_mb: &mut [i16; 384],
    iScanIdxStart: usize,
    iScanIdxEnd: usize,
    uiCbpL: u32,
    uiCbpC: u32,
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let pNzc = dq.grid.nzc.get_mut(iMbXy);
    let mb_type = pDec.mb_type(iMbXy);
    let is_intra = IS_INTRA(mb_type);
    let iLumaQp = dq.grid.luma_qp.get(iMbXy);

    // The cache is a `[u8; 48]` and the grid's row is an `[i8; 24]`, so a store is a
    // four- or two-element copy between arrays that differ only in signedness.
    let copy4 = |dst: &mut [i8], at: usize, src: &[u8; 48], from: usize| {
        for k in 0..4 {
            dst[at + k] = src[from + k] as i8;
        }
    };
    let copy2 = |dst: &mut [i8], at: usize, src: &[u8; 48], from: usize| {
        for k in 0..2 {
            dst[at + k] = src[from + k] as i8;
        }
    };

    if MB_TYPE_INTRA16x16 == mb_type {
        scaled_tcoeff_mb[..256].fill(0);
        // step 1: luma DC
        let ret = WelsResidualBlockCavlc(
            pVlcTable,
            pNonZeroCount,
            buf,
            pBs,
            0,
            16,
            &g_kuiLumaDcZigzagScan,
            I16_LUMA_DC,
            &mut scaled_tcoeff_mb[..],
            *iLumaQp as u8,
            pCtx,
        );
        if ret != ERR_NONE {
            return ret;
        }
        // step 2: luma AC
        if uiCbpL != 0 {
            let max_idx = std::cmp::max(iScanIdxStart, 1);
            for i in 0..16 {
                let len = (iScanIdxEnd as isize - max_idx as isize + 1) as i32;
                let ret = WelsResidualBlockCavlc(
                    pVlcTable,
                    pNonZeroCount,
                    buf,
                    pBs,
                    i as i32,
                    len,
                    &g_kuiZigzagScan[max_idx..],
                    I16_LUMA_AC,
                    &mut scaled_tcoeff_mb[i << 4..],
                    *iLumaQp as u8,
                    pCtx,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            }
            copy4(pNzc, 0, pNonZeroCount, 1 + 8);
            copy4(pNzc, 4, pNonZeroCount, 1 + 8 * 2);
            copy4(pNzc, 8, pNonZeroCount, 1 + 8 * 3);
            copy4(pNzc, 12, pNonZeroCount, 1 + 8 * 4);
        }
    } else {
        // non-INTRA16x16
        if *dq.grid.transform_size8x8_flag.get(iMbXy) {
            let iMbResProperty = if is_intra {
                LUMA_DC_AC_INTRA_8
            } else {
                LUMA_DC_AC_INTER_8
            };
            for iId8x8 in 0..4usize {
                if (uiCbpL & (1 << iId8x8)) != 0 {
                    scaled_tcoeff_mb[iId8x8 << 6..(iId8x8 + 1) << 6].fill(0);
                    let mut iIndex = (iId8x8 << 2) as i32;
                    for iId4x4 in 0..4 {
                        let len = (iScanIdxEnd as isize - iScanIdxStart as isize + 1) as i32;
                        let ret = WelsResidualBlockCavlc8x8(
                            pVlcTable,
                            pNonZeroCount,
                            buf,
                            pBs,
                            iIndex,
                            len,
                            &g_kuiZigzagScan8x8[iScanIdxStart..],
                            iMbResProperty,
                            &mut scaled_tcoeff_mb[iId8x8 << 6..],
                            iId4x4,
                            *iLumaQp as u8,
                            pCtx,
                        );
                        if ret != ERR_NONE {
                            return ret;
                        }
                        iIndex += 1;
                    }
                } else {
                    let idx0 = g_kuiCache48CountScan4Idx[iId8x8 << 2] as usize;
                    let idx2 = g_kuiCache48CountScan4Idx[(iId8x8 << 2) + 2] as usize;
                    pNonZeroCount[idx0] = 0;
                    pNonZeroCount[idx0 + 1] = 0;
                    pNonZeroCount[idx2] = 0;
                    pNonZeroCount[idx2 + 1] = 0;
                }
            }
            copy4(pNzc, 0, pNonZeroCount, 1 + 8);
            copy4(pNzc, 4, pNonZeroCount, 1 + 8 * 2);
            copy4(pNzc, 8, pNonZeroCount, 1 + 8 * 3);
            copy4(pNzc, 12, pNonZeroCount, 1 + 8 * 4);
        } else {
            let iMbResProperty = if is_intra {
                LUMA_DC_AC_INTRA
            } else {
                LUMA_DC_AC_INTER
            };
            for iId8x8 in 0..4usize {
                if (uiCbpL & (1 << iId8x8)) != 0 {
                    scaled_tcoeff_mb[iId8x8 << 6..(iId8x8 + 1) << 6].fill(0);
                    let mut iIndex = (iId8x8 << 2) as i32;
                    for _iId4x4 in 0..4 {
                        let len = (iScanIdxEnd as isize - iScanIdxStart as isize + 1) as i32;
                        let ret = WelsResidualBlockCavlc(
                            pVlcTable,
                            pNonZeroCount,
                            buf,
                            pBs,
                            iIndex,
                            len,
                            &g_kuiZigzagScan[iScanIdxStart..],
                            iMbResProperty,
                            &mut scaled_tcoeff_mb[(iIndex as usize) << 4..],
                            *iLumaQp as u8,
                            pCtx,
                        );
                        if ret != ERR_NONE {
                            return ret;
                        }
                        iIndex += 1;
                    }
                } else {
                    let idx0 = g_kuiCache48CountScan4Idx[iId8x8 << 2] as usize;
                    let idx2 = g_kuiCache48CountScan4Idx[(iId8x8 << 2) + 2] as usize;
                    pNonZeroCount[idx0] = 0;
                    pNonZeroCount[idx0 + 1] = 0;
                    pNonZeroCount[idx2] = 0;
                    pNonZeroCount[idx2 + 1] = 0;
                }
            }
            copy4(pNzc, 0, pNonZeroCount, 1 + 8);
            copy4(pNzc, 4, pNonZeroCount, 1 + 8 * 2);
            copy4(pNzc, 8, pNonZeroCount, 1 + 8 * 3);
            copy4(pNzc, 12, pNonZeroCount, 1 + 8 * 4);
        }
    }

    // chroma
    // step 1: DC
    if 1 == uiCbpC || 2 == uiCbpC {
        scaled_tcoeff_mb[256..384].fill(0);
        for i in 0..2usize {
            let iMbResProperty = if is_intra {
                if i != 0 { CHROMA_DC_V } else { CHROMA_DC_U }
            } else {
                if i != 0 {
                    CHROMA_DC_V_INTER
                } else {
                    CHROMA_DC_U_INTER
                }
            };
            let ret = WelsResidualBlockCavlc(
                pVlcTable,
                pNonZeroCount,
                buf,
                pBs,
                (16 + (i << 2)) as i32,
                4,
                &g_kuiChromaDcScan,
                iMbResProperty,
                &mut scaled_tcoeff_mb[256 + (i << 6)..],
                dq.grid.chroma_qp.get_mut(iMbXy)[i] as u8,
                pCtx,
            );
            if ret != ERR_NONE {
                return ret;
            }
        }
    }
    // step 2: AC
    if 2 == uiCbpC {
        let max_idx = std::cmp::max(iScanIdxStart, 1);
        for i in 0..2usize {
            let iMbResProperty = if is_intra {
                if i != 0 { CHROMA_AC_V } else { CHROMA_AC_U }
            } else {
                if i != 0 {
                    CHROMA_AC_V_INTER
                } else {
                    CHROMA_AC_U_INTER
                }
            };
            let mut iIndex = 16 + (i << 2);
            for _iId4x4 in 0..4 {
                let len = (iScanIdxEnd as isize - max_idx as isize + 1) as i32;
                let ret = WelsResidualBlockCavlc(
                    pVlcTable,
                    pNonZeroCount,
                    buf,
                    pBs,
                    iIndex as i32,
                    len,
                    &g_kuiZigzagScan[max_idx..],
                    iMbResProperty,
                    &mut scaled_tcoeff_mb[iIndex << 4..],
                    dq.grid.chroma_qp.get_mut(iMbXy)[i] as u8,
                    pCtx,
                );
                if ret != ERR_NONE {
                    return ret;
                }
                iIndex += 1;
            }
        }
        copy2(pNzc, 16, pNonZeroCount, 6 + 8);
        copy2(pNzc, 20, pNonZeroCount, 6 + 8 * 2);
        copy2(pNzc, 18, pNonZeroCount, 6 + 8 * 4);
        copy2(pNzc, 22, pNonZeroCount, 6 + 8 * 5);
    }

    ERR_NONE
}
pub fn WelsDecodeMbCavlcISlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    _pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    {
        let (buf, pBs) = pBsRd.split(pCtx.sRawData);
        let mut uiCode = 0u32;
        let iBaseModeFlag;
        if dq
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .bAdaptiveBaseModeFlag
        {
            if BsGetOneBit(buf, pBs, &mut uiCode) != 0 {
                return ERR_INFO_INVALID_ACCESS;
            }
            iBaseModeFlag = uiCode != 0;
        } else {
            iBaseModeFlag = dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .bDefaultBaseModeFlag;
        }
        if iBaseModeFlag {
            return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_ILP);
        }
        let ret = WelsActualDecodeMbCavlcISlice(pCtx, buf, pBs, dq, pDec, scaled_tcoeff);
        if ret != ERR_NONE {
            return ret;
        }
        let iUsedBits = (pBs.pos() as i32) * 8 - (16 - pBs.left_bits());
        if iUsedBits == (pBs.bits() - 1) && dq.sLayerInfo.sSliceInLayer.iMbSkipRun <= 0 {
            if true {
                *uiEosFlag = 1;
            }
        }
        if iUsedBits > (pBs.bits() - 1) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }
        ERR_NONE
    }
}

/// Fast path for `B_Direct_16x16` (`uiMbType == 0`): derives direct motion
/// without building the 30-entry motion/MVD/ref/direct neighbor caches, while
/// still filling `pNonZeroCount` for subsequent residual decoding.
#[inline(always)]
fn decode_b_direct_16x16(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pNeighAvail: &SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    *pDec.mb_type_mut(iMbXy) = MB_TYPE_DIRECT;
    WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(&*dq));

    let iDirectSpatialMvPredFlag = dq
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iDirectSpatialMvPredFlag;
    let mut pMvDirect = [[0i16; 2]; LIST_A];
    let mut iRef = [0i8; LIST_A];
    let mut subMbType: SubMbType = 0;
    let ret = if iDirectSpatialMvPredFlag != 0 {
        PredMvBDirectSpatial(
            pCtx,
            dq,
            pDec,
            &mut pMvDirect,
            &mut iRef,
            &mut subMbType,
        )
    } else {
        PredBDirectTemporal(
            pCtx,
            dq,
            pDec,
            &mut pMvDirect,
            &mut iRef,
            &mut subMbType,
        )
    };
    if ret == ERR_NONE && pRefs.needs_ref_tracking() {
        let r_mb = pDec.ref_index_ref(LIST_0, iMbXy);
        for &c in &[0usize, 2, 8, 10] {
            if r_mb[c] >= 0 {
                let _ = pRefs.note_ref_used(LIST_0, r_mb[c]);
            }
        }
    }
    ret
}

/// Matches `WelsActualDecodeMbCavlcPSlice` (`IS_B = false`) and
/// `WelsActualDecodeMbCavlcBSlice` (`IS_B = true`) in `decode_slice.cpp`.
fn WelsActualDecodeMbCavlcInterSlice<const IS_B: bool>(
    pCtx: &mut SliceCtx<'_>,
    buf: &[u8],
    pBs: &mut BsCursor,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    scaled_tcoeff_mb: &mut [i16; 384],
) -> i32 {
    let inter_limit: u32 = if IS_B { 23 } else { 5 };

    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiCode = 0u32;
    let mut uiCbpC = 0u32;
    let mut uiCbpL = 0u32;

    let mut sNeighAvail = compute_neighbor_avail(dq, pDec);
    let mut pNonZeroCount = [0u8; 48];

    let ret = BsGetUe(buf, pBs, &mut uiCode);
    if ret != 0 {
        return ret as i32;
    }
    let uiMbType = uiCode;
    if uiMbType < inter_limit {
        // inter MB type
        let ret = if IS_B && uiMbType == 0 {
            decode_b_direct_16x16(pCtx, dq, pDec, pRefs, &sNeighAvail, &mut pNonZeroCount)
        } else {
            let mut iMotionVector = [[[0i16; 2]; 30]; 2];
            let mut iRefIndex = [[0i8; 30]; 2];
            *pDec.mb_type_mut(iMbXy) = if IS_B {
                g_ksInterBMbTypeInfo[uiMbType as usize].iType
            } else {
                g_ksInterPMbTypeInfo[uiMbType as usize].iType
            };
            WelsFillCacheInter(
                &sNeighAvail,
                &mut pNonZeroCount,
                &mut iMotionVector,
                &mut iRefIndex,
                &*dq,
                &*pDec,
            );

            if IS_B {
                ParseInterBInfo(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    pRefs,
                    &mut iMotionVector,
                    &mut iRefIndex,
                    buf,
                    pBs,
                )
            } else {
                ParseInterInfo(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    pRefs,
                    &mut iMotionVector,
                    &mut iRefIndex,
                    buf,
                    pBs,
                )
            }
        };
        if ret != ERR_NONE {
            return ret;
        }

        let residual_pred_flag = if dq
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .bAdaptiveResidualPredFlag
        {
            let ret = BsGetOneBit(buf, pBs, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            uiCode as i8
        } else {
            dq.sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .bDefaultResidualPredFlag as i8
        };

        if residual_pred_flag != 0 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_UNSUPPORTED_ILP);
        }
    } else {
        // intra MB type
        match decode_mb_cavlc_intra_syntax(
            pCtx,
            buf,
            pBs,
            dq,
            pDec,
            &mut sNeighAvail,
            &mut pNonZeroCount,
            uiMbType - inter_limit,
        ) {
            Ok(CavlcIntraOutcome::Pcm) => return ERR_NONE,
            Ok(CavlcIntraOutcome::IntraNxN) => {}
            Ok(CavlcIntraOutcome::Intra16x16 { cbp_l, cbp_c }) => {
                uiCbpL = cbp_l;
                uiCbpC = cbp_c;
            }
            Err(ret) => return ret,
        }
    }

    if MB_TYPE_INTRA16x16 != pDec.mb_type(iMbXy) {
        let ret = BsGetUe(buf, pBs, &mut uiCode);
        if ret != 0 {
            return ret as i32;
        }
        let mut uiCbp = uiCode;
        if pCtx.uiChromaFormatIdc() != 0 && uiCbp > 47 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_CBP);
        }
        if pCtx.uiChromaFormatIdc() == 0 && uiCbp > 15 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_CBP);
        }
        let mb_type = pDec.mb_type(iMbXy);
        uiCbp = if MB_TYPE_INTRA4x4 == mb_type || MB_TYPE_INTRA8x8 == mb_type {
            if pCtx.uiChromaFormatIdc() != 0 {
                g_kuiIntra4x4CbpTable[uiCbp as usize] as u32
            } else {
                g_kuiIntra4x4CbpTable400[uiCbp as usize] as u32
            }
        } else if pCtx.uiChromaFormatIdc() != 0 {
            g_kuiInterCbpTable[uiCbp as usize] as u32
        } else {
            g_kuiInterCbpTable400[uiCbp as usize] as u32
        };

        *dq.grid.cbp.get_mut(iMbXy) = uiCbp as i8;
        uiCbpC = uiCbp >> 4;
        uiCbpL = uiCbp & 15;

        let bNeedParseTransformSize8x8Flag = should_parse_transform_size_8x8_flag(
            pCtx.bTransform8x8ModeFlag(),
            uiCbpL,
            mb_type,
            *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get(iMbXy),
            pCtx.sps.bDirect8x8InferenceFlag,
        );

        if bNeedParseTransformSize8x8Flag {
            let ret = BsGetOneBit(buf, pBs, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = uiCode != 0;
        }
    }

    decode_mb_cavlc_qp_and_residual(
        pCtx,
        buf,
        pBs,
        dq,
        pDec,
        &mut pNonZeroCount,
        scaled_tcoeff_mb,
        uiCbpL,
        uiCbpC,
    )
}
pub fn WelsDecodeMbCavlcPSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    {
        let (buf, pBs) = pBsRd.split(pCtx.sRawData);
        let iMbXy = dq.iMbXyIndex as usize;
        let mut uiCode = 0u32;

        reset_mb_8x8_flags(dq, iMbXy);

        // A P macroblock's unused list 1 gets its defined value here rather than the
        // pooled picture's leftovers (8.4.2.1), as in `WelsDecodeMbCabacPSlice`.
        pDec.ref_index_mut(LIST_1, iMbXy).fill(REF_NOT_IN_LIST);
        pDec.mv_mut(LIST_1, iMbXy).fill([0; MV_A]);

        if dq.sLayerInfo.sSliceInLayer.iMbSkipRun == -1 {
            if BsGetUe(buf, pBs, &mut uiCode) != 0 {
                return ERR_INFO_INVALID_ACCESS;
            }
            let remaining_mbs = (dq.iMbWidth * dq.iMbHeight - iMbXy as i32) as u32;
            if uiCode > remaining_mbs {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_SKIP_RUN);
            }
            dq.sLayerInfo.sSliceInLayer.iMbSkipRun = uiCode as i32;
        }

        // A coded macroblock leaves the counter at -1, so the next macroblock parses a
        // fresh mb_skip_run.
        let bSkip = dq.sLayerInfo.sSliceInLayer.iMbSkipRun != 0;
        dq.sLayerInfo.sSliceInLayer.iMbSkipRun -= 1;
        if bSkip {
            let mut iMv = [0i16; 2];

            *pDec.mb_type_mut(iMbXy) = MB_TYPE_SKIP;
            dq.grid.nzc.get_mut(iMbXy).fill(0);
            pDec.ref_index_mut(0, iMbXy).fill(0);
            let _ = pRefs.note_ref_used(LIST_0, 0);
            PredPSkipMvFromNeighbor(&mut *dq, &*pDec, &mut iMv);
            pDec.mv_mut(0, iMbXy).fill(iMv);

            let iLastMbQp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
            set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, iLastMbQp);

            *dq.grid.cbp.get_mut(iMbXy) = 0;
        } else {
            let iBaseModeFlag;
            if dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .bAdaptiveBaseModeFlag
            {
                if BsGetOneBit(buf, pBs, &mut uiCode) != 0 {
                    return ERR_INFO_INVALID_ACCESS;
                }
                iBaseModeFlag = uiCode != 0;
            } else {
                iBaseModeFlag = dq
                    .sLayerInfo
                    .sSliceInLayer
                    .sSliceHeaderExt
                    .bDefaultBaseModeFlag;
            }
            if iBaseModeFlag {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_ILP);
            }
            let ret = WelsActualDecodeMbCavlcInterSlice::<false>(
                pCtx,
                buf,
                pBs,
                dq,
                pDec,
                pRefs,
                scaled_tcoeff,
            );
            if ret != ERR_NONE {
                return ret;
            }
        }

        let iUsedBits = (pBs.pos() as i32) * 8 - (16 - pBs.left_bits());
        if iUsedBits == (pBs.bits() - 1) && dq.sLayerInfo.sSliceInLayer.iMbSkipRun <= 0 {
            if true {
                *uiEosFlag = 1;
            }
        }
        if iUsedBits > (pBs.bits() - 1) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }
        ERR_NONE
    }
}

/// Matches `WelsDecodeMbCavlcBSlice` in `decode_slice.cpp`.
pub fn WelsDecodeMbCavlcBSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    {
        let (buf, pBs) = pBsRd.split(pCtx.sRawData);
        let iMbXy = dq.iMbXyIndex as usize;
        let mut uiCode = 0u32;

        reset_mb_8x8_flags(dq, iMbXy);

        if dq.sLayerInfo.sSliceInLayer.iMbSkipRun == -1 {
            // mb_skip_run
            if BsGetUe(buf, pBs, &mut uiCode) != 0 {
                return ERR_INFO_INVALID_ACCESS;
            }
            let remaining_mbs = (dq.iMbWidth * dq.iMbHeight - iMbXy as i32) as u32;
            if uiCode > remaining_mbs {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_MB_SKIP_RUN);
            }
            dq.sLayerInfo.sSliceInLayer.iMbSkipRun = uiCode as i32;
        }

        // A coded macroblock leaves the counter at -1, so the next macroblock parses a
        // fresh mb_skip_run.
        let bSkip = dq.sLayerInfo.sSliceInLayer.iMbSkipRun != 0;
        dq.sLayerInfo.sSliceInLayer.iMbSkipRun -= 1;
        if bSkip {
            let mut iMv = [[0i16; 2]; LIST_A];
            let mut iRef = [0i8; LIST_A];

            *pDec.mb_type_mut(iMbXy) = MB_TYPE_SKIP | MB_TYPE_DIRECT;
            let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
            nzc_mb.fill(0);

            (pDec.ref_index_mut(LIST_0, iMbXy)).fill(0);
            (pDec.ref_index_mut(LIST_1, iMbXy)).fill(0);

            let concealed0 = pRefs.note_ref_used(LIST_0, 0);
            let concealed1 = pRefs.note_ref_used(LIST_1, 0);
            *pCtx.bMbRefConcealed =
                pCtx.bRPLRError || *pCtx.bMbRefConcealed || concealed0 || concealed1;

            // predict iMv
            let mut subMbType: SubMbType = 0;
            if dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .iDirectSpatialMvPredFlag
                != 0
            {
                // predict direct spatial mv
                let ret = PredMvBDirectSpatial(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    &mut iMv,
                    &mut iRef,
                    &mut subMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            } else {
                // temporal direct mode
                let ret = PredBDirectTemporal(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    &mut iMv,
                    &mut iRef,
                    &mut subMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            }
            if pRefs.needs_ref_tracking() {
                let r_mb = pDec.ref_index_ref(LIST_0, iMbXy);
                for &c in &[0usize, 2, 8, 10] {
                    if r_mb[c] >= 0 {
                        let _ = pRefs.note_ref_used(LIST_0, r_mb[c]);
                    }
                }
            }

            // reset rS
            if !dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .bDefaultResidualPredFlag
                || (dq.sLayerInfo.sNalHeaderExt.uiQualityId == 0
                    && dq.sLayerInfo.sNalHeaderExt.uiDependencyId == 0)
            {
                let iLastMbQp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
                set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, iLastMbQp);
            }

            *dq.grid.cbp.get_mut(iMbXy) = 0;
        } else {
            let iBaseModeFlag;
            if dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .bAdaptiveBaseModeFlag
            {
                if BsGetOneBit(buf, pBs, &mut uiCode) != 0 {
                    return ERR_INFO_INVALID_ACCESS;
                }
                iBaseModeFlag = uiCode != 0;
            } else {
                iBaseModeFlag = dq
                    .sLayerInfo
                    .sSliceInLayer
                    .sSliceHeaderExt
                    .bDefaultBaseModeFlag;
            }
            if iBaseModeFlag {
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_HEADER, ERR_INFO_UNSUPPORTED_ILP);
            }
            let ret = WelsActualDecodeMbCavlcInterSlice::<true>(
                pCtx,
                buf,
                pBs,
                dq,
                pDec,
                pRefs,
                scaled_tcoeff,
            );
            if ret != ERR_NONE {
                return ret;
            }
        }

        // check whether there is left bits to read next time in case multiple slices
        let iUsedBits = (pBs.pos() as i32) * 8 - (16 - pBs.left_bits());
        // sub 1, for stop bit
        if iUsedBits == (pBs.bits() - 1) && 0 >= dq.sLayerInfo.sSliceInLayer.iMbSkipRun {
            // slice boundary
            if true {
                *uiEosFlag = 1;
            }
        }
        if iUsedBits > (pBs.bits() - 1) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_BS_INCOMPLETE);
        }
        ERR_NONE
    }
}

/// Parses and validates `intra_chroma_pred_mode` (CABAC or CAVLC) for an intra MB.
#[inline(always)]
fn parse_intra_chroma_pred_mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &PicWriter,
    dq: &mut DqLayerState,
    iMbXy: usize,
    uiNeighAvail: u8,
    pps_entropy: bool,
    buf: &[u8],
    pBsAux: &mut BsCursor,
) -> i32 {
    if pCtx.uiChromaFormatIdc() == 0 {
        return ERR_NONE;
    }

    if pps_entropy {
        let mut iCode = 0i32;
        let ret = ParseIntraPredModeChromaCabac(pCtx, dq, pDec, uiNeighAvail, &mut iCode);
        if ret != ERR_NONE {
            return ret;
        }
        if iCode > MAX_PRED_MODE_ID_CHROMA {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
        }
        *dq.grid.chroma_pred_mode.get_mut(iMbXy) = iCode as i8;
    } else {
        let mut uiCode = 0u32;
        let ret = BsGetUe(buf, pBsAux, &mut uiCode);
        if ret != 0 {
            return ret as i32;
        }
        if uiCode > MAX_PRED_MODE_ID_CHROMA as u32 {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
        }
        *dq.grid.chroma_pred_mode.get_mut(iMbXy) = uiCode as i8;
    }

    let pChromaPredMode = dq.grid.chroma_pred_mode.get_mut(iMbXy);
    if *pChromaPredMode == -1 || CheckIntraChromaPredMode(uiNeighAvail, pChromaPredMode) != 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I_CHROMA_PRED_MODE);
    }
    ERR_NONE
}

pub fn ParseIntra4x4Mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    buf: &[u8],
    pBsAux: &mut BsCursor,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    let dq: &mut DqLayerState = pCurDqLayer;
    let iMbXy = dq.iMbXyIndex as usize;
    let mut iSampleAvail = [0i32; 30];
    let uiNeighAvail;
    let mut uiCode = 0u32;
    let mut iCode = 0i32;

    pCtx.eIntraPredConstraint
        .MapNxNNeighToSample(pNeighAvail, &mut iSampleAvail);

    uiNeighAvail = ((iSampleAvail[6] << 2) | (iSampleAvail[0] << 1) | (iSampleAvail[1])) as u8;

    let pps_entropy = pCtx.pps.bEntropyCodingModeFlag;

    let pIntra4x4FinalMode = dq.grid.intra4x4_final_mode.get_mut(iMbXy);
    for i in 0..16 {
        let iPrevIntra4x4PredMode;
        if pps_entropy {
            let ret = ParseIntraPredModeLumaCabac(pCtx, &mut iCode);
            if ret != ERR_NONE {
                return ret;
            }
            iPrevIntra4x4PredMode = iCode;
        } else {
            let ret = BsGetOneBit(buf, &mut *pBsAux, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            iPrevIntra4x4PredMode = uiCode as i32;
        }
        let kiPredMode = PredIntra4x4Mode(pIntraPredMode, i);

        let mut iBestMode;
        if pps_entropy {
            if iPrevIntra4x4PredMode == -1 {
                iBestMode = kiPredMode as i8;
            } else {
                iBestMode = (iPrevIntra4x4PredMode
                    + if iPrevIntra4x4PredMode >= kiPredMode {
                        1
                    } else {
                        0
                    }) as i8;
            }
        } else {
            if iPrevIntra4x4PredMode != 0 {
                iBestMode = kiPredMode as i8;
            } else {
                let ret = BsGetBits(buf, &mut *pBsAux, 3, &mut uiCode);
                if ret != 0 {
                    return ret;
                }
                iBestMode =
                    (uiCode as i32 + if (uiCode as i32) >= kiPredMode { 1 } else { 0 }) as i8;
            }
        }

        let iFinalMode = CheckIntraNxNPredMode(&iSampleAvail, &mut iBestMode, i, false);
        if iFinalMode == GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INVALID_INTRA4X4_MODE) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I4x4_PRED_MODE);
        }

        pIntra4x4FinalMode[g_kuiScan4[i as usize] as usize] = iFinalMode as i8;
        pIntraPredMode[g_kuiScan8[i as usize] as usize] = iBestMode;
        iSampleAvail[g_kCache30ScanIdx[i as usize] as usize] = 1;
    }

    let dst_modes = dq.grid.intra_pred_mode.get_mut(iMbXy);
    dst_modes[0] = pIntraPredMode[1 + 8 * 4];
    dst_modes[1] = pIntraPredMode[2 + 8 * 4];
    dst_modes[2] = pIntraPredMode[3 + 8 * 4];
    dst_modes[3] = pIntraPredMode[4 + 8 * 4];
    dst_modes[4] = pIntraPredMode[4 + 8 * 1];
    dst_modes[5] = pIntraPredMode[4 + 8 * 2];
    dst_modes[6] = pIntraPredMode[4 + 8 * 3];

    parse_intra_chroma_pred_mode(
        pCtx,
        &*pDec,
        dq,
        iMbXy,
        uiNeighAvail,
        pps_entropy,
        buf,
        pBsAux,
    )
}

pub fn ParseIntra8x8Mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    pIntraPredMode: &mut [i8; 48],
    buf: &[u8],
    pBsAux: &mut BsCursor,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    let dq: &mut DqLayerState = pCurDqLayer;
    let iMbXy = dq.iMbXyIndex as usize;
    let mut iSampleAvail = [0i32; 30];
    let uiNeighAvail;
    let mut uiCode = 0u32;
    let mut iCode = 0i32;

    pCtx.eIntraPredConstraint
        .MapNxNNeighToSample(pNeighAvail, &mut iSampleAvail);

    uiNeighAvail = ((iSampleAvail[5] << 3)
        | (iSampleAvail[6] << 2)
        | (iSampleAvail[0] << 1)
        | (iSampleAvail[1])) as u8;
    *dq.grid.intra_nxn_avail_flag.get_mut(iMbXy) = uiNeighAvail;

    let pps_entropy = pCtx.pps.bEntropyCodingModeFlag;

    let pIntra4x4FinalMode = dq.grid.intra4x4_final_mode.get_mut(iMbXy);
    for i in 0..4usize {
        let iPrevIntra4x4PredMode;
        if pps_entropy {
            let ret = ParseIntraPredModeLumaCabac(pCtx, &mut iCode);
            if ret != ERR_NONE {
                return ret;
            }
            iPrevIntra4x4PredMode = iCode;
        } else {
            let ret = BsGetOneBit(buf, &mut *pBsAux, &mut uiCode);
            if ret != 0 {
                return ret as i32;
            }
            iPrevIntra4x4PredMode = uiCode as i32;
        }
        let kiPredMode = PredIntra4x4Mode(pIntraPredMode, (i << 2) as i32);

        let mut iBestMode;
        if pps_entropy {
            if iPrevIntra4x4PredMode == -1 {
                iBestMode = kiPredMode as i8;
            } else {
                iBestMode = (iPrevIntra4x4PredMode
                    + if iPrevIntra4x4PredMode >= kiPredMode {
                        1
                    } else {
                        0
                    }) as i8;
            }
        } else {
            if iPrevIntra4x4PredMode != 0 {
                iBestMode = kiPredMode as i8;
            } else {
                let ret = BsGetBits(buf, &mut *pBsAux, 3, &mut uiCode);
                if ret != 0 {
                    return ret;
                }
                iBestMode =
                    (uiCode as i32 + if (uiCode as i32) >= kiPredMode { 1 } else { 0 }) as i8;
            }
        }

        let iFinalMode =
            CheckIntraNxNPredMode(&iSampleAvail, &mut iBestMode, (i << 2) as i32, true);
        if iFinalMode == GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INVALID_INTRA4X4_MODE) {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I4x4_PRED_MODE);
        }

        for j in 0..4usize {
            pIntra4x4FinalMode[g_kuiScan4[(i << 2) + j] as usize] = iFinalMode as i8;
            pIntraPredMode[g_kuiScan8[(i << 2) + j] as usize] = iBestMode;
            iSampleAvail[g_kCache30ScanIdx[(i << 2) + j] as usize] = 1;
        }
    }

    // `ST32 (&pIntraPredMode[iMbXy][0], LD32 (&pIntraPredMode[1 + 8 * 4]))` copies
    // four modes, not one; entries 1..3 feed the left-neighbour cache of the next
    // macroblock (WelsFillCacheConstrain0IntraNxN reads [3]).
    let dst_modes = dq.grid.intra_pred_mode.get_mut(iMbXy);
    dst_modes[0] = pIntraPredMode[1 + 8 * 4];
    dst_modes[1] = pIntraPredMode[2 + 8 * 4];
    dst_modes[2] = pIntraPredMode[3 + 8 * 4];
    dst_modes[3] = pIntraPredMode[4 + 8 * 4];
    dst_modes[4] = pIntraPredMode[4 + 8 * 1];
    dst_modes[5] = pIntraPredMode[4 + 8 * 2];
    dst_modes[6] = pIntraPredMode[4 + 8 * 3];

    parse_intra_chroma_pred_mode(
        pCtx,
        &*pDec,
        dq,
        iMbXy,
        uiNeighAvail,
        pps_entropy,
        buf,
        pBsAux,
    )
}

pub fn ParseIntra16x16Mode(
    pCtx: &mut SliceCtx<'_>,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    buf: &[u8],
    pBsAux: &mut BsCursor,
    pCurDqLayer: &mut DqLayerState,
) -> i32 {
    let dq: &mut DqLayerState = pCurDqLayer;
    let iMbXy = dq.iMbXyIndex as usize;
    let mut uiNeighAvail = 0u8;

    pCtx.eIntraPredConstraint
        .Map16x16NeighToSample(pNeighAvail, &mut uiNeighAvail);

    let pMode = &mut dq.grid.intra_pred_mode.get_mut(iMbXy)[7];
    if CheckIntra16x16PredMode(uiNeighAvail, pMode) != 0 {
        return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_I16x16_PRED_MODE);
    }
    if pCtx.uiChromaFormatIdc() == 0 {
        return ERR_NONE;
    }

    let pps_entropy = pCtx.pps.bEntropyCodingModeFlag;

    parse_intra_chroma_pred_mode(
        pCtx,
        pDec,
        dq,
        iMbXy,
        uiNeighAvail,
        pps_entropy,
        buf,
        pBsAux,
    )
}

fn WelsDecodeMbCabacIntraModeHelper(
    pCtx: &mut SliceCtx<'_>,
    pBsRd: &mut BsReader,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    pIntraPredMode: &mut [i8; 48],
    uiMbType: u32,
) -> i32 {
    {
        let buf = pCtx.sRawData.window_from(pBsRd.start);
        let pBsAux: &mut BsCursor = &mut pBsRd.cursor;
        let iMbXy = dq.iMbXyIndex as usize;

        if uiMbType == 0 {
            *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA4x4;
            let pps_transform8x8 = pCtx.pps.bTransform8x8ModeFlag;
            if pps_transform8x8 {
                let mut bTransformSize8x8Flag = false;
                let ret = ParseTransformSize8x8FlagCabac(
                    pCtx,
                    &mut *dq,
                    pNeighAvail,
                    &mut bTransformSize8x8Flag,
                );
                if ret != ERR_NONE {
                    return ret;
                }
                *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = bTransformSize8x8Flag;
            }
            pCtx.eIntraPredConstraint.FillCacheIntraNxN(
                pNeighAvail,
                pNonZeroCount,
                pIntraPredMode,
                dq,
            );

            if *dq.grid.transform_size8x8_flag.get(iMbXy) {
                *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA8x8;
                ParseIntra8x8Mode(pCtx, pDec, pNeighAvail, pIntraPredMode, buf, pBsAux, dq)
            } else {
                ParseIntra4x4Mode(pCtx, pDec, pNeighAvail, pIntraPredMode, buf, pBsAux, dq)
            }
        } else {
            *pDec.mb_type_mut(iMbXy) = MB_TYPE_INTRA16x16;
            *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = false;
            *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get_mut(iMbXy) = true;
            dq.grid.intra_pred_mode.get_mut(iMbXy)[7] = ((uiMbType as i32 - 1) & 3) as i8;
            *dq.grid.cbp.get_mut(iMbXy) = g_kuiI16CbpTable[((uiMbType - 1) >> 2) as usize] as i8;
            WelsFillCacheNonZeroCount(pNeighAvail, pNonZeroCount, Some(&*dq));
            ParseIntra16x16Mode(pCtx, pDec, pNeighAvail, buf, pBsAux, dq)
        }
    }
}

fn WelsDecodeMbCabacResidualHelper(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    scaled_tcoeff_mb: &mut [i16; 384],
    iScanIdxStart: usize,
) -> i32 {
    {
        let pps_layer_transform8x8 = pCtx.pps.bTransform8x8ModeFlag;
        let iMbXy = dq.iMbXyIndex as usize;
        let iMbXyIndex = dq.iMbXyIndex;
        let iMbWidth = dq.iMbWidth;
        let mb_type = pDec.mb_type(iMbXy);
        let mut uiCbp = 0u32;
        let uiCbpLuma;
        let uiCbpChroma;

        if mb_type != MB_TYPE_INTRA16x16 {
            let ret = ParseCbpInfoCabac(pCtx, pNeighAvail, &mut uiCbp);
            if ret != ERR_NONE {
                return ret;
            }
            *dq.grid.cbp.get_mut(iMbXy) = uiCbp as i8;
            if uiCbp == 0 {
                dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
            }
            uiCbpChroma = if pCtx.uiChromaFormatIdc() != 0 {
                uiCbp >> 4
            } else {
                0
            };
            uiCbpLuma = uiCbp & 15;
        } else {
            uiCbp = *dq.grid.cbp.get(iMbXy) as u32;
            uiCbpChroma = if pCtx.uiChromaFormatIdc() != 0 {
                uiCbp >> 4
            } else {
                0
            };
            uiCbpLuma = uiCbp & 15;
        }

        if uiCbp != 0 || mb_type == MB_TYPE_INTRA16x16 {
            if mb_type != MB_TYPE_INTRA16x16 {
                let bNeedParseTransformSize8x8Flag = should_parse_transform_size_8x8_flag(
                    pps_layer_transform8x8,
                    uiCbp & 0x0F,
                    mb_type,
                    *dq.grid.no_sub_mb_part_size_less_than8x8_flag.get(iMbXy),
                    pCtx.sps.bDirect8x8InferenceFlag,
                );

                if bNeedParseTransformSize8x8Flag {
                    let mut bTransformSize8x8Flag = false;
                    let ret = ParseTransformSize8x8FlagCabac(
                        pCtx,
                        &mut *dq,
                        pNeighAvail,
                        &mut bTransformSize8x8Flag,
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                    *dq.grid.transform_size8x8_flag.get_mut(iMbXy) = bTransformSize8x8Flag;
                }
            }

            let mut iQpDelta = 0i32;
            let ret = ParseDeltaQpCabac(pCtx, &mut *dq, &mut iQpDelta);
            if ret != ERR_NONE {
                return ret;
            }
            if iQpDelta > 25 || iQpDelta < -26 {
                return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_INFO_INVALID_QP);
            }
            let new_qp = (dq.sLayerInfo.sSliceInLayer.iLastMbQp + iQpDelta + 52) % 52;
            dq.sLayerInfo.sSliceInLayer.iLastMbQp = new_qp;
            set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, new_qp);
            let iLumaQp = new_qp as u8;

            let default_cbf = IS_INTRA(mb_type) as u8;
            let top_is_pcm = pNeighAvail.iTopAvail != 0
                && pDec.mb_type(iMbXy - iMbWidth as usize) == MB_TYPE_INTRA_PCM;
            let left_is_pcm =
                pNeighAvail.iLeftAvail != 0 && pDec.mb_type(iMbXy - 1) == MB_TYPE_INTRA_PCM;

            if mb_type == MB_TYPE_INTRA16x16 {
                scaled_tcoeff_mb[..256].fill(0);
                let ret = ParseResidualBlockCabac(
                    pNeighAvail,
                    pNonZeroCount,
                    0,
                    16,
                    &g_kuiLumaDcZigzagScan,
                    I16_LUMA_DC,
                    &mut scaled_tcoeff_mb[..],
                    iLumaQp,
                    pCtx,
                    iMbXyIndex,
                    iMbWidth,
                    &mut dq.grid.cbf_dc,
                    pDec.mb_type_slice(),
                );
                if ret != ERR_NONE {
                    return ret;
                }
                if uiCbpLuma != 0 {
                    let max_idx = std::cmp::max(iScanIdxStart, 1);
                    let ret = ParseResidual4x4GroupCabac(
                        pCtx,
                        pNonZeroCount,
                        dq.grid.nzc.get_mut(iMbXy),
                        &mut scaled_tcoeff_mb[..256],
                        &g_kuiZigzagScan[max_idx..],
                        14,
                        false,
                        0,
                        4,
                        0x0F,
                        I16_LUMA_AC,
                        iLumaQp,
                        default_cbf,
                        top_is_pcm,
                        left_is_pcm,
                    );
                    if ret != ERR_NONE {
                        dq.grid.nzc.get_mut(iMbXy)[..16].fill(0);
                        return ret;
                    }
                }
            } else {
                let is_intra = IS_INTRA(mb_type);
                if *dq.grid.transform_size8x8_flag.get(iMbXy) {
                    let luma_tcoeff: &mut [i16; 256] =
                        scaled_tcoeff_mb.first_chunk_mut::<256>().unwrap();
                    let ret = ParseResidual8x8GroupCabac(
                        pCtx,
                        dq.grid.nzc.get_mut(iMbXy),
                        luma_tcoeff,
                        &g_kuiZigzagScan8x8[iScanIdxStart..],
                        uiCbpLuma as u8,
                        is_intra,
                        iLumaQp,
                    );
                    if ret != ERR_NONE {
                        dq.grid.nzc.get_mut(iMbXy)[..16].fill(0);
                        return ret;
                    }
                } else {
                    let res_prop = if is_intra {
                        LUMA_DC_AC_INTRA
                    } else {
                        LUMA_DC_AC_INTER
                    };
                    let ret = ParseResidual4x4GroupCabac(
                        pCtx,
                        pNonZeroCount,
                        dq.grid.nzc.get_mut(iMbXy),
                        &mut scaled_tcoeff_mb[..256],
                        &g_kuiZigzagScan[iScanIdxStart..],
                        15,
                        true,
                        0,
                        4,
                        uiCbpLuma as u8,
                        res_prop,
                        iLumaQp,
                        default_cbf,
                        top_is_pcm,
                        left_is_pcm,
                    );
                    if ret != ERR_NONE {
                        dq.grid.nzc.get_mut(iMbXy)[..16].fill(0);
                        return ret;
                    }
                }
            }

            if uiCbpChroma == 1 || uiCbpChroma == 2 {
                scaled_tcoeff_mb[256..384].fill(0);
                for i in 0..2 {
                    let res_prop = if IS_INTRA(mb_type) {
                        if i != 0 { CHROMA_DC_V } else { CHROMA_DC_U }
                    } else {
                        if i != 0 {
                            CHROMA_DC_V_INTER
                        } else {
                            CHROMA_DC_U_INTER
                        }
                    };
                    let coeff_ptr = &mut scaled_tcoeff_mb[256 + i * 64..];
                    let ret = ParseResidualBlockCabac(
                        pNeighAvail,
                        pNonZeroCount,
                        16 + (i as i32 * 4),
                        4,
                        &g_kuiChromaDcScan,
                        res_prop,
                        coeff_ptr,
                        dq.grid.chroma_qp.get_mut(iMbXy)[i] as u8,
                        pCtx,
                        iMbXyIndex,
                        iMbWidth,
                        &mut dq.grid.cbf_dc,
                        pDec.mb_type_slice(),
                    );
                    if ret != ERR_NONE {
                        return ret;
                    }
                }
            }

            if uiCbpChroma == 2 {
                let max_idx = std::cmp::max(iScanIdxStart, 1);
                let chroma_qp = *dq.grid.chroma_qp.get(iMbXy);
                for i in 0..2 {
                    let res_prop = if IS_INTRA(mb_type) {
                        if i != 0 { CHROMA_AC_V } else { CHROMA_AC_U }
                    } else if i != 0 {
                        CHROMA_AC_V_INTER
                    } else {
                        CHROMA_AC_U_INTER
                    };
                    let start_idx = 16 + (i * 4);
                    let ret = ParseResidual4x4GroupCabac(
                        pCtx,
                        pNonZeroCount,
                        dq.grid.nzc.get_mut(iMbXy),
                        &mut scaled_tcoeff_mb[start_idx * 16..(start_idx + 4) * 16],
                        &g_kuiZigzagScan[max_idx..],
                        14,
                        false,
                        start_idx,
                        1,
                        0x01,
                        res_prop,
                        chroma_qp[i] as u8,
                        default_cbf,
                        top_is_pcm,
                        left_is_pcm,
                    );
                    if ret != ERR_NONE {
                        dq.grid.nzc.get_mut(iMbXy)[16..24].fill(0);
                        return ret;
                    }
                }
            }
        } else {
            let last_qp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
            set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, last_qp);
        }

        ERR_NONE
    }
}

/// Parses `end_of_slice_flag` and restores the CABAC engine to the bitstream when set.
#[inline(always)]
fn finish_cabac_mb_eos(pCtx: &mut SliceCtx<'_>, pBsRd: &mut BsReader, uiEosFlag: &mut u32) -> i32 {
    let ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
    if ret != ERR_NONE {
        return ret;
    }
    if *uiEosFlag != 0 {
        RestoreCabacDecEngineToBS(&mut *pCtx.sCabacDecEngine, pBsRd);
    }
    ERR_NONE
}

/// Validates and decodes CABAC intra MB syntax (`intra_type` in `0..=25`), including IPCM.
/// Returns `Ok(true)` if IPCM completed the MB (including EOS), `Ok(false)` to continue to residuals.
#[inline(always)]
fn decode_cabac_intra_or_ipcm(
    pCtx: &mut SliceCtx<'_>,
    pBsRd: &mut BsReader,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    pIntraPredMode: &mut [i8; 48],
    intra_type: u32,
    uiEosFlag: &mut u32,
) -> Result<bool, i32> {
    if intra_type > 25 {
        return Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_INFO_INVALID_MB_TYPE,
        ));
    }
    if pCtx.uiChromaFormatIdc() == 0
        && ((intra_type >= 5 && intra_type <= 12) || (intra_type >= 17 && intra_type <= 24))
    {
        return Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_INFO_INVALID_MB_TYPE,
        ));
    }
    if intra_type == 25 {
        let ret = ParseIPCMInfoCabac(pCtx, pBsRd, dq, pDec);
        if ret != ERR_NONE {
            return Err(ret);
        }
        dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
        let ret = finish_cabac_mb_eos(pCtx, pBsRd, uiEosFlag);
        return if ret == ERR_NONE { Ok(true) } else { Err(ret) };
    }

    let ret = WelsDecodeMbCabacIntraModeHelper(
        pCtx,
        pBsRd,
        dq,
        pDec,
        pNeighAvail,
        pNonZeroCount,
        pIntraPredMode,
        intra_type,
    );
    if ret != ERR_NONE {
        return Err(ret);
    }
    Ok(false)
}

/// Clears NZC/CBF DC, decodes CABAC residuals, and parses EOS (shared across I, P, and B slices).
#[inline(always)]
fn decode_cabac_residual_and_eos(
    pCtx: &mut SliceCtx<'_>,
    pBsRd: &mut BsReader,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pNeighAvail: &mut SWelsNeighAvail,
    pNonZeroCount: &mut [u8; 48],
    scaled_tcoeff_mb: &mut [i16; 384],
    uiEosFlag: &mut u32,
) -> i32 {
    let iScanIdxStart = dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt.uiScanIdxStart as usize;
    let iMbXy = dq.iMbXyIndex as usize;

    dq.grid.nzc.get_mut(iMbXy).fill(0);
    *dq.grid.cbf_dc.get_mut(iMbXy) = 0;

    let ret = WelsDecodeMbCabacResidualHelper(
        pCtx,
        dq,
        pDec,
        pNeighAvail,
        pNonZeroCount,
        scaled_tcoeff_mb,
        iScanIdxStart,
    );
    if ret != ERR_NONE {
        return ret;
    }
    finish_cabac_mb_eos(pCtx, pBsRd, uiEosFlag)
}

pub fn WelsDecodeMbCabacISliceBaseMode0(
    pCtx: &mut SliceCtx<'_>,
    pBsRd: &mut BsReader,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    _pRefs: &SliceRefBindings,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    let iMbXy = dq.iMbXyIndex as usize;
    let mut sNeighAvail = compute_neighbor_avail(dq, pDec);
    let mut pNonZeroCount = [0u8; 48];
    let mut pIntraPredMode = [0i8; 48];
    let mut uiMbType = 0u32;

    reset_mb_8x8_flags(dq, iMbXy);

    let ret = ParseMBTypeISliceCabac(pCtx, &sNeighAvail, &mut uiMbType);
    if ret != ERR_NONE {
        return ret;
    }

    match decode_cabac_intra_or_ipcm(
        pCtx,
        pBsRd,
        dq,
        pDec,
        &mut sNeighAvail,
        &mut pNonZeroCount,
        &mut pIntraPredMode,
        uiMbType,
        uiEosFlag,
    ) {
        Ok(true) => return ERR_NONE,
        Ok(false) => {}
        Err(ret) => return ret,
    }

    decode_cabac_residual_and_eos(
        pCtx,
        pBsRd,
        dq,
        pDec,
        &mut sNeighAvail,
        &mut pNonZeroCount,
        scaled_tcoeff,
        uiEosFlag,
    )
}
pub fn WelsDecodeMbCabacISlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    {
        let ret = {
            WelsDecodeMbCabacISliceBaseMode0(pCtx, pBsRd, dq, pDec, pRefs, uiEosFlag, scaled_tcoeff)
        };
        if ret != ERR_NONE {
            return ret;
        }
        ERR_NONE
    }
}

/// Shared CABAC `BaseMode0` MB decoder for P slices (`IS_B = false`) and B slices (`IS_B = true`).
fn WelsDecodeMbCabacInterSliceBaseMode0<const IS_B: bool>(
    pCtx: &mut SliceCtx<'_>,
    pBsRd: &mut BsReader,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    skip_avail: (i32, u32, i32, u32),
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    let inter_limit: u32 = if IS_B { 23 } else { 4 };
    let intra_offset: u32 = if IS_B { 23 } else { 5 };

    let iMbXy = dq.iMbXyIndex as usize;
    let mut pNonZeroCount = [0u8; 48];
    let mut pIntraPredMode = [0i8; 48];
    let mut uiMbType = 0u32;

    let ret = if IS_B {
        ParseMBTypeBSliceCabac(
            pCtx,
            skip_avail.0,
            skip_avail.1,
            skip_avail.2,
            skip_avail.3,
            &mut uiMbType,
        )
    } else {
        ParseMBTypePSliceCabac(pCtx, &mut uiMbType)
    };
    if ret != ERR_NONE {
        return ret;
    }

    let mut sNeighAvail = compute_neighbor_avail(dq, pDec);
    let pNeighAvail = &mut sNeighAvail;

    if uiMbType < inter_limit {
        let ret = if IS_B && uiMbType == 0 {
            decode_b_direct_16x16(pCtx, dq, pDec, pRefs, pNeighAvail, &mut pNonZeroCount)
        } else {
            let mut pMotionVector = [[[0i16; 2]; 30]; LIST_A];
            let mut pMvdCache = [[[0i16; 2]; 30]; LIST_A];
            let mut pRefIndex = [[0i8; 30]; LIST_A];
            *pDec.mb_type_mut(iMbXy) = if IS_B {
                g_ksInterBMbTypeInfo[uiMbType as usize].iType
            } else {
                g_ksInterPMbTypeInfo[uiMbType as usize].iType
            };
            WelsFillCacheInterCabac(
                pNeighAvail,
                &mut pNonZeroCount,
                &mut pMotionVector,
                &mut pMvdCache,
                &mut pRefIndex,
                &*dq,
                &*pDec,
            );
            if IS_B {
                let mut pDirect = [0i8; 30];
                WelsFillDirectCacheCabac(pNeighAvail, &mut pDirect, &*dq);
                ParseInterBMotionInfoCabac(
                    pCtx,
                    dq,
                    pDec,
                    pRefs,
                    pNeighAvail,
                    &mut pNonZeroCount,
                    &mut pMotionVector,
                    &mut pMvdCache,
                    &mut pRefIndex,
                    &mut pDirect,
                )
            } else {
                ParseInterPMotionInfoCabac(
                    pCtx,
                    dq,
                    pDec,
                    pRefs,
                    pNeighAvail,
                    &mut pNonZeroCount,
                    &mut pMotionVector,
                    &mut pMvdCache,
                    &mut pRefIndex,
                )
            }
        };
        if ret != ERR_NONE {
            return ret;
        }
    } else {
        match decode_cabac_intra_or_ipcm(
            pCtx,
            pBsRd,
            dq,
            pDec,
            pNeighAvail,
            &mut pNonZeroCount,
            &mut pIntraPredMode,
            uiMbType - intra_offset,
            uiEosFlag,
        ) {
            Ok(true) => return ERR_NONE,
            Ok(false) => {}
            Err(ret) => return ret,
        }
    }

    decode_cabac_residual_and_eos(
        pCtx,
        pBsRd,
        dq,
        pDec,
        pNeighAvail,
        &mut pNonZeroCount,
        scaled_tcoeff,
        uiEosFlag,
    )
}
pub fn WelsDecodeMbCabacPSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut uiCode = 0u32;

        *dq.grid.cbp.get_mut(iMbXy) = 0;
        *dq.grid.cbf_dc.get_mut(iMbXy) = 0;
        *dq.grid.chroma_pred_mode.get_mut(iMbXy) = C_PRED_DC as i8;
        reset_mb_8x8_flags(dq, iMbXy);

        // 8.4.2.1 gives a P macroblock no list-1 prediction, and neither the skip
        // short-cut below nor the inter paths write `pRefIndex[LIST_1]` or
        // `pMv[LIST_1]`, so they would hold whatever this pooled picture carried from
        // its previous use. A B slice below or right of this one compares list-1 motion
        // whenever the reference pictures match, so the unused list gets its defined
        // value: "no reference" and a zero vector.
        pDec.ref_index_mut(LIST_1, iMbXy).fill(REF_NOT_IN_LIST);
        pDec.mv_mut(LIST_1, iMbXy).fill([0; MV_A]);

        let skip_avail = compute_skip_avail(dq, pDec);
        let mut ret = ParseSkipFlagCabac(
            pCtx,
            skip_avail.0,
            skip_avail.1,
            skip_avail.2,
            skip_avail.3,
            &mut uiCode,
        );
        if ret != ERR_NONE {
            return ret;
        }

        if uiCode != 0 {
            let mut pMv = [0i16; 2];
            *pDec.mb_type_mut(iMbXy) = MB_TYPE_SKIP;
            let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
            nzc_mb.fill(0);
            let ref_slice = pDec.ref_index_mut(LIST_0, iMbXy);
            ref_slice.fill(0);

            let concealed0 = pRefs.note_ref_used(LIST_0, 0);
            *pCtx.bMbRefConcealed = pCtx.bRPLRError || *pCtx.bMbRefConcealed || concealed0;

            PredPSkipMvFromNeighbor(&mut *dq, &*pDec, &mut pMv);
            pDec.mv_mut(LIST_0, iMbXy).fill(pMv);
            dq.grid.mvd[LIST_0].get_mut(iMbXy).fill([0, 0]);

            let last_qp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
            set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, last_qp);

            dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;

            ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
            if ret != ERR_NONE {
                return ret;
            }
            return ERR_NONE;
        }

        WelsDecodeMbCabacInterSliceBaseMode0::<false>(
            pCtx,
            pBsRd,
            dq,
            pDec,
            pRefs,
            skip_avail,
            uiEosFlag,
            scaled_tcoeff,
        )
    }
}
pub fn WelsDecodeMbCabacBSlice(
    pCtx: &mut SliceCtx<'_>,
    dq: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &SliceRefBindings,
    pBsRd: &mut BsReader,
    uiEosFlag: &mut u32,
    scaled_tcoeff: &mut [i16; 384],
) -> i32 {
    {
        let iMbXy = dq.iMbXyIndex as usize;
        let mut uiCode = 0u32;

        *dq.grid.cbp.get_mut(iMbXy) = 0;
        *dq.grid.cbf_dc.get_mut(iMbXy) = 0;
        *dq.grid.chroma_pred_mode.get_mut(iMbXy) = C_PRED_DC as i8;
        reset_mb_8x8_flags(dq, iMbXy);

        let skip_avail = compute_skip_avail(dq, pDec);
        let mut ret = ParseSkipFlagCabac(
            pCtx,
            skip_avail.0,
            skip_avail.1,
            skip_avail.2,
            skip_avail.3,
            &mut uiCode,
        );
        if ret != ERR_NONE {
            return ret;
        }

        // `pDirect` is `*mut [i8; 16]`, so the row index is `iMbXy`: scaling it by 16
        // would walk 16 rows per macroblock and write past the allocation.
        dq.grid.direct.get_mut(iMbXy).fill(0);

        if uiCode != 0 {
            let mut pMv = [[0i16; 2]; 2];
            let mut ref_idx = [0i8; 2];
            let mut subMbType = 0u32;

            *pDec.mb_type_mut(iMbXy) = MB_TYPE_SKIP | MB_TYPE_DIRECT;
            let nzc_mb = dq.grid.nzc.get_mut(iMbXy);
            nzc_mb.fill(0);
            pDec.ref_index_mut(LIST_0, iMbXy).fill(0);
            pDec.ref_index_mut(LIST_1, iMbXy).fill(0);

            let c0 = pRefs.note_ref_used(LIST_0, 0);
            let c1 = pRefs.note_ref_used(LIST_1, 0);
            if pRefs.rplr_error || c0 || c1 || *pCtx.bMbRefConcealed {
                *pCtx.bMbRefConcealed = true;
                return GENERATE_ERROR_NO(ERR_LEVEL_SLICE_DATA, ERR_INFO_REFERENCE_PIC_LOST);
            }

            if dq
                .sLayerInfo
                .sSliceInLayer
                .sSliceHeaderExt
                .sSliceHeader
                .iDirectSpatialMvPredFlag
                != 0
            {
                ret = PredMvBDirectSpatial(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    &mut pMv,
                    &mut ref_idx,
                    &mut subMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            } else {
                ret = PredBDirectTemporal(
                    pCtx,
                    &mut *dq,
                    &mut *pDec,
                    &mut pMv,
                    &mut ref_idx,
                    &mut subMbType,
                );
                if ret != ERR_NONE {
                    return ret;
                }
            }
            if pRefs.needs_ref_tracking() {
                let r_mb = pDec.ref_index_ref(LIST_0, iMbXy);
                for &c in &[0usize, 2, 8, 10] {
                    if r_mb[c] >= 0 {
                        let _ = pRefs.note_ref_used(LIST_0, r_mb[c]);
                    }
                }
            }

            let last_qp = dq.sLayerInfo.sSliceInLayer.iLastMbQp;
            set_mb_luma_and_chroma_qp(pCtx, dq, iMbXy, last_qp);

            dq.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;

            ret = ParseEndOfSliceCabac(pCtx, uiEosFlag);
            if ret != ERR_NONE {
                return ret;
            }
            return ERR_NONE;
        }

        WelsDecodeMbCabacInterSliceBaseMode0::<true>(
            pCtx,
            pBsRd,
            dq,
            pDec,
            pRefs,
            skip_avail,
            uiEosFlag,
            scaled_tcoeff,
        )
    }
}

// ============================================================================
// Top-Level Slice Decoding Orchestrators
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(crate) fn decode_slice_worker<'a>(
    pCtx: &mut SliceCtx<'_>,
    pCurDqLayer: &mut DqLayerState,
    pDec: &mut PicWriter,
    pRefs: &'a SliceRefBindings,
    pBsRd: &mut BsReader,
    coeff_buf: &mut [[i16; 384]; RECON_COEFF_BATCH],
    bReconstruct: bool,
    is_ref_nal: bool,
    max_inline_deblock_row: usize,
    allow_progressive_publish: bool,
    slice_recon_damaged: &mut bool,
) -> i32 {
    pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice = 0;
    pCurDqLayer.sLayerInfo.sSliceInLayer.iReconFailMbCount = -1;
    debug_assert!(
        pRefs
            .ref_list
            .iter()
            .flatten()
            .flatten()
            .all(|r| !std::ptr::eq(r.pic(), pDec.pic())),
        "destination picture must never alias a reference picture"
    );

    let slice_type = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .eSliceType;

    let pDecMbFunc: PWelsDecMbFunc = if pCtx.pps.bEntropyCodingModeFlag {
        if slice_type == EWelsSliceType::P_SLICE {
            WelsDecodeMbCabacPSlice
        } else if slice_type == EWelsSliceType::B_SLICE {
            WelsDecodeMbCabacBSlice
        } else {
            WelsDecodeMbCabacISlice
        }
    } else if slice_type == EWelsSliceType::P_SLICE {
        WelsDecodeMbCavlcPSlice
    } else if slice_type == EWelsSliceType::B_SLICE {
        WelsDecodeMbCavlcBSlice
    } else {
        WelsDecodeMbCavlcISlice
    };

    pCtx.eIntraPredConstraint = IntraPredConstraint::from_flag(pCtx.pps.bConstainedIntraPredFlag);
    pCtx.eSliceType = slice_type;
    if pCtx.pps.bEntropyCodingModeFlag {
        let iQp = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iSliceQp;
        let iCabacInitIdc = pCurDqLayer
            .sLayerInfo
            .sSliceInLayer
            .sSliceHeaderExt
            .sSliceHeader
            .iCabacInitIdc;
        WelsCabacContextInit(
            pCtx.pCabacCtx,
            pCurDqLayer.sLayerInfo.sSliceInLayer.eSliceType,
            iCabacInitIdc,
            iQp,
        );
        pCurDqLayer.sLayerInfo.sSliceInLayer.iLastDeltaQp = 0;
        let err = InitCabacDecEngineFromBS(pCtx.sCabacDecEngine, pBsRd, pCtx.sRawData);
        if err != ERR_NONE {
            return err;
        }
    }

    let bEcEnabled = pCtx.bEcActive;

    let (filter_idc, e_slice_type, alpha_offset, beta_offset, first_mb) = {
        let slice = &pCurDqLayer.sLayerInfo.sSliceInLayer;
        let sh = &slice.sSliceHeaderExt.sSliceHeader;
        (
            sh.uiDisableDeblockingFilterIdc,
            slice.eSliceType,
            sh.iSliceAlphaC0Offset,
            sh.iSliceBetaOffset,
            sh.iFirstMbInSlice,
        )
    };
    let mb_w = pCurDqLayer.iMbWidth.max(0) as usize;
    let mb_h = pCurDqLayer.iMbHeight.max(0) as usize;

    let mut iNextMbXyIndex = first_mb;
    if pCurDqLayer.iMbWidth > 0 {
        pCurDqLayer.iMbX = iNextMbXyIndex % pCurDqLayer.iMbWidth;
        pCurDqLayer.iMbY = iNextMbXyIndex / pCurDqLayer.iMbWidth;
    }
    pCurDqLayer.iMbXyIndex = iNextMbXyIndex;
    pCurDqLayer.sLayerInfo.sSliceInLayer.iMbSkipRun = -1;
    let iSliceIdc = (first_mb << 7) + pCurDqLayer.uiLayerDqId as i32;

    let kiCountNumMb = pCtx.sps.uiTotalMbCount as i32;

    let bDoRecon = bReconstruct
        && !pCtx.bParseOnly
        && (pCtx.bAvcBasedFlag || (pCurDqLayer.iMbWidth << 4) == pCtx.iCurSeqIntervalMaxPicWidth);
    let recon_flags = SliceReconFlags {
        is_p_slice: pCtx.eSliceType == EWelsSliceType::P_SLICE,
        weighted_bipred_idc_is_1: pCtx.pps.uiWeightedBipredIdc == 1,
        ref_pics_ok: pRefs.ref_pics_ok,
    };

    let is_ipb = e_slice_type == EWelsSliceType::I_SLICE as u8
        || e_slice_type == EWelsSliceType::P_SLICE as u8
        || e_slice_type == EWelsSliceType::B_SLICE as u8;
    let is_p = e_slice_type == EWelsSliceType::P_SLICE as u8;
    let is_b = e_slice_type == EWelsSliceType::B_SLICE as u8;
    let clear_l0 = !is_p && !is_b && pCurDqLayer.ref_pic_written[LIST_0];
    let clear_l1 = !is_b && pCurDqLayer.ref_pic_written[LIST_1];
    let need_record_ref = bDoRecon
        && is_ipb
        && (filter_idc == 0 || filter_idc == 2)
        && (is_p || is_b || clear_l0 || clear_l1);
    let ref_lut0 = if need_record_ref {
        build_ref_tag_lut256(&pRefs.ref_tag_lut[LIST_0])
    } else {
        [0u8; 256]
    };
    let ref_lut1 = if need_record_ref && is_b {
        build_ref_tag_lut256(&pRefs.ref_tag_lut[LIST_1])
    } else {
        [0u8; 256]
    };
    let mut ref_written_end = 0usize;
    let mut slice_idx: u16 = 0;
    let mut slice_recon_end_mb = pCurDqLayer.row_state.contiguous_recon_end_mb;

    if bDoRecon {
        let params = SliceDeblockParams {
            filter_idc: filter_idc as i8,
            slice_type: e_slice_type,
            alpha_offset: alpha_offset as i8,
            beta_offset: beta_offset as i8,
        };
        let sp = &mut pCurDqLayer.row_state.slice_params;
        slice_idx = if sp.last().is_some_and(|p| *p == params) {
            (sp.len() - 1) as u16
        } else if let Some(pos) = sp.iter().position(|p| *p == params) {
            pos as u16
        } else if sp.len() < u16::MAX as usize {
            let idx = sp.len() as u16;
            sp.push(params);
            idx
        } else {
            (sp.len() - 1) as u16
        };

        if mb_w > 0 && first_mb >= 0 {
            let first_mb_u = first_mb as usize;
            if first_mb_u < slice_recon_end_mb {
                slice_recon_end_mb = first_mb_u;
            }
        }

        if need_record_ref {
            if is_p || is_b {
                if first_mb != 0 && pCurDqLayer.ref_pic_dirty[LIST_0] {
                    pCurDqLayer.ref_picture[LIST_0].as_mut_slice().fill([0; 4]);
                    pCurDqLayer.ref_pic_dirty[LIST_0] = false;
                }
                pCurDqLayer.ref_pic_written[LIST_0] = true;
            }
            if is_b {
                if first_mb != 0 && pCurDqLayer.ref_pic_dirty[LIST_1] {
                    pCurDqLayer.ref_picture[LIST_1].as_mut_slice().fill([0; 4]);
                    pCurDqLayer.ref_pic_dirty[LIST_1] = false;
                }
                pCurDqLayer.ref_pic_written[LIST_1] = true;
            }
        }
    }

    let can_inline_deblock = bDoRecon
        && is_ipb
        && filter_idc <= 2
        && pDec.pic().has_planes()
        && mb_w > 0
        && mb_h > 0
        && first_mb >= 0
        && first_mb as usize == pCurDqLayer.row_state.contiguous_recon_end_mb;

    let finish_ref_pic_dirty = |dq: &mut DqLayerState, written_end: usize| {
        if !(bDoRecon && need_record_ref && first_mb == 0) {
            return;
        }
        let dq_len = dq.ref_picture[LIST_0].as_slice().len();
        if (is_p || is_b) && dq.ref_pic_dirty[LIST_0] {
            if written_end < dq_len {
                dq.ref_picture[LIST_0].as_mut_slice()[written_end..].fill([0; 4]);
            }
            dq.ref_pic_dirty[LIST_0] = false;
        }
        if is_b && dq.ref_pic_dirty[LIST_1] {
            if written_end < dq_len {
                dq.ref_picture[LIST_1].as_mut_slice()[written_end..].fill([0; 4]);
            }
            dq.ref_pic_dirty[LIST_1] = false;
        }
    };

    let advance_inline_rows = |dq: &mut DqLayerState, pDec: &mut PicWriter, recon_end_mb: usize| {
        if !can_inline_deblock {
            return;
        }
        advance_inline_rows(
            dq,
            pDec,
            recon_end_mb,
            mb_w,
            mb_h,
            filter_idc,
            max_inline_deblock_row,
            is_ref_nal,
            allow_progressive_publish,
        );
    };

    // Micro-batch entropy decode and reconstruction so CABAC state stays hot in
    // registers/L1 during parsing and IDCT/MC stay hot during reconstruction,
    // while hoisting all reference plane waits/resolutions to once per batch.
    // Flush at every MB row boundary (or 128 coded MBs / 512 total MBs) so
    // inline row deblocking, border expansion, and progressive publication
    // happen immediately after each completed MB row.
    const MB_BATCH: usize = 512;
    static EMPTY_TCOEFF: [i16; 384] = [0i16; 384];
    static EMPTY_BATCH_REFS: BatchRefPlanes<'static> = BatchRefPlanes::empty();

    #[derive(Copy, Clone)]
    struct PendingRecon {
        mb_xy: i32,
        mb_x: i32,
        mb_y: i32,
        mb_count: i32,
        coeff_slot: i16,
    }

    struct BatchReconCfg<'a> {
        recon_flags: SliceReconFlags,
        slice_idx: u16,
        first_mb: i32,
        is_p: bool,
        is_b: bool,
        clear_l0: bool,
        clear_l1: bool,
        need_record_ref: bool,
        can_inline_deblock: bool,
        ref_lut0: &'a [u8; 256],
        ref_lut1: &'a [u8; 256],
    }

    // Kept out-of-line so prefetch logic is not duplicated across the prime and
    // steady-state loops of `reconstruct_pending_batch` (keeps L1I footprint down).
    #[inline(never)]
    fn prefetch_mb(
        batch_refs: &BatchRefPlanes<'_>,
        dst_planes: &[PlaneBandMut<'_>; 3],
        meta: &MbMetaRef<'_>,
        pf: &PendingRecon,
        is_b: bool,
    ) {
        // 64-byte cache-line stagger (matching FFmpeg's prefetch_motion):
        // 4 MBs wide in luma (4 * 16 B) -> 4 rows per MB via (mb_x & 3) * 4;
        // 8 MBs wide in chroma (8 * 8 B) -> 1 row per MB via (mb_x & 7).
        let lx_base = (pf.mb_x << 4).wrapping_add(8);
        let ly_base = (pf.mb_y << 4).wrapping_add((pf.mb_x & 3) << 2);
        let cx_base = (pf.mb_x << 3).wrapping_add(4);
        let cy_base = (pf.mb_y << 3).wrapping_add(pf.mb_x & 7);

        let pf_xy = pf.mb_xy as usize;
        if let Some(&pf_type) = meta.mb_type.get(pf_xy)
            && IS_INTER(pf_type)
        {
            let mask = if is_b {
                (IS_DIR(pf_type, 0, LIST_0) as u32) | ((IS_DIR(pf_type, 0, LIST_1) as u32) << 1)
            } else {
                1
            };
            for list in 0..LIST_A {
                if (mask & (1 << list)) == 0 {
                    continue;
                }
                if let (Some(rs), Some(mvs)) =
                    (meta.ref_index[list].get(pf_xy), meta.mv[list].get(pf_xy))
                    && let Some(BatchRef::Ready(bands)) =
                        batch_refs.refs[list].get(rs[0] as u8 as usize)
                {
                    let mv = mvs[0];
                    let ((y_buf, y_off, y_stride), (u_buf, v_buf, c_off, c_stride)) = bands
                        .prefetch_parts(
                            lx_base.wrapping_add((mv[0] >> 2) as i32) as isize,
                            ly_base.wrapping_add((mv[1] >> 2) as i32) as isize,
                            cx_base.wrapping_add((mv[0] >> 3) as i32) as isize,
                            cy_base.wrapping_add((mv[1] >> 3) as i32) as isize,
                        );
                    kernels::mc::prefetch_rows::<4>(y_buf, y_off, y_stride);
                    kernels::mc::prefetch_rows::<1>(u_buf, c_off, c_stride);
                    kernels::mc::prefetch_rows::<1>(v_buf, c_off, c_stride);
                }
            }
        }

        let (y_buf, y_off, y_stride) =
            dst_planes[0].prefetch_part(lx_base as isize, ly_base as isize);
        let (u_buf, u_off, u_stride) =
            dst_planes[1].prefetch_part(cx_base as isize, cy_base as isize);
        let (v_buf, v_off, v_stride) =
            dst_planes[2].prefetch_part(cx_base as isize, cy_base as isize);
        kernels::mc::prefetch_rows::<4>(y_buf, y_off, y_stride);
        kernels::mc::prefetch_rows::<1>(u_buf, u_off, u_stride);
        kernels::mc::prefetch_rows::<1>(v_buf, v_off, v_stride);
    }

    #[inline(never)]
    fn reconstruct_pending_batch(
        cfg: &BatchReconCfg<'_>,
        pCtx: &mut SliceCtx<'_>,
        dq: &mut DqLayerState,
        pDec: &mut PicWriter,
        batch: &[PendingRecon],
        coeff_buf: &[[i16; 384]; RECON_COEFF_BATCH],
        batch_refs: &BatchRefPlanes<'_>,
        written_end: &mut usize,
        recon_end_mb: &mut usize,
    ) {
        const PREFETCH_AHEAD: usize = 4;
        let (saved_xy, saved_x, saved_y) = (dq.iMbXyIndex, dq.iMbX, dq.iMbY);
        let has_planes = pDec.pic().has_planes();
        let (mut dst_planes, meta) = pDec.tail_planes_and_all_mb_meta();
        let do_prefetch = kernels::mc::HAS_PREFETCH
            && has_planes
            && (cfg.is_p || cfg.is_b)
            && cfg.recon_flags.ref_pics_ok
            && !meta.mb_type.is_empty();
        if do_prefetch {
            for pf in batch.iter().take(PREFETCH_AHEAD) {
                prefetch_mb(batch_refs, &dst_planes, &meta, pf, cfg.is_b);
            }
        }
        let mut done_len = 0usize;
        let start_xy = batch[0].mb_xy as usize;
        let mut contiguous = true;
        for (idx, &item) in batch.iter().enumerate() {
            if dq.sLayerInfo.sSliceInLayer.iReconFailMbCount >= 0 {
                break;
            }
            if do_prefetch && let Some(pf) = batch.get(idx + PREFETCH_AHEAD) {
                prefetch_mb(batch_refs, &dst_planes, &meta, pf, cfg.is_b);
            }
            dq.iMbXyIndex = item.mb_xy;
            dq.iMbX = item.mb_x;
            dq.iMbY = item.mb_y;
            let tc = if item.coeff_slot >= 0 {
                &coeff_buf[item.coeff_slot as usize]
            } else {
                &EMPTY_TCOEFF
            };
            let recon_ret = WelsTargetMbConstruction(
                pCtx,
                dq,
                has_planes,
                &mut dst_planes,
                &meta,
                batch_refs,
                cfg.recon_flags,
                tc,
            );
            if recon_ret != ERR_NONE {
                dq.sLayerInfo.sSliceInLayer.iReconFailMbCount = item.mb_count;
                break;
            }
            if item.mb_xy as usize != start_xy + idx {
                contiguous = false;
            }
            done_len = idx + 1;
        }
        if done_len > 0 {
            if contiguous {
                let end_xy = start_xy + done_len;
                dq.row_state.mb_slice_idx.as_mut_slice()[start_xy..end_xy].fill(cfg.slice_idx);
                if cfg.can_inline_deblock && start_xy <= *recon_end_mb && *recon_end_mb < end_xy {
                    *recon_end_mb = end_xy;
                }
                if cfg.need_record_ref {
                    let mb_types = &meta.mb_type[start_xy..end_xy];
                    if cfg.is_b {
                        let r0s = &meta.ref_index[LIST_0][start_xy..end_xy];
                        let r1s = &meta.ref_index[LIST_1][start_xy..end_xy];
                        let [rp0, rp1] = &mut dq.ref_picture;
                        let dst0 = &mut rp0.as_mut_slice()[start_xy..end_xy];
                        let dst1 = &mut rp1.as_mut_slice()[start_xy..end_xy];
                        for (((dst0_i, dst1_i), &mb_type), (r0, r1)) in dst0
                            .iter_mut()
                            .zip(dst1.iter_mut())
                            .zip(mb_types)
                            .zip(r0s.iter().zip(r1s))
                        {
                            if IS_INTRA(mb_type) {
                                *dst0_i = [0; 4];
                                *dst1_i = [0; 4];
                            } else {
                                *dst0_i = resolve_mb_ref_pics_lut256(r0, cfg.ref_lut0);
                                *dst1_i = resolve_mb_ref_pics_lut256(r1, cfg.ref_lut1);
                            }
                        }
                    } else if cfg.is_p {
                        let r0s = &meta.ref_index[LIST_0][start_xy..end_xy];
                        let dst0 = &mut dq.ref_picture[LIST_0].as_mut_slice()[start_xy..end_xy];
                        for ((dst0_i, &mb_type), r0) in dst0.iter_mut().zip(mb_types).zip(r0s) {
                            *dst0_i = if IS_INTRA(mb_type) {
                                [0; 4]
                            } else {
                                resolve_mb_ref_pics_lut256(r0, cfg.ref_lut0)
                            };
                        }
                        if cfg.clear_l1 {
                            dq.ref_picture[LIST_1].as_mut_slice()[start_xy..end_xy].fill([0; 4]);
                        }
                    } else {
                        if cfg.clear_l0 {
                            dq.ref_picture[LIST_0].as_mut_slice()[start_xy..end_xy].fill([0; 4]);
                        }
                        if cfg.clear_l1 {
                            dq.ref_picture[LIST_1].as_mut_slice()[start_xy..end_xy].fill([0; 4]);
                        }
                    }
                    if cfg.first_mb == 0 && start_xy <= *written_end && *written_end < end_xy {
                        *written_end = end_xy;
                    }
                }
            } else {
                for item in &batch[..done_len] {
                    let mb_xy = item.mb_xy as usize;
                    *dq.row_state.mb_slice_idx.get_mut(mb_xy) = cfg.slice_idx;
                    if cfg.need_record_ref {
                        let mb_type = meta.mb_type[mb_xy];
                        let ref0 = &meta.ref_index[LIST_0][mb_xy];
                        let ref1 = &meta.ref_index[LIST_1][mb_xy];
                        record_mb_ref_pics_entry(
                            cfg.is_p,
                            cfg.is_b,
                            cfg.clear_l0,
                            cfg.clear_l1,
                            cfg.ref_lut0,
                            cfg.ref_lut1,
                            dq,
                            mb_type,
                            ref0,
                            ref1,
                            mb_xy,
                        );
                        if cfg.first_mb == 0 && mb_xy == *written_end {
                            *written_end = mb_xy + 1;
                        }
                    }
                    if cfg.can_inline_deblock && mb_xy == *recon_end_mb {
                        *recon_end_mb = mb_xy + 1;
                    }
                }
            }
        }
        dq.iMbXyIndex = saved_xy;
        dq.iMbX = saved_x;
        dq.iMbY = saved_y;
    }

    let batch_cfg = BatchReconCfg {
        recon_flags,
        slice_idx,
        first_mb,
        is_p,
        is_b,
        clear_l0,
        clear_l1,
        need_record_ref,
        can_inline_deblock,
        ref_lut0: &ref_lut0,
        ref_lut1: &ref_lut1,
    };

    let mut uiEosFlag: u32 = 0;
    let mut pending = [PendingRecon {
        mb_xy: 0,
        mb_x: 0,
        mb_y: 0,
        mb_count: 0,
        coeff_slot: -1,
    }; MB_BATCH];
    let mut pending_len = 0usize;
    let mut coeff_used = 0usize;
    let mut flushed_any = false;
    let mut cur_max_qpel = [[i32::MIN; MAX_DPB_COUNT]; LIST_A];

    const PADDING_LENGTH: i32 = 32;
    let max_clip_y = ((pCurDqLayer.iMbHeight << 4) + PADDING_LENGTH - 19) * 4;
    let mut in_flight_mask = if bDoRecon && (is_p || is_b) {
        pRefs.refresh_in_flight_mask(is_p, is_b)
    } else {
        [0; LIST_A]
    };
    let mut track_in_flight = (in_flight_mask[0] | in_flight_mask[1]) != 0;
    let mut batch_refs: BatchRefPlanes<'a> = BatchRefPlanes::empty();
    // Skips the out-of-line `fill_cached_full` call and active-ref loop on rows 1..N once resolved.
    let mut full_refs_ready = false;

    let flush_batch = |pCtx: &mut SliceCtx<'_>,
                       dq: &mut DqLayerState,
                       pDec: &mut PicWriter,
                       pRefs: &'a SliceRefBindings,
                       batch: &[PendingRecon],
                       coeff_buf: &[[i16; 384]; RECON_COEFF_BATCH],
                       batch_refs: &mut BatchRefPlanes<'a>,
                       full_refs_ready: &mut bool,
                       in_flight_mask: &mut [u32; LIST_A],
                       track_in_flight: &mut bool,
                       cur_max_qpel: &mut [[i32; MAX_DPB_COUNT]; LIST_A],
                       written_end: &mut usize,
                       recon_end_mb: &mut usize| {
        if batch.is_empty() {
            return;
        }
        if !(is_p || is_b) {
            reconstruct_pending_batch(
                &batch_cfg,
                pCtx,
                dq,
                pDec,
                batch,
                coeff_buf,
                &EMPTY_BATCH_REFS,
                written_end,
                recon_end_mb,
            );
        } else if *track_in_flight {
            let req_rows = finalize_batch_req_rows(pRefs, in_flight_mask, cur_max_qpel);
            *cur_max_qpel = [[i32::MIN; MAX_DPB_COUNT]; LIST_A];
            batch_refs.update_for_batch(pRefs, &req_rows, in_flight_mask, is_p, is_b);
            reconstruct_pending_batch(
                &batch_cfg,
                pCtx,
                dq,
                pDec,
                batch,
                coeff_buf,
                batch_refs,
                written_end,
                recon_end_mb,
            );
            *in_flight_mask = pRefs.refresh_in_flight_mask(is_p, is_b);
            *track_in_flight = (in_flight_mask[0] | in_flight_mask[1]) != 0;
        } else {
            if !*full_refs_ready {
                batch_refs.fill_cached_full(pRefs, is_p, is_b);
                *full_refs_ready = true;
            }
            reconstruct_pending_batch(
                &batch_cfg,
                pCtx,
                dq,
                pDec,
                batch,
                coeff_buf,
                batch_refs,
                written_end,
                recon_end_mb,
            );
        }
    };

    loop {
        if iNextMbXyIndex < 0 || iNextMbXyIndex >= kiCountNumMb {
            break;
        }

        *pCurDqLayer.grid.slice_idc.get_mut(iNextMbXyIndex as usize) = iSliceIdc;
        *pCtx.bMbRefConcealed = false;
        let slot_idx = if bDoRecon { coeff_used } else { 0 };
        let iRet = pDecMbFunc(
            pCtx,
            pCurDqLayer,
            pDec,
            pRefs,
            pBsRd,
            &mut uiEosFlag,
            &mut coeff_buf[slot_idx],
        );
        *pCurDqLayer
            .grid
            .mb_ref_concealed_flag
            .get_mut(iNextMbXyIndex as usize) = *pCtx.bMbRefConcealed;
        if iRet != ERR_NONE {
            if bDoRecon {
                if bEcEnabled {
                    if pending_len > 0 {
                        flush_batch(
                            pCtx,
                            pCurDqLayer,
                            pDec,
                            pRefs,
                            &pending[..pending_len],
                            coeff_buf,
                            &mut batch_refs,
                            &mut full_refs_ready,
                            &mut in_flight_mask,
                            &mut track_in_flight,
                            &mut cur_max_qpel,
                            &mut ref_written_end,
                            &mut slice_recon_end_mb,
                        );
                        advance_inline_rows(pCurDqLayer, pDec, slice_recon_end_mb);
                    }
                } else if flushed_any {
                    *slice_recon_damaged = true;
                }
                finish_ref_pic_dirty(pCurDqLayer, ref_written_end);
            }
            return iRet;
        }

        let cur_mb_count = pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
        if bDoRecon && pCurDqLayer.sLayerInfo.sSliceInLayer.iReconFailMbCount < 0 {
            let mb_xy = iNextMbXyIndex as usize;
            let mb_type = pDec.mb_type(mb_xy);
            let cbp = *pCurDqLayer.grid.cbp.get(mb_xy);
            let coeff_slot =
                if mb_type != MB_TYPE_INTRA_PCM && (cbp != 0 || mb_type == MB_TYPE_INTRA16x16) {
                    let s = coeff_used as i16;
                    coeff_used += 1;
                    s
                } else {
                    -1
                };
            pending[pending_len] = PendingRecon {
                mb_xy: iNextMbXyIndex,
                mb_x: pCurDqLayer.iMbX,
                mb_y: pCurDqLayer.iMbY,
                mb_count: cur_mb_count,
                coeff_slot,
            };
            pending_len += 1;

            if track_in_flight {
                let meta = pDec.all_mb_meta();
                accumulate_mb_ref_qpel(
                    &in_flight_mask,
                    max_clip_y,
                    pCurDqLayer,
                    &meta,
                    recon_flags.is_p_slice,
                    recon_flags.ref_pics_ok,
                    mb_xy,
                    pCurDqLayer.iMbY,
                    &mut cur_max_qpel,
                );
            }

            let at_row_end = can_inline_deblock && (pCurDqLayer.iMbX + 1 == pCurDqLayer.iMbWidth);
            if pending_len == MB_BATCH || coeff_used == RECON_COEFF_BATCH || at_row_end {
                flush_batch(
                    pCtx,
                    pCurDqLayer,
                    pDec,
                    pRefs,
                    &pending[..pending_len],
                    coeff_buf,
                    &mut batch_refs,
                    &mut full_refs_ready,
                    &mut in_flight_mask,
                    &mut track_in_flight,
                    &mut cur_max_qpel,
                    &mut ref_written_end,
                    &mut slice_recon_end_mb,
                );
                advance_inline_rows(pCurDqLayer, pDec, slice_recon_end_mb);
                flushed_any = true;
                pending_len = 0;
                coeff_used = 0;
            }
        }

        pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice = cur_mb_count + 1;
        if uiEosFlag != 0 {
            break;
        }

        iNextMbXyIndex += 1;
        if pCurDqLayer.iMbWidth > 0 {
            pCurDqLayer.iMbX += 1;
            if pCurDqLayer.iMbX >= pCurDqLayer.iMbWidth {
                pCurDqLayer.iMbX = 0;
                pCurDqLayer.iMbY += 1;
            }
        }
        pCurDqLayer.iMbXyIndex = iNextMbXyIndex;
    }

    if bDoRecon {
        if pending_len > 0 {
            flush_batch(
                pCtx,
                pCurDqLayer,
                pDec,
                pRefs,
                &pending[..pending_len],
                coeff_buf,
                &mut batch_refs,
                &mut full_refs_ready,
                &mut in_flight_mask,
                &mut track_in_flight,
                &mut cur_max_qpel,
                &mut ref_written_end,
                &mut slice_recon_end_mb,
            );
            advance_inline_rows(pCurDqLayer, pDec, slice_recon_end_mb);
        }
        finish_ref_pic_dirty(pCurDqLayer, ref_written_end);
    }

    ERR_NONE
}

use crate::decoder::cabac_decoder::{
    InitCabacDecEngineFromBS, RestoreCabacDecEngineToBS, WelsCabacContextInit,
};
use crate::decoder::deblocking::{
    WelsRecordRefPicturesSlice, build_ref_tag_lut256, deblock_mb_row_bands, expand_mb_row_planes,
    record_mb_ref_pics_entry, resolve_mb_ref_pics_lut256,
};
use crate::decoder::dec_golomb::{
    BsGetBits, BsGetOneBit, BsGetSe, BsGetUe, g_kuiInterCbpTable, g_kuiInterCbpTable400,
};
pub use crate::decoder::dec_golomb::{g_kuiIntra4x4CbpTable, g_kuiIntra4x4CbpTable400};
use crate::decoder::decoder_core::SliceDeblockParams;
use crate::decoder::mv_pred::{
    PredBDirectTemporal, PredMvBDirectSpatial, PredPSkipMvFromNeighbor, REF_NOT_IN_LIST, SubMbType,
};
use crate::decoder::parse_mb_syn_cabac::{
    ParseCbpInfoCabac, ParseDeltaQpCabac, ParseEndOfSliceCabac, ParseIPCMInfoCabac,
    ParseInterBMotionInfoCabac, ParseInterPMotionInfoCabac, ParseIntraPredModeChromaCabac,
    ParseIntraPredModeLumaCabac, ParseMBTypeBSliceCabac, ParseMBTypeISliceCabac,
    ParseMBTypePSliceCabac, ParseResidual4x4GroupCabac, ParseResidual8x8GroupCabac,
    ParseResidualBlockCabac, ParseSkipFlagCabac, ParseTransformSize8x8FlagCabac,
};
use crate::decoder::parse_mb_syn_cavlc::{
    CheckIntra16x16PredMode, CheckIntraChromaPredMode, CheckIntraNxNPredMode, ParseInterBInfo,
    ParseInterInfo, PredIntra4x4Mode, SVlcTable, WelsFillCacheConstrain1IntraNxN,
    WelsFillCacheInter, WelsFillCacheInterCabac, WelsFillCacheNonZeroCount,
    WelsFillDirectCacheCabac, WelsResidualBlockCavlc, WelsResidualBlockCavlc8x8,
    compute_neighbor_avail, compute_skip_avail,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::SpsRef;
    use crate::decoder::frame_job::WorkerState;
    use crate::decoder::parameter_sets::{SPps, SSps};

    #[test]
    fn test_worker_ensure_dequant_tables() {
        let mut worker = WorkerState::new_empty_boxed();
        let mut sps = SSps::default();
        sps.bSeqScalingMatrixPresentFlag = true;
        sps.iScalingList4x4[0][0] = 16;
        sps.iScalingList8x8[0][0] = 16;
        let mut pps = SPps::default();
        pps.iPpsId = 1;
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });
        worker.ensure_dequant_tables(&sps, &pps, sps_ref, 0);
        assert!(worker.use_scaling_list);
        assert!(worker.dequant_coeff4x4_init);
        assert_eq!(
            worker.dequant_coeff_buffer4x4[0][51][0],
            16 * g_kuiDequantCoeff[51][0] as u32
        );
        assert_eq!(
            worker.dequant_coeff_buffer8x8[0][51 % 6][0],
            16 * g_kuiMatrixV[51 % 6][0][0] as u16
        );
    }

    #[test]
    fn test_dequant_4x4_scaling_list_max_entries_no_u16_truncation() {
        let mut worker = WorkerState::new_empty_boxed();
        let mut sps = SSps::default();
        sps.bSeqScalingMatrixPresentFlag = true;
        sps.iScalingList4x4 = [[255u8; 16]; 6];
        let pps = SPps::default();
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });

        worker.ensure_dequant_tables(&sps, &pps, sps_ref, 0);
        for list in 0..6 {
            for qp in 0..52 {
                for x in 0..16 {
                    let expected = 255u32 * (g_kuiDequantCoeff[qp][x & 0x07] as u32);
                    assert_eq!(
                        worker.dequant_coeff_buffer4x4[list][qp][x], expected,
                        "mismatch at list={list}, qp={qp}, x={x}"
                    );
                }
            }
        }
        assert!(worker.dequant_coeff_buffer4x4[0][51][0] > u16::MAX as u32);
    }

    #[test]
    fn test_dequant_tables_rebuild_when_same_pps_id_changes_scaling_lists() {
        let mut worker = WorkerState::new_empty_boxed();
        let sps = SSps::default();
        let mut pps = SPps::default();
        pps.iPpsId = 0;
        pps.bPicScalingMatrixPresentFlag = true;
        pps.iScalingList4x4 = [[20u8; 16]; 6];
        pps.iScalingList8x8 = [[25u8; 64]; 6];
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });

        worker.ensure_dequant_tables(&sps, &pps, sps_ref, 1);
        assert_eq!(
            worker.dequant_coeff_buffer4x4[0][26][0],
            20u32 * g_kuiDequantCoeff[26][0] as u32
        );
        assert_eq!(
            worker.dequant_coeff_buffer8x8[0][26 % 6][0],
            25u16 * g_kuiMatrixV[26 % 6][0][0] as u16
        );

        let mut replacement = pps;
        replacement.iScalingList4x4 = [[40u8; 16]; 6];
        replacement.iScalingList8x8 = [[50u8; 64]; 6];
        worker.ensure_dequant_tables(&sps, &replacement, sps_ref, 2);
        assert_eq!(
            worker.dequant_coeff_buffer4x4[0][26][0],
            40u32 * g_kuiDequantCoeff[26][0] as u32
        );
        assert_eq!(
            worker.dequant_coeff_buffer8x8[0][26 % 6][0],
            50u16 * g_kuiMatrixV[26 % 6][0][0] as u16
        );
    }

    #[test]
    fn test_dequant_tables_rebuild_on_pps_id_switch() {
        let mut worker = WorkerState::new_empty_boxed();
        let sps = SSps::default();
        let mut pps0 = SPps::default();
        pps0.iPpsId = 0;
        pps0.bPicScalingMatrixPresentFlag = true;
        pps0.iScalingList4x4 = [[16u8; 16]; 6];
        let mut pps1 = SPps::default();
        pps1.iPpsId = 1;
        pps1.bPicScalingMatrixPresentFlag = true;
        pps1.iScalingList4x4 = [[32u8; 16]; 6];
        let sps_ref = Some(SpsRef {
            id: 0,
            subset: false,
        });

        worker.ensure_dequant_tables(&sps, &pps0, sps_ref, 1);
        assert_eq!(
            worker.dequant_coeff_buffer4x4[0][26][0],
            16u32 * g_kuiDequantCoeff[26][0] as u32
        );

        worker.ensure_dequant_tables(&sps, &pps1, sps_ref, 1);
        assert_eq!(
            worker.dequant_coeff_buffer4x4[0][26][0],
            32u32 * g_kuiDequantCoeff[26][0] as u32
        );
    }

    /// A stream that has neighbours.
    ///
    /// `grid_48x32.264` is 3x2 macroblocks, so MB(1,1) has all four neighbours,
    /// MB(0,1) is missing only its left and MB(2,1) only its top-right: every
    /// availability combination the neighbour paths branch on. It is CABAC, High
    /// profile with `transform_8x8_mode_flag` set, carries I, P and B slices, and its
    /// source window pans, so the MVs are non-zero.
    ///
    /// The dimension assertion guards the coverage: an asset that came out 16x16 would
    /// still pass "a frame came out".
    fn load_test_asset(name: &str) -> Vec<u8> {
        let dir = std::env::var_os("OPENH264_TEST_DATA_DIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data"));
        let path = dir.join(name);
        std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()))
    }

    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn decode_slice_loop_runs_over_a_macroblock_grid_under_the_aliasing_checker() {
        let grid_48x32 = load_test_asset("grid_48x32.264");
        let (frames, dims, states) = drive_decoder_over(&grid_48x32);
        assert!(
            frames > 0,
            "no frame came out of grid_48x32.264 — the slice loop was never entered, \
             so this test is not measuring what it claims to (states = {states:#x})"
        );
        assert_eq!(
            dims,
            Some((48, 32)),
            "grid_48x32.264 must decode as a 3x2 macroblock grid; a stream without \
             neighbours covers nothing this test exists for"
        );
    }

    use crate::api::codec_api::test_driver::drive_decoder_over;

    /// The error-concealment probe.
    ///
    /// `narrow_16x16_idr_lost.264` is 827 bytes and one macroblock per frame, which
    /// keeps a full `Initialize` plus 30-frame decode tractable under an interpreter.
    /// Its second sequence has no IDR to open it, so the first P slice finds the
    /// reference lists empty and the concealment path runs. The assertion is that
    /// `dsDataErrorConcealed` comes back set, not what the samples are.
    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn error_concealment_runs_under_the_aliasing_checker() {
        let idr_lost = load_test_asset("narrow_16x16_idr_lost.264");
        let (frames, dims, states) = drive_decoder_over(&idr_lost);
        assert!(frames > 0, "no frame came out of narrow_16x16_idr_lost.264");
        assert_eq!(
            dims,
            Some((16, 16)),
            "this stream is one macroblock per frame"
        );
        assert_ne!(
            states & 0x20,
            0,
            "dsDataErrorConcealed never set: concealment did not run, so this test is \
             not measuring what it claims to (states = {states:#x})"
        );
    }

    #[test]
    #[cfg_attr(not(has_test_data), ignore = "test input files not found")]
    fn test_cavlc_ipcm_truncated_fails_closed() {
        // C++ test: DecoderParseSyntaxTest.TestIPcmCavlcTruncated
        // Truncate an all-IPCM CAVLC stream by 384 bytes so that the final I_PCM macroblock
        // is short of a full 384-byte payload. The decoder must fail closed rather than
        // crashing or reading out of bounds.
        let data = load_test_asset("QCIF_2P_I_allIPCM.264");
        assert!(data.len() > 384);
        let truncated = &data[..data.len() - 384];
        let (_frames, _dims, states) = drive_decoder_over(truncated);
        // Truncated I_PCM must not be reported as a clean decode.
        assert_ne!(states, 0, "truncated I_PCM must report error states");
    }

    #[test]
    fn test_should_parse_transform_size_8x8_flag_truth_table() {
        // Requires transform_8x8_mode_flag and cbp_luma > 0.
        assert!(!should_parse_transform_size_8x8_flag(
            false,
            0x0F,
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            true,
            true
        ));
        assert!(!should_parse_transform_size_8x8_flag(
            true,
            0,
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            true,
            true
        ));

        // Never parsed after CBP for Intra NxN, Intra 16x16, or I_PCM.
        for intra in [
            MB_TYPE_INTRA4x4,
            MB_TYPE_INTRA8x8,
            MB_TYPE_INTRA16x16,
            MB_TYPE_INTRA_PCM,
        ] {
            assert!(!should_parse_transform_size_8x8_flag(
                true, 0x0F, intra, true, true
            ));
        }

        // Standard inter partitions (16x16, 16x8, 8x16) with no sub-MB < 8x8.
        for inter in [
            MB_TYPE_16x16 | MB_TYPE_P0L0,
            MB_TYPE_16x8 | MB_TYPE_P0L0 | MB_TYPE_P1L1,
            MB_TYPE_8x16 | MB_TYPE_P0L1 | MB_TYPE_P1L0,
        ] {
            assert!(should_parse_transform_size_8x8_flag(
                true, 1, inter, true, false
            ));
        }

        // P_8x8 / B_8x8 depend on no_sub_mb_part_size_less_than_8x8, not direct_8x8_inference_flag
        // directly (for B_8x8, B_Direct_8x8 clears no_sub_mb_part_size_less_than_8x8 in the sub-MB loop).
        let b_8x8 = g_ksInterBMbTypeInfo[22].iType;
        assert!(!IS_DIRECT(b_8x8));
        assert!(should_parse_transform_size_8x8_flag(
            true, 1, b_8x8, true, false
        ));
        assert!(!should_parse_transform_size_8x8_flag(
            true, 1, b_8x8, false, true
        ));

        // B_Direct_16x16 (including after GetColocatedMb ORs shape/list bits into mb_type)
        // requires direct_8x8_inference_flag == true.
        for direct in [
            MB_TYPE_DIRECT,
            MB_TYPE_DIRECT | MB_TYPE_16x16 | MB_TYPE_L0 | MB_TYPE_L1,
            MB_TYPE_DIRECT | MB_TYPE_8x8 | MB_TYPE_L0 | MB_TYPE_L1,
        ] {
            assert!(!should_parse_transform_size_8x8_flag(
                true, 1, direct, true, false
            ));
            assert!(should_parse_transform_size_8x8_flag(
                true, 1, direct, true, true
            ));
        }
    }

    #[test]
    fn test_should_record_ref_pics_mixed_and_incremental_slices() {
        // Partial `idc == 1` slice under `instant_dec`: must record because a later
        // incremental slice for the same picture may have `idc == 0`.
        assert!(should_record_ref_pics(10, true, false, true, true, false));
        // Full-picture single `idc == 1` slice: safe to skip even under `instant_dec`.
        assert!(!should_record_ref_pics(10, true, true, true, true, false));
        // Complete AU with all `idc == 1`: safe to skip.
        assert!(!should_record_ref_pics(
            10, true, false, false, false, false
        ));
        // Complete AU with mixed `idc == 1` and `idc == 0`: must record even if `covers_whole_pic`.
        assert!(should_record_ref_pics(10, true, false, false, false, true));
        assert!(should_record_ref_pics(10, true, true, false, false, true));
        // Non-disabled slice always records when it decoded MBs; empty slice never records.
        assert!(should_record_ref_pics(10, false, true, false, true, true));
        assert!(!should_record_ref_pics(0, false, false, true, true, true));
    }

    #[test]
    fn cavlc_pslice_oversized_mb_skip_run_does_not_overflow() {
        use crate::api::codec_api::{
            CM_RESULT_SUCCESS, DECODING_STATE, Decoder, ERROR_CON_IDC, SBufferInfo, SDecodingParam,
            VIDEO_BITSTREAM_DEFAULT,
        };
        use crate::decoder::bit_stream::TestBitWriter;

        // Minimal 16x16 (1 MB) Baseline CAVLC SPS + PPS + 1-MB IDR I-slice.
        let mut sps = TestBitWriter::new();
        sps.write_bits(8, 66); // profile_idc = Baseline
        sps.write_bits(8, 0xC0); // constraint flags
        sps.write_bits(8, 10); // level_idc
        sps.write_ue(0); // sps_id
        sps.write_ue(0); // log2_max_frame_num_minus4 (=4)
        sps.write_ue(2); // pic_order_cnt_type = 2
        sps.write_ue(1); // max_num_ref_frames = 1
        sps.write_bit(0); // gaps_in_frame_num_value_allowed_flag
        sps.write_ue(0); // pic_width_in_mbs_minus1 = 0 (16px)
        sps.write_ue(0); // pic_height_in_map_units_minus1 = 0 (16px)
        sps.write_bits(4, 0b1100); // frame_mbs_only=1, direct_8x8=1, crop=0, vui=0
        let sps_nal = sps.into_annexb(0x67);

        let mut pps = TestBitWriter::new();
        pps.write_ue(0); // pps_id
        pps.write_ue(0); // sps_id
        pps.write_bits(2, 0); // entropy_coding_mode=0 (CAVLC), bottom_field_pic_order=0
        pps.write_ue(0); // num_slice_groups_minus1
        pps.write_ue(0); // num_ref_idx_l0_default_active_minus1
        pps.write_ue(0); // num_ref_idx_l1_default_active_minus1
        pps.write_bits(3, 0); // weighted_pred=0, weighted_bipred_idc=0
        pps.write_ue(0); // pic_init_qp_minus26 = 0
        pps.write_ue(0); // pic_init_qs_minus26 = 0
        pps.write_ue(0); // chroma_qp_index_offset = 0
        pps.write_bits(3, 0); // deblock_ctl=0, cip=0, red=0
        let pps_nal = pps.into_annexb(0x68);

        let mut idr = TestBitWriter::new();
        idr.write_ue(0); // first_mb_in_slice
        idr.write_ue(7); // slice_type = I
        idr.write_ue(0); // pps_id
        idr.write_bits(4, 0); // frame_num = 0
        idr.write_ue(0); // idr_pic_id
        idr.write_bits(2, 0); // no_output_of_prior_pics, long_term_ref
        idr.write_ue(0); // slice_qp_delta = 0
        idr.write_ue(3); // mb_type = I_16x16_2_0_0 (DC, cbp=0)
        idr.write_ue(0); // intra_chroma_pred_mode = DC
        idr.write_ue(0); // mb_qp_delta = 0
        idr.write_bit(1); // Intra16x16DC coeff_token(nC=0, tc=0) = 1
        let idr_nal = idr.into_annexb(0x65);

        let decode_with_skip_run = |skip_run: u32| -> DECODING_STATE {
            let mut p = TestBitWriter::new();
            p.write_ue(0); // first_mb_in_slice
            p.write_ue(0); // slice_type = P
            p.write_ue(0); // pps_id
            p.write_bits(4, 1); // frame_num = 1
            p.write_bits(3, 0); // override=0, rplr_l0=0, adaptive_marking=0
            p.write_ue(0); // slice_qp_delta = 0
            p.write_ue(skip_run); // mb_skip_run
            let p_nal = p.into_annexb(0x41);

            let mut dec = Decoder::new();
            dec.set_trace_level(0);
            let mut param = SDecodingParam::default();
            param.uiTargetDqLayer = u8::MAX;
            param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
            param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
            assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

            let mut info = SBufferInfo::default();
            let mut au0 = Vec::new();
            au0.extend_from_slice(&sps_nal);
            au0.extend_from_slice(&pps_nal);
            au0.extend_from_slice(&idr_nal);
            assert_eq!(
                dec.decode_no_delay(Some(&au0), &mut info),
                DECODING_STATE::dsErrorFree
            );
            assert_eq!(info.iBufferStatus, 1, "baseline IDR should decode a frame");

            let st = dec.decode_no_delay(Some(&p_nal), &mut info);
            dec.uninitialize();
            st
        };

        // Valid full-picture skip (`mb_skip_run == remaining_mbs == 1`) succeeds.
        assert_eq!(decode_with_skip_run(1), DECODING_STATE::dsErrorFree);

        // Oversized `mb_skip_run` (including 0x8000_0000 which casts to i32::MIN and
        // previously overflowed `iMbSkipRun -= 1`) must return an error, not panic.
        for bad_skip in [0x8000_0000, u32::MAX - 1, 2] {
            let st = decode_with_skip_run(bad_skip);
            assert_ne!(
                st,
                DECODING_STATE::dsErrorFree,
                "mb_skip_run={bad_skip:#x} exceeds remaining_mbs=1 and must fail"
            );
        }
    }
}
