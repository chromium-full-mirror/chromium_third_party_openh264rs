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

//! Context-based Adaptive Binary Arithmetic Coding (CABAC) Macroblock Syntax Writer.
//!
//! C++: `codec/encoder/core/src/svc_set_mb_syn_cabac.cpp`,
//! `codec/encoder/core/inc/svc_set_mb_syn.h`, `codec/encoder/core/inc/set_mb_syn_cabac.h`.

#![deny(unsafe_code)]
#![forbid(unsafe_code)]

pub use crate::encoder::encoder_context::SMVUnitXY;

// ============================================================================
// Constants & Configuration Limits
// ============================================================================

pub const LEFT_MB_POS: u8 = 0x01;
pub const TOP_MB_POS: u8 = 0x02;

use crate::common::wels_common_defs::{
    MB_TYPE_8x8, MB_TYPE_8x8_REF0, MB_TYPE_8x16, MB_TYPE_16x8, MB_TYPE_16x16, MB_TYPE_INTRA,
    MB_TYPE_INTRA4x4, MB_TYPE_INTRA16x16, MB_TYPE_SKIP,
};

pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;

#[inline(always)]
pub fn IS_INTRA(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTRA) != 0
}

#[inline(always)]
pub fn IS_INTRA4x4(mb_type: u32) -> bool {
    mb_type == MB_TYPE_INTRA4x4
}

#[inline(always)]
pub fn IS_SKIP(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_SKIP) != 0
}

#[inline(always)]
pub fn CLIP3_QP_0_51(qp: i32) -> usize {
    qp.clamp(0, 51) as usize
}

// ============================================================================
// Context Offset Tables
// ============================================================================

/// H.264 Table 9-11 base context indices for one residual block category (`ctxBlockCat`).
#[derive(Copy, Clone)]
struct ResidualCtxOffsets {
    cbf: usize,
    sig: usize,
    last: usize,
    level: usize,
}

impl ResidualCtxOffsets {
    const fn from_cat(cbf_off: usize, sig_off: usize, level_off: usize) -> Self {
        Self {
            cbf: 85 + cbf_off,
            sig: 105 + sig_off,
            last: 166 + sig_off,
            level: 227 + level_off,
        }
    }
}

const CTX_LUMA_DC: ResidualCtxOffsets = ResidualCtxOffsets::from_cat(0, 0, 0);
const CTX_LUMA_AC: ResidualCtxOffsets = ResidualCtxOffsets::from_cat(4, 15, 10);
const CTX_LUMA_4X4: ResidualCtxOffsets = ResidualCtxOffsets::from_cat(8, 29, 20);
const CTX_CHROMA_DC: ResidualCtxOffsets = ResidualCtxOffsets::from_cat(12, 44, 30);
const CTX_CHROMA_AC: ResidualCtxOffsets = ResidualCtxOffsets::from_cat(16, 47, 39);

const _: () = assert!(CTX_CHROMA_AC.level + 10 == ENC_CONTEXT_COUNT);

const NEXT_C1: [usize; 5] = [0, 2, 3, 4, 4];

pub use crate::common::common_tables::{
    g_kiMapModeI16x16, g_kiMapModeIntraChroma, g_kuiCache48CountScan4Idx, g_kuiChromaQpTable,
    g_kuiMbCountScan4Idx,
};

pub use crate::encoder::encoder_context::EWelsSliceType;
pub use crate::encoder::md::SMB;
pub use crate::encoder::md::SMbCache;
pub use crate::encoder::set_mb_syn_cabac::SCabacCtx;
use crate::encoder::set_mb_syn_cabac::{CabacEngine, CabacOut, ENC_CONTEXT_COUNT, SStateCtx};
pub use crate::encoder::svc_encode_slice::SSlice;
use crate::encoder::svc_encode_slice::{current_layer_expect, layer_pps_ref, slice_bs_writer};

// ============================================================================
// Low-Level CABAC Bitstream & Arithmetic Routines
// ============================================================================
pub use crate::encoder::set_mb_syn_cabac::{
    WelsCabacEncodeBypassOne, WelsCabacEncodeDecision, WelsCabacEncodeInit,
    WelsCabacEncodeTerminate, WelsCabacEncodeUeBypass,
};

// `BsAlign` — svc_enc_golomb.h:112.
use crate::encoder::encoder_context::sWelsEncCtx;
use crate::encoder::set_mb_syn_cabac::WelsCabacContextInit;
use crate::encoder::svc_set_mb_syn_cavlc::{
    ENC_RETURN_SUCCESS, ENC_RETURN_VLCOVERFLOWFOUND, MAX_MACROBLOCK_SIZE_IN_BYTE_x2,
};
pub use crate::encoder::vlc_encoder::BsAlign;
use crate::safe::mb_grid::{MbSplit, MbWindow};

/// Snapshot of the previously coded raster-order macroblock's fields needed by
/// `WelsCabacMbDeltaQp`, captured once before `MbWindow::split_cur()` because at a row
/// start the previous coded MB is the preceding row's last MB (where `MbSplit::left()` panics).
#[derive(Copy, Clone)]
pub struct PrevMbDqp {
    luma_qp: u8,
    ctx_inc: i32,
}

// ============================================================================
// Macroblock Header & Mode Serialization
// ============================================================================

pub fn WelsCabacMbType(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    mbs: &MbSplit<'_, SMB>,
    pMbCache: &mut SMbCache,
    eSliceType: EWelsSliceType,
) {
    {
        if eSliceType == EWelsSliceType::I_SLICE {
            let uiNeighborAvail = mbs.cur().uiNeighborAvail;
            let mut iCtx = 3;

            if (uiNeighborAvail & LEFT_MB_POS) != 0 && !IS_INTRA4x4(mbs.left().uiMbType) {
                iCtx += 1;
            }
            if (uiNeighborAvail & TOP_MB_POS) != 0 && !IS_INTRA4x4(mbs.top().uiMbType) {
                iCtx += 1;
            }

            if mbs.cur().uiMbType == MB_TYPE_INTRA4x4 {
                WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, 0);
            } else {
                let iCbpChroma = (mbs.cur().uiCbp >> 4) as i32;
                let iCbpLuma = (mbs.cur().uiCbp & 15) as i32;
                let iPredMode = g_kiMapModeI16x16[pMbCache.uiLumaI16x16Mode as usize] as i32;

                WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, 1);
                WelsCabacEncodeTerminate(buf, pCabacCtx, 0);

                if iCbpLuma != 0 {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 6, 1);
                } else {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 6, 0);
                }

                if iCbpChroma == 0 {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 7, 0);
                } else {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 7, 1);
                    WelsCabacEncodeDecision(buf, pCabacCtx, 8, (iCbpChroma >> 1) as u32);
                }

                WelsCabacEncodeDecision(buf, pCabacCtx, 9, (iPredMode >> 1) as u32);
                WelsCabacEncodeDecision(buf, pCabacCtx, 10, (iPredMode & 1) as u32);
            }
        } else if eSliceType == EWelsSliceType::P_SLICE {
            let uiMbType = mbs.cur().uiMbType;
            if uiMbType == MB_TYPE_16x16 {
                WelsCabacEncodeDecision(buf, pCabacCtx, 14, 0);
                WelsCabacEncodeDecision(buf, pCabacCtx, 15, 0);
                WelsCabacEncodeDecision(buf, pCabacCtx, 16, 0);
            } else if (uiMbType == MB_TYPE_16x8) || (uiMbType == MB_TYPE_8x16) {
                WelsCabacEncodeDecision(buf, pCabacCtx, 14, 0);
                WelsCabacEncodeDecision(buf, pCabacCtx, 15, 1);
                WelsCabacEncodeDecision(
                    buf,
                    pCabacCtx,
                    17,
                    if uiMbType == MB_TYPE_16x8 { 1 } else { 0 },
                );
            } else if (uiMbType == MB_TYPE_8x8) || (uiMbType == MB_TYPE_8x8_REF0) {
                WelsCabacEncodeDecision(buf, pCabacCtx, 14, 0);
                WelsCabacEncodeDecision(buf, pCabacCtx, 15, 0);
                WelsCabacEncodeDecision(buf, pCabacCtx, 16, 1);
            } else if mbs.cur().uiMbType == MB_TYPE_INTRA4x4 {
                WelsCabacEncodeDecision(buf, pCabacCtx, 14, 1);
                WelsCabacEncodeDecision(buf, pCabacCtx, 17, 0);
            } else {
                let iCbpChroma = (mbs.cur().uiCbp >> 4) as i32;
                let iCbpLuma = (mbs.cur().uiCbp & 15) as i32;
                let iPredMode = g_kiMapModeI16x16[pMbCache.uiLumaI16x16Mode as usize] as i32;

                // prefix
                WelsCabacEncodeDecision(buf, pCabacCtx, 14, 1);

                // suffix
                WelsCabacEncodeDecision(buf, pCabacCtx, 17, 1);
                WelsCabacEncodeTerminate(buf, pCabacCtx, 0);
                if iCbpLuma != 0 {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 18, 1);
                } else {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 18, 0);
                }

                if iCbpChroma == 0 {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 19, 0);
                } else {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 19, 1);
                    WelsCabacEncodeDecision(buf, pCabacCtx, 19, (iCbpChroma >> 1) as u32);
                }

                WelsCabacEncodeDecision(buf, pCabacCtx, 20, (iPredMode >> 1) as u32);
                WelsCabacEncodeDecision(buf, pCabacCtx, 20, (iPredMode & 1) as u32);
            }
        }
    }
}

pub fn WelsCabacMbIntra4x4PredMode(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    pMbCache: &mut SMbCache,
) {
    for iMode in 0..16 {
        let bPredFlag = pMbCache.bPrevIntra4x4PredModeFlag[iMode];
        let iRemMode = pMbCache.iRemIntra4x4PredModeFlag[iMode] as i32;

        if bPredFlag {
            WelsCabacEncodeDecision(buf, pCabacCtx, 68, 1);
        } else {
            WelsCabacEncodeDecision(buf, pCabacCtx, 68, 0);
            WelsCabacEncodeDecision(buf, pCabacCtx, 69, (iRemMode & 0x01) as u32);
            WelsCabacEncodeDecision(buf, pCabacCtx, 69, ((iRemMode >> 1) & 0x01) as u32);
            WelsCabacEncodeDecision(buf, pCabacCtx, 69, (iRemMode >> 2) as u32);
        }
    }
}

pub fn WelsCabacMbIntraChromaPredMode(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    mbs: &MbSplit<'_, SMB>,
    pMbCache: &mut SMbCache,
) {
    {
        let uiNeighborAvail = mbs.cur().uiNeighborAvail;

        let iPredMode = g_kiMapModeIntraChroma[pMbCache.uiChmaI8x8Mode as usize] as i32;
        let mut iCtx = 64;
        if (uiNeighborAvail & LEFT_MB_POS) != 0
            && g_kiMapModeIntraChroma[mbs.left().uiChromPredMode as usize] != 0
        {
            iCtx += 1;
        }
        if (uiNeighborAvail & TOP_MB_POS) != 0
            && g_kiMapModeIntraChroma[mbs.top().uiChromPredMode as usize] != 0
        {
            iCtx += 1;
        }

        if iPredMode == 0 {
            WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, 0);
        } else if iPredMode == 1 {
            WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, 1);
            WelsCabacEncodeDecision(buf, pCabacCtx, 67, 0);
        } else if iPredMode == 2 {
            WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, 1);
            WelsCabacEncodeDecision(buf, pCabacCtx, 67, 1);
            WelsCabacEncodeDecision(buf, pCabacCtx, 67, 0);
        } else {
            WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, 1);
            WelsCabacEncodeDecision(buf, pCabacCtx, 67, 1);
            WelsCabacEncodeDecision(buf, pCabacCtx, 67, 1);
        }
    }
}

pub fn WelsCabacMbCbp(buf: &mut [u8], mbs: &MbSplit<'_, SMB>, pCabacCtx: &mut SCabacCtx) {
    {
        let cbp = mbs.cur().uiCbp as i32;
        let iCbpBlockLuma: [u32; 4] = [
            (cbp & 1) as u32,
            ((cbp >> 1) & 1) as u32,
            ((cbp >> 2) & 1) as u32,
            ((cbp >> 3) & 1) as u32,
        ];
        let iCbpChroma = cbp >> 4;
        let mut iCbpBlockLeft: [i32; 4] = [0, 0, 0, 0];
        let mut iCbpBlockTop: [i32; 4] = [0, 0, 0, 0];
        let mut iCbpLeftChroma = 0;
        let mut iCbpTopChroma = 0;
        let mut iCtx = 0;
        let uiNeighborAvail = mbs.cur().uiNeighborAvail;

        if (uiNeighborAvail & LEFT_MB_POS) != 0 {
            let iCbp = mbs.left().uiCbp as i32;
            iCbpBlockLeft[0] = if (iCbp & 1) != 0 { 0 } else { 1 };
            iCbpBlockLeft[1] = if ((iCbp >> 1) & 1) != 0 { 0 } else { 1 };
            iCbpBlockLeft[2] = if ((iCbp >> 2) & 1) != 0 { 0 } else { 1 };
            iCbpBlockLeft[3] = if ((iCbp >> 3) & 1) != 0 { 0 } else { 1 };
            iCbpLeftChroma = iCbp >> 4;
            if iCbpLeftChroma != 0 {
                iCtx += 1;
            }
        }

        if (uiNeighborAvail & TOP_MB_POS) != 0 {
            let iCbp = mbs.top().uiCbp as i32;
            iCbpBlockTop[0] = if (iCbp & 1) != 0 { 0 } else { 1 };
            iCbpBlockTop[1] = if ((iCbp >> 1) & 1) != 0 { 0 } else { 1 };
            iCbpBlockTop[2] = if ((iCbp >> 2) & 1) != 0 { 0 } else { 1 };
            iCbpBlockTop[3] = if ((iCbp >> 3) & 1) != 0 { 0 } else { 1 };
            iCbpTopChroma = iCbp >> 4;
            if iCbpTopChroma != 0 {
                iCtx += 2;
            }
        }

        let not_cbp0 = if iCbpBlockLuma[0] == 0 { 1 } else { 0 };
        let not_cbp1 = if iCbpBlockLuma[1] == 0 { 1 } else { 0 };
        let not_cbp2 = if iCbpBlockLuma[2] == 0 { 1 } else { 0 };

        WelsCabacEncodeDecision(
            buf,
            pCabacCtx,
            73 + iCbpBlockLeft[1] + iCbpBlockTop[2] * 2,
            iCbpBlockLuma[0],
        );
        WelsCabacEncodeDecision(
            buf,
            pCabacCtx,
            73 + not_cbp0 + iCbpBlockTop[3] * 2,
            iCbpBlockLuma[1],
        );
        WelsCabacEncodeDecision(
            buf,
            pCabacCtx,
            73 + iCbpBlockLeft[3] + not_cbp0 * 2,
            iCbpBlockLuma[2],
        );
        WelsCabacEncodeDecision(
            buf,
            pCabacCtx,
            73 + not_cbp2 + not_cbp1 * 2,
            iCbpBlockLuma[3],
        );

        // Chroma CBP
        if iCbpChroma != 0 {
            WelsCabacEncodeDecision(buf, pCabacCtx, 77 + iCtx, 1);
            WelsCabacEncodeDecision(
                buf,
                pCabacCtx,
                81 + (iCbpLeftChroma >> 1) + ((iCbpTopChroma >> 1) * 2),
                if iCbpChroma > 1 { 1 } else { 0 },
            );
        } else {
            WelsCabacEncodeDecision(buf, pCabacCtx, 77 + iCtx, 0);
        }
    }
}

pub fn WelsCabacMbDeltaQp(
    buf: &mut [u8],
    mbs: &mut MbSplit<'_, SMB>,
    pCabacCtx: &mut SCabacCtx,
    prev: Option<PrevMbDqp>,
) {
    {
        let iCtx = if let Some(p) = prev {
            mbs.cur_mut().iLumaDQp = (mbs.cur().uiLumaQp as i32) - (p.luma_qp as i32);
            p.ctx_inc
        } else {
            0
        };

        if mbs.cur().iLumaDQp != 0 {
            let mut iValue = if mbs.cur().iLumaDQp < 0 {
                -2 * mbs.cur().iLumaDQp
            } else {
                2 * mbs.cur().iLumaDQp - 1
            };

            WelsCabacEncodeDecision(buf, pCabacCtx, 60 + iCtx, 1);
            if iValue == 1 {
                WelsCabacEncodeDecision(buf, pCabacCtx, 60 + 2, 0);
            } else {
                WelsCabacEncodeDecision(buf, pCabacCtx, 60 + 2, 1);
                iValue -= 1;
                while {
                    iValue -= 1;
                    iValue > 0
                } {
                    WelsCabacEncodeDecision(buf, pCabacCtx, 60 + 3, 1);
                }
                WelsCabacEncodeDecision(buf, pCabacCtx, 60 + 3, 0);
            }
        } else {
            WelsCabacEncodeDecision(buf, pCabacCtx, 60 + iCtx, 0);
        }
    }
}

pub fn WelsMbSkipCabac(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    mbs: &mut MbSplit<'_, SMB>,
    eSliceType: EWelsSliceType,
    bSkipFlag: i16,
) {
    {
        let mut iCtx = if eSliceType == EWelsSliceType::P_SLICE {
            11
        } else {
            24
        };
        let uiNeighborAvail = mbs.cur().uiNeighborAvail;

        if (uiNeighborAvail & LEFT_MB_POS) != 0 {
            if !IS_SKIP(mbs.left().uiMbType) {
                iCtx += 1;
            }
        }
        if (uiNeighborAvail & TOP_MB_POS) != 0 {
            if !IS_SKIP(mbs.top().uiMbType) {
                iCtx += 1;
            }
        }

        WelsCabacEncodeDecision(buf, pCabacCtx, iCtx, bSkipFlag as u32);

        if bSkipFlag != 0 {
            let cur = mbs.cur_mut();
            for i in 0..16 {
                cur.sMvd[i].iMvX = 0;
                cur.sMvd[i].iMvY = 0;
            }
            cur.uiCbp = 0;
            cur.iCbpDc = 0;
        }
    }
}

pub fn WelsCabacMbRef(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    pMbCache: &mut SMbCache,
    iIdx: i16,
) {
    let pMvComp = &pMbCache.sMvComponents;
    let iRefIdxA = pMvComp.iRefIndexCache[(iIdx + 6) as usize] as i16;
    let iRefIdxB = pMvComp.iRefIndexCache[(iIdx + 1) as usize] as i16;
    let mut iRefIdx = pMvComp.iRefIndexCache[(iIdx + 7) as usize] as i16;
    let mut iCtx: i16 = 0;

    if (iRefIdxA > 0) && (!pMbCache.bMbTypeSkip[3]) {
        iCtx += 1;
    }
    if (iRefIdxB > 0) && (!pMbCache.bMbTypeSkip[1]) {
        iCtx += 2;
    }

    while iRefIdx > 0 {
        WelsCabacEncodeDecision(buf, pCabacCtx, (54 + iCtx) as i32, 1);
        iCtx = (iCtx >> 2) + 4;
        iRefIdx -= 1;
    }
    WelsCabacEncodeDecision(buf, pCabacCtx, (54 + iCtx) as i32, 0);
}

#[inline]
pub fn WelsCabacMbMvdLx(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    sMvd: i32,
    iCtx: i32,
    iPredMvd: i32,
) {
    {
        let iAbsMvd = sMvd.abs();
        let mut iCtxInc = 0;
        let iPrefix = core::cmp::min(iAbsMvd, 9);

        if iPredMvd > 32 {
            iCtxInc += 2;
        } else if iPredMvd > 2 {
            iCtxInc += 1;
        }

        if iPrefix != 0 {
            if iPrefix < 9 {
                WelsCabacEncodeDecision(buf, pCabacCtx, iCtx + iCtxInc, 1);
                iCtxInc = 3;
                for i in 0..(iPrefix - 1) {
                    WelsCabacEncodeDecision(buf, pCabacCtx, iCtx + iCtxInc, 1);
                    if i < 3 {
                        iCtxInc += 1;
                    }
                }
                WelsCabacEncodeDecision(buf, pCabacCtx, iCtx + iCtxInc, 0);
                WelsCabacEncodeBypassOne(buf, pCabacCtx, if sMvd < 0 { 1 } else { 0 });
            } else {
                WelsCabacEncodeDecision(buf, pCabacCtx, iCtx + iCtxInc, 1);
                iCtxInc = 3;
                for i in 0..(9 - 1) {
                    WelsCabacEncodeDecision(buf, pCabacCtx, iCtx + iCtxInc, 1);
                    if i < 3 {
                        iCtxInc += 1;
                    }
                }
                WelsCabacEncodeUeBypass(buf, pCabacCtx, 3, (iAbsMvd - 9) as u32);
                WelsCabacEncodeBypassOne(buf, pCabacCtx, if sMvd < 0 { 1 } else { 0 });
            }
        } else {
            WelsCabacEncodeDecision(buf, pCabacCtx, iCtx + iCtxInc, 0);
        }
    }
}

pub fn WelsCabacMbMvd(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    mbs: &MbSplit<'_, SMB>,
    sCurMv: SMVUnitXY,
    sPredMv: SMVUnitXY,
    i4x4ScanIdx: i16,
) -> SMVUnitXY {
    {
        let uiNeighborAvail = mbs.cur().uiNeighborAvail;
        let mut sMvd = SMVUnitXY::default();
        let mut sMvdLeft = SMVUnitXY::default();
        let mut sMvdTop = SMVUnitXY::default();

        sMvd.sDeltaMv(sCurMv, sPredMv);

        if (i4x4ScanIdx < 4) && ((uiNeighborAvail & TOP_MB_POS) != 0) {
            sMvdTop.sAssignMv(mbs.top().sMvd[(i4x4ScanIdx + 12) as usize]);
        } else if i4x4ScanIdx >= 4 {
            sMvdTop.sAssignMv(mbs.cur().sMvd[(i4x4ScanIdx - 4) as usize]);
        }

        if ((i4x4ScanIdx & 0x03) == 0) && ((uiNeighborAvail & LEFT_MB_POS) != 0) {
            sMvdLeft.sAssignMv(mbs.left().sMvd[(i4x4ScanIdx + 3) as usize]);
        } else if (i4x4ScanIdx & 0x03) != 0 {
            sMvdLeft.sAssignMv(mbs.cur().sMvd[(i4x4ScanIdx - 1) as usize]);
        }

        let iAbsMvd0 = (sMvdLeft.iMvX.abs() as i32) + (sMvdTop.iMvX.abs() as i32);
        let iAbsMvd1 = (sMvdLeft.iMvY.abs() as i32) + (sMvdTop.iMvY.abs() as i32);

        WelsCabacMbMvdLx(buf, pCabacCtx, sMvd.iMvX as i32, 40, iAbsMvd0);
        WelsCabacMbMvdLx(buf, pCabacCtx, sMvd.iMvY as i32, 47, iAbsMvd1);

        sMvd
    }
}

pub fn WelsCabacSubMbType(buf: &mut [u8], pCabacCtx: &mut SCabacCtx, pCurMb: &SMB) {
    {
        for i8x8Idx in 0..4 {
            let uiSubMbType = pCurMb.uiSubMbType[i8x8Idx] as u32;
            if SUB_MB_TYPE_8x8 == uiSubMbType {
                WelsCabacEncodeDecision(buf, pCabacCtx, 21, 1);
                continue;
            }
            // No writer of `uiSubMbType` in this encoder sets anything but
            // `SUB_MB_TYPE_8x8`.
            debug_assert_eq!(
                uiSubMbType, SUB_MB_TYPE_8x8,
                "sub_mb_type {:#x} — the sub-8x8 search is #if 0 upstream and unwritten here",
                uiSubMbType
            );
        }
    }
}

pub fn WelsCabacSubMbMvd(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    mbs: &mut MbSplit<'_, SMB>,
    pMbCache: &mut SMbCache,
) {
    {
        for i8x8Idx in 0..4 {
            let uiSubMbType = mbs.cur().uiSubMbType[i8x8Idx] as u32;
            if SUB_MB_TYPE_8x8 == uiSubMbType {
                let i4x4ScanIdx = g_kuiMbCountScan4Idx[i8x8Idx << 2] as i16;
                let cur_mv = mbs.cur().sMv[i4x4ScanIdx as usize];
                let pred_mv = pMbCache.sMbMvp[i4x4ScanIdx as usize];
                let sMvd = WelsCabacMbMvd(buf, pCabacCtx, mbs, cur_mv, pred_mv, i4x4ScanIdx);

                let idx = i4x4ScanIdx as usize;
                let cur = mbs.cur_mut();
                cur.sMvd[idx].sAssignMv(sMvd);
                cur.sMvd[1 + idx].sAssignMv(sMvd);
                cur.sMvd[4 + idx].sAssignMv(sMvd);
                cur.sMvd[5 + idx].sAssignMv(sMvd);
            } else {
                // See `WelsCabacSubMbType` above for the reachability argument.
                debug_assert_eq!(
                    uiSubMbType, SUB_MB_TYPE_8x8,
                    "sub_mb_type {:#x} — the sub-8x8 search is #if 0 upstream and unwritten here",
                    uiSubMbType
                );
            }
        }
    }
}

#[inline(always)]
fn nonzero_mask<const N: usize, const END_IDX: usize>(block: &[i16; N]) -> u32 {
    let mut mask = 0u32;
    for i in 0..=END_IDX {
        mask |= u32::from(block[i] != 0) << i;
    }
    mask
}

#[inline(always)]
fn cbf_inc_ac(nzc: &[i8; 48], idx: usize, b_intra: bool) -> usize {
    let nz_a = nzc[idx - 1];
    let nz_b = nzc[idx - 8];
    let a = usize::from(nz_a > 0 || (b_intra && nz_a == -1));
    let b = usize::from(nz_b > 0 || (b_intra && nz_b == -1));
    a + (b << 1)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_nonzero_block<
    const N: usize,
    const END_IDX: usize,
    const MAX_C2: usize,
    const LEVEL_LEN: usize,
>(
    buf: &mut [u8],
    out: &mut CabacOut,
    eng: &mut CabacEngine,
    cbf_ctx: &mut SStateCtx,
    sig_ctx: &mut [SStateCtx; END_IDX],
    last_ctx: &mut [SStateCtx; END_IDX],
    level_ctx: &mut [SStateCtx; LEVEL_LEN],
    block: &[i16; N],
    nz_mask: u32,
) {
    debug_assert_ne!(nz_mask, 0);
    const {
        assert!(N.is_power_of_two());
        assert!(END_IDX < N);
        assert!(MAX_C2 >= 1 && 5 + MAX_C2 <= LEVEL_LEN);
    }
    eng.encode_decision(buf, out, cbf_ctx, 1);

    let last = ((31 - nz_mask.leading_zeros()) as usize).min(END_IDX);
    for i in 0..last {
        let sig = (nz_mask >> i) & 1;
        eng.encode_decision(buf, out, &mut sig_ctx[i], sig);
        if sig != 0 {
            eng.encode_decision(buf, out, &mut last_ctx[i], 0);
        }
    }
    if last < END_IDX {
        eng.encode_decision(buf, out, &mut sig_ctx[last], 1);
        eng.encode_decision(buf, out, &mut last_ctx[last], 1);
    }

    let mut c1 = 1usize;
    let mut c2 = 0usize;
    let mut mask = nz_mask;
    while mask != 0 {
        let idx = (31 - mask.leading_zeros()) as usize;
        mask ^= 1u32 << idx;
        let lvl = block[idx & (N - 1)];
        let abs_lvl = lvl.unsigned_abs() as u32;
        if abs_lvl == 1 {
            eng.encode_decision(buf, out, &mut level_ctx[c1.min(4)], 0);
            c1 = NEXT_C1[c1.min(4)];
        } else {
            eng.encode_decision(buf, out, &mut level_ctx[c1.min(4)], 1);
            c1 = 0;
            let ctx_gt2 = &mut level_ctx[5 + c2.min(MAX_C2 - 1)];
            if c2 + 1 < MAX_C2 {
                c2 += 1;
            }
            let mut sm = *ctx_gt2;
            let ones = (abs_lvl - 2).min(13);
            for _ in 0..ones {
                eng.encode_decision(buf, out, &mut sm, 1);
            }
            if abs_lvl < 15 {
                eng.encode_decision(buf, out, &mut sm, 0);
                *ctx_gt2 = sm;
            } else {
                *ctx_gt2 = sm;
                eng.encode_ue_bypass(buf, out, 0, abs_lvl - 15);
            }
        }
        eng.encode_bypass_one(buf, out, u32::from(lvl < 0));
    }
}

#[inline(always)]
fn split_residual_ctx<const END_IDX: usize, const LEVEL_LEN: usize>(
    ctx: &mut [SStateCtx; ENC_CONTEXT_COUNT],
    off: ResidualCtxOffsets,
) -> (
    &mut [SStateCtx; 4],
    &mut [SStateCtx; END_IDX],
    &mut [SStateCtx; END_IDX],
    &mut [SStateCtx; LEVEL_LEN],
) {
    let (_, rest) = ctx.split_at_mut(off.cbf);
    let (cbf_part, rest) = rest.split_at_mut(off.sig - off.cbf);
    let (sig_part, rest) = rest.split_at_mut(off.last - off.sig);
    let (last_part, level_part) = rest.split_at_mut(off.level - off.last);
    (
        cbf_part.first_chunk_mut().unwrap(),
        sig_part.first_chunk_mut().unwrap(),
        last_part.first_chunk_mut().unwrap(),
        level_part.first_chunk_mut().unwrap(),
    )
}

/// Out-of-line group writer for 16-entry `LUMA_4x4` blocks (all coded 8x8 quadrants).
/// Keeps `CabacEngine` in registers across the entire macroblock's luma residual while
/// keeping `write_coded_mb_syn_cabac` compact.
#[inline(never)]
fn write_luma_4x4_cabac(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    nzc: &[i8; 48],
    blocks: &[[i16; 16]; 16],
    cbp_luma: i32,
    b_intra: bool,
) {
    let mut eng = pCabacCtx.begin_local();
    let SCabacCtx {
        ref mut out,
        m_sStateCtx: ref mut ctx,
        ..
    } = *pCabacCtx;
    let (cbf_ctx, sig_ctx, last_ctx, level_ctx) = split_residual_ctx::<15, 10>(ctx, CTX_LUMA_4X4);
    for q in 0..4 {
        if (cbp_luma & (1 << q)) == 0 {
            continue;
        }
        let base = q * 4;
        for b in 0..4 {
            let i = base + b;
            let idx = g_kuiCache48CountScan4Idx[i] as usize;
            let cbf_inc = cbf_inc_ac(nzc, idx, b_intra);
            if nzc[idx] == 0 {
                eng.encode_decision(buf, out, &mut cbf_ctx[cbf_inc], 0);
                continue;
            }
            let block = &blocks[i];
            let nz_mask = nonzero_mask::<16, 15>(block);
            if nz_mask == 0 {
                eng.encode_decision(buf, out, &mut cbf_ctx[cbf_inc], 0);
                continue;
            }
            write_nonzero_block::<16, 15, 5, 10>(
                buf,
                out,
                &mut eng,
                &mut cbf_ctx[cbf_inc],
                sig_ctx,
                last_ctx,
                level_ctx,
                block,
                nz_mask,
            );
        }
    }
    pCabacCtx.end_local(eng);
}

/// Out-of-line group writer for 15-entry AC blocks (`LUMA_AC` and `CHROMA_AC`).
#[inline(never)]
fn write_ac14_blocks_cabac(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    nzc: &[i8; 48],
    blocks: &[[i16; 16]],
    scan_indices: &[u8],
    b_intra: bool,
    off: ResidualCtxOffsets,
) {
    debug_assert_eq!(blocks.len(), scan_indices.len());
    let mut eng = pCabacCtx.begin_local();
    let SCabacCtx {
        ref mut out,
        m_sStateCtx: ref mut ctx,
        ..
    } = *pCabacCtx;
    let (cbf_ctx, sig_ctx, last_ctx, level_ctx) = split_residual_ctx::<14, 10>(ctx, off);
    for (block, &idx) in blocks.iter().zip(scan_indices.iter()) {
        let idx = idx as usize;
        let cbf_inc = cbf_inc_ac(nzc, idx, b_intra);
        if nzc[idx] == 0 {
            eng.encode_decision(buf, out, &mut cbf_ctx[cbf_inc], 0);
            continue;
        }
        let nz_mask = nonzero_mask::<16, 14>(block);
        if nz_mask == 0 {
            eng.encode_decision(buf, out, &mut cbf_ctx[cbf_inc], 0);
            continue;
        }
        write_nonzero_block::<16, 14, 5, 10>(
            buf,
            out,
            &mut eng,
            &mut cbf_ctx[cbf_inc],
            sig_ctx,
            last_ctx,
            level_ctx,
            block,
            nz_mask,
        );
    }
    pCabacCtx.end_local(eng);
}

#[inline(never)]
fn write_luma_dc_cabac(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    cbf_inc: usize,
    block: &[i16; 16],
) -> bool {
    let mut eng = pCabacCtx.begin_local();
    let SCabacCtx {
        ref mut out,
        m_sStateCtx: ref mut ctx,
        ..
    } = *pCabacCtx;
    let (cbf_ctx, sig_ctx, last_ctx, level_ctx) = split_residual_ctx::<15, 10>(ctx, CTX_LUMA_DC);
    let nz_mask = nonzero_mask::<16, 15>(block);
    let non_zero = nz_mask != 0;
    if non_zero {
        write_nonzero_block::<16, 15, 5, 10>(
            buf,
            out,
            &mut eng,
            &mut cbf_ctx[cbf_inc & 3],
            sig_ctx,
            last_ctx,
            level_ctx,
            block,
            nz_mask,
        );
    } else {
        eng.encode_decision(buf, out, &mut cbf_ctx[cbf_inc & 3], 0);
    }
    pCabacCtx.end_local(eng);
    non_zero
}

#[inline(never)]
fn write_chroma_dc_cabac(
    buf: &mut [u8],
    pCabacCtx: &mut SCabacCtx,
    left_cbp_dc: i32,
    top_cbp_dc: i32,
    blocks: &[[i16; 4]; 2],
) -> i32 {
    let mut eng = pCabacCtx.begin_local();
    let SCabacCtx {
        ref mut out,
        m_sStateCtx: ref mut ctx,
        ..
    } = *pCabacCtx;
    let (cbf_ctx, sig_ctx, last_ctx, level_ctx) = split_residual_ctx::<3, 9>(ctx, CTX_CHROMA_DC);
    let mut cbp_dc = 0i32;
    for plane in 0..2 {
        let bit = 1 << (plane + 1);
        let cbf_inc =
            usize::from((left_cbp_dc & bit) != 0) + (usize::from((top_cbp_dc & bit) != 0) << 1);
        let nz_mask = nonzero_mask::<4, 3>(&blocks[plane]);
        if nz_mask != 0 {
            cbp_dc |= bit;
            write_nonzero_block::<4, 3, 4, 9>(
                buf,
                out,
                &mut eng,
                &mut cbf_ctx[cbf_inc],
                sig_ctx,
                last_ctx,
                level_ctx,
                &blocks[plane],
                nz_mask,
            );
        } else {
            eng.encode_decision(buf, out, &mut cbf_ctx[cbf_inc], 0);
        }
    }
    pCabacCtx.end_local(eng);
    cbp_dc
}

pub fn WelsWriteMbResidualCabac(
    buf: &mut [u8],
    pSlice: &mut SSlice,
    mbs: &mut MbSplit<'_, SMB>,
    prev_dqp: Option<PrevMbDqp>,
    uiChromaQpIndexOffset: u32,
) -> i32 {
    {
        let uiMbType = mbs.cur().uiMbType;
        let pMbCache = &pSlice.sMbCacheInfo;
        let pCabacCtx = &mut pSlice.sCabacCtx;
        let kpNonZeroCoeffCount = &pMbCache.iNonZeroCoeffCount;

        {
            let cur = mbs.cur_mut();
            cur.iCbpDc = 0;
            cur.iLumaDQp = 0;
        }

        if (mbs.cur().uiCbp > 0) || (uiMbType == MB_TYPE_INTRA16x16) {
            let iCbpChroma = (mbs.cur().uiCbp >> 4) as i32;
            let iCbpLuma = (mbs.cur().uiCbp & 15) as i32;
            let b_intra = IS_INTRA(uiMbType);
            let avail = mbs.cur().uiNeighborAvail;

            mbs.cur_mut().iLumaDQp = (mbs.cur().uiLumaQp as i32) - (pSlice.uiLastMbQp as i32);
            WelsCabacMbDeltaQp(buf, mbs, &mut *pCabacCtx, prev_dqp);
            pSlice.uiLastMbQp = mbs.cur().uiLumaQp;

            let pDct = &pMbCache.sDct;
            let (left_cbp_dc, top_cbp_dc) = if uiMbType == MB_TYPE_INTRA16x16 || iCbpChroma != 0 {
                let l = if (avail & LEFT_MB_POS) != 0 {
                    mbs.left().iCbpDc
                } else if b_intra {
                    7
                } else {
                    0
                };
                let t = if (avail & TOP_MB_POS) != 0 {
                    mbs.top().iCbpDc
                } else if b_intra {
                    7
                } else {
                    0
                };
                (l, t)
            } else {
                (0, 0)
            };
            let mut cbp_dc = 0i32;

            if uiMbType == MB_TYPE_INTRA16x16 {
                let dc_inc =
                    usize::from((left_cbp_dc & 1) != 0) + (usize::from((top_cbp_dc & 1) != 0) << 1);
                if write_luma_dc_cabac(buf, pCabacCtx, dc_inc, &pDct.iLumaI16x16Dc) {
                    cbp_dc |= 1;
                }
                if iCbpLuma != 0 {
                    write_ac14_blocks_cabac(
                        buf,
                        pCabacCtx,
                        kpNonZeroCoeffCount,
                        &pDct.iLumaBlock,
                        &g_kuiCache48CountScan4Idx[..16],
                        true,
                        CTX_LUMA_AC,
                    );
                }
            } else if iCbpLuma != 0 {
                write_luma_4x4_cabac(
                    buf,
                    pCabacCtx,
                    kpNonZeroCoeffCount,
                    &pDct.iLumaBlock,
                    iCbpLuma,
                    b_intra,
                );
            }

            if iCbpChroma != 0 {
                cbp_dc |=
                    write_chroma_dc_cabac(buf, pCabacCtx, left_cbp_dc, top_cbp_dc, &pDct.iChromaDc);
                if (iCbpChroma & 0x02) != 0 {
                    write_ac14_blocks_cabac(
                        buf,
                        pCabacCtx,
                        kpNonZeroCoeffCount,
                        &pDct.iChromaBlock,
                        &g_kuiCache48CountScan4Idx[16..],
                        b_intra,
                        CTX_CHROMA_AC,
                    );
                }
            }

            if cbp_dc != 0 {
                mbs.cur_mut().iCbpDc = cbp_dc;
            }
        } else {
            mbs.cur_mut().iLumaDQp = 0;
            mbs.cur_mut().uiLumaQp = pSlice.uiLastMbQp;
            let qp_idx =
                CLIP3_QP_0_51((mbs.cur().uiLumaQp as i32) + (uiChromaQpIndexOffset as i32));
            mbs.cur_mut().uiChromaQp = g_kuiChromaQpTable[qp_idx];
        }

        0
    }
}

// ============================================================================
// Top-Level Slice & Macroblock CABAC Entry Points
// ============================================================================

pub fn WelsInitSliceCabac(
    pEncCtx: &sWelsEncCtx,
    pSlice: &mut SSlice,
    pSliceBsBuf: &mut [u8],
    pCtxOutBs: &mut Option<&mut crate::encoder::vlc_encoder::BsWriter>,
) {
    /* alignment needed */
    let buf = pSliceBsBuf;
    let pBs = slice_bs_writer(&mut pSlice.sSliceBs, pCtxOutBs);
    BsAlign(buf, pBs);

    /* init cabac */
    let iCabacInitIdc = pSlice.iCabacInitIdc;
    WelsCabacContextInit(pEncCtx, &mut pSlice.sCabacCtx, iCabacInitIdc);
    let end = buf.len();
    let kiBsPos = slice_bs_writer(&mut pSlice.sSliceBs, pCtxOutBs).pos();
    WelsCabacEncodeInit(&mut pSlice.sCabacCtx, kiBsPos, end);
    if slice_bs_writer(&mut pSlice.sSliceBs, pCtxOutBs).is_overflow() || kiBsPos >= end {
        pSlice.sCabacCtx.set_overflow(true);
    }
}

// Keep the coded-MB path out-of-line so `WelsSpatialWriteMbSynCabac`'s P-Skip fast path
// stays compact without inhibiting inlining inside coded macroblocks.
#[inline(never)]
fn write_coded_mb_syn_cabac(
    pEncCtx: &sWelsEncCtx,
    pSlice: &mut SSlice,
    mbs: &mut MbSplit<'_, SMB>,
    prev_dqp: Option<PrevMbDqp>,
    buf: &mut [u8],
    uiChromaQpIndexOffset: u8,
) -> i32 {
    let pCabacCtx = &mut pSlice.sCabacCtx;
    let pMbCache = &mut pSlice.sMbCacheInfo;
    let uiMbType = mbs.cur().uiMbType;
    let uiNumRefIdxL0Active = (pSlice.sSliceHeaderExt.sSliceHeader.uiNumRefIdxL0Active as i32) - 1;
    let mut sMvd = SMVUnitXY::default();

    if pEncCtx.eSliceType != EWelsSliceType::I_SLICE {
        WelsMbSkipCabac(buf, &mut *pCabacCtx, mbs, pEncCtx.eSliceType, 0);
    }

    WelsCabacMbType(
        buf,
        &mut *pCabacCtx,
        &*mbs,
        &mut *pMbCache,
        pEncCtx.eSliceType,
    );

    if IS_INTRA(uiMbType) {
        if uiMbType == MB_TYPE_INTRA4x4 {
            WelsCabacMbIntra4x4PredMode(buf, &mut *pCabacCtx, &mut *pMbCache);
        }
        WelsCabacMbIntraChromaPredMode(buf, &mut *pCabacCtx, &*mbs, &mut *pMbCache);
        sMvd.iMvX = 0;
        sMvd.iMvY = 0;
        for i in 0..16 {
            mbs.cur_mut().sMvd[i].sAssignMv(sMvd);
        }
    } else if uiMbType == MB_TYPE_16x16 {
        if uiNumRefIdxL0Active > 0 {
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 0);
        }
        let cur_mv = mbs.cur().sMv[0];
        let pred_mv = pMbCache.sMbMvp[0];
        sMvd = WelsCabacMbMvd(buf, &mut *pCabacCtx, &*mbs, cur_mv, pred_mv, 0);

        for i in 0..16 {
            mbs.cur_mut().sMvd[i].sAssignMv(sMvd);
        }
    } else if uiMbType == MB_TYPE_16x8 {
        if uiNumRefIdxL0Active > 0 {
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 0);
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 12);
        }
        let cur_mv0 = mbs.cur().sMv[0];
        let pred_mv0 = pMbCache.sMbMvp[0];
        sMvd = WelsCabacMbMvd(buf, &mut *pCabacCtx, &*mbs, cur_mv0, pred_mv0, 0);
        for i in 0..8 {
            mbs.cur_mut().sMvd[i].sAssignMv(sMvd);
        }
        let cur_mv8 = mbs.cur().sMv[8];
        let pred_mv1 = pMbCache.sMbMvp[1];
        sMvd = WelsCabacMbMvd(buf, &mut *pCabacCtx, &*mbs, cur_mv8, pred_mv1, 8);
        for i in 8..16 {
            mbs.cur_mut().sMvd[i].sAssignMv(sMvd);
        }
    } else if uiMbType == MB_TYPE_8x16 {
        if uiNumRefIdxL0Active > 0 {
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 0);
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 2);
        }
        let cur_mv0 = mbs.cur().sMv[0];
        let pred_mv0 = pMbCache.sMbMvp[0];
        sMvd = WelsCabacMbMvd(buf, &mut *pCabacCtx, &*mbs, cur_mv0, pred_mv0, 0);
        let mut i = 0;
        while i < 16 {
            let cur = mbs.cur_mut();
            cur.sMvd[i].sAssignMv(sMvd);
            cur.sMvd[i + 1].sAssignMv(sMvd);
            i += 4;
        }
        let cur_mv2 = mbs.cur().sMv[2];
        let pred_mv1 = pMbCache.sMbMvp[1];
        sMvd = WelsCabacMbMvd(buf, &mut *pCabacCtx, &*mbs, cur_mv2, pred_mv1, 2);
        let mut i = 0;
        while i < 16 {
            let cur = mbs.cur_mut();
            cur.sMvd[i + 2].sAssignMv(sMvd);
            cur.sMvd[i + 3].sAssignMv(sMvd);
            i += 4;
        }
    } else if (uiMbType == MB_TYPE_8x8) || (uiMbType == MB_TYPE_8x8_REF0) {
        WelsCabacSubMbType(buf, &mut *pCabacCtx, mbs.cur());
        if uiNumRefIdxL0Active > 0 {
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 0);
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 2);
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 12);
            WelsCabacMbRef(buf, &mut *pCabacCtx, &mut *pMbCache, 14);
        }
        WelsCabacSubMbMvd(buf, &mut *pCabacCtx, mbs, &mut *pMbCache);
    }

    if uiMbType != MB_TYPE_INTRA16x16 {
        WelsCabacMbCbp(buf, &*mbs, &mut *pCabacCtx);
    }

    WelsWriteMbResidualCabac(buf, pSlice, mbs, prev_dqp, uiChromaQpIndexOffset as u32)
}

pub fn WelsSpatialWriteMbSynCabac(
    pEncCtx: &sWelsEncCtx,
    pSlice: &mut SSlice,
    mbs: &mut MbWindow<'_, SMB>,
    pSliceBsBuf: &mut [u8],
    _pCtxOutBs: &mut Option<&mut crate::encoder::vlc_encoder::BsWriter>,
) -> i32 {
    // The CABAC arm spends its bits through `sCabacCtx` and touches no `BsWriter`, so
    // the threaded writer is unused here.
    let buf = pSliceBsBuf;
    let pCabacCtx = &mut pSlice.sCabacCtx;
    if pCabacCtx.is_overflow() {
        return ENC_RETURN_VLCOVERFLOWFOUND;
    }
    let iSliceFirstMbXY = pSlice.sSliceHeaderExt.sSliceHeader.iFirstMbInSlice;
    let (cur_mb_xy, cur_mb_type) = {
        let c = mbs.cur();
        (c.iMbXY, c.uiMbType)
    };
    let is_skip = IS_SKIP(cur_mb_type);

    let pCurDqLayer = current_layer_expect(pEncCtx);
    let Some(pPps) = layer_pps_ref(pEncCtx, pCurDqLayer) else {
        return crate::encoder::error_code::ENC_RETURN_UNEXPECTED;
    };
    let uiChromaQpIndexOffset = pPps.uiChromaQpIndexOffset;

    let prev_dqp = if !is_skip && cur_mb_xy != iSliceFirstMbXY {
        let p = mbs.prev();
        let ctx_inc = if IS_SKIP(p.uiMbType)
            || (p.uiMbType != MB_TYPE_INTRA16x16 && p.uiCbp == 0)
            || p.iLumaDQp == 0
        {
            0
        } else {
            1
        };
        Some(PrevMbDqp {
            luma_qp: p.uiLumaQp,
            ctx_inc,
        })
    } else {
        None
    };

    let mut split = mbs.split_cur();
    let mut iRet = 0;

    if cur_mb_xy > iSliceFirstMbXY {
        WelsCabacEncodeTerminate(buf, &mut *pCabacCtx, 0);
    }

    if is_skip {
        split.cur_mut().uiLumaQp = pSlice.uiLastMbQp;
        let qp_idx = CLIP3_QP_0_51((pSlice.uiLastMbQp as i32) + (uiChromaQpIndexOffset as i32));
        split.cur_mut().uiChromaQp = g_kuiChromaQpTable[qp_idx];
        WelsMbSkipCabac(buf, &mut *pCabacCtx, &mut split, pEncCtx.eSliceType, 1);
    } else {
        iRet = write_coded_mb_syn_cabac(
            pEncCtx,
            pSlice,
            &mut split,
            prev_dqp,
            buf,
            uiChromaQpIndexOffset,
        );
    }

    if !IS_INTRA(cur_mb_type) {
        split.cur_mut().uiChromPredMode = 0;
    }

    if iRet != ENC_RETURN_SUCCESS {
        return iRet;
    }

    let pCabacCtx = &pSlice.sCabacCtx;
    let end_limit = pCabacCtx.out.buf_end.min(buf.len());
    if pCabacCtx.is_overflow()
        || end_limit < pCabacCtx.out.buf_cur + 1 + MAX_MACROBLOCK_SIZE_IN_BYTE_x2
    {
        return ENC_RETURN_VLCOVERFLOWFOUND;
    }

    ENC_RETURN_SUCCESS
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cabac_encode_init_and_terminate() {
        let mut buffer = vec![0u8; 128];
        let mut cabac_ctx = SCabacCtx::default();
        let end = buffer.len();
        WelsCabacEncodeInit(&mut cabac_ctx, 0, end);
        assert_eq!(cabac_ctx.m_uiRange, 510);
        assert_eq!(cabac_ctx.m_iLowBitCnt, 9);

        WelsCabacEncodeTerminate(&mut buffer, &mut cabac_ctx, 0);
        assert_eq!(cabac_ctx.m_uiRange, 508);
    }

    #[test]
    fn test_nonzero_mask() {
        assert_eq!(nonzero_mask::<16, 15>(&[0; 16]), 0);
        assert_eq!(nonzero_mask::<4, 3>(&[0, -3, 0, i16::MIN]), 0b1010);

        // AC blocks only scan 0..=14; stale data in slot 15 must be ignored.
        let mut ac = [0i16; 16];
        ac[0] = 1;
        ac[14] = -2;
        ac[15] = 99;
        assert_eq!(nonzero_mask::<16, 14>(&ac), (1 << 0) | (1 << 14));
        assert_eq!(
            nonzero_mask::<16, 15>(&ac),
            (1 << 0) | (1 << 14) | (1 << 15)
        );
    }

    #[test]
    fn test_cabac_mb_skip_logic() {
        let mut buffer = vec![0u8; 128];
        let mut cabac_ctx = SCabacCtx::default();
        let mut grid = crate::safe::mb_grid::MbArray::new(
            crate::safe::mb_grid::MbDims::new(1, 1),
            SMB::default(),
        );
        grid.get_mut(0).uiMbType = MB_TYPE_SKIP;

        let end = buffer.len();
        WelsCabacEncodeInit(&mut cabac_ctx, 0, end);

        let mut mbs = MbWindow::whole(&mut grid, 0);
        let mut split = mbs.split_cur();
        WelsMbSkipCabac(
            &mut buffer,
            &mut cabac_ctx,
            &mut split,
            EWelsSliceType::P_SLICE,
            1,
        );

        let cur_mb = grid.get(0);
        assert_eq!(cur_mb.uiCbp, 0);
        assert_eq!(cur_mb.iCbpDc, 0);
        for i in 0..16 {
            assert_eq!(cur_mb.sMvd[i].iMvX, 0);
            assert_eq!(cur_mb.sMvd[i].iMvY, 0);
        }
    }
}
