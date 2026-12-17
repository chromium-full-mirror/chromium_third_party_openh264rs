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

//! # OpenH264 Video Decoder: In-Loop Deblocking Filter
//!
//! `codec/decoder/core/inc/deblocking.h`, `codec/decoder/core/src/deblocking.cpp`.
//!
//! The normative H.264/AVC in-loop adaptive deblocking filter: boundary strength (bS)
//! derivation for P- and B-slices, slice-level iteration, macroblock edge availability
//! masks, and SIMD dispatch table initialization.

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

// Constants & Configuration Flags

pub const LEFT_FLAG_BIT: i32 = 0;
pub const TOP_FLAG_BIT: i32 = 1;
pub const LEFT_FLAG_MASK: i32 = 0x01;
pub const TOP_FLAG_MASK: i32 = 0x02;

pub const MB_BLOCK4x4_NUM: usize = 16;
pub const LIST_0: usize = 0;
pub const LIST_1: usize = 1;
pub const LIST_A: usize = 2;
pub const MV_A: usize = 2;

// AVC Macroblock Types
pub use crate::common::wels_common_defs::{
    MB_TYPE_16x16, MB_TYPE_INTRA, MB_TYPE_INTRA_PCM, MB_TYPE_INTRA4x4, MB_TYPE_INTRA8x8,
    MB_TYPE_INTRA16x16, MB_TYPE_SKIP,
};

#[inline(always)]
pub fn IS_INTRA(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTRA) != 0
}

#[inline(always)]
pub fn IS_SKIP(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_SKIP) != 0
}

#[inline(always)]
pub fn IS_INTER_16x16(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_16x16) != 0
}

// H.264 / AVC Static Deblocking Lookup Tables

// `g_kuiAlphaTable`, `g_kiBetaTable`, `g_kiTc0Table`, `g_kuiTableBIdx`, and
// `alpha_table` / `beta_table` / `tc0_table` live in `common::deblocking_common`
// and reach this module through the glob re-export below.

pub use crate::common::deblocking_common::*;
pub use crate::decoder::decoder_context::{MAX_DPB_COUNT, SDeblockingFilter};
pub use crate::decoder::decoder_core::DqLayerState;
pub use crate::decoder::slice::EWelsSliceType;

use crate::common::expand_pic::expand_mb_row;
use crate::decoder::decoder_core::SliceDeblockParams;
use crate::decoder::progressive_pic::{
    MbMetaRef, PAD_CHROMA, PAD_LUMA, ROW_PX_CHROMA, ROW_PX_LUMA,
};
use crate::safe::plane::{PlaneBandMut, PlaneCursorMut};
use crate::simd::kernels;

// Boundary Strength Evaluation Macros & Helper Primitives

#[inline(always)]
pub fn GET_ALPHA_BETA_FROM_QP(
    iQp: i32,
    iAlphaOffset: i32,
    iBetaOffset: i32,
    iIndexA: &mut i32,
    iAlpha: &mut i32,
    iBeta: &mut i32,
) {
    *iIndexA = iQp + iAlphaOffset;
    *iAlpha = alpha_table(*iIndexA) as i32;
    *iBeta = beta_table(iQp + iBetaOffset) as i32;
}

#[inline(always)]
fn pack_bs4(b0: u8, b1: u8, b2: u8, b3: u8) -> u32 {
    (b0 as u32) | ((b1 as u32) << 8) | ((b2 as u32) << 16) | ((b3 as u32) << 24)
}

#[inline(always)]
fn tc0_lookup_u32(iIndexA: i32, bs: u32, bChroma: i8) -> [i8; 4] {
    let tbl = tc0_table(iIndexA);
    let t0 = tbl[(bs & 3) as usize] + bChroma;
    let t1 = tbl[((bs >> 8) & 3) as usize] + bChroma;
    let t2 = tbl[((bs >> 16) & 3) as usize] + bChroma;
    let t3 = tbl[((bs >> 24) & 3) as usize] + bChroma;
    [t0, t1, t2, t3]
}

#[inline(always)]
pub fn TC0_TBL_LOOKUP(tc: &mut [i8; 4], iIndexA: i32, pBS: &[u8], bChroma: i8) {
    let bs = pack_bs4(pBS[0], pBS[1], pBS[2], pBS[3]);
    *tc = tc0_lookup_u32(iIndexA, bs, bChroma);
}

/// The macroblock's non-zero-count row.
#[inline(always)]
pub fn GetPNzc(pCurDqLayer: &DqLayerState, iMbXy: i32) -> &[i8; 24] {
    pCurDqLayer.grid.nzc.get(iMbXy as usize)
}

// Internal Boundary Strength Matrix Computations

/// Maps each non-zero byte lane in `w` to `0x01` and each zero byte lane to `0x00`.
#[inline(always)]
fn nz_byte_mask(w: u32) -> u32 {
    ((((w & 0x7F7F_7F7F) + 0x7F7F_7F7F) | w) & 0x8080_8080) >> 7
}

#[inline(always)]
fn has_zero_byte(w: u32) -> bool {
    (w.wrapping_sub(0x0101_0101) & !w & 0x8080_8080) != 0
}

#[inline(always)]
fn dup2_u8(a: u8, b: u8) -> u32 {
    ((a as u32) * 0x0101) | (((b as u32) * 0x0101) << 16)
}

#[inline(always)]
fn nzc_row_u32(nzc: &[i8; 24], row: usize) -> u32 {
    let base = row * 4;
    u32::from_le_bytes([
        nzc[base] as u8,
        nzc[base + 1] as u8,
        nzc[base + 2] as u8,
        nzc[base + 3] as u8,
    ])
}

#[inline(always)]
fn nzc_col_u32(nzc: &[i8; 24], col: usize) -> u32 {
    pack_bs4(
        nzc[col] as u8,
        nzc[col + 4] as u8,
        nzc[col + 8] as u8,
        nzc[col + 12] as u8,
    )
}

#[inline(always)]
fn mv_row4(mv: &[[i16; MV_A]; MB_BLOCK4x4_NUM], row: usize) -> &[[i16; 2]; 4] {
    let base = row * 4;
    mv[base..base + 4].try_into().expect("4 MVs per row")
}

#[inline(always)]
fn mv_col4(mv: &[[i16; MV_A]; MB_BLOCK4x4_NUM], col: usize) -> [[i16; 2]; 4] {
    [mv[col], mv[col + 4], mv[col + 8], mv[col + 12]]
}

#[inline(always)]
fn all_4_refs_equal(r: &[u8; 4]) -> bool {
    u32::from_ne_bytes(*r) == (r[0] as u32) * 0x0101_0101
}

#[inline(always)]
fn all_16_mv_equal(mv: &[[i16; MV_A]; MB_BLOCK4x4_NUM]) -> bool {
    let base = mv[0];
    let mut diff = 0i16;
    for m in &mv[1..] {
        diff |= (m[0] ^ base[0]) | (m[1] ^ base[1]);
    }
    diff == 0
}

/// Computes packed 4-lane boundary strength (`0`, `1`, or `2`) for a single-list (P-slice) edge.
#[inline(always)]
fn bs_edge_p_4(
    nzc_or: u32,
    ref_p0: u32,
    ref_q0: u32,
    mv_p0: &[[i16; 2]; 4],
    mv_q0: &[[i16; 2]; 4],
) -> u32 {
    let nzc_bs = nz_byte_mask(nzc_or) << 1;
    if nzc_bs == 0x0202_0202 {
        return 0x0202_0202;
    }
    let need_mask = (nzc_bs >> 1) ^ 0x0101_0101;
    let ref_ne = nz_byte_mask(ref_p0 ^ ref_q0);
    if (need_mask & !ref_ne) == 0 {
        return nzc_bs | (need_mask & ref_ne);
    }
    let mv_ne = kernels::deblock::mv_diff_ge4_x4(mv_p0, mv_q0);
    nzc_bs | (need_mask & (ref_ne | mv_ne))
}

/// Computes packed 4-lane boundary strength (`0`, `1`, or `2`) for a two-list (B-slice) edge.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn bs_edge_b_4(
    nzc_or: u32,
    ref_p0: u32,
    ref_q0: u32,
    ref_p1: u32,
    ref_q1: u32,
    mv_p0: &[[i16; 2]; 4],
    mv_q0: &[[i16; 2]; 4],
    mv_p1: &[[i16; 2]; 4],
    mv_q1: &[[i16; 2]; 4],
) -> u32 {
    let nzc_bs = nz_byte_mask(nzc_or) << 1;
    if nzc_bs == 0x0202_0202 {
        return 0x0202_0202;
    }
    let need_mask = (nzc_bs >> 1) ^ 0x0101_0101;
    let s_ref_ne = nz_byte_mask((ref_p0 ^ ref_q0) | (ref_p1 ^ ref_q1));
    let c_ref_ne = nz_byte_mask((ref_p0 ^ ref_q1) | (ref_p1 ^ ref_q0));
    let need_s = need_mask & !s_ref_ne;
    let need_c = need_mask & !c_ref_ne;
    if (need_s | need_c) == 0 {
        return nzc_bs | need_mask;
    }
    let s_fail = if need_s != 0 {
        s_ref_ne | kernels::deblock::mv_diff_ge4_pair_x4(mv_p0, mv_q0, mv_p1, mv_q1)
    } else {
        s_ref_ne
    };
    let c_fail = if need_c != 0 {
        c_ref_ne | kernels::deblock::mv_diff_ge4_pair_x4(mv_p0, mv_q1, mv_p1, mv_q0)
    } else {
        c_ref_ne
    };
    nzc_bs | (need_mask & s_fail & c_fail)
}

#[inline(always)]
pub fn DeblockingBSInsideMBAvsbase(
    pNnzTab: &[i8; 24],
    nBS: &mut [[u32; 4]; 2],
    iLShiftFactor: i32,
) {
    let r0 = nzc_row_u32(pNnzTab, 0);
    let r1 = nzc_row_u32(pNnzTab, 1);
    let r2 = nzc_row_u32(pNnzTab, 2);
    let r3 = nzc_row_u32(pNnzTab, 3);

    if (r0 | r1 | r2 | r3) == 0 {
        nBS[0][1] = 0;
        nBS[0][2] = 0;
        nBS[0][3] = 0;
        nBS[1][1] = 0;
        nBS[1][2] = 0;
        nBS[1][3] = 0;
        return;
    }

    // `pNnzTab` stores raw `TotalCoeff` counts (not clamped to 0/1); normalize each
    // non-zero byte lane to `1 << shift` without cross-lane carry.
    let shift = iLShiftFactor as u32;
    let norm = |w: u32| -> u32 { nz_byte_mask(w) << shift };
    let r0 = norm(r0);
    let r1 = norm(r1);
    let r2 = norm(r2);
    let r3 = norm(r3);

    let v0 = r0 | (r0 >> 8);
    let v1 = r1 | (r1 >> 8);
    let v2 = r2 | (r2 >> 8);
    let v3 = r3 | (r3 >> 8);

    nBS[0][1] = (v0 & 0xFF) | ((v1 & 0xFF) << 8) | ((v2 & 0xFF) << 16) | ((v3 & 0xFF) << 24);
    nBS[0][2] = ((v0 >> 8) & 0xFF)
        | (((v1 >> 8) & 0xFF) << 8)
        | (((v2 >> 8) & 0xFF) << 16)
        | (((v3 >> 8) & 0xFF) << 24);
    nBS[0][3] = ((v0 >> 16) & 0xFF)
        | (((v1 >> 16) & 0xFF) << 8)
        | (((v2 >> 16) & 0xFF) << 16)
        | (((v3 >> 16) & 0xFF) << 24);

    nBS[1][1] = r0 | r1;
    nBS[1][2] = r1 | r2;
    nBS[1][3] = r2 | r3;
}

#[inline(always)]
pub fn DeblockingBSInsideMBAvsbase8x8(
    pNnzTab: &[i8; 24],
    nBS: &mut [[u32; 4]; 2],
    iLShiftFactor: i32,
) {
    let i8x8NnzTab = [
        (pNnzTab[0] | pNnzTab[1] | pNnzTab[4] | pNnzTab[5]) as u8,
        (pNnzTab[2] | pNnzTab[3] | pNnzTab[6] | pNnzTab[7]) as u8,
        (pNnzTab[8] | pNnzTab[9] | pNnzTab[12] | pNnzTab[13]) as u8,
        (pNnzTab[10] | pNnzTab[11] | pNnzTab[14] | pNnzTab[15]) as u8,
    ];

    let nz_bs = 1u8 << (iLShiftFactor as u32);
    let val_v0 = if (i8x8NnzTab[0] | i8x8NnzTab[1]) != 0 {
        nz_bs
    } else {
        0
    };
    let val_v1 = if (i8x8NnzTab[2] | i8x8NnzTab[3]) != 0 {
        nz_bs
    } else {
        0
    };
    nBS[0][2] = dup2_u8(val_v0, val_v1);

    let val_h0 = if (i8x8NnzTab[0] | i8x8NnzTab[2]) != 0 {
        nz_bs
    } else {
        0
    };
    let val_h1 = if (i8x8NnzTab[1] | i8x8NnzTab[3]) != 0 {
        nz_bs
    } else {
        0
    };
    nBS[1][2] = dup2_u8(val_h0, val_h1);
}

#[inline(never)]
pub fn DeblockingBSInsideMBNormal(
    _pFilter: &mut SDeblockingFilter,
    pCurDqLayer: &DqLayerState,
    meta: &MbMetaRef<'_>,
    nBS: &mut [[u32; 4]; 2],
    pNnzTab: &[i8; 24],
    iMbXy: i32,
) {
    let mb = iMbXy as usize;
    let r = pCurDqLayer.ref_picture[LIST_0].get(mb);
    let is_8x8 = *pCurDqLayer.grid.transform_size8x8_flag.get(mb);
    let mv = &meta.mv[LIST_0][mb];

    if all_4_refs_equal(r) && all_16_mv_equal(mv) {
        if is_8x8 {
            DeblockingBSInsideMBAvsbase8x8(pNnzTab, nBS, 1);
        } else {
            DeblockingBSInsideMBAvsbase(pNnzTab, nBS, 1);
        }
        return;
    }

    if is_8x8 {
        let b8 = [
            (pNnzTab[0] | pNnzTab[1] | pNnzTab[4] | pNnzTab[5]) as u8,
            (pNnzTab[2] | pNnzTab[3] | pNnzTab[6] | pNnzTab[7]) as u8,
            (pNnzTab[8] | pNnzTab[9] | pNnzTab[12] | pNnzTab[13]) as u8,
            (pNnzTab[10] | pNnzTab[11] | pNnzTab[14] | pNnzTab[15]) as u8,
        ];
        let nzc_or = pack_bs4(b8[0] | b8[1], b8[2] | b8[3], b8[0] | b8[2], b8[1] | b8[3]);
        let ref_p = pack_bs4(r[1], r[3], r[2], r[3]);
        let ref_q = pack_bs4(r[0], r[2], r[0], r[1]);
        let mv_p = [mv[2], mv[10], mv[8], mv[10]];
        let mv_q = [mv[0], mv[8], mv[0], mv[2]];
        let w = bs_edge_p_4(nzc_or, ref_p, ref_q, &mv_p, &mv_q);
        nBS[0][2] = dup2_u8(w as u8, (w >> 8) as u8);
        nBS[1][2] = dup2_u8((w >> 16) as u8, (w >> 24) as u8);
        return;
    }

    let c0 = mv_col4(mv, 0);
    let c1 = mv_col4(mv, 1);
    let c2 = mv_col4(mv, 2);
    let c3 = mv_col4(mv, 3);
    let rl = dup2_u8(r[0], r[2]);
    let rr = dup2_u8(r[1], r[3]);
    let nc0 = nzc_col_u32(pNnzTab, 0);
    let nc1 = nzc_col_u32(pNnzTab, 1);
    let nc2 = nzc_col_u32(pNnzTab, 2);
    let nc3 = nzc_col_u32(pNnzTab, 3);
    nBS[0][1] = bs_edge_p_4(nc1 | nc0, rl, rl, &c1, &c0);
    nBS[0][2] = bs_edge_p_4(nc2 | nc1, rr, rl, &c2, &c1);
    nBS[0][3] = bs_edge_p_4(nc3 | nc2, rr, rr, &c3, &c2);

    let rt = dup2_u8(r[0], r[1]);
    let rb = dup2_u8(r[2], r[3]);
    let nr0 = nzc_row_u32(pNnzTab, 0);
    let nr1 = nzc_row_u32(pNnzTab, 1);
    let nr2 = nzc_row_u32(pNnzTab, 2);
    let nr3 = nzc_row_u32(pNnzTab, 3);
    nBS[1][1] = bs_edge_p_4(nr1 | nr0, rt, rt, mv_row4(mv, 1), mv_row4(mv, 0));
    nBS[1][2] = bs_edge_p_4(nr2 | nr1, rb, rt, mv_row4(mv, 2), mv_row4(mv, 1));
    nBS[1][3] = bs_edge_p_4(nr3 | nr2, rb, rb, mv_row4(mv, 3), mv_row4(mv, 2));
}

#[inline(never)]
pub fn DeblockingBSliceBSInsideMBNormal(
    _pFilter: &mut SDeblockingFilter,
    pCurDqLayer: &DqLayerState,
    meta: &MbMetaRef<'_>,
    nBS: &mut [[u32; 4]; 2],
    pNnzTab: &[i8; 24],
    iMbXy: i32,
) {
    let mb = iMbXy as usize;
    let r0 = pCurDqLayer.ref_picture[LIST_0].get(mb);
    let r1 = pCurDqLayer.ref_picture[LIST_1].get(mb);
    let mv0 = &meta.mv[LIST_0][mb];
    let mv1 = &meta.mv[LIST_1][mb];
    let is_8x8 = *pCurDqLayer.grid.transform_size8x8_flag.get(mb);

    if all_4_refs_equal(r0) && all_4_refs_equal(r1) && all_16_mv_equal(mv0) && all_16_mv_equal(mv1)
    {
        if is_8x8 {
            DeblockingBSInsideMBAvsbase8x8(pNnzTab, nBS, 1);
        } else {
            DeblockingBSInsideMBAvsbase(pNnzTab, nBS, 1);
        }
        return;
    }

    if is_8x8 {
        let b8 = [
            (pNnzTab[0] | pNnzTab[1] | pNnzTab[4] | pNnzTab[5]) as u8,
            (pNnzTab[2] | pNnzTab[3] | pNnzTab[6] | pNnzTab[7]) as u8,
            (pNnzTab[8] | pNnzTab[9] | pNnzTab[12] | pNnzTab[13]) as u8,
            (pNnzTab[10] | pNnzTab[11] | pNnzTab[14] | pNnzTab[15]) as u8,
        ];
        let nzc_or = pack_bs4(b8[0] | b8[1], b8[2] | b8[3], b8[0] | b8[2], b8[1] | b8[3]);
        let ref_p0 = pack_bs4(r0[1], r0[3], r0[2], r0[3]);
        let ref_q0 = pack_bs4(r0[0], r0[2], r0[0], r0[1]);
        let ref_p1 = pack_bs4(r1[1], r1[3], r1[2], r1[3]);
        let ref_q1 = pack_bs4(r1[0], r1[2], r1[0], r1[1]);
        let p0 = [mv0[2], mv0[10], mv0[8], mv0[10]];
        let q0 = [mv0[0], mv0[8], mv0[0], mv0[2]];
        let p1 = [mv1[2], mv1[10], mv1[8], mv1[10]];
        let q1 = [mv1[0], mv1[8], mv1[0], mv1[2]];
        let w = bs_edge_b_4(nzc_or, ref_p0, ref_q0, ref_p1, ref_q1, &p0, &q0, &p1, &q1);
        nBS[0][2] = dup2_u8(w as u8, (w >> 8) as u8);
        nBS[1][2] = dup2_u8((w >> 16) as u8, (w >> 24) as u8);
        return;
    }

    let c0_0 = mv_col4(mv0, 0);
    let c0_1 = mv_col4(mv0, 1);
    let c0_2 = mv_col4(mv0, 2);
    let c0_3 = mv_col4(mv0, 3);
    let c1_0 = mv_col4(mv1, 0);
    let c1_1 = mv_col4(mv1, 1);
    let c1_2 = mv_col4(mv1, 2);
    let c1_3 = mv_col4(mv1, 3);
    let rl0 = dup2_u8(r0[0], r0[2]);
    let rr0 = dup2_u8(r0[1], r0[3]);
    let rl1 = dup2_u8(r1[0], r1[2]);
    let rr1 = dup2_u8(r1[1], r1[3]);
    let nc0 = nzc_col_u32(pNnzTab, 0);
    let nc1 = nzc_col_u32(pNnzTab, 1);
    let nc2 = nzc_col_u32(pNnzTab, 2);
    let nc3 = nzc_col_u32(pNnzTab, 3);
    nBS[0][1] = bs_edge_b_4(nc1 | nc0, rl0, rl0, rl1, rl1, &c0_1, &c0_0, &c1_1, &c1_0);
    nBS[0][2] = bs_edge_b_4(nc2 | nc1, rr0, rl0, rr1, rl1, &c0_2, &c0_1, &c1_2, &c1_1);
    nBS[0][3] = bs_edge_b_4(nc3 | nc2, rr0, rr0, rr1, rr1, &c0_3, &c0_2, &c1_3, &c1_2);

    let rt0 = dup2_u8(r0[0], r0[1]);
    let rb0 = dup2_u8(r0[2], r0[3]);
    let rt1 = dup2_u8(r1[0], r1[1]);
    let rb1 = dup2_u8(r1[2], r1[3]);
    let nr0 = nzc_row_u32(pNnzTab, 0);
    let nr1 = nzc_row_u32(pNnzTab, 1);
    let nr2 = nzc_row_u32(pNnzTab, 2);
    let nr3 = nzc_row_u32(pNnzTab, 3);
    nBS[1][1] = bs_edge_b_4(
        nr1 | nr0,
        rt0,
        rt0,
        rt1,
        rt1,
        mv_row4(mv0, 1),
        mv_row4(mv0, 0),
        mv_row4(mv1, 1),
        mv_row4(mv1, 0),
    );
    nBS[1][2] = bs_edge_b_4(
        nr2 | nr1,
        rb0,
        rt0,
        rb1,
        rt1,
        mv_row4(mv0, 2),
        mv_row4(mv0, 1),
        mv_row4(mv1, 2),
        mv_row4(mv1, 1),
    );
    nBS[1][3] = bs_edge_b_4(
        nr3 | nr2,
        rb0,
        rb0,
        rb1,
        rb1,
        mv_row4(mv0, 3),
        mv_row4(mv0, 2),
        mv_row4(mv1, 3),
        mv_row4(mv1, 2),
    );
}

// Marginal Boundary Strength Calculation Routines

#[inline(always)]
fn edge_nzc_word<const EDGE: usize, const CURR: bool>(nzc: &[i8; 24], is_8x8: bool) -> u32 {
    if EDGE == 0 {
        if CURR {
            if is_8x8 {
                dup2_u8(
                    (nzc[0] | nzc[1] | nzc[4] | nzc[5]) as u8,
                    (nzc[8] | nzc[9] | nzc[12] | nzc[13]) as u8,
                )
            } else {
                nzc_col_u32(nzc, 0)
            }
        } else if is_8x8 {
            dup2_u8(
                (nzc[2] | nzc[3] | nzc[6] | nzc[7]) as u8,
                (nzc[10] | nzc[11] | nzc[14] | nzc[15]) as u8,
            )
        } else {
            nzc_col_u32(nzc, 3)
        }
    } else if CURR {
        if is_8x8 {
            dup2_u8(
                (nzc[0] | nzc[1] | nzc[4] | nzc[5]) as u8,
                (nzc[2] | nzc[3] | nzc[6] | nzc[7]) as u8,
            )
        } else {
            nzc_row_u32(nzc, 0)
        }
    } else if is_8x8 {
        dup2_u8(
            (nzc[8] | nzc[9] | nzc[12] | nzc[13]) as u8,
            (nzc[10] | nzc[11] | nzc[14] | nzc[15]) as u8,
        )
    } else {
        nzc_row_u32(nzc, 3)
    }
}

#[inline(always)]
fn edge_mv4<const EDGE: usize, const CURR: bool>(
    mv: &[[i16; MV_A]; MB_BLOCK4x4_NUM],
    is_8x8: bool,
) -> [[i16; 2]; 4] {
    if EDGE == 0 {
        if CURR {
            if is_8x8 {
                [mv[0], mv[0], mv[8], mv[8]]
            } else {
                mv_col4(mv, 0)
            }
        } else if is_8x8 {
            [mv[2], mv[2], mv[10], mv[10]]
        } else {
            mv_col4(mv, 3)
        }
    } else if CURR {
        if is_8x8 {
            [mv[0], mv[0], mv[2], mv[2]]
        } else {
            *mv_row4(mv, 0)
        }
    } else if is_8x8 {
        [mv[8], mv[8], mv[10], mv[10]]
    } else {
        *mv_row4(mv, 3)
    }
}

#[inline(never)]
fn marginal_bs_p<const EDGE: usize>(
    pCurDqLayer: &DqLayerState,
    meta: &MbMetaRef<'_>,
    iNeighMb: i32,
    iMbXy: i32,
) -> u32 {
    let mb = iMbXy as usize;
    let nb = iNeighMb as usize;
    let is_8x8_curr = *pCurDqLayer.grid.transform_size8x8_flag.get(mb);
    let is_8x8_neigh = *pCurDqLayer.grid.transform_size8x8_flag.get(nb);
    let nzc_p = edge_nzc_word::<EDGE, true>(pCurDqLayer.grid.nzc.get(mb), is_8x8_curr);
    let nzc_q = edge_nzc_word::<EDGE, false>(pCurDqLayer.grid.nzc.get(nb), is_8x8_neigh);
    let nzc_bs = nz_byte_mask(nzc_p | nzc_q) << 1;
    if nzc_bs == 0x0202_0202 {
        return 0x0202_0202;
    }
    let need_mask = (nzc_bs >> 1) ^ 0x0101_0101;
    let r_curr = pCurDqLayer.ref_picture[LIST_0].get(mb);
    let r_neigh = pCurDqLayer.ref_picture[LIST_0].get(nb);
    let (ref_p0, ref_q0) = if EDGE == 0 {
        (
            dup2_u8(r_curr[0], r_curr[2]),
            dup2_u8(r_neigh[1], r_neigh[3]),
        )
    } else {
        (
            dup2_u8(r_curr[0], r_curr[1]),
            dup2_u8(r_neigh[2], r_neigh[3]),
        )
    };
    let ref_ne = nz_byte_mask(ref_p0 ^ ref_q0);
    if (need_mask & !ref_ne) == 0 {
        return nzc_bs | (need_mask & ref_ne);
    }
    let mv_p = edge_mv4::<EDGE, true>(&meta.mv[LIST_0][mb], is_8x8_curr);
    let mv_q = edge_mv4::<EDGE, false>(&meta.mv[LIST_0][nb], is_8x8_neigh);
    let mv_ne = kernels::deblock::mv_diff_ge4_x4(&mv_p, &mv_q);
    nzc_bs | (need_mask & (ref_ne | mv_ne))
}

#[inline(never)]
fn marginal_bs_b<const EDGE: usize>(
    pCurDqLayer: &DqLayerState,
    meta: &MbMetaRef<'_>,
    iNeighMb: i32,
    iMbXy: i32,
) -> u32 {
    let mb = iMbXy as usize;
    let nb = iNeighMb as usize;
    let is_8x8_curr = *pCurDqLayer.grid.transform_size8x8_flag.get(mb);
    let is_8x8_neigh = *pCurDqLayer.grid.transform_size8x8_flag.get(nb);
    let nzc_p = edge_nzc_word::<EDGE, true>(pCurDqLayer.grid.nzc.get(mb), is_8x8_curr);
    let nzc_q = edge_nzc_word::<EDGE, false>(pCurDqLayer.grid.nzc.get(nb), is_8x8_neigh);
    let nzc_bs = nz_byte_mask(nzc_p | nzc_q) << 1;
    if nzc_bs == 0x0202_0202 {
        return 0x0202_0202;
    }
    let need_mask = (nzc_bs >> 1) ^ 0x0101_0101;
    let rp0 = pCurDqLayer.ref_picture[LIST_0].get(mb);
    let rq0 = pCurDqLayer.ref_picture[LIST_0].get(nb);
    let rp1 = pCurDqLayer.ref_picture[LIST_1].get(mb);
    let rq1 = pCurDqLayer.ref_picture[LIST_1].get(nb);
    let (ref_p0, ref_q0, ref_p1, ref_q1) = if EDGE == 0 {
        (
            dup2_u8(rp0[0], rp0[2]),
            dup2_u8(rq0[1], rq0[3]),
            dup2_u8(rp1[0], rp1[2]),
            dup2_u8(rq1[1], rq1[3]),
        )
    } else {
        (
            dup2_u8(rp0[0], rp0[1]),
            dup2_u8(rq0[2], rq0[3]),
            dup2_u8(rp1[0], rp1[1]),
            dup2_u8(rq1[2], rq1[3]),
        )
    };
    let s_ref_ne = nz_byte_mask((ref_p0 ^ ref_q0) | (ref_p1 ^ ref_q1));
    let c_ref_ne = nz_byte_mask((ref_p0 ^ ref_q1) | (ref_p1 ^ ref_q0));
    let need_s = need_mask & !s_ref_ne;
    let need_c = need_mask & !c_ref_ne;
    if (need_s | need_c) == 0 {
        return nzc_bs | need_mask;
    }
    let p0 = edge_mv4::<EDGE, true>(&meta.mv[LIST_0][mb], is_8x8_curr);
    let q0 = edge_mv4::<EDGE, false>(&meta.mv[LIST_0][nb], is_8x8_neigh);
    let p1 = edge_mv4::<EDGE, true>(&meta.mv[LIST_1][mb], is_8x8_curr);
    let q1 = edge_mv4::<EDGE, false>(&meta.mv[LIST_1][nb], is_8x8_neigh);
    let s_fail = if need_s != 0 {
        s_ref_ne | kernels::deblock::mv_diff_ge4_pair_x4(&p0, &q0, &p1, &q1)
    } else {
        s_ref_ne
    };
    let c_fail = if need_c != 0 {
        c_ref_ne | kernels::deblock::mv_diff_ge4_pair_x4(&p0, &q1, &p1, &q0)
    } else {
        c_ref_ne
    };
    nzc_bs | (need_mask & s_fail & c_fail)
}

// Macroblock Availability

#[inline]
pub fn DeblockingAvailableNoInterlayer(pCurDqLayer: &DqLayerState, iFilterIdc: i32) -> i32 {
    let iMbY = pCurDqLayer.iMbY;
    let iMbX = pCurDqLayer.iMbX;
    let iMbXy = pCurDqLayer.iMbXyIndex;
    let bLeftFlag: bool;
    let bTopFlag: bool;

    if 2 == iFilterIdc {
        let pSliceIdc = &pCurDqLayer.grid.slice_idc;
        bLeftFlag =
            (iMbX > 0) && (*pSliceIdc.get(iMbXy as usize) == *pSliceIdc.get((iMbXy - 1) as usize));
        bTopFlag = (iMbY > 0)
            && (*pSliceIdc.get(iMbXy as usize)
                == *pSliceIdc.get((iMbXy - pCurDqLayer.iMbWidth) as usize));
    } else {
        bLeftFlag = iMbX > 0;
        bTopFlag = iMbY > 0;
    }
    ((bLeftFlag as i32) << LEFT_FLAG_BIT) | ((bTopFlag as i32) << TOP_FLAG_BIT)
}

// Edge Filtering Dispatch Subroutines

#[inline]
pub fn FilteringEdgeLumaH(
    pFilter: &mut SDeblockingFilter,
    pPix: &mut PlaneCursorMut<'_>,
    iStride: i32,
    bs: u32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    if (iAlpha | iBeta) != 0 {
        let tc = tc0_lookup_u32(iIndexA, bs, 0);
        deblock_luma_lt4(pPix, iStride as isize, 1, iAlpha, iBeta, &tc);
    }
}

#[inline]
pub fn FilteringEdgeLumaV(
    pFilter: &mut SDeblockingFilter,
    pPix: &mut PlaneCursorMut<'_>,
    iStride: i32,
    bs: u32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    if (iAlpha | iBeta) != 0 {
        let tc = tc0_lookup_u32(iIndexA, bs, 0);
        deblock_luma_lt4(pPix, 1, iStride as isize, iAlpha, iBeta, &tc);
    }
}

#[cold]
#[inline(never)]
fn filter_chroma_split_qp_h<'a>(
    pFilter: &SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
    bs: u32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;
    for i in 0..2 {
        GET_ALPHA_BETA_FROM_QP(
            pFilter.iChromaQP[i] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
            let tc = tc0_lookup_u32(iIndexA, bs, 1);
            deblock_chroma_lt42(pPixCbCr, iStride as isize, 1, iAlpha, iBeta, &tc);
        }
    }
}

#[cold]
#[inline(never)]
fn filter_chroma_split_qp_v<'a>(
    pFilter: &SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
    bs: u32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;
    for i in 0..2 {
        GET_ALPHA_BETA_FROM_QP(
            pFilter.iChromaQP[i] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
            let tc = tc0_lookup_u32(iIndexA, bs, 1);
            deblock_chroma_lt42(pPixCbCr, 1, iStride as isize, iAlpha, iBeta, &tc);
        }
    }
}

#[inline(never)]
pub fn FilteringEdgeLumaIntraH(
    pFilter: &mut SDeblockingFilter,
    pPix: &mut PlaneCursorMut<'_>,
    iStride: i32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    if (iAlpha | iBeta) != 0 {
        deblock_luma_eq4(pPix, iStride as isize, 1, iAlpha, iBeta);
    }
}

#[inline(never)]
pub fn FilteringEdgeLumaIntraV(
    pFilter: &mut SDeblockingFilter,
    pPix: &mut PlaneCursorMut<'_>,
    iStride: i32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    if (iAlpha | iBeta) != 0 {
        deblock_luma_eq4(pPix, 1, iStride as isize, iAlpha, iBeta);
    }
}

#[inline]
pub fn FilteringEdgeChromaH<'a>(
    pFilter: &mut SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
    bs: u32,
) {
    if pFilter.iChromaQP[0] == pFilter.iChromaQP[1] {
        let mut iIndexA = 0i32;
        let mut iAlpha = 0i32;
        let mut iBeta = 0i32;
        GET_ALPHA_BETA_FROM_QP(
            pFilter.iChromaQP[0] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            let tc = tc0_lookup_u32(iIndexA, bs, 1);
            deblock_chroma_lt4(pPixCb, pPixCr, iStride as isize, 1, iAlpha, iBeta, &tc);
        }
    } else {
        filter_chroma_split_qp_h(pFilter, pPixCb, pPixCr, iStride, bs);
    }
}

#[inline]
pub fn FilteringEdgeChromaV<'a>(
    pFilter: &mut SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
    bs: u32,
) {
    if pFilter.iChromaQP[0] == pFilter.iChromaQP[1] {
        let mut iIndexA = 0i32;
        let mut iAlpha = 0i32;
        let mut iBeta = 0i32;
        GET_ALPHA_BETA_FROM_QP(
            pFilter.iChromaQP[0] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            let tc = tc0_lookup_u32(iIndexA, bs, 1);
            deblock_chroma_lt4(pPixCb, pPixCr, 1, iStride as isize, iAlpha, iBeta, &tc);
        }
    } else {
        filter_chroma_split_qp_v(pFilter, pPixCb, pPixCr, iStride, bs);
    }
}

#[inline(never)]
pub fn FilteringEdgeChromaIntraH<'a>(
    pFilter: &mut SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    if pFilter.iChromaQP[0] == pFilter.iChromaQP[1] {
        GET_ALPHA_BETA_FROM_QP(
            pFilter.iChromaQP[0] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            deblock_chroma_eq4(pPixCb, pPixCr, iStride as isize, 1, iAlpha, iBeta);
        }
    } else {
        for i in 0..2 {
            GET_ALPHA_BETA_FROM_QP(
                pFilter.iChromaQP[i] as i32,
                pFilter.iSliceAlphaC0Offset as i32,
                pFilter.iSliceBetaOffset as i32,
                &mut iIndexA,
                &mut iAlpha,
                &mut iBeta,
            );
            if (iAlpha | iBeta) != 0 {
                let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
                deblock_chroma_eq42(pPixCbCr, iStride as isize, 1, iAlpha, iBeta);
            }
        }
    }
}

#[inline(never)]
pub fn FilteringEdgeChromaIntraV<'a>(
    pFilter: &mut SDeblockingFilter,
    pPixCb: &mut PlaneCursorMut<'a>,
    pPixCr: &mut PlaneCursorMut<'a>,
    iStride: i32,
) {
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    if pFilter.iChromaQP[0] == pFilter.iChromaQP[1] {
        GET_ALPHA_BETA_FROM_QP(
            pFilter.iChromaQP[0] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            deblock_chroma_eq4(pPixCb, pPixCr, 1, iStride as isize, iAlpha, iBeta);
        }
    } else {
        for i in 0..2 {
            GET_ALPHA_BETA_FROM_QP(
                pFilter.iChromaQP[i] as i32,
                pFilter.iSliceAlphaC0Offset as i32,
                pFilter.iSliceBetaOffset as i32,
                &mut iIndexA,
                &mut iAlpha,
                &mut iBeta,
            );
            if (iAlpha | iBeta) != 0 {
                let pPixCbCr = if i == 0 { &mut *pPixCb } else { &mut *pPixCr };
                deblock_chroma_eq42(pPixCbCr, 1, iStride as isize, iAlpha, iBeta);
            }
        }
    }
}

// Inter Macroblock Deblocking Sequence

fn DeblockingInterMb(
    pCurDqLayer: &DqLayerState,
    planes: &mut [PlaneBandMut<'_>; 3],
    pFilter: &mut SDeblockingFilter,
    nBS: &[[u32; 4]; 2],
    iBoundryFlag: i32,
) {
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let is_8x8 = *pCurDqLayer
        .grid
        .transform_size8x8_flag
        .get(iMbXyIndex as usize);

    let bs_v0 = if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
        nBS[0][0]
    } else {
        0
    };
    let bs_v1 = if is_8x8 { 0 } else { nBS[0][1] };
    let bs_v2 = nBS[0][2];
    let bs_v3 = if is_8x8 { 0 } else { nBS[0][3] };

    let bs_h0 = if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
        nBS[1][0]
    } else {
        0
    };
    let bs_h1 = if is_8x8 { 0 } else { nBS[1][1] };
    let bs_h2 = nBS[1][2];
    let bs_h3 = if is_8x8 { 0 } else { nBS[1][3] };

    let bs_inner = bs_v1 | bs_v2 | bs_v3 | bs_h1 | bs_h2 | bs_h3;
    if (bs_v0 | bs_h0 | bs_inner) == 0 {
        return;
    }

    let iMbX = pCurDqLayer.iMbX;
    let iMbY = pCurDqLayer.iMbY;

    let iCurLumaQp = *pCurDqLayer.grid.luma_qp.get(iMbXyIndex as usize) as i32;
    let pCurChromaQp = *pCurDqLayer.grid.chroma_qp.get(iMbXyIndex as usize);

    let [planeY, planeCb, planeCr] = planes;
    let (xY, yY) = ((iMbX << 4) as isize, (iMbY << 4) as isize);
    let (xC, yC) = ((iMbX << 3) as isize, (iMbY << 3) as isize);
    let mut curY = planeY.cursor_mut(xY, yY);
    let (mut curCb, mut curCr) = PlaneBandMut::cursor_mut_pair(planeCb, planeCr, xC, yC);
    let iLineSize = curY.stride() as i32;
    let iLineSizeUV = curCb.stride() as i32;

    let mut cur_index_a = 0i32;
    let mut cur_alpha = 0i32;
    let mut cur_beta = 0i32;
    if bs_inner != 0 {
        GET_ALPHA_BETA_FROM_QP(
            iCurLumaQp,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut cur_index_a,
            &mut cur_alpha,
            &mut cur_beta,
        );
    }
    let luma_inner_active = cur_alpha > 0 && cur_beta > 0;

    let same_cur_chroma_qp = pCurChromaQp[0] == pCurChromaQp[1];
    let mut c_index_a = 0i32;
    let mut c_alpha = 0i32;
    let mut c_beta = 0i32;
    if (bs_v2 | bs_h2) != 0 && same_cur_chroma_qp {
        GET_ALPHA_BETA_FROM_QP(
            pCurChromaQp[0] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut c_index_a,
            &mut c_alpha,
            &mut c_beta,
        );
    }
    let chroma_inner_active = c_alpha > 0 && c_beta > 0;

    // Vertical margin
    if bs_v0 != 0 {
        let iLeftXyIndex = (iMbXyIndex - 1) as usize;
        pFilter.iLumaQP =
            ((iCurLumaQp + *pCurDqLayer.grid.luma_qp.get(iLeftXyIndex) as i32 + 1) >> 1) as i8;
        let left_cqp = *pCurDqLayer.grid.chroma_qp.get(iLeftXyIndex);
        pFilter.iChromaQP = [
            ((pCurChromaQp[0] as i32 + left_cqp[0] as i32 + 1) >> 1) as i8,
            ((pCurChromaQp[1] as i32 + left_cqp[1] as i32 + 1) >> 1) as i8,
        ];

        if (bs_v0 & 0xFF) == 0x04 {
            FilteringEdgeLumaIntraV(pFilter, &mut curY, iLineSize);
            FilteringEdgeChromaIntraV(pFilter, &mut curCb, &mut curCr, iLineSizeUV);
        } else {
            FilteringEdgeLumaV(pFilter, &mut curY, iLineSize, bs_v0);
            FilteringEdgeChromaV(pFilter, &mut curCb, &mut curCr, iLineSizeUV, bs_v0);
        }
    }

    if bs_v1 != 0 && luma_inner_active {
        let tc = tc0_lookup_u32(cur_index_a, bs_v1, 0);
        deblock_luma_lt4(
            &mut curY.reborrow(4, 0),
            1,
            iLineSize as isize,
            cur_alpha,
            cur_beta,
            &tc,
        );
    }

    if bs_v2 != 0 {
        if luma_inner_active {
            let tc = tc0_lookup_u32(cur_index_a, bs_v2, 0);
            deblock_luma_lt4(
                &mut curY.reborrow(8, 0),
                1,
                iLineSize as isize,
                cur_alpha,
                cur_beta,
                &tc,
            );
        }
        if same_cur_chroma_qp {
            if chroma_inner_active {
                let tc = tc0_lookup_u32(c_index_a, bs_v2, 1);
                deblock_chroma_lt4(
                    &mut curCb.reborrow(4, 0),
                    &mut curCr.reborrow(4, 0),
                    1,
                    iLineSizeUV as isize,
                    c_alpha,
                    c_beta,
                    &tc,
                );
            }
        } else {
            pFilter.iChromaQP = pCurChromaQp;
            filter_chroma_split_qp_v(
                pFilter,
                &mut curCb.reborrow(4, 0),
                &mut curCr.reborrow(4, 0),
                iLineSizeUV,
                bs_v2,
            );
        }
    }

    if bs_v3 != 0 && luma_inner_active {
        let tc = tc0_lookup_u32(cur_index_a, bs_v3, 0);
        deblock_luma_lt4(
            &mut curY.reborrow(12, 0),
            1,
            iLineSize as isize,
            cur_alpha,
            cur_beta,
            &tc,
        );
    }

    // Horizontal margin
    if bs_h0 != 0 {
        let iTopXyIndex = (iMbXyIndex - pCurDqLayer.iMbWidth) as usize;
        pFilter.iLumaQP =
            ((iCurLumaQp + *pCurDqLayer.grid.luma_qp.get(iTopXyIndex) as i32 + 1) >> 1) as i8;
        let top_cqp = *pCurDqLayer.grid.chroma_qp.get(iTopXyIndex);
        pFilter.iChromaQP = [
            ((pCurChromaQp[0] as i32 + top_cqp[0] as i32 + 1) >> 1) as i8,
            ((pCurChromaQp[1] as i32 + top_cqp[1] as i32 + 1) >> 1) as i8,
        ];

        if (bs_h0 & 0xFF) == 0x04 {
            FilteringEdgeLumaIntraH(pFilter, &mut curY, iLineSize);
            FilteringEdgeChromaIntraH(pFilter, &mut curCb, &mut curCr, iLineSizeUV);
        } else {
            FilteringEdgeLumaH(pFilter, &mut curY, iLineSize, bs_h0);
            FilteringEdgeChromaH(pFilter, &mut curCb, &mut curCr, iLineSizeUV, bs_h0);
        }
    }

    if bs_h1 != 0 && luma_inner_active {
        let tc = tc0_lookup_u32(cur_index_a, bs_h1, 0);
        deblock_luma_lt4(
            &mut curY.reborrow(0, 4),
            iLineSize as isize,
            1,
            cur_alpha,
            cur_beta,
            &tc,
        );
    }

    if bs_h2 != 0 {
        if luma_inner_active {
            let tc = tc0_lookup_u32(cur_index_a, bs_h2, 0);
            deblock_luma_lt4(
                &mut curY.reborrow(0, 8),
                iLineSize as isize,
                1,
                cur_alpha,
                cur_beta,
                &tc,
            );
        }
        if same_cur_chroma_qp {
            if chroma_inner_active {
                let tc = tc0_lookup_u32(c_index_a, bs_h2, 1);
                deblock_chroma_lt4(
                    &mut curCb.reborrow(0, 4),
                    &mut curCr.reborrow(0, 4),
                    iLineSizeUV as isize,
                    1,
                    c_alpha,
                    c_beta,
                    &tc,
                );
            }
        } else {
            pFilter.iChromaQP = pCurChromaQp;
            filter_chroma_split_qp_h(
                pFilter,
                &mut curCb.reborrow(0, 4),
                &mut curCr.reborrow(0, 4),
                iLineSizeUV,
                bs_h2,
            );
        }
    }

    if bs_h3 != 0 && luma_inner_active {
        let tc = tc0_lookup_u32(cur_index_a, bs_h3, 0);
        deblock_luma_lt4(
            &mut curY.reborrow(0, 12),
            iLineSize as isize,
            1,
            cur_alpha,
            cur_beta,
            &tc,
        );
    }

    pFilter.iLumaQP = iCurLumaQp as i8;
    pFilter.iChromaQP = pCurChromaQp;
}

// Intra Macroblock Deblocking Pipelines

fn FilteringEdgeLumaHV(
    pCurDqLayer: &DqLayerState,
    planeY: &mut PlaneBandMut<'_>,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let iMbX = pCurDqLayer.iMbX;
    let iMbY = pCurDqLayer.iMbY;
    let iMbWidth = pCurDqLayer.iMbWidth;
    let iLineSize = planeY.stride() as i32;

    // The macroblock's origin as a coordinate, and the plane it walks.
    let (xY, yY) = ((iMbX << 4) as isize, (iMbY << 4) as isize);
    let mut curY = planeY.cursor_mut(xY, yY);
    let iCurQp = *pCurDqLayer.grid.luma_qp.get(iMbXyIndex as usize) as i32;

    let mut iTc = [0i8; 4];
    let uiBSx4 = [3u8; 4];

    // Luma V
    if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
        pFilter.iLumaQP =
            ((iCurQp + *pCurDqLayer.grid.luma_qp.get((iMbXyIndex - 1) as usize) as i32 + 1) >> 1)
                as i8;
        FilteringEdgeLumaIntraV(pFilter, &mut curY, iLineSize);
    }

    pFilter.iLumaQP = iCurQp as i8;
    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;

    GET_ALPHA_BETA_FROM_QP(
        pFilter.iLumaQP as i32,
        pFilter.iSliceAlphaC0Offset as i32,
        pFilter.iSliceBetaOffset as i32,
        &mut iIndexA,
        &mut iAlpha,
        &mut iBeta,
    );

    let is_8x8 = *pCurDqLayer
        .grid
        .transform_size8x8_flag
        .get(iMbXyIndex as usize);

    if (iAlpha | iBeta) != 0 {
        TC0_TBL_LOOKUP(&mut iTc, iIndexA, &uiBSx4, 0);

        if !is_8x8 {
            deblock_luma_lt4(
                &mut curY.reborrow(4, 0),
                1,
                iLineSize as isize,
                iAlpha,
                iBeta,
                &iTc,
            );
        }

        deblock_luma_lt4(
            &mut curY.reborrow(8, 0),
            1,
            iLineSize as isize,
            iAlpha,
            iBeta,
            &iTc,
        );

        if !is_8x8 {
            deblock_luma_lt4(
                &mut curY.reborrow(12, 0),
                1,
                iLineSize as isize,
                iAlpha,
                iBeta,
                &iTc,
            );
        }
    }

    // Luma H
    if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
        pFilter.iLumaQP = ((iCurQp
            + *pCurDqLayer
                .grid
                .luma_qp
                .get((iMbXyIndex - iMbWidth) as usize) as i32
            + 1)
            >> 1) as i8;
        FilteringEdgeLumaIntraH(pFilter, &mut curY, iLineSize);
    }

    pFilter.iLumaQP = iCurQp as i8;
    if (iAlpha | iBeta) != 0 {
        if !is_8x8 {
            deblock_luma_lt4(
                &mut curY.reborrow(0, 4),
                iLineSize as isize,
                1,
                iAlpha,
                iBeta,
                &iTc,
            );
        }

        deblock_luma_lt4(
            &mut curY.reborrow(0, 8),
            iLineSize as isize,
            1,
            iAlpha,
            iBeta,
            &iTc,
        );

        if !is_8x8 {
            deblock_luma_lt4(
                &mut curY.reborrow(0, 12),
                iLineSize as isize,
                1,
                iAlpha,
                iBeta,
                &iTc,
            );
        }
    }
}

fn FilteringEdgeChromaHV<'a>(
    pCurDqLayer: &DqLayerState,
    planeCb: &mut PlaneBandMut<'a>,
    planeCr: &mut PlaneBandMut<'a>,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let iMbX = pCurDqLayer.iMbX;
    let iMbY = pCurDqLayer.iMbY;
    let iMbWidth = pCurDqLayer.iMbWidth;
    let iLineSize = planeCb.stride() as i32;

    let (xC, yC) = ((iMbX << 3) as isize, (iMbY << 3) as isize);
    let (mut curCb, mut curCr) = PlaneBandMut::cursor_mut_pair(planeCb, planeCr, xC, yC);
    let pCurQp = *pCurDqLayer.grid.chroma_qp.get(iMbXyIndex as usize);

    let mut iTc = [0i8; 4];
    let uiBSx4 = [3u8; 4];

    // Chroma V
    if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
        for i in 0..2 {
            pFilter.iChromaQP[i] = ((pCurQp[i] as i32
                + pCurDqLayer.grid.chroma_qp.get((iMbXyIndex - 1) as usize)[i] as i32
                + 1)
                >> 1) as i8;
        }
        FilteringEdgeChromaIntraV(pFilter, &mut curCb, &mut curCr, iLineSize);
    }

    pFilter.iChromaQP = pCurQp;

    let mut iIndexA = 0i32;
    let mut iAlpha = 0i32;
    let mut iBeta = 0i32;
    let same_qp = pCurQp[0] == pCurQp[1];

    if same_qp {
        GET_ALPHA_BETA_FROM_QP(
            pCurQp[0] as i32,
            pFilter.iSliceAlphaC0Offset as i32,
            pFilter.iSliceBetaOffset as i32,
            &mut iIndexA,
            &mut iAlpha,
            &mut iBeta,
        );
        if (iAlpha | iBeta) != 0 {
            TC0_TBL_LOOKUP(&mut iTc, iIndexA, &uiBSx4, 1);
            deblock_chroma_lt4(
                &mut curCb.reborrow(4, 0),
                &mut curCr.reborrow(4, 0),
                1,
                iLineSize as isize,
                iAlpha,
                iBeta,
                &iTc,
            );
        }
    } else {
        for i in 0..2 {
            GET_ALPHA_BETA_FROM_QP(
                pCurQp[i] as i32,
                pFilter.iSliceAlphaC0Offset as i32,
                pFilter.iSliceBetaOffset as i32,
                &mut iIndexA,
                &mut iAlpha,
                &mut iBeta,
            );
            if (iAlpha | iBeta) != 0 {
                let mut pDestCbCr = if i == 0 {
                    curCb.reborrow(4, 0)
                } else {
                    curCr.reborrow(4, 0)
                };
                TC0_TBL_LOOKUP(&mut iTc, iIndexA, &uiBSx4, 1);
                deblock_chroma_lt42(&mut pDestCbCr, 1, iLineSize as isize, iAlpha, iBeta, &iTc);
            }
        }
    }

    // Chroma H
    if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
        for i in 0..2 {
            pFilter.iChromaQP[i] = ((pCurQp[i] as i32
                + pCurDqLayer
                    .grid
                    .chroma_qp
                    .get((iMbXyIndex - iMbWidth) as usize)[i] as i32
                + 1)
                >> 1) as i8;
        }
        FilteringEdgeChromaIntraH(pFilter, &mut curCb, &mut curCr, iLineSize);
    }

    pFilter.iChromaQP = pCurQp;

    if same_qp {
        if (iAlpha | iBeta) != 0 {
            deblock_chroma_lt4(
                &mut curCb.reborrow(0, 4),
                &mut curCr.reborrow(0, 4),
                iLineSize as isize,
                1,
                iAlpha,
                iBeta,
                &iTc,
            );
        }
    } else {
        for i in 0..2 {
            GET_ALPHA_BETA_FROM_QP(
                pCurQp[i] as i32,
                pFilter.iSliceAlphaC0Offset as i32,
                pFilter.iSliceBetaOffset as i32,
                &mut iIndexA,
                &mut iAlpha,
                &mut iBeta,
            );
            if (iAlpha | iBeta) != 0 {
                TC0_TBL_LOOKUP(&mut iTc, iIndexA, &uiBSx4, 1);
                let mut pDestCbCr = if i == 0 {
                    curCb.reborrow(0, 4)
                } else {
                    curCr.reborrow(0, 4)
                };
                deblock_chroma_lt42(&mut pDestCbCr, iLineSize as isize, 1, iAlpha, iBeta, &iTc);
            }
        }
    }
}

#[inline(never)]
fn DeblockingIntraMb(
    pCurDqLayer: &DqLayerState,
    planes: &mut [PlaneBandMut<'_>; 3],
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    let [planeY, planeCb, planeCr] = planes;
    FilteringEdgeLumaHV(pCurDqLayer, planeY, pFilter, iBoundryFlag);
    FilteringEdgeChromaHV(pCurDqLayer, planeCb, planeCr, pFilter, iBoundryFlag);
}

// Macroblock-Level Top-Level Deblocking Dispatcher

/// `MbUsesList1` — `deblocking.cpp`. True when any 8x8 block of `iMbXy` predicts from
/// list 1, read from the per-slice record so the answer is that macroblock's own slice's. A
/// macroblock of an I or P slice always answers false.
#[inline(always)]
fn MbUsesList1(pCurDqLayer: &DqLayerState, iMbXy: i32) -> bool {
    pCurDqLayer.ref_pic_written[LIST_1]
        && u32::from_ne_bytes(*pCurDqLayer.ref_picture[LIST_1].get(iMbXy as usize)) != 0
}

pub(crate) fn deblock_mb_bands(
    pCurDqLayer: &DqLayerState,
    planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    pFilter: &mut SDeblockingFilter,
    iBoundryFlag: i32,
) {
    if planes[0].is_empty() {
        return;
    }
    let iMbXyIndex = pCurDqLayer.iMbXyIndex;
    let iCurMbType = meta.mb_type[iMbXyIndex as usize];

    let bBSlice = pFilter.eSliceType == EWelsSliceType::B_SLICE as i32;

    match iCurMbType {
        MB_TYPE_INTRA4x4 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA_PCM => {
            DeblockingIntraMb(pCurDqLayer, planes, pFilter, iBoundryFlag);
        }
        _ => {
            let mut nBS = [[0u32; 4]; 2];
            let pNnzTab = GetPNzc(pCurDqLayer, iMbXyIndex);
            let is_8x8 = *pCurDqLayer
                .grid
                .transform_size8x8_flag
                .get(iMbXyIndex as usize);
            let nr0 = nzc_row_u32(pNnzTab, 0);
            let nr1 = nzc_row_u32(pNnzTab, 1);
            let nr2 = nzc_row_u32(pNnzTab, 2);
            let nr3 = nzc_row_u32(pNnzTab, 3);
            let any_nzc = (nr0 | nr1 | nr2 | nr3) != 0;
            let all_coded = if any_nzc {
                if is_8x8 {
                    let top = nr0 | nr1;
                    let bot = nr2 | nr3;
                    (top & 0xFFFF) != 0
                        && (top >> 16) != 0
                        && (bot & 0xFFFF) != 0
                        && (bot >> 16) != 0
                } else {
                    !has_zero_byte(nr0)
                        && !has_zero_byte(nr1)
                        && !has_zero_byte(nr2)
                        && !has_zero_byte(nr3)
                }
            } else {
                false
            };

            if all_coded {
                if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
                    let uiMbType = meta.mb_type[(iMbXyIndex - 1) as usize];
                    nBS[0][0] = if IS_INTRA(uiMbType) {
                        0x04040404u32
                    } else {
                        0x02020202u32
                    };
                }
                if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
                    let uiMbType = meta.mb_type[(iMbXyIndex - pCurDqLayer.iMbWidth) as usize];
                    nBS[1][0] = if IS_INTRA(uiMbType) {
                        0x04040404u32
                    } else {
                        0x02020202u32
                    };
                }
                if is_8x8 {
                    nBS[0][2] = 0x02020202u32;
                    nBS[1][2] = 0x02020202u32;
                } else {
                    nBS[0][1] = 0x02020202u32;
                    nBS[0][2] = 0x02020202u32;
                    nBS[0][3] = 0x02020202u32;
                    nBS[1][1] = 0x02020202u32;
                    nBS[1][2] = 0x02020202u32;
                    nBS[1][3] = 0x02020202u32;
                }
            } else {
                let check_list1 = pCurDqLayer.ref_pic_written[LIST_1];

                if (iBoundryFlag & LEFT_FLAG_MASK) != 0 {
                    let iMbNb = iMbXyIndex - 1;
                    let uiMbType = meta.mb_type[iMbNb as usize];

                    // The left neighbour can belong to another slice, and 8.7.2.1's two-list
                    // derivation is the one to use whenever *either* macroblock uses two lists: a B
                    // neighbour of a P macroblock goes through the B routine too, while a B neighbour
                    // that predicts from list 0 alone stays on the one-list routine.
                    let val = if IS_INTRA(uiMbType) {
                        0x04040404u32
                    } else if bBSlice || (check_list1 && MbUsesList1(pCurDqLayer, iMbNb)) {
                        marginal_bs_b::<0>(pCurDqLayer, meta, iMbNb, iMbXyIndex)
                    } else {
                        marginal_bs_p::<0>(pCurDqLayer, meta, iMbNb, iMbXyIndex)
                    };
                    nBS[0][0] = val;
                }

                if (iBoundryFlag & TOP_FLAG_MASK) != 0 {
                    let iMbNb = iMbXyIndex - pCurDqLayer.iMbWidth;
                    let uiMbType = meta.mb_type[iMbNb as usize];

                    // As for the left edge above.
                    let val = if IS_INTRA(uiMbType) {
                        0x04040404u32
                    } else if bBSlice || (check_list1 && MbUsesList1(pCurDqLayer, iMbNb)) {
                        marginal_bs_b::<1>(pCurDqLayer, meta, iMbNb, iMbXyIndex)
                    } else {
                        marginal_bs_p::<1>(pCurDqLayer, meta, iMbNb, iMbXyIndex)
                    };
                    nBS[1][0] = val;
                }

                // The skip short-cut (all internal edges bS = 0) holds for P_Skip, one 16x16
                // partition with one motion vector, but not for B_Skip, whose four 8x8 quadrants
                // inherit direct motion that can differ per 8x8 or per 4x4; 8.7.2.1 derives bS from
                // that motion, so a B_Skip falls through to `DeblockingBSliceBSInsideMBNormal`.
                if IS_SKIP(iCurMbType) && !bBSlice {
                    // Internal edges remain zero.
                } else if IS_INTER_16x16(iCurMbType) {
                    if any_nzc {
                        if !is_8x8 {
                            DeblockingBSInsideMBAvsbase(pNnzTab, &mut nBS, 1);
                        } else {
                            DeblockingBSInsideMBAvsbase8x8(pNnzTab, &mut nBS, 1);
                        }
                    }
                } else if bBSlice {
                    DeblockingBSliceBSInsideMBNormal(
                        pFilter,
                        pCurDqLayer,
                        meta,
                        &mut nBS,
                        pNnzTab,
                        iMbXyIndex,
                    );
                } else {
                    DeblockingBSInsideMBNormal(
                        pFilter,
                        pCurDqLayer,
                        meta,
                        &mut nBS,
                        pNnzTab,
                        iMbXyIndex,
                    );
                }
            }

            DeblockingInterMb(pCurDqLayer, planes, pFilter, &nBS, iBoundryFlag);
        }
    }
}

// Slice-Level In-Loop Deblocking Filter Pipelines

#[inline(always)]
pub(crate) fn build_ref_tag_lut256(ref_tags: &[u8; MAX_DPB_COUNT]) -> [u8; 256] {
    let mut lut = [0u8; 256];
    lut[..MAX_DPB_COUNT].copy_from_slice(ref_tags);
    lut
}

#[inline(always)]
pub(crate) fn resolve_mb_ref_pics_lut256(
    ref_idx_mb: &[i8; MB_BLOCK4x4_NUM],
    lut: &[u8; 256],
) -> [u8; 4] {
    [
        lut[ref_idx_mb[0] as u8 as usize],
        lut[ref_idx_mb[2] as u8 as usize],
        lut[ref_idx_mb[8] as u8 as usize],
        lut[ref_idx_mb[10] as u8 as usize],
    ]
}

#[inline(always)]
pub(crate) fn record_mb_ref_pics_entry(
    is_p: bool,
    is_b: bool,
    clear_l0: bool,
    clear_l1: bool,
    ref_lut0: &[u8; 256],
    ref_lut1: &[u8; 256],
    pCurDqLayer: &mut DqLayerState,
    mb_type: u32,
    ref_idx0: &[i8; MB_BLOCK4x4_NUM],
    ref_idx1: &[i8; MB_BLOCK4x4_NUM],
    mb_xy: usize,
) {
    if is_b {
        if IS_INTRA(mb_type) {
            *pCurDqLayer.ref_picture[LIST_0].get_mut(mb_xy) = [0; 4];
            *pCurDqLayer.ref_picture[LIST_1].get_mut(mb_xy) = [0; 4];
        } else {
            let r0 = resolve_mb_ref_pics_lut256(ref_idx0, ref_lut0);
            let r1 = resolve_mb_ref_pics_lut256(ref_idx1, ref_lut1);
            *pCurDqLayer.ref_picture[LIST_0].get_mut(mb_xy) = r0;
            *pCurDqLayer.ref_picture[LIST_1].get_mut(mb_xy) = r1;
        }
    } else if is_p {
        let r0 = if IS_INTRA(mb_type) {
            [0; 4]
        } else {
            resolve_mb_ref_pics_lut256(ref_idx0, ref_lut0)
        };
        *pCurDqLayer.ref_picture[LIST_0].get_mut(mb_xy) = r0;
        if clear_l1 {
            *pCurDqLayer.ref_picture[LIST_1].get_mut(mb_xy) = [0; 4];
        }
    } else {
        if clear_l0 {
            *pCurDqLayer.ref_picture[LIST_0].get_mut(mb_xy) = [0; 4];
        }
        if clear_l1 {
            *pCurDqLayer.ref_picture[LIST_1].get_mut(mb_xy) = [0; 4];
        }
    }
}

#[inline(always)]
fn record_mb_ref_pics(
    is_p: bool,
    is_b: bool,
    clear_l0: bool,
    clear_l1: bool,
    ref_lut0: &[u8; 256],
    ref_lut1: &[u8; 256],
    pCurDqLayer: &mut DqLayerState,
    meta: &MbMetaRef<'_>,
    mb_xy: usize,
) {
    record_mb_ref_pics_entry(
        is_p,
        is_b,
        clear_l0,
        clear_l1,
        ref_lut0,
        ref_lut1,
        pCurDqLayer,
        meta.mb_type[mb_xy],
        &meta.ref_index[LIST_0][mb_xy],
        &meta.ref_index[LIST_1][mb_xy],
        mb_xy,
    );
}

#[inline(always)]
fn prepare_slice_ref_pic_state(
    eSliceType: u8,
    first_mb: i32,
    total_mb_in_slice: i32,
    total_mb_count: i32,
    pCurDqLayer: &mut DqLayerState,
) -> (bool, bool, bool, bool, bool) {
    let is_p = eSliceType == EWelsSliceType::P_SLICE as u8;
    let is_b = eSliceType == EWelsSliceType::B_SLICE as u8;
    let clear_l0 = !is_p && !is_b && pCurDqLayer.ref_pic_written[LIST_0];
    let clear_l1 = !is_b && pCurDqLayer.ref_pic_written[LIST_1];

    // Pure I-slice with no prior inter slice in this picture: intra MBs never read
    // `ref_picture`, so neither list needs clearing or writing.
    if !is_p && !is_b && !clear_l0 && !clear_l1 {
        return (is_p, is_b, clear_l0, clear_l1, false);
    }

    let dq_len = pCurDqLayer.ref_picture[LIST_0].as_slice().len();
    let covers_all = first_mb == 0
        && (total_mb_in_slice as usize) >= dq_len
        && dq_len <= total_mb_count as usize;

    // Lazily clear any stale handles from an earlier frame only when
    // this slice does not overwrite every macroblock slot of the list.
    if is_p || is_b {
        if !covers_all && pCurDqLayer.ref_pic_dirty[LIST_0] {
            pCurDqLayer.ref_picture[LIST_0].as_mut_slice().fill([0; 4]);
        }
        pCurDqLayer.ref_pic_dirty[LIST_0] = false;
        pCurDqLayer.ref_pic_written[LIST_0] = true;
    }
    if is_b {
        if !covers_all && pCurDqLayer.ref_pic_dirty[LIST_1] {
            pCurDqLayer.ref_picture[LIST_1].as_mut_slice().fill([0; 4]);
        }
        pCurDqLayer.ref_pic_dirty[LIST_1] = false;
        pCurDqLayer.ref_pic_written[LIST_1] = true;
    }

    (is_p, is_b, clear_l0, clear_l1, true)
}

/// `WelsRecordRefPicturesSlice` — `deblocking.cpp:1284`. Records, for every macroblock of the
/// slice just decoded, the reference picture each of its four 8x8 blocks predicts from,
/// resolved through the slice's deduplicated reference tags (8.7.2.1), walking the slice as
/// row deblocking does.
///
/// Called when deblocking is disabled, so a slice that does not filter its own edges still
/// leaves behind what a neighbouring slice reads across the boundary.
pub fn WelsRecordRefPicturesSlice(
    pCurDqLayer: &mut DqLayerState,
    meta: &MbMetaRef<'_>,
    ref_tags: &[[u8; MAX_DPB_COUNT]; LIST_A],
) {
    let iTotalMbCount = pCurDqLayer.iMbWidth.saturating_mul(pCurDqLayer.iMbHeight);
    let iTotalNumMb = pCurDqLayer.sLayerInfo.sSliceInLayer.iTotalMbInCurSlice;
    let mut iCountNumMb = 0i32;
    let mut iNextMbXyIndex = pCurDqLayer
        .sLayerInfo
        .sSliceInLayer
        .sSliceHeaderExt
        .sSliceHeader
        .iFirstMbInSlice;

    if iTotalNumMb <= 0 || iNextMbXyIndex < 0 || iNextMbXyIndex >= iTotalMbCount {
        return;
    }

    let eSliceType = pCurDqLayer.sLayerInfo.sSliceInLayer.eSliceType;

    let (is_p, is_b, clear_l0, clear_l1, need_record) = prepare_slice_ref_pic_state(
        eSliceType,
        iNextMbXyIndex,
        iTotalNumMb,
        iTotalMbCount,
        pCurDqLayer,
    );
    if !need_record {
        return;
    }

    let ref_lut0 = build_ref_tag_lut256(&ref_tags[LIST_0]);
    let ref_lut1 = build_ref_tag_lut256(&ref_tags[LIST_1]);

    loop {
        record_mb_ref_pics(
            is_p,
            is_b,
            clear_l0,
            clear_l1,
            &ref_lut0,
            &ref_lut1,
            pCurDqLayer,
            meta,
            iNextMbXyIndex as usize,
        );

        iCountNumMb += 1;
        if iCountNumMb >= iTotalNumMb {
            break;
        }

        iNextMbXyIndex += 1;
        if iNextMbXyIndex >= iTotalMbCount {
            break;
        }
    }
}

/// Expands reference border padding for a single macroblock row `mb_y` (`0..mb_h`)
/// across luma and chroma plane bands.
pub(crate) fn expand_mb_row_planes(
    planes: &mut [PlaneBandMut<'_>; 3],
    mb_y: usize,
    mb_h: usize,
    pic_w: usize,
    pic_h: usize,
) {
    if !planes[0].is_empty() {
        expand_mb_row(
            &mut planes[0],
            mb_y,
            mb_h,
            pic_w,
            pic_h,
            PAD_LUMA,
            ROW_PX_LUMA,
        );
    }
    let cw = pic_w >> 1;
    let ch = pic_h >> 1;
    if !planes[1].is_empty() {
        expand_mb_row(
            &mut planes[1],
            mb_y,
            mb_h,
            cw,
            ch,
            PAD_CHROMA,
            ROW_PX_CHROMA,
        );
    }
    if !planes[2].is_empty() {
        expand_mb_row(
            &mut planes[2],
            mb_y,
            mb_h,
            cw,
            ch,
            PAD_CHROMA,
            ROW_PX_CHROMA,
        );
    }
}

/// Deblocks all macroblocks in row `mb_y` (`0..dq.iMbHeight`) using each MB's
/// recorded slice parameters (`dq.row_state.mb_slice_idx` -> `slice_params`).
pub(crate) fn deblock_mb_row_bands(
    dq: &mut DqLayerState,
    planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
    mb_y: usize,
) {
    let mb_w = dq.iMbWidth as usize;
    if mb_w == 0
        || mb_y >= dq.iMbHeight as usize
        || dq.row_state.slice_params.is_empty()
        || planes[0].is_empty()
    {
        return;
    }
    let (saved_xy, saved_x, saved_y) = (dq.iMbXyIndex, dq.iMbX, dq.iMbY);
    let row_base = mb_y * mb_w;
    let mut last_slice_idx: Option<u16> = None;
    let mut cur_params = SliceDeblockParams::default();
    let mut filter = SDeblockingFilter::default();

    for mb_x in 0..mb_w {
        let mb_xy = row_base + mb_x;
        let slice_idx = *dq.row_state.mb_slice_idx.get(mb_xy);
        if last_slice_idx != Some(slice_idx) {
            let Some(&params) = dq.row_state.slice_params.get(slice_idx as usize) else {
                continue;
            };
            cur_params = params;
            filter.eSliceType = params.slice_type as i32;
            filter.iSliceAlphaC0Offset = params.alpha_offset;
            filter.iSliceBetaOffset = params.beta_offset;
            last_slice_idx = Some(slice_idx);
        }
        if cur_params.filter_idc != 0 && cur_params.filter_idc != 2 {
            continue;
        }
        dq.iMbX = mb_x as i32;
        dq.iMbY = mb_y as i32;
        dq.iMbXyIndex = mb_xy as i32;
        let boundary_flag = DeblockingAvailableNoInterlayer(dq, cur_params.filter_idc as i32);
        deblock_mb_bands(dq, planes, meta, &mut filter, boundary_flag);
    }

    dq.iMbXyIndex = saved_xy;
    dq.iMbX = saved_x;
    dq.iMbY = saved_y;
}

/// Deblocks all remaining un-deblocked macroblocks in the frame whose
/// `mb_correctly_decoded_flag` is `true` (tail rows and MBs after slice gaps).
///
/// Idempotent once `dq.row_state.deblocked_rows >= dq.iMbHeight`.
pub(crate) fn finalize_frame_deblocking_bands(
    dq: &mut DqLayerState,
    planes: &mut [PlaneBandMut<'_>; 3],
    meta: &MbMetaRef<'_>,
) {
    let mb_w = dq.iMbWidth as usize;
    let mb_h = dq.iMbHeight as usize;
    let total_mbs = mb_w.saturating_mul(mb_h);
    if total_mbs == 0 || dq.row_state.deblocked_rows >= mb_h || planes[0].is_empty() {
        return;
    }
    let start_mb = (dq.row_state.deblocked_rows * mb_w).min(total_mbs);
    let (saved_xy, saved_x, saved_y) = (dq.iMbXyIndex, dq.iMbX, dq.iMbY);
    let mut last_slice_idx: Option<u16> = None;
    let mut cur_params = SliceDeblockParams::default();
    let mut filter = SDeblockingFilter::default();

    for mb_xy in start_mb..total_mbs {
        if !*dq.grid.mb_correctly_decoded_flag.get(mb_xy) {
            continue;
        }
        let slice_idx = *dq.row_state.mb_slice_idx.get(mb_xy);
        if last_slice_idx != Some(slice_idx) {
            let Some(&params) = dq.row_state.slice_params.get(slice_idx as usize) else {
                continue;
            };
            cur_params = params;
            filter.eSliceType = params.slice_type as i32;
            filter.iSliceAlphaC0Offset = params.alpha_offset;
            filter.iSliceBetaOffset = params.beta_offset;
            last_slice_idx = Some(slice_idx);
        }
        if cur_params.filter_idc != 0 && cur_params.filter_idc != 2 {
            continue;
        }
        dq.iMbX = (mb_xy % mb_w) as i32;
        dq.iMbY = (mb_xy / mb_w) as i32;
        dq.iMbXyIndex = mb_xy as i32;
        let boundary_flag = DeblockingAvailableNoInterlayer(dq, cur_params.filter_idc as i32);
        deblock_mb_bands(dq, planes, meta, &mut filter, boundary_flag);
    }

    dq.iMbXyIndex = saved_xy;
    dq.iMbX = saved_x;
    dq.iMbY = saved_y;
    dq.row_state.deblocked_rows = mb_h;
}

#[cfg(test)]
mod tests {
    use super::*;

    // Boundary strength is decided by reference-picture identity, never by picture order
    // count; the two differ when the DPB holds two distinct pictures with a duplicate POC (an
    // IDR resets the POC counter, as does MMCO 5). Each test below holds the MVs equal and
    // varies only the reference.

    /// Two distinct non-zero reference tags.
    fn two_refs() -> (u8, u8) {
        (1, 2)
    }

    /// Two different references read as boundary strength 1 even though every
    /// motion vector agrees; one reference against itself falls through to the MVs.
    #[test]
    fn p3_mb_bs_mv_separates_distinct_references() {
        let (a, b) = two_refs();
        let none = 0u8;
        let zero_mv = [[0i16; 2]; 4];

        let got = bs_edge_p_4(
            0,
            pack_bs4(a, a, none, a),
            pack_bs4(b, a, none, none),
            &zero_mv,
            &zero_mv,
        );
        assert_eq!(
            got,
            pack_bs4(1, 0, 0, 1),
            "distinct slots (and slot vs None) yield bS=1; matching slots (or None vs None) yield bS=0"
        );
    }

    /// The same property on the 8x8 interior-edge packing (`[v2_top, v2_bot, h2_left, h2_right]`).
    #[test]
    fn p3_smb_edge_mv_separates_distinct_references() {
        let (a, b) = two_refs();
        let zero_mv = [[0i16; 2]; 4];

        let mut r = [a; 4];
        let same = bs_edge_p_4(
            0,
            pack_bs4(r[1], r[3], r[2], r[3]),
            pack_bs4(r[0], r[2], r[0], r[1]),
            &zero_mv,
            &zero_mv,
        );
        assert_eq!(same, 0, "one slot, equal MVs");

        r[1] = b;
        let split = bs_edge_p_4(
            0,
            pack_bs4(r[1], r[3], r[2], r[3]),
            pack_bs4(r[0], r[2], r[0], r[1]),
            &zero_mv,
            &zero_mv,
        );
        assert_eq!(
            split,
            pack_bs4(1, 0, 0, 1),
            "a second slot in quadrant 1 triggers v2_top and h2_right"
        );
    }

    /// B-slice edge: `bs_edge_b_4` distinguishes identical L0/L1 slots (where crossed MV
    /// agreement clears bS) from distinct L0/L1 slots (where straight MV mismatch yields bS=1).
    #[test]
    fn p3_on_mb_bs_arm_selection_is_by_identity() {
        let (a, b) = two_refs();
        // Straight comparisons (l0 vs l0, l1 vs l1) exceed the 4-quarter-pel threshold,
        // crossed ones (l0 vs l1) do not.
        let p0 = [[64, 0]; 4];
        let q0 = [[0, 0]; 4];
        let p1 = [[0, 0]; 4];
        let q1 = [[64, 0]; 4];

        // Lane 0: (a,a,a,a) -> 0 (same slot everywhere; crossed MVs match)
        // Lane 1: (a,a,b,b) -> 1 (distinct L0/L1; straight MVs differ)
        // Lane 2: (a,b,b,a) -> 0 (crossed refs; crossed MVs match)
        // Lane 3: (a,b,a,a) -> 1 (ref mismatch on both straight and crossed)
        let got = bs_edge_b_4(
            0,
            pack_bs4(a, a, a, a),
            pack_bs4(a, a, b, b),
            pack_bs4(a, b, b, a),
            pack_bs4(a, b, a, a),
            &p0,
            &q0,
            &p1,
            &q1,
        );
        assert_eq!(got, pack_bs4(0, 1, 0, 1));
    }

    /// `DeblockingBSInsideMBAvsbase` normalizes raw `TotalCoeff` counts (0..=16,
    /// not clamped to 0/1) to `0` or `1 << shift` without cross-lane carry.
    #[test]
    fn bs_inside_mb_avsbase_handles_unclamped_nzc() {
        let samples: [[i8; 24]; 4] = [
            [0; 24],
            [
                0, 1, 2, 3, 4, 8, 15, 16, 0, 16, 0, 1, 12, 0, 7, 64, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
            [
                16, 0, 127, 0, 0, -1, 0, 2, 5, 0, 0, 16, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
            [
                2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0,
            ],
        ];
        for shift in [0i32, 1i32] {
            let nz_bs = 1u8 << (shift as u32);
            let bs = |a: i8, b: i8| if (a | b) != 0 { nz_bs } else { 0 };
            for nzc in &samples {
                let mut got = [[0xAAu32; 4]; 2];
                DeblockingBSInsideMBAvsbase(nzc, &mut got, shift);
                let expected_v1 = pack_bs4(
                    bs(nzc[0], nzc[1]),
                    bs(nzc[4], nzc[5]),
                    bs(nzc[8], nzc[9]),
                    bs(nzc[12], nzc[13]),
                );
                let expected_v2 = pack_bs4(
                    bs(nzc[1], nzc[2]),
                    bs(nzc[5], nzc[6]),
                    bs(nzc[9], nzc[10]),
                    bs(nzc[13], nzc[14]),
                );
                let expected_v3 = pack_bs4(
                    bs(nzc[2], nzc[3]),
                    bs(nzc[6], nzc[7]),
                    bs(nzc[10], nzc[11]),
                    bs(nzc[14], nzc[15]),
                );
                let expected_h1 = pack_bs4(
                    bs(nzc[0], nzc[4]),
                    bs(nzc[1], nzc[5]),
                    bs(nzc[2], nzc[6]),
                    bs(nzc[3], nzc[7]),
                );
                let expected_h2 = pack_bs4(
                    bs(nzc[4], nzc[8]),
                    bs(nzc[5], nzc[9]),
                    bs(nzc[6], nzc[10]),
                    bs(nzc[7], nzc[11]),
                );
                let expected_h3 = pack_bs4(
                    bs(nzc[8], nzc[12]),
                    bs(nzc[9], nzc[13]),
                    bs(nzc[10], nzc[14]),
                    bs(nzc[11], nzc[15]),
                );
                assert_eq!(got[0][1], expected_v1);
                assert_eq!(got[0][2], expected_v2);
                assert_eq!(got[0][3], expected_v3);
                assert_eq!(got[1][1], expected_h1);
                assert_eq!(got[1][2], expected_h2);
                assert_eq!(got[1][3], expected_h3);
            }
        }
    }
}
