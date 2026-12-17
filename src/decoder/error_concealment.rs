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

//! # OpenH264 Decoder: Error Concealment Engine
//!
//! Spatial and temporal error concealment (full frame copy, collocated slice
//! macroblock copy, and motion-compensated vector extrapolation) to keep video
//! decodable across packet loss.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::decoder::frame_job::EcSnapshot;
use crate::decoder::progressive_pic::{PicReader, PicWriter, ProgressivePic};
use crate::safe::plane::{PlaneBand, PlaneBandMut};

// ============================================================================
// Constants and Error Concealment Modes
// ============================================================================

/// Error concealment method selector enumeration (`ERROR_CON_IDC`).
pub use crate::api::codec_api::ERROR_CON_IDC;

// Error status bitmask flags
use crate::decoder::error_code::{dsBitstreamError, dsDataErrorConcealed};

// Macroblock type flags
use crate::common::wels_common_defs::{
    MB_TYPE_8x8, MB_TYPE_8x8_REF0, MB_TYPE_8x16, MB_TYPE_16x8, MB_TYPE_16x16, MB_TYPE_INTER,
    MB_TYPE_INTRA16x16, MB_TYPE_SKIP,
};

// Sub-Macroblock types
pub const SUB_MB_TYPE_8x8: u32 = 0x00000001;
pub const SUB_MB_TYPE_8x4: u32 = 0x00000002;
pub const SUB_MB_TYPE_4x8: u32 = 0x00000004;
pub const SUB_MB_TYPE_4x4: u32 = 0x00000008;

// Helper Macros
#[inline]
pub fn IS_INTER(mb_type: u32) -> bool {
    (mb_type & MB_TYPE_INTER) != 0
}

#[inline]
pub fn WELS_MAX<T: Ord>(x: T, y: T) -> T {
    std::cmp::max(x, y)
}

#[inline]
pub fn WELS_MIN<T: Ord>(x: T, y: T) -> T {
    std::cmp::min(x, y)
}

// ============================================================================
// Function Pointer Types & Helper Structs
// ============================================================================

/// Availability of the copy kernels used by concealment.
#[derive(Debug, Copy, Clone)]
pub struct SCopyFunc {
    pub bInstalled: bool,
}

impl SCopyFunc {
    /// The zeroed state, `bInstalled: false`. [`Default`] is the installed table.
    pub fn memset_zero() -> Self {
        Self { bInstalled: false }
    }
}

impl Default for SCopyFunc {
    fn default() -> Self {
        Self { bInstalled: true }
    }
}

pub use crate::common::copy_mb::{copy_8x8, copy_16x16};

// ============================================================================
// Core Decoder Context Structs
// ============================================================================

pub use crate::decoder::decoder_context::SWelsDecoderContext;
pub use crate::decoder::decoder_core::DqLayerState;

// ============================================================================
// Core Error Concealment Functions
// ============================================================================

/// Enables error concealment copy dispatch (`sCopyFunc.bInstalled`) and resets freeze output flag.
pub extern "C" fn InitErrorCon(pCtx: &mut SWelsDecoderContext) {
    let ec_mode = pCtx.pParam.eEcActiveIdc;
    if ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
    {
        if ec_mode != ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE
            && ec_mode != ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
        {
            pCtx.bFreezeOutput = false;
        }

        pCtx.sCopyFunc.bInstalled = true;
    }
}

/// Evaluates if error concealment is required by inspecting the macroblock decoding flags.
pub(crate) fn need_error_con(dq: &DqLayerState, mb_w: usize, mb_h: usize) -> bool {
    let sps_mb_num = mb_w.saturating_mul(mb_h);
    let decoded_flags = dq.grid.mb_correctly_decoded_flag.as_slice();
    let grid_len = decoded_flags.len();
    let layer_mb_num = if dq.iMbWidth > 0 && dq.iMbHeight > 0 {
        (dq.iMbWidth as usize).saturating_mul(dq.iMbHeight as usize)
    } else {
        grid_len
    };
    let avail_mb_num = grid_len.min(layer_mb_num);
    if sps_mb_num > avail_mb_num {
        return true;
    }

    decoded_flags[..sps_mb_num].iter().any(|&decoded| !decoded)
}

#[inline]
pub(crate) fn get_ec_pic_width_px(pic: &ProgressivePic, sps_mb_width: i32) -> i32 {
    if pic.width_px() > 0 {
        pic.width_px()
    } else {
        sps_mb_width << 4
    }
}

#[inline]
pub(crate) fn get_ec_pic_height_px(pic: &ProgressivePic, sps_mb_height: i32) -> i32 {
    if pic.height_px() > 0 {
        pic.height_px()
    } else {
        sps_mb_height << 4
    }
}

#[inline]
fn bound_ec_mb_dims(
    sps_mb_width: usize,
    sps_mb_height: usize,
    layer: &DqLayerState,
    pic: &ProgressivePic,
) -> (usize, usize) {
    let mut mb_width = sps_mb_width.min(layer.grid.dims().mb_width());
    let mut mb_height = sps_mb_height.min(layer.grid.dims().mb_height());
    if layer.iMbWidth > 0 {
        mb_width = mb_width.min(layer.iMbWidth as usize);
    }
    if layer.iMbHeight > 0 {
        mb_height = mb_height.min(layer.iMbHeight as usize);
    }
    if pic.width_px() > 0 {
        mb_width = mb_width.min((pic.width_px() as usize) >> 4);
    }
    if pic.height_px() > 0 {
        mb_height = mb_height.min((pic.height_px() as usize) >> 4);
    }
    let (yw, yh) = pic.plane_dims(0);
    if yw > 0 && yh > 0 {
        mb_width = mb_width.min(yw >> 4);
        mb_height = mb_height.min(yh >> 4);
    }
    for i in 1..3usize {
        let (uw, uh) = pic.plane_dims(i);
        if uw > 0 && uh > 0 {
            mb_width = mb_width.min(uw >> 3);
            mb_height = mb_height.min(uh >> 3);
        }
    }
    (mb_width, mb_height)
}

#[inline]
pub(crate) fn is_ec_ref_pic_compatible(
    dst: &ProgressivePic,
    src: &ProgressivePic,
    sps_mb_width: i32,
    sps_mb_height: i32,
) -> bool {
    let dst_w = get_ec_pic_width_px(dst, sps_mb_width);
    let dst_h = get_ec_pic_height_px(dst, sps_mb_height);
    let src_w = get_ec_pic_width_px(src, sps_mb_width);
    let src_h = get_ec_pic_height_px(src, sps_mb_height);

    if dst_w != src_w || dst_h != src_h {
        return false;
    }

    for i in 0..3 {
        let (dw, dh) = dst.plane_dims(i);
        let (sw, sh) = src.plane_dims(i);
        if (dw > 0 || dh > 0) && (sw < dw || sh < dh) {
            return false;
        }
    }

    src.linesize(0) >= dst.linesize(0)
        && src.linesize(1) >= dst.linesize(1)
        && src.linesize(2) >= dst.linesize(2)
}

/// Performs full-frame error concealment by copying pixel planes from the previous reference picture.
pub(crate) fn do_error_con_frame_copy(
    pDec: &mut PicWriter,
    ec: &EcSnapshot,
    mb_w: usize,
    mb_h: usize,
    mb_eced_num: &mut i32,
) {
    let dst_pic = pDec.pic();
    let ec_mb_width = if dst_pic.width_px() > 0 {
        mb_w.min((dst_pic.width_px() as usize) >> 4)
    } else {
        mb_w
    };
    let ec_mb_height = if dst_pic.height_px() > 0 {
        mb_h.min((dst_pic.height_px() as usize) >> 4)
    } else {
        mb_h
    };
    *mb_eced_num = ec_mb_width.saturating_mul(ec_mb_height) as i32;

    let mut src = ec.prev_pic.as_ref().map(|(r, _)| r);
    if ec.ec_mode == ERROR_CON_IDC::ERROR_CON_FRAME_COPY && ec.cur_idr_flag {
        src = None;
    }

    if let Some(r) = src {
        if pDec.same_pic(r) {
            return;
        }
        if !is_ec_ref_pic_compatible(pDec.pic(), r.pic(), mb_w as i32, mb_h as i32)
            || r.wait_complete().is_err()
        {
            src = None;
        }
    }

    if let Some(r) = src {
        if !pDec.copy_active_planes_from(r) {
            pDec.fill_active_planes(128);
        }
    } else {
        pDec.fill_active_planes(128);
    }
    if pDec.published_rows() == 0 {
        pDec.fill_all_mb_type(MB_TYPE_INTRA16x16);
    }
}

/// Resets macroblock types on unpublished concealed macroblocks so stale inter
/// metadata from recycled pool slots cannot pollute future colocated reads.
fn clear_concealed_mb_types(
    pDec: &mut PicWriter,
    decoded_flags: &[bool],
    iMbWidth: usize,
    iMbHeight: usize,
    published_rows: usize,
) {
    let min_mb_xy = published_rows * pDec.pic().mb_dims().mb_width();
    let total_pic_mbs = pDec.pic().mb_dims().count();
    for iMbY in published_rows..iMbHeight {
        for iMbX in 0..iMbWidth {
            let iMbXyIndex = iMbY * iMbWidth + iMbX;
            if iMbXyIndex >= min_mb_xy
                && iMbXyIndex < total_pic_mbs
                && !decoded_flags.get(iMbXyIndex).copied().unwrap_or(false)
            {
                *pDec.mb_type_mut(iMbXyIndex) = MB_TYPE_INTRA16x16;
            }
        }
    }
}

/// Performs macroblock-level error concealment by copying collocated undamaged macroblocks.
pub(crate) fn do_error_con_slice_copy(
    dq: &DqLayerState,
    pDec: &mut PicWriter,
    ec: &EcSnapshot,
    mb_w: usize,
    mb_h: usize,
    mb_eced_num: &mut i32,
) {
    let (iMbWidth, iMbHeight) = bound_ec_mb_dims(mb_w, mb_h, dq, pDec.pic());
    let mut src = ec.prev_pic.as_ref().map(|(r, _)| r);

    if ec.ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY && ec.cur_idr_flag {
        src = None;
    }

    if let Some(r) = src {
        // Self-copy returns before the loop, so `mb_eced_num` stays untouched; an empty
        // source instead conceals and counts every macroblock.
        if pDec.same_pic(r) {
            return;
        }
        if !is_ec_ref_pic_compatible(pDec.pic(), r.pic(), iMbWidth as i32, iMbHeight as i32)
            || r.wait_complete().is_err()
        {
            src = None;
        }
    }

    let src_bands = src.and_then(|r| r.finalized_plane_bands());
    let installed = ec.copy_installed;
    let has_src = src.is_some();
    let decoded_flags = dq.grid.mb_correctly_decoded_flag.as_slice();
    let published_rows = pDec.published_rows();
    let mut dst_bands = pDec.tail_planes_mut();

    for iMbY in 0..iMbHeight {
        for iMbX in 0..iMbWidth {
            let iMbXyIndex = iMbY * iMbWidth + iMbX;
            if decoded_flags.get(iMbXyIndex).copied().unwrap_or(false) {
                continue;
            }
            *mb_eced_num += 1;
            if iMbY < published_rows {
                continue;
            }
            if has_src {
                if installed && let Some(ref sb) = src_bands {
                    for (plane, size) in [(0usize, 16isize), (1, 8), (2, 8)] {
                        if sb[plane].is_empty() || dst_bands[plane].is_empty() {
                            continue;
                        }
                        let (x, y) = ((iMbX as isize) * size, (iMbY as isize) * size);
                        let src_cur = sb[plane].cursor(x, y);
                        let mut dst_cur = dst_bands[plane].cursor_mut(x, y);
                        if plane == 0 {
                            copy_16x16(&src_cur, &mut dst_cur);
                        } else {
                            copy_8x8(&src_cur, &mut dst_cur);
                        }
                    }
                }
            } else {
                for (plane, size) in [(0usize, 16isize), (1, 8), (2, 8)] {
                    if dst_bands[plane].is_empty() {
                        continue;
                    }
                    let (x, y) = ((iMbX as isize) * size, (iMbY as isize) * size);
                    let mut cur = dst_bands[plane].cursor_mut(x, y);
                    for r in 0..size {
                        cur.row_mut(r, 0, size as usize).fill(128);
                    }
                }
            }
        }
    }
    drop(dst_bands);
    clear_concealed_mb_types(pDec, decoded_flags, iMbWidth, iMbHeight, published_rows);
}

/// Fallback motion compensation handler for macroblock reconstruction.
#[inline]
fn base_mc_bands(
    copy_installed: bool,
    src: &[PlaneBand<'_>; 3],
    dst: &mut [PlaneBandMut<'_>; 3],
    iXOffset: i32,
    iYOffset: i32,
    iMVs: [i16; 2],
) {
    let iFullMVx = (iXOffset << 2) + (iMVs[0] as i32);
    let iFullMVy = (iYOffset << 2) + (iMVs[1] as i32);

    // Source sample coordinates: the full MV shifted by two for luma, three for
    // chroma.
    let (sx_l, sy_l) = ((iFullMVx >> 2) as isize, (iFullMVy >> 2) as isize);
    let (sx_c, sy_c) = ((iFullMVx >> 3) as isize, (iFullMVy >> 3) as isize);
    let (dx_l, dy_l) = (iXOffset as isize, iYOffset as isize);
    let (dx_c, dy_c) = ((iXOffset >> 1) as isize, (iYOffset >> 1) as isize);

    if !copy_installed {
        return;
    }
    // Unallocated planes are skipped; a cursor over an empty band panics.
    if src[0].is_empty() || dst[0].is_empty() {
        return;
    }
    copy_16x16(
        &src[0].cursor(sx_l, sy_l),
        &mut dst[0].cursor_mut(dx_l, dy_l),
    );
    for i in 1..3usize {
        if src[i].is_empty() || dst[i].is_empty() {
            continue;
        }
        copy_8x8(
            &src[i].cursor(sx_c, sy_c),
            &mut dst[i].cursor_mut(dx_c, dy_c),
        );
    }
}

/// Applies motion-compensated error concealment for a single lost macroblock.
#[allow(clippy::too_many_arguments)]
fn do_mb_ec_mv_copy(
    ec: &EcSnapshot,
    ec_mv0: [i32; 2],
    ec_ref0: Option<&(PicReader, i32)>,
    src_bands: &[PlaneBand<'_>; 3],
    src_reader: &PicReader,
    src_poc: i32,
    dst_bands: &mut [PlaneBandMut<'_>; 3],
    iMbX: i32,
    iMbY: i32,
    iPicWidth: i32,
    iPicHeight: i32,
) {
    let mut iMVs = [0i16; 2];
    let iMbXInPix = iMbX << 4;
    let iMbYInPix = iMbY << 4;
    let iCurrPoc = ec.cur_frame_poc;

    let Some((ec_ref_reader, ec_ref_poc)) = ec_ref0 else {
        // Zero-motion copy: source and destination at the same macroblock.
        base_mc_bands(
            ec.copy_installed,
            src_bands,
            dst_bands,
            iMbXInPix,
            iMbYInPix,
            [0, 0],
        );
        return;
    };

    if ec.cur_idr_flag {
        base_mc_bands(
            ec.copy_installed,
            src_bands,
            dst_bands,
            iMbXInPix,
            iMbYInPix,
            [0, 0],
        );
        return;
    }

    if ec_ref_reader.same_pic(src_reader) {
        iMVs[0] = ec_mv0[0] as i16;
        iMVs[1] = ec_mv0[1] as i16;
    } else {
        let iScale0 = (*ec_ref_poc as i64) - (iCurrPoc as i64);
        let iScale1 = (src_poc as i64) - (iCurrPoc as i64);
        iMVs[0] = if iScale0 == 0 {
            0
        } else {
            ((ec_mv0[0] as i64) * iScale1 / iScale0) as i16
        };
        iMVs[1] = if iScale0 == 0 {
            0
        } else {
            ((ec_mv0[1] as i64) * iScale1 / iScale0) as i16
        };
    }

    let mut iFullMVx = (iMbXInPix << 2) + (iMVs[0] as i32);
    let mut iFullMVy = (iMbYInPix << 2) + (iMVs[1] as i32);

    let mut iPicWidthLeftLimit = 0;
    let mut iPicHeightTopLimit = 0;
    let mut iPicWidthRightLimit = iPicWidth;
    let mut iPicHeightBottomLimit = iPicHeight;

    if let Some(crop) = ec.frame_crop {
        iPicWidthLeftLimit = crop.iLeftOffset * 2;
        iPicWidthRightLimit = iPicWidth - crop.iRightOffset * 2;
        iPicHeightTopLimit = crop.iTopOffset * 2;
        iPicHeightBottomLimit = iPicHeight - crop.iTopOffset * 2;
    }

    let iMinLeftOffset = (iPicWidthLeftLimit + 2) * 4;
    let iMaxRightOffset = (iPicWidthRightLimit - 18) * 4;
    let iMinTopOffset = (iPicHeightTopLimit + 2) * 4;
    let iMaxBottomOffset = (iPicHeightBottomLimit - 18) * 4;

    if iFullMVx < iMinLeftOffset {
        iFullMVx = (iFullMVx >> 2) * 4;
        iFullMVx = WELS_MAX(iPicWidthLeftLimit, iFullMVx);
    } else if iFullMVx > iMaxRightOffset {
        iFullMVx = (iFullMVx >> 2) * 4;
        iFullMVx = WELS_MIN((iPicWidthRightLimit - 16) * 4, iFullMVx);
    }

    if iFullMVy < iMinTopOffset {
        iFullMVy = (iFullMVy >> 2) * 4;
        iFullMVy = WELS_MAX(iPicHeightTopLimit, iFullMVy);
    } else if iFullMVy > iMaxBottomOffset {
        iFullMVy = (iFullMVy >> 2) * 4;
        iFullMVy = WELS_MIN((iPicHeightBottomLimit - 16) * 4, iFullMVy);
    }

    iFullMVx = iFullMVx.clamp(0, (iPicWidth - 16).max(0) * 4);
    iFullMVy = iFullMVy.clamp(0, (iPicHeight - 16).max(0) * 4);

    iMVs[0] = (iFullMVx - (iMbXInPix << 2)) as i16;
    iMVs[1] = (iFullMVy - (iMbYInPix << 2)) as i16;

    base_mc_bands(
        ec.copy_installed,
        src_bands,
        dst_bands,
        iMbXInPix,
        iMbYInPix,
        iMVs,
    );
}

/// Gathers motion vector statistics from correctly decoded macroblocks in the current picture.
pub(crate) fn get_avail_info_from_correct_mb(
    dq: &DqLayerState,
    pDec: &PicWriter,
    mb_w: usize,
    mb_h: usize,
    ec_mvs: &mut [[i64; 2]; 16],
    ec_ref_idx_map: &mut [Option<usize>; 16],
) {
    let (iMbWidth, iMbHeight) = bound_ec_mb_dims(mb_w, mb_h, dq, pDec.pic());
    let mut iInterMbCorrectNum = [0i64; 16];

    for r in 0..16 {
        ec_mvs[r] = [0, 0];
        ec_ref_idx_map[r] = None;
    }

    let decoded_flags = dq.grid.mb_correctly_decoded_flag.as_slice();
    let sub_mb_types = dq.grid.sub_mb_type.as_slice();
    let meta = pDec.all_mb_meta();
    let mb_types = meta.mb_type;
    let ref_indices = meta.ref_index[0];
    let mvs = meta.mv[0];

    for iMbY in 0..iMbHeight {
        for iMbX in 0..iMbWidth {
            let iMbXyIndex = iMbY * iMbWidth + iMbX;
            if decoded_flags.get(iMbXyIndex).copied().unwrap_or(false)
                && let Some(&iMBType) = mb_types.get(iMbXyIndex)
                && IS_INTER(iMBType)
            {
                match iMBType {
                    MB_TYPE_SKIP | MB_TYPE_16x16 => {
                        if let (Some(&ref_row), Some(&mv_row)) =
                            (ref_indices.get(iMbXyIndex), mvs.get(iMbXyIndex))
                        {
                            let iRefIdx = ref_row[0] as usize;
                            if iRefIdx < 16 {
                                let mv = mv_row[0];
                                ec_mvs[iRefIdx][0] += mv[0] as i64;
                                ec_mvs[iRefIdx][1] += mv[1] as i64;
                                ec_ref_idx_map[iRefIdx] = Some(iRefIdx);
                                iInterMbCorrectNum[iRefIdx] += 1;
                            }
                        }
                    }
                    MB_TYPE_16x8 => {
                        if let (Some(&ref_row), Some(&mv_row)) =
                            (ref_indices.get(iMbXyIndex), mvs.get(iMbXyIndex))
                        {
                            let mut iRefIdx = ref_row[0] as usize;
                            if iRefIdx < 16 {
                                let mv0 = mv_row[0];
                                ec_mvs[iRefIdx][0] += mv0[0] as i64;
                                ec_mvs[iRefIdx][1] += mv0[1] as i64;
                                ec_ref_idx_map[iRefIdx] = Some(iRefIdx);
                                iInterMbCorrectNum[iRefIdx] += 1;
                            }
                            iRefIdx = ref_row[8] as usize;
                            if iRefIdx < 16 {
                                let mv8 = mv_row[8];
                                ec_mvs[iRefIdx][0] += mv8[0] as i64;
                                ec_mvs[iRefIdx][1] += mv8[1] as i64;
                                ec_ref_idx_map[iRefIdx] = Some(iRefIdx);
                                iInterMbCorrectNum[iRefIdx] += 1;
                            }
                        }
                    }
                    MB_TYPE_8x16 => {
                        if let (Some(&ref_row), Some(&mv_row)) =
                            (ref_indices.get(iMbXyIndex), mvs.get(iMbXyIndex))
                        {
                            let mut iRefIdx = ref_row[0] as usize;
                            if iRefIdx < 16 {
                                let mv0 = mv_row[0];
                                ec_mvs[iRefIdx][0] += mv0[0] as i64;
                                ec_mvs[iRefIdx][1] += mv0[1] as i64;
                                ec_ref_idx_map[iRefIdx] = Some(iRefIdx);
                                iInterMbCorrectNum[iRefIdx] += 1;
                            }
                            iRefIdx = ref_row[2] as usize;
                            if iRefIdx < 16 {
                                let mv2 = mv_row[2];
                                ec_mvs[iRefIdx][0] += mv2[0] as i64;
                                ec_mvs[iRefIdx][1] += mv2[1] as i64;
                                ec_ref_idx_map[iRefIdx] = Some(iRefIdx);
                                iInterMbCorrectNum[iRefIdx] += 1;
                            }
                        }
                    }
                    MB_TYPE_8x8 | MB_TYPE_8x8_REF0 => {
                        if let (Some(&sub_types), Some(&ref_row), Some(&mv_row)) = (
                            sub_mb_types.get(iMbXyIndex),
                            ref_indices.get(iMbXyIndex),
                            mvs.get(iMbXyIndex),
                        ) {
                            for i in 0..4 {
                                let iSubMBType = sub_types[i];
                                let iIIdx = ((i >> 1) << 3) + ((i & 1) << 1);
                                let iRefIdx = ref_row[iIIdx] as usize;
                                if iRefIdx < 16 {
                                    ec_ref_idx_map[iRefIdx] = Some(iRefIdx);
                                    match iSubMBType {
                                        SUB_MB_TYPE_8x8 => {
                                            let mv = mv_row[iIIdx];
                                            ec_mvs[iRefIdx][0] += mv[0] as i64;
                                            ec_mvs[iRefIdx][1] += mv[1] as i64;
                                            iInterMbCorrectNum[iRefIdx] += 1;
                                        }
                                        SUB_MB_TYPE_8x4 => {
                                            let mv0 = mv_row[iIIdx];
                                            let mv4 = mv_row[iIIdx + 4];
                                            ec_mvs[iRefIdx][0] += (mv0[0] as i64) + (mv4[0] as i64);
                                            ec_mvs[iRefIdx][1] += (mv0[1] as i64) + (mv4[1] as i64);
                                            iInterMbCorrectNum[iRefIdx] += 2;
                                        }
                                        SUB_MB_TYPE_4x8 => {
                                            let mv0 = mv_row[iIIdx];
                                            let mv1 = mv_row[iIIdx + 1];
                                            ec_mvs[iRefIdx][0] += (mv0[0] as i64) + (mv1[0] as i64);
                                            ec_mvs[iRefIdx][1] += (mv0[1] as i64) + (mv1[1] as i64);
                                            iInterMbCorrectNum[iRefIdx] += 2;
                                        }
                                        SUB_MB_TYPE_4x4 => {
                                            for j in 0..4 {
                                                let iJIdx = ((j >> 1) << 2) + (j & 1);
                                                let mv = mv_row[iIIdx + iJIdx];
                                                ec_mvs[iRefIdx][0] += mv[0] as i64;
                                                ec_mvs[iRefIdx][1] += mv[1] as i64;
                                            }
                                            iInterMbCorrectNum[iRefIdx] += 4;
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for i in 0..16 {
        if iInterMbCorrectNum[i] > 0 {
            ec_mvs[i][0] /= iInterMbCorrectNum[i];
            ec_mvs[i][1] /= iInterMbCorrectNum[i];
        }
    }
}

/// Driver for motion-compensated slice error concealment across all corrupted macroblocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn do_error_con_slice_mv_copy(
    dq: &DqLayerState,
    pDec: &mut PicWriter,
    ec: &EcSnapshot,
    ec_mv0: [i32; 2],
    ec_ref0: Option<&(PicReader, i32)>,
    mb_w: usize,
    mb_h: usize,
    mb_eced_num: &mut i32,
) {
    let (iMbWidth, iMbHeight) = bound_ec_mb_dims(mb_w, mb_h, dq, pDec.pic());
    let mut prev = ec.prev_pic.as_ref();

    if let Some((prev_r, _)) = prev {
        if pDec.same_pic(prev_r) {
            return;
        }
        if !is_ec_ref_pic_compatible(pDec.pic(), prev_r.pic(), iMbWidth as i32, iMbHeight as i32)
            || prev_r.wait_complete().is_err()
        {
            prev = None;
        }
    }
    let prev_src =
        prev.and_then(|(r, poc)| r.finalized_plane_bands().map(|bands| (r, *poc, bands)));

    let iPicWidth = (iMbWidth << 4) as i32;
    let iPicHeight = (iMbHeight << 4) as i32;
    let decoded_flags = dq.grid.mb_correctly_decoded_flag.as_slice();
    let published_rows = pDec.published_rows();
    let mut dst_bands = pDec.tail_planes_mut();

    for iMbY in 0..iMbHeight {
        for iMbX in 0..iMbWidth {
            let iMbXyIndex = iMbY * iMbWidth + iMbX;
            if decoded_flags.get(iMbXyIndex).copied().unwrap_or(false) {
                continue;
            }
            *mb_eced_num += 1;
            if iMbY < published_rows {
                continue;
            }
            if let Some((src_reader, src_poc, ref src_bands)) = prev_src {
                do_mb_ec_mv_copy(
                    ec,
                    ec_mv0,
                    ec_ref0,
                    src_bands,
                    src_reader,
                    src_poc,
                    &mut dst_bands,
                    iMbX as i32,
                    iMbY as i32,
                    iPicWidth,
                    iPicHeight,
                );
            } else {
                // Grey fill.
                let (x, y) = ((iMbX as isize) << 4, (iMbY as isize) << 4);
                if !dst_bands[0].is_empty() {
                    let mut cur = dst_bands[0].cursor_mut(x, y);
                    for dy in 0..16 {
                        cur.row_mut(dy, 0, 16).fill(128);
                    }
                }
                let (x, y) = ((iMbX as isize) << 3, (iMbY as isize) << 3);
                for band in dst_bands.iter_mut().skip(1) {
                    if !band.is_empty() {
                        let mut cur = band.cursor_mut(x, y);
                        for dy in 0..8 {
                            cur.row_mut(dy, 0, 8).fill(128);
                        }
                    }
                }
            }
        }
    }
    drop(dst_bands);
    clear_concealed_mb_types(pDec, decoded_flags, iMbWidth, iMbHeight, published_rows);
}

/// Top-level worker error concealment dispatcher.
///
/// Returns `true` if concealment ran (`dsDataErrorConcealed` set); returns `false`
/// when `ERROR_CON_DISABLE` sets `dsBitstreamError`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn implement_error_con_worker(
    dq: &DqLayerState,
    pDec: &mut PicWriter,
    ec: &EcSnapshot,
    ec_mvs: &mut [[i64; 2]; 16],
    ec_ref_idx_map: &mut [Option<usize>; 16],
    mb_w: usize,
    mb_h: usize,
    mb_eced_num: &mut i32,
    err_code: &mut i32,
) -> bool {
    let ec_mode = ec.ec_mode;

    if ec_mode == ERROR_CON_IDC::ERROR_CON_DISABLE {
        *err_code |= dsBitstreamError;
        return false;
    } else if ec_mode == ERROR_CON_IDC::ERROR_CON_FRAME_COPY
        || ec_mode == ERROR_CON_IDC::ERROR_CON_FRAME_COPY_CROSS_IDR
    {
        do_error_con_frame_copy(pDec, ec, mb_w, mb_h, mb_eced_num);
    } else if ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE
    {
        do_error_con_slice_copy(dq, pDec, ec, mb_w, mb_h, mb_eced_num);
    } else if ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR
        || ec_mode == ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE
    {
        get_avail_info_from_correct_mb(dq, pDec, mb_w, mb_h, ec_mvs, ec_ref_idx_map);
        let ec_ref0 = ec_ref_idx_map[0].and_then(|idx| ec.ec_ref_l0[idx].as_ref());
        do_error_con_slice_mv_copy(
            dq,
            pDec,
            ec,
            [ec_mvs[0][0] as i32, ec_mvs[0][1] as i32],
            ec_ref0,
            mb_w,
            mb_h,
            mb_eced_num,
        );
    }

    *err_code |= dsDataErrorConcealed;
    true
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::mb_grid::MbDims;

    fn alloc_writer(
        w_px: i32,
        h_px: i32,
        frame_id: u64,
        _poc: i32,
        fill: u8,
    ) -> (std::sync::Arc<ProgressivePic>, PicWriter, PicReader) {
        let mut pic = ProgressivePic::try_new(w_px, h_px).expect("alloc progressive pic");
        let (mut pw, pr) = ProgressivePic::open(&mut pic, frame_id, true).expect("open");
        pw.fill_active_planes(fill);
        (pic, pw, pr)
    }

    fn alloc_finalized(w_px: i32, h_px: i32, frame_id: u64, poc: i32, fill: u8) -> PicReader {
        let (_pic, pw, pr) = alloc_writer(w_px, h_px, frame_id, poc, fill);
        pw.finish();
        pr
    }

    fn read_origin(pr: &PicReader, plane: usize) -> u8 {
        let planes = pr.finalized_planes().expect("finalized planes");
        planes[plane][pr.origin(plane)]
    }

    #[test]
    fn test_need_error_con() {
        let mut dq_layer = DqLayerState::for_grid(MbDims::new(2, 2));
        dq_layer
            .grid
            .mb_correctly_decoded_flag
            .as_mut_slice()
            .fill(true);

        assert!(!need_error_con(&dq_layer, 2, 2));
        *dq_layer.grid.mb_correctly_decoded_flag.get_mut(2) = false;
        assert!(need_error_con(&dq_layer, 2, 2));
    }

    /// `do_error_con_slice_copy` returns before writing anything when the previous
    /// decoded picture is the destination. A distinct picture with the same POC is
    /// still a valid concealment source.
    #[test]
    fn p3_slice_copy_self_copy_guard_is_by_identity() {
        const W: usize = 2;
        const H: usize = 2;

        let run = |same_object: bool| -> (u8, i32) {
            let (_dst_arc, mut dst_w, dst_r) =
                alloc_writer((W * 16) as i32, (H * 16) as i32, 1, 7, 0xAA);
            let src_r = alloc_finalized((W * 16) as i32, (H * 16) as i32, 2, 7, 0x11);
            let dq_layer = DqLayerState::for_grid(MbDims::new(W, H));

            let ec = EcSnapshot {
                ec_mode: ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR,
                prev_pic: Some((if same_object { dst_r.clone() } else { src_r }, 7)),
                cur_frame_poc: 7,
                cur_idr_flag: false,
                copy_installed: true,
                ..EcSnapshot::default()
            };
            let mut mb_eced = 0;
            do_error_con_slice_copy(&dq_layer, &mut dst_w, &ec, W, H, &mut mb_eced);
            dst_w.finish();
            (read_origin(&dst_r, 0), mb_eced)
        };

        assert_eq!(
            run(true),
            (0xAA, 0),
            "src == dst must return before any write"
        );
        assert_eq!(
            run(false),
            (0x11, 4),
            "a distinct picture with the same POC is a valid concealment source"
        );
    }

    /// The motion-compensated path must not conceal a macroblock from the
    /// picture it is writing into.
    #[test]
    fn p3_mb_ec_mv_copy_self_reference_guard_is_by_identity() {
        const W: usize = 2;
        const H: usize = 2;

        let run = |same_object: bool| -> (u8, i32) {
            let (_dst_arc, mut dst_w, dst_r) =
                alloc_writer((W * 16) as i32, (H * 16) as i32, 1, 7, 0xAA);
            let src_r = alloc_finalized((W * 16) as i32, (H * 16) as i32, 2, 7, 0x11);
            let dq_layer = DqLayerState::for_grid(MbDims::new(W, H));

            let ec = EcSnapshot {
                ec_mode: ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
                prev_pic: Some((if same_object { dst_r.clone() } else { src_r }, 7)),
                cur_frame_poc: 7,
                cur_idr_flag: false,
                copy_installed: true,
                ..EcSnapshot::default()
            };
            let mut mb_eced = 0;
            do_error_con_slice_mv_copy(
                &dq_layer,
                &mut dst_w,
                &ec,
                [0, 0],
                None,
                W,
                H,
                &mut mb_eced,
            );
            dst_w.finish();
            (read_origin(&dst_r, 0), mb_eced)
        };

        assert_eq!(
            run(true),
            (0xAA, 0),
            "src == dst must return before any write"
        );
        assert_eq!(
            run(false),
            (0x11, 4),
            "a distinct picture with the same POC is a valid concealment source"
        );
    }

    #[test]
    fn test_implement_error_con_disable() {
        let (_dst_arc, mut dst_w, _dst_r) = alloc_writer(32, 32, 1, 0, 0);
        let dq_layer = DqLayerState::for_grid(MbDims::new(2, 2));
        let ec = EcSnapshot::default();
        let mut ec_mvs = [[0i64; 2]; 16];
        let mut ec_ref_idx_map = [None; 16];
        let mut mb_eced = 0;
        let mut err_code = 0;

        assert!(!implement_error_con_worker(
            &dq_layer,
            &mut dst_w,
            &ec,
            &mut ec_mvs,
            &mut ec_ref_idx_map,
            2,
            2,
            &mut mb_eced,
            &mut err_code,
        ));
        assert_eq!(err_code & dsBitstreamError, dsBitstreamError);
        dst_w.finish();
    }

    #[test]
    fn test_do_error_con_frame_copy_resolution_mismatch_falls_back_to_fill() {
        // C++ test: ErrorConTest.DoErrorConFrameCopyResolutionMismatchFallsBackToFill
        const W: usize = 2;
        const H: usize = 2;

        let (_dst_arc, mut dst_w, dst_r) = alloc_writer((W * 16) as i32, (H * 16) as i32, 1, 0, 7);
        // Mismatch width:
        let src_r = alloc_finalized((W * 16 - 16) as i32, (H * 16) as i32, 2, 0, 0x11);
        let ec = EcSnapshot {
            ec_mode: ERROR_CON_IDC::ERROR_CON_FRAME_COPY_CROSS_IDR,
            prev_pic: Some((src_r, 0)),
            copy_installed: true,
            ..EcSnapshot::default()
        };

        let mut mb_eced = 0;
        do_error_con_frame_copy(&mut dst_w, &ec, W, H, &mut mb_eced);
        dst_w.finish();

        assert_eq!(read_origin(&dst_r, 0), 128);
        assert_eq!(read_origin(&dst_r, 1), 128);
        assert_eq!(read_origin(&dst_r, 2), 128);
    }

    #[test]
    fn test_do_error_con_slice_copy_resolution_mismatch_falls_back_to_fill() {
        // C++ test: ErrorConTest.DoErrorConSliceCopyResolutionMismatchFallsBackToFill
        const W: usize = 2;
        const H: usize = 2;

        let (_dst_arc, mut dst_w, dst_r) = alloc_writer((W * 16) as i32, (H * 16) as i32, 1, 0, 7);
        // Mismatch height:
        let src_r = alloc_finalized((W * 16) as i32, (H * 16 - 16) as i32, 2, 0, 0x11);
        let mut dq_layer = DqLayerState::for_grid(MbDims::new(W, H));
        dq_layer
            .grid
            .mb_correctly_decoded_flag
            .as_mut_slice()
            .fill(false);

        let ec = EcSnapshot {
            ec_mode: ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR,
            prev_pic: Some((src_r, 0)),
            copy_installed: true,
            ..EcSnapshot::default()
        };
        let mut mb_eced = 0;
        do_error_con_slice_copy(&dq_layer, &mut dst_w, &ec, W, H, &mut mb_eced);
        dst_w.finish();

        assert_eq!(read_origin(&dst_r, 0), 128);
        assert_eq!(read_origin(&dst_r, 1), 128);
        assert_eq!(read_origin(&dst_r, 2), 128);
    }

    #[test]
    fn test_do_error_con_slice_mv_copy_resolution_mismatch_falls_back_to_fill() {
        const W: usize = 2;
        const H: usize = 2;

        let (_dst_arc, mut dst_w, dst_r) = alloc_writer((W * 16) as i32, (H * 16) as i32, 1, 0, 7);
        // Smaller source picture (1x1 MB) that would panic if sliced at (1, 1) MB without compatibility check:
        let src_r = alloc_finalized(16, 16, 2, 0, 0x11);

        let mut dq_layer = DqLayerState::for_grid(MbDims::new(W, H));
        dq_layer
            .grid
            .mb_correctly_decoded_flag
            .as_mut_slice()
            .fill(false);

        let ec = EcSnapshot {
            ec_mode: ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
            prev_pic: Some((src_r, 0)),
            copy_installed: true,
            ..EcSnapshot::default()
        };
        let mut mb_eced = 0;
        do_error_con_slice_mv_copy(&dq_layer, &mut dst_w, &ec, [0, 0], None, W, H, &mut mb_eced);
        dst_w.finish();

        assert_eq!(read_origin(&dst_r, 0), 128);
        assert_eq!(read_origin(&dst_r, 1), 128);
        assert_eq!(read_origin(&dst_r, 2), 128);
    }

    #[test]
    fn test_do_mb_ec_mv_copy_large_poc_delta_no_overflow() {
        const W: usize = 2;
        const H: usize = 2;

        let (_dst_arc, mut dst_w, dst_r) =
            alloc_writer((W * 16) as i32, (H * 16) as i32, 1, i32::MIN + 10, 0xAA);
        let src_r = alloc_finalized((W * 16) as i32, (H * 16) as i32, 2, i32::MAX - 10, 0x33);
        let ec_ref_r = alloc_finalized((W * 16) as i32, (H * 16) as i32, 3, i32::MIN + 9, 0x55);

        let mut dq_layer = DqLayerState::for_grid(MbDims::new(W, H));
        dq_layer
            .grid
            .mb_correctly_decoded_flag
            .as_mut_slice()
            .fill(false);

        let mut ec = EcSnapshot {
            ec_mode: ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
            prev_pic: Some((src_r, i32::MAX - 10)),
            cur_frame_poc: i32::MIN + 10,
            cur_idr_flag: false,
            copy_installed: true,
            ..EcSnapshot::default()
        };
        ec.ec_ref_l0[0] = Some((ec_ref_r, i32::MIN + 9));
        let ec_ref0 = ec.ec_ref_l0[0].as_ref();

        let mut mb_eced = 0;
        do_error_con_slice_mv_copy(
            &dq_layer,
            &mut dst_w,
            &ec,
            [16384, -16384],
            ec_ref0,
            W,
            H,
            &mut mb_eced,
        );
        dst_w.finish();

        assert_eq!(read_origin(&dst_r, 0), 0x33);
    }

    #[test]
    fn test_need_error_con_and_implement_ec_with_expanded_active_sps_dims() {
        const LAYER_W: usize = 2;
        const LAYER_H: usize = 2;
        const SPS_W: usize = 4;
        const SPS_H: usize = 4;

        let (_dst_arc, mut dst_w, _dst_r) =
            alloc_writer((LAYER_W * 16) as i32, (LAYER_H * 16) as i32, 1, 0, 0x22);

        let mut dq_layer = DqLayerState::for_grid(MbDims::new(LAYER_W, LAYER_H));
        dq_layer.iMbWidth = LAYER_W as i32;
        dq_layer.iMbHeight = LAYER_H as i32;
        // Even if all 4 macroblocks in the 2x2 grid were decoded, an active SPS with
        // 4x4 MBs must not panic out-of-bounds and must report error concealment needed.
        dq_layer
            .grid
            .mb_correctly_decoded_flag
            .as_mut_slice()
            .fill(true);

        assert!(need_error_con(&dq_layer, SPS_W, SPS_H));

        // Also verify all EC routines clamp to the allocated layer/picture bounds without panicking.
        dq_layer.grid.mb_correctly_decoded_flag.as_mut_slice()[3] = false;
        let mut ec_mvs = [[0i64; 2]; 16];
        let mut ec_ref_idx_map = [None; 16];
        for mode in [
            ERROR_CON_IDC::ERROR_CON_FRAME_COPY,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
        ] {
            let ec = EcSnapshot {
                ec_mode: mode,
                copy_installed: true,
                ..EcSnapshot::default()
            };
            let mut mb_eced = 0;
            let mut err_code = 0;
            assert!(implement_error_con_worker(
                &dq_layer,
                &mut dst_w,
                &ec,
                &mut ec_mvs,
                &mut ec_ref_idx_map,
                SPS_W,
                SPS_H,
                &mut mb_eced,
                &mut err_code,
            ));
        }
        dst_w.finish();
    }

    #[test]
    fn ec_clears_stale_recycled_slot_inter_mb_type_on_concealed_mbs() {
        const W: usize = 2;
        const H: usize = 2;
        let mut pic = ProgressivePic::try_new((W * 16) as i32, (H * 16) as i32).expect("alloc");

        // Pre-populate slot with inter MB types in round 1, then recycle slot for round 2.
        {
            let (mut pw, pr) = ProgressivePic::open(&mut pic, 1, true).expect("open 1");
            for idx in 0..(W * H) {
                *pw.mb_type_mut(idx) = MB_TYPE_16x16;
            }
            pw.finish();
            drop(pr);
        }

        for mode in [
            ERROR_CON_IDC::ERROR_CON_FRAME_COPY,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
        ] {
            let (mut pw, pr) = ProgressivePic::open(&mut pic, 2, true).expect("open 2");
            let mut dq = DqLayerState::for_grid(MbDims::new(W, H));
            dq.iMbWidth = W as i32;
            dq.iMbHeight = H as i32;
            dq.grid.mb_correctly_decoded_flag.as_mut_slice()[0] = true;
            *pw.mb_type_mut(0) = MB_TYPE_16x16;

            let ec = EcSnapshot {
                ec_mode: mode,
                copy_installed: true,
                ..EcSnapshot::default()
            };
            let mut ec_mvs = [[0i64; 2]; 16];
            let mut ec_ref_idx_map = [None; 16];
            let mut mb_eced = 0;
            let mut err_code = 0;
            assert!(implement_error_con_worker(
                &dq,
                &mut pw,
                &ec,
                &mut ec_mvs,
                &mut ec_ref_idx_map,
                W,
                H,
                &mut mb_eced,
                &mut err_code,
            ));
            pw.finish();
            let meta = pr.finalized_mb_meta().expect("meta");
            if mode == ERROR_CON_IDC::ERROR_CON_FRAME_COPY {
                assert!(meta.mb_type.iter().all(|&t| t == MB_TYPE_INTRA16x16));
            } else {
                assert_eq!(meta.mb_type[0], MB_TYPE_16x16);
                assert_eq!(meta.mb_type[1], MB_TYPE_INTRA16x16);
                assert_eq!(meta.mb_type[2], MB_TYPE_INTRA16x16);
                assert_eq!(meta.mb_type[3], MB_TYPE_INTRA16x16);
            }
        }
    }
}
