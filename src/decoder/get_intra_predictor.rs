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

#![deny(unsafe_code)]
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

/*!
 * OpenH264 Decoder: Spatial Intra Prediction Module
 *
 * Implements 4x4 Luma, 8x8 Luma (High Profile), 8x8 Chroma, and 16x16 Luma
 * intra prediction algorithms according to ITU-T H.264 / ISO/IEC 14496-10.
 */

use crate::common::intra_pred_common::{
    chroma_dc_left_means, chroma_dc_rows, chroma_dc_top_row_from_top, chroma_plane_coeffs,
    chroma_plane_fill_scalar, fill_chroma_dc_rows, fill_rows, i4x4_dc_left_mean, i4x4_dc_mean,
    i4x4_dc_top_mean, i4x4_ddl_from_top, i4x4_ddr, i4x4_hd, i4x4_hu, i4x4_vl_from_top, i4x4_vr,
    i16x16_dc_mean_both, i16x16_dc_mean_left, i16x16_dc_mean_top, i16x16_plane_coeffs,
    i16x16_plane_fill_scalar, pred_h_in_place, pred_v_in_place, put4,
};
use crate::safe::plane::{PlaneCursorMut, RefSamples};

// ============================================================================
// Kernels
// ============================================================================
//
// Every kernel here reads outside its own block — the row above at
// `dy == -1` and the column to the left at `dx == -1`, and for the diagonal
// modes the row above extends up to 8 (4x4) or 16 (8x8, 16x16) samples to the
// right of the block's left edge. That is legal because the block always sits
// inside a `PADDING_LENGTH`-padded picture plane.

/// The four samples of the row above a 4x4 block, `dx` in `0..4`.
#[inline]
fn top4(pred: &PlaneCursorMut<'_>) -> [u8; 4] {
    pred.row_n(-1, 0)
}

/// Writes `rows[k]` of a 4x4 block from `list[off[k] .. off[k] + 4]`.
#[inline]
fn write4x4_windows(pred: &mut PlaneCursorMut<'_>, list: &[u8], off: [usize; 4]) {
    for (dy, &o) in off.iter().enumerate() {
        pred.row_mut(dy as isize, 0, 4)
            .copy_from_slice(&list[o..o + 4]);
    }
}

/// C++: `WelsI4x4LumaPredV_c`, `codec/decoder/core/src/get_intra_predictor.cpp`.
#[inline(always)]
pub fn i4x4_luma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    pred_v_in_place::<4>(pred);
}

/// C++: `WelsI4x4LumaPredH_c`.
#[inline(always)]
pub fn i4x4_luma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    pred_h_in_place::<4>(pred);
}

/// C++: `WelsI4x4LumaPredDc_c`.
#[inline(always)]
pub fn i4x4_luma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let mean = i4x4_dc_mean(pred);
    fill_rows(pred, 4, &[mean; 4]);
}

/// C++: `WelsI4x4LumaPredDcLeft_c`.
#[inline(always)]
pub fn i4x4_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let mean = i4x4_dc_left_mean(pred);
    fill_rows(pred, 4, &[mean; 4]);
}

/// C++: `WelsI4x4LumaPredDcTop_c`.
#[inline(always)]
pub fn i4x4_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let mean = i4x4_dc_top_mean(&pred.row_n(-1, 0));
    fill_rows(pred, 4, &[mean; 4]);
}

/// C++: `WelsI4x4LumaPredDcNA_c` — no neighbours available, so the mid-grey 128.
#[inline(always)]
pub fn i4x4_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill_rows(pred, 4, &[0x80u8; 4]);
}

/// C++: `WelsI4x4LumaPredDDL_c`.
#[inline(always)]
pub fn i4x4_luma_pred_ddl(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_ddl_from_top(&pred.row_n(-1, 0));
    put4(pred, &rows);
}

/// C++: `WelsI4x4LumaPredDDLTop_c` — the top-right block is unavailable, so `T3`
/// stands in for `T4..T7`.
pub fn i4x4_luma_pred_ddl_top(pred: &mut PlaneCursorMut<'_>) {
    let t = top4(pred).map(|v| v as u32);

    let t01 = 1 + t[0] + t[1];
    let t12 = 1 + t[1] + t[2];
    let t23 = 1 + t[2] + t[3];
    let t33 = 1 + (t[3] << 1);

    let d3 = (t33 >> 1) as u8;
    let list = [
        ((t01 + t12) >> 2) as u8,
        ((t12 + t23) >> 2) as u8,
        ((t23 + t33) >> 2) as u8,
        d3,
        d3,
        d3,
        d3,
        d3,
    ];

    write4x4_windows(pred, &list, [0, 1, 2, 3]);
}

/// C++: `WelsI4x4LumaPredDDR_c`.
#[inline(always)]
pub fn i4x4_luma_pred_ddr(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_ddr(&*pred);
    put4(pred, &rows);
}

/// C++: `WelsI4x4LumaPredVL_c`.
#[inline(always)]
pub fn i4x4_luma_pred_vl(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_vl_from_top(&pred.row_n(-1, 0));
    put4(pred, &rows);
}

/// C++: `WelsI4x4LumaPredVLTop_c`.
pub fn i4x4_luma_pred_vl_top(pred: &mut PlaneCursorMut<'_>) {
    let t = top4(pred).map(|v| v as u32);

    let t01 = 1 + t[0] + t[1];
    let t12 = 1 + t[1] + t[2];
    let t23 = 1 + t[2] + t[3];
    let t33 = 1 + (t[3] << 1);

    let v3 = (t33 >> 1) as u8;
    let v7 = v3;
    let list = [
        (t01 >> 1) as u8,
        (t12 >> 1) as u8,
        (t23 >> 1) as u8,
        v3,
        v3,
        ((t01 + t12) >> 2) as u8,
        ((t12 + t23) >> 2) as u8,
        ((t23 + t33) >> 2) as u8,
        v7,
        v7,
    ];

    write4x4_windows(pred, &list, [0, 5, 1, 6]);
}

/// C++: `WelsI4x4LumaPredVR_c`.
#[inline(always)]
pub fn i4x4_luma_pred_vr(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_vr(&*pred);
    put4(pred, &rows);
}

/// C++: `WelsI4x4LumaPredHU_c`.
#[inline(always)]
pub fn i4x4_luma_pred_hu(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_hu(&*pred);
    put4(pred, &rows);
}

/// C++: `WelsI4x4LumaPredHD_c`.
#[inline(always)]
pub fn i4x4_luma_pred_hd(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_hd(&*pred);
    put4(pred, &rows);
}

// --- 8x8 luma (High Profile) ------------------------------------------------
//
// Every 8x8 mode opens with the same prologue: low-pass the neighbours with a
// 3-tap `(a + 2b + c + 2) >> 2` before predicting from them, with the two ends
// special-cased on `bTLAvail`/`bTRAvail`.

/// `(a + 2b + c + 2) >> 2` — the 3-tap low-pass applied to every neighbour sample.
#[inline]
fn tap3(a: u8, b: u8, c: u8) -> u8 {
    ((a as u32 + ((b as u32) << 1) + c as u32 + 2) >> 2) as u8
}

/// `(3a + b + 2) >> 2` — the edge form, where the third sample does not exist and
/// `a` is weighted three times instead.
#[inline]
fn tap3_edge(a: u8, b: u8) -> u8 {
    ((a as u32 * 3 + b as u32 + 2) >> 2) as u8
}

/// `(a + b + 1) >> 1` — the 2-tap average the VL/HU/VR/HD modes use on half-pel
/// positions.
#[inline]
fn tap2(a: u8, b: u8) -> u8 {
    ((a as u32 + b as u32 + 1) >> 1) as u8
}

/// The eight filtered samples of the row above an 8x8 block.
///
/// `tl_avail` decides whether the first sample may use the top-left corner;
/// `tr_avail` whether the last may use `T8`, which is read only when `tr_avail`.
fn i8x8_filter_top8(pred: &PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) -> [u8; 8] {
    let t: [u8; 8] = pred.row_n(-1, 0);
    let mut f = [0u8; 8];
    f[0] = if tl_avail {
        tap3(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge(t[0], t[1])
    };
    for i in 1..7 {
        f[i] = tap3(t[i - 1], t[i], t[i + 1]);
    }
    f[7] = if tr_avail {
        tap3(t[6], t[7], pred.at(8, -1))
    } else {
        tap3_edge(t[7], t[6])
    };
    f
}

/// The eight filtered samples of the column left of an 8x8 block.
fn i8x8_filter_left8(pred: &PlaneCursorMut<'_>, tl_avail: bool) -> [u8; 8] {
    let l: [u8; 8] = std::array::from_fn(|i| pred.at(-1, i as isize));
    let mut f = [0u8; 8];
    f[0] = if tl_avail {
        tap3(pred.at(-1, -1), l[0], l[1])
    } else {
        tap3_edge(l[0], l[1])
    };
    for i in 1..7 {
        f[i] = tap3(l[i - 1], l[i], l[i + 1]);
    }
    f[7] = tap3_edge(l[7], l[6]);
    f
}

/// The filtered top-left corner sample — `tap3(L0, TL, T0)`, used by DDR, VR and HD.
#[inline]
fn i8x8_filter_tl(pred: &PlaneCursorMut<'_>) -> u8 {
    tap3(pred.at(-1, 0), pred.at(-1, -1), pred.at(0, -1))
}

/// Sixteen filtered samples of the row above an 8x8 block — DDL and VL predict from
/// samples up to eight columns past the block's right edge.
fn i8x8_filter_top16(pred: &PlaneCursorMut<'_>, tl_avail: bool) -> [u8; 16] {
    let t: [u8; 16] = pred.row_n(-1, 0);
    let mut f = [0u8; 16];
    f[0] = if tl_avail {
        tap3(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge(t[0], t[1])
    };
    for i in 1..15 {
        f[i] = tap3(t[i - 1], t[i], t[i + 1]);
    }
    f[15] = tap3_edge(t[15], t[14]);
    f
}

/// Sixteen filtered samples for the `*Top` variants, where the block to the top-right
/// is unavailable: only eight real samples exist and `T7`, unfiltered, stands in for
/// the other eight.
fn i8x8_filter_top16_edge(pred: &PlaneCursorMut<'_>, tl_avail: bool) -> [u8; 16] {
    let t: [u8; 8] = pred.row_n(-1, 0);
    let mut f = [0u8; 16];
    f[0] = if tl_avail {
        tap3(pred.at(-1, -1), t[0], t[1])
    } else {
        tap3_edge(t[0], t[1])
    };
    for i in 1..7 {
        f[i] = tap3(t[i - 1], t[i], t[i + 1]);
    }
    f[7] = tap3_edge(t[7], t[6]);
    for slot in f[8..].iter_mut() {
        *slot = t[7];
    }
    f
}

/// Fills all eight rows of an 8x8 block with `v`.
#[inline]
fn fill8x8(pred: &mut PlaneCursorMut<'_>, v: u8) {
    for dy in 0..8 {
        pred.row_mut(dy, 0, 8).fill(v);
    }
}

/// C++: `WelsI8x8LumaPredV_c`.
pub fn i8x8_luma_pred_v(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) {
    let f = i8x8_filter_top8(pred, tl_avail, tr_avail);
    for dy in 0..8 {
        pred.row_mut(dy, 0, 8).copy_from_slice(&f);
    }
}

/// C++: `WelsI8x8LumaPredH_c`.
pub fn i8x8_luma_pred_h(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_left8(pred, tl_avail);
    for (dy, &v) in f.iter().enumerate() {
        pred.row_mut(dy as isize, 0, 8).fill(v);
    }
}

/// C++: `WelsI8x8LumaPredDc_c`.
pub fn i8x8_luma_pred_dc(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) {
    let fl = i8x8_filter_left8(pred, tl_avail);
    let ft = i8x8_filter_top8(pred, tl_avail, tr_avail);
    let total: u32 = fl.iter().chain(ft.iter()).map(|&v| v as u32).sum();
    fill8x8(pred, ((total + 8) >> 4) as u8);
}

/// C++: `WelsI8x8LumaPredDcLeft_c`.
pub fn i8x8_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let fl = i8x8_filter_left8(pred, tl_avail);
    let total: u32 = fl.iter().map(|&v| v as u32).sum();
    fill8x8(pred, ((total + 4) >> 3) as u8);
}

/// C++: `WelsI8x8LumaPredDcTop_c`.
pub fn i8x8_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, tr_avail: bool) {
    let ft = i8x8_filter_top8(pred, tl_avail, tr_avail);
    let total: u32 = ft.iter().map(|&v| v as u32).sum();
    fill8x8(pred, ((total + 4) >> 3) as u8);
}

/// C++: `WelsI8x8LumaPredDcNA_c`.
pub fn i8x8_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, _tr_avail: bool) {
    fill8x8(pred, 0x80);
}

/// The shared body of `DDL` and `DDLTop`: both differ only in how their 16 filtered
/// top samples were produced.
fn i8x8_pred_ddl_body(pred: &mut PlaneCursorMut<'_>, f: &[u8; 16]) {
    for i in 0..8 {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..8 {
            row[j] = if i == 7 && j == 7 {
                tap3_edge(f[15], f[14])
            } else {
                tap3(f[i + j], f[i + j + 1], f[i + j + 2])
            };
        }
    }
}

/// C++: `WelsI8x8LumaPredDDL_c`.
pub fn i8x8_luma_pred_ddl(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16(pred, tl_avail);
    i8x8_pred_ddl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredDDLTop_c`.
pub fn i8x8_luma_pred_ddl_top(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16_edge(pred, tl_avail);
    i8x8_pred_ddl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredDDR_c`. `bTLAvail` is unused — the corner is filtered
/// unconditionally — and the parameter is the function table's signature.
pub fn i8x8_luma_pred_ddr(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, tr_avail: bool) {
    let ftl = i8x8_filter_tl(pred);
    let fl = i8x8_filter_left8(pred, true);
    let ft = i8x8_filter_top8(pred, true, tr_avail);

    for i in 0..8usize {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..i.saturating_sub(1) {
            row[j] = tap3(fl[i - j - 2], fl[i - j - 1], fl[i - j]);
        }
        if i >= 1 {
            row[i - 1] = tap3(ftl, fl[0], fl[1]);
        }
        row[i] = tap3(ft[0], ftl, fl[0]);
        if i < 7 {
            row[i + 1] = tap3(ftl, ft[0], ft[1]);
        }
        for j in (i + 2)..8 {
            row[j] = tap3(ft[j - i - 2], ft[j - i - 1], ft[j - i]);
        }
    }
}

/// The shared body of `VL` and `VLTop`.
fn i8x8_pred_vl_body(pred: &mut PlaneCursorMut<'_>, f: &[u8; 16]) {
    for i in 0..8 {
        let base = i >> 1;
        let row = pred.row_mut(i as isize, 0, 8);
        if i & 0x01 == 0 {
            for j in 0..8 {
                row[j] = tap2(f[j + base], f[j + base + 1]);
            }
        } else {
            for j in 0..8 {
                row[j] = tap3(f[j + base], f[j + base + 1], f[j + base + 2]);
            }
        }
    }
}

/// C++: `WelsI8x8LumaPredVL_c`.
pub fn i8x8_luma_pred_vl(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16(pred, tl_avail);
    i8x8_pred_vl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredVLTop_c`.
pub fn i8x8_luma_pred_vl_top(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let f = i8x8_filter_top16_edge(pred, tl_avail);
    i8x8_pred_vl_body(pred, &f);
}

/// C++: `WelsI8x8LumaPredVR_c`. As with DDR, `bTLAvail` is unused.
pub fn i8x8_luma_pred_vr(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, tr_avail: bool) {
    let ftl = i8x8_filter_tl(pred);
    let fl = i8x8_filter_left8(pred, true);
    let ft = i8x8_filter_top8(pred, true, tr_avail);

    for i in 0..8i32 {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..8i32 {
            let z = (j << 1) - i;
            let zdiv = j - (i >> 1);
            row[j as usize] = if z >= 0 {
                if z & 0x01 == 0 {
                    if zdiv > 0 {
                        tap2(ft[(zdiv - 1) as usize], ft[zdiv as usize])
                    } else {
                        tap2(ftl, ft[0])
                    }
                } else if zdiv > 1 {
                    tap3(
                        ft[(zdiv - 2) as usize],
                        ft[(zdiv - 1) as usize],
                        ft[zdiv as usize],
                    )
                } else {
                    tap3(ftl, ft[0], ft[1])
                }
            } else if z == -1 {
                tap3(fl[0], ftl, ft[0])
            } else if z < -2 {
                tap3(
                    fl[(-z - 1) as usize],
                    fl[(-z - 2) as usize],
                    fl[(-z - 3) as usize],
                )
            } else {
                tap3(fl[1], fl[0], ftl)
            };
        }
    }
}

/// C++: `WelsI8x8LumaPredHU_c`.
pub fn i8x8_luma_pred_hu(pred: &mut PlaneCursorMut<'_>, tl_avail: bool, _tr_avail: bool) {
    let fl = i8x8_filter_left8(pred, tl_avail);

    for i in 0..8i32 {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..8i32 {
            let z = j + (i << 1);
            row[j as usize] = if z < 13 {
                let h = (z >> 1) as usize;
                if z & 0x01 == 0 {
                    tap2(fl[h], fl[h + 1])
                } else {
                    tap3(fl[h], fl[h + 1], fl[h + 2])
                }
            } else if z == 13 {
                tap3_edge(fl[7], fl[6])
            } else {
                fl[7]
            };
        }
    }
}

/// C++: `WelsI8x8LumaPredHD_c`. As with DDR and VR, `bTLAvail` is unused.
pub fn i8x8_luma_pred_hd(pred: &mut PlaneCursorMut<'_>, _tl_avail: bool, tr_avail: bool) {
    let ftl = i8x8_filter_tl(pred);
    let fl = i8x8_filter_left8(pred, true);
    let ft = i8x8_filter_top8(pred, true, tr_avail);

    for i in 0..8i32 {
        let row = pred.row_mut(i as isize, 0, 8);
        for j in 0..8i32 {
            let z = (i << 1) - j;
            let zdiv = i - (j >> 1);
            row[j as usize] = if z >= 0 {
                if z & 0x01 == 0 {
                    if zdiv == 0 {
                        tap2(ftl, fl[0])
                    } else {
                        tap2(fl[(zdiv - 1) as usize], fl[zdiv as usize])
                    }
                } else if zdiv == 1 {
                    tap3(ftl, fl[0], fl[1])
                } else {
                    tap3(
                        fl[(zdiv - 2) as usize],
                        fl[(zdiv - 1) as usize],
                        fl[zdiv as usize],
                    )
                }
            } else if z == -1 {
                tap3(fl[0], ftl, ft[0])
            } else if z < -2 {
                tap3(
                    ft[(-z - 1) as usize],
                    ft[(-z - 2) as usize],
                    ft[(-z - 3) as usize],
                )
            } else {
                tap3(ft[1], ft[0], ftl)
            };
        }
    }
}

// --- 8x8 chroma -------------------------------------------------------------

/// C++: `WelsIChromaPredV_c`.
#[inline(always)]
pub fn chroma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    pred_v_in_place::<8>(pred);
}

/// C++: `WelsIChromaPredH_c`.
#[inline(always)]
pub fn chroma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    pred_h_in_place::<8>(pred);
}

/// C++: `WelsIChromaPredPlane_c`.
#[inline(always)]
pub fn chroma_pred_plane(pred: &mut PlaneCursorMut<'_>) {
    let (top_shift, left_shift, lt_shift) = chroma_plane_coeffs(pred);
    chroma_plane_fill_scalar(pred, top_shift, left_shift, lt_shift);
}

/// C++: `WelsIChromaPredDc_c` — four quadrant means, not one.
#[inline(always)]
pub fn chroma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let (up, down) = chroma_dc_rows(pred);
    fill_chroma_dc_rows(pred, &up, &down);
}

/// C++: `WelsIChromaPredDcLeft_c`.
#[inline(always)]
pub fn chroma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let (up, down) = chroma_dc_left_means(pred);
    fill_chroma_dc_rows(pred, &[up; 8], &[down; 8]);
}

/// C++: `WelsIChromaPredDcTop_c`.
#[inline(always)]
pub fn chroma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let row = chroma_dc_top_row_from_top(&pred.row_n(-1, 0));
    fill_rows(pred, 8, &row);
}

/// C++: `WelsIChromaPredDcNA_c`.
#[inline(always)]
pub fn chroma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill_rows(pred, 8, &[0x80u8; 8]);
}

// --- 16x16 luma -------------------------------------------------------------

/// C++: `WelsI16x16LumaPredV_c`.
#[inline(always)]
pub fn i16x16_luma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    pred_v_in_place::<16>(pred);
}

/// C++: `WelsI16x16LumaPredH_c`.
#[inline(always)]
pub fn i16x16_luma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    pred_h_in_place::<16>(pred);
}

/// C++: `WelsI16x16LumaPredPlane_c`.
#[inline(always)]
pub fn i16x16_luma_pred_plane(pred: &mut PlaneCursorMut<'_>) {
    let (top_shift, left_shift, lt_shift) = i16x16_plane_coeffs(pred);
    i16x16_plane_fill_scalar(pred, top_shift, left_shift, lt_shift);
}

/// C++: `WelsI16x16LumaPredDc_c`.
#[inline(always)]
pub fn i16x16_luma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let mean = i16x16_dc_mean_both(pred);
    fill_rows(pred, 16, &[mean; 16]);
}

/// C++: `WelsI16x16LumaPredDcTop_c`.
#[inline(always)]
pub fn i16x16_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let mean = i16x16_dc_mean_top(&pred.row_n(-1, 0));
    fill_rows(pred, 16, &[mean; 16]);
}

/// C++: `WelsI16x16LumaPredDcLeft_c`.
#[inline(always)]
pub fn i16x16_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let mean = i16x16_dc_mean_left(pred);
    fill_rows(pred, 16, &[mean; 16]);
}

/// C++: `WelsI16x16LumaPredDcNA_c`.
#[inline(always)]
pub fn i16x16_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill_rows(pred, 16, &[0x80u8; 16]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::macros::WelsClip1;

    #[test]
    fn test_clip1() {
        assert_eq!(WelsClip1(-10), 0);
        assert_eq!(WelsClip1(0), 0);
        assert_eq!(WelsClip1(128), 128);
        assert_eq!(WelsClip1(255), 255);
        assert_eq!(WelsClip1(300), 255);
    }

    #[test]
    fn test_i4x4_pred_v_h_dc() {
        let mut buf = [0u8; 64];
        let stride = 8usize;
        let center = 2 * stride + 1;

        // Top samples, one row above the block.
        buf[center - stride] = 10;
        buf[center - stride + 1] = 20;
        buf[center - stride + 2] = 30;
        buf[center - stride + 3] = 40;

        i4x4_luma_pred_v(&mut PlaneCursorMut::new(&mut buf, center, stride));
        assert_eq!(buf[center], 10);
        assert_eq!(buf[center + 1], 20);
        assert_eq!(buf[center + stride], 10);
        assert_eq!(buf[center + stride + 3], 40);

        // Left samples, one column left of the block.
        buf[center - 1] = 5;
        buf[center + stride - 1] = 15;
        buf[center + 2 * stride - 1] = 25;
        buf[center + 3 * stride - 1] = 35;

        i4x4_luma_pred_h(&mut PlaneCursorMut::new(&mut buf, center, stride));
        assert_eq!(buf[center], 5);
        assert_eq!(buf[center + 3], 5);
        assert_eq!(buf[center + stride], 15);
        assert_eq!(buf[center + 3 * stride + 3], 35);
    }
}
