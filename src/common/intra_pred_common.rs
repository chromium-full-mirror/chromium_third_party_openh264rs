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

//! # Shared Spatial Intra Prediction Primitives
//!
//! Single pure-safe implementation of the 26 intra prediction modes shared between the
//! encoder (packed `&mut [u8; N]` candidate buffers), the decoder (in-place
//! `&mut PlaneCursorMut<'_>` reconstruction), and the scalar-by-design entries in
//! `simd::{x86_64,aarch64}::intra_pred`.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

use crate::common::macros::WelsClip1;
use crate::safe::plane::{BlockRows, PlaneCursor, PlaneCursorMut, RefSamples};

// ============================================================================
// Output seam (`PredOut`) and neighbour helpers
// ============================================================================

/// Where a predictor's rows go: the encoder's packed candidate buffer (`Packed<W>`),
/// or the decoder's strided plane (`PlaneCursorMut`).
///
/// The decoder reads neighbours and writes rows through one cursor, so shared bodies
/// always read neighbours into locals first, then write through `PredOut`.
pub(crate) trait PredOut {
    /// Writes `row` as row `dy` of the destination.
    fn put<const N: usize>(&mut self, dy: usize, row: &[u8; N]);
}

/// The encoder's packed candidate buffer — `W` bytes per row, `W * W` long.
pub(crate) struct Packed<'a, const W: usize>(pub(crate) &'a mut [u8]);

impl<const W: usize> PredOut for Packed<'_, W> {
    #[inline(always)]
    fn put<const N: usize>(&mut self, dy: usize, row: &[u8; N]) {
        self.0[dy * W..][..N].copy_from_slice(row);
    }
}

impl PredOut for PlaneCursorMut<'_> {
    #[inline(always)]
    fn put<const N: usize>(&mut self, dy: usize, row: &[u8; N]) {
        self.row_mut(dy as isize, 0, N).copy_from_slice(row);
    }
}

/// Fills `rows` rows of `N` bytes with `row`.
#[inline(always)]
pub(crate) fn fill_rows<const N: usize, O: PredOut>(out: &mut O, rows: usize, row: &[u8; N]) {
    for dy in 0..rows {
        out.put(dy, row);
    }
}

/// Writes four packed rows of four samples into `out`.
#[inline(always)]
pub(crate) fn put4<O: PredOut>(out: &mut O, rows: &[u8; 16]) {
    for dy in 0..4 {
        let row: &[u8; 4] = rows[dy * 4..][..4].try_into().expect("row");
        out.put(dy, row);
    }
}

/// Reads `H` single-sample rows at `(dx0, dy0)` without per-row bounds checks.
#[inline(always)]
pub(crate) fn read_col1<const H: usize, S: RefSamples>(src: &S, dy0: isize, dx0: isize) -> [u8; H] {
    let span = src.span::<1, H>(dy0, dx0);
    let mut out = [0u8; H];
    if H == 16 {
        let (qs, st) = span.all_4_quads::<1>();
        for (i, q) in qs.into_iter().enumerate() {
            let (a0, a1, a2, a3) = S::Span::read_quad::<1>(q, st);
            out[i * 4] = a0[0];
            out[i * 4 + 1] = a1[0];
            out[i * 4 + 2] = a2[0];
            out[i * 4 + 3] = a3[0];
        }
    } else if H == 8 {
        let (qs, st) = span.all_2_quads::<1>();
        for (i, q) in qs.into_iter().enumerate() {
            let (a0, a1, a2, a3) = S::Span::read_quad::<1>(q, st);
            out[i * 4] = a0[0];
            out[i * 4 + 1] = a1[0];
            out[i * 4 + 2] = a2[0];
            out[i * 4 + 3] = a3[0];
        }
    } else if H == 4 {
        let (q, st) = span.all_1_quad::<1>();
        let (a0, a1, a2, a3) = S::Span::read_quad::<1>(q, st);
        out[0] = a0[0];
        out[1] = a1[0];
        out[2] = a2[0];
        out[3] = a3[0];
    } else {
        for (y, dst) in out.iter_mut().enumerate() {
            *dst = span.row::<1>(y, 0)[0];
        }
    }
    out
}

/// Vertical fill of an `N`x`N` block from `src`.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline(always)]
pub(crate) fn pred_v<const N: usize, S: RefSamples, O: PredOut>(src: &S, out: &mut O, rows: usize) {
    let top = src.row_n::<N>(-1, 0);
    fill_rows(out, rows, &top);
}

/// Vertical fill in place on `pred` (`N`x`N`).
#[inline(always)]
pub(crate) fn pred_v_in_place<const N: usize>(pred: &mut PlaneCursorMut<'_>) {
    let top = pred.row_n::<N>(-1, 0);
    fill_rows(pred, N, &top);
}

/// Horizontal fill of `rows` rows of width `N` from `src`.
#[inline(always)]
pub(crate) fn pred_h<const N: usize, S: RefSamples, O: PredOut>(src: &S, out: &mut O, rows: usize) {
    for dy in 0..rows {
        out.put(dy, &[src.at(-1, dy as isize); N]);
    }
}

/// Horizontal fill in place on `pred` (`N`x`N`).
///
/// Reads the entire left column into locals before writing so tight `stride == N`
/// cursors uphold [`PredOut`]'s read-before-write invariant.
#[inline(always)]
pub(crate) fn pred_h_in_place<const N: usize>(pred: &mut PlaneCursorMut<'_>) {
    let left = read_col1::<N, _>(&*pred, 0, -1);
    for (dy, &v) in left.iter().enumerate() {
        pred.put(dy, &[v; N]);
    }
}

// ============================================================================
// Shared SIMD combined3 helpers (x86_64 & aarch64)
// ============================================================================

/// 1D 4-point Hadamard transform scaled by 4 (`<< 2`), returning `(sum, [4*g0..4*g3])`.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline(always)]
pub(crate) fn hdm4_u8x4_scaled4(x: [u8; 4]) -> (i32, [i16; 4]) {
    let (x0, x1, x2, x3) = (x[0] as i32, x[1] as i32, x[2] as i32, x[3] as i32);
    let p0 = x0 + x1;
    let p1 = x2 + x3;
    let m0 = x0 - x1;
    let m1 = x2 - x3;
    let sum = p0 + p1;
    (
        sum,
        [
            (sum << 2) as i16,
            ((p0 - p1) << 2) as i16,
            ((m0 + m1) << 2) as i16,
            ((m0 - m1) << 2) as i16,
        ],
    )
}

/// Four chroma DC quadrant means and their corresponding top/bottom 8-byte rows.
#[cfg(any(
    target_arch = "x86",
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_endian = "little")
))]
#[inline(always)]
pub(crate) fn chroma_dc_quads_from_sums(
    t0: i32,
    t1: i32,
    l0: i32,
    l1: i32,
) -> ([u8; 4], [u8; 8], [u8; 8]) {
    let m0 = ((t0 + l0 + 4) >> 3) as u8;
    let m1 = ((t1 + 2) >> 2) as u8;
    let m2 = ((l1 + 2) >> 2) as u8;
    let m3 = ((t1 + l1 + 4) >> 3) as u8;
    (
        [m0, m1, m2, m3],
        [m0, m0, m0, m0, m1, m1, m1, m1],
        [m2, m2, m2, m2, m3, m3, m3, m3],
    )
}

// ============================================================================
// 16x16 Luma Intra Prediction
// ============================================================================

/// C++: `WelsI16x16LumaPredV_c`, `codec/common/src/intra_pred_common.cpp`.
///
/// Copies the sixteen reconstructed samples above the macroblock down all sixteen rows.
#[inline(always)]
pub fn i16x16_luma_pred_v(pred: &mut [u8; 256], top: &[u8; 16]) {
    fill_rows(&mut Packed::<16>(pred), 16, top);
}

/// C++: `WelsI16x16LumaPredH_c`, `codec/common/src/intra_pred_common.cpp`.
///
/// Broadcasts the reconstructed sample left of each row across that row.
#[inline(always)]
pub fn i16x16_luma_pred_h(pred: &mut [u8; 256], reference: &impl RefSamples) {
    pred_h::<16, _, _>(reference, &mut Packed::<16>(pred), 16);
}

/// `(top_shift, left_shift, lt_shift)` for the 16x16 plane predictor.
#[inline(always)]
pub(crate) fn i16x16_plane_coeffs<S: RefSamples>(src: &S) -> (i32, i32, i32) {
    let top = src.row_n::<17>(-1, -1);
    let col = read_col1::<16, _>(src, 0, -1);
    let mut left = [0u8; 17];
    left[0] = top[0];
    left[1..].copy_from_slice(&col);
    let mut top_sum: i32 = 0;
    let mut left_sum: i32 = 0;
    for i in 0..8usize {
        top_sum += (i as i32 + 1) * (top[9 + i] as i32 - top[7 - i] as i32);
        left_sum += (i as i32 + 1) * (left[9 + i] as i32 - left[7 - i] as i32);
    }
    let lt_shift = (left[16] as i32 + top[16] as i32) << 4;
    ((5 * top_sum + 32) >> 6, (5 * left_sum + 32) >> 6, lt_shift)
}

/// Scalar 16x16 plane fill from `(top_shift, left_shift, lt_shift)`.
#[inline(always)]
pub(crate) fn i16x16_plane_fill_scalar<O: PredOut>(
    out: &mut O,
    top_shift: i32,
    left_shift: i32,
    lt_shift: i32,
) {
    for i in 0..16i32 {
        let base = lt_shift + left_shift * (i - 7) + 16;
        let row: [u8; 16] =
            core::array::from_fn(|j| WelsClip1((base + top_shift * (j as i32 - 7)) >> 5));
        out.put(i as usize, &row);
    }
}

#[inline(always)]
pub(crate) fn i16x16_dc_mean_both<S: RefSamples>(src: &S) -> u8 {
    let top = src.row_n::<16>(-1, 0);
    let left = read_col1::<16, _>(src, 0, -1);
    let sum: i32 = top
        .iter()
        .chain(left.iter())
        .map(|&v| v as i32)
        .sum::<i32>();
    ((16 + sum) >> 5) as u8
}

#[inline(always)]
pub(crate) fn i16x16_dc_mean_top(top: &[u8; 16]) -> u8 {
    let sum: i32 = top.iter().map(|&v| v as i32).sum();
    ((8 + sum) >> 4) as u8
}

#[inline(always)]
pub(crate) fn i16x16_dc_mean_left<S: RefSamples>(src: &S) -> u8 {
    let left = read_col1::<16, _>(src, 0, -1);
    let sum: i32 = left.iter().map(|&v| v as i32).sum();
    ((8 + sum) >> 4) as u8
}

// ============================================================================
// 8x8 Chroma Intra Prediction
// ============================================================================

/// `(top_shift, left_shift, lt_shift)` for the 8x8 chroma plane predictor.
#[inline(always)]
pub(crate) fn chroma_plane_coeffs<S: RefSamples>(src: &S) -> (i32, i32, i32) {
    let top = src.row_n::<9>(-1, -1);
    let col = read_col1::<8, _>(src, 0, -1);
    let mut left = [0u8; 9];
    left[0] = top[0];
    left[1..].copy_from_slice(&col);
    let mut top_sum: i32 = 0;
    let mut left_sum: i32 = 0;
    for i in 0..4usize {
        top_sum += (i as i32 + 1) * (top[5 + i] as i32 - top[3 - i] as i32);
        left_sum += (i as i32 + 1) * (left[5 + i] as i32 - left[3 - i] as i32);
    }
    let lt_shift = (left[8] as i32 + top[8] as i32) << 4;
    (
        (17 * top_sum + 16) >> 5,
        (17 * left_sum + 16) >> 5,
        lt_shift,
    )
}

/// Scalar 8x8 chroma plane fill from `(top_shift, left_shift, lt_shift)`.
#[inline(always)]
pub(crate) fn chroma_plane_fill_scalar<O: PredOut>(
    out: &mut O,
    top_shift: i32,
    left_shift: i32,
    lt_shift: i32,
) {
    for i in 0..8i32 {
        let base = lt_shift + left_shift * (i - 3) + 16;
        let row: [u8; 8] =
            core::array::from_fn(|j| WelsClip1((base + top_shift * (j as i32 - 3)) >> 5));
        out.put(i as usize, &row);
    }
}

/// The four 4x4-quadrant means of the 8x8 chroma DC predictor as `(top_row, bottom_row)`.
#[inline(always)]
pub(crate) fn chroma_dc_rows<S: RefSamples>(src: &S) -> ([u8; 8], [u8; 8]) {
    let top = src.row_n::<8>(-1, 0);
    let left = read_col1::<8, _>(src, 0, -1);
    let sum_top0: i32 = top[0..4].iter().map(|&v| v as i32).sum();
    let sum_top1: i32 = top[4..8].iter().map(|&v| v as i32).sum();
    let sum_left0: i32 = left[0..4].iter().map(|&v| v as i32).sum();
    let sum_left1: i32 = left[4..8].iter().map(|&v| v as i32).sum();

    let mean1 = ((sum_top0 + sum_left0 + 4) >> 3) as u8;
    let mean2 = ((sum_top1 + 2) >> 2) as u8;
    let mean3 = ((sum_left1 + 2) >> 2) as u8;
    let mean4 = ((sum_top1 + sum_left1 + 4) >> 3) as u8;

    (
        [mean1, mean1, mean1, mean1, mean2, mean2, mean2, mean2],
        [mean3, mean3, mean3, mean3, mean4, mean4, mean4, mean4],
    )
}

#[inline(always)]
pub(crate) fn fill_chroma_dc_rows<O: PredOut>(out: &mut O, top: &[u8; 8], bot: &[u8; 8]) {
    for dy in 0..4 {
        out.put(dy, top);
    }
    for dy in 4..8 {
        out.put(dy, bot);
    }
}

#[inline(always)]
pub(crate) fn chroma_dc_left_means<S: RefSamples>(src: &S) -> (u8, u8) {
    let left = read_col1::<8, _>(src, 0, -1);
    let up = ((left[0..4].iter().map(|&v| v as i32).sum::<i32>() + 2) >> 2) as u8;
    let down = ((left[4..8].iter().map(|&v| v as i32).sum::<i32>() + 2) >> 2) as u8;
    (up, down)
}

#[inline(always)]
pub(crate) fn chroma_dc_top_row_from_top(top: &[u8; 8]) -> [u8; 8] {
    let m1 = ((top[0..4].iter().map(|&v| v as i32).sum::<i32>() + 2) >> 2) as u8;
    let m2 = ((top[4..8].iter().map(|&v| v as i32).sum::<i32>() + 2) >> 2) as u8;
    [m1, m1, m1, m1, m2, m2, m2, m2]
}

// ============================================================================
// 4x4 Luma Intra Prediction
// ============================================================================

#[inline(always)]
pub(crate) fn i4x4_dc_mean<S: RefSamples>(src: &S) -> u8 {
    let top = src.row_n::<4>(-1, 0);
    let left = read_col1::<4, _>(src, 0, -1);
    let sum: i32 = top
        .iter()
        .chain(left.iter())
        .map(|&v| v as i32)
        .sum::<i32>()
        + 4;
    (sum >> 3) as u8
}

#[inline(always)]
pub(crate) fn i4x4_dc_left_mean<S: RefSamples>(src: &S) -> u8 {
    let left = read_col1::<4, _>(src, 0, -1);
    let sum: i32 = left.iter().map(|&v| v as i32).sum::<i32>() + 2;
    (sum >> 2) as u8
}

#[inline(always)]
pub(crate) fn i4x4_dc_top_mean(top: &[u8; 4]) -> u8 {
    let sum: i32 = top.iter().map(|&v| v as i32).sum::<i32>() + 2;
    (sum >> 2) as u8
}

/// Diagonal Down-Left (DDL) 4x4 block, row-major; reads only the 8 top samples.
#[inline(always)]
pub(crate) fn i4x4_ddl_from_top(top: &[u8; 8]) -> [u8; 16] {
    let t = |i: usize| top[i] as i32;
    let ddl0 = ((2 + t(0) + t(2) + (t(1) << 1)) >> 2) as u8;
    let ddl1 = ((2 + t(1) + t(3) + (t(2) << 1)) >> 2) as u8;
    let ddl2 = ((2 + t(2) + t(4) + (t(3) << 1)) >> 2) as u8;
    let ddl3 = ((2 + t(3) + t(5) + (t(4) << 1)) >> 2) as u8;
    let ddl4 = ((2 + t(4) + t(6) + (t(5) << 1)) >> 2) as u8;
    let ddl5 = ((2 + t(5) + t(7) + (t(6) << 1)) >> 2) as u8;
    let ddl6 = ((2 + t(6) + t(7) + (t(7) << 1)) >> 2) as u8;
    [
        ddl0, ddl1, ddl2, ddl3, ddl1, ddl2, ddl3, ddl4, ddl2, ddl3, ddl4, ddl5, ddl3, ddl4, ddl5,
        ddl6,
    ]
}

/// Diagonal Down-Right (DDR) 4x4 block, row-major.
#[inline(always)]
pub(crate) fn i4x4_ddr<S: RefSamples>(src: &S) -> [u8; 16] {
    let lt = src.at(-1, -1) as i32;
    let l0 = src.at(-1, 0) as i32;
    let l1 = src.at(-1, 1) as i32;
    let l2 = src.at(-1, 2) as i32;
    let l3 = src.at(-1, 3) as i32;
    let top = src.row_n::<4>(-1, 0);
    let (t0, t1, t2, t3) = (top[0] as i32, top[1] as i32, top[2] as i32, top[3] as i32);
    let tl0 = 1 + lt + l0;
    let lt0 = 1 + lt + t0;
    let t01 = 1 + t0 + t1;
    let t12 = 1 + t1 + t2;
    let t23 = 1 + t2 + t3;
    let l01 = 1 + l0 + l1;
    let l12 = 1 + l1 + l2;
    let l23 = 1 + l2 + l3;
    let ddr0 = ((tl0 + lt0) >> 2) as u8;
    let ddr1 = ((lt0 + t01) >> 2) as u8;
    let ddr2 = ((t01 + t12) >> 2) as u8;
    let ddr3 = ((t12 + t23) >> 2) as u8;
    let ddr4 = ((tl0 + l01) >> 2) as u8;
    let ddr5 = ((l01 + l12) >> 2) as u8;
    let ddr6 = ((l12 + l23) >> 2) as u8;
    [
        ddr0, ddr1, ddr2, ddr3, ddr4, ddr0, ddr1, ddr2, ddr5, ddr4, ddr0, ddr1, ddr6, ddr5, ddr4,
        ddr0,
    ]
}

/// Vertical Right (VR) 4x4 block, row-major.
///
/// Reads only `l0..l2` on the left (`L3` is never read, matching `REACH_I4X4_VR`).
#[inline(always)]
pub(crate) fn i4x4_vr<S: RefSamples>(src: &S) -> [u8; 16] {
    let lt = src.at(-1, -1) as i32;
    let l0 = src.at(-1, 0) as i32;
    let l1 = src.at(-1, 1) as i32;
    let l2 = src.at(-1, 2) as i32;
    let top = src.row_n::<4>(-1, 0);
    let (t0, t1, t2, t3) = (top[0] as i32, top[1] as i32, top[2] as i32, top[3] as i32);
    let vr0 = ((1 + lt + t0) >> 1) as u8;
    let vr1 = ((1 + t0 + t1) >> 1) as u8;
    let vr2 = ((1 + t1 + t2) >> 1) as u8;
    let vr3 = ((1 + t2 + t3) >> 1) as u8;
    let vr4 = ((2 + l0 + (lt << 1) + t0) >> 2) as u8;
    let vr5 = ((2 + lt + (t0 << 1) + t1) >> 2) as u8;
    let vr6 = ((2 + t0 + (t1 << 1) + t2) >> 2) as u8;
    let vr7 = ((2 + t1 + (t2 << 1) + t3) >> 2) as u8;
    let vr8 = ((2 + lt + (l0 << 1) + l1) >> 2) as u8;
    let vr9 = ((2 + l0 + (l1 << 1) + l2) >> 2) as u8;
    [
        vr0, vr1, vr2, vr3, vr4, vr5, vr6, vr7, vr8, vr0, vr1, vr2, vr9, vr4, vr5, vr6,
    ]
}

/// Horizontal Down (HD) 4x4 block, row-major.
///
/// Reads only `t0..t2` above (`T3` is never read, matching `REACH_I4X4_HD`).
#[inline(always)]
pub(crate) fn i4x4_hd<S: RefSamples>(src: &S) -> [u8; 16] {
    let lt = src.at(-1, -1) as i32;
    let l0 = src.at(-1, 0) as i32;
    let l1 = src.at(-1, 1) as i32;
    let l2 = src.at(-1, 2) as i32;
    let l3 = src.at(-1, 3) as i32;
    let top = src.row_n::<3>(-1, 0);
    let (t0, t1, t2) = (top[0] as i32, top[1] as i32, top[2] as i32);
    let hd0 = ((1 + lt + l0) >> 1) as u8;
    let hd1 = ((2 + lt + (l0 << 1) + l1) >> 2) as u8;
    let hd2 = ((1 + l0 + l1) >> 1) as u8;
    let hd3 = ((2 + l0 + (l1 << 1) + l2) >> 2) as u8;
    let hd4 = ((1 + l1 + l2) >> 1) as u8;
    let hd5 = ((2 + l1 + (l2 << 1) + l3) >> 2) as u8;
    let hd6 = ((1 + l2 + l3) >> 1) as u8;
    let hd7 = ((2 + l0 + (lt << 1) + t0) >> 2) as u8;
    let hd8 = ((2 + lt + (t0 << 1) + t1) >> 2) as u8;
    let hd9 = ((2 + t0 + (t1 << 1) + t2) >> 2) as u8;
    [
        hd0, hd7, hd8, hd9, hd2, hd1, hd0, hd7, hd4, hd3, hd2, hd1, hd6, hd5, hd4, hd3,
    ]
}

/// Vertical Left (VL) 4x4 block, row-major; reads only the 7 top samples (`T0..T6`).
#[inline(always)]
pub(crate) fn i4x4_vl_from_top(top: &[u8; 7]) -> [u8; 16] {
    let t = |i: usize| top[i] as i32;
    let vl0 = ((1 + t(0) + t(1)) >> 1) as u8;
    let vl1 = ((1 + t(1) + t(2)) >> 1) as u8;
    let vl2 = ((1 + t(2) + t(3)) >> 1) as u8;
    let vl3 = ((1 + t(3) + t(4)) >> 1) as u8;
    let vl4 = ((1 + t(4) + t(5)) >> 1) as u8;
    let vl5 = ((2 + t(0) + (t(1) << 1) + t(2)) >> 2) as u8;
    let vl6 = ((2 + t(1) + (t(2) << 1) + t(3)) >> 2) as u8;
    let vl7 = ((2 + t(2) + (t(3) << 1) + t(4)) >> 2) as u8;
    let vl8 = ((2 + t(3) + (t(4) << 1) + t(5)) >> 2) as u8;
    let vl9 = ((2 + t(4) + (t(5) << 1) + t(6)) >> 2) as u8;
    [
        vl0, vl1, vl2, vl3, vl5, vl6, vl7, vl8, vl1, vl2, vl3, vl4, vl6, vl7, vl8, vl9,
    ]
}

/// Horizontal Up (HU) 4x4 block, row-major.
#[inline(always)]
pub(crate) fn i4x4_hu<S: RefSamples>(src: &S) -> [u8; 16] {
    let l0 = src.at(-1, 0) as i32;
    let l1 = src.at(-1, 1) as i32;
    let l2 = src.at(-1, 2) as i32;
    let l3 = src.at(-1, 3) as i32;
    let l01 = 1 + l0 + l1;
    let l12 = 1 + l1 + l2;
    let l23 = 1 + l2 + l3;
    let hu0 = (l01 >> 1) as u8;
    let hu1 = ((l01 + l12) >> 2) as u8;
    let hu2 = (l12 >> 1) as u8;
    let hu3 = ((l12 + l23) >> 2) as u8;
    let hu4 = (l23 >> 1) as u8;
    let hu5 = ((1 + l23 + (l3 << 1)) >> 2) as u8;
    let l3 = l3 as u8;
    [
        hu0, hu1, hu2, hu3, hu2, hu3, hu4, hu5, hu4, hu5, l3, l3, l3, l3, l3, l3,
    ]
}

/// Loads the 13 boundary neighbours of `rec` (`(-1..8, -1)` and `(-1, 0..4)`) and the
/// packed 4x4 source block `(0..4, 0..4)` of `enc`, writing all nine standard I4x4 luma
/// prediction blocks into `preds`.
#[allow(dead_code)] // Shared by `i4x4_sad9_scalar` and `i4x4_satd9_scalar`.
#[inline(always)]
fn i4x4_fill_preds9_and_src(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [u8; 16] {
    let [lt, t0, t1, t2, t3, t4, t5, t6, t7] = rec.row_n::<9>(-1, -1);
    let [l0, l1, l2, l3] = read_col1::<4, _>(rec, 0, -1);
    let enc_span = enc.span::<4, 4>(0, 0);
    let (q, st) = enc_span.all_1_quad::<4>();
    let (e0, e1, e2, e3) = <PlaneCursor<'_> as RefSamples>::Span::read_quad::<4>(q, st);
    let src = [
        e0[0], e0[1], e0[2], e0[3], e1[0], e1[1], e1[2], e1[3], e2[0], e2[1], e2[2], e2[3], e3[0],
        e3[1], e3[2], e3[3],
    ];
    let e = [
        l3, l3, l2, l1, l0, lt, t0, t1, t2, t3, t4, t5, t6, t7, t7, t7,
    ];
    let p = |i: usize| ((e[i] as i32 + e[i + 1] as i32 + 1) >> 1) as u8;
    let f = |i: usize| ((e[i] as i32 + (e[i + 1] as i32) * 2 + e[i + 2] as i32 + 2) >> 2) as u8;
    let dc = ((t0 as i32
        + t1 as i32
        + t2 as i32
        + t3 as i32
        + l0 as i32
        + l1 as i32
        + l2 as i32
        + l3 as i32
        + 4)
        >> 3) as u8;
    *preds = [
        // 0: V
        [
            t0, t1, t2, t3, t0, t1, t2, t3, t0, t1, t2, t3, t0, t1, t2, t3,
        ],
        // 1: H
        [
            l0, l0, l0, l0, l1, l1, l1, l1, l2, l2, l2, l2, l3, l3, l3, l3,
        ],
        // 2: DC
        [dc; 16],
        // 3: DDL
        [
            f(6),
            f(7),
            f(8),
            f(9),
            f(7),
            f(8),
            f(9),
            f(10),
            f(8),
            f(9),
            f(10),
            f(11),
            f(9),
            f(10),
            f(11),
            f(12),
        ],
        // 4: DDR
        [
            f(4),
            f(5),
            f(6),
            f(7),
            f(3),
            f(4),
            f(5),
            f(6),
            f(2),
            f(3),
            f(4),
            f(5),
            f(1),
            f(2),
            f(3),
            f(4),
        ],
        // 5: VR
        [
            p(5),
            p(6),
            p(7),
            p(8),
            f(4),
            f(5),
            f(6),
            f(7),
            f(3),
            p(5),
            p(6),
            p(7),
            f(2),
            f(4),
            f(5),
            f(6),
        ],
        // 6: HD
        [
            p(4),
            f(4),
            f(5),
            f(6),
            p(3),
            f(3),
            p(4),
            f(4),
            p(2),
            f(2),
            p(3),
            f(3),
            p(1),
            f(1),
            p(2),
            f(2),
        ],
        // 7: VL
        [
            p(6),
            p(7),
            p(8),
            p(9),
            f(6),
            f(7),
            f(8),
            f(9),
            p(7),
            p(8),
            p(9),
            p(10),
            f(7),
            f(8),
            f(9),
            f(10),
        ],
        // 8: HU
        [
            p(3),
            f(2),
            p(2),
            f(1),
            p(2),
            f(1),
            p(1),
            f(0),
            p(1),
            f(0),
            p(0),
            p(0),
            p(0),
            p(0),
            p(0),
            p(0),
        ],
    ];
    src
}

/// Computes all nine standard I4x4 luma prediction blocks and their raw 4x4 SADs
/// (without lambda), indexed by mode (`V=0, H=1, DC=2, DDL=3, DDR=4, VR=5, HD=6, VL=7,
/// HU=8`).
///
/// Writes each packed 4x4 prediction into `preds[mode]` so the caller can copy the
/// winning block directly without an indirect predictor call or re-reading `rec`.
///
/// Reads the 13 boundary neighbours of `rec` — `(-1..8, -1)` (top-left corner plus eight
/// top samples) and `(-1, 0..4)` (four left samples) — and the 4x4 source block `(0..4,
/// 0..4)` of `enc`. For 7-mode blocks where top-right samples are logically unavailable,
/// `DDL` and `VL` are still computed from `(4..8, -1)` (covered by the encoder plane's
/// horizontal padding) and ignored by the caller.
#[allow(dead_code)] // Scalar backend for `simd::scalar`, non-SSSE3 x86, and SIMD parity tests.
#[inline(always)]
pub fn i4x4_sad9_scalar(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [i32; 9] {
    let src = i4x4_fill_preds9_and_src(preds, rec, enc);
    let mut out = [0i32; 9];
    for m in 0..9 {
        let mut s = 0i32;
        for k in 0..16 {
            s += (preds[m][k] as i32 - src[k] as i32).abs();
        }
        out[m] = s;
    }
    out
}

/// Computes all nine standard I4x4 luma prediction blocks and their raw 4x4 Hadamard
/// SATDs (without lambda), indexed by mode (`V=0, H=1, DC=2, DDL=3, DDR=4, VR=5, HD=6,
/// VL=7, HU=8`).
///
/// Matches [`crate::encoder::sample::satd_4x4`] on every mode and writes each packed 4x4
/// prediction into `preds[mode]`. Reads the same 13 boundary neighbours of `rec`
/// (`(-1..8, -1)` and `(-1, 0..4)`) and 4x4 block `(0..4, 0..4)` of `enc` as
/// [`i4x4_sad9_scalar`]. For 6-mode (`kiOffset == 11`, top-left unavailable) and 7-mode
/// (`kiOffset == 7`, top-right unavailable) blocks, the unavailable modes are still
/// computed from in-bounds padding and ignored by the caller.
#[allow(dead_code)] // Scalar backend for `simd::scalar`, non-SSSE3 x86, and SIMD parity tests.
#[inline(always)]
pub fn i4x4_satd9_scalar(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [i32; 9] {
    let src = i4x4_fill_preds9_and_src(preds, rec, enc);
    let mut out = [0i32; 9];
    for m in 0..9 {
        let p = &preds[m];
        let mut mix = [[0i32; 4]; 4];
        for r in 0..4 {
            let o = r * 4;
            let d0 = p[o] as i32 - src[o] as i32;
            let d1 = p[o + 1] as i32 - src[o + 1] as i32;
            let d2 = p[o + 2] as i32 - src[o + 2] as i32;
            let d3 = p[o + 3] as i32 - src[o + 3] as i32;
            let s0 = d0 + d2;
            let s1 = d1 + d3;
            let s2 = d0 - d2;
            let s3 = d1 - d3;
            mix[r] = [s0 + s1, s2 + s3, s2 - s3, s0 - s1];
        }
        let mut satd = 0i32;
        for c in 0..4 {
            let s0 = mix[0][c] + mix[2][c];
            let s1 = mix[1][c] + mix[3][c];
            let s2 = mix[0][c] - mix[2][c];
            let s3 = mix[1][c] - mix[3][c];
            satd += (s0 + s1).abs() + (s2 + s3).abs() + (s2 - s3).abs() + (s0 - s1).abs();
        }
        out[m] = (satd + 1) >> 1;
    }
    out
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::plane::PaddedPlane;

    #[test]
    fn test_i16x16_luma_pred_v() {
        let mut plane = PaddedPlane::new(16, 16, 8, 32);
        for i in 0..16isize {
            plane.set(i, -1, (10 + i) as u8);
        }

        let mut pred_buf_c = [0u8; 256];
        let top: [u8; 16] = core::array::from_fn(|i| plane.at(i as isize, -1));
        i16x16_luma_pred_v(&mut pred_buf_c, &top);

        for row in 0..16 {
            for col in 0..16 {
                let expected = (10 + col) as u8;
                assert_eq!(pred_buf_c[row * 16 + col], expected);
            }
        }
    }

    #[test]
    fn test_i16x16_luma_pred_h() {
        let mut plane = PaddedPlane::new(16, 16, 8, 32);
        for y in 0..16isize {
            plane.set(-1, y, (50 + y) as u8);
        }

        let mut pred_buf_c = [0u8; 256];
        i16x16_luma_pred_h(&mut pred_buf_c, &plane.cursor(0, 0));

        for row in 0..16 {
            for col in 0..16 {
                let expected = (50 + row) as u8;
                assert_eq!(pred_buf_c[row * 16 + col], expected);
            }
        }
    }

    #[test]
    fn test_pred_h_in_place_tight_stride() {
        // With `stride == 4` and `center == 1`, row 0's write (bytes 1..5) overlaps
        // `(-1, 1)` at index 4. `pred_h_in_place` must read all left samples before
        // writing any row so row 1..3 keep their original left neighbours.
        let mut buf = [0u8; 17];
        buf[0] = 10; // (-1, 0)
        buf[4] = 20; // (-1, 1)
        buf[8] = 30; // (-1, 2)
        buf[12] = 40; // (-1, 3)
        let mut cur = PlaneCursorMut::new(&mut buf, 1, 4);
        pred_h_in_place::<4>(&mut cur);
        assert_eq!(&buf[1..5], &[10, 10, 10, 10]);
        assert_eq!(&buf[5..9], &[20, 20, 20, 20]);
        assert_eq!(&buf[9..13], &[30, 30, 30, 30]);
        assert_eq!(&buf[13..17], &[40, 40, 40, 40]);
    }
}
