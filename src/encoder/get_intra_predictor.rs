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

//! `codec/encoder/core/src/get_intra_predictor.cpp` — the encoder's intra
//! prediction sample generators and the `WelsInitIntraPredFuncs` table filler.
//!
//! These are not the decoder's predictors in `decoder/get_intra_predictor.rs`: the
//! encoder's take a separate cursor into the reconstructed frame and write into a
//! packed prediction buffer (stride 4 for I4x4, 8 for chroma, 16 for I16x16), while
//! the decoder's predict in place through a single plane cursor. Same names, three
//! different functions. The two 16x16 modes shared with
//! `common/intra_pred_common.rs` (`V` and `H`) are imported rather than redefined.

#![allow(non_snake_case, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

use crate::common::intra_pred_common::{
    Packed, chroma_dc_left_means, chroma_dc_rows, chroma_dc_top_row_from_top, chroma_plane_coeffs,
    chroma_plane_fill_scalar, fill_chroma_dc_rows, fill_rows, i4x4_dc_left_mean, i4x4_dc_mean,
    i4x4_dc_top_mean, i4x4_ddl_from_top, i4x4_ddr, i4x4_hd, i4x4_hu, i4x4_vl_from_top, i4x4_vr,
    i16x16_dc_mean_both, i16x16_dc_mean_left, i16x16_dc_mean_top, i16x16_luma_pred_h,
    i16x16_luma_pred_v, i16x16_plane_coeffs, i16x16_plane_fill_scalar, pred_h,
};
use crate::encoder::svc_base_layer_md::{
    I4_PRED_DC, I4_PRED_DC_128, I4_PRED_DC_L, I4_PRED_DC_T, I4_PRED_DDL, I4_PRED_DDR, I4_PRED_H,
    I4_PRED_HD, I4_PRED_HU, I4_PRED_V, I4_PRED_VL, I4_PRED_VR,
};
use crate::encoder::wels_func_ptr_def::SWelsFuncPtrList;
use crate::safe::plane::{PlaneCursor, RefSamples};

use crate::common::cpu_core::WELS_CPU_SSE2;
/// The kernel set the dispatch sites below call: `simd::x86_64` or `simd::aarch64` by
/// default, `simd::scalar` under `--features scalar` or on a target with neither.
use crate::simd::kernels;

// ============================================================================
// Safe kernels
// ============================================================================
//
// Every predictor here has two surfaces with different rules:
//
//   * the destination is a *packed* candidate buffer — 16 bytes at an implicit
//     stride of 4 (I4x4), 64 at 8 (chroma), 256 at 16 (I16x16). It is one of the
//     mode-decision ping-pong halves, never a picture plane, so the reference
//     cursor's stride says nothing about it;
//   * the reference is the reconstructed plane, read at `x = -1` and `y = -1`
//     around the block. Those reads are in-allocation because a picture plane is
//     `PADDING_LENGTH`-padded on every side, and they are correct because the
//     availability tables `g_kiIntra16AvaliMode` / `g_kiIntra4AvailMode` /
//     `g_kiIntraChromaAvailMode` pick the candidate list from `uiNeighborIntra`,
//     which is why `…DcTop`, `…DcLeft`, `…DDLTop` and `…VLTop` exist.
//
// Reference shapes are per kernel: a predictor that reads only the row above takes
// `&[u8; N]` and so cannot touch the left column, while one that reads the left
// column takes `&impl RefSamples`. The reach table is `REACH_*` below, and
// `ref_span` is the only place a reach becomes a byte span.

// --- I4x4 luma: kernels ------------------------------------------------------
//
// Every mode assigns all sixteen destination positions. The index sets are written
// out rather than folded into a formula: they are the mode's whole identity.

/// C++: `WelsI4x4LumaPredV_c`, `codec/encoder/core/src/get_intra_predictor.cpp:79`.
///
/// Each of the four rows is the four samples above the block. Takes the top row
/// alone, so it cannot read to the left.
#[inline(always)]
pub fn i4x4_luma_pred_v(pred: &mut [u8; 16], top: &[u8; 4]) {
    fill_rows(&mut Packed::<4>(pred), 4, top);
}

/// C++: `WelsI4x4LumaPredH_c`, `:87`.
///
/// Row `y` is the sample at `(-1, y)` broadcast across it; reach
/// `REACH_I4X4_LEFT`, nothing above.
#[inline(always)]
pub fn i4x4_luma_pred_h(pred: &mut [u8; 16], reference: &impl RefSamples) {
    pred_h::<4, _, _>(reference, &mut Packed::<4>(pred), 4);
}

/// C++: `WelsI4x4LumaPredDc_c`, `:106`. Mean of the four left and four top
/// samples; reach `REACH_I4X4_DC`.
#[inline(always)]
pub fn i4x4_luma_pred_dc(pred: &mut [u8; 16], reference: &impl RefSamples) {
    pred.fill(i4x4_dc_mean(reference));
}

/// C++: `WelsI4x4LumaPredDcLeft_c`, `:114`. Mean of the four left samples only;
/// reach `REACH_I4X4_LEFT`.
#[inline(always)]
pub fn i4x4_luma_pred_dc_left(pred: &mut [u8; 16], reference: &impl RefSamples) {
    pred.fill(i4x4_dc_left_mean(reference));
}

/// C++: `WelsI4x4LumaPredDcTop_c`, `:121`. Mean of the four top samples only.
#[inline(always)]
pub fn i4x4_luma_pred_dc_top(pred: &mut [u8; 16], top: &[u8; 4]) {
    pred.fill(i4x4_dc_top_mean(top));
}

/// C++: `WelsI4x4LumaPredDcNA_c`, `:127`. Neither neighbour exists; the block
/// predicts flat mid-grey and takes no reference at all.
#[inline(always)]
pub fn i4x4_luma_pred_dc_na(pred: &mut [u8; 16]) {
    pred.fill(0x80);
}

/// C++: `WelsI4x4LumaPredDDL_c`, `:134` — diagonal down-left.
///
/// Reads **eight** samples of the row above: four past the block's right edge, which
/// is the reach that makes this mode conditional on the top-right neighbour.
#[inline(always)]
pub fn i4x4_luma_pred_ddl(pred: &mut [u8; 16], top: &[u8; 8]) {
    *pred = i4x4_ddl_from_top(top);
}

/// C++: `WelsI4x4LumaPredDDR_c`, `:186` — diagonal down-right. Reach
/// `REACH_I4X4_DDR`: the corner sample, four above and four left.
#[inline(always)]
pub fn i4x4_luma_pred_ddr(pred: &mut [u8; 16], reference: &impl RefSamples) {
    *pred = i4x4_ddr(reference);
}

/// C++: `WelsI4x4LumaPredVL_c`, `:228` — vertical left. **Seven** top samples, not
/// eight: `kuiVL9` is the last tap and it stops at `T6`.
#[inline(always)]
pub fn i4x4_luma_pred_vl(pred: &mut [u8; 16], top: &[u8; 7]) {
    *pred = i4x4_vl_from_top(top);
}

/// C++: `WelsI4x4LumaPredVR_c`, `:294` — vertical right. Reach `REACH_I4X4_VR`:
/// the corner, four above, and **three** left — `L3` is never read.
#[inline(always)]
pub fn i4x4_luma_pred_vr(pred: &mut [u8; 16], reference: &impl RefSamples) {
    *pred = i4x4_vr(reference);
}

/// C++: `WelsI4x4LumaPredHU_c`, `:332` — horizontal up. Reach
/// `REACH_I4X4_LEFT`: four left samples, nothing above.
#[inline(always)]
pub fn i4x4_luma_pred_hu(pred: &mut [u8; 16], reference: &impl RefSamples) {
    *pred = i4x4_hu(reference);
}

/// C++: `WelsI4x4LumaPredHD_c`, `:363` — horizontal down. Reach
/// `REACH_I4X4_HD`: the corner, **three** above, four left — `T3` is never read.
#[inline(always)]
pub fn i4x4_luma_pred_hd(pred: &mut [u8; 16], reference: &impl RefSamples) {
    *pred = i4x4_hd(reference);
}

// --- chroma 8x8: kernels -----------------------------------------------------

/// C++: `WelsIChromaPredV_c`, `:404`. Eight rows of the eight samples above.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
#[inline(always)]
pub fn chroma_pred_v(pred: &mut [u8; 64], top: &[u8; 8]) {
    fill_rows(&mut Packed::<8>(pred), 8, top);
}

/// C++: `WelsIChromaPredH_c`, `:417`. Row `y` is `(-1, y)` broadcast.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
#[inline(always)]
pub fn chroma_pred_h(pred: &mut [u8; 64], reference: &impl RefSamples) {
    pred_h::<8, _, _>(reference, &mut Packed::<8>(pred), 8);
}

/// C++: `WelsIChromaPredPlane_c`, `:433`. Reach `REACH_CHROMA_PLANE`.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
#[inline(always)]
pub fn chroma_pred_plane(pred: &mut [u8; 64], reference: &impl RefSamples) {
    let (top_shift, left_shift, lt_shift) = chroma_plane_coeffs(reference);
    chroma_plane_fill_scalar(&mut Packed::<8>(pred), top_shift, left_shift, lt_shift);
}

/// C++: `WelsIChromaPredDc_c`, `:457`. Four quadrant means over the eight top and
/// eight left samples; reach `REACH_CHROMA_DC`.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
#[inline(always)]
pub fn chroma_pred_dc(pred: &mut [u8; 64], reference: &impl RefSamples) {
    let (top, bot) = chroma_dc_rows(reference);
    fill_chroma_dc_rows(&mut Packed::<8>(pred), &top, &bot);
}

/// C++: `WelsIChromaPredDcLeft_c`, `:489`. Reach `REACH_CHROMA_LEFT` — the top
/// half of the block takes the mean of `L0..L3`, the bottom half `L4..L7`.
#[inline(always)]
pub fn chroma_pred_dc_left(pred: &mut [u8; 64], reference: &impl RefSamples) {
    let (up, down) = chroma_dc_left_means(reference);
    pred[..32].fill(up);
    pred[32..].fill(down);
}

/// C++: `WelsIChromaPredDcTop_c`, `:512`. The left and right halves of every row
/// take the means of `T0..T3` and `T4..T7`; reads only the row above.
#[inline(always)]
pub fn chroma_pred_dc_top(pred: &mut [u8; 64], top: &[u8; 8]) {
    let row = chroma_dc_top_row_from_top(top);
    fill_rows(&mut Packed::<8>(pred), 8, &row);
}

/// C++: `WelsIChromaPredDcNA_c`, `:529`. Neither neighbour exists.
#[inline(always)]
pub fn chroma_pred_dc_na(pred: &mut [u8; 64]) {
    pred.fill(0x80);
}

// --- I16x16 luma: kernels ----------------------------------------------------
//
// The vertical and horizontal modes live in `common/intra_pred_common.rs`, shared
// with the decoder; `WelsInitIntraPredFuncs` installs those two by import.

/// C++: `WelsI16x16LumaPredPlane_c`, `:542`. Reach `REACH_I16X16_PLANE`.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
#[inline(always)]
pub fn i16x16_luma_pred_plane(pred: &mut [u8; 256], reference: &impl RefSamples) {
    let (top_shift, left_shift, lt_shift) = i16x16_plane_coeffs(reference);
    i16x16_plane_fill_scalar(&mut Packed::<16>(pred), top_shift, left_shift, lt_shift);
}

/// C++: `WelsI16x16LumaPredDc_c`, `:566`. Mean of the sixteen top and sixteen left
/// samples; reach `REACH_I16X16_DC`.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
#[inline(always)]
pub fn i16x16_luma_pred_dc(pred: &mut [u8; 256], reference: &impl RefSamples) {
    pred.fill(i16x16_dc_mean_both(reference));
}

/// C++: `WelsI16x16LumaPredDcTop_c`, `:582`. Sixteen top samples only.
#[inline(always)]
pub fn i16x16_luma_pred_dc_top(pred: &mut [u8; 256], top: &[u8; 16]) {
    pred.fill(i16x16_dc_mean_top(top));
}

/// C++: `WelsI16x16LumaPredDcLeft_c`, `:595`. Reach `REACH_I16X16_LEFT` —
/// sixteen left samples only.
#[inline(always)]
pub fn i16x16_luma_pred_dc_left(pred: &mut [u8; 256], reference: &impl RefSamples) {
    pred.fill(i16x16_dc_mean_left(reference));
}

/// C++: `WelsI16x16LumaPredDcNA_c`, `:610`. Neither neighbour exists.
#[inline(always)]
pub fn i16x16_luma_pred_dc_na(pred: &mut [u8; 256]) {
    pred.fill(0x80);
}
// ============================================================================
// C ABI shims
// ============================================================================
//
// Each shim takes off the cursor the samples its own kernel reads — nothing at all
// for the three `DcNA` modes — and hands them, with the packed destination, to the
// safe kernel above. Each note names only the samples that kernel reads; those are
// the `REACH_*` constants.
//
// `rec` is a cursor anchored at sample `(0, 0)` of the block in the reconstructed
// plane. Reads at `x = -1` and `y = -1` stay inside the allocation because picture
// planes carry `PADDING_LENGTH` samples of border on every side (32 luma, 16
// chroma), so the padded prefix is part of the same cell slice; an anchor that
// leaves no room for a kernel's reach panics at the slice index rather than reading
// out of bounds, which is what each `# Panics` below says.
//
// The reads are correct because mode decision indexes `g_kiIntra4AvailMode` /
// `g_kiIntra16AvaliMode` / `g_kiIntraChromaAvailMode` with the block's neighbour
// mask and only offers modes whose neighbours exist (`WelsMdI4x4Fast`, `WelsMdI16x16`);
// that correspondence is asserted offset by offset in
// `reach_table_agrees_with_the_availability_tables`.
//
// `pred` is a packed candidate buffer — 16 bytes for I4x4, 64 for chroma, 256 for
// I16x16, at implicit strides of 4, 8 and 16, about which the cursor's own stride
// says nothing. Every kernel writes all of it and not a byte more.

// --- I4x4 luma ---------------------------------------------------------------

/// C++: `WelsI4x4LumaPredV_c`, `get_intra_predictor.cpp:79`.
///
/// Reads `REACH_I4X4_TOP`: the four samples of the row above, at `(0..4, -1)`
/// from the anchor, and nothing to the left.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredV_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_v(pred, &rec.row_n::<4>(-1, 0))
}

/// C++: `WelsI4x4LumaPredH_c`, `:87`.
///
/// Reads `REACH_I4X4_LEFT`: the four samples at `(-1, 0..4)`, the column left of
/// the block, never the row above.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredH_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_h(pred, rec) // reach: REACH_I4X4_LEFT
}

/// C++: `WelsI4x4LumaPredDc_c`, `:106`.
///
/// Reads `REACH_I4X4_DC`: four samples above at `(0..4, -1)` and four to the
/// left at `(-1, 0..4)`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredDc_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_dc(pred, rec) // reach: REACH_I4X4_DC
}

/// C++: `WelsI4x4LumaPredDcLeft_c`, `:114`.
///
/// Reads `REACH_I4X4_LEFT` — the four samples at `(-1, 0..4)`, the mode offered
/// when the row above is unavailable.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredDcLeft_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_dc_left(pred, rec) // reach: REACH_I4X4_LEFT
}

/// C++: `WelsI4x4LumaPredDcTop_c`, `:121`.
///
/// Reads `REACH_I4X4_TOP`: the four samples at `(0..4, -1)` — the mirror of
/// [`WelsI4x4LumaPredDcLeft_c`], offered when the left column is unavailable.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredDcTop_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_dc_top(pred, &rec.row_n::<4>(-1, 0))
}

/// C++: `WelsI4x4LumaPredDcNA_c`, `:127`.
///
/// Reads nothing (`REACH_NONE`) — neither neighbour exists; the reference
/// parameter is kept only to fit the dispatch table's signature.
pub fn WelsI4x4LumaPredDcNA_c(pred: &mut [u8; 16], _rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_dc_na(pred)
}

/// C++: `WelsI4x4LumaPredDDL_c`, `:134` — diagonal down-left.
///
/// Reads `REACH_I4X4_TOP8`: **eight** samples of the row above, `(0..8, -1)` —
/// four past the block's right edge, which is why `g_kiIntra4AvailMode` offers this
/// mode only at offsets whose top-right bit is set.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredDDL_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_ddl(pred, &rec.row_n::<8>(-1, 0))
}

/// C++: `WelsI4x4LumaPredDDR_c`, `:186` — diagonal down-right.
///
/// Reads `REACH_I4X4_DDR`: the corner at `(-1, -1)`, four samples above at
/// `(0..4, -1)` and four to the left at `(-1, 0..4)`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredDDR_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_ddr(pred, rec) // reach: REACH_I4X4_DDR
}

/// C++: `WelsI4x4LumaPredVL_c`, `:228` — vertical left.
///
/// Reads `REACH_I4X4_TOP7`: **seven** samples of the row above, `(0..7, -1)` —
/// three past the block's right edge, not four: the last tap (`vl9`) stops at `T6`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredVL_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_vl(pred, &rec.row_n::<7>(-1, 0))
}

/// C++: `WelsI4x4LumaPredVR_c`, `:294` — vertical right.
///
/// Reads `REACH_I4X4_VR`: the corner at `(-1, -1)`, four samples above and
/// **three** to the left — `L3`, at `(-1, 3)`, is never read.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredVR_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_vr(pred, rec) // reach: REACH_I4X4_VR
}

/// C++: `WelsI4x4LumaPredHU_c`, `:332` — horizontal up.
///
/// Reads `REACH_I4X4_LEFT` — the four samples at `(-1, 0..4)`, nothing above.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredHU_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_hu(pred, rec) // reach: REACH_I4X4_LEFT
}

/// C++: `WelsI4x4LumaPredHD_c`, `:363` — horizontal down.
///
/// Reads `REACH_I4X4_HD`: the corner at `(-1, -1)`, **three** samples above
/// (`T3` is never read) and four to the left.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI4x4LumaPredHD_c(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    i4x4_luma_pred_hd(pred, rec) // reach: REACH_I4X4_HD
}

// --- chroma 8x8 --------------------------------------------------------------

/// C++: `WelsIChromaPredV_c`, `:404`.
///
/// Reads `REACH_CHROMA_TOP`: the eight samples of the row above, `(0..8, -1)`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsIChromaPredV_c(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    chroma_pred_v(pred, &rec.row_n::<8>(-1, 0))
}

/// C++: `WelsIChromaPredH_c`, `:417`.
///
/// Reads `REACH_CHROMA_LEFT`: the eight samples at `(-1, 0..8)`, nothing above.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsIChromaPredH_c(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    chroma_pred_h(pred, rec) // reach: REACH_CHROMA_LEFT
}

/// C++: `WelsIChromaPredPlane_c`, `:433`.
///
/// Reads `REACH_CHROMA_PLANE`: the corner at `(-1, -1)`, eight samples above at
/// `(0..8, -1)` and eight to the left at `(-1, 0..8)`. The corner is reached by the
/// `at(2 - i, -1)` and `at(-1, 2 - i)` arms at `i == 3`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsIChromaPredPlane_c(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    chroma_pred_plane(pred, rec) // reach: REACH_CHROMA_PLANE
}

/// C++: `WelsIChromaPredDc_c`, `:457`.
///
/// Reads `REACH_CHROMA_DC`: eight samples above at `(0..8, -1)` and eight to the
/// left at `(-1, 0..8)`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsIChromaPredDc_c(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    chroma_pred_dc(pred, rec) // reach: REACH_CHROMA_DC
}

/// C++: `WelsIChromaPredDcLeft_c`, `:489`.
///
/// Reads `REACH_CHROMA_LEFT` — the eight samples at `(-1, 0..8)`, nothing above.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsIChromaPredDcLeft_c(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    chroma_pred_dc_left(pred, rec) // reach: REACH_CHROMA_LEFT
}

/// C++: `WelsIChromaPredDcTop_c`, `:512`.
///
/// Reads `REACH_CHROMA_TOP`: the eight samples at `(0..8, -1)`, nothing to the
/// left.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsIChromaPredDcTop_c(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    chroma_pred_dc_top(pred, &rec.row_n::<8>(-1, 0))
}

/// C++: `WelsIChromaPredDcNA_c`, `:529`.
///
/// Reads nothing (`REACH_NONE`) — neither neighbour exists; the reference
/// parameter is kept only to fit the dispatch table's signature.
pub fn WelsIChromaPredDcNA_c(pred: &mut [u8; 64], _rec: &PlaneCursor<'_>) {
    chroma_pred_dc_na(pred)
}

// --- I16x16 luma -------------------------------------------------------------

/// C++: `WelsI16x16LumaPredPlane_c`, `:542`.
///
/// Reads `REACH_I16X16_PLANE`: the corner at `(-1, -1)`, sixteen samples above at
/// `(0..16, -1)` and sixteen to the left at `(-1, 0..16)` — the corner via the
/// `at(6 - i, -1)` and `at(-1, 6 - i)` arms at `i == 7`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsI16x16LumaPredPlane_c(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_plane(pred, rec) // reach: REACH_I16X16_PLANE
}

/// C++: `WelsI16x16LumaPredDc_c`, `:566`.
///
/// Reads `REACH_I16X16_DC`: sixteen samples above at `(0..16, -1)` and sixteen to
/// the left at `(-1, 0..16)`.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsI16x16LumaPredDc_c(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_dc(pred, rec) // reach: REACH_I16X16_DC
}

/// C++: `WelsI16x16LumaPredDcTop_c`, `:582`.
///
/// Reads `REACH_I16X16_TOP`: the sixteen samples at `(0..16, -1)`, nothing to the
/// left.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI16x16LumaPredDcTop_c(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_dc_top(pred, &rec.row_n::<16>(-1, 0))
}

/// C++: `WelsI16x16LumaPredDcLeft_c`, `:595`.
///
/// Reads `REACH_I16X16_LEFT` — the sixteen samples at `(-1, 0..16)`, nothing
/// above.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
pub fn WelsI16x16LumaPredDcLeft_c(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_dc_left(pred, rec) // reach: REACH_I16X16_LEFT
}

/// C++: `WelsI16x16LumaPredDcNA_c`, `:610`.
///
/// Reads nothing (`REACH_NONE`) — neither neighbour exists; the reference
/// parameter is kept only to fit the dispatch table's signature.
pub fn WelsI16x16LumaPredDcNA_c(pred: &mut [u8; 256], _rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_dc_na(pred)
}

/// C++: `WelsI16x16LumaPredV_c`, `codec/common/src/intra_pred_common.cpp` — mode 0,
/// vertical. The kernel stays in `common`.
///
/// Reads `REACH_I16X16_TOP`: the sixteen samples of the row above, and nothing
/// else — in particular never to the left.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsI16x16LumaPredV_c(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_v(pred, &rec.row_n::<16>(-1, 0))
}

/// C++: `WelsI16x16LumaPredH_c`, `codec/common/src/intra_pred_common.cpp` — mode 1,
/// horizontal. The kernel stays in `common`.
///
/// Reads `REACH_I16X16_LEFT`: one sample per row at `x = -1`, never the row
/// above.
///
/// # Panics
/// If `rec` is anchored so that this reach leaves the plane.
#[allow(dead_code)] // Scalar reference backend for `simd::scalar` and SIMD parity tests.
pub fn WelsI16x16LumaPredH_c(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    i16x16_luma_pred_h(pred, rec)
}

/// `get_intra_predictor.cpp:614`. Installs the scalar I4x4 predictor table, then
/// overrides it with the SIMD kernels when `kuiCpuFlag` carries `WELS_CPU_SSE2`.
pub fn WelsInitIntraPredFuncs(pFuncList: &mut SWelsFuncPtrList, kuiCpuFlag: u32) {
    let fl = pFuncList;

    fl.pfGetLumaI4x4Pred[I4_PRED_V as usize] = Some(WelsI4x4LumaPredV_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_H as usize] = Some(WelsI4x4LumaPredH_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_DC as usize] = Some(WelsI4x4LumaPredDc_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_DC_L as usize] = Some(WelsI4x4LumaPredDcLeft_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_DC_T as usize] = Some(WelsI4x4LumaPredDcTop_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_DC_128 as usize] = Some(WelsI4x4LumaPredDcNA_c);

    fl.pfGetLumaI4x4Pred[I4_PRED_DDL as usize] = Some(WelsI4x4LumaPredDDL_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_DDR as usize] = Some(WelsI4x4LumaPredDDR_c);

    fl.pfGetLumaI4x4Pred[I4_PRED_VL as usize] = Some(WelsI4x4LumaPredVL_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_VR as usize] = Some(WelsI4x4LumaPredVR_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_HU as usize] = Some(WelsI4x4LumaPredHU_c);
    fl.pfGetLumaI4x4Pred[I4_PRED_HD as usize] = Some(WelsI4x4LumaPredHD_c);

    if (kuiCpuFlag & WELS_CPU_SSE2) != 0 {
        use kernels::intra_pred::*;
        fl.pfGetLumaI4x4Pred[I4_PRED_V as usize] = Some(enc_i4x4_luma_pred_v);
        fl.pfGetLumaI4x4Pred[I4_PRED_H as usize] = Some(enc_i4x4_luma_pred_h);
        fl.pfGetLumaI4x4Pred[I4_PRED_DC as usize] = Some(enc_i4x4_luma_pred_dc);
        fl.pfGetLumaI4x4Pred[I4_PRED_DDL as usize] = Some(enc_i4x4_luma_pred_ddl);
        fl.pfGetLumaI4x4Pred[I4_PRED_DDR as usize] = Some(enc_i4x4_luma_pred_ddr);
        fl.pfGetLumaI4x4Pred[I4_PRED_VL as usize] = Some(enc_i4x4_luma_pred_vl);
        fl.pfGetLumaI4x4Pred[I4_PRED_VR as usize] = Some(enc_i4x4_luma_pred_vr);
        fl.pfGetLumaI4x4Pred[I4_PRED_HU as usize] = Some(enc_i4x4_luma_pred_hu);
        fl.pfGetLumaI4x4Pred[I4_PRED_HD as usize] = Some(enc_i4x4_luma_pred_hd);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::svc_base_layer_md::{
        C_PRED_DC, C_PRED_DC_128, C_PRED_DC_L, C_PRED_DC_T, C_PRED_H, C_PRED_P, C_PRED_V,
    };
    use crate::encoder::svc_mode_decision::{
        I16_PRED_DC, I16_PRED_DC_128, I16_PRED_DC_L, I16_PRED_DC_T, I16_PRED_H, I16_PRED_P,
        I16_PRED_V,
    };
    use crate::safe::plane::PaddedPlane;

    const I4_PRED_DDL_TOP: i8 = 12;
    const I4_PRED_VL_TOP: i8 = 13;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Reach {
        top: usize,
        left: usize,
        corner: bool,
    }

    impl Reach {
        const fn new(top: usize, left: usize, corner: bool) -> Self {
            Self { top, left, corner }
        }
    }

    #[inline(always)]
    fn ref_span(stride: usize, reach: Reach) -> (usize, usize) {
        let s = stride as isize;
        let (mut lo, mut hi) = if reach.corner {
            (-s - 1, -s)
        } else if reach.top > 0 {
            (-s, -s + reach.top as isize)
        } else if reach.left > 0 {
            (-1, (reach.left as isize - 1) * s)
        } else {
            return (0, 0);
        };
        if reach.top > 0 {
            lo = lo.min(-s);
            hi = hi.max(-s + reach.top as isize);
        }
        if reach.left > 0 {
            lo = lo.min(-1);
            hi = hi.max((reach.left as isize - 1) * s);
        }
        ((hi - lo) as usize, (-lo) as usize)
    }

    const REACH_NONE: Reach = Reach::new(0, 0, false);
    const REACH_I4X4_TOP: Reach = Reach::new(4, 0, false);
    const REACH_I4X4_TOP7: Reach = Reach::new(7, 0, false);
    const REACH_I4X4_TOP8: Reach = Reach::new(8, 0, false);
    const REACH_I4X4_LEFT: Reach = Reach::new(0, 4, false);
    const REACH_I4X4_DC: Reach = Reach::new(4, 4, false);
    const REACH_I4X4_DDR: Reach = Reach::new(4, 4, true);
    const REACH_I4X4_VR: Reach = Reach::new(4, 3, true);
    const REACH_I4X4_HD: Reach = Reach::new(3, 4, true);

    const REACH_CHROMA_TOP: Reach = Reach::new(8, 0, false);
    const REACH_CHROMA_LEFT: Reach = Reach::new(0, 8, false);
    const REACH_CHROMA_DC: Reach = Reach::new(8, 8, false);
    const REACH_CHROMA_PLANE: Reach = Reach::new(8, 8, true);

    const REACH_I16X16_TOP: Reach = Reach::new(16, 0, false);
    const REACH_I16X16_LEFT: Reach = Reach::new(0, 16, false);
    const REACH_I16X16_DC: Reach = Reach::new(16, 16, false);
    const REACH_I16X16_PLANE: Reach = Reach::new(16, 16, true);

    const fn reach_i4x4(mode: i8) -> Reach {
        match mode {
            I4_PRED_V | I4_PRED_DC_T | I4_PRED_DDL_TOP | I4_PRED_VL_TOP => REACH_I4X4_TOP,
            I4_PRED_VL => REACH_I4X4_TOP7,
            I4_PRED_DDL => REACH_I4X4_TOP8,
            I4_PRED_H | I4_PRED_DC_L | I4_PRED_HU => REACH_I4X4_LEFT,
            I4_PRED_DC => REACH_I4X4_DC,
            I4_PRED_DDR => REACH_I4X4_DDR,
            I4_PRED_VR => REACH_I4X4_VR,
            I4_PRED_HD => REACH_I4X4_HD,
            _ => REACH_NONE, // I4_PRED_DC_128
        }
    }

    const fn reach_chroma(mode: i8) -> Reach {
        match mode {
            C_PRED_V | C_PRED_DC_T => REACH_CHROMA_TOP,
            C_PRED_H | C_PRED_DC_L => REACH_CHROMA_LEFT,
            C_PRED_DC => REACH_CHROMA_DC,
            C_PRED_P => REACH_CHROMA_PLANE,
            _ => REACH_NONE, // C_PRED_DC_128
        }
    }

    const fn reach_i16x16(mode: i8) -> Reach {
        match mode {
            I16_PRED_V | I16_PRED_DC_T => REACH_I16X16_TOP,
            I16_PRED_H | I16_PRED_DC_L => REACH_I16X16_LEFT,
            I16_PRED_DC => REACH_I16X16_DC,
            I16_PRED_P => REACH_I16X16_PLANE,
            _ => REACH_NONE, // I16_PRED_DC_128
        }
    }

    /// A reference plane with a known ramp, and the seam cursor at its `(0, 0)`.
    fn ramp_at_origin(w: usize, h: usize, pad: usize, stride: usize) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, (((y + 64) * stride as isize + (x + 64)) % 251) as u8);
            }
        }
        p
    }

    fn flat_at_origin(w: usize, h: usize, pad: usize, stride: usize, v: u8) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, v);
            }
        }
        p
    }

    #[test]
    fn i4x4_dc_na_fills_0x80() {
        let plane = ramp_at_origin(16, 16, 16, 48);
        let mut pred = [0u8; 16];
        WelsI4x4LumaPredDcNA_c(&mut pred, &plane.cursor(0, 0));
        assert_eq!(pred, [0x80u8; 16]);
    }

    #[test]
    fn i16x16_dc_na_fills_0x80() {
        let plane = ramp_at_origin(16, 16, 16, 48);
        let mut pred = [0u8; 256];
        WelsI16x16LumaPredDcNA_c(&mut pred, &plane.cursor(0, 0));
        assert!(pred.iter().all(|&b| b == 0x80));
    }

    #[test]
    fn chroma_dc_na_fills_0x80() {
        let plane = ramp_at_origin(16, 16, 16, 48);
        let mut pred = [0u8; 64];
        WelsIChromaPredDcNA_c(&mut pred, &plane.cursor(0, 0));
        assert_eq!(pred, [0x80u8; 64]);
    }

    /// I4x4 vertical replicates the four top samples down all four rows; horizontal
    /// replicates each left sample across its row.
    #[test]
    fn i4x4_v_and_h_replicate_their_edge() {
        let plane = ramp_at_origin(16, 16, 16, 48);
        let rec = plane.cursor(0, 0);

        let top: [u8; 4] = core::array::from_fn(|i| rec.at(i as isize, -1));
        let mut pred = [0u8; 16];
        WelsI4x4LumaPredV_c(&mut pred, &rec);
        for r in 0..4 {
            assert_eq!(&pred[r * 4..r * 4 + 4], &top, "V row {r}");
        }

        WelsI4x4LumaPredH_c(&mut pred, &rec);
        for r in 0..4 {
            let left = rec.at(-1, r as isize);
            assert_eq!(&pred[r * 4..r * 4 + 4], &[left; 4], "H row {r}");
        }
    }

    /// I16x16 DC is the rounded mean of the 16 top and 16 left samples; DcTop and
    /// DcLeft use only one edge with a different rounding shift.
    #[test]
    fn i16x16_dc_variants_match_their_definitions() {
        let plane = ramp_at_origin(16, 16, 16, 48);
        let rec = plane.cursor(0, 0);

        let top_sum: i32 = (0..16).map(|i| rec.at(i, -1) as i32).sum();
        let left_sum: i32 = (0..16).map(|i| rec.at(-1, i) as i32).sum();

        let mut pred = [0u8; 256];
        WelsI16x16LumaPredDc_c(&mut pred, &rec);
        assert!(pred.iter().all(|&b| b == pred[0]));
        assert_eq!(pred[0], ((16 + top_sum + left_sum) >> 5) as u8);

        WelsI16x16LumaPredDcTop_c(&mut pred, &rec);
        assert_eq!(pred[0], ((8 + top_sum) >> 4) as u8);

        WelsI16x16LumaPredDcLeft_c(&mut pred, &rec);
        assert_eq!(pred[0], ((8 + left_sum) >> 4) as u8);
    }

    /// Chroma vertical writes the same eight top samples into all eight rows of the
    /// stride-8 prediction block; horizontal broadcasts each left sample.
    #[test]
    fn chroma_v_and_h_replicate_their_edge() {
        let plane = ramp_at_origin(16, 16, 16, 48);
        let rec = plane.cursor(0, 0);
        let top: Vec<u8> = (0..8).map(|i| rec.at(i, -1)).collect();

        let mut pred = [0u8; 64];
        WelsIChromaPredV_c(&mut pred, &rec);
        for r in 0..8 {
            assert_eq!(&pred[r * 8..r * 8 + 8], &top[..], "V row {r}");
        }

        WelsIChromaPredH_c(&mut pred, &rec);
        for r in 0..8 {
            let left = rec.at(-1, r as isize);
            assert_eq!(&pred[r * 8..r * 8 + 8], &[left; 8], "H row {r}");
        }
    }

    /// A flat reference plane must produce a flat prediction for every mode — the
    /// cheapest check that the DDL/DDR/VL/VR/HU/HD tap patterns cover all 16 samples.
    #[test]
    fn all_i4x4_modes_are_flat_on_a_flat_plane() {
        let plane = flat_at_origin(16, 16, 16, 48, 137);
        let rec = plane.cursor(0, 0);

        let mut fl = SWelsFuncPtrList::default();
        WelsInitIntraPredFuncs(&mut fl, 0);

        for mode in 0..14usize {
            let Some(f) = fl.pfGetLumaI4x4Pred[mode] else {
                continue;
            };
            let mut pred = [0u8; 16];
            f(&mut pred, &rec);
            let expected = if mode == I4_PRED_DC_128 as usize {
                0x80
            } else {
                137
            };
            assert!(
                pred.iter().all(|&b| b == expected),
                "mode {mode} produced {pred:?}, expected all {expected}"
            );
        }
    }

    /// Same for chroma and I16x16.
    #[test]
    fn all_chroma_and_i16x16_modes_are_flat_on_a_flat_plane() {
        let plane = flat_at_origin(16, 16, 24, 64, 91);
        let rec = plane.cursor(0, 0);

        let chroma_fns: [(i8, fn(&mut [u8; 64], &PlaneCursor<'_>)); 7] = [
            (C_PRED_DC, WelsIChromaPredDc_c),
            (C_PRED_H, WelsIChromaPredH_c),
            (C_PRED_V, WelsIChromaPredV_c),
            (C_PRED_P, WelsIChromaPredPlane_c),
            (C_PRED_DC_L, WelsIChromaPredDcLeft_c),
            (C_PRED_DC_T, WelsIChromaPredDcTop_c),
            (C_PRED_DC_128, WelsIChromaPredDcNA_c),
        ];
        for (mode, f) in chroma_fns {
            let mut pred = [0u8; 64];
            f(&mut pred, &rec);
            let expected = if mode == C_PRED_DC_128 { 0x80 } else { 91 };
            assert!(pred.iter().all(|&b| b == expected), "chroma mode {mode}");
        }

        let i16_fns: [(i8, fn(&mut [u8; 256], &PlaneCursor<'_>)); 7] = [
            (I16_PRED_V, WelsI16x16LumaPredV_c),
            (I16_PRED_H, WelsI16x16LumaPredH_c),
            (I16_PRED_DC, WelsI16x16LumaPredDc_c),
            (I16_PRED_P, WelsI16x16LumaPredPlane_c),
            (I16_PRED_DC_L, WelsI16x16LumaPredDcLeft_c),
            (I16_PRED_DC_T, WelsI16x16LumaPredDcTop_c),
            (I16_PRED_DC_128, WelsI16x16LumaPredDcNA_c),
        ];
        for (mode, f) in i16_fns {
            let mut pred = [0u8; 256];
            f(&mut pred, &rec);
            let expected = if mode == I16_PRED_DC_128 { 0x80 } else { 91 };
            assert!(pred.iter().all(|&b| b == expected), "i16x16 mode {mode}");
        }
    }

    /// Every mode an availability table offers must read only neighbours that
    /// table's index says exist.
    ///
    /// Two facts pinned here:
    ///
    /// * `g_kiIntra4AvailMode` never offers `DDL_TOP` or `VL_TOP`: both are
    ///   installed in the dispatch table and neither is reachable through it.
    /// * The I16x16 and chroma tables have no top-left bit — their index is
    ///   `uiNeighborIntra & 0x07` = left | top<<1 | topright<<2 — yet the plane mode
    ///   they offer at index 7 reads the corner at `(-1, -1)`. The corner is
    ///   available whenever left and top both are (raster order inside a slice), and
    ///   that is the rule asserted here.
    #[test]
    fn reach_table_agrees_with_the_availability_tables() {
        use crate::encoder::svc_base_layer_md::{
            g_kiIntra4AvailCount, g_kiIntra4AvailMode, g_kiIntraChromaAvailMode,
        };
        use crate::encoder::svc_mode_decision::g_kiIntra16AvaliMode;

        // --- I4x4: index is left | top<<1 | topleft<<2 | topright<<3 -----------
        let mut i4x4_seen = [false; 14];
        for (idx, modes) in g_kiIntra4AvailMode.iter().enumerate() {
            let (left, top, topleft, topright) =
                (idx & 1 != 0, idx & 2 != 0, idx & 4 != 0, idx & 8 != 0);
            let count = g_kiIntra4AvailCount[idx] as usize;
            for &mode in &modes[..count] {
                // `I4_PRED_INVALID` and `I4_PRED_V` are both zero, so the padding
                // value is indistinguishable from a real mode; only
                // `g_kiIntra4AvailCount` says where a row's live prefix ends. Hence
                // the slice, not a filter.
                let r = reach_i4x4(mode);
                i4x4_seen[mode as usize] = true;
                assert!(
                    r.left == 0 || left,
                    "offset {idx:04b} offers mode {mode}, which reads left"
                );
                assert!(
                    r.top == 0 || top,
                    "offset {idx:04b} offers mode {mode}, which reads above"
                );
                assert!(
                    r.top <= 4 || topright,
                    "offset {idx:04b} offers mode {mode}, which reads {} samples above — past the \
                     block's right edge, into the top-right neighbour",
                    r.top
                );
                assert!(
                    !r.corner || topleft,
                    "offset {idx:04b} offers mode {mode}, which reads the corner"
                );
            }
        }
        assert!(
            !i4x4_seen[I4_PRED_DDL_TOP as usize],
            "DDL_TOP became reachable"
        );
        assert!(
            !i4x4_seen[I4_PRED_VL_TOP as usize],
            "VL_TOP became reachable"
        );
        for m in [
            I4_PRED_V,
            I4_PRED_H,
            I4_PRED_DC,
            I4_PRED_DDL,
            I4_PRED_DDR,
            I4_PRED_VR,
            I4_PRED_HD,
            I4_PRED_VL,
            I4_PRED_HU,
            I4_PRED_DC_L,
            I4_PRED_DC_T,
            I4_PRED_DC_128,
        ] {
            assert!(
                i4x4_seen[m as usize],
                "mode {m} is offered by no availability offset"
            );
        }

        // --- I16x16 and chroma: index is left | top<<1 | topright<<2 -----------
        // No top-left bit; `corner` is legal exactly when left and top both are.
        for (table, name, reach) in [
            (
                &g_kiIntra16AvaliMode,
                "I16x16",
                reach_i16x16 as fn(i8) -> Reach,
            ),
            (
                &g_kiIntraChromaAvailMode,
                "chroma",
                reach_chroma as fn(i8) -> Reach,
            ),
        ] {
            for (idx, row) in table.iter().enumerate() {
                let (left, top) = (idx & 1 != 0, idx & 2 != 0);
                let count = row[4] as usize;
                for &mode in &row[..count] {
                    let r = reach(mode);
                    assert!(
                        r.left == 0 || left,
                        "{name} offset {idx:03b} mode {mode} reads left"
                    );
                    assert!(
                        r.top == 0 || top,
                        "{name} offset {idx:03b} mode {mode} reads above"
                    );
                    assert!(
                        !r.corner || (left && top),
                        "{name} offset {idx:03b} mode {mode} reads the corner without both \
                         neighbours"
                    );
                }
            }
        }
    }

    /// `ref_span` claims exactly what the reach describes and not a byte more: the
    /// anchor sits `center` bytes into the slice, the lowest read lands at 0, and
    /// the highest lands at `len - 1`.
    #[test]
    fn ref_span_is_tight_at_both_ends() {
        for stride in [4usize, 16, 33, 240] {
            for reach in [
                REACH_I4X4_TOP,
                REACH_I4X4_TOP7,
                REACH_I4X4_TOP8,
                REACH_I4X4_LEFT,
                REACH_I4X4_DC,
                REACH_I4X4_DDR,
                REACH_I4X4_VR,
                REACH_I4X4_HD,
                REACH_CHROMA_TOP,
                REACH_CHROMA_LEFT,
                REACH_CHROMA_DC,
                REACH_CHROMA_PLANE,
                REACH_I16X16_TOP,
                REACH_I16X16_LEFT,
                REACH_I16X16_DC,
                REACH_I16X16_PLANE,
            ] {
                let (len, center) = ref_span(stride, reach);
                let s = stride as isize;
                let c = center as isize;
                let mut lo = isize::MAX;
                let mut hi = isize::MIN;
                let mut note = |off: isize| {
                    lo = lo.min(off);
                    hi = hi.max(off);
                };
                if reach.corner {
                    note(-s - 1);
                }
                for x in 0..reach.top as isize {
                    note(-s + x);
                }
                for y in 0..reach.left as isize {
                    note(y * s - 1);
                }
                assert_eq!(
                    c + lo,
                    0,
                    "stride {stride} {reach:?}: span starts before the first read"
                );
                assert_eq!(
                    c + hi,
                    len as isize - 1,
                    "stride {stride} {reach:?}: span outlives the last read"
                );
            }
        }
    }

    /// Every table slot the mode-decision code can index must be filled.
    #[test]
    fn init_fills_every_slot_the_md_layer_indexes() {
        let mut fl = SWelsFuncPtrList::default();
        WelsInitIntraPredFuncs(&mut fl, 0);

        for m in [
            I4_PRED_V,
            I4_PRED_H,
            I4_PRED_DC,
            I4_PRED_DDL,
            I4_PRED_DDR,
            I4_PRED_VR,
            I4_PRED_HD,
            I4_PRED_VL,
            I4_PRED_HU,
            I4_PRED_DC_L,
            I4_PRED_DC_T,
            I4_PRED_DC_128,
        ] {
            assert!(fl.pfGetLumaI4x4Pred[m as usize].is_some(), "I4 mode {m}");
        }
    }
}
