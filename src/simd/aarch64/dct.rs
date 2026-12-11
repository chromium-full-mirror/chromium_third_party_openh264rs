// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Forward 4x4 DCT and inverse 4x4 / 8x8 DCT with prediction add —
//! `WelsDctT4_AArch64_neon`, `WelsDctFourT4_AArch64_neon`, `WelsIDctT4Rec_AArch64_neon`,
//! `WelsIDctFourT4Rec_AArch64_neon`, and `WelsIDctRecI16x16Dc_AArch64_neon` in
//! `codec/encoder/core/arm64/reconstruct_aarch64_neon.S`,
//! `IdctResAddPred_AArch64_neon` in `codec/decoder/core/arm64/block_add_aarch64_neon.S`,
//! plus paired 4x4 quadrant IDCT (`idct_four_res_add_pred`) and High Profile 8x8 IDCT
//! (`idct_res_add_pred8x8`) with DC-only fast paths.
//!
//! # The IDCT's widths
//!
//! The 4x4 inverse transform stores its row pass into `i16` and runs its column pass in
//! `i32`: the narrowing wraps, the column pass does not, and both halves are
//! observable on a full-range coefficient block. The two upstream arm64 kernels each
//! keep only one of those halves, so the row pass here is the encoder asm's 16-bit
//! `ROW_TRANSFORM_1_STEP_TOTAL_16BITS`, the column pass is the decoder asm's 32-bit
//! `COL_TRANSFORM_1_STEP`, and `rshrn #6` narrows the rounded result — exact because
//! `|32 + t1 ± t2| <= 114720` puts every residual inside `[-1792, 1792]`.
//!
//! The 8x8 inverse transform (`idct_res_add_pred8x8`) matches the scalar reference's
//! wrapping 16-bit butterfly using `vsraq_n_s16` (`ssra`) and in-register 8x8
//! transposes (`vtrn1q`/`vtrn2q`), finishing with `vrshrq_n_s16::<6>` (`srshr #6`)
//! which computes `(res + 32) >> 6` without overflowing `i16::MAX`.
//!
//! The forward DCT is `.8h` end to end with the same `uzp`/`trn` traffic; its values
//! are bounded by `36 * 255` and cannot overflow. The DC reconstruction's `srshr #6`
//! is `(dc + 32) >> 6`.
//!
//! # Entry points
//!
//! Each 4x4 `idct_*` entry point uses one of two residual kernels — four columns from
//! one block, or eight from two horizontally adjacent blocks — with `idct_res_add_pred`
//! and `idct_four_res_add_pred` bypassing the butterfly on DC-only blocks (gated on
//! `nzc <= 1` in the quadrant path to avoid horizontal checks on dense AC blocks).
#![deny(unsafe_code)]

use core::arch::aarch64::*;

use super::lanes::{ld8, ld8_i16, ld16, pair4_arr, st4_i16, st8, st16, to8};
use super::neon_token;
use crate::safe::plane::{BlockRows, PlaneCursor, PlaneCursorMut, SampleCursor};
use crate::simd::{simd_entry, tokens::NeonToken};

// ============================================================================
// Forward 4x4 integer DCT
// ============================================================================

/// `DCT_ROW_TRANSFORM_TOTAL_16BITS` on four-lane vectors: one butterfly over the four
/// inputs of every line, with a line per lane.
#[inline]
#[target_feature(enable = "neon")]
fn dct_pass4(
    d0: int16x4_t,
    d1: int16x4_t,
    d2: int16x4_t,
    d3: int16x4_t,
) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
    let s0 = vadd_s16(d0, d3);
    let s3 = vsub_s16(d0, d3);
    let s1 = vadd_s16(d1, d2);
    let s2 = vsub_s16(d1, d2);
    (
        vadd_s16(s0, s1),
        vadd_s16(vshl_n_s16::<1>(s3), s2),
        vsub_s16(s0, s1),
        vsub_s16(s3, vshl_n_s16::<1>(s2)),
    )
}

/// The eight-lane form, for two blocks side by side.
#[inline]
#[target_feature(enable = "neon")]
fn dct_pass8(
    d0: int16x8_t,
    d1: int16x8_t,
    d2: int16x8_t,
    d3: int16x8_t,
) -> (int16x8_t, int16x8_t, int16x8_t, int16x8_t) {
    let s0 = vaddq_s16(d0, d3);
    let s3 = vsubq_s16(d0, d3);
    let s1 = vaddq_s16(d1, d2);
    let s2 = vsubq_s16(d1, d2);
    (
        vaddq_s16(s0, s1),
        vaddq_s16(vshlq_n_s16::<1>(s3), s2),
        vsubq_s16(s0, s1),
        vsubq_s16(s3, vshlq_n_s16::<1>(s2)),
    )
}

/// `MATRIX_TRANSFORM_EACH_16BITS_OUT4` on four-lane vectors: `trn1`/`trn2` on words,
/// then on doublewords. Lane `i` of input `j` comes back as lane `j` of output `i`.
#[inline]
#[target_feature(enable = "neon")]
fn transpose4(
    v0: int16x4_t,
    v1: int16x4_t,
    v2: int16x4_t,
    v3: int16x4_t,
) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
    let t0 = vreinterpret_s32_s16(vtrn1_s16(v0, v1));
    let t1 = vreinterpret_s32_s16(vtrn2_s16(v0, v1));
    let t2 = vreinterpret_s32_s16(vtrn1_s16(v2, v3));
    let t3 = vreinterpret_s32_s16(vtrn2_s16(v2, v3));
    (
        vreinterpret_s16_s32(vtrn1_s32(t0, t2)),
        vreinterpret_s16_s32(vtrn1_s32(t1, t3)),
        vreinterpret_s16_s32(vtrn2_s32(t0, t2)),
        vreinterpret_s16_s32(vtrn2_s32(t1, t3)),
    )
}

/// The eight-lane form: each four-lane half is transposed on its own, which is what
/// the `.8h`/`.4s` `trn` pairs do, so two blocks side by side stay side by side.
#[inline]
#[target_feature(enable = "neon")]
fn transpose8(
    v0: int16x8_t,
    v1: int16x8_t,
    v2: int16x8_t,
    v3: int16x8_t,
) -> (int16x8_t, int16x8_t, int16x8_t, int16x8_t) {
    let t0 = vreinterpretq_s32_s16(vtrn1q_s16(v0, v1));
    let t1 = vreinterpretq_s32_s16(vtrn2q_s16(v0, v1));
    let t2 = vreinterpretq_s32_s16(vtrn1q_s16(v2, v3));
    let t3 = vreinterpretq_s32_s16(vtrn2q_s16(v2, v3));
    (
        vreinterpretq_s16_s32(vtrn1q_s32(t0, t2)),
        vreinterpretq_s16_s32(vtrn1q_s32(t1, t3)),
        vreinterpretq_s16_s32(vtrn2q_s32(t0, t2)),
        vreinterpretq_s16_s32(vtrn2q_s32(t1, t3)),
    )
}

simd_entry! {
    /// `WelsDctT4_AArch64_neon`.
    ///
    /// The residual's sixteen bytes are `usubl`ed into `[row0 | row1]` and
    /// `[row2 | row3]`, and the `uzp1`/`uzp2` pairs turn those into four column vectors
    /// — lane `i` of vector `j` is `data[i][j]` — so the first `DCT_ROW_TRANSFORM` is the
    /// scalar's row pass on all four rows at once. A transpose makes them row vectors and
    /// the same butterfly is the column pass; the outputs are the four rows in order.
    #[target_feature(enable = "neon")]
    fn dct_4x4_neon<A: SampleCursor, B: SampleCursor>(
        dct: &mut [i16; 16],
        pix1: &A,
        pix2: &B,
        _token: NeonToken,
    ) {
        let s1 = pix1.span::<4, 4>(0, 0);
        let s2 = pix2.span::<4, 4>(0, 0);
        let a01 = pair4_arr(s1.row::<4>(0, 0), s1.row::<4>(1, 0));
        let a23 = pair4_arr(s1.row::<4>(2, 0), s1.row::<4>(3, 0));
        let b01 = pair4_arr(s2.row::<4>(0, 0), s2.row::<4>(1, 0));
        let b23 = pair4_arr(s2.row::<4>(2, 0), s2.row::<4>(3, 0));
        let d01 = vreinterpretq_s16_u16(vsubl_u8(a01, b01));
        let d23 = vreinterpretq_s16_u16(vsubl_u8(a23, b23));

        let even = vuzp1q_s16(d01, d23);
        let odd = vuzp2q_s16(d01, d23);
        let c02 = vuzp1q_s16(even, odd); // s[0, 4, 8, 12] [1, 5, 9, 13]
        let c13 = vuzp2q_s16(even, odd); // s[2, 6, 10, 14] [3, 7, 11, 15]
        let (c0, c1) = (vget_low_s16(c02), vget_high_s16(c02));
        let (c2, c3) = (vget_low_s16(c13), vget_high_s16(c13));

        let (r0, r1, r2, r3) = dct_pass4(c0, c1, c2, c3);
        let (t0, t1, t2, t3) = transpose4(r0, r1, r2, r3);
        let (o0, o1, o2, o3) = dct_pass4(t0, t1, t2, t3);

        st4_i16(&mut dct[0..], o0);
        st4_i16(&mut dct[4..], o1);
        st4_i16(&mut dct[8..], o2);
        st4_i16(&mut dct[12..], o3);
    }

    /// `WelsDctFourT4_AArch64_neon`: the 8x8 quadrant as two passes of four eight-wide
    /// rows, each holding the left and right 4x4 side by side. Transpose, row pass,
    /// transpose, column pass — the asm's order — then the low halves are the left block
    /// and the high halves the right one.
    #[target_feature(enable = "neon")]
    fn dct_four_4x4_neon<A: SampleCursor, B: SampleCursor>(
        dct: &mut [i16; 64],
        pix1: &A,
        pix2: &B,
        _token: NeonToken,
    ) {
        for k in 0..2usize {
            let mut d = [vdupq_n_s16(0); 4];
            for (j, row) in d.iter_mut().enumerate() {
                let y = (4 * k + j) as isize;
                let a = ld8(&pix1.row_n::<8>(y, 0));
                let b = ld8(&pix2.row_n::<8>(y, 0));
                *row = vreinterpretq_s16_u16(vsubl_u8(a, b));
            }
            let (c0, c1, c2, c3) = transpose8(d[0], d[1], d[2], d[3]);
            let (r0, r1, r2, r3) = dct_pass8(c0, c1, c2, c3);
            let (t0, t1, t2, t3) = transpose8(r0, r1, r2, r3);
            let (o0, o1, o2, o3) = dct_pass8(t0, t1, t2, t3);

            let left = &mut dct[k * 32..][..16];
            st4_i16(&mut left[0..], vget_low_s16(o0));
            st4_i16(&mut left[4..], vget_low_s16(o1));
            st4_i16(&mut left[8..], vget_low_s16(o2));
            st4_i16(&mut left[12..], vget_low_s16(o3));
            let right = &mut dct[k * 32 + 16..][..16];
            st4_i16(&mut right[0..], vget_high_s16(o0));
            st4_i16(&mut right[4..], vget_high_s16(o1));
            st4_i16(&mut right[8..], vget_high_s16(o2));
            st4_i16(&mut right[12..], vget_high_s16(o3));
        }
    }
}

/// `WelsDctT4_AArch64_neon`.
#[inline]
pub fn dct_4x4<A: SampleCursor, B: SampleCursor>(dct: &mut [i16; 16], pix1: &A, pix2: &B) {
    dct_4x4_neon(dct, pix1, pix2, neon_token())
}

/// `WelsDctFourT4_AArch64_neon`.
#[inline]
pub fn dct_four_4x4<A: SampleCursor, B: SampleCursor>(dct: &mut [i16; 64], pix1: &A, pix2: &B) {
    dct_four_4x4_neon(dct, pix1, pix2, neon_token())
}

// ============================================================================
// Inverse 4x4 integer DCT
// ============================================================================

/// `ROW_TRANSFORM_1_STEP_TOTAL_16BITS` + `TRANSFORM_TOTAL_16BITS`: the row pass in
/// word lanes, a line per lane, wrapping exactly where the scalar's `as i16` does.
#[inline]
#[target_feature(enable = "neon")]
fn idct_row_pass4(
    c0: int16x4_t,
    c1: int16x4_t,
    c2: int16x4_t,
    c3: int16x4_t,
) -> (int16x4_t, int16x4_t, int16x4_t, int16x4_t) {
    let e0 = vadd_s16(c0, c2);
    let e1 = vsub_s16(c0, c2);
    let e2 = vsub_s16(vshr_n_s16::<1>(c1), c3);
    let e3 = vadd_s16(c1, vshr_n_s16::<1>(c3));
    (
        vadd_s16(e0, e3),
        vadd_s16(e1, e2),
        vsub_s16(e1, e2),
        vsub_s16(e0, e3),
    )
}

#[inline]
#[target_feature(enable = "neon")]
fn idct_row_pass8(
    c0: int16x8_t,
    c1: int16x8_t,
    c2: int16x8_t,
    c3: int16x8_t,
) -> (int16x8_t, int16x8_t, int16x8_t, int16x8_t) {
    let e0 = vaddq_s16(c0, c2);
    let e1 = vsubq_s16(c0, c2);
    let e2 = vsubq_s16(vshrq_n_s16::<1>(c1), c3);
    let e3 = vaddq_s16(c1, vshrq_n_s16::<1>(c3));
    (
        vaddq_s16(e0, e3),
        vaddq_s16(e1, e2),
        vsubq_s16(e1, e2),
        vsubq_s16(e0, e3),
    )
}

/// `COL_TRANSFORM_1_STEP` + `TRANSFORM_4BYTES` (block_add): the column pass widened
/// to `.4s` on the way in, the `>> 1` taken on the word before widening as the
/// scalar's `tmp[..] as i32 >> 1` is.
#[inline]
#[target_feature(enable = "neon")]
fn idct_col_pass4(
    g0: int16x4_t,
    g1: int16x4_t,
    g2: int16x4_t,
    g3: int16x4_t,
) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
    let h0 = vaddl_s16(g0, g2);
    let h1 = vsubl_s16(g0, g2);
    let h2 = vsubl_s16(vshr_n_s16::<1>(g1), g3);
    let h3 = vaddl_s16(g1, vshr_n_s16::<1>(g3));
    (
        vaddq_s32(h0, h3),
        vaddq_s32(h1, h2),
        vsubq_s32(h1, h2),
        vsubq_s32(h0, h3),
    )
}

/// `(v + 32) >> 6` of four column-pass rows, narrowed and paired: `([row0 | row1],
/// [row2 | row3])`.
#[inline]
#[target_feature(enable = "neon")]
fn round_pairs(
    r0: int32x4_t,
    r1: int32x4_t,
    r2: int32x4_t,
    r3: int32x4_t,
) -> (int16x8_t, int16x8_t) {
    (
        vcombine_s16(vrshrn_n_s32::<6>(r0), vrshrn_n_s32::<6>(r1)),
        vcombine_s16(vrshrn_n_s32::<6>(r2), vrshrn_n_s32::<6>(r3)),
    )
}

/// The rounded residual of one 4x4 block from preloaded coefficient vectors:
/// `([row0 | row1], [row2 | row3])`.
#[inline]
#[target_feature(enable = "neon")]
fn residual4_vecs(d01: int16x8_t, d23: int16x8_t) -> (int16x8_t, int16x8_t) {
    let (c0, c1, c2, c3) = transpose4(
        vget_low_s16(d01),
        vget_high_s16(d01),
        vget_low_s16(d23),
        vget_high_s16(d23),
    );
    let (f0, f1, f2, f3) = idct_row_pass4(c0, c1, c2, c3);
    let (g0, g1, g2, g3) = transpose4(f0, f1, f2, f3);
    let (r0, r1, r2, r3) = idct_col_pass4(g0, g1, g2, g3);
    round_pairs(r0, r1, r2, r3)
}

/// The rounded residual of one 4x4 block: `([row0 | row1], [row2 | row3])`.
#[inline]
#[target_feature(enable = "neon")]
fn residual4(dct: &[i16; 16]) -> (int16x8_t, int16x8_t) {
    residual4_vecs(ld8_i16(&dct[..8]), ld8_i16(&dct[8..]))
}

/// The rounded residual of two horizontally adjacent blocks from preloaded vectors,
/// row `j` as `[left row j | right row j]`.
#[inline]
#[target_feature(enable = "neon")]
fn residual8_vecs(q0: int16x8_t, q1: int16x8_t, q2: int16x8_t, q3: int16x8_t) -> [int16x8_t; 4] {
    let u0 = vuzp1q_s16(q0, q1);
    let u1 = vuzp2q_s16(q0, q1);
    let u2 = vuzp1q_s16(q2, q3);
    let u3 = vuzp2q_s16(q2, q3);
    let c0 = vuzp1q_s16(u0, u2);
    let c2 = vuzp2q_s16(u0, u2);
    let c1 = vuzp1q_s16(u1, u3);
    let c3 = vuzp2q_s16(u1, u3);
    let (f0, f1, f2, f3) = idct_row_pass8(c0, c1, c2, c3);
    let (g0, g1, g2, g3) = transpose8(f0, f1, f2, f3);
    let (l0, l1, l2, l3) = idct_col_pass4(
        vget_low_s16(g0),
        vget_low_s16(g1),
        vget_low_s16(g2),
        vget_low_s16(g3),
    );
    let (h0, h1, h2, h3) = idct_col_pass4(
        vget_high_s16(g0),
        vget_high_s16(g1),
        vget_high_s16(g2),
        vget_high_s16(g3),
    );
    [
        vcombine_s16(vrshrn_n_s32::<6>(l0), vrshrn_n_s32::<6>(h0)),
        vcombine_s16(vrshrn_n_s32::<6>(l1), vrshrn_n_s32::<6>(h1)),
        vcombine_s16(vrshrn_n_s32::<6>(l2), vrshrn_n_s32::<6>(h2)),
        vcombine_s16(vrshrn_n_s32::<6>(l3), vrshrn_n_s32::<6>(h3)),
    ]
}

/// The rounded residual of two horizontally adjacent blocks, row `j` as
/// `[left row j | right row j]` — `ld4 {v.8h}` puts the left block's columns in
/// the low lanes and the right block's in the high ones.
#[inline]
#[target_feature(enable = "neon")]
fn residual8(dct: &[i16; 32]) -> [int16x8_t; 4] {
    residual8_vecs(
        ld8_i16(&dct[0..8]),
        ld8_i16(&dct[8..16]),
        ld8_i16(&dct[16..24]),
        ld8_i16(&dct[24..32]),
    )
}

/// `uxtl`, `add`, `sqxtun`: eight prediction bytes plus eight residuals, saturated.
#[inline]
#[target_feature(enable = "neon")]
fn add_clip8(pred: uint8x8_t, res: int16x8_t) -> uint8x8_t {
    vqmovun_s16(vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(pred)), res))
}

/// Two four-byte rows as one eight-lane vector.
#[inline]
#[target_feature(enable = "neon")]
fn pair4(a: &[u8], b: &[u8]) -> uint8x8_t {
    pair4_arr(
        *a.first_chunk::<4>().expect("4 bytes"),
        *b.first_chunk::<4>().expect("4 bytes"),
    )
}

simd_entry! {
    /// `IdctResAddPred_AArch64_neon`: in place on `pred`, with a DC-only fast path
    /// over a single 4x4 span.
    #[target_feature(enable = "neon")]
    fn idct_res_add_pred_neon(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16], _token: NeonToken) {
        let d01 = ld8_i16(&rs[..8]);
        let d23 = ld8_i16(&rs[8..]);
        let ac = vorrq_s16(vsetq_lane_s16::<0>(0, d01), d23);
        let (r01, r23) = if vmaxvq_u32(vreinterpretq_u32_s16(ac)) == 0 {
            let dc = vdupq_n_s16(((rs[0] as i32 + 32) >> 6) as i16);
            (dc, dc)
        } else {
            residual4_vecs(d01, d23)
        };
        let mut s = pred.span_mut::<4, 4>(0, 0);
        let p01 = pair4_arr(*s.row_mut::<4>(0, 0), *s.row_mut::<4>(1, 0));
        let p23 = pair4_arr(*s.row_mut::<4>(2, 0), *s.row_mut::<4>(3, 0));
        let o01 = to8(add_clip8(p01, r01));
        let o23 = to8(add_clip8(p23, r23));
        s.row_mut::<4>(0, 0).copy_from_slice(&o01[..4]);
        s.row_mut::<4>(1, 0).copy_from_slice(&o01[4..]);
        s.row_mut::<4>(2, 0).copy_from_slice(&o23[..4]);
        s.row_mut::<4>(3, 0).copy_from_slice(&o23[4..]);
    }

    /// Four 4x4 sub-blocks of an 8x8 quadrant, using paired 8-wide NEON IDCT and
    /// DC-only fast paths over a single 8x8 span.
    #[target_feature(enable = "neon")]
    fn idct_four_res_add_pred_neon(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        nzc: &[i8; 6],
        _token: NeonToken,
    ) {
        let a0 = nzc[0] != 0 || rs[0] != 0;
        let a1 = nzc[1] != 0 || rs[16] != 0;
        let a2 = nzc[4] != 0 || rs[32] != 0;
        let a3 = nzc[5] != 0 || rs[48] != 0;
        if !(a0 || a1 || a2 || a3) {
            return;
        }
        let mut s = pred.span_mut::<8, 8>(0, 0);

        macro_rules! do_pair {
            ($al:expr, $ar:expr, $nl:expr, $nr:expr, $base:expr, $y0:expr) => {{
                if $al || $ar {
                    let mut w = s.window_mut::<8>($y0, 4);
                    if $al && $ar {
                        let l01 = ld8_i16(&rs[$base..$base + 8]);
                        let l23 = ld8_i16(&rs[$base + 8..$base + 16]);
                        let r01 = ld8_i16(&rs[$base + 16..$base + 24]);
                        let r23 = ld8_i16(&rs[$base + 24..$base + 32]);
                        let dc_only = nzc[$nl] <= 1 && nzc[$nr] <= 1 && {
                            let ac = vorrq_s16(
                                vorrq_s16(vsetq_lane_s16::<0>(0, l01), l23),
                                vorrq_s16(vsetq_lane_s16::<0>(0, r01), r23),
                            );
                            vmaxvq_u32(vreinterpretq_u32_s16(ac)) == 0
                        };
                        if dc_only {
                            let dl = ((rs[$base] as i32 + 32) >> 6) as i16;
                            let dr = ((rs[$base + 16] as i32 + 32) >> 6) as i16;
                            let dc = vcombine_s16(vdup_n_s16(dl), vdup_n_s16(dr));
                            for j in 0..4usize {
                                let row = w.row_mut::<8>(j, 0);
                                let out = add_clip8(ld8(row), dc);
                                st8(row, out);
                            }
                        } else {
                            let rows = residual8_vecs(l01, l23, r01, r23);
                            for (j, res) in rows.into_iter().enumerate() {
                                let row = w.row_mut::<8>(j, 0);
                                let out = add_clip8(ld8(row), res);
                                st8(row, out);
                            }
                        }
                    } else {
                        let (off, col, n) = if $al {
                            ($base, 0usize, $nl)
                        } else {
                            ($base + 16, 4usize, $nr)
                        };
                        let d01 = ld8_i16(&rs[off..off + 8]);
                        let d23 = ld8_i16(&rs[off + 8..off + 16]);
                        let dc_only = nzc[n] <= 1 && {
                            let ac = vorrq_s16(vsetq_lane_s16::<0>(0, d01), d23);
                            vmaxvq_u32(vreinterpretq_u32_s16(ac)) == 0
                        };
                        let (r01, r23) = if dc_only {
                            let dc = vdupq_n_s16(((rs[off] as i32 + 32) >> 6) as i16);
                            (dc, dc)
                        } else {
                            residual4_vecs(d01, d23)
                        };
                        let p01 = pair4_arr(*w.row_mut::<4>(0, col), *w.row_mut::<4>(1, col));
                        let p23 = pair4_arr(*w.row_mut::<4>(2, col), *w.row_mut::<4>(3, col));
                        let o01 = to8(add_clip8(p01, r01));
                        let o23 = to8(add_clip8(p23, r23));
                        w.row_mut::<4>(0, col).copy_from_slice(&o01[..4]);
                        w.row_mut::<4>(1, col).copy_from_slice(&o01[4..]);
                        w.row_mut::<4>(2, col).copy_from_slice(&o23[..4]);
                        w.row_mut::<4>(3, col).copy_from_slice(&o23[4..]);
                    }
                }
            }};
        }

        do_pair!(a0, a1, 0, 1, 0, 0);
        do_pair!(a2, a3, 4, 5, 32, 4);
    }

    /// `WelsIDctT4Rec_AArch64_neon`: prediction from one cursor, reconstruction to another.
    #[target_feature(enable = "neon")]
    fn idct_t4_rec_neon(
        rec: &mut PlaneCursorMut<'_>,
        pred: &PlaneCursor<'_>,
        dct: &[i16; 16],
        _token: NeonToken,
    ) {
        let (r01, r23) = residual4(dct);
        let p01 = pair4(pred.row(0, 0, 4), pred.row(1, 0, 4));
        let p23 = pair4(pred.row(2, 0, 4), pred.row(3, 0, 4));
        let o01 = to8(add_clip8(p01, r01));
        let o23 = to8(add_clip8(p23, r23));
        rec.row_mut(0, 0, 4).copy_from_slice(&o01[..4]);
        rec.row_mut(1, 0, 4).copy_from_slice(&o01[4..]);
        rec.row_mut(2, 0, 4).copy_from_slice(&o23[..4]);
        rec.row_mut(3, 0, 4).copy_from_slice(&o23[4..]);
    }

    /// `WelsIDctFourT4Rec_AArch64_neon`: two `ld4 {v.8h}` passes, four eight-byte rows each.
    #[target_feature(enable = "neon")]
    fn idct_four_t4_rec_neon(
        rec: &mut PlaneCursorMut<'_>,
        pred: &PlaneCursor<'_>,
        dct: &[i16; 64],
        _token: NeonToken,
    ) {
        for k in 0..2usize {
            let sub: &[i16; 32] = (&dct[k * 32..][..32]).try_into().expect("two blocks");
            let rows = residual8(sub);
            for (j, res) in rows.into_iter().enumerate() {
                let y = (4 * k + j) as isize;
                let out = add_clip8(ld8(pred.row(y, 0, 8)), res);
                st8(rec.row_mut(y, 0, 8), out);
            }
        }
    }

    /// 8x8 inverse integer DCT (High Profile / FRExt) of `rs`, added to `pred` and
    /// saturated to `[0, 255]` in place, with a DC-only fast path.
    #[target_feature(enable = "neon")]
    fn idct_res_add_pred8x8_neon(
        pred: &mut PlaneCursorMut<'_>,
        rs: &[i16; 64],
        _token: NeonToken,
    ) {
        let r = [
            ld8_i16(&rs[0..8]),
            ld8_i16(&rs[8..16]),
            ld8_i16(&rs[16..24]),
            ld8_i16(&rs[24..32]),
            ld8_i16(&rs[32..40]),
            ld8_i16(&rs[40..48]),
            ld8_i16(&rs[48..56]),
            ld8_i16(&rs[56..64]),
        ];
        let r0_ac = vsetq_lane_s16::<0>(0, r[0]);
        let ac = vorrq_s16(
            vorrq_s16(vorrq_s16(r0_ac, r[1]), vorrq_s16(r[2], r[3])),
            vorrq_s16(vorrq_s16(r[4], r[5]), vorrq_s16(r[6], r[7])),
        );
        let mut s = pred.span_mut::<8, 8>(0, 0);
        if vmaxvq_u32(vreinterpretq_u32_s16(ac)) == 0 {
            let dc = vdupq_n_s16(((rs[0] as i32 + 32) >> 6) as i16);
            for y in 0..8usize {
                let row = s.row_mut::<8>(y, 0);
                let out = add_clip8(ld8(row), dc);
                st8(row, out);
            }
            return;
        }

        // Horizontal pass: transpose rows to columns and run 1D butterfly across lanes.
        let h = idct8_1d(transpose8x8_s16(r));
        // Vertical pass: transpose back to row order and run 1D butterfly down columns.
        let out = idct8_1d(transpose8x8_s16(h));

        // `vrshrq_n_s16::<6>` (`srshr #6`) computes `(res + 32) >> 6` in exact
        // intermediate precision for all `i16` values without overflowing at `i16::MAX`.
        for (y, res) in out.into_iter().enumerate() {
            let scaled = vrshrq_n_s16::<6>(res);
            let row = s.row_mut::<8>(y, 0);
            let dst = add_clip8(ld8(row), scaled);
            st8(row, dst);
        }
    }
}

/// In-register transpose of an 8x8 matrix of 16-bit integers.
#[inline]
#[target_feature(enable = "neon")]
fn transpose8x8_s16(r: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let t0 = vreinterpretq_s32_s16(vtrn1q_s16(r[0], r[1]));
    let t1 = vreinterpretq_s32_s16(vtrn2q_s16(r[0], r[1]));
    let t2 = vreinterpretq_s32_s16(vtrn1q_s16(r[2], r[3]));
    let t3 = vreinterpretq_s32_s16(vtrn2q_s16(r[2], r[3]));
    let t4 = vreinterpretq_s32_s16(vtrn1q_s16(r[4], r[5]));
    let t5 = vreinterpretq_s32_s16(vtrn2q_s16(r[4], r[5]));
    let t6 = vreinterpretq_s32_s16(vtrn1q_s16(r[6], r[7]));
    let t7 = vreinterpretq_s32_s16(vtrn2q_s16(r[6], r[7]));

    let u0 = vreinterpretq_s64_s32(vtrn1q_s32(t0, t2));
    let u2 = vreinterpretq_s64_s32(vtrn2q_s32(t0, t2));
    let u1 = vreinterpretq_s64_s32(vtrn1q_s32(t1, t3));
    let u3 = vreinterpretq_s64_s32(vtrn2q_s32(t1, t3));
    let u4 = vreinterpretq_s64_s32(vtrn1q_s32(t4, t6));
    let u6 = vreinterpretq_s64_s32(vtrn2q_s32(t4, t6));
    let u5 = vreinterpretq_s64_s32(vtrn1q_s32(t5, t7));
    let u7 = vreinterpretq_s64_s32(vtrn2q_s32(t5, t7));

    [
        vreinterpretq_s16_s64(vtrn1q_s64(u0, u4)),
        vreinterpretq_s16_s64(vtrn1q_s64(u1, u5)),
        vreinterpretq_s16_s64(vtrn1q_s64(u2, u6)),
        vreinterpretq_s16_s64(vtrn1q_s64(u3, u7)),
        vreinterpretq_s16_s64(vtrn2q_s64(u0, u4)),
        vreinterpretq_s16_s64(vtrn2q_s64(u1, u5)),
        vreinterpretq_s16_s64(vtrn2q_s64(u2, u6)),
        vreinterpretq_s16_s64(vtrn2q_s64(u3, u7)),
    ]
}

/// 1D 8-point H.264 High-Profile IDCT butterfly over 8 parallel 16-bit lanes.
///
/// Every intermediate matches the scalar `as i16` wrapping semantics identically.
#[inline]
#[target_feature(enable = "neon")]
fn idct8_1d(p: [int16x8_t; 8]) -> [int16x8_t; 8] {
    let a0 = vaddq_s16(p[0], p[4]);
    let a1 = vsubq_s16(p[0], p[4]);
    let a2 = vsubq_s16(p[6], vshrq_n_s16::<1>(p[2]));
    let a3 = vsraq_n_s16::<1>(p[2], p[6]);

    let b0 = vaddq_s16(a0, a3);
    let b2 = vsubq_s16(a1, a2);
    let b4 = vaddq_s16(a1, a2);
    let b6 = vsubq_s16(a0, a3);

    let o0 = vsubq_s16(
        vsubq_s16(vsubq_s16(p[5], p[3]), p[7]),
        vshrq_n_s16::<1>(p[7]),
    );
    let o1 = vsubq_s16(
        vsubq_s16(vaddq_s16(p[1], p[7]), p[3]),
        vshrq_n_s16::<1>(p[3]),
    );
    let o2 = vsraq_n_s16::<1>(vaddq_s16(vsubq_s16(p[7], p[1]), p[5]), p[5]);
    let o3 = vsraq_n_s16::<1>(vaddq_s16(vaddq_s16(p[3], p[5]), p[1]), p[1]);

    let b1 = vsraq_n_s16::<2>(o0, o3);
    let b3 = vsraq_n_s16::<2>(o1, o2);
    let b5 = vsubq_s16(o2, vshrq_n_s16::<2>(o1));
    let b7 = vsubq_s16(o3, vshrq_n_s16::<2>(o0));

    [
        vaddq_s16(b0, b7),
        vsubq_s16(b2, b5),
        vaddq_s16(b4, b3),
        vaddq_s16(b6, b1),
        vsubq_s16(b6, b1),
        vsubq_s16(b4, b3),
        vaddq_s16(b2, b5),
        vsubq_s16(b0, b7),
    ]
}

/// `WelsIDctRecI16x16Dc_AArch64_neon`'s per-row body: `uxtl`/`uxtl2` the prediction,
/// add the four-lane-wide DC pairs, `sqxtun`/`sqxtun2`.
#[inline]
#[target_feature(enable = "neon")]
fn dc_row(pred: uint8x16_t, lo: int16x8_t, hi: int16x8_t) -> uint8x16_t {
    let a = vaddq_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(pred))), lo);
    let b = vaddq_s16(vreinterpretq_s16_u16(vmovl_high_u8(pred)), hi);
    vcombine_u8(vqmovun_s16(a), vqmovun_s16(b))
}

/// The sixteen `(dc + 32) >> 6` values — `srshr #6` — kept in two NEON registers
/// so each 4-row band can broadcast directly with `vdup_laneq_s16`.
#[inline]
#[target_feature(enable = "neon")]
fn rounded_dc(dc: &[i16; 16]) -> (int16x8_t, int16x8_t) {
    (
        vrshrq_n_s16::<6>(ld8_i16(&dc[..8])),
        vrshrq_n_s16::<6>(ld8_i16(&dc[8..])),
    )
}

/// One 4-row band of `WelsIDctRecI16x16Dc_AArch64_neon`, broadcasting lanes
/// `L0..=L3` directly from register `d`.
#[inline]
#[target_feature(enable = "neon")]
fn dc_band<const L0: i32, const L1: i32, const L2: i32, const L3: i32>(
    rec: &mut PlaneCursorMut<'_>,
    pred: &PlaneCursor<'_>,
    d: int16x8_t,
    y0: isize,
) {
    let lo = vcombine_s16(vdup_laneq_s16::<L0>(d), vdup_laneq_s16::<L1>(d));
    let hi = vcombine_s16(vdup_laneq_s16::<L2>(d), vdup_laneq_s16::<L3>(d));
    for j in 0..4 {
        let y = y0 + j;
        let out = dc_row(ld16(pred.row(y, 0, 16)), lo, hi);
        st16(rec.row_mut(y, 0, 16), out);
    }
}

simd_entry! {
    /// `WelsIDctRecI16x16Dc_AArch64_neon`.
    #[target_feature(enable = "neon")]
    fn idct_rec_i16x16_dc_neon(
        rec: &mut PlaneCursorMut<'_>,
        pred: &PlaneCursor<'_>,
        dc: &[i16; 16],
        _token: NeonToken,
    ) {
        let (d0, d1) = rounded_dc(dc);
        dc_band::<0, 1, 2, 3>(rec, pred, d0, 0);
        dc_band::<4, 5, 6, 7>(rec, pred, d0, 4);
        dc_band::<0, 1, 2, 3>(rec, pred, d1, 8);
        dc_band::<4, 5, 6, 7>(rec, pred, d1, 12);
    }
}

// ============================================================================
// The entry points, named as the slots they fill
// ============================================================================

/// `IdctResAddPred_AArch64_neon`, with the widths the header explains.
#[inline]
pub fn idct_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 16]) {
    idct_res_add_pred_neon(pred, rs, neon_token())
}

/// 8x8 inverse integer DCT (High Profile / FRExt) of `rs`, added to `pred` and
/// saturated to `[0, 255]` in place using NEON.
#[inline(always)]
pub fn idct_res_add_pred8x8(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64]) {
    idct_res_add_pred8x8_neon(pred, rs, neon_token())
}

/// Four 4x4 sub-blocks of an 8x8 quadrant, using paired 8-wide NEON IDCT and DC-only
/// fast paths over a single 8x8 span.
#[inline(always)]
pub fn idct_four_res_add_pred(pred: &mut PlaneCursorMut<'_>, rs: &[i16; 64], nzc: &[i8; 6]) {
    idct_four_res_add_pred_neon(pred, rs, nzc, neon_token())
}

/// `WelsIDctT4Rec_AArch64_neon`, with the widths the header explains.
#[inline]
pub fn idct_t4_rec(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dct: &[i16; 16]) {
    idct_t4_rec_neon(rec, pred, dct, neon_token())
}

/// `WelsIDctFourT4Rec_AArch64_neon`.
#[inline]
pub fn idct_four_t4_rec(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dct: &[i16; 64]) {
    idct_four_t4_rec_neon(rec, pred, dct, neon_token())
}

/// `WelsIDctRecI16x16Dc_AArch64_neon`.
#[inline]
pub fn idct_rec_i16x16_dc(rec: &mut PlaneCursorMut<'_>, pred: &PlaneCursor<'_>, dc: &[i16; 16]) {
    idct_rec_i16x16_dc_neon(rec, pred, dc, neon_token())
}

// ============================================================================
// Unit Tests & Parity
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    // These MUST be the `_c` scalar kernels, not the same-named dispatchers: the
    // dispatchers route to the very kernels under test.
    use crate::decoder::decode_mb_aux::idct_res_add_pred_c;
    use crate::encoder::decode_mb_aux::{idct_rec_i16x16_dc_c, idct_t4_rec_c};
    use crate::encoder::encode_mb_aux as enc;
    use crate::safe::plane::PaddedPlane;

    fn lcg(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 32) & 0xFF) as u8
    }

    /// Coefficients over the full `i16` range, which is what dequantisation hands the
    /// IDCT.
    fn lcg_i16(seed: &mut u64) -> i16 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u16 as i16
    }

    #[test]
    fn test_dct_4x4_parity() {
        let mut seed = 12345u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p1 = PaddedPlane::new(w, h, pad, stride);
        let mut p2 = PaddedPlane::new(w, h, pad, stride);
        for _ in 0..100 {
            for y in 0..4isize {
                for x in 0..4isize {
                    p1.set(x, y, lcg(&mut seed));
                    p2.set(x, y, lcg(&mut seed));
                }
            }
            let mut want = [0i16; 16];
            let mut got = [0i16; 16];
            enc::dct_4x4(&mut want, &p1.cursor(0, 0), &p2.cursor(0, 0));
            dct_4x4(&mut got, &p1.cursor(0, 0), &p2.cursor(0, 0));
            assert_eq!(got, want);
        }
    }

    /// The ends of the residual range — every pixel 255 against 0 and back — reach
    /// the DCT's `36 * 255` bound.
    #[test]
    fn dct_4x4_at_the_residual_extremes() {
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        for &(a, b) in &[(255u8, 0u8), (0, 255), (255, 255), (0, 0)] {
            let mut p1 = PaddedPlane::new(w, h, pad, stride);
            let mut p2 = PaddedPlane::new(w, h, pad, stride);
            for y in 0..8isize {
                for x in 0..8isize {
                    // A checkerboard of the two extremes, so every transform output is large.
                    let flip = (x + y) & 1 == 0;
                    p1.set(x, y, if flip { a } else { b });
                    p2.set(x, y, if flip { b } else { a });
                }
            }
            let mut want = [0i16; 64];
            let mut got = [0i16; 64];
            enc::dct_four_4x4(&mut want, &p1.cursor(0, 0), &p2.cursor(0, 0));
            dct_four_4x4(&mut got, &p1.cursor(0, 0), &p2.cursor(0, 0));
            assert_eq!(got, want, "({a}, {b})");
        }
    }

    #[test]
    fn test_dct_four_4x4_parity() {
        let mut seed = 54321u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p1 = PaddedPlane::new(w, h, pad, stride);
        let mut p2 = PaddedPlane::new(w, h, pad, stride);
        for _ in 0..50 {
            for y in 0..8isize {
                for x in 0..8isize {
                    p1.set(x, y, lcg(&mut seed));
                    p2.set(x, y, lcg(&mut seed));
                }
            }
            let mut want = [0i16; 64];
            let mut got = [0i16; 64];
            enc::dct_four_4x4(&mut want, &p1.cursor(0, 0), &p2.cursor(0, 0));
            dct_four_4x4(&mut got, &p1.cursor(0, 0), &p2.cursor(0, 0));
            assert_eq!(got, want);
        }
    }

    #[test]
    fn test_idct_res_add_pred_parity() {
        let mut seed = 98765u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p_c = PaddedPlane::new(w, h, pad, stride);
        let mut p_simd = PaddedPlane::new(w, h, pad, stride);
        for _ in 0..200 {
            for y in 0..4isize {
                for x in 0..4isize {
                    let v = lcg(&mut seed);
                    p_c.set(x, y, v);
                    p_simd.set(x, y, v);
                }
            }
            let mut rs = [0i16; 16];
            for v in rs.iter_mut() {
                *v = lcg_i16(&mut seed);
            }
            idct_res_add_pred_c(&mut p_c.cursor_mut(0, 0), &rs);
            idct_res_add_pred(&mut p_simd.cursor_mut(0, 0), &rs);
            assert_eq!(p_simd.as_slice(), p_c.as_slice());
        }
        // DC-only fast path across rounding and extreme boundaries.
        for dc in [0i16, 1, -1, 31, 32, -32, 64, -64, i16::MIN, i16::MAX] {
            for y in 0..4isize {
                for x in 0..4isize {
                    let v = lcg(&mut seed);
                    p_c.set(x, y, v);
                    p_simd.set(x, y, v);
                }
            }
            let mut rs = [0i16; 16];
            rs[0] = dc;
            idct_res_add_pred_c(&mut p_c.cursor_mut(0, 0), &rs);
            idct_res_add_pred(&mut p_simd.cursor_mut(0, 0), &rs);
            assert_eq!(
                p_simd.as_slice(),
                p_c.as_slice(),
                "4x4 DC-only mismatch for dc={dc}"
            );
        }
    }

    /// `rs[0] = rs[8] = 20000` with a zero prediction puts `t1 = s0 + s8 = 40000` into
    /// the column pass. In `i32` that is `(32 + 40000) >> 6 = 625`, clipped to 255; in
    /// 16-bit lanes — `WelsIDctT4Rec_AArch64_neon`'s — it wraps to black.
    #[test]
    fn idct_vertical_pass_does_not_wrap_at_16_bits() {
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut p_c = PaddedPlane::new(w, h, pad, stride);
        let mut p_simd = PaddedPlane::new(w, h, pad, stride);
        let mut rs = [0i16; 16];
        rs[0] = 20000;
        rs[8] = 20000;
        idct_res_add_pred_c(&mut p_c.cursor_mut(0, 0), &rs);
        idct_res_add_pred(&mut p_simd.cursor_mut(0, 0), &rs);
        assert_eq!(p_c.at(0, 0), 255, "the scalar reference itself moved");
        assert_eq!(p_simd.as_slice(), p_c.as_slice());
    }

    /// The other end: a row whose sum leaves `i16`. `rs[0] = rs[2] = 32767` makes
    /// `t0 = 65534`, so `iSrc[0] = t0 + t3` wraps in the 16-bit row pass.
    #[test]
    fn idct_row_pass_narrows_like_the_scalar() {
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        for &(a, c) in &[
            (32767i16, 32767i16),
            (-32768, -32768),
            (32767, 1),
            (-32768, 32767),
        ] {
            let mut p_c = PaddedPlane::new(w, h, pad, stride);
            let mut p_simd = PaddedPlane::new(w, h, pad, stride);
            for y in 0..4isize {
                for x in 0..4isize {
                    p_c.set(x, y, 128);
                    p_simd.set(x, y, 128);
                }
            }
            let mut rs = [0i16; 16];
            rs[0] = a;
            rs[2] = c;
            rs[5] = a;
            rs[7] = c;
            idct_res_add_pred_c(&mut p_c.cursor_mut(0, 0), &rs);
            idct_res_add_pred(&mut p_simd.cursor_mut(0, 0), &rs);
            assert_eq!(p_simd.as_slice(), p_c.as_slice(), "({a}, {c})");
        }
    }

    #[test]
    fn test_idct_t4_rec_parity() {
        let mut seed = 112233u64;
        let (w, h, pad, stride) = (16usize, 16usize, 16usize, 64usize);
        let mut pred = PaddedPlane::new(w, h, pad, stride);
        for y in 0..4isize {
            for x in 0..4isize {
                pred.set(x, y, lcg(&mut seed));
            }
        }
        let mut rec_c = PaddedPlane::new(w, h, pad, stride);
        let mut rec_simd = PaddedPlane::new(w, h, pad, stride);
        for _ in 0..200 {
            let mut rs = [0i16; 16];
            for v in rs.iter_mut() {
                *v = lcg_i16(&mut seed);
            }
            idct_t4_rec_c(&mut rec_c.cursor_mut(0, 0), &pred.cursor(0, 0), &rs);
            idct_t4_rec(&mut rec_simd.cursor_mut(0, 0), &pred.cursor(0, 0), &rs);
            assert_eq!(rec_simd.as_slice(), rec_c.as_slice());
        }
    }

    #[test]
    fn test_idct_rec_i16x16_dc_parity() {
        let mut seed = 445566u64;
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut pred = PaddedPlane::new(w, h, pad, stride);
        let mut rec_c = PaddedPlane::new(w, h, pad, stride);
        let mut rec_simd = PaddedPlane::new(w, h, pad, stride);
        for y in 0..16isize {
            for x in 0..16isize {
                pred.set(x, y, lcg(&mut seed));
            }
        }
        for _ in 0..40 {
            let mut dc = [0i16; 16];
            for v in dc.iter_mut() {
                *v = lcg_i16(&mut seed);
            }
            idct_rec_i16x16_dc_c(&mut rec_c.cursor_mut(0, 0), &pred.cursor(0, 0), &dc);
            idct_rec_i16x16_dc(&mut rec_simd.cursor_mut(0, 0), &pred.cursor(0, 0), &dc);
            assert_eq!(rec_simd.as_slice(), rec_c.as_slice());
        }
    }

    // ========================================================================
    // The multi-block and reconstruction-seam entry points, each against the scalar
    // applied per block at the sub-offsets, over whole allocations.
    // ========================================================================

    fn twin_planes(seed: &mut u64) -> (PaddedPlane, PaddedPlane) {
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut a = PaddedPlane::new(w, h, pad, stride);
        let mut b = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                let v = lcg(seed);
                a.set(x, y, v);
                b.set(x, y, v);
            }
        }
        (a, b)
    }

    fn noisy_pred(seed: &mut u64, stride: usize, rows: usize) -> Vec<u8> {
        (0..stride * rows).map(|_| lcg(seed)).collect()
    }

    fn pred_as_plane(pred: &[u8], stride: usize, rows: usize) -> PaddedPlane {
        let mut pp = PaddedPlane::new(stride, rows, 0, stride);
        for y in 0..rows as isize {
            for x in 0..stride as isize {
                pp.set(x, y, pred[y as usize * stride + x as usize]);
            }
        }
        pp
    }

    fn coeffs<const N: usize>(seed: &mut u64) -> [i16; N] {
        core::array::from_fn(|_| lcg_i16(seed))
    }

    const SUBS: [(isize, isize); 4] = [(0, 0), (4, 0), (0, 4), (4, 4)];

    #[test]
    fn idct_four_t4_rec_matches_four_scalar_blocks() {
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..20 {
            let (mut pa, mut pb) = twin_planes(&mut seed);
            let dct: [i16; 64] = coeffs(&mut seed);
            let pred = noisy_pred(&mut seed, 16, 8);
            let pp = pred_as_plane(&pred, 16, 8);
            for (k, &(dx, dy)) in SUBS.iter().enumerate() {
                let sub: &[i16; 16] = (&dct[k << 4..][..16]).try_into().unwrap();
                idct_t4_rec_c(&mut pa.cursor_mut(6 + dx, 9 + dy), &pp.cursor(dx, dy), sub);
            }
            idct_four_t4_rec(&mut pb.cursor_mut(6, 9), &pp.cursor(0, 0), &dct);
            assert_eq!(pa.as_slice(), pb.as_slice());
        }
    }

    #[test]
    fn test_idct_res_add_pred8x8_parity() {
        use crate::decoder::decode_mb_aux::idct_res_add_pred8x8_c;

        let mut seed = 0xCAFE_BABE_1234_5678u64;
        for _ in 0..200 {
            let (mut pa, mut pb) = twin_planes(&mut seed);
            let rs: [i16; 64] = coeffs(&mut seed);
            idct_res_add_pred8x8_c(&mut pa.cursor_mut(4, 5), &rs);
            idct_res_add_pred8x8(&mut pb.cursor_mut(4, 5), &rs);
            assert_eq!(pa.as_slice(), pb.as_slice());
        }

        for dc in [
            0i16,
            1,
            -1,
            31,
            32,
            -32,
            64,
            -64,
            32735,
            32736,
            i16::MAX,
            i16::MIN,
        ] {
            let (mut pa, mut pb) = twin_planes(&mut seed);
            let mut rs = [0i16; 64];
            rs[0] = dc;
            idct_res_add_pred8x8_c(&mut pa.cursor_mut(4, 5), &rs);
            idct_res_add_pred8x8(&mut pb.cursor_mut(4, 5), &rs);
            assert_eq!(
                pa.as_slice(),
                pb.as_slice(),
                "8x8 DC-only mismatch for dc={dc}"
            );
        }

        for rs in [
            [i16::MIN; 64],
            [i16::MAX; 64],
            {
                let mut r = [0i16; 64];
                r[1] = 20000;
                r[3] = 20000;
                r[7] = 20000;
                r
            },
            {
                // Non-DC block hitting 2D vrshrq_n_s16::<6> near i16::MAX rounding.
                let mut r = [0i16; 64];
                r[0] = 32735;
                r[1] = 1;
                r
            },
            {
                let mut r = [0i16; 64];
                r[0] = -32736;
                r[8] = -1;
                r
            },
        ] {
            let (mut pa, mut pb) = twin_planes(&mut seed);
            idct_res_add_pred8x8_c(&mut pa.cursor_mut(4, 5), &rs);
            idct_res_add_pred8x8(&mut pb.cursor_mut(4, 5), &rs);
            assert_eq!(pa.as_slice(), pb.as_slice());
        }
    }

    #[test]
    fn test_idct_four_res_add_pred_parity() {
        use crate::decoder::decode_mb_aux::idct_four_res_add_pred_c;

        let mut seed = 0xDEAD_BEEF_F00D_1337u64;
        let nz_idx = [0usize, 1, 4, 5];

        for mask in 0u8..16 {
            for mode in 0u8..7 {
                let (mut pa, mut pb) = twin_planes(&mut seed);
                let mut rs = [0i16; 64];
                let mut nzc = [0i8; 6];
                for k in 0..4usize {
                    if (mask & (1 << k)) != 0 {
                        let base = k << 4;
                        match mode {
                            0 => {
                                // DC-only with nzc == 0 (I16x16 DC-only case)
                                rs[base] = lcg_i16(&mut seed);
                            }
                            1 => {
                                // DC-only with nzc == 1
                                rs[base] = lcg_i16(&mut seed);
                                nzc[nz_idx[k]] = 1;
                            }
                            2 => {
                                // Dense AC
                                for j in 0..16 {
                                    rs[base + j] = lcg_i16(&mut seed);
                                }
                                nzc[nz_idx[k]] = 16;
                            }
                            3 => {
                                // (DC, AC) horizontal pair
                                if k % 2 == 0 {
                                    rs[base] = lcg_i16(&mut seed);
                                } else {
                                    for j in 0..16 {
                                        rs[base + j] = lcg_i16(&mut seed);
                                    }
                                    nzc[nz_idx[k]] = 8;
                                }
                            }
                            4 => {
                                // (AC, DC) horizontal pair
                                if k % 2 == 1 {
                                    rs[base] = lcg_i16(&mut seed);
                                    nzc[nz_idx[k]] = 1;
                                } else {
                                    for j in 0..16 {
                                        rs[base + j] = lcg_i16(&mut seed);
                                    }
                                    nzc[nz_idx[k]] = 8;
                                }
                            }
                            5 => {
                                // nzc == 1 with dc == 0 and nonzero AC (guards vmaxvq_u32 check)
                                rs[base + 1 + (k * 3) % 15] = lcg_i16(&mut seed) | 1;
                                nzc[nz_idx[k]] = 1;
                            }
                            _ => {
                                // nzc > 1 with ac == 0 (takes full IDCT path cleanly)
                                rs[base] = lcg_i16(&mut seed);
                                nzc[nz_idx[k]] = 2;
                            }
                        }
                    }
                }
                idct_four_res_add_pred_c(&mut pa.cursor_mut(5, 6), &rs, &nzc);
                idct_four_res_add_pred(&mut pb.cursor_mut(5, 6), &rs, &nzc);
                assert_eq!(
                    pa.as_slice(),
                    pb.as_slice(),
                    "idct_four_res_add_pred mismatch for mask={mask:#x} mode={mode}"
                );
            }
        }

        // Tight / unaligned strides (8 and 13) for paired and single-block paths.
        for stride in [8usize, 13usize] {
            let mut a: Vec<u8> = (0..stride * 8).map(|_| lcg(&mut seed)).collect();
            let mut b = a.clone();
            let mut rs = [0i16; 64];
            for v in rs.iter_mut() {
                *v = lcg_i16(&mut seed);
            }
            let nzc = [16i8, 1, 0, 0, 1, 16];
            rs[17..32].fill(0);
            idct_four_res_add_pred_c(&mut PlaneCursorMut::new(&mut a, 0, stride), &rs, &nzc);
            idct_four_res_add_pred(&mut PlaneCursorMut::new(&mut b, 0, stride), &rs, &nzc);
            assert_eq!(a, b, "idct_four_res_add_pred mismatch at stride={stride}");
        }
    }
}
