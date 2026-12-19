// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! x86_64 SSE2 Intra Prediction Kernels.
//!
//! 16x16 luma, 8x8 chroma, and 4x4 luma intra predictors, serving both the encoder
//! candidate generator and the decoder in-place reconstructor.
//!
//! A kernel here is named for the operation, not for an instruction set — the same
//! name its twin has in `simd::aarch64`, since the module path says which implementation
//! is in use. Twenty-six of these predictors are scalar by design (pure V, H, DC/DC-NA
//! fills and the six 4x4 directional modes) and delegate to `common::intra_pred_common`.
//! `every_kernel_here_reaches_an_intrinsic` lists those twenty-six and requires
//! intrinsics in every other public kernel.

#![deny(unsafe_code)]

use super::arch::*;

use super::lanes::{ld4, ld8, ld16, st16, st32, to8, to16};
use super::sse2_token;
use crate::common::intra_pred_common::{
    Packed, PredOut, chroma_dc_quads_from_sums, chroma_dc_rows, chroma_plane_coeffs,
    fill_chroma_dc_rows, fill_rows, hdm4_u8x4_scaled4, i4x4_dc_mean, i4x4_ddl_from_top, i4x4_ddr,
    i4x4_hd, i4x4_hu, i4x4_sad9_scalar, i4x4_satd9_scalar, i4x4_vl_from_top, i4x4_vr,
    i16x16_plane_coeffs, pred_h, pred_h_in_place, pred_v, pred_v_in_place, put4, read_col1,
};
use crate::safe::plane::{BlockRows, PlaneCursor, PlaneCursorMut, RefSamples};
use crate::simd::{
    simd_entry,
    tokens::{Avx2Token, Sse2Token, Ssse3Token},
};

// ============================================================================
// 16x16 Luma Intra Prediction (SSE2)
// ============================================================================

simd_entry! {
    /// The 16x16 plane fill, from the three coefficients.
    #[target_feature(enable = "sse2")]
    fn i16x16_plane_fill<O: PredOut>(
        out: &mut O,
        top_shift: i32,
        left_shift: i32,
        lt_shift: i32,
        _token: Sse2Token,
    ) {
        let inc_minus = _mm_setr_epi16(-7, -6, -5, -4, -3, -2, -1, 0);
        let inc = _mm_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8);
        let b_vec = _mm_set1_epi16(top_shift as i16);
        let c_vec = _mm_set1_epi16(left_shift as i16);
        let mut s_vec = _mm_set1_epi16((lt_shift + 16 - 7 * left_shift) as i16);

        let term_lo = _mm_mullo_epi16(b_vec, inc_minus);
        let term_hi = _mm_mullo_epi16(b_vec, inc);

        for dy in 0..16 {
            let row_lo = _mm_srai_epi16(_mm_add_epi16(term_lo, s_vec), 5);
            let row_hi = _mm_srai_epi16(_mm_add_epi16(term_hi, s_vec), 5);
            let row = to16(_mm_packus_epi16(row_lo, row_hi));
            out.put(dy, &row);
            s_vec = _mm_add_epi16(s_vec, c_vec);
        }
    }

    /// The 16x16 DC mean over whichever of the two neighbour edges the variant uses.
    ///
    /// C++: `WelsI16x16LumaPredDc_c` and its `_T`/`_NA` siblings, which differ only in
    /// which sums are in scope and the rounding.
    #[target_feature(enable = "sse2")]
    fn i16x16_dc_mean<S: RefSamples, const USE_TOP: bool, const USE_LEFT: bool>(
        src: &S,
        _token: Sse2Token,
    ) -> u8 {
        let sum_top = if USE_TOP {
            let top = src.row_n::<16>(-1, 0);
            let sad = _mm_sad_epu8(ld16(&top), _mm_setzero_si128());
            _mm_cvtsi128_si32(sad) + _mm_extract_epi16(sad, 4)
        } else {
            0
        };
        let sum_left: i32 = if USE_LEFT {
            read_col1::<16, _>(src, 0, -1).into_iter().map(i32::from).sum()
        } else {
            0
        };
        match (USE_TOP, USE_LEFT) {
            (true, true) => ((16 + sum_top + sum_left) >> 5) as u8,
            (true, false) => ((8 + sum_top) >> 4) as u8,
            (false, true) => ((8 + sum_left) >> 4) as u8,
            (false, false) => 0x80,
        }
    }
}

simd_entry! {
    /// The 8x8 chroma plane fill, from the three coefficients.
    #[target_feature(enable = "sse2")]
    fn chroma_plane_fill<O: PredOut>(
        out: &mut O,
        top_shift: i32,
        left_shift: i32,
        lt_shift: i32,
        _token: Sse2Token,
    ) {
        let mul_b = _mm_setr_epi16(-3, -2, -1, 0, 1, 2, 3, 4);
        let b_vec = _mm_set1_epi16(top_shift as i16);
        let c_vec = _mm_set1_epi16(left_shift as i16);
        let mut s_vec = _mm_set1_epi16((lt_shift + 16 - 3 * left_shift) as i16);
        let term = _mm_mullo_epi16(b_vec, mul_b);

        for dy in 0..8 {
            let row_w = _mm_srai_epi16(_mm_add_epi16(term, s_vec), 5);
            let row_b = _mm_packus_epi16(row_w, row_w);
            out.put(dy, &to8(row_b));
            s_vec = _mm_add_epi16(s_vec, c_vec);
        }
    }
}

/// Vertical 16x16 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i16x16_luma_pred_v(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    pred_v::<16, _, _>(rec, &mut Packed::<16>(pred), 16)
}

/// Vertical 16x16 predictor in place (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    pred_v_in_place::<16>(pred)
}

/// Horizontal 16x16 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i16x16_luma_pred_h(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    pred_h::<16, _, _>(rec, &mut Packed::<16>(pred), 16)
}

/// Horizontal 16x16 predictor in place (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    pred_h_in_place::<16>(pred)
}

/// DC 16x16 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i16x16_luma_pred_dc(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    let mean = i16x16_dc_mean::<_, true, true>(rec, sse2_token());
    fill_rows(&mut Packed::<16>(pred), 16, &[mean; 16])
}

/// DC 16x16 predictor in place (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let mean = i16x16_dc_mean::<_, true, true>(pred, sse2_token());
    fill_rows(pred, 16, &[mean; 16])
}

/// DC Top 16x16 predictor (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let mean = i16x16_dc_mean::<_, true, false>(pred, sse2_token());
    fill_rows(pred, 16, &[mean; 16])
}

/// DC Left 16x16 predictor (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_dc_left(pred: &mut PlaneCursorMut<'_>) {
    let mean = i16x16_dc_mean::<_, false, true>(pred, sse2_token());
    fill_rows(pred, 16, &[mean; 16])
}

/// DC NA 16x16 predictor (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_dc_na(pred: &mut PlaneCursorMut<'_>) {
    fill_rows(pred, 16, &[0x80u8; 16])
}

/// Plane 16x16 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i16x16_luma_pred_plane(pred: &mut [u8; 256], rec: &PlaneCursor<'_>) {
    let (top_shift, left_shift, lt_shift) = i16x16_plane_coeffs(rec);
    i16x16_plane_fill(
        &mut Packed::<16>(pred),
        top_shift,
        left_shift,
        lt_shift,
        sse2_token(),
    )
}

/// Plane 16x16 predictor in place (decoder).
#[inline]
pub fn dec_i16x16_luma_pred_plane(pred: &mut PlaneCursorMut<'_>) {
    let (top_shift, left_shift, lt_shift) = i16x16_plane_coeffs(pred);
    i16x16_plane_fill(pred, top_shift, left_shift, lt_shift, sse2_token())
}

// ============================================================================
// 8x8 Chroma Intra Prediction (SSE2)
// ============================================================================

/// Vertical Chroma 8x8 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_chroma_pred_v(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    pred_v::<8, _, _>(rec, &mut Packed::<8>(pred), 8)
}

/// Vertical Chroma 8x8 predictor in place (decoder).
#[inline]
pub fn dec_chroma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    pred_v_in_place::<8>(pred)
}

/// Horizontal Chroma 8x8 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_chroma_pred_h(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    pred_h::<8, _, _>(rec, &mut Packed::<8>(pred), 8)
}

/// Horizontal Chroma 8x8 predictor in place (decoder).
#[inline]
pub fn dec_chroma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    pred_h_in_place::<8>(pred)
}

/// DC Chroma 8x8 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_chroma_pred_dc(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    let (top, bot) = chroma_dc_rows(rec);
    fill_chroma_dc_rows(&mut Packed::<8>(pred), &top, &bot);
}

/// DC Chroma 8x8 predictor in place (decoder).
#[inline]
pub fn dec_chroma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let (top, bot) = chroma_dc_rows(pred);
    fill_chroma_dc_rows(pred, &top, &bot);
}

simd_entry! {
    /// The row every line of the DC-top chroma predictor is filled with: the two
    /// 4-sample means of the neighbour row above, one `_mm_sad_epu8` over the pair.
    ///
    /// C++: `WelsIChromaPredDcTop_c` / `WelsDecoderIChromaPredDcTop_sse2`.
    #[target_feature(enable = "sse2")]
    fn chroma_dc_top_row<S: RefSamples>(src: &S, _token: Sse2Token) -> [u8; 8] {
        let top = src.row_n::<8>(-1, 0);
        // The halves in separate quadwords, so one `psadbw` sums each on its own.
        let halves = _mm_setr_epi32(
            i32::from_ne_bytes(top[..4].try_into().expect("top left half")),
            0,
            i32::from_ne_bytes(top[4..].try_into().expect("top right half")),
            0,
        );
        let sad = _mm_sad_epu8(halves, _mm_setzero_si128());
        let m1 = ((_mm_cvtsi128_si32(sad) + 2) >> 2) as u8;
        let m2 = ((_mm_extract_epi16(sad, 4) + 2) >> 2) as u8;
        [m1, m1, m1, m1, m2, m2, m2, m2]
    }
}

/// DC Top Chroma 8x8 predictor in place (decoder).
#[inline]
pub fn dec_chroma_pred_dc_top(pred: &mut PlaneCursorMut<'_>) {
    let row = chroma_dc_top_row(pred, sse2_token());
    fill_rows(pred, 8, &row)
}

/// Plane Chroma 8x8 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_chroma_pred_plane(pred: &mut [u8; 64], rec: &PlaneCursor<'_>) {
    let (top_shift, left_shift, lt_shift) = chroma_plane_coeffs(rec);
    chroma_plane_fill(
        &mut Packed::<8>(pred),
        top_shift,
        left_shift,
        lt_shift,
        sse2_token(),
    )
}

/// Plane Chroma 8x8 predictor in place (decoder).
#[inline]
pub fn dec_chroma_pred_plane(pred: &mut PlaneCursorMut<'_>) {
    let (top_shift, left_shift, lt_shift) = chroma_plane_coeffs(pred);
    chroma_plane_fill(pred, top_shift, left_shift, lt_shift, sse2_token())
}

// ============================================================================
// 4x4 Luma Intra Prediction (SSE2)
// ============================================================================

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn i4x4_v(pred: &mut [u8; 16], top: [u8; 4], _token: Sse2Token) {
        let t_u32 = i32::from_ne_bytes(top);
        let v = _mm_set1_epi32(t_u32);
        st16(pred, v);
    }

    #[target_feature(enable = "sse2")]
    fn i4x4_h(pred: &mut [u8; 16], l0: i8, l1: i8, l2: i8, l3: i8, _token: Sse2Token) {
        let v = _mm_setr_epi8(
            l0, l0, l0, l0, l1, l1, l1, l1, l2, l2, l2, l2, l3, l3, l3, l3,
        );
        st16(pred, v);
    }

    #[target_feature(enable = "sse2")]
    fn i4x4_dc(pred: &mut [u8; 16], mean: u8, _token: Sse2Token) {
        let v = _mm_set1_epi8(mean as i8);
        st16(pred, v);
    }
}

/// Vertical 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_v(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    let top = rec.row_n::<4>(-1, 0);
    i4x4_v(pred, top, sse2_token());
}

/// Vertical 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_v(pred: &mut PlaneCursorMut<'_>) {
    pred_v_in_place::<4>(pred)
}

/// Horizontal 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_h(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    let l0 = rec.at(-1, 0) as i8;
    let l1 = rec.at(-1, 1) as i8;
    let l2 = rec.at(-1, 2) as i8;
    let l3 = rec.at(-1, 3) as i8;
    i4x4_h(pred, l0, l1, l2, l3, sse2_token());
}

/// Horizontal 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_h(pred: &mut PlaneCursorMut<'_>) {
    pred_h_in_place::<4>(pred)
}

/// DC 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_dc(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    let mean = i4x4_dc_mean(rec);
    i4x4_dc(pred, mean, sse2_token());
}

/// DC 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_dc(pred: &mut PlaneCursorMut<'_>) {
    let mean = i4x4_dc_mean(pred);
    fill_rows(pred, 4, &[mean; 4])
}

/// Diagonal Down-Left (DDL) 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_ddl(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    *pred = i4x4_ddl_from_top(&rec.row_n(-1, 0));
}

/// Diagonal Down-Left (DDL) 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_ddl(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_ddl_from_top(&pred.row_n(-1, 0));
    put4(pred, &rows)
}

/// Diagonal Down-Right (DDR) 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_ddr(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    *pred = i4x4_ddr(rec);
}

/// Diagonal Down-Right (DDR) 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_ddr(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_ddr(&*pred);
    put4(pred, &rows)
}

/// Vertical Right (VR) 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_vr(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    *pred = i4x4_vr(rec);
}

/// Vertical Right (VR) 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_vr(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_vr(&*pred);
    put4(pred, &rows)
}

/// Horizontal Down (HD) 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_hd(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    *pred = i4x4_hd(rec);
}

/// Horizontal Down (HD) 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_hd(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_hd(&*pred);
    put4(pred, &rows)
}

/// Vertical Left (VL) 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_vl(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    *pred = i4x4_vl_from_top(&rec.row_n(-1, 0));
}

/// Vertical Left (VL) 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_vl(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_vl_from_top(&pred.row_n(-1, 0));
    put4(pred, &rows)
}

/// Horizontal Up (HU) 4x4 predictor for packed candidate buffer (encoder).
#[inline]
pub fn enc_i4x4_luma_pred_hu(pred: &mut [u8; 16], rec: &PlaneCursor<'_>) {
    *pred = i4x4_hu(rec);
}

/// Horizontal Up (HU) 4x4 predictor in place (decoder).
#[inline]
pub fn dec_i4x4_luma_pred_hu(pred: &mut PlaneCursorMut<'_>) {
    let rows = i4x4_hu(&*pred);
    put4(pred, &rows)
}

#[target_feature(enable = "avx2")]
#[inline]
fn reduce256(acc: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(acc);
    let hi = _mm256_extracti128_si256(acc, 1);
    let sum128 = _mm_add_epi64(lo, hi);
    let sum_hi = _mm_srli_si128(sum128, 8);
    _mm_cvtsi128_si32(_mm_add_epi32(sum128, sum_hi))
}

#[cold]
#[inline(never)]
fn combined3_sad_narrow(
    pred: &mut [u8; 256],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
    lambda: i32,
) -> (u8, i32) {
    let mut pred_v = [0u8; 256];
    let mut pred_h = [0u8; 256];
    let mut pred_dc = [0u8; 256];
    crate::encoder::get_intra_predictor::WelsI16x16LumaPredV_c(&mut pred_v, rec);
    crate::encoder::get_intra_predictor::WelsI16x16LumaPredH_c(&mut pred_h, rec);
    crate::encoder::get_intra_predictor::WelsI16x16LumaPredDc_c(&mut pred_dc, rec);
    let sad_v =
        crate::common::sad_common::sample_sad::<16, 16, _>(&PlaneCursor::new(&pred_v, 0, 16), enc);
    let sad_h =
        crate::common::sad_common::sample_sad::<16, 16, _>(&PlaneCursor::new(&pred_h, 0, 16), enc);
    let sad_dc =
        crate::common::sad_common::sample_sad::<16, 16, _>(&PlaneCursor::new(&pred_dc, 0, 16), enc);
    let cost_v = sad_v + lambda;
    let cost_h = sad_h + lambda * 3;
    let cost_dc = sad_dc + lambda * 3;
    if cost_dc < cost_h && cost_dc < cost_v {
        *pred = pred_dc;
        (2u8, cost_dc)
    } else if cost_h < cost_v {
        *pred = pred_h;
        (1u8, cost_h)
    } else {
        *pred = pred_v;
        (0u8, cost_v)
    }
}

simd_entry! {
    #[target_feature(enable = "avx2")]
    fn intra_16x16_combined3_sad_avx2(
        pred: &mut [u8; 256],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        lambda: i32,
        _token: Avx2Token,
    ) -> (u8, i32) {
        let top = rec.row_n::<16>(-1, 0);
        let left_span = rec.span::<1, 16>(0, -1);
        let enc_span = enc.span::<16, 16>(0, 0);
        let (Some((mut lh, lt)), Some((mut eh, et))) = (
            left_span.split_rows::<1, 16>(),
            enc_span.split_rows::<16, 16>(),
        ) else {
            return combined3_sad_narrow(pred, rec, enc, lambda);
        };

        let v_vec128 = ld16(&top);
        let sad_top = _mm_sad_epu8(v_vec128, _mm_setzero_si128());
        let sum_top = _mm_cvtsi128_si32(sad_top) + _mm_extract_epi16(sad_top, 4);

        let mut left = [0u8; 16];
        for dst in &mut left[..15] {
            *dst = lh.next().expect("left row")[0];
        }
        left[15] = lt()[0];
        let sad_left = _mm_sad_epu8(ld16(&left), _mm_setzero_si128());
        let sum_left = _mm_cvtsi128_si32(sad_left) + _mm_extract_epi16(sad_left, 4);

        let dc_val = ((16 + sum_top + sum_left) >> 5) as u8;
        let dc_vec256 = _mm256_set1_epi8(dc_val as i8);
        let v_vec256 = _mm256_broadcastsi128_si256(v_vec128);

        let mut acc_v = _mm256_setzero_si256();
        let mut acc_h = _mm256_setzero_si256();
        let mut acc_dc = _mm256_setzero_si256();

        for step in 0..7 {
            let y = step * 2;
            let enc0 = ld16(&eh.next().expect("enc row 0"));
            let enc1 = ld16(&eh.next().expect("enc row 1"));
            let enc256 = _mm256_set_m128i(enc1, enc0);

            let h0 = _mm_set1_epi8(left[y] as i8);
            let h1 = _mm_set1_epi8(left[y + 1] as i8);
            let h256 = _mm256_set_m128i(h1, h0);

            acc_v = _mm256_add_epi64(acc_v, _mm256_sad_epu8(enc256, v_vec256));
            acc_h = _mm256_add_epi64(acc_h, _mm256_sad_epu8(enc256, h256));
            acc_dc = _mm256_add_epi64(acc_dc, _mm256_sad_epu8(enc256, dc_vec256));
        }
        {
            let enc0 = ld16(&eh.next().expect("enc row 14"));
            let enc1 = ld16(&et());
            let enc256 = _mm256_set_m128i(enc1, enc0);
            let h0 = _mm_set1_epi8(left[14] as i8);
            let h1 = _mm_set1_epi8(left[15] as i8);
            let h256 = _mm256_set_m128i(h1, h0);
            acc_v = _mm256_add_epi64(acc_v, _mm256_sad_epu8(enc256, v_vec256));
            acc_h = _mm256_add_epi64(acc_h, _mm256_sad_epu8(enc256, h256));
            acc_dc = _mm256_add_epi64(acc_dc, _mm256_sad_epu8(enc256, dc_vec256));
        }

        let sad_v = reduce256(acc_v);
        let sad_h = reduce256(acc_h);
        let sad_dc = reduce256(acc_dc);

        let cost_v = sad_v + lambda;
        let cost_h = sad_h + lambda * 3;
        let cost_dc = sad_dc + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (2u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (0u8, cost_v)
        };

        match best_mode {
            0 => {
                for chunk in pred.as_chunks_mut::<32>().0 {
                    st32(chunk, v_vec256);
                }
            }
            1 => {
                for (y, chunk) in pred.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    st16(chunk, _mm_set1_epi8(left[y] as i8));
                }
            }
            _ => {
                for chunk in pred.as_chunks_mut::<32>().0 {
                    st32(chunk, dc_vec256);
                }
            }
        }

        (best_mode, best_cost)
    }

    #[target_feature(enable = "sse2")]
    fn intra_16x16_combined3_sad_sse2(
        pred: &mut [u8; 256],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        lambda: i32,
        _token: Sse2Token,
    ) -> (u8, i32) {
        let top = rec.row_n::<16>(-1, 0);
        let left_span = rec.span::<1, 16>(0, -1);
        let enc_span = enc.span::<16, 16>(0, 0);
        let (Some((mut lh, lt)), Some((eh, et))) = (
            left_span.split_rows::<1, 16>(),
            enc_span.split_rows::<16, 16>(),
        ) else {
            return combined3_sad_narrow(pred, rec, enc, lambda);
        };

        let v_vec = ld16(&top);
        let sad_top = _mm_sad_epu8(v_vec, _mm_setzero_si128());
        let sum_top = _mm_cvtsi128_si32(sad_top) + _mm_extract_epi16(sad_top, 4);

        let mut left = [0u8; 16];
        for dst in &mut left[..15] {
            *dst = lh.next().expect("left row")[0];
        }
        left[15] = lt()[0];
        let sad_left = _mm_sad_epu8(ld16(&left), _mm_setzero_si128());
        let sum_left = _mm_cvtsi128_si32(sad_left) + _mm_extract_epi16(sad_left, 4);

        let dc_val = ((16 + sum_top + sum_left) >> 5) as u8;
        let dc_vec = _mm_set1_epi8(dc_val as i8);

        let mut acc_v = _mm_setzero_si128();
        let mut acc_h = _mm_setzero_si128();
        let mut acc_dc = _mm_setzero_si128();

        for (y, er) in eh.enumerate() {
            let enc_vec = ld16(&er);
            let h_vec = _mm_set1_epi8(left[y] as i8);
            acc_v = _mm_add_epi64(acc_v, _mm_sad_epu8(enc_vec, v_vec));
            acc_h = _mm_add_epi64(acc_h, _mm_sad_epu8(enc_vec, h_vec));
            acc_dc = _mm_add_epi64(acc_dc, _mm_sad_epu8(enc_vec, dc_vec));
        }
        {
            let enc_vec = ld16(&et());
            let h_vec = _mm_set1_epi8(left[15] as i8);
            acc_v = _mm_add_epi64(acc_v, _mm_sad_epu8(enc_vec, v_vec));
            acc_h = _mm_add_epi64(acc_h, _mm_sad_epu8(enc_vec, h_vec));
            acc_dc = _mm_add_epi64(acc_dc, _mm_sad_epu8(enc_vec, dc_vec));
        }

        let hi_v = _mm_srli_si128(acc_v, 8);
        let sum_v = _mm_add_epi32(acc_v, hi_v);
        let sad_v = _mm_cvtsi128_si32(sum_v);

        let hi_h = _mm_srli_si128(acc_h, 8);
        let sum_h = _mm_add_epi32(acc_h, hi_h);
        let sad_h = _mm_cvtsi128_si32(sum_h);

        let hi_dc = _mm_srli_si128(acc_dc, 8);
        let sum_dc = _mm_add_epi32(acc_dc, hi_dc);
        let sad_dc = _mm_cvtsi128_si32(sum_dc);

        let cost_v = sad_v + lambda;
        let cost_h = sad_h + lambda * 3;
        let cost_dc = sad_dc + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (2u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (0u8, cost_v)
        };

        match best_mode {
            0 => {
                for chunk in pred.as_chunks_mut::<16>().0 {
                    st16(chunk, v_vec);
                }
            }
            1 => {
                for (y, chunk) in pred.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    st16(chunk, _mm_set1_epi8(left[y] as i8));
                }
            }
            _ => {
                for chunk in pred.as_chunks_mut::<16>().0 {
                    st16(chunk, dc_vec);
                }
            }
        }

        (best_mode, best_cost)
    }
}

/// Combined 3-mode (Vertical, Horizontal, DC) 16x16 Intra Prediction and SAD evaluation.
///
/// Evaluates modes 0 (V), 1 (H), and 2 (DC) simultaneously in a single streaming pass
/// over the source and reference macroblock lines, avoiding intermediate prediction buffers
/// and multiple passes over the input samples.
///
/// Upstream asm: `WelsIntra16x16Combined3Sad_ssse3` in `codec/common/x86/satd_sad.asm`.
#[inline(always)]
pub fn intra_16x16_combined3_sad(
    pred: &mut [u8; 256],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
    lambda: i32,
) -> (u8, i32) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        intra_16x16_combined3_sad_avx2(pred, rec, enc, lambda, token)
    } else {
        intra_16x16_combined3_sad_sse2(pred, rec, enc, lambda, sse2_token())
    }
}

type EncSpan<'a> = <PlaneCursor<'a> as RefSamples>::Span<'a>;

#[inline(always)]
fn pack_i16x4(w: [i16; 4]) -> i64 {
    let bytes: [[u8; 2]; 4] = w.map(i16::to_ne_bytes);
    i64::from_ne_bytes(*bytes.as_flattened().first_chunk::<8>().expect("8 bytes"))
}

#[inline(always)]
fn splat8_i64(v: u8) -> i64 {
    i64::from_ne_bytes([v; 8])
}

#[target_feature(enable = "sse2")]
#[inline]
fn sum_pos_i16_8(v: __m128i) -> i32 {
    let d = _mm_madd_epi16(v, _mm_set1_epi16(1));
    let s64 = _mm_add_epi32(d, _mm_unpackhi_epi64(d, d));
    _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_srli_si128::<4>(s64)))
}

#[target_feature(enable = "sse2")]
#[inline]
fn sum_u16_8_wide(v: __m128i) -> i32 {
    let zero = _mm_setzero_si128();
    let sum32 = _mm_add_epi32(_mm_unpacklo_epi16(v, zero), _mm_unpackhi_epi16(v, zero));
    let s64 = _mm_add_epi32(sum32, _mm_unpackhi_epi64(sum32, sum32));
    _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_srli_si128::<4>(s64)))
}

#[target_feature(enable = "avx2")]
#[inline]
fn sum_pos_i16_16_avx2(v: __m256i) -> i32 {
    let d = _mm256_madd_epi16(v, _mm256_set1_epi16(1));
    let sum128 = _mm_add_epi32(_mm256_castsi256_si128(d), _mm256_extracti128_si256::<1>(d));
    let s64 = _mm_add_epi32(sum128, _mm_unpackhi_epi64(sum128, sum128));
    _mm_cvtsi128_si32(_mm_add_epi32(s64, _mm_srli_si128::<4>(s64)))
}

#[target_feature(enable = "sse2")]
#[inline]
fn hdm4_sse2(
    a0: __m128i,
    a1: __m128i,
    a2: __m128i,
    a3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let p0 = _mm_add_epi16(a0, a1);
    let p1 = _mm_add_epi16(a2, a3);
    let m0 = _mm_sub_epi16(a0, a1);
    let m1 = _mm_sub_epi16(a2, a3);
    (
        _mm_add_epi16(p0, p1),
        _mm_sub_epi16(p0, p1),
        _mm_add_epi16(m0, m1),
        _mm_sub_epi16(m0, m1),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn transpose_4x4x2_sse2(
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let t01_lo = _mm_unpacklo_epi16(v0, v1);
    let t23_lo = _mm_unpacklo_epi16(v2, v3);
    let t01_hi = _mm_unpackhi_epi16(v0, v1);
    let t23_hi = _mm_unpackhi_epi16(v2, v3);

    let c01_b0 = _mm_unpacklo_epi32(t01_lo, t23_lo);
    let c23_b0 = _mm_unpackhi_epi32(t01_lo, t23_lo);
    let c01_b1 = _mm_unpacklo_epi32(t01_hi, t23_hi);
    let c23_b1 = _mm_unpackhi_epi32(t01_hi, t23_hi);

    (
        _mm_unpacklo_epi64(c01_b0, c01_b1),
        _mm_unpackhi_epi64(c01_b0, c01_b1),
        _mm_unpacklo_epi64(c23_b0, c23_b1),
        _mm_unpackhi_epi64(c23_b0, c23_b1),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn top_v_subs_sse2(top8: __m128i) -> (__m128i, __m128i, __m128i, __m128i) {
    let zero = _mm_setzero_si128();
    let top_w4 = _mm_slli_epi16::<2>(_mm_unpacklo_epi8(top8, zero));
    let (c0, c1, c2, c3) = transpose_4x4x2_sse2(top_w4, zero, zero, zero);
    hdm4_sse2(c0, c1, c2, c3)
}

#[target_feature(enable = "sse2")]
#[inline]
fn abs_epi16_sse2(v: __m128i, zero: __m128i) -> __m128i {
    // Exact for |v| <= 32767; 4x4 Hadamard differences of u8 samples are bounded by +/- 4080.
    _mm_max_epi16(v, _mm_sub_epi16(zero, v))
}

#[target_feature(enable = "sse2")]
#[inline]
fn satd_strip_8x4_sse2(
    e0: &[u8],
    e1: &[u8],
    e2: &[u8],
    e3: &[u8],
    v_subs: (__m128i, __m128i, __m128i, __m128i),
    h_vec: __m128i,
    dc_vec: __m128i,
) -> (__m128i, __m128i, __m128i) {
    let zero = _mm_setzero_si128();
    let r0 = _mm_unpacklo_epi8(ld8(e0), zero);
    let r1 = _mm_unpacklo_epi8(ld8(e1), zero);
    let r2 = _mm_unpacklo_epi8(ld8(e2), zero);
    let r3 = _mm_unpacklo_epi8(ld8(e3), zero);

    let (v0, v1, v2, v3) = hdm4_sse2(r0, r1, r2, r3);
    let (c0, c1, c2, c3) = transpose_4x4x2_sse2(v0, v1, v2, v3);
    let (f0, f1, f2, f3) = hdm4_sse2(c0, c1, c2, c3);

    let dv0 = abs_epi16_sse2(_mm_sub_epi16(f0, v_subs.0), zero);
    let dv1 = abs_epi16_sse2(_mm_sub_epi16(f1, v_subs.1), zero);
    let dv2 = abs_epi16_sse2(_mm_sub_epi16(f2, v_subs.2), zero);
    let dv3 = abs_epi16_sse2(_mm_sub_epi16(f3, v_subs.3), zero);
    let strip_v = _mm_add_epi16(_mm_add_epi16(dv0, dv1), _mm_add_epi16(dv2, dv3));

    let abs123 = _mm_add_epi16(
        abs_epi16_sse2(f1, zero),
        _mm_add_epi16(abs_epi16_sse2(f2, zero), abs_epi16_sse2(f3, zero)),
    );
    let strip_h = _mm_add_epi16(abs_epi16_sse2(_mm_sub_epi16(f0, h_vec), zero), abs123);
    let strip_dc = _mm_add_epi16(abs_epi16_sse2(_mm_sub_epi16(f0, dc_vec), zero), abs123);

    (strip_v, strip_h, strip_dc)
}

#[target_feature(enable = "avx2")]
#[inline]
fn hdm4_avx2(
    a0: __m256i,
    a1: __m256i,
    a2: __m256i,
    a3: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let p0 = _mm256_add_epi16(a0, a1);
    let p1 = _mm256_add_epi16(a2, a3);
    let m0 = _mm256_sub_epi16(a0, a1);
    let m1 = _mm256_sub_epi16(a2, a3);
    (
        _mm256_add_epi16(p0, p1),
        _mm256_sub_epi16(p0, p1),
        _mm256_add_epi16(m0, m1),
        _mm256_sub_epi16(m0, m1),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn transpose_4x4x4_avx2(
    v0: __m256i,
    v1: __m256i,
    v2: __m256i,
    v3: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let t01_lo = _mm256_unpacklo_epi16(v0, v1);
    let t23_lo = _mm256_unpacklo_epi16(v2, v3);
    let t01_hi = _mm256_unpackhi_epi16(v0, v1);
    let t23_hi = _mm256_unpackhi_epi16(v2, v3);

    let c01_b02 = _mm256_unpacklo_epi32(t01_lo, t23_lo);
    let c23_b02 = _mm256_unpackhi_epi32(t01_lo, t23_lo);
    let c01_b13 = _mm256_unpacklo_epi32(t01_hi, t23_hi);
    let c23_b13 = _mm256_unpackhi_epi32(t01_hi, t23_hi);

    (
        _mm256_unpacklo_epi64(c01_b02, c01_b13),
        _mm256_unpackhi_epi64(c01_b02, c01_b13),
        _mm256_unpacklo_epi64(c23_b02, c23_b13),
        _mm256_unpackhi_epi64(c23_b02, c23_b13),
    )
}

#[target_feature(enable = "avx2")]
#[inline]
fn top_v_subs_avx2(top16: __m128i) -> (__m256i, __m256i, __m256i, __m256i) {
    let top_w4 = _mm256_slli_epi16::<2>(_mm256_cvtepu8_epi16(top16));
    let zero = _mm256_setzero_si256();
    let (c0, c1, c2, c3) = transpose_4x4x4_avx2(top_w4, zero, zero, zero);
    hdm4_avx2(c0, c1, c2, c3)
}

#[target_feature(enable = "avx2")]
#[inline]
fn satd_strip_16x4_avx2(
    e0: __m128i,
    e1: __m128i,
    e2: __m128i,
    e3: __m128i,
    v_subs: (__m256i, __m256i, __m256i, __m256i),
    h_vec: __m256i,
    dc_vec: __m256i,
) -> (__m256i, __m256i, __m256i) {
    let r0 = _mm256_cvtepu8_epi16(e0);
    let r1 = _mm256_cvtepu8_epi16(e1);
    let r2 = _mm256_cvtepu8_epi16(e2);
    let r3 = _mm256_cvtepu8_epi16(e3);

    let (v0, v1, v2, v3) = hdm4_avx2(r0, r1, r2, r3);
    let (c0, c1, c2, c3) = transpose_4x4x4_avx2(v0, v1, v2, v3);
    let (f0, f1, f2, f3) = hdm4_avx2(c0, c1, c2, c3);

    let dv0 = _mm256_abs_epi16(_mm256_sub_epi16(f0, v_subs.0));
    let dv1 = _mm256_abs_epi16(_mm256_sub_epi16(f1, v_subs.1));
    let dv2 = _mm256_abs_epi16(_mm256_sub_epi16(f2, v_subs.2));
    let dv3 = _mm256_abs_epi16(_mm256_sub_epi16(f3, v_subs.3));
    let strip_v = _mm256_add_epi16(_mm256_add_epi16(dv0, dv1), _mm256_add_epi16(dv2, dv3));

    let abs123 = _mm256_add_epi16(
        _mm256_abs_epi16(f1),
        _mm256_add_epi16(_mm256_abs_epi16(f2), _mm256_abs_epi16(f3)),
    );
    let strip_h = _mm256_add_epi16(_mm256_abs_epi16(_mm256_sub_epi16(f0, h_vec)), abs123);
    let strip_dc = _mm256_add_epi16(_mm256_abs_epi16(_mm256_sub_epi16(f0, dc_vec)), abs123);

    (strip_v, strip_h, strip_dc)
}

#[target_feature(enable = "sse2")]
#[inline]
fn write_chroma_pred_sse2(
    dst: &mut [u8; 64],
    mode: u8,
    top: &[u8; 8],
    left: &[u8; 8],
    dc_top: &[u8; 8],
    dc_bot: &[u8; 8],
) {
    match mode {
        2 => {
            let v = _mm_set1_epi64x(i64::from_ne_bytes(*top));
            for chunk in dst.as_chunks_mut::<16>().0 {
                st16(chunk, v);
            }
        }
        1 => {
            for (step, chunk) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let y = step * 2;
                st16(
                    chunk,
                    _mm_set_epi64x(splat8_i64(left[y + 1]), splat8_i64(left[y])),
                );
            }
        }
        _ => {
            let vt = _mm_set1_epi64x(i64::from_ne_bytes(*dc_top));
            let vb = _mm_set1_epi64x(i64::from_ne_bytes(*dc_bot));
            st16(&mut dst[..16], vt);
            st16(&mut dst[16..32], vt);
            st16(&mut dst[32..48], vb);
            st16(&mut dst[48..64], vb);
        }
    }
}

#[target_feature(enable = "avx2")]
#[inline]
fn write_chroma_pred_avx2(
    dst: &mut [u8; 64],
    mode: u8,
    top: &[u8; 8],
    left: &[u8; 8],
    dc_top: &[u8; 8],
    dc_bot: &[u8; 8],
) {
    match mode {
        2 => {
            let v = _mm256_set1_epi64x(i64::from_ne_bytes(*top));
            st32(&mut dst[..32], v);
            st32(&mut dst[32..64], v);
        }
        1 => {
            st32(
                &mut dst[..32],
                _mm256_set_epi64x(
                    splat8_i64(left[3]),
                    splat8_i64(left[2]),
                    splat8_i64(left[1]),
                    splat8_i64(left[0]),
                ),
            );
            st32(
                &mut dst[32..64],
                _mm256_set_epi64x(
                    splat8_i64(left[7]),
                    splat8_i64(left[6]),
                    splat8_i64(left[5]),
                    splat8_i64(left[4]),
                ),
            );
        }
        _ => {
            st32(
                &mut dst[..32],
                _mm256_set1_epi64x(i64::from_ne_bytes(*dc_top)),
            );
            st32(
                &mut dst[32..64],
                _mm256_set1_epi64x(i64::from_ne_bytes(*dc_bot)),
            );
        }
    }
}

simd_entry! {
    #[target_feature(enable = "avx2")]
    fn intra_16x16_combined3_satd_avx2(
        pred: &mut [u8; 256],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        lambda: i32,
        _token: Avx2Token,
    ) -> (u8, i32) {
        let top = rec.row_n::<16>(-1, 0);
        let left = read_col1::<16, _>(rec, 0, -1);
        let enc_span = enc.span::<16, 16>(0, 0);
        let (qs, st) = enc_span.all_4_quads::<16>();

        let v_vec128 = ld16(&top);
        let sad_top = _mm_sad_epu8(v_vec128, _mm_setzero_si128());
        let sum_top = _mm_cvtsi128_si32(sad_top) + _mm_extract_epi16::<4>(sad_top);

        let mut sum_left = 0i32;
        let mut h_quads = [0i64; 4];
        for s in 0..4 {
            let l4 = [
                left[s * 4],
                left[s * 4 + 1],
                left[s * 4 + 2],
                left[s * 4 + 3],
            ];
            let (sl, hl) = hdm4_u8x4_scaled4(l4);
            sum_left += sl;
            h_quads[s] = pack_i16x4(hl);
        }

        let dc_val = ((16 + sum_top + sum_left) >> 5) as u8;
        let dc_vec = _mm256_set1_epi64x(pack_i16x4([(dc_val as i16) << 4, 0, 0, 0]));
        let v_subs = top_v_subs_avx2(v_vec128);

        let mut acc_v = _mm256_setzero_si256();
        let mut acc_h = _mm256_setzero_si256();
        let mut acc_dc = _mm256_setzero_si256();

        for (s, q) in qs.into_iter().enumerate() {
            let (e0, e1, e2, e3) = EncSpan::read_quad::<16>(q, st);
            let (sv, sh, sdc) = satd_strip_16x4_avx2(
                ld16(&e0),
                ld16(&e1),
                ld16(&e2),
                ld16(&e3),
                v_subs,
                _mm256_set1_epi64x(h_quads[s]),
                dc_vec,
            );
            acc_v = _mm256_add_epi16(acc_v, sv);
            acc_h = _mm256_add_epi16(acc_h, sh);
            acc_dc = _mm256_add_epi16(acc_dc, sdc);
        }

        let satd_v = sum_pos_i16_16_avx2(acc_v) >> 1;
        let satd_h = sum_pos_i16_16_avx2(acc_h) >> 1;
        let satd_dc = sum_pos_i16_16_avx2(acc_dc) >> 1;

        let cost_v = satd_v + lambda;
        let cost_h = satd_h + lambda * 3;
        let cost_dc = satd_dc + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (2u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (0u8, cost_v)
        };

        match best_mode {
            0 => {
                let v_vec256 = _mm256_broadcastsi128_si256(v_vec128);
                for chunk in pred.as_chunks_mut::<32>().0 {
                    st32(chunk, v_vec256);
                }
            }
            1 => {
                for (y, chunk) in pred.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    st16(chunk, _mm_set1_epi8(left[y] as i8));
                }
            }
            _ => {
                let dc_vec256 = _mm256_set1_epi8(dc_val as i8);
                for chunk in pred.as_chunks_mut::<32>().0 {
                    st32(chunk, dc_vec256);
                }
            }
        }

        (best_mode, best_cost)
    }

    #[target_feature(enable = "sse2")]
    fn intra_16x16_combined3_satd_sse2(
        pred: &mut [u8; 256],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        lambda: i32,
        _token: Sse2Token,
    ) -> (u8, i32) {
        let top = rec.row_n::<16>(-1, 0);
        let left = read_col1::<16, _>(rec, 0, -1);
        let enc_span = enc.span::<16, 16>(0, 0);
        let (qs, st) = enc_span.all_4_quads::<16>();

        let v_vec = ld16(&top);
        let sad_top = _mm_sad_epu8(v_vec, _mm_setzero_si128());
        let sum_top = _mm_cvtsi128_si32(sad_top) + _mm_extract_epi16::<4>(sad_top);

        let mut sum_left = 0i32;
        let mut h_quads = [0i64; 4];
        for s in 0..4 {
            let l4 = [
                left[s * 4],
                left[s * 4 + 1],
                left[s * 4 + 2],
                left[s * 4 + 3],
            ];
            let (sl, hl) = hdm4_u8x4_scaled4(l4);
            sum_left += sl;
            h_quads[s] = pack_i16x4(hl);
        }

        let dc_val = ((16 + sum_top + sum_left) >> 5) as u8;
        let dc_vec = _mm_set1_epi64x(pack_i16x4([(dc_val as i16) << 4, 0, 0, 0]));
        let v_subs_lo = top_v_subs_sse2(ld8(&top[..8]));
        let v_subs_hi = top_v_subs_sse2(ld8(&top[8..]));

        let mut acc_v = _mm_setzero_si128();
        let mut acc_h = _mm_setzero_si128();
        let mut acc_dc = _mm_setzero_si128();

        for (s, q) in qs.into_iter().enumerate() {
            let (e0, e1, e2, e3) = EncSpan::read_quad::<16>(q, st);
            let h_vec = _mm_set1_epi64x(h_quads[s]);
            let (sv0, sh0, sdc0) =
                satd_strip_8x4_sse2(&e0[..8], &e1[..8], &e2[..8], &e3[..8], v_subs_lo, h_vec, dc_vec);
            let (sv1, sh1, sdc1) =
                satd_strip_8x4_sse2(&e0[8..], &e1[8..], &e2[8..], &e3[8..], v_subs_hi, h_vec, dc_vec);
            acc_v = _mm_add_epi16(acc_v, _mm_add_epi16(sv0, sv1));
            acc_h = _mm_add_epi16(acc_h, _mm_add_epi16(sh0, sh1));
            acc_dc = _mm_add_epi16(acc_dc, _mm_add_epi16(sdc0, sdc1));
        }

        let satd_v = sum_u16_8_wide(acc_v) >> 1;
        let satd_h = sum_u16_8_wide(acc_h) >> 1;
        let satd_dc = sum_u16_8_wide(acc_dc) >> 1;

        let cost_v = satd_v + lambda;
        let cost_h = satd_h + lambda * 3;
        let cost_dc = satd_dc + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (2u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (0u8, cost_v)
        };

        match best_mode {
            0 => {
                for chunk in pred.as_chunks_mut::<16>().0 {
                    st16(chunk, v_vec);
                }
            }
            1 => {
                for (y, chunk) in pred.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                    st16(chunk, _mm_set1_epi8(left[y] as i8));
                }
            }
            _ => {
                let dc_vec_b = _mm_set1_epi8(dc_val as i8);
                for chunk in pred.as_chunks_mut::<16>().0 {
                    st16(chunk, dc_vec_b);
                }
            }
        }

        (best_mode, best_cost)
    }

    #[target_feature(enable = "avx2")]
    fn intra_chroma_8x8_combined3_sad_avx2(
        pred_cb_cr: &mut [u8; 128],
        rec_cb: &PlaneCursor<'_>,
        enc_cb: &PlaneCursor<'_>,
        rec_cr: &PlaneCursor<'_>,
        enc_cr: &PlaneCursor<'_>,
        lambda: i32,
        _token: Avx2Token,
    ) -> (u8, i32) {
        let top_cb = rec_cb.row_n::<8>(-1, 0);
        let top_cr = rec_cr.row_n::<8>(-1, 0);
        let left_cb = read_col1::<8, _>(rec_cb, 0, -1);
        let left_cr = read_col1::<8, _>(rec_cr, 0, -1);
        let enc_cb_span = enc_cb.span::<8, 8>(0, 0);
        let enc_cr_span = enc_cr.span::<8, 8>(0, 0);
        let ([qb0, qb1], stb) = enc_cb_span.all_2_quads::<8>();
        let ([qr0, qr1], str_) = enc_cr_span.all_2_quads::<8>();

        let v_vec128 = _mm_set_epi64x(i64::from_ne_bytes(top_cr), i64::from_ne_bytes(top_cb));
        let l_vec128 = _mm_set_epi64x(i64::from_ne_bytes(left_cr), i64::from_ne_bytes(left_cb));
        let edges256 = _mm256_set_m128i(l_vec128, v_vec128);
        let sums4 = _mm256_madd_epi16(
            _mm256_maddubs_epi16(edges256, _mm256_set1_epi8(1)),
            _mm256_set1_epi16(1),
        );
        let sums_t = _mm256_castsi256_si128(sums4);
        let sums_l = _mm256_extracti128_si256::<1>(sums4);
        let (_, dc_top_cb, dc_bot_cb) = chroma_dc_quads_from_sums(
            _mm_cvtsi128_si32(sums_t),
            _mm_cvtsi128_si32(_mm_srli_si128::<4>(sums_t)),
            _mm_cvtsi128_si32(sums_l),
            _mm_cvtsi128_si32(_mm_srli_si128::<4>(sums_l)),
        );
        let (_, dc_top_cr, dc_bot_cr) = chroma_dc_quads_from_sums(
            _mm_cvtsi128_si32(_mm_srli_si128::<8>(sums_t)),
            _mm_cvtsi128_si32(_mm_srli_si128::<12>(sums_t)),
            _mm_cvtsi128_si32(_mm_srli_si128::<8>(sums_l)),
            _mm_cvtsi128_si32(_mm_srli_si128::<12>(sums_l)),
        );

        let v_vec256 = _mm256_broadcastsi128_si256(v_vec128);
        let dc_top256 = _mm256_broadcastsi128_si256(_mm_set_epi64x(
            i64::from_ne_bytes(dc_top_cr),
            i64::from_ne_bytes(dc_top_cb),
        ));
        let dc_bot256 = _mm256_broadcastsi128_si256(_mm_set_epi64x(
            i64::from_ne_bytes(dc_bot_cr),
            i64::from_ne_bytes(dc_bot_cb),
        ));

        let (cb0, cb1, cb2, cb3) = EncSpan::read_quad::<8>(qb0, stb);
        let (cr0, cr1, cr2, cr3) = EncSpan::read_quad::<8>(qr0, str_);
        let enc01 = _mm256_set_epi64x(
            i64::from_ne_bytes(cr1),
            i64::from_ne_bytes(cb1),
            i64::from_ne_bytes(cr0),
            i64::from_ne_bytes(cb0),
        );
        let enc23 = _mm256_set_epi64x(
            i64::from_ne_bytes(cr3),
            i64::from_ne_bytes(cb3),
            i64::from_ne_bytes(cr2),
            i64::from_ne_bytes(cb2),
        );
        let h01 = _mm256_set_epi64x(
            splat8_i64(left_cr[1]),
            splat8_i64(left_cb[1]),
            splat8_i64(left_cr[0]),
            splat8_i64(left_cb[0]),
        );
        let h23 = _mm256_set_epi64x(
            splat8_i64(left_cr[3]),
            splat8_i64(left_cb[3]),
            splat8_i64(left_cr[2]),
            splat8_i64(left_cb[2]),
        );

        let mut acc_v = _mm256_add_epi64(
            _mm256_sad_epu8(enc01, v_vec256),
            _mm256_sad_epu8(enc23, v_vec256),
        );
        let mut acc_h = _mm256_add_epi64(
            _mm256_sad_epu8(enc01, h01),
            _mm256_sad_epu8(enc23, h23),
        );
        let mut acc_dc = _mm256_add_epi64(
            _mm256_sad_epu8(enc01, dc_top256),
            _mm256_sad_epu8(enc23, dc_top256),
        );

        let (cb4, cb5, cb6, cb7) = EncSpan::read_quad::<8>(qb1, stb);
        let (cr4, cr5, cr6, cr7) = EncSpan::read_quad::<8>(qr1, str_);
        let enc45 = _mm256_set_epi64x(
            i64::from_ne_bytes(cr5),
            i64::from_ne_bytes(cb5),
            i64::from_ne_bytes(cr4),
            i64::from_ne_bytes(cb4),
        );
        let enc67 = _mm256_set_epi64x(
            i64::from_ne_bytes(cr7),
            i64::from_ne_bytes(cb7),
            i64::from_ne_bytes(cr6),
            i64::from_ne_bytes(cb6),
        );
        let h45 = _mm256_set_epi64x(
            splat8_i64(left_cr[5]),
            splat8_i64(left_cb[5]),
            splat8_i64(left_cr[4]),
            splat8_i64(left_cb[4]),
        );
        let h67 = _mm256_set_epi64x(
            splat8_i64(left_cr[7]),
            splat8_i64(left_cb[7]),
            splat8_i64(left_cr[6]),
            splat8_i64(left_cb[6]),
        );

        acc_v = _mm256_add_epi64(
            acc_v,
            _mm256_add_epi64(
                _mm256_sad_epu8(enc45, v_vec256),
                _mm256_sad_epu8(enc67, v_vec256),
            ),
        );
        acc_h = _mm256_add_epi64(
            acc_h,
            _mm256_add_epi64(
                _mm256_sad_epu8(enc45, h45),
                _mm256_sad_epu8(enc67, h67),
            ),
        );
        acc_dc = _mm256_add_epi64(
            acc_dc,
            _mm256_add_epi64(
                _mm256_sad_epu8(enc45, dc_bot256),
                _mm256_sad_epu8(enc67, dc_bot256),
            ),
        );

        let sad_v = reduce256(acc_v);
        let sad_h = reduce256(acc_h);
        let sad_dc = reduce256(acc_dc);

        let cost_dc = sad_dc + lambda;
        let cost_h = sad_h + lambda * 3;
        let cost_v = sad_v + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (0u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (2u8, cost_v)
        };

        let (cb_dst, cr_dst) = pred_cb_cr.split_at_mut(64);
        write_chroma_pred_avx2(
            cb_dst.first_chunk_mut::<64>().expect("cb 64"),
            best_mode,
            &top_cb,
            &left_cb,
            &dc_top_cb,
            &dc_bot_cb,
        );
        write_chroma_pred_avx2(
            cr_dst.first_chunk_mut::<64>().expect("cr 64"),
            best_mode,
            &top_cr,
            &left_cr,
            &dc_top_cr,
            &dc_bot_cr,
        );

        (best_mode, best_cost)
    }

    #[target_feature(enable = "sse2")]
    fn intra_chroma_8x8_combined3_sad_sse2(
        pred_cb_cr: &mut [u8; 128],
        rec_cb: &PlaneCursor<'_>,
        enc_cb: &PlaneCursor<'_>,
        rec_cr: &PlaneCursor<'_>,
        enc_cr: &PlaneCursor<'_>,
        lambda: i32,
        _token: Sse2Token,
    ) -> (u8, i32) {
        let top_cb = rec_cb.row_n::<8>(-1, 0);
        let top_cr = rec_cr.row_n::<8>(-1, 0);
        let left_cb = read_col1::<8, _>(rec_cb, 0, -1);
        let left_cr = read_col1::<8, _>(rec_cr, 0, -1);
        let enc_cb_span = enc_cb.span::<8, 8>(0, 0);
        let enc_cr_span = enc_cr.span::<8, 8>(0, 0);
        let ([qb0, qb1], stb) = enc_cb_span.all_2_quads::<8>();
        let ([qr0, qr1], str_) = enc_cr_span.all_2_quads::<8>();

        let (t0_cb, _) = hdm4_u8x4_scaled4([top_cb[0], top_cb[1], top_cb[2], top_cb[3]]);
        let (t1_cb, _) = hdm4_u8x4_scaled4([top_cb[4], top_cb[5], top_cb[6], top_cb[7]]);
        let (l0_cb, _) = hdm4_u8x4_scaled4([left_cb[0], left_cb[1], left_cb[2], left_cb[3]]);
        let (l1_cb, _) = hdm4_u8x4_scaled4([left_cb[4], left_cb[5], left_cb[6], left_cb[7]]);
        let (_, dc_top_cb, dc_bot_cb) = chroma_dc_quads_from_sums(t0_cb, t1_cb, l0_cb, l1_cb);

        let (t0_cr, _) = hdm4_u8x4_scaled4([top_cr[0], top_cr[1], top_cr[2], top_cr[3]]);
        let (t1_cr, _) = hdm4_u8x4_scaled4([top_cr[4], top_cr[5], top_cr[6], top_cr[7]]);
        let (l0_cr, _) = hdm4_u8x4_scaled4([left_cr[0], left_cr[1], left_cr[2], left_cr[3]]);
        let (l1_cr, _) = hdm4_u8x4_scaled4([left_cr[4], left_cr[5], left_cr[6], left_cr[7]]);
        let (_, dc_top_cr, dc_bot_cr) = chroma_dc_quads_from_sums(t0_cr, t1_cr, l0_cr, l1_cr);

        let v_vec = _mm_set_epi64x(i64::from_ne_bytes(top_cr), i64::from_ne_bytes(top_cb));
        let dc_top_vec = _mm_set_epi64x(
            i64::from_ne_bytes(dc_top_cr),
            i64::from_ne_bytes(dc_top_cb),
        );
        let dc_bot_vec = _mm_set_epi64x(
            i64::from_ne_bytes(dc_bot_cr),
            i64::from_ne_bytes(dc_bot_cb),
        );

        let mut acc_v = _mm_setzero_si128();
        let mut acc_h = _mm_setzero_si128();
        let mut acc_dc = _mm_setzero_si128();

        let (cb0, cb1, cb2, cb3) = EncSpan::read_quad::<8>(qb0, stb);
        let (cr0, cr1, cr2, cr3) = EncSpan::read_quad::<8>(qr0, str_);
        for (y, (cb_r, cr_r)) in [(cb0, cr0), (cb1, cr1), (cb2, cr2), (cb3, cr3)]
            .into_iter()
            .enumerate()
        {
            let enc_vec = _mm_set_epi64x(i64::from_ne_bytes(cr_r), i64::from_ne_bytes(cb_r));
            let h_vec = _mm_set_epi64x(splat8_i64(left_cr[y]), splat8_i64(left_cb[y]));
            acc_v = _mm_add_epi64(acc_v, _mm_sad_epu8(enc_vec, v_vec));
            acc_h = _mm_add_epi64(acc_h, _mm_sad_epu8(enc_vec, h_vec));
            acc_dc = _mm_add_epi64(acc_dc, _mm_sad_epu8(enc_vec, dc_top_vec));
        }

        let (cb4, cb5, cb6, cb7) = EncSpan::read_quad::<8>(qb1, stb);
        let (cr4, cr5, cr6, cr7) = EncSpan::read_quad::<8>(qr1, str_);
        for (k, (cb_r, cr_r)) in [(cb4, cr4), (cb5, cr5), (cb6, cr6), (cb7, cr7)]
            .into_iter()
            .enumerate()
        {
            let y = k + 4;
            let enc_vec = _mm_set_epi64x(i64::from_ne_bytes(cr_r), i64::from_ne_bytes(cb_r));
            let h_vec = _mm_set_epi64x(splat8_i64(left_cr[y]), splat8_i64(left_cb[y]));
            acc_v = _mm_add_epi64(acc_v, _mm_sad_epu8(enc_vec, v_vec));
            acc_h = _mm_add_epi64(acc_h, _mm_sad_epu8(enc_vec, h_vec));
            acc_dc = _mm_add_epi64(acc_dc, _mm_sad_epu8(enc_vec, dc_bot_vec));
        }

        let sad_v = _mm_cvtsi128_si32(_mm_add_epi32(acc_v, _mm_srli_si128::<8>(acc_v)));
        let sad_h = _mm_cvtsi128_si32(_mm_add_epi32(acc_h, _mm_srli_si128::<8>(acc_h)));
        let sad_dc = _mm_cvtsi128_si32(_mm_add_epi32(acc_dc, _mm_srli_si128::<8>(acc_dc)));

        let cost_dc = sad_dc + lambda;
        let cost_h = sad_h + lambda * 3;
        let cost_v = sad_v + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (0u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (2u8, cost_v)
        };

        let (cb_dst, cr_dst) = pred_cb_cr.split_at_mut(64);
        write_chroma_pred_sse2(
            cb_dst.first_chunk_mut::<64>().expect("cb 64"),
            best_mode,
            &top_cb,
            &left_cb,
            &dc_top_cb,
            &dc_bot_cb,
        );
        write_chroma_pred_sse2(
            cr_dst.first_chunk_mut::<64>().expect("cr 64"),
            best_mode,
            &top_cr,
            &left_cr,
            &dc_top_cr,
            &dc_bot_cr,
        );

        (best_mode, best_cost)
    }

    #[target_feature(enable = "avx2")]
    fn intra_chroma_8x8_combined3_satd_avx2(
        pred_cb_cr: &mut [u8; 128],
        rec_cb: &PlaneCursor<'_>,
        enc_cb: &PlaneCursor<'_>,
        rec_cr: &PlaneCursor<'_>,
        enc_cr: &PlaneCursor<'_>,
        lambda: i32,
        _token: Avx2Token,
    ) -> (u8, i32) {
        let top_cb = rec_cb.row_n::<8>(-1, 0);
        let top_cr = rec_cr.row_n::<8>(-1, 0);
        let left_cb = read_col1::<8, _>(rec_cb, 0, -1);
        let left_cr = read_col1::<8, _>(rec_cr, 0, -1);
        let enc_cb_span = enc_cb.span::<8, 8>(0, 0);
        let enc_cr_span = enc_cr.span::<8, 8>(0, 0);
        let ([qb0, qb1], stb) = enc_cb_span.all_2_quads::<8>();
        let ([qr0, qr1], str_) = enc_cr_span.all_2_quads::<8>();

        let (t0_cb, _) = hdm4_u8x4_scaled4([top_cb[0], top_cb[1], top_cb[2], top_cb[3]]);
        let (t1_cb, _) = hdm4_u8x4_scaled4([top_cb[4], top_cb[5], top_cb[6], top_cb[7]]);
        let (l0_cb, hl0_cb) = hdm4_u8x4_scaled4([left_cb[0], left_cb[1], left_cb[2], left_cb[3]]);
        let (l1_cb, hl1_cb) = hdm4_u8x4_scaled4([left_cb[4], left_cb[5], left_cb[6], left_cb[7]]);
        let (dc_cb, dc_top_cb, dc_bot_cb) = chroma_dc_quads_from_sums(t0_cb, t1_cb, l0_cb, l1_cb);

        let (t0_cr, _) = hdm4_u8x4_scaled4([top_cr[0], top_cr[1], top_cr[2], top_cr[3]]);
        let (t1_cr, _) = hdm4_u8x4_scaled4([top_cr[4], top_cr[5], top_cr[6], top_cr[7]]);
        let (l0_cr, hl0_cr) = hdm4_u8x4_scaled4([left_cr[0], left_cr[1], left_cr[2], left_cr[3]]);
        let (l1_cr, hl1_cr) = hdm4_u8x4_scaled4([left_cr[4], left_cr[5], left_cr[6], left_cr[7]]);
        let (dc_cr, dc_top_cr, dc_bot_cr) = chroma_dc_quads_from_sums(t0_cr, t1_cr, l0_cr, l1_cr);

        let top_cb_cr = _mm_set_epi64x(i64::from_ne_bytes(top_cr), i64::from_ne_bytes(top_cb));
        let v_subs = top_v_subs_avx2(top_cb_cr);

        let h0_cb_i64 = pack_i16x4(hl0_cb);
        let h0_cr_i64 = pack_i16x4(hl0_cr);
        let h_top = _mm256_set_epi64x(h0_cr_i64, h0_cr_i64, h0_cb_i64, h0_cb_i64);
        let dc_top = _mm256_set_epi64x(
            pack_i16x4([(dc_cr[1] as i16) << 4, 0, 0, 0]),
            pack_i16x4([(dc_cr[0] as i16) << 4, 0, 0, 0]),
            pack_i16x4([(dc_cb[1] as i16) << 4, 0, 0, 0]),
            pack_i16x4([(dc_cb[0] as i16) << 4, 0, 0, 0]),
        );

        let (cb0, cb1, cb2, cb3) = EncSpan::read_quad::<8>(qb0, stb);
        let (cr0, cr1, cr2, cr3) = EncSpan::read_quad::<8>(qr0, str_);
        let (acc_v0, acc_h0, acc_dc0) = satd_strip_16x4_avx2(
            _mm_set_epi64x(i64::from_ne_bytes(cr0), i64::from_ne_bytes(cb0)),
            _mm_set_epi64x(i64::from_ne_bytes(cr1), i64::from_ne_bytes(cb1)),
            _mm_set_epi64x(i64::from_ne_bytes(cr2), i64::from_ne_bytes(cb2)),
            _mm_set_epi64x(i64::from_ne_bytes(cr3), i64::from_ne_bytes(cb3)),
            v_subs,
            h_top,
            dc_top,
        );

        let h1_cb_i64 = pack_i16x4(hl1_cb);
        let h1_cr_i64 = pack_i16x4(hl1_cr);
        let h_bot = _mm256_set_epi64x(h1_cr_i64, h1_cr_i64, h1_cb_i64, h1_cb_i64);
        let dc_bot = _mm256_set_epi64x(
            pack_i16x4([(dc_cr[3] as i16) << 4, 0, 0, 0]),
            pack_i16x4([(dc_cr[2] as i16) << 4, 0, 0, 0]),
            pack_i16x4([(dc_cb[3] as i16) << 4, 0, 0, 0]),
            pack_i16x4([(dc_cb[2] as i16) << 4, 0, 0, 0]),
        );

        let (cb4, cb5, cb6, cb7) = EncSpan::read_quad::<8>(qb1, stb);
        let (cr4, cr5, cr6, cr7) = EncSpan::read_quad::<8>(qr1, str_);
        let (acc_v1, acc_h1, acc_dc1) = satd_strip_16x4_avx2(
            _mm_set_epi64x(i64::from_ne_bytes(cr4), i64::from_ne_bytes(cb4)),
            _mm_set_epi64x(i64::from_ne_bytes(cr5), i64::from_ne_bytes(cb5)),
            _mm_set_epi64x(i64::from_ne_bytes(cr6), i64::from_ne_bytes(cb6)),
            _mm_set_epi64x(i64::from_ne_bytes(cr7), i64::from_ne_bytes(cb7)),
            v_subs,
            h_bot,
            dc_bot,
        );

        let satd_v = sum_pos_i16_16_avx2(_mm256_add_epi16(acc_v0, acc_v1)) >> 1;
        let satd_h = sum_pos_i16_16_avx2(_mm256_add_epi16(acc_h0, acc_h1)) >> 1;
        let satd_dc = sum_pos_i16_16_avx2(_mm256_add_epi16(acc_dc0, acc_dc1)) >> 1;

        let cost_dc = satd_dc + lambda;
        let cost_h = satd_h + lambda * 3;
        let cost_v = satd_v + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (0u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (2u8, cost_v)
        };

        let (cb_dst, cr_dst) = pred_cb_cr.split_at_mut(64);
        write_chroma_pred_avx2(
            cb_dst.first_chunk_mut::<64>().expect("cb 64"),
            best_mode,
            &top_cb,
            &left_cb,
            &dc_top_cb,
            &dc_bot_cb,
        );
        write_chroma_pred_avx2(
            cr_dst.first_chunk_mut::<64>().expect("cr 64"),
            best_mode,
            &top_cr,
            &left_cr,
            &dc_top_cr,
            &dc_bot_cr,
        );

        (best_mode, best_cost)
    }

    #[target_feature(enable = "sse2")]
    fn intra_chroma_8x8_combined3_satd_sse2(
        pred_cb_cr: &mut [u8; 128],
        rec_cb: &PlaneCursor<'_>,
        enc_cb: &PlaneCursor<'_>,
        rec_cr: &PlaneCursor<'_>,
        enc_cr: &PlaneCursor<'_>,
        lambda: i32,
        _token: Sse2Token,
    ) -> (u8, i32) {
        let top_cb = rec_cb.row_n::<8>(-1, 0);
        let top_cr = rec_cr.row_n::<8>(-1, 0);
        let left_cb = read_col1::<8, _>(rec_cb, 0, -1);
        let left_cr = read_col1::<8, _>(rec_cr, 0, -1);
        let enc_cb_span = enc_cb.span::<8, 8>(0, 0);
        let enc_cr_span = enc_cr.span::<8, 8>(0, 0);
        let ([qb0, qb1], stb) = enc_cb_span.all_2_quads::<8>();
        let ([qr0, qr1], str_) = enc_cr_span.all_2_quads::<8>();

        let (t0_cb, _) = hdm4_u8x4_scaled4([top_cb[0], top_cb[1], top_cb[2], top_cb[3]]);
        let (t1_cb, _) = hdm4_u8x4_scaled4([top_cb[4], top_cb[5], top_cb[6], top_cb[7]]);
        let (l0_cb, hl0_cb) = hdm4_u8x4_scaled4([left_cb[0], left_cb[1], left_cb[2], left_cb[3]]);
        let (l1_cb, hl1_cb) = hdm4_u8x4_scaled4([left_cb[4], left_cb[5], left_cb[6], left_cb[7]]);
        let (dc_cb, dc_top_cb, dc_bot_cb) = chroma_dc_quads_from_sums(t0_cb, t1_cb, l0_cb, l1_cb);

        let (t0_cr, _) = hdm4_u8x4_scaled4([top_cr[0], top_cr[1], top_cr[2], top_cr[3]]);
        let (t1_cr, _) = hdm4_u8x4_scaled4([top_cr[4], top_cr[5], top_cr[6], top_cr[7]]);
        let (l0_cr, hl0_cr) = hdm4_u8x4_scaled4([left_cr[0], left_cr[1], left_cr[2], left_cr[3]]);
        let (l1_cr, hl1_cr) = hdm4_u8x4_scaled4([left_cr[4], left_cr[5], left_cr[6], left_cr[7]]);
        let (dc_cr, dc_top_cr, dc_bot_cr) = chroma_dc_quads_from_sums(t0_cr, t1_cr, l0_cr, l1_cr);

        let v_subs_cb = top_v_subs_sse2(ld8(&top_cb));
        let v_subs_cr = top_v_subs_sse2(ld8(&top_cr));

        let (cb0, cb1, cb2, cb3) = EncSpan::read_quad::<8>(qb0, stb);
        let (cb4, cb5, cb6, cb7) = EncSpan::read_quad::<8>(qb1, stb);
        let (sv_b0, sh_b0, sdc_b0) = satd_strip_8x4_sse2(
            &cb0,
            &cb1,
            &cb2,
            &cb3,
            v_subs_cb,
            _mm_set1_epi64x(pack_i16x4(hl0_cb)),
            _mm_set_epi64x(
                pack_i16x4([(dc_cb[1] as i16) << 4, 0, 0, 0]),
                pack_i16x4([(dc_cb[0] as i16) << 4, 0, 0, 0]),
            ),
        );
        let (sv_b1, sh_b1, sdc_b1) = satd_strip_8x4_sse2(
            &cb4,
            &cb5,
            &cb6,
            &cb7,
            v_subs_cb,
            _mm_set1_epi64x(pack_i16x4(hl1_cb)),
            _mm_set_epi64x(
                pack_i16x4([(dc_cb[3] as i16) << 4, 0, 0, 0]),
                pack_i16x4([(dc_cb[2] as i16) << 4, 0, 0, 0]),
            ),
        );

        let (cr0, cr1, cr2, cr3) = EncSpan::read_quad::<8>(qr0, str_);
        let (cr4, cr5, cr6, cr7) = EncSpan::read_quad::<8>(qr1, str_);
        let (sv_r0, sh_r0, sdc_r0) = satd_strip_8x4_sse2(
            &cr0,
            &cr1,
            &cr2,
            &cr3,
            v_subs_cr,
            _mm_set1_epi64x(pack_i16x4(hl0_cr)),
            _mm_set_epi64x(
                pack_i16x4([(dc_cr[1] as i16) << 4, 0, 0, 0]),
                pack_i16x4([(dc_cr[0] as i16) << 4, 0, 0, 0]),
            ),
        );
        let (sv_r1, sh_r1, sdc_r1) = satd_strip_8x4_sse2(
            &cr4,
            &cr5,
            &cr6,
            &cr7,
            v_subs_cr,
            _mm_set1_epi64x(pack_i16x4(hl1_cr)),
            _mm_set_epi64x(
                pack_i16x4([(dc_cr[3] as i16) << 4, 0, 0, 0]),
                pack_i16x4([(dc_cr[2] as i16) << 4, 0, 0, 0]),
            ),
        );

        let acc_v = _mm_add_epi16(_mm_add_epi16(sv_b0, sv_b1), _mm_add_epi16(sv_r0, sv_r1));
        let acc_h = _mm_add_epi16(_mm_add_epi16(sh_b0, sh_b1), _mm_add_epi16(sh_r0, sh_r1));
        let acc_dc = _mm_add_epi16(
            _mm_add_epi16(sdc_b0, sdc_b1),
            _mm_add_epi16(sdc_r0, sdc_r1),
        );

        let satd_v = sum_pos_i16_8(acc_v) >> 1;
        let satd_h = sum_pos_i16_8(acc_h) >> 1;
        let satd_dc = sum_pos_i16_8(acc_dc) >> 1;

        let cost_dc = satd_dc + lambda;
        let cost_h = satd_h + lambda * 3;
        let cost_v = satd_v + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (0u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (2u8, cost_v)
        };

        let (cb_dst, cr_dst) = pred_cb_cr.split_at_mut(64);
        write_chroma_pred_sse2(
            cb_dst.first_chunk_mut::<64>().expect("cb 64"),
            best_mode,
            &top_cb,
            &left_cb,
            &dc_top_cb,
            &dc_bot_cb,
        );
        write_chroma_pred_sse2(
            cr_dst.first_chunk_mut::<64>().expect("cr 64"),
            best_mode,
            &top_cr,
            &left_cr,
            &dc_top_cr,
            &dc_bot_cr,
        );

        (best_mode, best_cost)
    }
}

/// Shuffle tables for [`intra_4x4_sad9_ssse3`] and [`intra_4x4_satd9_ssse3`].
///
/// `edge = [l3, l3, l2, l1, l0, lt, t0, t1, t2, t3, t4, t5, t6, t7, t7, t7]`.
/// `two[i] = (edge[i] + edge[i + 1] + 1) >> 1` and
/// `three[i] = (edge[i] + 2 * edge[i + 1] + edge[i + 2] + 2) >> 2`.
/// `pshufb` masks select from `edge` (`H`), `three` (`DDL`, `DDR`),
/// `[two[0..8], three[0..8]]` (`HD`, `HU`), `[two[5..13], three[2..10]]` (`VR`),
/// and `[two[6..14], three[6..14]]` (`VL`).
static I4_PRED9_SSSE3_EDGE_IDX: [u8; 16] = [0, 0, 1, 2, 3, 4, 8, 9, 10, 11, 12, 13, 14, 15, 15, 15];
static I4_PRED9_SSSE3_H_IDX: [u8; 16] = [4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1];
static I4_PRED9_SSSE3_DDL_IDX: [u8; 16] = [6, 7, 8, 9, 7, 8, 9, 10, 8, 9, 10, 11, 9, 10, 11, 12];
static I4_PRED9_SSSE3_DDR_IDX: [u8; 16] = [4, 5, 6, 7, 3, 4, 5, 6, 2, 3, 4, 5, 1, 2, 3, 4];
static I4_PRED9_SSSE3_VR_IDX: [u8; 16] = [0, 1, 2, 3, 10, 11, 12, 13, 9, 0, 1, 2, 8, 10, 11, 12];
static I4_PRED9_SSSE3_HD_IDX: [u8; 16] = [4, 12, 13, 14, 3, 11, 4, 12, 2, 10, 3, 11, 1, 9, 2, 10];
static I4_PRED9_SSSE3_VL_IDX: [u8; 16] = [0, 1, 2, 3, 8, 9, 10, 11, 1, 2, 3, 4, 9, 10, 11, 12];
static I4_PRED9_SSSE3_HU_IDX: [u8; 16] = [3, 10, 2, 9, 2, 9, 1, 8, 1, 8, 0, 0, 0, 0, 0, 0];

/// Expands the shared 13-neighbour load, filtered edges, and nine SSSE3 (`pshufb`)
/// 16-byte predictions inline into a `#[target_feature(enable = "ssse3")]` kernel (a `fn`
/// cannot carry `#[inline(always)]` with `#[target_feature]`, and returning 160 bytes by
/// value would otherwise spill through an out-of-line `sret` call).
macro_rules! i4x4_preds9_ssse3 {
    ($preds:expr, $rec:expr, $enc:expr) => {{
        let preds: &mut [[u8; 16]; 9] = $preds;
        let rec: &PlaneCursor<'_> = $rec;
        let enc: &PlaneCursor<'_> = $enc;
        let top9 = rec.row_n::<9>(-1, -1);
        let lt = top9[0];
        // Read `t0..t3` and `t4..t7` as two 4-byte loads matching `WelsEncRecI4x4Y`'s
        // 4-byte stores so LLVM doesn't split `row_n::<9>` across the `lt | t0` or
        // `t3 | t4` block boundaries (STLF stall), and compute `dc` in SIMD via `psadbw`
        // so `t0..t3` never drop back into GPRs.
        let t03 = ld4(&top9[1..5]);
        let t47 = ld4(&top9[5..9]);
        let [l0, l1, l2, l3] = read_col1::<4, _>(rec, 0, -1);
        let enc_span = enc.span::<4, 4>(0, 0);
        let (q, st) = enc_span.all_1_quad::<4>();
        let (e0, e1, e2, e3) = EncSpan::read_quad::<4>(q, st);
        let src = _mm_setr_epi32(
            i32::from_ne_bytes(e0),
            i32::from_ne_bytes(e1),
            i32::from_ne_bytes(e2),
            i32::from_ne_bytes(e3),
        );

        let left_lo = ld8(&[l3, l2, l1, l0, lt, 0, 0, 0]);
        let raw_edge = _mm_unpacklo_epi64(left_lo, _mm_unpacklo_epi32(t03, t47));
        let edge = _mm_shuffle_epi8(raw_edge, ld16(&I4_PRED9_SSSE3_EDGE_IDX));
        let s1 = _mm_srli_si128::<1>(edge);
        let s2 = _mm_srli_si128::<2>(edge);
        let two = _mm_avg_epu8(edge, s1);
        // `floor((a + c) / 2) = pavgb(a, c) - ((a ^ c) & 1)`; then
        // `pavgb(floor((a + c) / 2), b) == (a + 2b + c + 2) >> 2` exactly.
        let ac_lo = _mm_sub_epi8(
            _mm_avg_epu8(edge, s2),
            _mm_and_si128(_mm_xor_si128(edge, s2), _mm_set1_epi8(1)),
        );
        let three = _mm_avg_epu8(ac_lo, s1);

        let zero = _mm_setzero_si128();
        let dc_sum = _mm_sad_epu8(_mm_unpacklo_epi32(t03, left_lo), zero);
        let dc = _mm_shuffle_epi8(
            _mm_srli_epi16::<3>(_mm_add_epi16(dc_sum, _mm_set1_epi16(4))),
            zero,
        );

        let pf_lo = _mm_unpacklo_epi64(two, three);
        let pf_vr = _mm_unpacklo_epi64(_mm_srli_si128::<5>(two), _mm_srli_si128::<2>(three));
        let pf_vl = _mm_unpacklo_epi64(_mm_srli_si128::<6>(two), _mm_srli_si128::<6>(three));

        let p = [
            _mm_shuffle_epi32::<0>(t03),
            _mm_shuffle_epi8(edge, ld16(&I4_PRED9_SSSE3_H_IDX)),
            dc,
            _mm_shuffle_epi8(three, ld16(&I4_PRED9_SSSE3_DDL_IDX)),
            _mm_shuffle_epi8(three, ld16(&I4_PRED9_SSSE3_DDR_IDX)),
            _mm_shuffle_epi8(pf_vr, ld16(&I4_PRED9_SSSE3_VR_IDX)),
            _mm_shuffle_epi8(pf_lo, ld16(&I4_PRED9_SSSE3_HD_IDX)),
            _mm_shuffle_epi8(pf_vl, ld16(&I4_PRED9_SSSE3_VL_IDX)),
            _mm_shuffle_epi8(pf_lo, ld16(&I4_PRED9_SSSE3_HU_IDX)),
        ];
        st16(&mut preds[0], p[0]);
        st16(&mut preds[1], p[1]);
        st16(&mut preds[2], p[2]);
        st16(&mut preds[3], p[3]);
        st16(&mut preds[4], p[4]);
        st16(&mut preds[5], p[5]);
        st16(&mut preds[6], p[6]);
        st16(&mut preds[7], p[7]);
        st16(&mut preds[8], p[8]);
        (p, src)
    }};
}

/// Exact 4x4 2D Hadamard SATD of a packed `pred` block against unpacked `src_lo`/`src_hi`,
/// replacing the final horizontal butterfly stage with `|a + b| + |a - b| = 2 max(|a|, |b|)`.
#[inline]
#[target_feature(enable = "ssse3")]
fn satd4x4_ssse3(pred: __m128i, src_lo: __m128i, src_hi: __m128i, zero: __m128i) -> i32 {
    let d01 = _mm_sub_epi16(_mm_unpacklo_epi8(pred, zero), src_lo);
    let d23 = _mm_sub_epi16(_mm_unpackhi_epi8(pred, zero), src_hi);

    let s = _mm_add_epi16(d01, d23);
    let d = _mm_sub_epi16(d01, d23);
    let x = _mm_unpacklo_epi64(s, d);
    let y = _mm_unpackhi_epi64(s, d);
    let v4 = _mm_add_epi16(x, y);
    let v5 = _mm_sub_epi16(x, y);

    let t1 = _mm_unpacklo_epi16(v4, v5);
    let t2 = _mm_unpackhi_epi16(v4, v5);
    let c01 = _mm_unpacklo_epi32(t1, t2);
    let c23 = _mm_unpackhi_epi32(t1, t2);
    let p = _mm_add_epi16(c01, c23);
    let q = _mm_sub_epi16(c01, c23);

    let ev = _mm_abs_epi16(_mm_unpacklo_epi64(p, q));
    let od = _mm_abs_epi16(_mm_unpackhi_epi64(p, q));
    sum_pos_i16_8(_mm_max_epi16(ev, od))
}

simd_entry! {
    /// Fused 9-mode 4x4 intra SAD using SSSE3 (`pshufb`) and SSE2 (`psadbw`).
    #[target_feature(enable = "ssse3")]
    fn intra_4x4_sad9_ssse3(
        preds: &mut [[u8; 16]; 9],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        _token: Ssse3Token,
    ) -> [i32; 9] {
        let (p, src) = i4x4_preds9_ssse3!(preds, rec, enc);

        // Each `psadbw` yields `[lo (u16), 0, 0, 0, hi (u16), 0, 0, 0]` with `lo, hi <= 2040`.
        // Pack four modes into `[lo0..lo3, hi0..hi3]` and add the two halves to get `[sad0..sad3]`.
        let d0 = _mm_sad_epu8(p[0], src);
        let d1 = _mm_sad_epu8(p[1], src);
        let d2 = _mm_sad_epu8(p[2], src);
        let d3 = _mm_sad_epu8(p[3], src);
        let p01 = _mm_or_si128(d0, _mm_slli_si128::<2>(d1));
        let p23 = _mm_or_si128(d2, _mm_slli_si128::<2>(d3));
        let p03 = _mm_or_si128(p01, _mm_slli_si128::<4>(p23));
        let s03 = _mm_add_epi16(p03, _mm_srli_si128::<8>(p03));

        let d4 = _mm_sad_epu8(p[4], src);
        let d5 = _mm_sad_epu8(p[5], src);
        let d6 = _mm_sad_epu8(p[6], src);
        let d7 = _mm_sad_epu8(p[7], src);
        let p45 = _mm_or_si128(d4, _mm_slli_si128::<2>(d5));
        let p67 = _mm_or_si128(d6, _mm_slli_si128::<2>(d7));
        let p47 = _mm_or_si128(p45, _mm_slli_si128::<4>(p67));
        let s47 = _mm_add_epi16(p47, _mm_srli_si128::<8>(p47));

        let d8 = _mm_sad_epu8(p[8], src);
        let sad8 = _mm_cvtsi128_si32(_mm_add_epi32(d8, _mm_srli_si128::<8>(d8)));

        [
            _mm_extract_epi16(s03, 0),
            _mm_extract_epi16(s03, 1),
            _mm_extract_epi16(s03, 2),
            _mm_extract_epi16(s03, 3),
            _mm_extract_epi16(s47, 0),
            _mm_extract_epi16(s47, 1),
            _mm_extract_epi16(s47, 2),
            _mm_extract_epi16(s47, 3),
            sad8,
        ]
    }

    /// Fused 9-mode 4x4 intra SATD using SSSE3 (`pshufb`, `pabsw`) and SSE2.
    #[target_feature(enable = "ssse3")]
    fn intra_4x4_satd9_ssse3(
        preds: &mut [[u8; 16]; 9],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        _token: Ssse3Token,
    ) -> [i32; 9] {
        let (p, src) = i4x4_preds9_ssse3!(preds, rec, enc);
        let zero = _mm_setzero_si128();
        let src_lo = _mm_unpacklo_epi8(src, zero);
        let src_hi = _mm_unpackhi_epi8(src, zero);
        [
            satd4x4_ssse3(p[0], src_lo, src_hi, zero),
            satd4x4_ssse3(p[1], src_lo, src_hi, zero),
            satd4x4_ssse3(p[2], src_lo, src_hi, zero),
            satd4x4_ssse3(p[3], src_lo, src_hi, zero),
            satd4x4_ssse3(p[4], src_lo, src_hi, zero),
            satd4x4_ssse3(p[5], src_lo, src_hi, zero),
            satd4x4_ssse3(p[6], src_lo, src_hi, zero),
            satd4x4_ssse3(p[7], src_lo, src_hi, zero),
            satd4x4_ssse3(p[8], src_lo, src_hi, zero),
        ]
    }
}

#[cold]
#[inline(never)]
fn i4x4_sad9_scalar_fallback(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [i32; 9] {
    i4x4_sad9_scalar(preds, rec, enc)
}

#[cold]
#[inline(never)]
fn i4x4_satd9_scalar_fallback(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [i32; 9] {
    i4x4_satd9_scalar(preds, rec, enc)
}

/// Computes all nine standard I4x4 luma prediction blocks and their raw 4x4 SADs
/// (without lambda), indexed by mode (`V=0, H=1, DC=2, DDL=3, DDR=4, VR=5, HD=6, VL=7,
/// HU=8`).
///
/// Writes each packed 4x4 prediction into `preds[mode]`. Uses SSSE3 (`pshufb`) when
/// available, falling back to [`i4x4_sad9_scalar`] otherwise. Reads `rec` at `(-1..8,
/// -1)` and `(-1, 0..4)` and `enc` at `(0..4, 0..4)`.
#[inline(always)]
pub fn intra_4x4_sad9(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [i32; 9] {
    if let Some(token) = Ssse3Token::try_fast_enabled() {
        intra_4x4_sad9_ssse3(preds, rec, enc, token)
    } else {
        i4x4_sad9_scalar_fallback(preds, rec, enc)
    }
}

/// Computes all nine standard I4x4 luma prediction blocks and their raw 4x4 Hadamard
/// SATDs (without lambda), indexed by mode (`V=0, H=1, DC=2, DDL=3, DDR=4, VR=5, HD=6,
/// VL=7, HU=8`).
///
/// Writes each packed 4x4 prediction into `preds[mode]`. Uses SSSE3 (`pshufb`, `pabsw`)
/// when available, falling back to [`i4x4_satd9_scalar`] otherwise. Reads `rec` at
/// `(-1..8, -1)` and `(-1, 0..4)` and `enc` at `(0..4, 0..4)`.
#[inline(always)]
pub fn intra_4x4_satd9(
    preds: &mut [[u8; 16]; 9],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
) -> [i32; 9] {
    if let Some(token) = Ssse3Token::try_fast_enabled() {
        intra_4x4_satd9_ssse3(preds, rec, enc, token)
    } else {
        i4x4_satd9_scalar_fallback(preds, rec, enc)
    }
}

/// Combined 3-mode (Vertical, Horizontal, DC) 16x16 Intra Prediction and SATD evaluation.
///
/// Upstream asm: `WelsIntra16x16Combined3Satd_sse41` in `codec/common/x86/satd_sad.asm`.
#[inline(always)]
pub fn intra_16x16_combined3_satd(
    pred: &mut [u8; 256],
    rec: &PlaneCursor<'_>,
    enc: &PlaneCursor<'_>,
    lambda: i32,
) -> (u8, i32) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        intra_16x16_combined3_satd_avx2(pred, rec, enc, lambda, token)
    } else {
        intra_16x16_combined3_satd_sse2(pred, rec, enc, lambda, sse2_token())
    }
}

/// Combined 3-mode (Vertical, Horizontal, DC) 8x8 Chroma Cb+Cr Intra Prediction and SAD evaluation.
#[inline(always)]
pub fn intra_chroma_8x8_combined3_sad(
    pred_cb_cr: &mut [u8; 128],
    rec_cb: &PlaneCursor<'_>,
    enc_cb: &PlaneCursor<'_>,
    rec_cr: &PlaneCursor<'_>,
    enc_cr: &PlaneCursor<'_>,
    lambda: i32,
) -> (u8, i32) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        intra_chroma_8x8_combined3_sad_avx2(
            pred_cb_cr, rec_cb, enc_cb, rec_cr, enc_cr, lambda, token,
        )
    } else {
        intra_chroma_8x8_combined3_sad_sse2(
            pred_cb_cr,
            rec_cb,
            enc_cb,
            rec_cr,
            enc_cr,
            lambda,
            sse2_token(),
        )
    }
}

/// Combined 3-mode (Vertical, Horizontal, DC) 8x8 Chroma Cb+Cr Intra Prediction and SATD evaluation.
///
/// Upstream asm: `WelsIntraChroma8x8Combined3Satd_sse41` in `codec/common/x86/satd_sad.asm`.
#[inline(always)]
pub fn intra_chroma_8x8_combined3_satd(
    pred_cb_cr: &mut [u8; 128],
    rec_cb: &PlaneCursor<'_>,
    enc_cb: &PlaneCursor<'_>,
    rec_cr: &PlaneCursor<'_>,
    enc_cr: &PlaneCursor<'_>,
    lambda: i32,
) -> (u8, i32) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        intra_chroma_8x8_combined3_satd_avx2(
            pred_cb_cr, rec_cb, enc_cb, rec_cr, enc_cr, lambda, token,
        )
    } else {
        intra_chroma_8x8_combined3_satd_sse2(
            pred_cb_cr,
            rec_cb,
            enc_cb,
            rec_cr,
            enc_cr,
            lambda,
            sse2_token(),
        )
    }
}

// ============================================================================
// Unit Tests (Parity against scalar implementations)
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::get_intra_predictor::*;
    use crate::safe::plane::PaddedPlane;
    fn reference_combined3_sad(
        pred: &mut [u8; 256],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        lambda: i32,
    ) -> (u8, i32) {
        let mut pred_v = [0u8; 256];
        let mut pred_h = [0u8; 256];
        let mut pred_dc = [0u8; 256];
        WelsI16x16LumaPredV_c(&mut pred_v, rec);
        WelsI16x16LumaPredH_c(&mut pred_h, rec);
        WelsI16x16LumaPredDc_c(&mut pred_dc, rec);

        let sad_v = crate::common::sad_common::sample_sad::<16, 16, _>(
            &PlaneCursor::new(&pred_v, 0, 16),
            enc,
        );
        let sad_h = crate::common::sad_common::sample_sad::<16, 16, _>(
            &PlaneCursor::new(&pred_h, 0, 16),
            enc,
        );
        let sad_dc = crate::common::sad_common::sample_sad::<16, 16, _>(
            &PlaneCursor::new(&pred_dc, 0, 16),
            enc,
        );

        let cost_v = sad_v + lambda * 1;
        let cost_h = sad_h + lambda * 3;
        let cost_dc = sad_dc + lambda * 3;

        let (best_mode, best_cost) = if cost_dc < cost_h && cost_dc < cost_v {
            (2u8, cost_dc)
        } else if cost_h < cost_v {
            (1u8, cost_h)
        } else {
            (0u8, cost_v)
        };

        match best_mode {
            0 => *pred = pred_v,
            1 => *pred = pred_h,
            _ => *pred = pred_dc,
        }

        (best_mode, best_cost)
    }

    #[test]
    fn test_intra_16x16_combined3_sad_parity() {
        crate::simd::detect_cpu_features();
        for seed in [13u8, 42, 107, 233] {
            let p_rec = test_plane(32, 32, 16, 64);
            let mut p_enc = test_plane(32, 32, 16, 64);
            // Perturb top-left sample with test seed.
            p_enc.set(0, 0, seed);

            let rec = p_rec.cursor(0, 0);
            let enc = p_enc.cursor(0, 0);

            for lambda in [0, 5, 10, 50, 100] {
                let mut pred_simd = [0u8; 256];
                let mut pred_scalar = [0u8; 256];

                let (mode_simd, cost_simd) =
                    intra_16x16_combined3_sad(&mut pred_simd, &rec, &enc, lambda);
                let (mode_scalar, cost_scalar) =
                    reference_combined3_sad(&mut pred_scalar, &rec, &enc, lambda);

                assert_eq!(
                    mode_simd, mode_scalar,
                    "mode mismatch for seed={seed}, lambda={lambda}"
                );
                assert_eq!(
                    cost_simd, cost_scalar,
                    "cost mismatch for seed={seed}, lambda={lambda}"
                );
                assert_eq!(
                    pred_simd, pred_scalar,
                    "pred buffer mismatch for seed={seed}, lambda={lambda}"
                );
            }
        }
    }

    fn test_plane(w: usize, h: usize, pad: usize, stride: usize) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, (((y + 37) * stride as isize + (x + 43)) % 251) as u8);
            }
        }
        p
    }

    fn lcg_u8(seed: &mut u64) -> u8 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u8
    }

    fn random_plane(seed: &mut u64) -> PaddedPlane {
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, lcg_u8(seed));
            }
        }
        p
    }

    fn constant_plane(val: u8) -> PaddedPlane {
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, val);
            }
        }
        p
    }

    /// Extreme `[255, 0, 0, 0]` column pattern; paired with [`max_lane_rec_plane`]
    /// (`[0, 255, 255, 255]`), each strip reaches the `8160` per-lane Hadamard peak
    /// (`32,640` across four strips).
    fn max_lane_enc_plane() -> PaddedPlane {
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, if x.rem_euclid(4) == 0 { 255 } else { 0 });
            }
        }
        p
    }

    /// Complementary `[0, 255, 255, 255]` column pattern whose top row pairs with
    /// [`max_lane_enc_plane`] to hit the `8160` per-strip / `32,640` four-strip `i16`
    /// Hadamard lane maximum.
    fn max_lane_rec_plane() -> PaddedPlane {
        let (w, h, pad, stride) = (32usize, 32usize, 16usize, 64usize);
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, if x.rem_euclid(4) == 0 { 0 } else { 255 });
            }
        }
        p
    }

    fn reference_16x16_combined3_satd(
        pred: &mut [u8; 256],
        rec: &PlaneCursor<'_>,
        enc: &PlaneCursor<'_>,
        lambda: i32,
    ) -> (u8, i32) {
        let mut pred_v = [0u8; 256];
        let mut pred_h = [0u8; 256];
        let mut pred_dc = [0u8; 256];
        WelsI16x16LumaPredV_c(&mut pred_v, rec);
        WelsI16x16LumaPredH_c(&mut pred_h, rec);
        WelsI16x16LumaPredDc_c(&mut pred_dc, rec);

        let cost_v =
            crate::encoder::sample::satd_16x16(&PlaneCursor::new(&pred_v, 0, 16), enc) + lambda;
        let cost_h =
            crate::encoder::sample::satd_16x16(&PlaneCursor::new(&pred_h, 0, 16), enc) + lambda * 3;
        let cost_dc = crate::encoder::sample::satd_16x16(&PlaneCursor::new(&pred_dc, 0, 16), enc)
            + lambda * 3;

        let mut best_mode = 0u8;
        let mut best_cost = cost_v;
        *pred = pred_v;
        if cost_h < best_cost {
            best_mode = 1;
            best_cost = cost_h;
            *pred = pred_h;
        }
        if cost_dc < best_cost {
            best_mode = 2;
            best_cost = cost_dc;
            *pred = pred_dc;
        }
        (best_mode, best_cost)
    }

    fn reference_chroma_combined3(
        pred_cb_cr: &mut [u8; 128],
        rec_cb: &PlaneCursor<'_>,
        enc_cb: &PlaneCursor<'_>,
        rec_cr: &PlaneCursor<'_>,
        enc_cr: &PlaneCursor<'_>,
        lambda: i32,
        use_satd: bool,
    ) -> (u8, i32) {
        let cost8x8 = |p: &mut [u8; 64], e: &PlaneCursor<'_>| -> i32 {
            let c = PlaneCursor::new(p, 0, 8);
            if use_satd {
                crate::encoder::sample::satd_8x8(&c, e)
            } else {
                crate::common::sad_common::sample_sad::<8, 8, _>(&c, e)
            }
        };

        let mut best_mode = 2u8;
        let mut best_cost = i32::MAX;
        for (mode, ue_bits) in [(2u8, 3), (1u8, 3), (0u8, 1)] {
            let mut cb = [0u8; 64];
            let mut cr = [0u8; 64];
            match mode {
                2 => {
                    WelsIChromaPredV_c(&mut cb, rec_cb);
                    WelsIChromaPredV_c(&mut cr, rec_cr);
                }
                1 => {
                    WelsIChromaPredH_c(&mut cb, rec_cb);
                    WelsIChromaPredH_c(&mut cr, rec_cr);
                }
                _ => {
                    WelsIChromaPredDc_c(&mut cb, rec_cb);
                    WelsIChromaPredDc_c(&mut cr, rec_cr);
                }
            }
            let cur = cost8x8(&mut cb, enc_cb) + cost8x8(&mut cr, enc_cr) + lambda * ue_bits;
            if cur < best_cost {
                best_mode = mode;
                best_cost = cur;
                pred_cb_cr[..64].copy_from_slice(&cb);
                pred_cb_cr[64..].copy_from_slice(&cr);
            }
        }
        (best_mode, best_cost)
    }

    #[test]
    fn test_intra_4x4_sad9_and_satd9_parity() {
        crate::simd::detect_cpu_features();
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut pairs = vec![
            (constant_plane(0), constant_plane(0)),
            (constant_plane(128), constant_plane(138)),
            (constant_plane(0), constant_plane(255)),
            (constant_plane(255), max_lane_enc_plane()),
            (test_plane(32, 32, 16, 64), test_plane(32, 32, 16, 64)),
        ];
        for pat in [
            [0u8, 1, 0, 1],
            [0, 1, 1, 2],
            [254, 255, 254, 255],
            [0, 255, 1, 254],
        ] {
            let mut pr = PaddedPlane::new(32, 32, 16, 64);
            let mut pe = PaddedPlane::new(32, 32, 16, 64);
            for y in -16..48isize {
                for x in -16..48isize {
                    pr.set(x, y, pat[((x + y) & 3) as usize]);
                    pe.set(x, y, pat[((x ^ y) & 3) as usize]);
                }
            }
            pairs.push((pr, pe));
        }
        for _ in 0..32 {
            pairs.push((random_plane(&mut seed), random_plane(&mut seed)));
        }

        let preds: [fn(&mut [u8; 16], &PlaneCursor<'_>); 9] = [
            WelsI4x4LumaPredV_c,
            WelsI4x4LumaPredH_c,
            WelsI4x4LumaPredDc_c,
            WelsI4x4LumaPredDDL_c,
            WelsI4x4LumaPredDDR_c,
            WelsI4x4LumaPredVR_c,
            WelsI4x4LumaPredHD_c,
            WelsI4x4LumaPredVL_c,
            WelsI4x4LumaPredHU_c,
        ];
        let ssse3 = Ssse3Token::try_new();

        for (case_idx, (p_rec, p_enc)) in pairs.into_iter().enumerate() {
            for (ax, ay) in [(0isize, 0isize), (4, 0), (8, 12), (12, 12)] {
                let rec = p_rec.cursor(ax, ay);
                let enc = p_enc.cursor(ax, ay);
                let mut want = [0i32; 9];
                let mut want_preds = [[0u8; 16]; 9];
                for (m, pred_fn) in preds.iter().enumerate() {
                    pred_fn(&mut want_preds[m], &rec);
                    want[m] = crate::common::sad_common::sample_sad::<4, 4, _>(
                        &PlaneCursor::new(&want_preds[m], 0, 4),
                        &enc,
                    );
                }
                let mut scalar_preds = [[0u8; 16]; 9];
                assert_eq!(
                    i4x4_sad9_scalar(&mut scalar_preds, &rec, &enc),
                    want,
                    "sad9 scalar case={case_idx} anchor=({ax},{ay})"
                );
                assert_eq!(scalar_preds, want_preds);
                let mut dispatch_preds = [[0u8; 16]; 9];
                assert_eq!(
                    intra_4x4_sad9(&mut dispatch_preds, &rec, &enc),
                    want,
                    "sad9 dispatch case={case_idx} anchor=({ax},{ay})"
                );
                assert_eq!(dispatch_preds, want_preds);
                if let Some(tok) = ssse3 {
                    let mut ssse3_preds = [[0u8; 16]; 9];
                    assert_eq!(
                        intra_4x4_sad9_ssse3(&mut ssse3_preds, &rec, &enc, tok),
                        want,
                        "sad9 ssse3 case={case_idx} anchor=({ax},{ay})"
                    );
                    assert_eq!(ssse3_preds, want_preds);
                }

                let want_satd: [i32; 9] = core::array::from_fn(|m| {
                    crate::encoder::sample::satd_4x4(&PlaneCursor::new(&want_preds[m], 0, 4), &enc)
                });
                let mut scalar_satd_preds = [[0u8; 16]; 9];
                assert_eq!(
                    i4x4_satd9_scalar(&mut scalar_satd_preds, &rec, &enc),
                    want_satd,
                    "satd9 scalar case={case_idx} anchor=({ax},{ay})"
                );
                assert_eq!(scalar_satd_preds, want_preds);
                let mut dispatch_satd_preds = [[0u8; 16]; 9];
                assert_eq!(
                    intra_4x4_satd9(&mut dispatch_satd_preds, &rec, &enc),
                    want_satd,
                    "satd9 dispatch case={case_idx} anchor=({ax},{ay})"
                );
                assert_eq!(dispatch_satd_preds, want_preds);
                if let Some(tok) = ssse3 {
                    let mut ssse3_satd_preds = [[0u8; 16]; 9];
                    assert_eq!(
                        intra_4x4_satd9_ssse3(&mut ssse3_satd_preds, &rec, &enc, tok),
                        want_satd,
                        "satd9 ssse3 case={case_idx} anchor=({ax},{ay})"
                    );
                    assert_eq!(ssse3_satd_preds, want_preds);
                }
            }
        }
    }

    #[test]
    fn test_intra_16x16_combined3_satd_parity() {
        let mut seed = 0xCAFE_BABE_0123_4567u64;
        let mut pairs = vec![
            (constant_plane(128), constant_plane(138)),
            (constant_plane(255), max_lane_enc_plane()),
            (max_lane_rec_plane(), max_lane_enc_plane()),
            (constant_plane(0), constant_plane(255)),
            (constant_plane(255), constant_plane(0)),
            (test_plane(32, 32, 16, 64), test_plane(32, 32, 16, 64)),
        ];
        for _ in 0..16 {
            pairs.push((random_plane(&mut seed), random_plane(&mut seed)));
        }

        for (case_idx, (p_rec, p_enc)) in pairs.into_iter().enumerate() {
            for (ax, ay) in [(0isize, 0isize), (16, 0), (0, 16), (8, 8)] {
                let rec = p_rec.cursor(ax, ay);
                let enc = p_enc.cursor(ax, ay);
                for lambda in [0, 1, 7, 25, 100] {
                    let mut pred_ref = [0u8; 256];
                    let want = reference_16x16_combined3_satd(&mut pred_ref, &rec, &enc, lambda);

                    let mut pred_sse2 = [0u8; 256];
                    let got_sse2 = intra_16x16_combined3_satd_sse2(
                        &mut pred_sse2,
                        &rec,
                        &enc,
                        lambda,
                        sse2_token(),
                    );
                    assert_eq!(got_sse2, want, "16x16 sse2 case={case_idx} lambda={lambda}");
                    assert_eq!(pred_sse2, pred_ref, "16x16 sse2 pred case={case_idx}");

                    if let Some(tok) = Avx2Token::try_new() {
                        let mut pred_avx2 = [0u8; 256];
                        let got_avx2 = intra_16x16_combined3_satd_avx2(
                            &mut pred_avx2,
                            &rec,
                            &enc,
                            lambda,
                            tok,
                        );
                        assert_eq!(got_avx2, want, "16x16 avx2 case={case_idx} lambda={lambda}");
                        assert_eq!(pred_avx2, pred_ref, "16x16 avx2 pred case={case_idx}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_intra_chroma_8x8_combined3_sad_and_satd_parity() {
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut quads = vec![
            (
                constant_plane(128),
                constant_plane(138),
                constant_plane(128),
                constant_plane(138),
            ),
            (
                constant_plane(255),
                max_lane_enc_plane(),
                constant_plane(255),
                max_lane_enc_plane(),
            ),
            (
                max_lane_rec_plane(),
                max_lane_enc_plane(),
                max_lane_rec_plane(),
                max_lane_enc_plane(),
            ),
            (
                constant_plane(0),
                constant_plane(255),
                constant_plane(255),
                constant_plane(0),
            ),
        ];
        for _ in 0..16 {
            quads.push((
                random_plane(&mut seed),
                random_plane(&mut seed),
                random_plane(&mut seed),
                random_plane(&mut seed),
            ));
        }

        for (case_idx, (r_cb, e_cb, r_cr, e_cr)) in quads.into_iter().enumerate() {
            for (ax, ay) in [(0isize, 0isize), (8, 8), (16, 4)] {
                let c_rcb = r_cb.cursor(ax, ay);
                let c_ecb = e_cb.cursor(ax, ay);
                let c_rcr = r_cr.cursor(ax, ay);
                let c_ecr = e_cr.cursor(ax, ay);

                for lambda in [0, 1, 5, 20, 80] {
                    // SAD
                    let mut ref_sad = [0u8; 128];
                    let want_sad = reference_chroma_combined3(
                        &mut ref_sad,
                        &c_rcb,
                        &c_ecb,
                        &c_rcr,
                        &c_ecr,
                        lambda,
                        false,
                    );

                    let mut sse2_sad = [0u8; 128];
                    let got_sse2_sad = intra_chroma_8x8_combined3_sad_sse2(
                        &mut sse2_sad,
                        &c_rcb,
                        &c_ecb,
                        &c_rcr,
                        &c_ecr,
                        lambda,
                        sse2_token(),
                    );
                    assert_eq!(
                        got_sse2_sad, want_sad,
                        "chroma sad sse2 case={case_idx} l={lambda}"
                    );
                    assert_eq!(sse2_sad, ref_sad, "chroma sad sse2 pred case={case_idx}");

                    if let Some(tok) = Avx2Token::try_new() {
                        let mut avx2_sad = [0u8; 128];
                        let got_avx2_sad = intra_chroma_8x8_combined3_sad_avx2(
                            &mut avx2_sad,
                            &c_rcb,
                            &c_ecb,
                            &c_rcr,
                            &c_ecr,
                            lambda,
                            tok,
                        );
                        assert_eq!(
                            got_avx2_sad, want_sad,
                            "chroma sad avx2 case={case_idx} l={lambda}"
                        );
                        assert_eq!(avx2_sad, ref_sad, "chroma sad avx2 pred case={case_idx}");
                    }

                    // SATD
                    let mut ref_satd = [0u8; 128];
                    let want_satd = reference_chroma_combined3(
                        &mut ref_satd,
                        &c_rcb,
                        &c_ecb,
                        &c_rcr,
                        &c_ecr,
                        lambda,
                        true,
                    );

                    let mut sse2_satd = [0u8; 128];
                    let got_sse2_satd = intra_chroma_8x8_combined3_satd_sse2(
                        &mut sse2_satd,
                        &c_rcb,
                        &c_ecb,
                        &c_rcr,
                        &c_ecr,
                        lambda,
                        sse2_token(),
                    );
                    assert_eq!(
                        got_sse2_satd, want_satd,
                        "chroma satd sse2 case={case_idx} l={lambda}"
                    );
                    assert_eq!(sse2_satd, ref_satd, "chroma satd sse2 pred case={case_idx}");

                    if let Some(tok) = Avx2Token::try_new() {
                        let mut avx2_satd = [0u8; 128];
                        let got_avx2_satd = intra_chroma_8x8_combined3_satd_avx2(
                            &mut avx2_satd,
                            &c_rcb,
                            &c_ecb,
                            &c_rcr,
                            &c_ecr,
                            lambda,
                            tok,
                        );
                        assert_eq!(
                            got_avx2_satd, want_satd,
                            "chroma satd avx2 case={case_idx} l={lambda}"
                        );
                        assert_eq!(avx2_satd, ref_satd, "chroma satd avx2 pred case={case_idx}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_i16x16_luma_pred_parity() {
        let p = test_plane(32, 32, 16, 64);
        let rec = p.cursor(0, 0);

        // V
        let mut pred_c = [0u8; 256];
        let mut pred_simd = [0u8; 256];
        WelsI16x16LumaPredV_c(&mut pred_c, &rec);
        enc_i16x16_luma_pred_v(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "16x16 V mismatch");

        // H
        let mut pred_c = [0u8; 256];
        let mut pred_simd = [0u8; 256];
        WelsI16x16LumaPredH_c(&mut pred_c, &rec);
        enc_i16x16_luma_pred_h(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "16x16 H mismatch");

        // DC
        let mut pred_c = [0u8; 256];
        let mut pred_simd = [0u8; 256];
        WelsI16x16LumaPredDc_c(&mut pred_c, &rec);
        enc_i16x16_luma_pred_dc(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "16x16 DC mismatch");

        // Plane
        let mut pred_c = [0u8; 256];
        let mut pred_simd = [0u8; 256];
        WelsI16x16LumaPredPlane_c(&mut pred_c, &rec);
        enc_i16x16_luma_pred_plane(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "16x16 Plane mismatch");
    }

    #[test]
    fn test_chroma_pred_parity() {
        let p = test_plane(32, 32, 16, 64);
        let rec = p.cursor(0, 0);

        // V
        let mut pred_c = [0u8; 64];
        let mut pred_simd = [0u8; 64];
        WelsIChromaPredV_c(&mut pred_c, &rec);
        enc_chroma_pred_v(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "Chroma V mismatch");

        // H
        let mut pred_c = [0u8; 64];
        let mut pred_simd = [0u8; 64];
        WelsIChromaPredH_c(&mut pred_c, &rec);
        enc_chroma_pred_h(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "Chroma H mismatch");

        // DC
        let mut pred_c = [0u8; 64];
        let mut pred_simd = [0u8; 64];
        WelsIChromaPredDc_c(&mut pred_c, &rec);
        enc_chroma_pred_dc(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "Chroma DC mismatch");

        // Plane
        let mut pred_c = [0u8; 64];
        let mut pred_simd = [0u8; 64];
        WelsIChromaPredPlane_c(&mut pred_c, &rec);
        enc_chroma_pred_plane(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "Chroma Plane mismatch");
    }

    #[test]
    fn test_i4x4_luma_pred_parity() {
        let p = test_plane(32, 32, 16, 64);
        let rec = p.cursor(0, 0);

        // V
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredV_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_v(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 V mismatch");

        // H
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredH_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_h(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 H mismatch");

        // DC
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredDc_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_dc(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 DC mismatch");

        // DDL
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredDDL_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_ddl(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 DDL mismatch");

        // DDR
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredDDR_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_ddr(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 DDR mismatch");

        // VR
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredVR_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_vr(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 VR mismatch");

        // HD
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredHD_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_hd(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 HD mismatch");

        // VL
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredVL_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_vl(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 VL mismatch");

        // HU
        let mut pred_c = [0u8; 16];
        let mut pred_simd = [0u8; 16];
        WelsI4x4LumaPredHU_c(&mut pred_c, &rec);
        enc_i4x4_luma_pred_hu(&mut pred_simd, &rec);
        assert_eq!(pred_c, pred_simd, "4x4 HU mismatch");
    }

    // ========================================================================
    // The decoder-side predictors.
    //
    // The `dec_*` kernels are the in-place reconstructors the decoder installs:
    // they write back into the picture through a
    // `PlaneCursorMut` whose neighbours are the samples just read, which is where an
    // off-by-one row or column hides, so these compare the whole allocation of two
    // identically built planes rather than the block.
    //
    // The reference, `decoder::get_intra_predictor`, has no SIMD dispatch of its own —
    // the SSE2 kernels are installed over it in the table, never called from it — so
    // no assertion here routes back into the kernel under test.
    // ========================================================================

    /// Two planes with identical content, both padded, for an in-place kernel pair.
    fn twin_pred_planes() -> (PaddedPlane, PaddedPlane) {
        (test_plane(32, 32, 16, 64), test_plane(32, 32, 16, 64))
    }

    /// Runs `scalar` and `simd` on twin planes anchored at `(8, 8)` and compares every
    /// byte of both allocations.
    fn assert_dec_parity(
        name: &str,
        scalar: fn(&mut PlaneCursorMut<'_>),
        simd: fn(&mut PlaneCursorMut<'_>),
    ) {
        let (mut pa, mut pb) = twin_pred_planes();
        assert_eq!(
            pa.as_slice(),
            pb.as_slice(),
            "{name}: twins started out different"
        );
        scalar(&mut pa.cursor_mut(8, 8));
        simd(&mut pb.cursor_mut(8, 8));
        assert_eq!(
            pa.as_slice(),
            pb.as_slice(),
            "{name}: SSE2 and scalar disagree somewhere in the allocation"
        );
    }

    #[test]
    fn dec_i16x16_luma_pred_parity() {
        use crate::decoder::get_intra_predictor as dec;
        assert_dec_parity("16x16 V", dec::i16x16_luma_pred_v, dec_i16x16_luma_pred_v);
        assert_dec_parity("16x16 H", dec::i16x16_luma_pred_h, dec_i16x16_luma_pred_h);
        assert_dec_parity(
            "16x16 DC",
            dec::i16x16_luma_pred_dc,
            dec_i16x16_luma_pred_dc,
        );
        assert_dec_parity(
            "16x16 DC top",
            dec::i16x16_luma_pred_dc_top,
            dec_i16x16_luma_pred_dc_top,
        );
        assert_dec_parity(
            "16x16 DC left",
            dec::i16x16_luma_pred_dc_left,
            dec_i16x16_luma_pred_dc_left,
        );
        assert_dec_parity(
            "16x16 DC n/a",
            dec::i16x16_luma_pred_dc_na,
            dec_i16x16_luma_pred_dc_na,
        );
        assert_dec_parity(
            "16x16 Plane",
            dec::i16x16_luma_pred_plane,
            dec_i16x16_luma_pred_plane,
        );
    }

    #[test]
    fn dec_chroma_pred_parity() {
        use crate::decoder::get_intra_predictor as dec;
        assert_dec_parity("Chroma V", dec::chroma_pred_v, dec_chroma_pred_v);
        assert_dec_parity("Chroma H", dec::chroma_pred_h, dec_chroma_pred_h);
        assert_dec_parity("Chroma DC", dec::chroma_pred_dc, dec_chroma_pred_dc);
        assert_dec_parity(
            "Chroma DC top",
            dec::chroma_pred_dc_top,
            dec_chroma_pred_dc_top,
        );
        assert_dec_parity(
            "Chroma Plane",
            dec::chroma_pred_plane,
            dec_chroma_pred_plane,
        );
    }

    #[test]
    fn dec_i4x4_luma_pred_parity() {
        use crate::decoder::get_intra_predictor as dec;
        assert_dec_parity("4x4 V", dec::i4x4_luma_pred_v, dec_i4x4_luma_pred_v);
        assert_dec_parity("4x4 H", dec::i4x4_luma_pred_h, dec_i4x4_luma_pred_h);
        assert_dec_parity("4x4 DC", dec::i4x4_luma_pred_dc, dec_i4x4_luma_pred_dc);
        assert_dec_parity("4x4 DDL", dec::i4x4_luma_pred_ddl, dec_i4x4_luma_pred_ddl);
        assert_dec_parity("4x4 DDR", dec::i4x4_luma_pred_ddr, dec_i4x4_luma_pred_ddr);
        assert_dec_parity("4x4 VR", dec::i4x4_luma_pred_vr, dec_i4x4_luma_pred_vr);
        assert_dec_parity("4x4 HD", dec::i4x4_luma_pred_hd, dec_i4x4_luma_pred_hd);
        assert_dec_parity("4x4 VL", dec::i4x4_luma_pred_vl, dec_i4x4_luma_pred_vl);
        assert_dec_parity("4x4 HU", dec::i4x4_luma_pred_hu, dec_i4x4_luma_pred_hu);
    }

    /// Every public kernel must reach at least one `_mm_*` intrinsic — in its own body,
    /// or in a function it calls (one hop, which is how the wrappers here delegate to
    /// the shared fills) — unless it is one of the twenty-six listed below as scalar by
    /// design. Decided by reading this file's own source.
    #[test]
    fn every_kernel_here_reaches_an_intrinsic() {
        /// The predictors that vectorize nothing, on purpose: a V fill is a row
        /// broadcast, an H fill a byte splat, a DC fill a mean and a splat, and the six
        /// 4x4 directional modes compute only 6–10 scalar averages into a 16-byte block.
        const SCALAR_BY_DESIGN: [&str; 26] = [
            "enc_i16x16_luma_pred_v",
            "dec_i16x16_luma_pred_v",
            "enc_i16x16_luma_pred_h",
            "dec_i16x16_luma_pred_h",
            "dec_i16x16_luma_pred_dc_na",
            "enc_chroma_pred_v",
            "dec_chroma_pred_v",
            "enc_chroma_pred_h",
            "dec_chroma_pred_h",
            "enc_chroma_pred_dc",
            "dec_chroma_pred_dc",
            "dec_i4x4_luma_pred_v",
            "dec_i4x4_luma_pred_h",
            "dec_i4x4_luma_pred_dc",
            "enc_i4x4_luma_pred_ddl",
            "dec_i4x4_luma_pred_ddl",
            "enc_i4x4_luma_pred_ddr",
            "dec_i4x4_luma_pred_ddr",
            "enc_i4x4_luma_pred_vr",
            "dec_i4x4_luma_pred_vr",
            "enc_i4x4_luma_pred_hd",
            "dec_i4x4_luma_pred_hd",
            "enc_i4x4_luma_pred_vl",
            "dec_i4x4_luma_pred_vl",
            "enc_i4x4_luma_pred_hu",
            "dec_i4x4_luma_pred_hu",
        ];

        // The test module's own `fn`s are not `pub`, but cut it off anyway so a helper
        // named like a kernel cannot be mistaken for one.
        let src = include_str!("intra_pred.rs");
        let src = src
            .split("#[cfg(test)]")
            .next()
            .expect("source before the tests");

        // Body of the item starting at byte `i`, by brace matching.
        fn body_at(s: &str, i: usize) -> &str {
            let b = s.as_bytes();
            let (mut depth, mut j, mut started) = (0usize, i, false);
            while j < b.len() {
                match b[j] {
                    b'{' => {
                        depth += 1;
                        started = true;
                    }
                    // Only once an opening brace has been seen: a `fn ` match inside a
                    // comment can otherwise reach a closing brace first and underflow.
                    b'}' if started => {
                        depth -= 1;
                        if depth == 0 {
                            return &s[i..=j];
                        }
                    }
                    _ => {}
                }
                j += 1;
            }
            &s[i..]
        }

        let ident = |s: &str| -> String {
            s.chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect()
        };

        // Every `fn` in the file, by name, so a one-hop call can be resolved.
        let mut bodies: Vec<(String, &str)> = Vec::new();
        for (off, _) in src.match_indices("fn ") {
            let name = ident(&src[off + 3..]);
            if !name.is_empty() {
                bodies.push((name, body_at(src, off)));
            }
        }

        // The public surface: what the init tables can install.
        let mut public: Vec<String> = Vec::new();
        for (off, _) in src.match_indices("pub ") {
            let rest = &src[off + 4..];
            let rest = rest.strip_prefix("(crate) ").unwrap_or(rest);
            let rest = rest.strip_prefix("unsafe ").unwrap_or(rest);
            if let Some(rest) = rest.strip_prefix("fn ") {
                let name = ident(rest);
                if !name.is_empty() {
                    public.push(name);
                }
            }
        }
        assert!(
            public.len() >= 30,
            "found only {} public kernels — the scan broke",
            public.len()
        );

        let intrinsics = |b: &str| b.contains("_mm_");
        let mut offenders = Vec::new();
        for name in &public {
            if SCALAR_BY_DESIGN.contains(&name.as_str()) {
                continue;
            }
            let body = bodies
                .iter()
                .find(|(n, _)| n == name)
                .map(|(_, b)| *b)
                .unwrap_or("");
            if intrinsics(body) {
                continue;
            }
            // One hop: any function this body names as a whole identifier that reaches
            // an intrinsic. Substring matching is not enough — `..._dc_na` contains
            // `..._dc`, so a plain `contains` would let an empty kernel borrow a
            // sibling's intrinsics.
            let called: std::collections::HashSet<&str> = body
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .filter(|t| !t.is_empty())
                .collect();
            let reaches = bodies.iter().any(|(callee, cbody)| {
                callee != name && called.contains(callee.as_str()) && intrinsics(cbody)
            });
            if !reaches {
                offenders.push(name.clone());
            }
        }

        assert!(
            offenders.is_empty(),
            "these are installed as x86_64 kernels but reach no `_mm_*` intrinsic — \
             implement them, or add them to `SCALAR_BY_DESIGN` and say why \
             (see the module header): {offenders:?}"
        );

        // A name on the list that no longer exists, or that grew intrinsics, is a
        // stale exemption hiding a kernel nobody checks.
        for name in SCALAR_BY_DESIGN {
            let body = bodies.iter().find(|(n, _)| n == name).map(|(_, b)| *b);
            let body = body.unwrap_or_else(|| panic!("`{name}` is exempt but no longer exists"));
            assert!(
                !intrinsics(body),
                "`{name}` is exempt but now has intrinsics — drop it from the list"
            );
        }
    }
}
