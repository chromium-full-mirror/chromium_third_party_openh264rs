// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! SSE2 / SSSE3 implementations of Motion Compensation (MC) kernels:
//! - Pixel averaging (`pixel_avg`)
//! - Chroma motion compensation (`mc_chroma`)
//! - Horizontal 6-tap Wiener filter (`mc_hor_ver20`)
//! - Vertical 6-tap Wiener filter (`mc_hor_ver02`)
//! - 2D center 6x6-tap Wiener filter (`mc_hor_ver22`)
//! - Luma quarter-pel motion compensation (`mc_luma`)
#![deny(unsafe_code)]

use super::arch::*;
use super::lanes::{ld4, ld8, ld16, st4, st8, st8_i16, st16};
use super::sse2_token;
use crate::common::copy_mb::copy_block;
use crate::common::mc::{
    McLeaves, ScalarLeaves, WelsClip1, avg_shaped, bi_weight_in_place_c, cen_any_c, cen_shaped,
    chroma_any_c, chroma_bilinear_c, chroma_shaped, filter_input_8bit, g_kuiABCD, hor_any_c,
    hor_filter_input_16bit, hor_shaped, luma_any, luma_shaped_frac, mc_copy, note_runtime_shape,
    ver_shaped, weight_in_place_c,
};
use crate::safe::plane::{BlockRows, PlaneCursor, PlaneCursorMut, RefSamples, RowSampleView};
use crate::simd::{
    simd_entry,
    tokens::{Avx2Token, Sse2Token, Ssse3Token},
};

// ============================================================================
// Block shapes and lane moves
// ============================================================================

// ============================================================================
// Pixel Averaging (SSE2)
// ============================================================================

/// Rounded pixel average of two rows: `((a + b + 1) >> 1) as u8`, `pavgb`.
///
/// `W` is a const parameter so the width dispatch below resolves at compile time.
#[target_feature(enable = "sse2")]
#[inline]
fn avg_row<const W: usize>(out: &mut [u8; W], a: &[u8; W], b: &[u8; W]) {
    if W == 16 {
        st16(out, _mm_avg_epu8(ld16(a), ld16(b)));
    } else if W == 8 {
        st8(out, _mm_avg_epu8(ld8(a), ld8(b)));
    } else if W == 4 {
        st4(out, _mm_avg_epu8(ld4(a), ld4(b)));
    } else {
        for j in 0..W {
            out[j] = (((a[j] as u32) + (b[j] as u32) + 1) >> 1) as u8;
        }
    }
}

#[cold]
#[inline(never)]
fn avg_block_narrow_stride<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
) {
    let sa = a.span::<W, H>(0, 0);
    let sb = b.span::<W, H>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        let (ra, rb) = (sa.row::<W>(y, 0), sb.row::<W>(y, 0));
        let out = d.row_mut::<W>(y, 0);
        for j in 0..W {
            out[j] = (((ra[j] as u32) + (rb[j] as u32) + 1) >> 1) as u8;
        }
    }
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn avg_block_sse2<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
        _token: Sse2Token,
    ) {
        let sa = a.span::<W, H>(0, 0);
        let sb = b.span::<W, H>(0, 0);
        let mut d = dst.span_mut::<W, H>(0, 0);
        if let (Some((mut ah, at)), Some((mut bh, bt)), Some((dh, dt))) = (
            sa.split_rows::<W, H>(),
            sb.split_rows::<W, H>(),
            d.split_rows_mut::<W, H>(),
        ) {
            for out in dh {
                let (Some(ra), Some(rb)) = (ah.next(), bh.next()) else {
                    break;
                };
                avg_row::<W>(out, &ra, &rb);
            }
            avg_row::<W>(dt, &at(), &bt());
        } else {
            avg_block_narrow_stride::<A, B, W, H>(dst, a, b);
        }
    }
}

#[inline(always)]
fn avg_block<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
) {
    avg_block_sse2::<A, B, W, H>(dst, a, b, sse2_token());
}

/// Public safe entry point for SSE2 pixel averaging.
#[inline(always)]
pub fn pixel_avg<A: RefSamples, B: RefSamples>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
    width: usize,
    height: usize,
) {
    avg_shaped(Sse2Leaves, dst, a, b, width, height)
}

#[target_feature(enable = "sse2")]
#[inline]
fn avg_in_place_row<const W: usize>(out: &mut [u8; W], src: &[u8; W]) {
    if W == 16 {
        let v = _mm_avg_epu8(ld16(out), ld16(src));
        st16(out, v);
    } else if W == 8 {
        let v = _mm_avg_epu8(ld8(out), ld8(src));
        st8(out, v);
    } else if W == 4 {
        let v = _mm_avg_epu8(ld4(out), ld4(src));
        st4(out, v);
    } else {
        for j in 0..W {
            out[j] = (((out[j] as u32) + (src[j] as u32) + 1) >> 1) as u8;
        }
    }
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn pixel_avg_in_place_sse2<const W: usize, const H: usize, S: RefSamples + Copy>(
        dst: &mut PlaneCursorMut<'_>,
        src: &S,
        _token: Sse2Token,
    ) {
        let s = src.span::<W, H>(0, 0);
        let mut d = dst.span_mut::<W, H>(0, 0);
        for y in 0..H {
            let sr = s.row::<W>(y, 0);
            let out = d.row_mut::<W>(y, 0);
            avg_in_place_row::<W>(out, &sr);
        }
    }
}

/// Public safe entry point for in-place SSE2 pixel averaging:
/// `dst[y][x] = (dst[y][x] + src[y][x] + 1) >> 1`.
#[inline(always)]
pub fn pixel_avg_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
) {
    pixel_avg_in_place_sse2::<W, H, PlaneCursor<'_>>(dst, src, sse2_token());
}

// ============================================================================
// Weighted Prediction & Weighted Bi-Prediction (SSE2 / SSSE3)
// ============================================================================

#[cold]
#[inline(never)]
fn weight_in_place_scalar<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    log2_denom: i32,
    w: i32,
    offset: i32,
) {
    weight_in_place_c::<W, H>(dst, log2_denom, w, offset);
}

#[target_feature(enable = "sse2")]
#[inline]
fn weight_row_sse2<const W: usize>(
    out: &mut [u8; W],
    w_vec: __m128i,
    round_vec: __m128i,
    shift_vec: __m128i,
    off_vec: __m128i,
    zero: __m128i,
) {
    if W == 16 {
        let px = ld16(out);
        let lo = _mm_mullo_epi16(_mm_unpacklo_epi8(px, zero), w_vec);
        let hi = _mm_mullo_epi16(_mm_unpackhi_epi8(px, zero), w_vec);
        let lo = _mm_adds_epi16(_mm_sra_epi16(_mm_add_epi16(lo, round_vec), shift_vec), off_vec);
        let hi = _mm_adds_epi16(_mm_sra_epi16(_mm_add_epi16(hi, round_vec), shift_vec), off_vec);
        st16(out, _mm_packus_epi16(lo, hi));
    } else if W == 8 {
        let px = ld8(out);
        let lo = _mm_mullo_epi16(_mm_unpacklo_epi8(px, zero), w_vec);
        let lo = _mm_adds_epi16(_mm_sra_epi16(_mm_add_epi16(lo, round_vec), shift_vec), off_vec);
        st8(out, _mm_packus_epi16(lo, lo));
    } else if W == 4 {
        let px = ld4(out);
        let lo = _mm_mullo_epi16(_mm_unpacklo_epi8(px, zero), w_vec);
        let lo = _mm_adds_epi16(_mm_sra_epi16(_mm_add_epi16(lo, round_vec), shift_vec), off_vec);
        st4(out, _mm_packus_epi16(lo, lo));
    }
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn weight_in_place_sse2<const W: usize, const H: usize>(
        dst: &mut PlaneCursorMut<'_>,
        log2_denom: i32,
        w: i32,
        offset: i32,
        _token: Sse2Token,
    ) {
        let zero = _mm_setzero_si128();
        let w_vec = _mm_set1_epi16(w as i16);
        let round = if log2_denom >= 1 { 1i16 << (log2_denom - 1) } else { 0 };
        let round_vec = _mm_set1_epi16(round);
        let shift_vec = _mm_cvtsi32_si128(log2_denom);
        let off_vec = _mm_set1_epi16(offset as i16);
        let mut d = dst.span_mut::<W, H>(0, 0);
        if H <= 8 {
            for y in 0..H {
                weight_row_sse2::<W>(d.row_mut::<W>(y, 0), w_vec, round_vec, shift_vec, off_vec, zero);
            }
        } else {
            let mut y = 0;
            while y + 8 <= H {
                let mut wd = d.window_mut::<W>(y, 8);
                for k in 0..8 {
                    weight_row_sse2::<W>(wd.row_mut::<W>(k, 0), w_vec, round_vec, shift_vec, off_vec, zero);
                }
                y += 8;
            }
            while y < H {
                weight_row_sse2::<W>(d.row_mut::<W>(y, 0), w_vec, round_vec, shift_vec, off_vec, zero);
                y += 1;
            }
        }
    }
}

/// Public safe entry point for in-place SSE2 weighted prediction:
/// `dst[y][x] = clip_u8(((dst[y][x] * w + round) >> log2_denom) + offset)`.
#[inline(always)]
pub fn weight_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    log2_denom: i32,
    w: i32,
    offset: i32,
) {
    if log2_denom >= 0 && w == (1 << log2_denom) && offset == 0 {
        return;
    }
    if (W == 16 || W == 8 || W == 4)
        && (0..=7).contains(&log2_denom)
        && (-128..=127).contains(&w)
        && (-32768..=32767).contains(&offset)
    {
        weight_in_place_sse2::<W, H>(dst, log2_denom, w, offset, sse2_token());
    } else {
        weight_in_place_scalar::<W, H>(dst, log2_denom, w, offset);
    }
}

#[cold]
#[inline(never)]
fn bi_weight_in_place_scalar<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    log2_denom: i32,
    w0: i32,
    w1: i32,
    offset: i32,
) {
    bi_weight_in_place_c::<W, H>(dst, src, log2_denom, w0, w1, offset);
}

#[target_feature(enable = "ssse3")]
#[inline]
fn bi_weight_row16_ssse3(
    out: &mut [u8; 16],
    sr: &[u8; 16],
    weights: __m128i,
    round_vec: __m128i,
    shift_vec: __m128i,
    off_vec: __m128i,
) {
    let d16 = ld16(out);
    let s16 = ld16(sr);
    let lo = _mm_maddubs_epi16(_mm_unpacklo_epi8(d16, s16), weights);
    let hi = _mm_maddubs_epi16(_mm_unpackhi_epi8(d16, s16), weights);
    let lo = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(lo, round_vec), shift_vec), off_vec);
    let hi = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(hi, round_vec), shift_vec), off_vec);
    st16(out, _mm_packus_epi16(lo, hi));
}

#[target_feature(enable = "ssse3")]
#[inline]
fn bi_weight_pair8_ssse3(
    d0: __m128i,
    s0: __m128i,
    d1: __m128i,
    s1: __m128i,
    weights: __m128i,
    round_vec: __m128i,
    shift_vec: __m128i,
    off_vec: __m128i,
) -> __m128i {
    let r0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(d0, s0), weights);
    let r1 = _mm_maddubs_epi16(_mm_unpacklo_epi8(d1, s1), weights);
    let r0 = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(r0, round_vec), shift_vec), off_vec);
    let r1 = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(r1, round_vec), shift_vec), off_vec);
    _mm_packus_epi16(r0, r1)
}

simd_entry! {
    #[target_feature(enable = "ssse3")]
    fn bi_weight_in_place_ssse3<const W: usize, const H: usize>(
        dst: &mut PlaneCursorMut<'_>,
        src: &PlaneCursor<'_>,
        log2_denom: i32,
        w0: i32,
        w1: i32,
        offset: i32,
        _token: Ssse3Token,
    ) {
        let weights = _mm_set1_epi16((((w1 as u8) as i16) << 8) | ((w0 as u8) as i16));
        let round_vec = _mm_set1_epi16((1i32 << log2_denom) as i16);
        let shift_vec = _mm_cvtsi32_si128(log2_denom + 1);
        let off_vec = _mm_set1_epi16(offset as i16);

        let s = src.span::<W, H>(0, 0);
        let mut d = dst.span_mut::<W, H>(0, 0);

        if W == 16 {
            if H <= 8 {
                for y in 0..H {
                    let sr = s.row::<16>(y, 0);
                    bi_weight_row16_ssse3(d.row_mut::<16>(y, 0), &sr, weights, round_vec, shift_vec, off_vec);
                }
            } else {
                let mut y = 0;
                while y + 8 <= H {
                    let ws = s.window::<16>(y, 8);
                    let mut wd = d.window_mut::<16>(y, 8);
                    for k in 0..8 {
                        let sr = ws.row::<16>(k, 0);
                        bi_weight_row16_ssse3(wd.row_mut::<16>(k, 0), &sr, weights, round_vec, shift_vec, off_vec);
                    }
                    y += 8;
                }
                while y < H {
                    let sr = s.row::<16>(y, 0);
                    bi_weight_row16_ssse3(d.row_mut::<16>(y, 0), &sr, weights, round_vec, shift_vec, off_vec);
                    y += 1;
                }
            }
        } else if W == 8 {
            if H <= 8 {
                for p in 0..(H / 2) {
                    let y = p * 2;
                    let d0 = ld8(d.row_mut::<8>(y, 0));
                    let d1 = ld8(d.row_mut::<8>(y + 1, 0));
                    let s0 = ld8(&s.row::<8>(y, 0));
                    let s1 = ld8(&s.row::<8>(y + 1, 0));
                    let packed = bi_weight_pair8_ssse3(d0, s0, d1, s1, weights, round_vec, shift_vec, off_vec);
                    st8(d.row_mut::<8>(y, 0), packed);
                    st8(d.row_mut::<8>(y + 1, 0), _mm_srli_si128::<8>(packed));
                }
                if H % 2 != 0 {
                    let y = H - 1;
                    let d0 = ld8(d.row_mut::<8>(y, 0));
                    let s0 = ld8(&s.row::<8>(y, 0));
                    let r0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(d0, s0), weights);
                    let r0 = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(r0, round_vec), shift_vec), off_vec);
                    st8(d.row_mut::<8>(y, 0), _mm_packus_epi16(r0, r0));
                }
            } else {
                let mut y = 0;
                while y + 8 <= H {
                    let ws = s.window::<8>(y, 8);
                    let mut wd = d.window_mut::<8>(y, 8);
                    for p in 0..4 {
                        let k = p * 2;
                        let d0 = ld8(wd.row_mut::<8>(k, 0));
                        let d1 = ld8(wd.row_mut::<8>(k + 1, 0));
                        let s0 = ld8(&ws.row::<8>(k, 0));
                        let s1 = ld8(&ws.row::<8>(k + 1, 0));
                        let packed = bi_weight_pair8_ssse3(d0, s0, d1, s1, weights, round_vec, shift_vec, off_vec);
                        st8(wd.row_mut::<8>(k, 0), packed);
                        st8(wd.row_mut::<8>(k + 1, 0), _mm_srli_si128::<8>(packed));
                    }
                    y += 8;
                }
                while y < H {
                    let d0 = ld8(d.row_mut::<8>(y, 0));
                    let s0 = ld8(&s.row::<8>(y, 0));
                    let r0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(d0, s0), weights);
                    let r0 = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(r0, round_vec), shift_vec), off_vec);
                    st8(d.row_mut::<8>(y, 0), _mm_packus_epi16(r0, r0));
                    y += 1;
                }
            }
        } else if W == 4 {
            for p in 0..(H / 2) {
                let y = p * 2;
                let d0 = ld4(d.row_mut::<4>(y, 0));
                let d1 = ld4(d.row_mut::<4>(y + 1, 0));
                let s0 = ld4(&s.row::<4>(y, 0));
                let s1 = ld4(&s.row::<4>(y + 1, 0));
                let d01 = _mm_unpacklo_epi32(d0, d1);
                let s01 = _mm_unpacklo_epi32(s0, s1);
                let r01 = _mm_maddubs_epi16(_mm_unpacklo_epi8(d01, s01), weights);
                let r01 = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(r01, round_vec), shift_vec), off_vec);
                let packed = _mm_packus_epi16(r01, r01);
                st4(d.row_mut::<4>(y, 0), packed);
                st4(d.row_mut::<4>(y + 1, 0), _mm_srli_si128::<4>(packed));
            }
            if H % 2 != 0 {
                let y = H - 1;
                let d0 = ld4(d.row_mut::<4>(y, 0));
                let s0 = ld4(&s.row::<4>(y, 0));
                let r0 = _mm_maddubs_epi16(_mm_unpacklo_epi8(d0, s0), weights);
                let r0 = _mm_add_epi16(_mm_sra_epi16(_mm_add_epi16(r0, round_vec), shift_vec), off_vec);
                st4(d.row_mut::<4>(y, 0), _mm_packus_epi16(r0, r0));
            }
        }
    }
}

/// Public safe entry point for in-place SSSE3 weighted bi-prediction:
/// `dst[y][x] = clip_u8(((dst[y][x] * w0 + src[y][x] * w1 + (1 << log2_denom)) >> (log2_denom + 1)) + offset)`.
#[inline(never)]
pub fn bi_weight_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    mut log2_denom: i32,
    mut w0: i32,
    mut w1: i32,
    offset: i32,
) {
    if (0..=7).contains(&log2_denom) {
        let one = 1i32 << log2_denom;
        if w0 == one && w1 == one && offset == 0 {
            pixel_avg_in_place::<W, H>(dst, src);
            return;
        }
        // Implicit weighted bi-prediction can produce w0 == 128, w1 == -64 (both even);
        // halving weights and log2_denom keeps the exact rounding and fits in signed i8.
        if (w0 == 128 || w1 == 128) && ((w0 | w1) & 1) == 0 && log2_denom >= 1 {
            w0 >>= 1;
            w1 >>= 1;
            log2_denom -= 1;
        }
        let one = 1i32 << log2_denom;
        let max_sum = (w0.max(0) + w1.max(0)) * 255 + one;
        let min_prod = (w0.min(0) + w1.min(0)) * 255;
        if (W == 16 || W == 8 || W == 4)
            && dst.stride() >= W
            && (-128..=127).contains(&w0)
            && (-128..=127).contains(&w1)
            && max_sum <= 32767
            && min_prod >= -32768
            && (-16384..=16383).contains(&offset)
            && let Some(tok) = Ssse3Token::try_fast_enabled()
        {
            bi_weight_in_place_ssse3::<W, H>(dst, src, log2_denom, w0, w1, offset, tok);
            return;
        }
    }
    bi_weight_in_place_scalar::<W, H>(dst, src, log2_denom, w0, w1, offset);
}

// ============================================================================
// Chroma MC (SSE2 / SSSE3)
// ============================================================================

#[cold]
#[inline(never)]
fn chroma_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const AVG_DST: bool,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    let s = src.span::<SW, SH>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (iA, iB, iC, iD) = (w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32);
    for y in 0..H {
        let (r0, r1) = (s.row::<SW>(y, 0), s.row::<SW>(y + 1, 0));
        let out = d.row_mut::<W>(y, 0);
        for j in 0..W {
            let v = ((iA * (r0[j] as i32)
                + iB * (r0[j + 1] as i32)
                + iC * (r1[j] as i32)
                + iD * (r1[j + 1] as i32)
                + 32)
                >> 6) as u8;
            if AVG_DST {
                out[j] = ((out[j] as u32 + v as u32 + 1) >> 1) as u8;
            } else {
                out[j] = v;
            }
        }
    }
}

simd_entry! {
    /// The bilinear chroma filter over one const-shape block. When `AVG_DST` is true,
    /// the filtered result is rounded-averaged in place with `dst` (`pavgb`), eliminating
    /// scratch-buffer traffic during equal-weight bi-prediction.
    #[target_feature(enable = "ssse3")]
    fn chroma_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const AVG_DST: bool,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
        _token: Ssse3Token,
    ) {
        let s = src.span::<SW, SH>(0, 0);
        let mut d = dst.span_mut::<W, H>(0, 0);
        let (Some((mut sh, st)), Some((mut dh, dt))) =
            (s.split_views::<SW, SH>(), d.split_rows_mut::<W, H>())
        else {
            chroma_narrow::<S, W, SW, H, SH, AVG_DST>(src, dst, w);
            return;
        };
        if W == 8 {
            let coeff_ab = _mm_set1_epi16(((w[1] as i16) << 8) | (w[0] as i16));
            let coeff_cd = _mm_set1_epi16(((w[3] as i16) << 8) | (w[2] as i16));
            let round_32 = _mm_set1_epi16(32);

            let interleave8 = |row: <S::Span<'_> as BlockRows>::View<'_, SW>| -> __m128i {
                let r0 = ld8(&row.sub::<8>(0));
                let r1 = ld8(&row.sub::<8>(1));
                _mm_unpacklo_epi8(r0, r1)
            };

            let mut curr = interleave8(sh.next().expect("chroma row 0"));
            for out in dh {
                let next = interleave8(sh.next().expect("chroma head row"));
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(curr, coeff_ab),
                    _mm_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
                let mut packed = _mm_packus_epi16(shifted, shifted);
                if AVG_DST {
                    packed = _mm_avg_epu8(packed, ld8(out));
                }
                st8(out, packed);
                curr = next;
            }
            let next = interleave8(st);
            let sum = _mm_add_epi16(
                _mm_maddubs_epi16(curr, coeff_ab),
                _mm_maddubs_epi16(next, coeff_cd),
            );
            let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
            let mut packed = _mm_packus_epi16(shifted, shifted);
            if AVG_DST {
                packed = _mm_avg_epu8(packed, ld8(dt));
            }
            st8(dt, packed);
        } else if W == 4 {
            let coeff_ab = _mm_set1_epi16(((w[1] as i16) << 8) | (w[0] as i16));
            let coeff_cd = _mm_set1_epi16(((w[3] as i16) << 8) | (w[2] as i16));
            let round_32 = _mm_set1_epi16(32);

            let interleave4 = |row: <S::Span<'_> as BlockRows>::View<'_, SW>| -> __m128i {
                let r0 = ld4(&row.sub::<4>(0));
                let r1 = ld4(&row.sub::<4>(1));
                _mm_unpacklo_epi8(r0, r1)
            };

            let mut curr = interleave4(sh.next().expect("chroma row 0"));
            if H % 2 == 0 {
                // Pack two 4-sample rows into one 16-byte register pair -> half the SIMD ops.
                for _ in 0..(H / 2 - 1) {
                    let mid = interleave4(sh.next().expect("chroma mid row"));
                    let next = interleave4(sh.next().expect("chroma next row"));
                    let out0 = dh.next().expect("chroma dst row 0");
                    let out1 = dh.next().expect("chroma dst row 1");
                    let sum = _mm_add_epi16(
                        _mm_maddubs_epi16(_mm_unpacklo_epi64(curr, mid), coeff_ab),
                        _mm_maddubs_epi16(_mm_unpacklo_epi64(mid, next), coeff_cd),
                    );
                    let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
                    let mut packed = _mm_packus_epi16(shifted, shifted);
                    if AVG_DST {
                        packed = _mm_avg_epu8(packed, _mm_unpacklo_epi32(ld4(out0), ld4(out1)));
                    }
                    st4(out0, packed);
                    st4(out1, _mm_srli_si128::<4>(packed));
                    curr = next;
                }
                let mid = interleave4(sh.next().expect("chroma last mid row"));
                let next = interleave4(st);
                let out0 = dh.next().expect("chroma last dst row 0");
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(_mm_unpacklo_epi64(curr, mid), coeff_ab),
                    _mm_maddubs_epi16(_mm_unpacklo_epi64(mid, next), coeff_cd),
                );
                let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
                let mut packed = _mm_packus_epi16(shifted, shifted);
                if AVG_DST {
                    packed = _mm_avg_epu8(packed, _mm_unpacklo_epi32(ld4(out0), ld4(dt)));
                }
                st4(out0, packed);
                st4(dt, _mm_srli_si128::<4>(packed));
            } else {
                for out in dh {
                    let next = interleave4(sh.next().expect("chroma head row"));
                    let sum = _mm_add_epi16(
                        _mm_maddubs_epi16(curr, coeff_ab),
                        _mm_maddubs_epi16(next, coeff_cd),
                    );
                    let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
                    let mut packed = _mm_packus_epi16(shifted, shifted);
                    if AVG_DST {
                        packed = _mm_avg_epu8(packed, ld4(out));
                    }
                    st4(out, packed);
                    curr = next;
                }
                let next = interleave4(st);
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(curr, coeff_ab),
                    _mm_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
                let mut packed = _mm_packus_epi16(shifted, shifted);
                if AVG_DST {
                    packed = _mm_avg_epu8(packed, ld4(dt));
                }
                st4(dt, packed);
            }
        } else if W == 2 {
            let coeff_ab = _mm_set1_epi16(((w[1] as i16) << 8) | (w[0] as i16));
            let coeff_cd = _mm_set1_epi16(((w[3] as i16) << 8) | (w[2] as i16));
            let round_32 = _mm_set1_epi16(32);

            let interleave2 = |row: <S::Span<'_> as BlockRows>::View<'_, SW>| -> __m128i {
                let r0 = _mm_cvtsi32_si128(u16::from_ne_bytes(row.sub::<2>(0)) as i32);
                let r1 = _mm_cvtsi32_si128(u16::from_ne_bytes(row.sub::<2>(1)) as i32);
                _mm_unpacklo_epi8(r0, r1)
            };

            let mut curr = interleave2(sh.next().expect("chroma row 0"));
            for out in dh {
                let next = interleave2(sh.next().expect("chroma head row"));
                let sum = _mm_add_epi16(
                    _mm_maddubs_epi16(curr, coeff_ab),
                    _mm_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
                let mut packed = _mm_packus_epi16(shifted, shifted);
                let slot = out.first_chunk_mut::<2>().expect("2 bytes");
                if AVG_DST {
                    let old = _mm_cvtsi32_si128(u16::from_ne_bytes(*slot) as i32);
                    packed = _mm_avg_epu8(packed, old);
                }
                *slot = (_mm_cvtsi128_si32(packed) as u16).to_ne_bytes();
                curr = next;
            }
            let next = interleave2(st);
            let sum = _mm_add_epi16(
                _mm_maddubs_epi16(curr, coeff_ab),
                _mm_maddubs_epi16(next, coeff_cd),
            );
            let shifted = _mm_srli_epi16(_mm_add_epi16(sum, round_32), 6);
            let mut packed = _mm_packus_epi16(shifted, shifted);
            let slot = dt.first_chunk_mut::<2>().expect("2 bytes");
            if AVG_DST {
                let old = _mm_cvtsi32_si128(u16::from_ne_bytes(*slot) as i32);
                packed = _mm_avg_epu8(packed, old);
            }
            *slot = (_mm_cvtsi128_si32(packed) as u16).to_ne_bytes();
        } else {
            let (iA, iB, iC, iD) = (w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32);
            let mut r0 = sh.next().expect("chroma row 0");
            for out in dh {
                let r1 = sh.next().expect("chroma head row");
                for (j, o) in out.iter_mut().enumerate() {
                    let v = ((iA * (r0.sample(j) as i32)
                        + iB * (r0.sample(j + 1) as i32)
                        + iC * (r1.sample(j) as i32)
                        + iD * (r1.sample(j + 1) as i32)
                        + 32)
                        >> 6) as u8;
                    if AVG_DST {
                        *o = ((*o as u32 + v as u32 + 1) >> 1) as u8;
                    } else {
                        *o = v;
                    }
                }
                r0 = r1;
            }
            let r1 = st;
            for (j, o) in dt.iter_mut().enumerate() {
                let v = ((iA * (r0.sample(j) as i32)
                    + iB * (r0.sample(j + 1) as i32)
                    + iC * (r1.sample(j) as i32)
                    + iD * (r1.sample(j + 1) as i32)
                    + 32)
                    >> 6) as u8;
                if AVG_DST {
                    *o = ((*o as u32 + v as u32 + 1) >> 1) as u8;
                } else {
                    *o = v;
                }
            }
        }
    }
}

simd_entry! {
    /// Paired Cb+Cr bilinear chroma filter using AVX2 256-bit lanes:
    /// low 128-bit lane processes Cb (`U`), high 128-bit lane processes Cr (`V`)
    /// in lockstep over the shared `g_kuiABCD[dy][dx]` weights, using `split_views` /
    /// `split_rows_mut` to reduce per-row bounds checks and register spills in non-unrolled loops.
    #[target_feature(enable = "avx2")]
    fn chroma_uv_avx2<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const AVG_DST: bool,
    >(
        src_u: &S,
        dst_u: &mut PlaneCursorMut<'_>,
        src_v: &S,
        dst_v: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
        _token: Avx2Token,
    ) {
        const {
            assert!(
                (W == 8 || W == 4) && SW == W + 1 && SH == H + 1 && H >= 2 && H % 2 == 0,
                "chroma_uv_avx2 supports W in {{8, 4}} with even H >= 2"
            );
        };
        let su = src_u.span::<SW, SH>(0, 0);
        let sv = src_v.span::<SW, SH>(0, 0);
        let mut du = dst_u.span_mut::<W, H>(0, 0);
        let mut dv = dst_v.span_mut::<W, H>(0, 0);
        let (
            Some((mut su_h, su_t)),
            Some((mut sv_h, sv_t)),
            Some((mut du_h, du_t)),
            Some((mut dv_h, dv_t)),
        ) = (
            su.split_views::<SW, SH>(),
            sv.split_views::<SW, SH>(),
            du.split_rows_mut::<W, H>(),
            dv.split_rows_mut::<W, H>(),
        )
        else {
            chroma_narrow::<S, W, SW, H, SH, AVG_DST>(src_u, dst_u, w);
            chroma_narrow::<S, W, SW, H, SH, AVG_DST>(src_v, dst_v, w);
            return;
        };

        let coeff_ab = _mm256_set1_epi16(((w[1] as i16) << 8) | (w[0] as i16));
        let coeff_cd = _mm256_set1_epi16(((w[3] as i16) << 8) | (w[2] as i16));
        let round_32 = _mm256_set1_epi16(32);

        if W == 8 {
            let interleave_uv8 = |ru: <S::Span<'_> as BlockRows>::View<'_, SW>,
                                  rv: <S::Span<'_> as BlockRows>::View<'_, SW>|
             -> __m256i {
                let u = _mm_unpacklo_epi8(ld8(&ru.sub::<8>(0)), ld8(&ru.sub::<8>(1)));
                let v = _mm_unpacklo_epi8(ld8(&rv.sub::<8>(0)), ld8(&rv.sub::<8>(1)));
                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(u), v)
            };

            let mut curr = interleave_uv8(
                su_h.next().expect("chroma u row 0"),
                sv_h.next().expect("chroma v row 0"),
            );
            for out_u in du_h {
                let out_v = dv_h.next().expect("chroma v dst row");
                let next = interleave_uv8(
                    su_h.next().expect("chroma u head row"),
                    sv_h.next().expect("chroma v head row"),
                );
                let sum = _mm256_add_epi16(
                    _mm256_maddubs_epi16(curr, coeff_ab),
                    _mm256_maddubs_epi16(next, coeff_cd),
                );
                let shifted = _mm256_srli_epi16(_mm256_add_epi16(sum, round_32), 6);
                let packed = _mm256_packus_epi16(shifted, shifted);
                let mut lo = _mm256_castsi256_si128(packed);
                let mut hi = _mm256_extracti128_si256::<1>(packed);
                if AVG_DST {
                    lo = _mm_avg_epu8(lo, ld8(out_u));
                    hi = _mm_avg_epu8(hi, ld8(out_v));
                }
                st8(out_u, lo);
                st8(out_v, hi);
                curr = next;
            }
            let next = interleave_uv8(su_t, sv_t);
            let sum = _mm256_add_epi16(
                _mm256_maddubs_epi16(curr, coeff_ab),
                _mm256_maddubs_epi16(next, coeff_cd),
            );
            let shifted = _mm256_srli_epi16(_mm256_add_epi16(sum, round_32), 6);
            let packed = _mm256_packus_epi16(shifted, shifted);
            let mut lo = _mm256_castsi256_si128(packed);
            let mut hi = _mm256_extracti128_si256::<1>(packed);
            if AVG_DST {
                lo = _mm_avg_epu8(lo, ld8(du_t));
                hi = _mm_avg_epu8(hi, ld8(dv_t));
            }
            st8(du_t, lo);
            st8(dv_t, hi);
        } else {
            // W == 4, even H: 2 rows of U in lo128 + 2 rows of V in hi128 per step.
            let interleave4 = |row: <S::Span<'_> as BlockRows>::View<'_, SW>| -> __m128i {
                _mm_unpacklo_epi8(ld4(&row.sub::<4>(0)), ld4(&row.sub::<4>(1)))
            };

            let mut curr_u = interleave4(su_h.next().expect("chroma u row 0"));
            let mut curr_v = interleave4(sv_h.next().expect("chroma v row 0"));
            for _ in 0..(H / 2 - 1) {
                let mid_u = interleave4(su_h.next().expect("chroma u mid row"));
                let next_u = interleave4(su_h.next().expect("chroma u next row"));
                let mid_v = interleave4(sv_h.next().expect("chroma v mid row"));
                let next_v = interleave4(sv_h.next().expect("chroma v next row"));
                let out_u0 = du_h.next().expect("chroma u dst 0");
                let out_u1 = du_h.next().expect("chroma u dst 1");
                let out_v0 = dv_h.next().expect("chroma v dst 0");
                let out_v1 = dv_h.next().expect("chroma v dst 1");

                let uv_ab = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_unpacklo_epi64(curr_u, mid_u)),
                    _mm_unpacklo_epi64(curr_v, mid_v),
                );
                let uv_cd = _mm256_inserti128_si256::<1>(
                    _mm256_castsi128_si256(_mm_unpacklo_epi64(mid_u, next_u)),
                    _mm_unpacklo_epi64(mid_v, next_v),
                );
                let sum = _mm256_add_epi16(
                    _mm256_maddubs_epi16(uv_ab, coeff_ab),
                    _mm256_maddubs_epi16(uv_cd, coeff_cd),
                );
                let shifted = _mm256_srli_epi16(_mm256_add_epi16(sum, round_32), 6);
                let packed = _mm256_packus_epi16(shifted, shifted);
                let mut lo = _mm256_castsi256_si128(packed);
                let mut hi = _mm256_extracti128_si256::<1>(packed);
                if AVG_DST {
                    lo = _mm_avg_epu8(lo, _mm_unpacklo_epi32(ld4(out_u0), ld4(out_u1)));
                    hi = _mm_avg_epu8(hi, _mm_unpacklo_epi32(ld4(out_v0), ld4(out_v1)));
                }
                st4(out_u0, lo);
                st4(out_u1, _mm_srli_si128::<4>(lo));
                st4(out_v0, hi);
                st4(out_v1, _mm_srli_si128::<4>(hi));
                curr_u = next_u;
                curr_v = next_v;
            }
            let mid_u = interleave4(su_h.next().expect("chroma u last mid row"));
            let next_u = interleave4(su_t);
            let mid_v = interleave4(sv_h.next().expect("chroma v last mid row"));
            let next_v = interleave4(sv_t);
            let out_u0 = du_h.next().expect("chroma u last dst 0");
            let out_v0 = dv_h.next().expect("chroma v last dst 0");

            let uv_ab = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_unpacklo_epi64(curr_u, mid_u)),
                _mm_unpacklo_epi64(curr_v, mid_v),
            );
            let uv_cd = _mm256_inserti128_si256::<1>(
                _mm256_castsi128_si256(_mm_unpacklo_epi64(mid_u, next_u)),
                _mm_unpacklo_epi64(mid_v, next_v),
            );
            let sum = _mm256_add_epi16(
                _mm256_maddubs_epi16(uv_ab, coeff_ab),
                _mm256_maddubs_epi16(uv_cd, coeff_cd),
            );
            let shifted = _mm256_srli_epi16(_mm256_add_epi16(sum, round_32), 6);
            let packed = _mm256_packus_epi16(shifted, shifted);
            let mut lo = _mm256_castsi256_si128(packed);
            let mut hi = _mm256_extracti128_si256::<1>(packed);
            if AVG_DST {
                lo = _mm_avg_epu8(lo, _mm_unpacklo_epi32(ld4(out_u0), ld4(du_t)));
                hi = _mm_avg_epu8(hi, _mm_unpacklo_epi32(ld4(out_v0), ld4(dv_t)));
            }
            st4(out_u0, lo);
            st4(du_t, _mm_srli_si128::<4>(lo));
            st4(out_v0, hi);
            st4(dv_t, _mm_srli_si128::<4>(hi));
        }
    }
}

#[cold]
#[inline(never)]
fn chroma_uv_scalar<const W: usize, const H: usize, const AVG_DST: bool, S: RefSamples + Copy>(
    src_u: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    src_v: &S,
    dst_v: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    chroma_bilinear_c::<AVG_DST, S>(src_u, dst_u, w, W, H);
    chroma_bilinear_c::<AVG_DST, S>(src_v, dst_v, w, W, H);
}

#[inline(always)]
fn mc_chroma_uv_impl<const W: usize, const H: usize, const AVG_DST: bool, S: RefSamples + Copy>(
    src_u: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    src_v: &S,
    dst_v: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    let dx = (mv_x & 0x07) as usize;
    let dy = (mv_y & 0x07) as usize;
    if (dx | dy) == 0 {
        if AVG_DST {
            let tok = sse2_token();
            pixel_avg_in_place_sse2::<W, H, S>(dst_u, src_u, tok);
            pixel_avg_in_place_sse2::<W, H, S>(dst_v, src_v, tok);
        } else {
            copy_block::<W, H, S>(src_u, dst_u);
            copy_block::<W, H, S>(src_v, dst_v);
        }
        return;
    }
    let w = &g_kuiABCD[dy][dx];
    if (W == 8 || W == 4)
        && let Some(tok) = Avx2Token::try_fast_enabled()
    {
        match (W, H) {
            (8, 8) => {
                chroma_uv_avx2::<S, 8, 9, 8, 9, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok);
                return;
            }
            (8, 4) => {
                chroma_uv_avx2::<S, 8, 9, 4, 5, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok);
                return;
            }
            (4, 8) => {
                chroma_uv_avx2::<S, 4, 5, 8, 9, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok);
                return;
            }
            (4, 4) => {
                chroma_uv_avx2::<S, 4, 5, 4, 5, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok);
                return;
            }
            (4, 2) => {
                chroma_uv_avx2::<S, 4, 5, 2, 3, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok);
                return;
            }
            _ => {}
        }
    }
    if let Some(tok) = Ssse3Token::try_fast_enabled() {
        match (W, H) {
            (8, 8) => {
                chroma_block::<S, 8, 9, 8, 9, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 8, 9, 8, 9, AVG_DST>(src_v, dst_v, w, tok);
            }
            (8, 4) => {
                chroma_block::<S, 8, 9, 4, 5, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 8, 9, 4, 5, AVG_DST>(src_v, dst_v, w, tok);
            }
            (4, 8) => {
                chroma_block::<S, 4, 5, 8, 9, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 4, 5, 8, 9, AVG_DST>(src_v, dst_v, w, tok);
            }
            (4, 4) => {
                chroma_block::<S, 4, 5, 4, 5, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 4, 5, 4, 5, AVG_DST>(src_v, dst_v, w, tok);
            }
            (4, 2) => {
                chroma_block::<S, 4, 5, 2, 3, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 4, 5, 2, 3, AVG_DST>(src_v, dst_v, w, tok);
            }
            (2, 4) => {
                chroma_block::<S, 2, 3, 4, 5, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 2, 3, 4, 5, AVG_DST>(src_v, dst_v, w, tok);
            }
            (2, 2) => {
                chroma_block::<S, 2, 3, 2, 3, AVG_DST>(src_u, dst_u, w, tok);
                chroma_block::<S, 2, 3, 2, 3, AVG_DST>(src_v, dst_v, w, tok);
            }
            _ => {
                note_runtime_shape();
                chroma_uv_scalar::<W, H, AVG_DST, S>(src_u, dst_u, src_v, dst_v, w);
            }
        }
    } else {
        chroma_uv_scalar::<W, H, AVG_DST, S>(src_u, dst_u, src_v, dst_v, w);
    }
}

/// Public safe entry point for paired Cb+Cr chroma MC.
#[inline(always)]
pub fn mc_chroma_uv<const W: usize, const H: usize, S: RefSamples + Copy>(
    src_u: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    src_v: &S,
    dst_v: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    mc_chroma_uv_impl::<W, H, false, S>(src_u, dst_u, src_v, dst_v, mv_x, mv_y);
}

/// Public safe entry point for paired Cb+Cr chroma MC fused with in-place rounded average.
#[inline(always)]
pub fn mc_chroma_uv_avg<const W: usize, const H: usize, S: RefSamples + Copy>(
    src_u: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    src_v: &S,
    dst_v: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    mc_chroma_uv_impl::<W, H, true, S>(src_u, dst_u, src_v, dst_v, mv_x, mv_y);
}

/// Public safe entry point for SSE2 chroma MC.
#[inline(always)]
pub fn mc_chroma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if (mv_x & 0x07) == 0 && (mv_y & 0x07) == 0 {
        match (width, height) {
            (8, 8) => copy_block::<8, 8, S>(src, dst),
            (8, 4) => copy_block::<8, 4, S>(src, dst),
            (4, 8) => copy_block::<4, 8, S>(src, dst),
            (4, 4) => copy_block::<4, 4, S>(src, dst),
            (4, 2) => copy_block::<4, 2, S>(src, dst),
            (2, 4) => copy_block::<2, 4, S>(src, dst),
            (2, 2) => copy_block::<2, 2, S>(src, dst),
            _ => mc_copy(src, dst, width, height),
        }
        return;
    }
    mc_chroma_frac(src, dst, mv_x, mv_y, width, height)
}

/// The fractional half of [`mc_chroma`], out of line so the entry point stays small
/// enough to inline. The whole-sample vector is the common chroma case and a block copy;
/// with the bilinear dispatch in the same body, `mc_copy` lost its constant width and
/// height at that call site.
#[inline(always)]
fn mc_chroma_frac<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if width == 0 {
        return;
    }
    let w = &g_kuiABCD[(mv_y & 0x07) as usize][(mv_x & 0x07) as usize];
    if let Some(tok) = Ssse3Token::try_fast_enabled() {
        chroma_shaped(Ssse3Leaves(tok), src, dst, w, width, height)
    } else {
        chroma_any_c(src, dst, w, width, height)
    }
}

// ============================================================================
// 6-Tap Filter Helpers (SSE2)
// ============================================================================

/// Computes the unclipped 16-bit intermediate for 2D filter:
/// `val = (p0 + p5) - 5 * (p1 + p4) + 20 * (p2 + p3)`
#[target_feature(enable = "sse2")]
#[inline]
fn filter_6tap_intermediate_8_samples(
    p0: __m128i,
    p1: __m128i,
    p2: __m128i,
    p3: __m128i,
    p4: __m128i,
    p5: __m128i,
) -> __m128i {
    let p14 = _mm_add_epi16(p1, p4);
    let p23 = _mm_add_epi16(p2, p3);
    let x = _mm_sub_epi16(_mm_slli_epi16(p23, 2), p14);
    let p05 = _mm_add_epi16(p0, p5);
    _mm_add_epi16(p05, _mm_add_epi16(x, _mm_slli_epi16(x, 2)))
}

// ============================================================================
// Horizontal 6-Tap Filter: McHorVer20 (SSSE3)
// ============================================================================

/// Vectorized 6-tap Wiener filter on 8 samples using SSSE3 pmaddubsw and pshufb.
#[target_feature(enable = "ssse3")]
#[inline]
fn filter_6tap_8px(raw: __m128i) -> __m128i {
    let mask_01 = _mm_setr_epi8(0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8);
    let mask_23 = _mm_setr_epi8(2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10);
    let mask_45 = _mm_setr_epi8(4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12);

    let coeff_01 = _mm_setr_epi8(1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5);
    let coeff_23 = _mm_set1_epi8(20);
    let coeff_45 = _mm_setr_epi8(-5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1, -5, 1);

    let p01 = _mm_shuffle_epi8(raw, mask_01);
    let p23 = _mm_shuffle_epi8(raw, mask_23);
    let p45 = _mm_shuffle_epi8(raw, mask_45);

    let m01 = _mm_maddubs_epi16(p01, coeff_01);
    let m23 = _mm_maddubs_epi16(p23, coeff_23);
    let m45 = _mm_maddubs_epi16(p45, coeff_45);

    _mm_add_epi16(_mm_add_epi16(m01, m45), m23)
}

macro_rules! hor_row_view {
    ($out:expr, $sr:expr, $W:expr, $SW:expr, $AVG:expr) => {{
        let out: &mut [u8; $W] = $out;
        let sr = $sr;
        if $W >= 16 {
            let r0 = ld16(&sr.sub::<16>(0));
            let rt = ld8(&sr.sub::<8>($SW - 8));
            let r1 = if $SW == 22 {
                _mm_srli_si128::<2>(rt)
            } else {
                _mm_srli_si128::<3>(rt)
            };
            let r_hi = _mm_alignr_epi8(r1, r0, 8);
            let sum_lo = filter_6tap_8px(r0);
            let sum_hi = filter_6tap_8px(r_hi);
            let shifted_lo = _mm_srai_epi16(_mm_add_epi16(sum_lo, _mm_set1_epi16(16)), 5);
            let shifted_hi = _mm_srai_epi16(_mm_add_epi16(sum_hi, _mm_set1_epi16(16)), 5);
            let mut res16 = _mm_packus_epi16(shifted_lo, shifted_hi);
            if $AVG != 0 {
                let tap16 = ld16(&sr.sub::<16>($AVG));
                res16 = _mm_avg_epu8(res16, tap16);
            }
            st16(out, res16);
            if $W > 16 {
                let c = $W - 8;
                let raw_t = _mm_alignr_epi8(r1, r0, 9);
                let sum_t = filter_6tap_8px(raw_t);
                let shifted_t = _mm_srai_epi16(_mm_add_epi16(sum_t, _mm_set1_epi16(16)), 5);
                let mut res_t = _mm_packus_epi16(shifted_t, shifted_t);
                if $AVG != 0 {
                    let tap8 = ld8(&sr.sub::<8>(c + $AVG));
                    res_t = _mm_avg_epu8(res_t, tap8);
                }
                st8(&mut out[c..], res_t);
            }
        } else if $W >= 8 {
            let r0 = ld8(&sr.sub::<8>(0));
            let rt = ld8(&sr.sub::<8>($SW - 8));
            let r1 = if $SW == 14 {
                _mm_srli_si128::<2>(rt)
            } else {
                _mm_srli_si128::<3>(rt)
            };
            let raw0 = _mm_unpacklo_epi64(r0, r1);
            let sum0 = filter_6tap_8px(raw0);
            let shifted0 = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
            let mut res8 = _mm_packus_epi16(shifted0, shifted0);
            if $AVG != 0 {
                let tap8 = ld8(&sr.sub::<8>($AVG));
                res8 = _mm_avg_epu8(res8, tap8);
            }
            st8(out, res8);
            if $W > 8 {
                let c = $W - 8;
                let raw_t = _mm_srli_si128::<1>(raw0);
                let sum_t = filter_6tap_8px(raw_t);
                let shifted_t = _mm_srai_epi16(_mm_add_epi16(sum_t, _mm_set1_epi16(16)), 5);
                let mut res_t = _mm_packus_epi16(shifted_t, shifted_t);
                if $AVG != 0 {
                    let tap8 = ld8(&sr.sub::<8>(c + $AVG));
                    res_t = _mm_avg_epu8(res_t, tap8);
                }
                st8(&mut out[c..], res_t);
            }
        } else if $W >= 4 {
            let r0 = ld8(&sr.sub::<8>(0));
            let rt = ld4(&sr.sub::<4>($SW - 4));
            let r1 = if $SW == 10 {
                _mm_srli_si128::<2>(rt)
            } else {
                _mm_srli_si128::<3>(rt)
            };
            let raw0 = _mm_unpacklo_epi64(r0, r1);
            let sum0 = filter_6tap_8px(raw0);
            let shifted0 = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
            let mut res4 = _mm_packus_epi16(shifted0, shifted0);
            if $AVG != 0 {
                let tap4 = ld4(&sr.sub::<4>($AVG));
                res4 = _mm_avg_epu8(res4, tap4);
            }
            st4(out, res4);
            if $W > 4 {
                let c = $W - 4;
                let raw_t = _mm_srli_si128::<1>(raw0);
                let sum_t = filter_6tap_8px(raw_t);
                let shifted_t = _mm_srai_epi16(_mm_add_epi16(sum_t, _mm_set1_epi16(16)), 5);
                let mut res_t = _mm_packus_epi16(shifted_t, shifted_t);
                if $AVG != 0 {
                    let tap4 = ld4(&sr.sub::<4>(c + $AVG));
                    res_t = _mm_avg_epu8(res_t, tap4);
                }
                st4(&mut out[c..], res_t);
            }
        } else {
            for col in 0..$W {
                let t = sr.sub::<6>(col);
                let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
                if $AVG != 0 {
                    v = ((v as u32 + sr.sample(col + $AVG) as u32 + 1) >> 1) as u8;
                }
                out[col] = v;
            }
        }
    }};
}

#[cold]
#[inline(never)]
fn hor_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<SW, H>(0, -2);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        let sr = s.row::<SW>(y, 0);
        let out = d.row_mut::<W>(y, 0);
        for col in 0..W {
            let t: [u8; 6] = sr[col..col + 6].try_into().unwrap();
            let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
            if AVG != 0 {
                v = ((v as u32 + sr[col + AVG] as u32 + 1) >> 1) as u8;
            }
            out[col] = v;
        }
    }
}

/// Vectorized 6-tap horizontal Wiener filter intermediate on 16 samples using AVX2.
///
/// Returns 16 unclipped `i16` intermediates in `[-2550, 10710]` (`r0` = bytes `[0..16]`,
/// `r5` = bytes `[5..21]`, so pixels `8..16` sit at indices `3..16` of `r5`).
#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_16px_intermediate_avx2(r0: __m128i, r5: __m128i) -> __m256i {
    let raw = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(r0), r5);
    let mask_01 = _mm256_setr_epi8(
        0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8,
        3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11,
    );
    let mask_23 = _mm256_setr_epi8(
        2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10,
        5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    );
    let mask_45 = _mm256_setr_epi8(
        4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
        7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15,
    );
    let coeff_01 = _mm256_set1_epi16(((((-5i8) as u8 as u16) << 8) | 1u16) as i16);
    let coeff_23 = _mm256_set1_epi8(20);
    let coeff_45 = _mm256_set1_epi16(((1u16 << 8) | ((-5i8) as u8 as u16)) as i16);

    let p01 = _mm256_shuffle_epi8(raw, mask_01);
    let p23 = _mm256_shuffle_epi8(raw, mask_23);
    let p45 = _mm256_shuffle_epi8(raw, mask_45);

    let m01 = _mm256_maddubs_epi16(p01, coeff_01);
    let m23 = _mm256_maddubs_epi16(p23, coeff_23);
    let m45 = _mm256_maddubs_epi16(p45, coeff_45);

    _mm256_add_epi16(_mm256_add_epi16(m01, m45), m23)
}

/// Vectorized 6-tap horizontal Wiener filter on 16 samples using AVX2 256-bit lanes.
#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_16px_avx2(r0: __m128i, r5: __m128i) -> __m128i {
    let sum = filter_6tap_16px_intermediate_avx2(r0, r5);
    let shifted = _mm256_srai_epi16::<5>(_mm256_add_epi16(sum, _mm256_set1_epi16(16)));
    _mm_packus_epi16(
        _mm256_castsi256_si128(shifted),
        _mm256_extracti128_si256::<1>(shifted),
    )
}

simd_entry! {
    /// AVX2 16-wide horizontal 6-tap filter (`McHorVer20` and fused `McHorVer10/30`).
    #[target_feature(enable = "avx2")]
    fn hor_block_avx2_16x<S: RefSamples + Copy, const H: usize, const AVG: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
        let s = src.span::<21, H>(0, -2);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<21, H>(), d.split_rows_mut::<16, H>())
        else {
            hor_narrow::<S, 16, 21, H, AVG>(src, dst);
            return;
        };
        for out in dh {
            let sr = sh.next().expect("hor avx2 head row");
            let mut res16 = filter_6tap_16px_avx2(ld16(&sr.sub::<16>(0)), ld16(&sr.sub::<16>(5)));
            if AVG != 0 {
                res16 = _mm_avg_epu8(res16, ld16(&sr.sub::<16>(AVG)));
            }
            st16(out, res16);
        }
        let mut res16 = filter_6tap_16px_avx2(ld16(&st.sub::<16>(0)), ld16(&st.sub::<16>(5)));
        if AVG != 0 {
            res16 = _mm_avg_epu8(res16, ld16(&st.sub::<16>(AVG)));
        }
        st16(dt, res16);
    }

    /// `McHorVer20` over one const-shape block: one span for the source, one for the
    /// destination, walked via `split_views` / `split_rows_mut` with zero per-row checks.
    #[target_feature(enable = "ssse3")]
    fn hor_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Ssse3Token,
    ) {
        let s = src.span::<SW, H>(0, -2);
        let mut d = dst.span_mut::<W, H>(0, 0);
        if let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<SW, H>(), d.split_rows_mut::<W, H>())
        {
            for out in dh {
                let sr = sh.next().expect("hor head row");
                hor_row_view!(out, sr, W, SW, AVG);
            }
            hor_row_view!(dt, st, W, SW, AVG);
        } else {
            hor_narrow::<S, W, SW, H, AVG>(src, dst);
        }
    }
}

/// Public safe entry point for horizontal half-pel filter (AVX2/SSSE3 with scalar fallback).
pub fn mc_hor_ver20<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    if width == 16
        && let Some(avx2) = Avx2Token::try_fast_enabled()
    {
        match height {
            16 => {
                hor_block_avx2_16x::<S, 16, 0>(src, dst, avx2);
                return;
            }
            8 => {
                hor_block_avx2_16x::<S, 8, 0>(src, dst, avx2);
                return;
            }
            _ => {}
        }
    }
    if let Some(tok) = Ssse3Token::try_fast_enabled() {
        hor_shaped::<Ssse3Leaves, S, 0>(Ssse3Leaves(tok), src, dst, width, height)
    } else {
        hor_any_c::<S, 0>(src, dst, width, height)
    }
}

// ============================================================================
// Vertical 6-Tap Filter: McHorVer02 (SSE2 / AVX2)
// ============================================================================

#[target_feature(enable = "sse2")]
#[inline]
fn filter_6tap_vertical_words(
    p0: __m128i,
    p1: __m128i,
    p2: __m128i,
    p3: __m128i,
    p4: __m128i,
    p5: __m128i,
) -> __m128i {
    let p14 = _mm_add_epi16(p1, p4);
    let p23 = _mm_add_epi16(p2, p3);
    let x = _mm_sub_epi16(_mm_slli_epi16(p23, 2), p14);
    let p05 = _mm_add_epi16(p0, p5);
    let sum = _mm_add_epi16(p05, _mm_add_epi16(x, _mm_slli_epi16(x, 2)));
    let rounded = _mm_add_epi16(sum, _mm_set1_epi16(16));
    _mm_srai_epi16(rounded, 5)
}

#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_intermediate_16_avx2(
    p0: __m256i,
    p1: __m256i,
    p2: __m256i,
    p3: __m256i,
    p4: __m256i,
    p5: __m256i,
) -> __m256i {
    let p14 = _mm256_add_epi16(p1, p4);
    let p23 = _mm256_add_epi16(p2, p3);
    let x = _mm256_sub_epi16(_mm256_slli_epi16(p23, 2), p14);
    let p05 = _mm256_add_epi16(p0, p5);
    _mm256_add_epi16(p05, _mm256_add_epi16(x, _mm256_slli_epi16(x, 2)))
}

#[target_feature(enable = "avx2")]
#[inline]
fn filter_6tap_vertical_avx2(
    p0: __m256i,
    p1: __m256i,
    p2: __m256i,
    p3: __m256i,
    p4: __m256i,
    p5: __m256i,
) -> __m256i {
    let sum = filter_6tap_intermediate_16_avx2(p0, p1, p2, p3, p4, p5);
    let rounded = _mm256_add_epi16(sum, _mm256_set1_epi16(16));
    _mm256_srai_epi16(rounded, 5)
}

#[cold]
#[inline(never)]
fn ver_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<W, SH>(-2, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        let out = d.row_mut::<W>(y, 0);
        for (x, o) in out.iter_mut().enumerate() {
            let t: [u8; 6] = std::array::from_fn(|k| s.row::<1>(y + k, x)[0]);
            let mut v = WelsClip1((filter_input_8bit(&t) + 16) >> 5);
            if AVG != 0 {
                v = ((v as u32 + t[AVG] as u32 + 1) >> 1) as u8;
            }
            *o = v;
        }
    }
}

simd_entry! {
    #[target_feature(enable = "avx2")]
    fn ver_lanes_avx2_16x<
        S: RefSamples + Copy,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
        let s = src.span::<16, SH>(-2, 0);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_rows::<16, SH>(), d.split_rows_mut::<16, H>())
        else {
            ver_narrow::<S, 16, H, SH, AVG>(src, dst);
            return;
        };

        let mut next_raw = || ld16(&sh.next().expect("ver_avx2 src row"));
        let (raw0, raw1, mut raw2, mut raw3, mut raw4) =
            (next_raw(), next_raw(), next_raw(), next_raw(), next_raw());
        let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
            _mm256_cvtepu8_epi16(raw0),
            _mm256_cvtepu8_epi16(raw1),
            _mm256_cvtepu8_epi16(raw2),
            _mm256_cvtepu8_epi16(raw3),
            _mm256_cvtepu8_epi16(raw4),
        );

        for out in dh {
            let raw5 = next_raw();
            let r5 = _mm256_cvtepu8_epi16(raw5);
            let w = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
            let lo = _mm256_castsi256_si128(w);
            let hi = _mm256_extracti128_si256(w, 1);
            let mut both = _mm_packus_epi16(lo, hi);
            if AVG == 2 {
                both = _mm_avg_epu8(both, raw2);
            } else if AVG == 3 {
                both = _mm_avg_epu8(both, raw3);
            }
            st16(out, both);
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
            if AVG != 0 {
                (raw2, raw3, raw4) = (raw3, raw4, raw5);
            }
        }
        {
            let raw5 = ld16(&st());
            let r5 = _mm256_cvtepu8_epi16(raw5);
            let w = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
            let lo = _mm256_castsi256_si128(w);
            let hi = _mm256_extracti128_si256(w, 1);
            let mut both = _mm_packus_epi16(lo, hi);
            if AVG == 2 {
                both = _mm_avg_epu8(both, raw2);
            } else if AVG == 3 {
                both = _mm_avg_epu8(both, raw3);
            }
            st16(dt, both);
        }
    }
}

#[target_feature(enable = "sse2")]
#[inline]
fn ver_load_row_view<const W: usize, V: RowSampleView<W>>(sr: V) -> [__m128i; 3] {
    let zero = _mm_setzero_si128();
    if W >= 16 {
        let raw0 = ld16(&sr.sub::<16>(0));
        let tail = if W > 16 {
            _mm_unpacklo_epi8(ld8(&sr.sub::<8>(W - 8)), zero)
        } else {
            zero
        };
        [
            _mm_unpacklo_epi8(raw0, zero),
            _mm_unpackhi_epi8(raw0, zero),
            tail,
        ]
    } else if W >= 8 {
        let raw0 = ld8(&sr.sub::<8>(0));
        let tail = if W > 8 {
            _mm_unpacklo_epi8(ld8(&sr.sub::<8>(W - 8)), zero)
        } else {
            zero
        };
        [_mm_unpacklo_epi8(raw0, zero), tail, zero]
    } else {
        let raw0 = ld4(&sr.sub::<4>(0));
        let tail = if W > 4 {
            _mm_unpacklo_epi8(ld4(&sr.sub::<4>(W - 4)), zero)
        } else {
            zero
        };
        [_mm_unpacklo_epi8(raw0, zero), tail, zero]
    }
}

#[target_feature(enable = "sse2")]
#[inline]
fn ver_store_row<const W: usize, const AVG: usize>(
    out: &mut [u8; W],
    r0: &[__m128i; 3],
    r1: &[__m128i; 3],
    r2: &[__m128i; 3],
    r3: &[__m128i; 3],
    r4: &[__m128i; 3],
    r5: &[__m128i; 3],
) {
    const { assert!(AVG == 0 || AVG == 2 || AVG == 3, "AVG must be 0, 2, or 3") };
    let r_avg = if AVG == 2 { r2 } else { r3 };
    if W >= 16 {
        let w_lo = filter_6tap_vertical_words(r0[0], r1[0], r2[0], r3[0], r4[0], r5[0]);
        let w_hi = filter_6tap_vertical_words(r0[1], r1[1], r2[1], r3[1], r4[1], r5[1]);
        let mut both = _mm_packus_epi16(w_lo, w_hi);
        if AVG != 0 {
            both = _mm_avg_epu8(both, _mm_packus_epi16(r_avg[0], r_avg[1]));
        }
        st16(out, both);
        if W > 16 {
            let w_t = filter_6tap_vertical_words(r0[2], r1[2], r2[2], r3[2], r4[2], r5[2]);
            let mut res_t = _mm_packus_epi16(w_t, w_t);
            if AVG != 0 {
                res_t = _mm_avg_epu8(res_t, _mm_packus_epi16(r_avg[2], r_avg[2]));
            }
            st8(&mut out[W - 8..], res_t);
        }
    } else if W >= 8 {
        let w_lo = filter_6tap_vertical_words(r0[0], r1[0], r2[0], r3[0], r4[0], r5[0]);
        let mut res = _mm_packus_epi16(w_lo, w_lo);
        if AVG != 0 {
            res = _mm_avg_epu8(res, _mm_packus_epi16(r_avg[0], r_avg[0]));
        }
        st8(out, res);
        if W > 8 {
            let w_t = filter_6tap_vertical_words(r0[1], r1[1], r2[1], r3[1], r4[1], r5[1]);
            let mut res_t = _mm_packus_epi16(w_t, w_t);
            if AVG != 0 {
                res_t = _mm_avg_epu8(res_t, _mm_packus_epi16(r_avg[1], r_avg[1]));
            }
            st8(&mut out[W - 8..], res_t);
        }
    } else {
        let w_lo = filter_6tap_vertical_words(r0[0], r1[0], r2[0], r3[0], r4[0], r5[0]);
        let mut res = _mm_packus_epi16(w_lo, w_lo);
        if AVG != 0 {
            res = _mm_avg_epu8(res, _mm_packus_epi16(r_avg[0], r_avg[0]));
        }
        st4(out, res);
        if W > 4 {
            let w_t = filter_6tap_vertical_words(r0[1], r1[1], r2[1], r3[1], r4[1], r5[1]);
            let mut res_t = _mm_packus_epi16(w_t, w_t);
            if AVG != 0 {
                res_t = _mm_avg_epu8(res_t, _mm_packus_epi16(r_avg[1], r_avg[1]));
            }
            st4(&mut out[W - 4..], res_t);
        }
    }
}

/// The vertical filter at width 16, 17, 8, 9, 4 or 5: the five-row window carried in
/// widened registers and one new row read per output row via `split_views`.
#[target_feature(enable = "sse2")]
#[inline(never)]
fn ver_lanes<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<W, SH>(-2, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<W, SH>(), d.split_rows_mut::<W, H>())
    else {
        ver_narrow::<S, W, H, SH, AVG>(src, dst);
        return;
    };

    let mut next_r = || ver_load_row_view::<W, _>(sh.next().expect("ver_sse2 src row"));
    let (mut r0, mut r1, mut r2, mut r3, mut r4) =
        (next_r(), next_r(), next_r(), next_r(), next_r());

    for out in dh {
        let r5 = next_r();
        ver_store_row::<W, AVG>(out, &r0, &r1, &r2, &r3, &r4, &r5);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
    }
    let r5 = ver_load_row_view::<W, _>(st);
    ver_store_row::<W, AVG>(dt, &r0, &r1, &r2, &r3, &r4, &r5);
}

/// The widths the lane path has no form for: the scalar over the same span.
#[target_feature(enable = "sse2")]
#[inline]
fn ver_odd<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    ver_narrow::<S, W, H, SH, AVG>(src, dst);
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn ver_block_sse2<
        S: RefSamples + Copy,
        const W: usize,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Sse2Token,
    ) {
        match W {
            17 | 16 | 9 | 8 | 5 | 4 => ver_lanes::<S, W, H, SH, AVG>(src, dst),
            _ => ver_odd::<S, W, H, SH, AVG>(src, dst),
        }
    }
}

/// `McHorVer02` over one const-shape block: the width picks the path, and the
/// `match` folds because `W` is a constant.
#[inline(always)]
fn ver_block<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    if W == 16
        && let Some(token) = Avx2Token::try_fast_enabled()
    {
        ver_lanes_avx2_16x::<S, H, SH, AVG>(src, dst, token)
    } else {
        ver_block_sse2::<S, W, H, SH, AVG>(src, dst, sse2_token())
    }
}

/// Public safe entry point for SSE2 vertical half-pel filter.
pub fn mc_hor_ver02<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    ver_shaped::<Sse2Leaves, S, 0>(Sse2Leaves, src, dst, width, height)
}

// ============================================================================
// 2D Center 6x6-Tap Filter: McHorVer22 (SSSE3)
// ============================================================================

#[target_feature(enable = "ssse3")]
#[inline]
fn hor_filter_4px_16bit(v0: __m128i, v1: __m128i) -> __m128i {
    let mask_01 = _mm_setr_epi8(0, 1, 2, 3, 2, 3, 4, 5, 4, 5, 6, 7, 6, 7, 8, 9);
    let mask_23 = _mm_setr_epi8(4, 5, 6, 7, 6, 7, 8, 9, 8, 9, 10, 11, 10, 11, 12, 13);

    let coeff_01 = _mm_setr_epi16(1, -5, 1, -5, 1, -5, 1, -5);
    let coeff_23 = _mm_set1_epi16(20);
    let coeff_45 = _mm_setr_epi16(-5, 1, -5, 1, -5, 1, -5, 1);

    let p01 = _mm_shuffle_epi8(v0, mask_01);
    let p23 = _mm_shuffle_epi8(v0, mask_23);
    let v_align4 = _mm_alignr_epi8(v1, v0, 8);
    let p45 = _mm_shuffle_epi8(v_align4, mask_01);

    let m01 = _mm_madd_epi16(p01, coeff_01);
    let m23 = _mm_madd_epi16(p23, coeff_23);
    let m45 = _mm_madd_epi16(p45, coeff_45);

    let sum = _mm_add_epi32(_mm_add_epi32(m01, m45), m23);
    let rounded = _mm_add_epi32(sum, _mm_set1_epi32(512));
    _mm_srai_epi32(rounded, 10)
}

#[target_feature(enable = "ssse3")]
#[inline]
fn hor_filter_8px_from_regs(v0: __m128i, v1: __m128i, v2: __m128i) -> __m128i {
    let s0 = hor_filter_4px_16bit(v0, v1);
    let v0_hi = _mm_alignr_epi8(v1, v0, 8);
    let v1_hi = _mm_alignr_epi8(v2, v1, 8);
    let s1 = hor_filter_4px_16bit(v0_hi, v1_hi);
    _mm_packs_epi32(s0, s1)
}

/// Loads one row view of `SW` bytes (`SW <= 22`) into three 8-word `i16` vectors
/// (`[__m128i; 3]`) using only 16-byte and 8-byte register loads.
#[target_feature(enable = "ssse3")]
#[inline]
fn cen_load_row_view<const SW: usize, V: RowSampleView<SW>>(sr: V) -> [__m128i; 3] {
    let zero = _mm_setzero_si128();
    if SW >= 16 {
        let v01 = ld16(&sr.sub::<16>(0));
        let v2 = ld8(&sr.sub::<8>(SW - 8));
        [
            _mm_unpacklo_epi8(v01, zero),
            _mm_unpackhi_epi8(v01, zero),
            _mm_unpacklo_epi8(v2, zero),
        ]
    } else if SW >= 8 {
        let v0 = ld8(&sr.sub::<8>(0));
        let v1 = ld8(&sr.sub::<8>(SW - 8));
        [
            _mm_unpacklo_epi8(v0, zero),
            _mm_unpacklo_epi8(v1, zero),
            zero,
        ]
    } else {
        let mut buf = [0u8; 8];
        buf[..SW].copy_from_slice(&sr.sub::<SW>(0));
        let v0 = ld8(&buf);
        [_mm_unpacklo_epi8(v0, zero), zero, zero]
    }
}

#[target_feature(enable = "ssse3")]
#[inline]
fn cen_load_row<R: BlockRows, const SW: usize>(r: &R, y: usize) -> [__m128i; 3] {
    let row = r.row::<SW>(y, 0);
    cen_load_row_view::<SW, &[u8; SW]>(&row)
}

macro_rules! cen_filter_row {
    ($out:expr, $W:expr, $SW:expr, $MODE:expr, $w0:expr, $w1:expr, $w2:expr, $w3:expr, $w4:expr, $w5:expr) => {{
        let out = $out;
        let t0 = filter_6tap_intermediate_8_samples($w0[0], $w1[0], $w2[0], $w3[0], $w4[0], $w5[0]);
        if $W >= 16 {
            let t1 =
                filter_6tap_intermediate_8_samples($w0[1], $w1[1], $w2[1], $w3[1], $w4[1], $w5[1]);
            let t2_overlap =
                filter_6tap_intermediate_8_samples($w0[2], $w1[2], $w2[2], $w3[2], $w4[2], $w5[2]);
            let t2 = if $SW == 22 {
                _mm_srli_si128::<4>(t2_overlap)
            } else {
                _mm_srli_si128::<6>(t2_overlap)
            };
            let w_lo = hor_filter_8px_from_regs(t0, t1, t2);
            let w_hi = hor_filter_8px_from_regs(t1, t2, _mm_setzero_si128());
            let mut res16 = _mm_packus_epi16(w_lo, w_hi);
            if $MODE == 1 || $MODE == 3 {
                let (v_lo, v_hi) = if $MODE == 1 {
                    (_mm_alignr_epi8(t1, t0, 4), _mm_alignr_epi8(t2, t1, 4))
                } else {
                    (_mm_alignr_epi8(t1, t0, 6), _mm_alignr_epi8(t2, t1, 6))
                };
                let round16 = _mm_set1_epi16(16);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(v_lo, round16), 5);
                let s_hi = _mm_srai_epi16(_mm_add_epi16(v_hi, round16), 5);
                res16 = _mm_avg_epu8(res16, _mm_packus_epi16(s_lo, s_hi));
            } else if $MODE == 2 || $MODE == 4 {
                let wh = if $MODE == 2 { &$w2 } else { &$w3 };
                let r0 = _mm_packus_epi16(wh[0], wh[1]);
                let rt = _mm_packus_epi16(wh[2], wh[2]);
                let r1 = _mm_srli_si128::<3>(rt);
                let r_hi = _mm_alignr_epi8(r1, r0, 8);
                let sum_lo = filter_6tap_8px(r0);
                let sum_hi = filter_6tap_8px(r_hi);
                let round16 = _mm_set1_epi16(16);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(sum_lo, round16), 5);
                let s_hi = _mm_srai_epi16(_mm_add_epi16(sum_hi, round16), 5);
                res16 = _mm_avg_epu8(res16, _mm_packus_epi16(s_lo, s_hi));
            }
            st16(out, res16);
            if $W > 16 {
                let v0 = _mm_alignr_epi8(t2, t1, 10);
                let v1 = _mm_srli_si128::<10>(t2);
                let s0 = hor_filter_4px_16bit(v0, v1);
                let w4 = _mm_packs_epi32(s0, s0);
                st4(&mut out[$W - 4..], _mm_packus_epi16(w4, w4));
            }
        } else if $W >= 8 {
            let t1_overlap =
                filter_6tap_intermediate_8_samples($w0[1], $w1[1], $w2[1], $w3[1], $w4[1], $w5[1]);
            let t1 = if $SW == 14 {
                _mm_srli_si128::<4>(t1_overlap)
            } else {
                _mm_srli_si128::<6>(t1_overlap)
            };
            let w_lo = hor_filter_8px_from_regs(t0, t1, _mm_setzero_si128());
            let mut res8 = _mm_packus_epi16(w_lo, w_lo);
            if $MODE == 1 || $MODE == 3 {
                let v_lo = if $MODE == 1 {
                    _mm_alignr_epi8(t1, t0, 4)
                } else {
                    _mm_alignr_epi8(t1, t0, 6)
                };
                let s_lo = _mm_srai_epi16(_mm_add_epi16(v_lo, _mm_set1_epi16(16)), 5);
                res8 = _mm_avg_epu8(res8, _mm_packus_epi16(s_lo, s_lo));
            } else if $MODE == 2 || $MODE == 4 {
                let wh = if $MODE == 2 { &$w2 } else { &$w3 };
                let r0 = _mm_packus_epi16(wh[0], wh[0]);
                let rt = _mm_packus_epi16(wh[1], wh[1]);
                let r1 = _mm_srli_si128::<3>(rt);
                let raw0 = _mm_unpacklo_epi64(r0, r1);
                let sum0 = filter_6tap_8px(raw0);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
                res8 = _mm_avg_epu8(res8, _mm_packus_epi16(s_lo, s_lo));
            }
            st8(out, res8);
            if $W > 8 {
                let v0 = _mm_alignr_epi8(t1, t0, 10);
                let v1 = _mm_srli_si128::<10>(t1);
                let s0 = hor_filter_4px_16bit(v0, v1);
                let w4 = _mm_packs_epi32(s0, s0);
                st4(&mut out[$W - 4..], _mm_packus_epi16(w4, w4));
            }
        } else if $W >= 4 {
            let t1_overlap =
                filter_6tap_intermediate_8_samples($w0[1], $w1[1], $w2[1], $w3[1], $w4[1], $w5[1]);
            let t1 = if $SW == 10 {
                _mm_srli_si128::<12>(t1_overlap)
            } else {
                _mm_srli_si128::<14>(t1_overlap)
            };
            let s0 = hor_filter_4px_16bit(t0, t1);
            let w4 = _mm_packs_epi32(s0, s0);
            let mut res4 = _mm_packus_epi16(w4, w4);
            if $MODE == 1 || $MODE == 3 {
                let v_lo = if $MODE == 1 {
                    _mm_srli_si128::<4>(t0)
                } else {
                    _mm_srli_si128::<6>(t0)
                };
                let s_lo = _mm_srai_epi16(_mm_add_epi16(v_lo, _mm_set1_epi16(16)), 5);
                res4 = _mm_avg_epu8(res4, _mm_packus_epi16(s_lo, s_lo));
            } else if $MODE == 2 || $MODE == 4 {
                let wh = if $MODE == 2 { &$w2 } else { &$w3 };
                let r0 = _mm_packus_epi16(wh[0], wh[0]);
                let rt = _mm_packus_epi16(wh[1], wh[1]);
                let r1 = _mm_srli_si128::<7>(rt);
                let raw0 = _mm_unpacklo_epi64(r0, r1);
                let sum0 = filter_6tap_8px(raw0);
                let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, _mm_set1_epi16(16)), 5);
                res4 = _mm_avg_epu8(res4, _mm_packus_epi16(s_lo, s_lo));
            }
            st4(out, res4);
            if $W > 4 {
                let v0 = _mm_alignr_epi8(t1, t0, 2);
                let v1 = _mm_srli_si128::<2>(t1);
                let s1 = hor_filter_4px_16bit(v0, v1);
                let w4_t = _mm_packs_epi32(s1, s1);
                st4(&mut out[$W - 4..], _mm_packus_epi16(w4_t, w4_t));
            }
        } else {
            let mut tmp = [0i16; 8];
            st8_i16(&mut tmp, t0);
            for col in 0..$W {
                let t: &[i16; 6] = tmp[col..col + 6].try_into().unwrap();
                out[col] = WelsClip1((hor_filter_input_16bit(t) + 512) >> 10);
            }
        }
    }};
}

macro_rules! diag_filter_row {
    ($out:expr, $W:expr, $SW:expr, $r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr, $r5:expr, $sh_row:expr, $round16:expr) => {{
        let out: &mut [u8; $W] = $out;
        let sh_row = $sh_row;
        if $W == 16 {
            let v_lo = filter_6tap_vertical_words($r0.0, $r1.0, $r2.0, $r3.0, $r4.0, $r5.0);
            let v_hi = filter_6tap_vertical_words($r0.1, $r1.1, $r2.1, $r3.1, $r4.1, $r5.1);
            let ver16 = _mm_packus_epi16(v_lo, v_hi);

            let h0 = ld16(&sh_row.sub::<16>(0));
            let ht = ld8(&sh_row.sub::<8>($SW - 8));
            let h1 = _mm_srli_si128::<3>(ht);
            let h_hi = _mm_alignr_epi8(h1, h0, 8);
            let sum_lo = filter_6tap_8px(h0);
            let sum_hi = filter_6tap_8px(h_hi);
            let s_lo = _mm_srai_epi16(_mm_add_epi16(sum_lo, $round16), 5);
            let s_hi = _mm_srai_epi16(_mm_add_epi16(sum_hi, $round16), 5);
            let hor16 = _mm_packus_epi16(s_lo, s_hi);

            st16(out, _mm_avg_epu8(hor16, ver16));
        } else if $W == 8 {
            let v_lo = filter_6tap_vertical_words($r0.0, $r1.0, $r2.0, $r3.0, $r4.0, $r5.0);
            let ver8 = _mm_packus_epi16(v_lo, v_lo);

            let h0 = ld8(&sh_row.sub::<8>(0));
            let ht = ld8(&sh_row.sub::<8>($SW - 8));
            let h1 = _mm_srli_si128::<3>(ht);
            let raw0 = _mm_unpacklo_epi64(h0, h1);
            let sum0 = filter_6tap_8px(raw0);
            let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, $round16), 5);
            let hor8 = _mm_packus_epi16(s_lo, s_lo);

            st8(out, _mm_avg_epu8(hor8, ver8));
        } else {
            let v_lo = filter_6tap_vertical_words($r0.0, $r1.0, $r2.0, $r3.0, $r4.0, $r5.0);
            let ver4 = _mm_packus_epi16(v_lo, v_lo);

            let h0 = ld8(&sh_row.sub::<8>(0));
            let ht = ld4(&sh_row.sub::<4>($SW - 4));
            let h1 = _mm_srli_si128::<3>(ht);
            let raw0 = _mm_unpacklo_epi64(h0, h1);
            let sum0 = filter_6tap_8px(raw0);
            let s_lo = _mm_srai_epi16(_mm_add_epi16(sum0, $round16), 5);
            let hor4 = _mm_packus_epi16(s_lo, s_lo);

            st4(out, _mm_avg_epu8(hor4, ver4));
        }
    }};
}

#[cold]
#[inline(never)]
#[target_feature(enable = "ssse3")]
fn cen_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
    const MODE: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    const {
        assert!(
            SW == W + 5
                && SH == H + 5
                && H >= 1
                && (W == 17 || W == 16 || W == 9 || W == 8 || W == 5 || W <= 4),
            "mc_hor_ver22 shape invariant violated"
        );
        assert!(
            MODE == 0 || (MODE <= 4 && (W == 16 || W == 8 || W == 4)),
            "cen_qpel only supports luma partition widths 4, 8, and 16"
        );
    };
    let s = src.span::<SW, SH>(-2, -2);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (mut w0, mut w1, mut w2, mut w3, mut w4) = (
        cen_load_row::<_, SW>(&s, 0),
        cen_load_row::<_, SW>(&s, 1),
        cen_load_row::<_, SW>(&s, 2),
        cen_load_row::<_, SW>(&s, 3),
        cen_load_row::<_, SW>(&s, 4),
    );
    for y in 0..H {
        let w5 = cen_load_row::<_, SW>(&s, y + 5);
        let out = d.row_mut::<W>(y, 0);
        cen_filter_row!(out, W, SW, MODE, w0, w1, w2, w3, w4, w5);
        (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
    }
}

#[cold]
#[inline(never)]
#[target_feature(enable = "ssse3")]
fn diag_narrow<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    vx: isize,
    hy: isize,
) {
    const {
        assert!(
            (W == 16 || W == 8 || W == 4) && SW == W + 5 && SH == H + 5 && H >= 1,
            "diag_block only supports luma partition widths 4, 8, and 16"
        );
    };
    debug_assert!((vx == 0 || vx == 1) && (hy == 0 || hy == 1));
    let sh = src.span::<SW, H>(hy, -2);
    let sv = src.span::<W, SH>(-2, vx);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let zero = _mm_setzero_si128();
    let round16 = _mm_set1_epi16(16);

    let load_ver = |y: usize| -> (__m128i, __m128i) {
        if W == 16 {
            let raw = ld16(&sv.row::<16>(y, 0));
            (_mm_unpacklo_epi8(raw, zero), _mm_unpackhi_epi8(raw, zero))
        } else if W == 8 {
            let raw = ld8(&sv.row::<8>(y, 0));
            (_mm_unpacklo_epi8(raw, zero), zero)
        } else {
            let raw = ld4(&sv.row::<4>(y, 0));
            (_mm_unpacklo_epi8(raw, zero), zero)
        }
    };

    let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
        load_ver(0),
        load_ver(1),
        load_ver(2),
        load_ver(3),
        load_ver(4),
    );

    for y in 0..H {
        let r5 = load_ver(y + 5);
        let out = d.row_mut::<W>(y, 0);
        let sh_row = sh.row::<SW>(y, 0);
        let sh_view: &[u8; SW] = &sh_row;
        diag_filter_row!(out, W, SW, r0, r1, r2, r3, r4, r5, sh_view, round16);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
    }
}

/// Vertical 6-tap pass over six 16-wide horizontal `i16` intermediate rows (`H -> V`).
///
/// Each `h_i` holds exact `i16` horizontal 6-tap intermediates in `[-2550, 10710]`, so pair
/// sums stay in `[-5100, 21420]` (no `i16` overflow), and `vpmaddwd` widens cleanly to exact
/// `i32` before `(sum + 512) >> 10` and unsigned saturation to 16 bytes.
#[target_feature(enable = "avx2")]
#[inline]
fn cen_vertical_16_avx2(
    h0: __m256i,
    h1: __m256i,
    h2: __m256i,
    h3: __m256i,
    h4: __m256i,
    h5: __m256i,
) -> __m128i {
    let h05 = _mm256_add_epi16(h0, h5);
    let h14 = _mm256_add_epi16(h1, h4);
    let h23 = _mm256_add_epi16(h2, h3);

    let c20_m5 = _mm256_set1_epi32(((((-5i16) as u16 as u32) << 16) | 20u32) as i32);
    let c1_512 = _mm256_set1_epi32(((512u32 << 16) | 1u32) as i32);
    let ones = _mm256_set1_epi16(1);

    let s_lo = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpacklo_epi16(h23, h14), c20_m5),
        _mm256_madd_epi16(_mm256_unpacklo_epi16(h05, ones), c1_512),
    );
    let s_hi = _mm256_add_epi32(
        _mm256_madd_epi16(_mm256_unpackhi_epi16(h23, h14), c20_m5),
        _mm256_madd_epi16(_mm256_unpackhi_epi16(h05, ones), c1_512),
    );
    let words = _mm256_packs_epi32(
        _mm256_srai_epi32::<10>(s_lo),
        _mm256_srai_epi32::<10>(s_hi),
    );
    _mm_packus_epi16(
        _mm256_castsi256_si128(words),
        _mm256_extracti128_si256::<1>(words),
    )
}

/// Vertical 6-tap pass over six 8-wide (or 4-wide) horizontal `i16` intermediate rows (`H -> V`).
#[target_feature(enable = "sse2")]
#[inline]
fn cen_vertical_8_sse2<const W: usize>(
    h0: __m128i,
    h1: __m128i,
    h2: __m128i,
    h3: __m128i,
    h4: __m128i,
    h5: __m128i,
) -> __m128i {
    let h05 = _mm_add_epi16(h0, h5);
    let h14 = _mm_add_epi16(h1, h4);
    let h23 = _mm_add_epi16(h2, h3);

    let c20_m5 = _mm_set1_epi32(((((-5i16) as u16 as u32) << 16) | 20u32) as i32);
    let c1_512 = _mm_set1_epi32(((512u32 << 16) | 1u32) as i32);
    let ones = _mm_set1_epi16(1);

    let s_lo = _mm_add_epi32(
        _mm_madd_epi16(_mm_unpacklo_epi16(h23, h14), c20_m5),
        _mm_madd_epi16(_mm_unpacklo_epi16(h05, ones), c1_512),
    );
    let words = if W == 8 {
        let s_hi = _mm_add_epi32(
            _mm_madd_epi16(_mm_unpackhi_epi16(h23, h14), c20_m5),
            _mm_madd_epi16(_mm_unpackhi_epi16(h05, ones), c1_512),
        );
        _mm_packs_epi32(_mm_srai_epi32::<10>(s_lo), _mm_srai_epi32::<10>(s_hi))
    } else {
        let q = _mm_srai_epi32::<10>(s_lo);
        _mm_packs_epi32(q, q)
    };
    _mm_packus_epi16(words, words)
}

simd_entry! {
    /// AVX2 16-wide center 6×6-tap filter (`McHorVer22` and fused `McHorVer12/21/32/23`)
    /// using Horizontal-first (`H -> V`) order: each incoming 21-sample row is horizontally
    /// filtered once into a single `ymm` (`16 x i16`), so the 5-row sliding window fits in
    /// only 5 `ymm` registers with zero stack spills.
    #[target_feature(enable = "avx2")]
    fn cen_block_avx2_16x<
        S: RefSamples + Copy,
        const H: usize,
        const SH: usize,
        const MODE: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Avx2Token,
    ) {
        const {
            assert!(
                SH == H + 5 && H >= 1 && MODE <= 4,
                "cen_block_avx2_16x invariant violated"
            );
        };
        let s = src.span::<21, SH>(-2, -2);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<21, SH>(), d.split_rows_mut::<16, H>())
        else {
            cen_narrow::<S, 16, 21, H, SH, MODE>(src, dst);
            return;
        };

        let load_h = |sr: <S::Span<'_> as BlockRows>::View<'_, 21>| -> (__m256i, __m128i) {
            let h = filter_6tap_16px_intermediate_avx2(
                ld16(&sr.sub::<16>(0)),
                ld16(&sr.sub::<16>(5)),
            );
            let raw = if MODE == 1 {
                ld16(&sr.sub::<16>(2))
            } else if MODE == 3 {
                ld16(&sr.sub::<16>(3))
            } else {
                _mm_setzero_si128()
            };
            (h, raw)
        };
        let mut next_h = || load_h(sh.next().expect("cen_avx2 row"));
        let (
            (mut h0, mut raw0),
            (mut h1, mut raw1),
            (mut h2, mut raw2),
            (mut h3, mut raw3),
            (mut h4, mut raw4),
        ) = (next_h(), next_h(), next_h(), next_h(), next_h());

        let emit_row = |out: &mut [u8; 16],
                        h0: __m256i,
                        h1: __m256i,
                        h2: __m256i,
                        h3: __m256i,
                        h4: __m256i,
                        h5: __m256i,
                        raw0: __m128i,
                        raw1: __m128i,
                        raw2: __m128i,
                        raw3: __m128i,
                        raw4: __m128i,
                        raw5: __m128i| {
            let mut res16 = cen_vertical_16_avx2(h0, h1, h2, h3, h4, h5);
            if MODE == 1 || MODE == 3 {
                let vw = filter_6tap_vertical_avx2(
                    _mm256_cvtepu8_epi16(raw0),
                    _mm256_cvtepu8_epi16(raw1),
                    _mm256_cvtepu8_epi16(raw2),
                    _mm256_cvtepu8_epi16(raw3),
                    _mm256_cvtepu8_epi16(raw4),
                    _mm256_cvtepu8_epi16(raw5),
                );
                let ver16 = _mm_packus_epi16(
                    _mm256_castsi256_si128(vw),
                    _mm256_extracti128_si256::<1>(vw),
                );
                res16 = _mm_avg_epu8(res16, ver16);
            } else if MODE == 2 || MODE == 4 {
                let hh = if MODE == 2 { h2 } else { h3 };
                let hs = _mm256_srai_epi16::<5>(_mm256_add_epi16(hh, _mm256_set1_epi16(16)));
                let hor16 = _mm_packus_epi16(
                    _mm256_castsi256_si128(hs),
                    _mm256_extracti128_si256::<1>(hs),
                );
                res16 = _mm_avg_epu8(res16, hor16);
            }
            st16(out, res16);
        };

        for out in dh {
            let (h5, raw5) = next_h();
            emit_row(out, h0, h1, h2, h3, h4, h5, raw0, raw1, raw2, raw3, raw4, raw5);
            (h0, h1, h2, h3, h4) = (h1, h2, h3, h4, h5);
            if MODE == 1 || MODE == 3 {
                (raw0, raw1, raw2, raw3, raw4) = (raw1, raw2, raw3, raw4, raw5);
            }
        }
        let (h5, raw5) = load_h(st);
        emit_row(dt, h0, h1, h2, h3, h4, h5, raw0, raw1, raw2, raw3, raw4, raw5);
    }

    /// AVX2 16-wide fused diagonal quarter-pel filter (`McHorVer11/13/31/33`):
    /// both the vertical 6-tap and horizontal 6-tap execute in 256-bit lanes.
    #[target_feature(enable = "avx2")]
    fn diag_block_avx2_16x<S: RefSamples + Copy, const H: usize, const SH: usize>(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        vx: isize,
        hy: isize,
        _token: Avx2Token,
    ) {
        const { assert!(SH == H + 5 && H >= 1, "diag_block_avx2_16x invariant violated") };
        debug_assert!((vx == 0 || vx == 1) && (hy == 0 || hy == 1));
        let sh = src.span::<21, H>(hy, -2);
        let sv = src.span::<16, SH>(-2, vx);
        let mut d = dst.span_mut::<16, H>(0, 0);
        let (Some((mut sh_h, sh_t)), Some((mut sv_h, sv_t)), Some((dh, dt))) = (
            sh.split_views::<21, H>(),
            sv.split_views::<16, SH>(),
            d.split_rows_mut::<16, H>(),
        ) else {
            diag_narrow::<S, 16, 21, H, SH>(src, dst, vx, hy);
            return;
        };

        let mut next_ver = || _mm256_cvtepu8_epi16(ld16(&sv_h.next().expect("diag_avx2 ver").sub::<16>(0)));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) =
            (next_ver(), next_ver(), next_ver(), next_ver(), next_ver());

        for out in dh {
            let r5 = next_ver();
            let sh_row = sh_h.next().expect("diag_avx2 hor");
            let vw = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
            let ver16 = _mm_packus_epi16(
                _mm256_castsi256_si128(vw),
                _mm256_extracti128_si256::<1>(vw),
            );
            let hor16 = filter_6tap_16px_avx2(
                ld16(&sh_row.sub::<16>(0)),
                ld16(&sh_row.sub::<16>(5)),
            );
            st16(out, _mm_avg_epu8(hor16, ver16));
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
        let r5 = _mm256_cvtepu8_epi16(ld16(&sv_t.sub::<16>(0)));
        let vw = filter_6tap_vertical_avx2(r0, r1, r2, r3, r4, r5);
        let ver16 = _mm_packus_epi16(
            _mm256_castsi256_si128(vw),
            _mm256_extracti128_si256::<1>(vw),
        );
        let hor16 = filter_6tap_16px_avx2(
            ld16(&sh_t.sub::<16>(0)),
            ld16(&sh_t.sub::<16>(5)),
        );
        st16(dt, _mm_avg_epu8(hor16, ver16));
    }

    /// `McHorVer22` (and fused `McHorVer12/21/32/23` when `MODE != 0`) over one const-shape
    /// block: the vertical 6-tap and horizontal 6-tap executed entirely in XMM registers
    /// over a sliding 6-row window.
    #[target_feature(enable = "ssse3")]
    fn cen_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const MODE: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        _token: Ssse3Token,
    ) {
        const {
            assert!(
                SW == W + 5
                    && SH == H + 5
                    && H >= 1
                    && (W == 17 || W == 16 || W == 9 || W == 8 || W == 5 || W <= 4),
                "mc_hor_ver22 shape invariant violated"
            );
            assert!(
                MODE == 0 || (MODE <= 4 && (W == 16 || W == 8 || W == 4)),
                "cen_qpel only supports luma partition widths 4, 8, and 16"
            );
        };
        let s = src.span::<SW, SH>(-2, -2);
        let mut d = dst.span_mut::<W, H>(0, 0);
        let (Some((mut sh, st)), Some((dh, dt))) =
            (s.split_views::<SW, SH>(), d.split_rows_mut::<W, H>())
        else {
            cen_narrow::<S, W, SW, H, SH, MODE>(src, dst);
            return;
        };

        if (W == 8 && SW == 13) || (W == 4 && SW == 9) {
            let load_h = |sr: <S::Span<'_> as BlockRows>::View<'_, SW>| -> (__m128i, __m128i) {
                let r0 = ld8(&sr.sub::<8>(0));
                let rt = if W == 8 {
                    ld8(&sr.sub::<8>(SW - 8))
                } else {
                    ld4(&sr.sub::<4>(SW - 4))
                };
                let r1 = _mm_srli_si128::<3>(rt);
                let h = filter_6tap_8px(_mm_unpacklo_epi64(r0, r1));
                let raw = if MODE == 1 || MODE == 3 {
                    let off = if MODE == 1 { 2 } else { 3 };
                    if W == 8 {
                        ld8(&sr.sub::<8>(off))
                    } else {
                        ld4(&sr.sub::<4>(off))
                    }
                } else {
                    _mm_setzero_si128()
                };
                (h, raw)
            };
            let mut next_h = || load_h(sh.next().expect("cen_block hv row"));
            let (
                (mut h0, mut raw0),
                (mut h1, mut raw1),
                (mut h2, mut raw2),
                (mut h3, mut raw3),
                (mut h4, mut raw4),
            ) = (next_h(), next_h(), next_h(), next_h(), next_h());

            let emit_row = |out: &mut [u8; W],
                            h0: __m128i,
                            h1: __m128i,
                            h2: __m128i,
                            h3: __m128i,
                            h4: __m128i,
                            h5: __m128i,
                            raw0: __m128i,
                            raw1: __m128i,
                            raw2: __m128i,
                            raw3: __m128i,
                            raw4: __m128i,
                            raw5: __m128i| {
                let mut res = cen_vertical_8_sse2::<W>(h0, h1, h2, h3, h4, h5);
                if MODE == 1 || MODE == 3 {
                    let zero = _mm_setzero_si128();
                    let vw = filter_6tap_vertical_words(
                        _mm_unpacklo_epi8(raw0, zero),
                        _mm_unpacklo_epi8(raw1, zero),
                        _mm_unpacklo_epi8(raw2, zero),
                        _mm_unpacklo_epi8(raw3, zero),
                        _mm_unpacklo_epi8(raw4, zero),
                        _mm_unpacklo_epi8(raw5, zero),
                    );
                    res = _mm_avg_epu8(res, _mm_packus_epi16(vw, vw));
                } else if MODE == 2 || MODE == 4 {
                    let hh = if MODE == 2 { h2 } else { h3 };
                    let hs = _mm_srai_epi16::<5>(_mm_add_epi16(hh, _mm_set1_epi16(16)));
                    res = _mm_avg_epu8(res, _mm_packus_epi16(hs, hs));
                }
                if W == 8 {
                    st8(out, res);
                } else {
                    st4(out, res);
                }
            };

            for out in dh {
                let (h5, raw5) = next_h();
                emit_row(out, h0, h1, h2, h3, h4, h5, raw0, raw1, raw2, raw3, raw4, raw5);
                (h0, h1, h2, h3, h4) = (h1, h2, h3, h4, h5);
                if MODE == 1 || MODE == 3 {
                    (raw0, raw1, raw2, raw3, raw4) = (raw1, raw2, raw3, raw4, raw5);
                }
            }
            let (h5, raw5) = load_h(st);
            emit_row(dt, h0, h1, h2, h3, h4, h5, raw0, raw1, raw2, raw3, raw4, raw5);
            return;
        }

        let mut next_w = || cen_load_row_view::<SW, _>(sh.next().expect("cen_block row"));
        let (mut w0, mut w1, mut w2, mut w3, mut w4) =
            (next_w(), next_w(), next_w(), next_w(), next_w());

        for out in dh {
            let w5 = next_w();
            cen_filter_row!(out, W, SW, MODE, w0, w1, w2, w3, w4, w5);
            (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
        }
        let w5 = cen_load_row_view::<SW, _>(st);
        cen_filter_row!(dt, W, SW, MODE, w0, w1, w2, w3, w4, w5);
    }

    /// Fused `McHorVer11/13/31/33` over one const-shape block: slides the 6-row vertical
    /// window down `sv` while filtering each row of `sh` horizontally and averaging in XMM
    /// registers with no intermediate scratch surface.
    #[target_feature(enable = "ssse3")]
    fn diag_block<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        vx: isize,
        hy: isize,
        _token: Ssse3Token,
    ) {
        const {
            assert!(
                (W == 16 || W == 8 || W == 4) && SW == W + 5 && SH == H + 5 && H >= 1,
                "diag_block only supports luma partition widths 4, 8, and 16"
            );
        };
        debug_assert!((vx == 0 || vx == 1) && (hy == 0 || hy == 1));
        let sh = src.span::<SW, H>(hy, -2);
        let sv = src.span::<W, SH>(-2, vx);
        let mut d = dst.span_mut::<W, H>(0, 0);
        let (Some((mut sh_h, sh_t)), Some((mut sv_h, sv_t)), Some((dh, dt))) = (
            sh.split_views::<SW, H>(),
            sv.split_views::<W, SH>(),
            d.split_rows_mut::<W, H>(),
        ) else {
            diag_narrow::<S, W, SW, H, SH>(src, dst, vx, hy);
            return;
        };

        let zero = _mm_setzero_si128();
        let round16 = _mm_set1_epi16(16);

        let load_ver_view = |row: <S::Span<'_> as BlockRows>::View<'_, W>| -> (__m128i, __m128i) {
            if W == 16 {
                let raw = ld16(&row.sub::<16>(0));
                (_mm_unpacklo_epi8(raw, zero), _mm_unpackhi_epi8(raw, zero))
            } else if W == 8 {
                let raw = ld8(&row.sub::<8>(0));
                (_mm_unpacklo_epi8(raw, zero), zero)
            } else {
                let raw = ld4(&row.sub::<4>(0));
                (_mm_unpacklo_epi8(raw, zero), zero)
            }
        };

        let mut next_ver = || load_ver_view(sv_h.next().expect("diag_block ver row"));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) =
            (next_ver(), next_ver(), next_ver(), next_ver(), next_ver());

        for out in dh {
            let r5 = next_ver();
            let sh_row = sh_h.next().expect("diag_block hor row");
            diag_filter_row!(out, W, SW, r0, r1, r2, r3, r4, r5, sh_row, round16);
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
        let r5 = load_ver_view(sv_t);
        diag_filter_row!(dt, W, SW, r0, r1, r2, r3, r4, r5, sh_t, round16);
    }
}

/// Public safe entry point for center half-pel filter (AVX2/SSSE3 with scalar fallback).
pub fn mc_hor_ver22<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    if width == 16
        && let Some(avx2) = Avx2Token::try_fast_enabled()
    {
        match height {
            16 => {
                cen_block_avx2_16x::<S, 16, 21, 0>(src, dst, avx2);
                return;
            }
            8 => {
                cen_block_avx2_16x::<S, 8, 13, 0>(src, dst, avx2);
                return;
            }
            _ => {}
        }
    }
    if let Some(tok) = Ssse3Token::try_fast_enabled() {
        cen_shaped(Ssse3Leaves(tok), src, dst, width, height)
    } else {
        cen_any_c(src, dst, width, height)
    }
}

// ============================================================================
// Luma Quarter-Pel MC (SSE2 / SSSE3)
// ============================================================================

/// Pure-SSE2 leaf set (with runtime AVX2 dispatch for `ver_block`) used by [`pixel_avg`]
/// and [`mc_hor_ver02`], which never require SSSE3.
#[derive(Copy, Clone)]
struct Sse2Leaves;

impl McLeaves for Sse2Leaves {
    #[inline(always)]
    fn hor<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const AVG: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        ScalarLeaves.hor::<S, W, SW, H, AVG>(src, dst)
    }
    #[inline(always)]
    fn ver<
        S: RefSamples + Copy,
        const W: usize,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        ver_block::<S, W, H, SH, AVG>(src, dst)
    }
    #[inline(always)]
    fn cen<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        ScalarLeaves.cen::<S, W, SW, H, SH>(src, dst)
    }
    #[inline(always)]
    fn avg<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        self,
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
    ) {
        avg_block::<A, B, W, H>(dst, a, b);
    }
    #[inline(always)]
    fn chroma<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
    ) {
        ScalarLeaves.chroma::<S, W, SW, H, SH>(src, dst, w)
    }
}

/// Pure SSE2/SSSE3 leaf set carrying a witnessed [`Ssse3Token`] — `McLeaves` over the
/// non-AVX2 kernels in this file. 16-wide AVX2 dispatch lives once in [`mc_luma_frac_shape`]
/// via [`Avx2Luma16Leaves`], so `Ssse3Leaves` never re-checks `Avx2Token` per arm.
#[derive(Copy, Clone)]
struct Ssse3Leaves(Ssse3Token);

impl McLeaves for Ssse3Leaves {
    const FUSED_QPEL: bool = true;
    #[inline(always)]
    fn hor<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const AVG: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        hor_block::<S, W, SW, H, AVG>(src, dst, self.0)
    }
    #[inline(always)]
    fn ver<
        S: RefSamples + Copy,
        const W: usize,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        ver_block_sse2::<S, W, H, SH, AVG>(src, dst, sse2_token())
    }
    #[inline(always)]
    fn cen<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        cen_block::<S, W, SW, H, SH, 0>(src, dst, self.0)
    }
    #[inline(always)]
    fn cen_qpel<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const MODE: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        cen_block::<S, W, SW, H, SH, MODE>(src, dst, self.0)
    }
    #[inline(always)]
    fn diag_qpel<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const VX: isize,
        const HY: isize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        diag_block::<S, W, SW, H, SH>(src, dst, VX, HY, self.0)
    }
    #[inline(always)]
    fn avg<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        self,
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
    ) {
        avg_block::<A, B, W, H>(dst, a, b);
    }
    #[inline(always)]
    fn chroma<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
        w: &[u8; 4],
    ) {
        chroma_block::<S, W, SW, H, SH, false>(src, dst, w, self.0)
    }
}

/// 16-wide AVX2 luma leaf set (`W == 16 && SW == 21`), routed through
/// [`luma_shaped_frac`] from [`mc_luma_frac_shape`] so AVX2 and SSSE3 share the
/// single 15-arm fractional quarter-pel table in `common::mc`.
#[derive(Copy, Clone)]
struct Avx2Luma16Leaves(Avx2Token);

impl McLeaves for Avx2Luma16Leaves {
    const FUSED_QPEL: bool = true;
    #[inline(always)]
    fn hor<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const AVG: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        hor_block_avx2_16x::<S, H, AVG>(src, dst, self.0)
    }
    #[inline(always)]
    fn ver<
        S: RefSamples + Copy,
        const W: usize,
        const H: usize,
        const SH: usize,
        const AVG: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        ver_lanes_avx2_16x::<S, H, SH, AVG>(src, dst, self.0)
    }
    #[inline(always)]
    fn cen<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        cen_block_avx2_16x::<S, H, SH, 0>(src, dst, self.0)
    }
    #[inline(always)]
    fn cen_qpel<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const MODE: usize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        cen_block_avx2_16x::<S, H, SH, MODE>(src, dst, self.0)
    }
    #[inline(always)]
    fn diag_qpel<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
        const VX: isize,
        const HY: isize,
    >(
        self,
        src: &S,
        dst: &mut PlaneCursorMut<'_>,
    ) {
        diag_block_avx2_16x::<S, H, SH>(src, dst, VX, HY, self.0)
    }
    #[inline(always)]
    fn avg<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        self,
        _dst: &mut PlaneCursorMut<'_>,
        _a: &A,
        _b: &B,
    ) {
        unreachable!("Avx2Luma16Leaves sets FUSED_QPEL = true and overrides cen/diag")
    }
    #[inline(always)]
    fn chroma<
        S: RefSamples + Copy,
        const W: usize,
        const SW: usize,
        const H: usize,
        const SH: usize,
    >(
        self,
        _src: &S,
        _dst: &mut PlaneCursorMut<'_>,
        _w: &[u8; 4],
    ) {
        unreachable!("Avx2Luma16Leaves is luma-only")
    }
}

/// Public safe entry point for luma quarter-pel MC (AVX2/SSSE3 with scalar fallback).
#[inline(always)]
pub fn mc_luma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if ((mv_x | mv_y) & 0x03) == 0 {
        match (width, height) {
            (16, 16) => copy_block::<16, 16, S>(src, dst),
            (16, 8) => copy_block::<16, 8, S>(src, dst),
            (8, 16) => copy_block::<8, 16, S>(src, dst),
            (8, 8) => copy_block::<8, 8, S>(src, dst),
            (8, 4) => copy_block::<8, 4, S>(src, dst),
            (4, 8) => copy_block::<4, 8, S>(src, dst),
            (4, 4) => copy_block::<4, 4, S>(src, dst),
            _ => mc_copy(src, dst, width, height),
        }
        return;
    }
    mc_luma_frac(src, dst, mv_x, mv_y, width, height)
}

#[inline(never)]
fn mc_luma_frac_shape<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SW: usize,
    const SH: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    if W == 16
        && SW == 21
        && let Some(avx2) = Avx2Token::try_fast_enabled()
    {
        luma_shaped_frac::<Avx2Luma16Leaves, S, W, SW, H, SH>(
            Avx2Luma16Leaves(avx2),
            src,
            dst,
            mv_x,
            mv_y,
        );
        return;
    }
    let Some(tok) = Ssse3Token::try_fast_enabled() else {
        luma_any(src, dst, mv_x, mv_y, W, H);
        return;
    };
    luma_shaped_frac::<Ssse3Leaves, S, W, SW, H, SH>(Ssse3Leaves(tok), src, dst, mv_x, mv_y);
}

/// Const-shape luma quarter-pel MC entry point used by decoder inter-prediction.
///
/// Full-pel (`(mv_x | mv_y) & 3 == 0`) executes `copy_block` inline; fractional
/// MVs jump to one compact per-shape tail-call dispatcher (`mc_luma_frac_shape`).
#[inline(always)]
pub fn mc_luma_const<const W: usize, const H: usize, S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    if ((mv_x | mv_y) & 0x03) == 0 {
        copy_block::<W, H, S>(src, dst);
        return;
    }
    mc_luma_frac(src, dst, mv_x, mv_y, W, H);
}

#[inline(always)]
fn mc_luma_frac<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    match (width, height) {
        (16, 16) => mc_luma_frac_shape::<S, 16, 16, 21, 21>(src, dst, mv_x, mv_y),
        (16, 8) => mc_luma_frac_shape::<S, 16, 8, 21, 13>(src, dst, mv_x, mv_y),
        (8, 16) => mc_luma_frac_shape::<S, 8, 16, 13, 21>(src, dst, mv_x, mv_y),
        (8, 8) => mc_luma_frac_shape::<S, 8, 8, 13, 13>(src, dst, mv_x, mv_y),
        (8, 4) => mc_luma_frac_shape::<S, 8, 4, 13, 9>(src, dst, mv_x, mv_y),
        (4, 8) => mc_luma_frac_shape::<S, 4, 8, 9, 13>(src, dst, mv_x, mv_y),
        (4, 4) => mc_luma_frac_shape::<S, 4, 4, 9, 9>(src, dst, mv_x, mv_y),
        _ => {
            note_runtime_shape();
            luma_any(src, dst, mv_x, mv_y, width, height);
        }
    }
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn prefetch_rows_sse2<const ROWS: usize>(
        buf: &[u8],
        offset: usize,
        stride: usize,
        _token: Sse2Token,
    ) {
        if ROWS == 0 || offset >= buf.len() {
            return;
        }
        if ROWS > 1
            && (stride > usize::MAX / (ROWS - 1).max(1)
                || (ROWS - 1) * stride > buf.len() - 1 - offset)
        {
            return;
        }
        let base = buf.as_ptr().wrapping_add(offset);
        for r in 0..ROWS {
            _mm_prefetch(base.wrapping_add(r * stride).cast(), _MM_HINT_T0);
        }
    }
}

/// Whether [`prefetch_rows`] emits hardware prefetch instructions on this target.
pub const HAS_PREFETCH: bool = true;

/// Hints the CPU to prefetch `ROWS` cache lines starting at `buf[offset]` with
/// row step `stride` into L1/L2 cache (`T0`). Silently no-ops if out of bounds.
#[inline(always)]
pub fn prefetch_rows<const ROWS: usize>(buf: &[u8], offset: usize, stride: usize) {
    prefetch_rows_sse2::<ROWS>(buf, offset, stride, sse2_token());
}

// ============================================================================
// Unit Tests: Differential Parity Against Scalar Kernels
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::plane::PlaneCursor;
    // These MUST be the `_c` scalar kernels, not the same-named dispatchers, which
    // route to the very SSE2 kernels under test.
    use crate::common::mc::McLeaves;
    use crate::common::mc::{
        bi_weight_in_place_c as scalar_bi_weight_in_place,
        mc_chroma_avg_c as scalar_mc_chroma_avg, mc_chroma_with_frag_mv,
        mc_hor_ver02_c as scalar_hor_ver02, mc_hor_ver20_c as scalar_hor_ver20,
        mc_hor_ver22_c as scalar_hor_ver22, mc_luma_c as scalar_luma, mc_luma_with,
        pixel_avg_c as scalar_pixel_avg, pixel_avg_in_place_c as scalar_pixel_avg_in_place,
        weight_in_place_c as scalar_weight_in_place,
    };

    const STRIDE: usize = 64;
    const ROWS: usize = 64;

    fn filled_plane() -> Vec<u8> {
        crate::simd::detect_cpu_features();
        let mut v = vec![0u8; STRIDE * ROWS];
        let mut s: u32 = 0xdead_beef;
        for b in v.iter_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *b = (s >> 16) as u8;
        }
        v
    }

    #[test]
    fn test_pixel_avg_parity() {
        let a = filled_plane();
        let mut b = a.clone();
        for x in b.iter_mut() {
            *x = x.wrapping_add(42);
        }

        let ca = PlaneCursor::new(&a, 10 * STRIDE + 8, STRIDE);
        let cb = PlaneCursor::new(&b, 12 * STRIDE + 8, STRIDE);

        for (w, h) in [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (17, 16),
            (9, 8),
            (5, 4),
            (2, 2),
        ] {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, 10 * STRIDE + 8, STRIDE);
            scalar_pixel_avg(&mut cur_scalar, &ca, &cb, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, 10 * STRIDE + 8, STRIDE);
            pixel_avg(&mut cur_simd, &ca, &cb, w, h);

            assert_eq!(dst_scalar, dst_simd, "pixel_avg mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_chroma_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)];

        for &(w, h) in &shapes {
            for dy in 0..8i16 {
                for dx in 0..8i16 {
                    let mut dst_scalar = vec![0u8; STRIDE * ROWS];
                    let mut dst_simd = vec![0u8; STRIDE * ROWS];

                    let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
                    if (dx & 7) == 0 && (dy & 7) == 0 {
                        mc_copy(&src, &mut cur_scalar, w, h);
                    } else {
                        mc_chroma_with_frag_mv(&src, &mut cur_scalar, dx, dy, w, h);
                    }

                    let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
                    mc_chroma(&src, &mut cur_simd, dx, dy, w, h);

                    assert_eq!(
                        dst_scalar, dst_simd,
                        "mc_chroma mismatch at {w}x{h} with mv=({dx}, {dy})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_mc_hor_ver20_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (17, 16),
            (17, 8),
            (9, 16),
            (9, 8),
            // Outside the const tables, so these drive the run-time fallback.
            (5, 8),
            (5, 4),
            (17, 17),
        ];

        for &(w, h) in &shapes {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
            scalar_hor_ver20(&src, &mut cur_scalar, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
            mc_hor_ver20(&src, &mut cur_simd, w, h);

            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver20 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_hor_ver02_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (16, 17),
            (16, 9),
            (8, 17),
            (8, 9),
            // Outside the const tables, so these drive the run-time fallback.
            (8, 5),
            (4, 5),
            (17, 17),
        ];

        for &(w, h) in &shapes {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
            scalar_hor_ver02(&src, &mut cur_scalar, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
            mc_hor_ver02(&src, &mut cur_simd, w, h);

            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver02 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_hor_ver22_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [
            (16, 16),
            (16, 8),
            (8, 16),
            (8, 8),
            (8, 4),
            (4, 8),
            (4, 4),
            (17, 17),
            (17, 9),
            (9, 17),
            (9, 9),
            // Outside the const tables, so these drive the run-time fallback.
            (9, 5),
            (5, 5),
            (17, 16),
        ];

        for &(w, h) in &shapes {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];

            let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
            scalar_hor_ver22(&src, &mut cur_scalar, w, h);

            let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
            mc_hor_ver22(&src, &mut cur_simd, w, h);

            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver22 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_luma_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        let shapes = [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)];

        for &(w, h) in &shapes {
            for qy in 0..4i16 {
                for qx in 0..4i16 {
                    let mut dst_scalar = vec![0u8; STRIDE * ROWS];
                    let mut dst_simd = vec![0u8; STRIDE * ROWS];

                    let mut cur_scalar = PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE);
                    scalar_luma(&src, &mut cur_scalar, qx, qy, w, h);

                    let mut cur_simd = PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE);
                    mc_luma(&src, &mut cur_simd, qx, qy, w, h);

                    assert_eq!(
                        dst_scalar, dst_simd,
                        "mc_luma mismatch at {w}x{h} with qpos=({qx}, {qy})"
                    );

                    // Also exercise const-shape dispatch (`mc_luma_const`) and, on 16-wide
                    // shapes, the direct SSSE3 fallback path so AVX2 hosts verify both.
                    let mut dst_const = vec![0u8; STRIDE * ROWS];
                    let mut cur_const = PlaneCursorMut::new(&mut dst_const, dst_c, STRIDE);
                    match (w, h) {
                        (16, 16) => mc_luma_const::<16, 16, _>(&src, &mut cur_const, qx, qy),
                        (16, 8) => mc_luma_const::<16, 8, _>(&src, &mut cur_const, qx, qy),
                        (8, 16) => mc_luma_const::<8, 16, _>(&src, &mut cur_const, qx, qy),
                        (8, 8) => mc_luma_const::<8, 8, _>(&src, &mut cur_const, qx, qy),
                        (8, 4) => mc_luma_const::<8, 4, _>(&src, &mut cur_const, qx, qy),
                        (4, 8) => mc_luma_const::<4, 8, _>(&src, &mut cur_const, qx, qy),
                        (4, 4) => mc_luma_const::<4, 4, _>(&src, &mut cur_const, qx, qy),
                        _ => unreachable!(),
                    }
                    assert_eq!(
                        dst_scalar, dst_const,
                        "mc_luma_const mismatch at {w}x{h} with qpos=({qx}, {qy})"
                    );

                    if w == 16
                        && (qx | qy) != 0
                        && let Some(tok) = Ssse3Token::try_fast_enabled()
                    {
                        let mut dst_ssse3 = vec![0u8; STRIDE * ROWS];
                        let mut cur_ssse3 = PlaneCursorMut::new(&mut dst_ssse3, dst_c, STRIDE);
                        if h == 16 {
                            luma_shaped_frac::<Ssse3Leaves, _, 16, 21, 16, 21>(
                                Ssse3Leaves(tok),
                                &src,
                                &mut cur_ssse3,
                                qx,
                                qy,
                            );
                        } else {
                            luma_shaped_frac::<Ssse3Leaves, _, 16, 21, 8, 13>(
                                Ssse3Leaves(tok),
                                &src,
                                &mut cur_ssse3,
                                qx,
                                qy,
                            );
                        }
                        assert_eq!(
                            dst_scalar, dst_ssse3,
                            "Ssse3Leaves luma_shaped_frac fallback mismatch at {w}x{h} with qpos=({qx}, {qy})"
                        );
                    }
                }
            }
        }
    }
    /// Parity over all motion-compensation, half-pel refinement (`kiW + 1` by
    /// `kiH + 1`), and quarter-pel `pixel_avg` shapes.
    #[test]
    fn mc_parity_for_refinement_and_avg_shapes() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let mut want = vec![0u8; STRIDE * ROWS];
        let mut got = vec![0u8; STRIDE * ROWS];
        macro_rules! pair {
            ($scalar:expr, $simd:expr) => {{
                want.iter_mut().for_each(|b| *b = 0);
                got.iter_mut().for_each(|b| *b = 0);
                {
                    let src = PlaneCursor::new(&base, src_c, STRIDE);
                    let mut d = PlaneCursorMut::new(&mut want, dst_c, STRIDE);
                    #[allow(clippy::redundant_closure_call)]
                    ($scalar)(&src, &mut d);
                }
                {
                    let src = PlaneCursor::new(&base, src_c, STRIDE);
                    let mut d = PlaneCursorMut::new(&mut got, dst_c, STRIDE);
                    #[allow(clippy::redundant_closure_call)]
                    ($simd)(&src, &mut d);
                }
                assert_eq!(want, got);
            }};
        }
        for (qx, qy) in [
            (0i16, 0i16),
            (1, 0),
            (2, 0),
            (3, 0),
            (0, 1),
            (0, 2),
            (0, 3),
            (1, 1),
            (2, 2),
            (3, 3),
        ] {
            for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
                pair!(
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_luma(
                        s, d, qx, qy, w, h
                    ),
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_luma(s, d, qx, qy, w, h)
                );
            }
        }
        for (w, h) in [(17, 16), (17, 8), (9, 16), (9, 8)] {
            pair!(
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_hor_ver20(s, d, w, h),
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_hor_ver20(s, d, w, h)
            );
        }
        for (w, h) in [(16, 17), (16, 9), (8, 17), (8, 9)] {
            pair!(
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_hor_ver02(s, d, w, h),
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_hor_ver02(s, d, w, h)
            );
        }
        for (w, h) in [(17, 17), (17, 9), (9, 17), (9, 9)] {
            pair!(
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| scalar_hor_ver22(s, d, w, h),
                |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_hor_ver22(s, d, w, h)
            );
        }
        for (w, h) in [(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)] {
            for (mx, my) in [(0i16, 0i16), (3, 5), (1, 0), (0, 7)] {
                pair!(
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| {
                        if (mx & 7) == 0 && (my & 7) == 0 {
                            mc_copy(s, d, w, h)
                        } else {
                            mc_chroma_with_frag_mv(s, d, mx, my, w, h)
                        }
                    },
                    |s: &PlaneCursor<'_>, d: &mut PlaneCursorMut<'_>| mc_chroma(s, d, mx, my, w, h)
                );
            }
        }
        for (w, h) in [(16, 16), (16, 8), (8, 16), (8, 8)] {
            let a = filled_plane();
            want.iter_mut().for_each(|b| *b = 0);
            got.iter_mut().for_each(|b| *b = 0);
            {
                let ca = PlaneCursor::new(&a, src_c, STRIDE);
                let cb = PlaneCursor::new(&base, src_c, STRIDE);
                scalar_pixel_avg(
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    &ca,
                    &cb,
                    w,
                    h,
                );
            }
            {
                let ca = PlaneCursor::new(&a, src_c, STRIDE);
                let cb = PlaneCursor::new(&base, src_c, STRIDE);
                pixel_avg(
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    &ca,
                    &cb,
                    w,
                    h,
                );
            }
            assert_eq!(want, got, "pixel_avg at {w}x{h}");
        }
    }

    /// The `_AVERAGE_WITH_` forms of the two direct filters agree with the composites
    /// they would replace at quarter-pel `(1, 0)`, `(3, 0)`, `(0, 1)` and `(0, 3)`: the
    /// fused form is a rounded average against one of the filter's own taps, which is
    /// what the composite computes with an averaging pass.
    #[test]
    fn the_fused_quarter_pel_arms_agree_with_the_composites() {
        let base = filled_plane();
        let src = PlaneCursor::new(&base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;
        for (qx, qy, avg) in [(1i16, 0i16, 2usize), (3, 0, 3), (0, 1, 2), (0, 3, 3)] {
            let mut want = vec![0u8; STRIDE * ROWS];
            let mut got = vec![0u8; STRIDE * ROWS];
            mc_luma(
                &src,
                &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                qx,
                qy,
                16,
                16,
            );
            {
                let mut d = PlaneCursorMut::new(&mut got, dst_c, STRIDE);
                match avg {
                    2 if qy == 0 => {
                        let Some(tok) = Ssse3Token::try_new() else {
                            continue;
                        };
                        Ssse3Leaves(tok).hor::<_, 16, 21, 16, 2>(&src, &mut d);
                    }
                    3 if qy == 0 => {
                        let Some(tok) = Ssse3Token::try_new() else {
                            continue;
                        };
                        Ssse3Leaves(tok).hor::<_, 16, 21, 16, 3>(&src, &mut d);
                    }
                    2 => Sse2Leaves.ver::<_, 16, 16, 21, 2>(&src, &mut d),
                    _ => Sse2Leaves.ver::<_, 16, 16, 21, 3>(&src, &mut d),
                }
            }
            assert_eq!(
                want, got,
                "fused quarter-pel ({qx}, {qy}) differs from the composite"
            );
        }
    }

    simd_entry! {
        #[target_feature(enable = "ssse3")]
        fn call_cen_narrow<
            S: RefSamples + Copy,
            const W: usize,
            const SW: usize,
            const H: usize,
            const SH: usize,
            const MODE: usize,
        >(
            src: &S,
            dst: &mut PlaneCursorMut<'_>,
            _token: Ssse3Token,
        ) {
            cen_narrow::<S, W, SW, H, SH, MODE>(src, dst);
        }

        #[target_feature(enable = "ssse3")]
        fn call_diag_narrow<
            S: RefSamples + Copy,
            const W: usize,
            const SW: usize,
            const H: usize,
            const SH: usize,
            const VX: isize,
            const HY: isize,
        >(
            src: &S,
            dst: &mut PlaneCursorMut<'_>,
            _token: Ssse3Token,
        ) {
            diag_narrow::<S, W, SW, H, SH>(src, dst, VX, HY);
        }
    }

    /// Exercises `cen_narrow` and `diag_narrow` both directly (at normal destination
    /// stride so no output row overlaps another) and through the `split_views == None`
    /// fallback arms when the source cursor stride is narrower than `SW`.
    #[test]
    fn test_cen_and_diag_narrow_parity() {
        let Some(tok) = Ssse3Token::try_new() else {
            return;
        };
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;

        macro_rules! check_cen0 {
            ($W:literal, $SW:literal, $H:literal, $SH:literal) => {{
                let src = PlaneCursor::new(&base, src_c, STRIDE);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_hor_ver22(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    $W,
                    $H,
                );
                call_cen_narrow::<_, $W, $SW, $H, $SH, 0>(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    tok,
                );
                assert_eq!(want, got, "cen_narrow MODE=0 mismatch at {}x{}", $W, $H);
            }};
        }
        check_cen0!(16, 21, 16, 21);
        check_cen0!(17, 22, 9, 14);
        check_cen0!(9, 14, 17, 22);
        check_cen0!(8, 13, 8, 13);
        check_cen0!(5, 10, 4, 9);
        check_cen0!(4, 9, 4, 9);
        check_cen0!(2, 7, 4, 9);

        macro_rules! check_cen_qpel {
            ($W:literal, $SW:literal, $H:literal, $SH:literal, $MODE:literal, $qx:expr, $qy:expr) => {{
                let src = PlaneCursor::new(&base, src_c, STRIDE);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    $qx,
                    $qy,
                    $W,
                    $H,
                );
                call_cen_narrow::<_, $W, $SW, $H, $SH, $MODE>(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    tok,
                );
                assert_eq!(
                    want, got,
                    "cen_narrow MODE={} mismatch at {}x{}",
                    $MODE, $W, $H
                );
            }};
        }
        macro_rules! check_diag_qpel {
            ($W:literal, $SW:literal, $H:literal, $SH:literal, $VX:literal, $HY:literal, $qx:expr, $qy:expr) => {{
                let src = PlaneCursor::new(&base, src_c, STRIDE);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    $qx,
                    $qy,
                    $W,
                    $H,
                );
                call_diag_narrow::<_, $W, $SW, $H, $SH, $VX, $HY>(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    tok,
                );
                assert_eq!(
                    want, got,
                    "diag_narrow VX={} HY={} mismatch at {}x{}",
                    $VX, $HY, $W, $H
                );
            }};
        }
        macro_rules! check_all_qpel_modes {
            ($W:literal, $SW:literal, $H:literal, $SH:literal) => {{
                check_cen_qpel!($W, $SW, $H, $SH, 1, 1, 2);
                check_cen_qpel!($W, $SW, $H, $SH, 2, 2, 1);
                check_cen_qpel!($W, $SW, $H, $SH, 3, 3, 2);
                check_cen_qpel!($W, $SW, $H, $SH, 4, 2, 3);
                check_diag_qpel!($W, $SW, $H, $SH, 0, 0, 1, 1);
                check_diag_qpel!($W, $SW, $H, $SH, 0, 1, 1, 3);
                check_diag_qpel!($W, $SW, $H, $SH, 1, 0, 3, 1);
                check_diag_qpel!($W, $SW, $H, $SH, 1, 1, 3, 3);
            }};
        }
        check_all_qpel_modes!(16, 21, 8, 13);
        check_all_qpel_modes!(8, 13, 8, 13);
        check_all_qpel_modes!(4, 9, 8, 13);

        // Drive the `split_views == None` branches through the public entry points:
        // `src_stride = 3` forces every `split_views` (`W >= 4`, `SW >= 9`) to `None`;
        // `src_stride = 16` splits `sv` (`W = 16`) as `Some` while `sh` (`SW = 21`) is `None`.
        for src_stride in [3usize, 16] {
            for &(w, h) in &[(16, 16), (16, 8), (8, 8), (4, 4)] {
                for qy in 0..4i16 {
                    for qx in 0..4i16 {
                        let mut want = vec![0u8; STRIDE * ROWS];
                        let mut got_plane = vec![0u8; STRIDE * ROWS];
                        {
                            let src = PlaneCursor::new(&base, src_c, src_stride);
                            scalar_luma(
                                &src,
                                &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                                qx,
                                qy,
                                w,
                                h,
                            );
                            mc_luma(
                                &src,
                                &mut PlaneCursorMut::new(&mut got_plane, dst_c, STRIDE),
                                qx,
                                qy,
                                w,
                                h,
                            );
                        }
                        assert_eq!(
                            want, got_plane,
                            "narrow-stride mc_luma mismatch at {w}x{h} q=({qx},{qy}) stride={src_stride}"
                        );
                    }
                }
            }
            for &(w, h) in &[(17, 17), (17, 9), (9, 17), (9, 9)] {
                let src = PlaneCursor::new(&base, src_c, src_stride);
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got = vec![0u8; STRIDE * ROWS];
                scalar_hor_ver22(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    w,
                    h,
                );
                mc_hor_ver22(
                    &src,
                    &mut PlaneCursorMut::new(&mut got, dst_c, STRIDE),
                    w,
                    h,
                );
                assert_eq!(
                    want, got,
                    "narrow-stride mc_hor_ver22 mismatch at {w}x{h} stride={src_stride}"
                );
            }
        }
    }

    /// Exercises both the SSSE3 leaf set directly (even under `--features scalar`) and
    /// the non-SSSE3 scalar fallback helpers (`hor_any_c`, `cen_any_c`, `chroma_any_c`,
    /// `luma_any`) for exact parity against the reference scalar kernels.
    #[test]
    fn test_ssse3_leaves_and_scalar_fallback_parity() {
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);
        let ssse3 = Ssse3Token::try_new();

        for &(w, h) in &[(16, 16), (8, 8), (4, 4), (17, 16), (9, 8)] {
            let mut want = vec![0u8; STRIDE * ROWS];
            let mut got_fb = vec![0u8; STRIDE * ROWS];
            scalar_hor_ver20(
                &src,
                &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                w,
                h,
            );
            hor_any_c::<_, 0>(
                &src,
                &mut PlaneCursorMut::new(&mut got_fb, dst_c, STRIDE),
                w,
                h,
            );
            assert_eq!(want, got_fb, "hor_any_c fallback mismatch at {w}x{h}");
            if let Some(tok) = ssse3 {
                let mut got_ssse3 = vec![0u8; STRIDE * ROWS];
                hor_shaped::<Ssse3Leaves, _, 0>(
                    Ssse3Leaves(tok),
                    &src,
                    &mut PlaneCursorMut::new(&mut got_ssse3, dst_c, STRIDE),
                    w,
                    h,
                );
                assert_eq!(want, got_ssse3, "Ssse3Leaves hor mismatch at {w}x{h}");
            }
        }

        for &(w, h) in &[(16, 16), (8, 8), (4, 4), (17, 17), (9, 9)] {
            let mut want = vec![0u8; STRIDE * ROWS];
            let mut got_fb = vec![0u8; STRIDE * ROWS];
            scalar_hor_ver22(
                &src,
                &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                w,
                h,
            );
            cen_any_c(
                &src,
                &mut PlaneCursorMut::new(&mut got_fb, dst_c, STRIDE),
                w,
                h,
            );
            assert_eq!(want, got_fb, "cen_any_c fallback mismatch at {w}x{h}");
            if let Some(tok) = ssse3 {
                let mut got_ssse3 = vec![0u8; STRIDE * ROWS];
                cen_shaped(
                    Ssse3Leaves(tok),
                    &src,
                    &mut PlaneCursorMut::new(&mut got_ssse3, dst_c, STRIDE),
                    w,
                    h,
                );
                assert_eq!(want, got_ssse3, "Ssse3Leaves cen mismatch at {w}x{h}");
            }
        }

        for &(w, h) in &[(8, 8), (4, 4), (2, 2)] {
            for (mx, my) in [(3i16, 5i16), (1, 0), (0, 7)] {
                let abcd = &g_kuiABCD[(my & 7) as usize][(mx & 7) as usize];
                let mut want = vec![0u8; STRIDE * ROWS];
                let mut got_fb = vec![0u8; STRIDE * ROWS];
                mc_chroma_with_frag_mv(
                    &src,
                    &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                    mx,
                    my,
                    w,
                    h,
                );
                chroma_any_c(
                    &src,
                    &mut PlaneCursorMut::new(&mut got_fb, dst_c, STRIDE),
                    abcd,
                    w,
                    h,
                );
                assert_eq!(want, got_fb, "chroma_any_c fallback mismatch at {w}x{h}");
                if let Some(tok) = ssse3 {
                    let mut got_ssse3 = vec![0u8; STRIDE * ROWS];
                    chroma_shaped(
                        Ssse3Leaves(tok),
                        &src,
                        &mut PlaneCursorMut::new(&mut got_ssse3, dst_c, STRIDE),
                        abcd,
                        w,
                        h,
                    );
                    assert_eq!(want, got_ssse3, "Ssse3Leaves chroma mismatch at {w}x{h}");
                }
            }
        }

        for &(w, h) in &[(16, 16), (8, 8), (4, 4)] {
            for qy in 0..4i16 {
                for qx in 0..4i16 {
                    let mut want = vec![0u8; STRIDE * ROWS];
                    let mut got_fb = vec![0u8; STRIDE * ROWS];
                    scalar_luma(
                        &src,
                        &mut PlaneCursorMut::new(&mut want, dst_c, STRIDE),
                        qx,
                        qy,
                        w,
                        h,
                    );
                    luma_any(
                        &src,
                        &mut PlaneCursorMut::new(&mut got_fb, dst_c, STRIDE),
                        qx,
                        qy,
                        w,
                        h,
                    );
                    assert_eq!(
                        want, got_fb,
                        "luma_any fallback mismatch at {w}x{h} ({qx},{qy})"
                    );
                    if let Some(tok) = ssse3 {
                        let mut got_ssse3 = vec![0u8; STRIDE * ROWS];
                        mc_luma_with(
                            Ssse3Leaves(tok),
                            &src,
                            &mut PlaneCursorMut::new(&mut got_ssse3, dst_c, STRIDE),
                            qx,
                            qy,
                            w,
                            h,
                        );
                        assert_eq!(
                            want, got_ssse3,
                            "Ssse3Leaves luma mismatch at {w}x{h} ({qx},{qy})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_pixel_avg_in_place_parity() {
        const STRIDE: usize = 32;
        const ROWS: usize = 20;
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u8
        };
        let src_buf: Vec<u8> = (0..STRIDE * ROWS).map(|_| next()).collect();
        let dst_init: Vec<u8> = (0..STRIDE * ROWS).map(|_| next()).collect();

        macro_rules! check_shape {
            ($W:literal, $H:literal, $stride:expr) => {{
                let mut got = dst_init.clone();
                let mut want = dst_init.clone();
                let src_c = PlaneCursor::new(&src_buf, 0, $stride);
                pixel_avg_in_place::<$W, $H>(
                    &mut PlaneCursorMut::new(&mut got, 0, $stride),
                    &src_c,
                );
                scalar_pixel_avg_in_place::<$W, $H, _>(
                    &mut PlaneCursorMut::new(&mut want, 0, $stride),
                    &src_c,
                );
                assert_eq!(want, got, "pixel_avg_in_place mismatch {}x{} stride={}", $W, $H, $stride);
            }};
        }

        for stride in [STRIDE, 3] {
            check_shape!(16, 16, stride);
            check_shape!(16, 8, stride);
            check_shape!(8, 16, stride);
            check_shape!(8, 8, stride);
            check_shape!(8, 4, stride);
            check_shape!(4, 8, stride);
            check_shape!(4, 4, stride);
            check_shape!(4, 2, stride);
            check_shape!(2, 4, stride);
            check_shape!(2, 2, stride);
        }
    }

    #[test]
    fn test_weight_in_place_parity() {
        const STRIDE: usize = 32;
        const ROWS: usize = 20;
        let mut seed = 0x55aa_1357_2468_ace0u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u8
        };
        let mut dst_init: Vec<u8> = (0..STRIDE * ROWS).map(|_| next()).collect();
        // Inject 0 and 255 extremes
        dst_init[0] = 0;
        dst_init[1] = 255;
        dst_init[2] = 1;
        dst_init[3] = 254;

        let cases = [
            (0, 1, 0),
            (0, 0, 128),
            (0, -128, 127),
            (0, 127, -128),
            (1, 3, -5),
            (5, 32, 0),
            (5, 48, 12),
            (5, -64, 100),
            (6, 127, -40),
            (7, -128, 127),
            (7, 128, 10),
        ];

        macro_rules! check_shape {
            ($W:literal, $H:literal, $stride:expr, $ld:expr, $w:expr, $off:expr) => {{
                let mut got = dst_init.clone();
                let mut want = dst_init.clone();
                weight_in_place::<$W, $H>(
                    &mut PlaneCursorMut::new(&mut got, 0, $stride),
                    $ld,
                    $w,
                    $off,
                );
                scalar_weight_in_place::<$W, $H>(
                    &mut PlaneCursorMut::new(&mut want, 0, $stride),
                    $ld,
                    $w,
                    $off,
                );
                assert_eq!(
                    want, got,
                    "weight_in_place mismatch {}x{} stride={} ld={} w={} off={}",
                    $W, $H, $stride, $ld, $w, $off
                );
            }};
        }

        for &(ld, w, off) in &cases {
            for stride in [STRIDE, 3] {
                check_shape!(16, 16, stride, ld, w, off);
                check_shape!(16, 8, stride, ld, w, off);
                check_shape!(8, 16, stride, ld, w, off);
                check_shape!(8, 8, stride, ld, w, off);
                check_shape!(8, 4, stride, ld, w, off);
                check_shape!(4, 8, stride, ld, w, off);
                check_shape!(4, 4, stride, ld, w, off);
                check_shape!(2, 2, stride, ld, w, off);
            }
        }
    }

    #[test]
    fn test_bi_weight_in_place_parity() {
        crate::simd::detect_cpu_features();
        const STRIDE: usize = 32;
        const ROWS: usize = 20;
        let mut seed = 0x9876_5432_10fe_dcba_u64;
        let mut next = || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u8
        };
        let mut src_buf: Vec<u8> = (0..STRIDE * ROWS).map(|_| next()).collect();
        let mut dst_init: Vec<u8> = (0..STRIDE * ROWS).map(|_| next()).collect();
        for (i, &(a, b)) in [(0u8, 0u8), (0, 255), (255, 0), (255, 255), (128, 127)]
            .iter()
            .enumerate()
        {
            dst_init[i] = a;
            src_buf[i] = b;
        }

        let cases = [
            (5, 32, 32, 0),
            (5, 43, 21, 0),
            (5, 21, 43, 0),
            (5, 48, 16, 0),
            (5, 128, -64, 0),
            (5, -64, 128, 0),
            (5, 64, 0, 0),
            (0, 1, 1, 0),
            (0, 127, -128, 50),
            (0, -128, 127, -50),
            (1, 2, 2, -10),
            (4, 24, -8, 15),
            (6, 100, 27, -128),
            (7, 127, 127, 10),   // exceeds i16 sum -> cold scalar fallback
            (7, -128, -128, 10), // exceeds i16 min -> cold scalar fallback
        ];

        macro_rules! check_shape {
            ($W:literal, $H:literal, $stride:expr, $ld:expr, $w0:expr, $w1:expr, $off:expr) => {{
                let mut got = dst_init.clone();
                let mut want = dst_init.clone();
                let src_c = PlaneCursor::new(&src_buf, 0, $stride);
                bi_weight_in_place::<$W, $H>(
                    &mut PlaneCursorMut::new(&mut got, 0, $stride),
                    &src_c,
                    $ld,
                    $w0,
                    $w1,
                    $off,
                );
                scalar_bi_weight_in_place::<$W, $H>(
                    &mut PlaneCursorMut::new(&mut want, 0, $stride),
                    &src_c,
                    $ld,
                    $w0,
                    $w1,
                    $off,
                );
                assert_eq!(
                    want, got,
                    "bi_weight_in_place mismatch {}x{} stride={} ld={} w0={} w1={} off={}",
                    $W, $H, $stride, $ld, $w0, $w1, $off
                );
            }};
        }

        for &(ld, w0, w1, off) in &cases {
            for stride in [STRIDE, 3] {
                check_shape!(16, 16, stride, ld, w0, w1, off);
                check_shape!(16, 8, stride, ld, w0, w1, off);
                check_shape!(8, 16, stride, ld, w0, w1, off);
                check_shape!(8, 8, stride, ld, w0, w1, off);
                check_shape!(8, 4, stride, ld, w0, w1, off);
                check_shape!(4, 8, stride, ld, w0, w1, off);
                check_shape!(4, 4, stride, ld, w0, w1, off);
                check_shape!(4, 2, stride, ld, w0, w1, off);
                check_shape!(2, 4, stride, ld, w0, w1, off);
                check_shape!(2, 2, stride, ld, w0, w1, off);
            }
        }
    }

    #[test]
    fn test_mc_chroma_avg_parity() {
        crate::simd::detect_cpu_features();
        let Some(tok) = Ssse3Token::try_fast_enabled() else {
            return;
        };
        let base = filled_plane();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let src = PlaneCursor::new(&base, src_c, STRIDE);

        macro_rules! check_ssse3_avg {
            ($W:expr, $SW:expr, $H:expr, $SH:expr) => {
                for dy in 0..8i16 {
                    for dx in 0..8i16 {
                        if (dx | dy) == 0 {
                            continue;
                        }
                        let w = &g_kuiABCD[dy as usize][dx as usize];
                        for dst_stride in [STRIDE, 3] {
                            let mut got = base.clone();
                            let mut want = base.clone();
                            let d_off = if dst_stride == STRIDE { dst_c } else { 0 };
                            chroma_block::<_, $W, $SW, $H, $SH, true>(
                                &src,
                                &mut PlaneCursorMut::new(&mut got, d_off, dst_stride),
                                w,
                                tok,
                            );
                            scalar_mc_chroma_avg(
                                &src,
                                &mut PlaneCursorMut::new(&mut want, d_off, dst_stride),
                                dx,
                                dy,
                                $W,
                                $H,
                            );
                            assert_eq!(
                                want, got,
                                "chroma_block<AVG=true> mismatch at {}x{} d=({dx},{dy}) stride={dst_stride}",
                                $W, $H
                            );
                        }
                    }
                }
            };
        }
        check_ssse3_avg!(8, 9, 8, 9);
        check_ssse3_avg!(8, 9, 4, 5);
        check_ssse3_avg!(4, 5, 8, 9);
        check_ssse3_avg!(4, 5, 4, 5);
        check_ssse3_avg!(4, 5, 2, 3);
        check_ssse3_avg!(2, 3, 4, 5);
        check_ssse3_avg!(2, 3, 2, 3);
    }

    #[test]
    fn test_mc_chroma_uv_parity() {
        crate::simd::detect_cpu_features();
        let base_u = filled_plane();
        let base_v: Vec<u8> = base_u.iter().map(|&b| b.wrapping_add(73)).collect();
        let src_c = 10 * STRIDE + 10;
        let dst_c = 20 * STRIDE + 10;
        let su = PlaneCursor::new(&base_u, src_c, STRIDE);
        let sv = PlaneCursor::new(&base_v, src_c, STRIDE);

        macro_rules! check_uv {
            ($W:expr, $H:expr) => {
                for dy in 0..8i16 {
                    for dx in 0..8i16 {
                        for dst_stride in [STRIDE, 3] {
                            let d_off = if dst_stride == STRIDE { dst_c } else { 0 };
                            let (mut got_u, mut got_v) = (base_u.clone(), base_v.clone());
                            let (mut want_u, mut want_v) = (base_u.clone(), base_v.clone());
                            mc_chroma_uv::<$W, $H, _>(
                                &su,
                                &mut PlaneCursorMut::new(&mut got_u, d_off, dst_stride),
                                &sv,
                                &mut PlaneCursorMut::new(&mut got_v, d_off, dst_stride),
                                dx,
                                dy,
                            );
                            if (dx | dy) == 0 {
                                mc_copy(&su, &mut PlaneCursorMut::new(&mut want_u, d_off, dst_stride), $W, $H);
                                mc_copy(&sv, &mut PlaneCursorMut::new(&mut want_v, d_off, dst_stride), $W, $H);
                            } else {
                                mc_chroma_with_frag_mv(&su, &mut PlaneCursorMut::new(&mut want_u, d_off, dst_stride), dx, dy, $W, $H);
                                mc_chroma_with_frag_mv(&sv, &mut PlaneCursorMut::new(&mut want_v, d_off, dst_stride), dx, dy, $W, $H);
                            }
                            assert_eq!(want_u, got_u, "mc_chroma_uv U mismatch {}x{} ({dx},{dy}) s={dst_stride}", $W, $H);
                            assert_eq!(want_v, got_v, "mc_chroma_uv V mismatch {}x{} ({dx},{dy}) s={dst_stride}", $W, $H);

                            let (mut got_au, mut got_av) = (base_u.clone(), base_v.clone());
                            let (mut want_au, mut want_av) = (base_u.clone(), base_v.clone());
                            mc_chroma_uv_avg::<$W, $H, _>(
                                &su,
                                &mut PlaneCursorMut::new(&mut got_au, d_off, dst_stride),
                                &sv,
                                &mut PlaneCursorMut::new(&mut got_av, d_off, dst_stride),
                                dx,
                                dy,
                            );
                            scalar_mc_chroma_avg(&su, &mut PlaneCursorMut::new(&mut want_au, d_off, dst_stride), dx, dy, $W, $H);
                            scalar_mc_chroma_avg(&sv, &mut PlaneCursorMut::new(&mut want_av, d_off, dst_stride), dx, dy, $W, $H);
                            assert_eq!(want_au, got_au, "mc_chroma_uv_avg U mismatch {}x{} ({dx},{dy}) s={dst_stride}", $W, $H);
                            assert_eq!(want_av, got_av, "mc_chroma_uv_avg V mismatch {}x{} ({dx},{dy}) s={dst_stride}", $W, $H);
                        }
                    }
                }
            };
        }
        check_uv!(8, 8);
        check_uv!(8, 4);
        check_uv!(4, 8);
        check_uv!(4, 4);
        check_uv!(4, 2);
        check_uv!(2, 4);
        check_uv!(2, 2);
    }
}
