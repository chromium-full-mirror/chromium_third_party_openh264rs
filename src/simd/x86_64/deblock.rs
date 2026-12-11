// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! x86_64 SSE2 Deblocking Filter Kernels.
//!
//! Accelerated implementations for Luma (Lt4 / Eq4) and Chroma (Lt4 / Eq4, on two
//! planes or on one) boundary filters for both horizontal and vertical edges.

#![deny(unsafe_code)]

use super::arch::*;

use super::lanes::{ld4, ld8, ld8_i16, ld16, lo64, st8, st16, to8};
use super::sse2_token;
use crate::common::deblocking_common::{
    deblock_chroma_eq4_scalar, deblock_chroma_eq42_scalar, deblock_chroma_lt4_scalar,
    deblock_chroma_lt42_scalar, deblock_luma_eq4_scalar, deblock_luma_lt4_scalar,
};
use crate::encoder::encoder_context::SMVUnitXY;
use crate::safe::plane::{BlockRows, PlaneCursorMut, PlaneSpanMut};
use crate::simd::{
    simd_entry,
    tokens::{Avx2Token, Sse2Token, Ssse3Token},
};

// ============================================================================
// Core SSE2 Vectorized Edge Filters
// ============================================================================

/// Packs four signed `tc` lanes into one little-endian `u32` register value.
#[inline(always)]
fn tc_to_u32(tc: &[i8; 4]) -> u32 {
    u32::from_ne_bytes(tc.map(|x| x as u8))
}

/// Returns `true` if every `tc[k] < 0` (all four sign bits set).
#[inline(always)]
fn all_tc_neg_u32(w: u32) -> bool {
    (w & 0x8080_8080) == 0x8080_8080
}

/// Returns `true` if every `tc[k] <= 0` (no lane in `1..=127`).
#[inline(always)]
fn all_tc_non_pos_u32(w: u32) -> bool {
    let pos_bits = ((w & 0x7F7F_7F7F) + 0x7F7F_7F7F) & !w & 0x8080_8080;
    pos_bits == 0
}

/// Returns `true` if any of the four signed `i8` lanes in `tc_w` is `>= 64` (`64..=127`).
/// H.264 Table 8-17 caps `tc0` at 25 (so `tc <= 27`), so compliant streams always stay on
/// the 8-bit 16-lane fast path while synthetic tests with large `tc` fall back cleanly.
#[inline(always)]
fn tc_has_ge64(w: u32) -> bool {
    (((!w) >> 1) & w & 0x4040_4040) != 0
}

#[target_feature(enable = "sse2")]
#[inline]
fn edge_filter_mask_u8(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    alpha: i32,
    beta: i32,
) -> __m128i {
    let a_thr = _mm_set1_epi8((alpha.min(256) - 1) as i8);
    let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
    let abs_p0q0 = _mm_or_si128(_mm_subs_epu8(p0, q0), _mm_subs_epu8(q0, p0));
    let abs_p1p0 = _mm_or_si128(_mm_subs_epu8(p1, p0), _mm_subs_epu8(p0, p1));
    let abs_q1q0 = _mm_or_si128(_mm_subs_epu8(q1, q0), _mm_subs_epu8(q0, q1));
    let fail_a = _mm_subs_epu8(abs_p0q0, a_thr);
    let fail_b = _mm_subs_epu8(_mm_max_epu8(abs_p1p0, abs_q1q0), b_thr);
    _mm_cmpeq_epi8(_mm_or_si128(fail_a, fail_b), _mm_setzero_si128())
}

/// 16-lane 8-bit SSE2 `p1'` / `q1'` filter:
/// `val = (p2 + avg_p0q0) >> 1; out = clamp(val, p1 - tc0, p1 + tc0)`.
/// Inactive lanes carry `tc0 == 0`, leaving `p1` unchanged without blending.
#[target_feature(enable = "sse2")]
#[inline]
fn deblock_luma_q1_u8(
    p2: __m128i,
    p1: __m128i,
    avg_p0q0: __m128i,
    tc0: __m128i,
    pb_1: __m128i,
) -> __m128i {
    let val = _mm_subs_epu8(
        _mm_avg_epu8(p2, avg_p0q0),
        _mm_and_si128(_mm_xor_si128(p2, avg_p0q0), pb_1),
    );
    let lo = _mm_subs_epu8(p1, tc0);
    let hi = _mm_adds_epu8(p1, tc0);
    _mm_min_epu8(_mm_max_epu8(val, lo), hi)
}

/// 16-lane 8-bit SSE2 `p0'`/`q0'` filter (FFmpeg `DEBLOCK_P0_Q0` formulation).
/// Bit-exact for all `u8` inputs and all `tc <= 94`, with inactive lanes carrying `tc == 0`.
#[target_feature(enable = "sse2")]
#[inline]
fn deblock_p0_q0_u8(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    tc: __m128i,
) -> (__m128i, __m128i) {
    let all1 = _mm_set1_epi8(-1);
    let pb_1 = _mm_set1_epi8(1);
    let pb_3f = _mm_set1_epi8(0x3F);
    let pb_a0 = _mm_set1_epi8(0xA0u8 as i8);

    // (p1 - q1 + 256) >> 1
    let m3 = _mm_avg_epu8(p1, _mm_xor_si128(q1, all1));
    // Pure 8-bit form of `pavgb(pavgb(m3, 3), (p0 ^ q0) & 1) - 1`, avoiding
    // LLVM InstCombine widening `_mm_avg_epu8` against known-small operands:
    //   pavgb(pavgb(m3, 3), parity) - 1 == (m3 >> 2) + (((m3 >> 1) | (p0 ^ q0)) & 1)
    let q = _mm_and_si128(_mm_srli_epi16(m3, 2), pb_3f);
    let rp = _mm_and_si128(_mm_or_si128(_mm_srli_epi16(m3, 1), _mm_xor_si128(p0, q0)), pb_1);
    let b_m1 = _mm_add_epi8(q, rp);
    // (q0 - p0 + 256) >> 1
    let m4 = _mm_avg_epu8(_mm_xor_si128(p0, all1), q0);
    // m4 + b_m1 = delta + 0xA0 (saturates at 255 iff delta > 95; bit-exact for tc <= 94)
    let sum = _mm_adds_epu8(b_m1, m4);

    let neg = _mm_min_epu8(_mm_subs_epu8(pb_a0, sum), tc);
    let pos = _mm_min_epu8(_mm_subs_epu8(sum, pb_a0), tc);

    let p0_out = _mm_adds_epu8(_mm_subs_epu8(p0, neg), pos);
    let q0_out = _mm_adds_epu8(_mm_subs_epu8(q0, pos), neg);
    (p0_out, q0_out)
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
#[inline]
fn deblock_luma_lt4_half8(
    p2_16: __m128i,
    p1_16: &mut __m128i,
    p0_16: &mut __m128i,
    q0_16: &mut __m128i,
    q1_16: &mut __m128i,
    q2_16: __m128i,
    beta_vec: __m128i,
    tc0_vec: __m128i,
    mask_filter: __m128i,
) {
    let zero = _mm_setzero_si128();
    let one = _mm_set1_epi16(1);
    let four = _mm_set1_epi16(4);
    let max_u8 = _mm_set1_epi16(255);

    let diff_p2p0 = _mm_max_epi16(_mm_sub_epi16(p2_16, *p0_16), _mm_sub_epi16(*p0_16, p2_16));
    let cond_p2p0 = _mm_and_si128(mask_filter, _mm_cmplt_epi16(diff_p2p0, beta_vec));

    let diff_q2q0 = _mm_max_epi16(_mm_sub_epi16(q2_16, *q0_16), _mm_sub_epi16(*q0_16, q2_16));
    let cond_q2q0 = _mm_and_si128(mask_filter, _mm_cmplt_epi16(diff_q2q0, beta_vec));

    let avg_p0q0 = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(*p0_16, *q0_16), one), 1);

    let t_p1 = _mm_srai_epi16(
        _mm_sub_epi16(_mm_add_epi16(p2_16, avg_p0q0), _mm_slli_epi16(*p1_16, 1)),
        1,
    );
    let neg_tc0 = _mm_sub_epi16(zero, tc0_vec);
    let clip_p1 = _mm_min_epi16(_mm_max_epi16(t_p1, neg_tc0), tc0_vec);
    let new_p1_val = _mm_and_si128(_mm_add_epi16(*p1_16, clip_p1), _mm_set1_epi16(0x00FF));
    let p1_out = _mm_or_si128(
        _mm_and_si128(cond_p2p0, new_p1_val),
        _mm_andnot_si128(cond_p2p0, *p1_16),
    );

    let t_q1 = _mm_srai_epi16(
        _mm_sub_epi16(_mm_add_epi16(q2_16, avg_p0q0), _mm_slli_epi16(*q1_16, 1)),
        1,
    );
    let clip_q1 = _mm_min_epi16(_mm_max_epi16(t_q1, neg_tc0), tc0_vec);
    let new_q1_val = _mm_and_si128(_mm_add_epi16(*q1_16, clip_q1), _mm_set1_epi16(0x00FF));
    let q1_out = _mm_or_si128(
        _mm_and_si128(cond_q2q0, new_q1_val),
        _mm_andnot_si128(cond_q2q0, *q1_16),
    );

    let tc_i = _mm_sub_epi16(_mm_sub_epi16(tc0_vec, cond_p2p0), cond_q2q0);
    let neg_tc_i = _mm_sub_epi16(zero, tc_i);

    let diff_q0p0_x4 = _mm_slli_epi16(_mm_sub_epi16(*q0_16, *p0_16), 2);
    let diff_p1q1 = _mm_sub_epi16(*p1_16, *q1_16);
    let t_deta = _mm_srai_epi16(
        _mm_add_epi16(_mm_add_epi16(diff_q0p0_x4, diff_p1q1), four),
        3,
    );
    let deta = _mm_min_epi16(_mm_max_epi16(t_deta, neg_tc_i), tc_i);

    let p0_cand = _mm_max_epi16(_mm_min_epi16(_mm_add_epi16(*p0_16, deta), max_u8), zero);
    *p0_16 = _mm_or_si128(
        _mm_and_si128(mask_filter, p0_cand),
        _mm_andnot_si128(mask_filter, *p0_16),
    );

    let q0_cand = _mm_max_epi16(_mm_min_epi16(_mm_sub_epi16(*q0_16, deta), max_u8), zero);
    *q0_16 = _mm_or_si128(
        _mm_and_si128(mask_filter, q0_cand),
        _mm_andnot_si128(mask_filter, *q0_16),
    );
    *p1_16 = p1_out;
    *q1_16 = q1_out;
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
fn deblock_luma_lt4_large_tc(
    p2: __m128i,
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    q2: __m128i,
    beta: i32,
    tc_x4: __m128i,
    tc_sign: __m128i,
    active: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let zero = _mm_setzero_si128();
    let beta_vec = _mm_set1_epi16(beta as i16);

    let mut p1_lo = _mm_unpacklo_epi8(p1, zero);
    let mut p0_lo = _mm_unpacklo_epi8(p0, zero);
    let mut q0_lo = _mm_unpacklo_epi8(q0, zero);
    let mut q1_lo = _mm_unpacklo_epi8(q1, zero);
    let tc_lo = _mm_unpacklo_epi8(tc_x4, tc_sign);
    deblock_luma_lt4_half8(
        _mm_unpacklo_epi8(p2, zero),
        &mut p1_lo,
        &mut p0_lo,
        &mut q0_lo,
        &mut q1_lo,
        _mm_unpacklo_epi8(q2, zero),
        beta_vec,
        tc_lo,
        _mm_unpacklo_epi8(active, active),
    );

    let mut p1_hi = _mm_unpackhi_epi8(p1, zero);
    let mut p0_hi = _mm_unpackhi_epi8(p0, zero);
    let mut q0_hi = _mm_unpackhi_epi8(q0, zero);
    let mut q1_hi = _mm_unpackhi_epi8(q1, zero);
    let tc_hi = _mm_unpackhi_epi8(tc_x4, tc_sign);
    deblock_luma_lt4_half8(
        _mm_unpackhi_epi8(p2, zero),
        &mut p1_hi,
        &mut p0_hi,
        &mut q0_hi,
        &mut q1_hi,
        _mm_unpackhi_epi8(q2, zero),
        beta_vec,
        tc_hi,
        _mm_unpackhi_epi8(active, active),
    );

    (
        _mm_packus_epi16(p1_lo, p1_hi),
        _mm_packus_epi16(p0_lo, p0_hi),
        _mm_packus_epi16(q0_lo, q0_hi),
        _mm_packus_epi16(q1_lo, q1_hi),
    )
}

/// Expanded inline into `_h` and `_v` because Rust rejects `#[inline(always)]` on
/// `#[target_feature]` functions, and LLVM otherwise outlines the 16-lane wrapper with
/// stack spills for all vector taps.
macro_rules! deblock_luma_lt4_vec {
    ($p2:expr, $p1:ident, $p0:ident, $q0:ident, $q1:ident, $q2:expr, $alpha:expr, $beta:expr, $tc:expr) => {{
        let (alpha, beta, tc_w): (i32, i32, u32) = ($alpha, $beta, $tc);
        let zero = _mm_setzero_si128();
        let tc_bytes = _mm_cvtsi32_si128(tc_w as i32);
        let tc_x2 = _mm_unpacklo_epi8(tc_bytes, tc_bytes);
        let tc_x4 = _mm_unpacklo_epi16(tc_x2, tc_x2);
        let tc_sign = _mm_cmpgt_epi8(zero, tc_x4);
        let pass = edge_filter_mask_u8($p1, $p0, $q0, $q1, alpha, beta);
        let active = _mm_andnot_si128(tc_sign, pass);
        if _mm_movemask_epi8(active) == 0 {
            false
        } else {
            let (p2, q2) = ($p2, $q2);
            if !tc_has_ge64(tc_w) {
                let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
                let abs_p2p0 = _mm_or_si128(_mm_subs_epu8(p2, $p0), _mm_subs_epu8($p0, p2));
                let cond_p2 =
                    _mm_and_si128(active, _mm_cmpeq_epi8(_mm_subs_epu8(abs_p2p0, b_thr), zero));
                let abs_q2q0 = _mm_or_si128(_mm_subs_epu8(q2, $q0), _mm_subs_epu8($q0, q2));
                let cond_q2 =
                    _mm_and_si128(active, _mm_cmpeq_epi8(_mm_subs_epu8(abs_q2q0, b_thr), zero));

                let tc_p1 = _mm_and_si128(tc_x4, cond_p2);
                let tc_q1 = _mm_and_si128(tc_x4, cond_q2);
                let tc_i = _mm_and_si128(_mm_sub_epi8(_mm_sub_epi8(tc_x4, cond_p2), cond_q2), active);

                let pb_1 = _mm_set1_epi8(1);
                let avg_p0q0 = _mm_avg_epu8($p0, $q0);
                let p1_new = deblock_luma_q1_u8(p2, $p1, avg_p0q0, tc_p1, pb_1);
                let q1_new = deblock_luma_q1_u8(q2, $q1, avg_p0q0, tc_q1, pb_1);
                let (p0_new, q0_new) = deblock_p0_q0_u8($p1, $p0, $q0, $q1, tc_i);
                $p1 = p1_new;
                $q1 = q1_new;
                $p0 = p0_new;
                $q0 = q0_new;
            } else {
                let (p1_new, p0_new, q0_new, q1_new) = deblock_luma_lt4_large_tc(
                    p2, $p1, $p0, $q0, $q1, q2, beta, tc_x4, tc_sign, active,
                );
                $p1 = p1_new;
                $p0 = p0_new;
                $q0 = q0_new;
                $q1 = q1_new;
            }
            true
        }
    }};
}

#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "sse2")]
#[inline]
fn deblock_luma_eq4_half8(
    p3_16: __m128i,
    p2_16: &mut __m128i,
    p1_16: &mut __m128i,
    p0_16: &mut __m128i,
    q0_16: &mut __m128i,
    q1_16: &mut __m128i,
    q2_16: &mut __m128i,
    q3_16: __m128i,
    beta_vec: __m128i,
    cond_small: __m128i,
    mask_filter: __m128i,
) {
    let two = _mm_set1_epi16(2);
    let four = _mm_set1_epi16(4);

    let diff_p2p0 = _mm_max_epi16(_mm_sub_epi16(*p2_16, *p0_16), _mm_sub_epi16(*p0_16, *p2_16));
    let cond_p2p0 = _mm_and_si128(cond_small, _mm_cmplt_epi16(diff_p2p0, beta_vec));

    let diff_q2q0 = _mm_max_epi16(_mm_sub_epi16(*q2_16, *q0_16), _mm_sub_epi16(*q0_16, *q2_16));
    let cond_q2q0 = _mm_and_si128(cond_small, _mm_cmplt_epi16(diff_q2q0, beta_vec));

    let p0_default = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(_mm_slli_epi16(*p1_16, 1), _mm_add_epi16(*p0_16, *q1_16)),
            two,
        ),
        2,
    );
    let q0_default = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(_mm_slli_epi16(*q1_16, 1), _mm_add_epi16(*q0_16, *p1_16)),
            two,
        ),
        2,
    );

    let p0_p2p0 = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    *p2_16,
                    _mm_slli_epi16(_mm_add_epi16(*p1_16, _mm_add_epi16(*p0_16, *q0_16)), 1),
                ),
                *q1_16,
            ),
            four,
        ),
        3,
    );
    let p1_p2p0 = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(*p2_16, *p1_16), _mm_add_epi16(*p0_16, *q0_16)),
            two,
        ),
        2,
    );
    let p2_p2p0 = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_slli_epi16(p3_16, 1),
                    _mm_add_epi16(_mm_slli_epi16(*p2_16, 1), *p2_16),
                ),
                _mm_add_epi16(_mm_add_epi16(*p1_16, *p0_16), *q0_16),
            ),
            four,
        ),
        3,
    );

    let q0_q2q0 = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    *p1_16,
                    _mm_slli_epi16(_mm_add_epi16(*p0_16, _mm_add_epi16(*q0_16, *q1_16)), 1),
                ),
                *q2_16,
            ),
            four,
        ),
        3,
    );
    let q1_q2q0 = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(_mm_add_epi16(*p0_16, *q0_16), _mm_add_epi16(*q1_16, *q2_16)),
            two,
        ),
        2,
    );
    let q2_q2q0 = _mm_srai_epi16(
        _mm_add_epi16(
            _mm_add_epi16(
                _mm_add_epi16(
                    _mm_slli_epi16(q3_16, 1),
                    _mm_add_epi16(_mm_slli_epi16(*q2_16, 1), *q2_16),
                ),
                _mm_add_epi16(_mm_add_epi16(*q1_16, *q0_16), *p0_16),
            ),
            four,
        ),
        3,
    );

    let p0_cand = _mm_or_si128(
        _mm_and_si128(cond_p2p0, p0_p2p0),
        _mm_andnot_si128(cond_p2p0, p0_default),
    );
    let p0_out = _mm_or_si128(
        _mm_and_si128(mask_filter, p0_cand),
        _mm_andnot_si128(mask_filter, *p0_16),
    );
    let p1_out = _mm_or_si128(
        _mm_and_si128(cond_p2p0, p1_p2p0),
        _mm_andnot_si128(cond_p2p0, *p1_16),
    );
    let p2_out = _mm_or_si128(
        _mm_and_si128(cond_p2p0, p2_p2p0),
        _mm_andnot_si128(cond_p2p0, *p2_16),
    );

    let q0_cand = _mm_or_si128(
        _mm_and_si128(cond_q2q0, q0_q2q0),
        _mm_andnot_si128(cond_q2q0, q0_default),
    );
    let q0_out = _mm_or_si128(
        _mm_and_si128(mask_filter, q0_cand),
        _mm_andnot_si128(mask_filter, *q0_16),
    );
    let q1_out = _mm_or_si128(
        _mm_and_si128(cond_q2q0, q1_q2q0),
        _mm_andnot_si128(cond_q2q0, *q1_16),
    );
    let q2_out = _mm_or_si128(
        _mm_and_si128(cond_q2q0, q2_q2q0),
        _mm_andnot_si128(cond_q2q0, *q2_16),
    );

    *p2_16 = p2_out;
    *p1_16 = p1_out;
    *p0_16 = p0_out;
    *q0_16 = q0_out;
    *q1_16 = q1_out;
    *q2_16 = q2_out;
}

/// Expanded inline into `_h` and `_v` for the same reason as [`deblock_luma_lt4_vec`].
macro_rules! deblock_luma_eq4_vec {
    ($p3:expr, $p2:ident, $p1:ident, $p0:ident, $q0:ident, $q1:ident, $q2:ident, $q3:expr, $alpha:expr, $beta:expr) => {{
        let (alpha, beta) = ($alpha, $beta);
        let zero = _mm_setzero_si128();
        let a_thr = _mm_set1_epi8((alpha.min(256) - 1) as i8);
        let b_thr = _mm_set1_epi8((beta.min(256) - 1) as i8);
        let abs_p0q0 = _mm_or_si128(_mm_subs_epu8($p0, $q0), _mm_subs_epu8($q0, $p0));
        let abs_p1p0 = _mm_or_si128(_mm_subs_epu8($p1, $p0), _mm_subs_epu8($p0, $p1));
        let abs_q1q0 = _mm_or_si128(_mm_subs_epu8($q1, $q0), _mm_subs_epu8($q0, $q1));
        let fail_a = _mm_subs_epu8(abs_p0q0, a_thr);
        let fail_b = _mm_subs_epu8(_mm_max_epu8(abs_p1p0, abs_q1q0), b_thr);
        let pass = _mm_cmpeq_epi8(_mm_or_si128(fail_a, fail_b), zero);
        let pass_bits = _mm_movemask_epi8(pass);
        if pass_bits == 0 {
            false
        } else {
            let (p3, q3) = ($p3, $q3);
            let beta_vec = _mm_set1_epi16(beta as i16);
            let small_thr = _mm_set1_epi8((((alpha >> 2) + 2).min(256) - 1) as i8);
            let cond_small_u8 = _mm_and_si128(
                pass,
                _mm_cmpeq_epi8(_mm_subs_epu8(abs_p0q0, small_thr), zero),
            );

            let mut p2_lo = _mm_unpacklo_epi8($p2, zero);
            let mut p1_lo = _mm_unpacklo_epi8($p1, zero);
            let mut p0_lo = _mm_unpacklo_epi8($p0, zero);
            let mut q0_lo = _mm_unpacklo_epi8($q0, zero);
            let mut q1_lo = _mm_unpacklo_epi8($q1, zero);
            let mut q2_lo = _mm_unpacklo_epi8($q2, zero);
            if (pass_bits & 0x00FF) != 0 {
                deblock_luma_eq4_half8(
                    _mm_unpacklo_epi8(p3, zero),
                    &mut p2_lo,
                    &mut p1_lo,
                    &mut p0_lo,
                    &mut q0_lo,
                    &mut q1_lo,
                    &mut q2_lo,
                    _mm_unpacklo_epi8(q3, zero),
                    beta_vec,
                    _mm_unpacklo_epi8(cond_small_u8, cond_small_u8),
                    _mm_unpacklo_epi8(pass, pass),
                );
            }

            let mut p2_hi = _mm_unpackhi_epi8($p2, zero);
            let mut p1_hi = _mm_unpackhi_epi8($p1, zero);
            let mut p0_hi = _mm_unpackhi_epi8($p0, zero);
            let mut q0_hi = _mm_unpackhi_epi8($q0, zero);
            let mut q1_hi = _mm_unpackhi_epi8($q1, zero);
            let mut q2_hi = _mm_unpackhi_epi8($q2, zero);
            if (pass_bits & 0xFF00) != 0 {
                deblock_luma_eq4_half8(
                    _mm_unpackhi_epi8(p3, zero),
                    &mut p2_hi,
                    &mut p1_hi,
                    &mut p0_hi,
                    &mut q0_hi,
                    &mut q1_hi,
                    &mut q2_hi,
                    _mm_unpackhi_epi8(q3, zero),
                    beta_vec,
                    _mm_unpackhi_epi8(cond_small_u8, cond_small_u8),
                    _mm_unpackhi_epi8(pass, pass),
                );
            }

            $p2 = _mm_packus_epi16(p2_lo, p2_hi);
            $p1 = _mm_packus_epi16(p1_lo, p1_hi);
            $p0 = _mm_packus_epi16(p0_lo, p0_hi);
            $q0 = _mm_packus_epi16(q0_lo, q0_hi);
            $q1 = _mm_packus_epi16(q1_lo, q1_hi);
            $q2 = _mm_packus_epi16(q2_lo, q2_hi);
            true
        }
    }};
}

#[target_feature(enable = "sse2")]
#[inline]
fn deblock_chroma_lt4_half8(
    p1_16: __m128i,
    p0_16: &mut __m128i,
    q0_16: &mut __m128i,
    q1_16: __m128i,
    tc0_vec: __m128i,
    mask_filter: __m128i,
) {
    let zero = _mm_setzero_si128();
    let four = _mm_set1_epi16(4);
    let max_u8 = _mm_set1_epi16(255);

    let diff_q0p0_x4 = _mm_slli_epi16(_mm_sub_epi16(*q0_16, *p0_16), 2);
    let diff_p1q1 = _mm_sub_epi16(p1_16, q1_16);
    let t_deta = _mm_srai_epi16(
        _mm_add_epi16(_mm_add_epi16(diff_q0p0_x4, diff_p1q1), four),
        3,
    );
    let neg_tc0 = _mm_sub_epi16(zero, tc0_vec);
    let deta = _mm_min_epi16(_mm_max_epi16(t_deta, neg_tc0), tc0_vec);

    let p0_cand = _mm_max_epi16(_mm_min_epi16(_mm_add_epi16(*p0_16, deta), max_u8), zero);
    let q0_cand = _mm_max_epi16(_mm_min_epi16(_mm_sub_epi16(*q0_16, deta), max_u8), zero);

    *p0_16 = _mm_or_si128(
        _mm_and_si128(mask_filter, p0_cand),
        _mm_andnot_si128(mask_filter, *p0_16),
    );
    *q0_16 = _mm_or_si128(
        _mm_and_si128(mask_filter, q0_cand),
        _mm_andnot_si128(mask_filter, *q0_16),
    );
}

#[cold]
#[inline(never)]
#[target_feature(enable = "sse2")]
fn deblock_chroma_lt4_large_tc<const TWO_PLANES: bool>(
    p1: __m128i,
    p0: __m128i,
    q0: __m128i,
    q1: __m128i,
    tc_x2: __m128i,
    active: __m128i,
    mod_lo: bool,
    mod_hi: bool,
) -> (__m128i, __m128i) {
    let zero = _mm_setzero_si128();
    let tc0_vec = _mm_unpacklo_epi8(tc_x2, zero);

    let mut p0_lo = _mm_unpacklo_epi8(p0, zero);
    let mut q0_lo = _mm_unpacklo_epi8(q0, zero);
    if mod_lo {
        deblock_chroma_lt4_half8(
            _mm_unpacklo_epi8(p1, zero),
            &mut p0_lo,
            &mut q0_lo,
            _mm_unpacklo_epi8(q1, zero),
            tc0_vec,
            _mm_unpacklo_epi8(active, active),
        );
    }

    if TWO_PLANES {
        let mut p0_hi = _mm_unpackhi_epi8(p0, zero);
        let mut q0_hi = _mm_unpackhi_epi8(q0, zero);
        if mod_hi {
            deblock_chroma_lt4_half8(
                _mm_unpackhi_epi8(p1, zero),
                &mut p0_hi,
                &mut q0_hi,
                _mm_unpackhi_epi8(q1, zero),
                tc0_vec,
                _mm_unpackhi_epi8(active, active),
            );
        }
        (
            _mm_packus_epi16(p0_lo, p0_hi),
            _mm_packus_epi16(q0_lo, q0_hi),
        )
    } else {
        (
            _mm_packus_epi16(p0_lo, zero),
            _mm_packus_epi16(q0_lo, zero),
        )
    }
}

#[target_feature(enable = "sse2")]
#[inline]
fn deblock_chroma_lt4_vec<const TWO_PLANES: bool>(
    p1: __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: __m128i,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) -> (bool, bool) {
    let zero = _mm_setzero_si128();
    let tc_bytes = _mm_cvtsi32_si128(tc_w as i32);
    let tc_x2 = _mm_unpacklo_epi8(tc_bytes, tc_bytes);
    let tc_x2_full = if TWO_PLANES {
        _mm_unpacklo_epi64(tc_x2, tc_x2)
    } else {
        tc_x2
    };
    let tc_gt_0 = _mm_cmpgt_epi8(tc_x2_full, zero);
    let pass = edge_filter_mask_u8(p1, *p0, *q0, q1, alpha, beta);
    let active = _mm_and_si128(pass, tc_gt_0);
    let active_bits = _mm_movemask_epi8(active);
    let mod_lo = (active_bits & 0x00FF) != 0;
    let mod_hi = TWO_PLANES && (active_bits & 0xFF00) != 0;
    if !(mod_lo || mod_hi) {
        return (false, false);
    }
    let (p0_new, q0_new) = if !tc_has_ge64(tc_w) {
        let tc_masked = _mm_and_si128(tc_x2_full, active);
        deblock_p0_q0_u8(p1, *p0, *q0, q1, tc_masked)
    } else {
        deblock_chroma_lt4_large_tc::<TWO_PLANES>(
            p1, *p0, *q0, q1, tc_x2, active, mod_lo, mod_hi,
        )
    };
    *p0 = p0_new;
    *q0 = q0_new;
    (mod_lo, mod_hi)
}

#[target_feature(enable = "sse2")]
#[inline]
fn deblock_chroma_eq4_vec<const TWO_PLANES: bool>(
    p1: __m128i,
    p0: &mut __m128i,
    q0: &mut __m128i,
    q1: __m128i,
    alpha: i32,
    beta: i32,
) -> (bool, bool) {
    let pass = edge_filter_mask_u8(p1, *p0, *q0, q1, alpha, beta);
    let pass_bits = _mm_movemask_epi8(pass);
    let mod_lo = (pass_bits & 0x00FF) != 0;
    let mod_hi = TWO_PLANES && (pass_bits & 0xFF00) != 0;
    if !(mod_lo || mod_hi) {
        return (false, false);
    }
    // 16-lane 8-bit chroma strong filter (`CHROMA_INTRA_BODY_XMM`):
    //   p0' = ((2*p1 + p0 + q1 + 2) >> 2) = pavgb((p0 + q1) >> 1, p1)
    let pb_1 = _mm_set1_epi8(1);
    let t_p = _mm_subs_epu8(
        _mm_avg_epu8(*p0, q1),
        _mm_and_si128(_mm_xor_si128(*p0, q1), pb_1),
    );
    let p0_cand = _mm_avg_epu8(t_p, p1);
    let t_q = _mm_subs_epu8(
        _mm_avg_epu8(*q0, p1),
        _mm_and_si128(_mm_xor_si128(*q0, p1), pb_1),
    );
    let q0_cand = _mm_avg_epu8(t_q, q1);
    *p0 = _mm_or_si128(_mm_and_si128(pass, p0_cand), _mm_andnot_si128(pass, *p0));
    *q0 = _mm_or_si128(_mm_and_si128(pass, q0_cand), _mm_andnot_si128(pass, *q0));
    (mod_lo, mod_hi)
}

// ============================================================================
// SIMD Matrix Transpositions
// ============================================================================

macro_rules! transpose_16x8_u8 {
    ($r0:expr, $r1:expr, $r2:expr, $r3:expr, $r4:expr, $r5:expr, $r6:expr, $r7:expr) => {{
        let (r0, r1, r2, r3, r4, r5, r6, r7) = ($r0, $r1, $r2, $r3, $r4, $r5, $r6, $r7);
        let t0 = _mm_unpacklo_epi8(r0, r1);
        let t1 = _mm_unpacklo_epi8(r2, r3);
        let t2 = _mm_unpacklo_epi8(r4, r5);
        let t3 = _mm_unpacklo_epi8(r6, r7);

        let u0 = _mm_unpackhi_epi8(r0, r1);
        let u1 = _mm_unpackhi_epi8(r2, r3);
        let u2 = _mm_unpackhi_epi8(r4, r5);
        let u3 = _mm_unpackhi_epi8(r6, r7);

        let w0 = _mm_unpacklo_epi16(t0, t1);
        let w1 = _mm_unpackhi_epi16(t0, t1);
        let w2 = _mm_unpacklo_epi16(t2, t3);
        let w3 = _mm_unpackhi_epi16(t2, t3);

        let v0 = _mm_unpacklo_epi16(u0, u1);
        let v1 = _mm_unpackhi_epi16(u0, u1);
        let v2 = _mm_unpacklo_epi16(u2, u3);
        let v3 = _mm_unpackhi_epi16(u2, u3);

        let d0 = _mm_unpacklo_epi32(w0, w2);
        let d1 = _mm_unpackhi_epi32(w0, w2);
        let d2 = _mm_unpacklo_epi32(w1, w3);
        let d3 = _mm_unpackhi_epi32(w1, w3);

        let e0 = _mm_unpacklo_epi32(v0, v2);
        let e1 = _mm_unpackhi_epi32(v0, v2);
        let e2 = _mm_unpacklo_epi32(v1, v3);
        let e3 = _mm_unpackhi_epi32(v1, v3);

        (
            _mm_unpacklo_epi64(d0, e0),
            _mm_unpackhi_epi64(d0, e0),
            _mm_unpacklo_epi64(d1, e1),
            _mm_unpackhi_epi64(d1, e1),
            _mm_unpacklo_epi64(d2, e2),
            _mm_unpackhi_epi64(d2, e2),
            _mm_unpacklo_epi64(d3, e3),
            _mm_unpackhi_epi64(d3, e3),
        )
    }};
}

/// Transposes 8 lines of 4-sample Cb and Cr taps into 4 16-byte column vectors.
///
/// Input: `r0..r7`, where register `ri` holds Cb row `i` in dword 0 (bytes 0..3)
/// and Cr row `i` in dword 1 (bytes 4..7).
/// Output: `(t0, t1, t2, t3)`, where each register `tj` contains column `j` across all 8 rows
/// of Cb in the lower 8 bytes, and all 8 rows of Cr in the upper 8 bytes.
#[target_feature(enable = "sse2")]
#[inline]
fn transpose_chroma_4x8_u8(
    r0: __m128i,
    r1: __m128i,
    r2: __m128i,
    r3: __m128i,
    r4: __m128i,
    r5: __m128i,
    r6: __m128i,
    r7: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    // Stage 1: byte unpack
    let a0 = _mm_unpacklo_epi8(r0, r1);
    let a1 = _mm_unpacklo_epi8(r2, r3);
    let a2 = _mm_unpacklo_epi8(r4, r5);
    let a3 = _mm_unpacklo_epi8(r6, r7);

    // Stage 2: word unpack
    let b0 = _mm_unpacklo_epi16(a0, a1);
    let b1 = _mm_unpackhi_epi16(a0, a1);
    let b2 = _mm_unpacklo_epi16(a2, a3);
    let b3 = _mm_unpackhi_epi16(a2, a3);

    // Stage 3: dword unpack
    let cb01 = _mm_unpacklo_epi32(b0, b2);
    let cb23 = _mm_unpackhi_epi32(b0, b2);
    let cr01 = _mm_unpacklo_epi32(b1, b3);
    let cr23 = _mm_unpackhi_epi32(b1, b3);

    // Stage 4: qword unpack combining Cb and Cr
    let t0 = _mm_unpacklo_epi64(cb01, cr01);
    let t1 = _mm_unpackhi_epi64(cb01, cr01);
    let t2 = _mm_unpacklo_epi64(cb23, cr23);
    let t3 = _mm_unpackhi_epi64(cb23, cr23);

    (t0, t1, t2, t3)
}

// ============================================================================
// Public Dispatch Functions
// ============================================================================

#[target_feature(enable = "sse2")]
#[inline]
fn load_16x8_rows<R: BlockRows>(
    s: &R,
) -> (
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
    __m128i,
) {
    let (mut h, t) = s.split_rows::<8, 16>().expect("stride >= 8");
    let mut next_xmm = || ld8(&h.next().expect("15 head rows"));
    let (lo0, lo1, lo2, lo3, lo4, lo5, lo6, lo7) = (
        next_xmm(),
        next_xmm(),
        next_xmm(),
        next_xmm(),
        next_xmm(),
        next_xmm(),
        next_xmm(),
        next_xmm(),
    );
    (
        _mm_unpacklo_epi64(lo0, next_xmm()),
        _mm_unpacklo_epi64(lo1, next_xmm()),
        _mm_unpacklo_epi64(lo2, next_xmm()),
        _mm_unpacklo_epi64(lo3, next_xmm()),
        _mm_unpacklo_epi64(lo4, next_xmm()),
        _mm_unpacklo_epi64(lo5, next_xmm()),
        _mm_unpacklo_epi64(lo6, next_xmm()),
        _mm_unpacklo_epi64(lo7, ld8(&t())),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn load_chroma_4x8_transposed<R1: BlockRows, R2: BlockRows>(
    sb: &R1,
    sr: &R2,
) -> (__m128i, __m128i, __m128i, __m128i) {
    let (mut hb, tb) = sb.split_rows::<4, 8>().expect("stride >= 4");
    let (mut hr, tr) = sr.split_rows::<4, 8>().expect("stride >= 4");
    let mut row = || {
        _mm_unpacklo_epi32(
            ld4(&hb.next().expect("cb row")),
            ld4(&hr.next().expect("cr row")),
        )
    };
    let (r0, r1, r2, r3, r4, r5, r6) = (row(), row(), row(), row(), row(), row(), row());
    transpose_chroma_4x8_u8(
        r0,
        r1,
        r2,
        r3,
        r4,
        r5,
        r6,
        _mm_unpacklo_epi32(ld4(&tb()), ld4(&tr())),
    )
}

#[target_feature(enable = "sse2")]
#[inline]
fn load_chroma42_4x8_transposed<R: BlockRows>(s: &R) -> (__m128i, __m128i, __m128i, __m128i) {
    let (mut h, t) = s.split_rows::<4, 8>().expect("stride >= 4");
    let mut row = || ld4(&h.next().expect("cbcr row"));
    let (r0, r1, r2, r3, r4, r5, r6) = (row(), row(), row(), row(), row(), row(), row());
    transpose_chroma_4x8_u8(r0, r1, r2, r3, r4, r5, r6, ld4(&t()))
}

#[target_feature(enable = "sse2")]
#[inline]
fn store_luma_v_quads(
    s: &mut PlaneSpanMut<'_>,
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
) {
    let (mut h, t) = s.split_rows_mut::<8, 16>().expect("stride >= 8");
    let q0 = lo64(v0) as u64;
    let q1 = lo64(_mm_srli_si128::<8>(v0)) as u64;
    let q2 = lo64(v1) as u64;
    let q3 = lo64(_mm_srli_si128::<8>(v1)) as u64;
    let q4 = lo64(v2) as u64;
    let q5 = lo64(_mm_srli_si128::<8>(v2)) as u64;
    let q6 = lo64(v3) as u64;
    let q7 = lo64(_mm_srli_si128::<8>(v3)) as u64;
    h.next().expect("r0")[2..6].copy_from_slice(&(q0 as u32).to_ne_bytes());
    h.next().expect("r1")[2..6].copy_from_slice(&((q0 >> 32) as u32).to_ne_bytes());
    h.next().expect("r2")[2..6].copy_from_slice(&(q1 as u32).to_ne_bytes());
    h.next().expect("r3")[2..6].copy_from_slice(&((q1 >> 32) as u32).to_ne_bytes());
    h.next().expect("r4")[2..6].copy_from_slice(&(q2 as u32).to_ne_bytes());
    h.next().expect("r5")[2..6].copy_from_slice(&((q2 >> 32) as u32).to_ne_bytes());
    h.next().expect("r6")[2..6].copy_from_slice(&(q3 as u32).to_ne_bytes());
    h.next().expect("r7")[2..6].copy_from_slice(&((q3 >> 32) as u32).to_ne_bytes());
    h.next().expect("r8")[2..6].copy_from_slice(&(q4 as u32).to_ne_bytes());
    h.next().expect("r9")[2..6].copy_from_slice(&((q4 >> 32) as u32).to_ne_bytes());
    h.next().expect("r10")[2..6].copy_from_slice(&(q5 as u32).to_ne_bytes());
    h.next().expect("r11")[2..6].copy_from_slice(&((q5 >> 32) as u32).to_ne_bytes());
    h.next().expect("r12")[2..6].copy_from_slice(&(q6 as u32).to_ne_bytes());
    h.next().expect("r13")[2..6].copy_from_slice(&((q6 >> 32) as u32).to_ne_bytes());
    h.next().expect("r14")[2..6].copy_from_slice(&(q7 as u32).to_ne_bytes());
    t[2..6].copy_from_slice(&((q7 >> 32) as u32).to_ne_bytes());
}

#[target_feature(enable = "sse2")]
#[inline]
fn store_chroma_v_pairs(s: &mut PlaneSpanMut<'_>, pairs: __m128i) {
    let lo = lo64(pairs) as u64;
    let hi = lo64(_mm_srli_si128::<8>(pairs)) as u64;
    let (mut h, t) = s.split_rows_mut::<4, 8>().expect("stride >= 4");
    h.next().expect("row 0")[1..3].copy_from_slice(&(lo as u16).to_ne_bytes());
    h.next().expect("row 1")[1..3].copy_from_slice(&((lo >> 16) as u16).to_ne_bytes());
    h.next().expect("row 2")[1..3].copy_from_slice(&((lo >> 32) as u16).to_ne_bytes());
    h.next().expect("row 3")[1..3].copy_from_slice(&((lo >> 48) as u16).to_ne_bytes());
    h.next().expect("row 4")[1..3].copy_from_slice(&(hi as u16).to_ne_bytes());
    h.next().expect("row 5")[1..3].copy_from_slice(&((hi >> 16) as u16).to_ne_bytes());
    h.next().expect("row 6")[1..3].copy_from_slice(&((hi >> 32) as u16).to_ne_bytes());
    t[1..3].copy_from_slice(&((hi >> 48) as u16).to_ne_bytes());
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn deblock_luma_lt4_h(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc: u32,
        _token: Sse2Token,
    ) {
        let mut s = pix.span_mut::<16, 6>(-3, 0);
        let (mut h, r5) = s.split_rows_mut::<16, 6>().expect("stride >= 16");
        let r0 = h.next().expect("row 0");
        let r1 = h.next().expect("row 1");
        let r2 = h.next().expect("row 2");
        let r3 = h.next().expect("row 3");
        let r4 = h.next().expect("row 4");
        let mut p1 = ld16(r1);
        let mut p0 = ld16(r2);
        let mut q0 = ld16(r3);
        let mut q1 = ld16(r4);
        if deblock_luma_lt4_vec!(ld16(r0), p1, p0, q0, q1, ld16(r5), alpha, beta, tc) {
            st16(r1, p1);
            st16(r2, p0);
            st16(r3, q0);
            st16(r4, q1);
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_luma_lt4_v(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc: u32,
        _token: Sse2Token,
    ) {
        let mut s = pix.span_mut::<8, 16>(0, -4);
        let (r0, r1, r2, r3, r4, r5, r6, r7) = load_16x8_rows(&s.as_ref());
        let (_c0, c1, mut c2, mut c3, mut c4, mut c5, c6, _c7) =
            transpose_16x8_u8!(r0, r1, r2, r3, r4, r5, r6, r7);

        if deblock_luma_lt4_vec!(c1, c2, c3, c4, c5, c6, alpha, beta, tc) {
            let a0 = _mm_unpacklo_epi8(c2, c3);
            let a1 = _mm_unpackhi_epi8(c2, c3);
            let b0 = _mm_unpacklo_epi8(c4, c5);
            let b1 = _mm_unpackhi_epi8(c4, c5);

            store_luma_v_quads(
                &mut s,
                _mm_unpacklo_epi16(a0, b0),
                _mm_unpackhi_epi16(a0, b0),
                _mm_unpacklo_epi16(a1, b1),
                _mm_unpackhi_epi16(a1, b1),
            );
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_luma_eq4_h(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let mut s = pix.span_mut::<16, 8>(-4, 0);
        let (mut h, r7) = s.split_rows_mut::<16, 8>().expect("stride >= 16");
        let r0 = h.next().expect("row 0");
        let r1 = h.next().expect("row 1");
        let r2 = h.next().expect("row 2");
        let r3 = h.next().expect("row 3");
        let r4 = h.next().expect("row 4");
        let r5 = h.next().expect("row 5");
        let r6 = h.next().expect("row 6");
        let mut p2 = ld16(r1);
        let mut p1 = ld16(r2);
        let mut p0 = ld16(r3);
        let mut q0 = ld16(r4);
        let mut q1 = ld16(r5);
        let mut q2 = ld16(r6);
        if deblock_luma_eq4_vec!(
            ld16(r0),
            p2,
            p1,
            p0,
            q0,
            q1,
            q2,
            ld16(r7),
            alpha,
            beta
        ) {
            st16(r1, p2);
            st16(r2, p1);
            st16(r3, p0);
            st16(r4, q0);
            st16(r5, q1);
            st16(r6, q2);
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_luma_eq4_v(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let mut s = pix.span_mut::<8, 16>(0, -4);
        let (r0, r1, r2, r3, r4, r5, r6, r7) = load_16x8_rows(&s.as_ref());
        let (c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, c7) =
            transpose_16x8_u8!(r0, r1, r2, r3, r4, r5, r6, r7);

        if deblock_luma_eq4_vec!(c0, c1, c2, c3, c4, c5, c6, c7, alpha, beta) {
            let (r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out) =
                transpose_16x8_u8!(c0, c1, c2, c3, c4, c5, c6, c7);

            let r_outs = [
                r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out,
            ];
            let mut rows8 = [[0u8; 8]; 16];
            for i in 0..8 {
                rows8[i] = to8(r_outs[i]);
                rows8[i + 8] = to8(_mm_srli_si128(r_outs[i], 8));
            }
            let (h, t) = s.split_rows_mut::<8, 16>().expect("stride >= 8");
            for (dst_row, src8) in h.zip(&rows8[..15]) {
                *dst_row = *src8;
            }
            *t = rows8[15];
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_lt4_h(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc: u32,
        _token: Sse2Token,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<8, 4>(-2, 0), cr.span_mut::<8, 4>(-2, 0));
        let (mut hb, b3) = sb.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (mut hr, r3) = sr.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (b0, b1, b2) = (
            hb.next().expect("cb 0"),
            hb.next().expect("cb 1"),
            hb.next().expect("cb 2"),
        );
        let (r0, r1, r2) = (
            hr.next().expect("cr 0"),
            hr.next().expect("cr 1"),
            hr.next().expect("cr 2"),
        );
        let p1 = _mm_unpacklo_epi64(ld8(b0), ld8(r0));
        let mut p0 = _mm_unpacklo_epi64(ld8(b1), ld8(r1));
        let mut q0 = _mm_unpacklo_epi64(ld8(b2), ld8(r2));
        let q1 = _mm_unpacklo_epi64(ld8(b3), ld8(r3));

        let (mod_cb, mod_cr) =
            deblock_chroma_lt4_vec::<true>(p1, &mut p0, &mut q0, q1, alpha, beta, tc);
        if mod_cb {
            st8(b1, p0);
            st8(b2, q0);
        }
        if mod_cr {
            st8(r1, _mm_srli_si128::<8>(p0));
            st8(r2, _mm_srli_si128::<8>(q0));
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_lt4_v(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc: u32,
        _token: Sse2Token,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
        let (t0, mut t1, mut t2, t3) = load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());

        let (mod_cb, mod_cr) =
            deblock_chroma_lt4_vec::<true>(t0, &mut t1, &mut t2, t3, alpha, beta, tc);
        if mod_cb {
            store_chroma_v_pairs(&mut sb, _mm_unpacklo_epi8(t1, t2));
        }
        if mod_cr {
            store_chroma_v_pairs(&mut sr, _mm_unpackhi_epi8(t1, t2));
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_eq4_h(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<8, 4>(-2, 0), cr.span_mut::<8, 4>(-2, 0));
        let (mut hb, b3) = sb.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (mut hr, r3) = sr.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (b0, b1, b2) = (
            hb.next().expect("cb 0"),
            hb.next().expect("cb 1"),
            hb.next().expect("cb 2"),
        );
        let (r0, r1, r2) = (
            hr.next().expect("cr 0"),
            hr.next().expect("cr 1"),
            hr.next().expect("cr 2"),
        );
        let p1 = _mm_unpacklo_epi64(ld8(b0), ld8(r0));
        let mut p0 = _mm_unpacklo_epi64(ld8(b1), ld8(r1));
        let mut q0 = _mm_unpacklo_epi64(ld8(b2), ld8(r2));
        let q1 = _mm_unpacklo_epi64(ld8(b3), ld8(r3));

        let (mod_cb, mod_cr) = deblock_chroma_eq4_vec::<true>(p1, &mut p0, &mut q0, q1, alpha, beta);
        if mod_cb {
            st8(b1, p0);
            st8(b2, q0);
        }
        if mod_cr {
            st8(r1, _mm_srli_si128::<8>(p0));
            st8(r2, _mm_srli_si128::<8>(q0));
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_eq4_v(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
        let (t0, mut t1, mut t2, t3) = load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());

        let (mod_cb, mod_cr) = deblock_chroma_eq4_vec::<true>(t0, &mut t1, &mut t2, t3, alpha, beta);
        if mod_cb {
            store_chroma_v_pairs(&mut sb, _mm_unpacklo_epi8(t1, t2));
        }
        if mod_cr {
            store_chroma_v_pairs(&mut sr, _mm_unpackhi_epi8(t1, t2));
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_lt42_h(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc: u32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<8, 4>(-2, 0);
        let (mut h, r3) = s.split_rows_mut::<8, 4>().expect("stride >= 8");
        let r0 = h.next().expect("row 0");
        let r1 = h.next().expect("row 1");
        let r2 = h.next().expect("row 2");
        let p1 = ld8(r0);
        let mut p0 = ld8(r1);
        let mut q0 = ld8(r2);
        let q1 = ld8(r3);
        if deblock_chroma_lt4_vec::<false>(p1, &mut p0, &mut q0, q1, alpha, beta, tc).0 {
            st8(r1, p0);
            st8(r2, q0);
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_lt42_v(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc: u32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<4, 8>(0, -2);
        let (t0, mut t1, mut t2, t3) = load_chroma42_4x8_transposed(&s.as_ref());
        if deblock_chroma_lt4_vec::<false>(t0, &mut t1, &mut t2, t3, alpha, beta, tc).0 {
            store_chroma_v_pairs(&mut s, _mm_unpacklo_epi8(t1, t2));
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_eq42_h(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<8, 4>(-2, 0);
        let (mut h, r3) = s.split_rows_mut::<8, 4>().expect("stride >= 8");
        let r0 = h.next().expect("row 0");
        let r1 = h.next().expect("row 1");
        let r2 = h.next().expect("row 2");
        let p1 = ld8(r0);
        let mut p0 = ld8(r1);
        let mut q0 = ld8(r2);
        let q1 = ld8(r3);
        if deblock_chroma_eq4_vec::<false>(p1, &mut p0, &mut q0, q1, alpha, beta).0 {
            st8(r1, p0);
            st8(r2, q0);
        }
    }

    #[target_feature(enable = "sse2")]
    fn deblock_chroma_eq42_v(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: Sse2Token,
    ) {
        let mut s = cbcr.span_mut::<4, 8>(0, -2);
        let (t0, mut t1, mut t2, t3) = load_chroma42_4x8_transposed(&s.as_ref());
        if deblock_chroma_eq4_vec::<false>(t0, &mut t1, &mut t2, t3, alpha, beta).0 {
            store_chroma_v_pairs(&mut s, _mm_unpacklo_epi8(t1, t2));
        }
    }
}

// ============================================================================
// AVX2 3-Operand Lt4 Kernels
// ============================================================================
//
// The 128-bit SSE2 helpers (`edge_filter_mask_u8`, `deblock_luma_q1_u8`,
// `deblock_p0_q0_u8`, `load_16x8_rows`, `load_chroma_4x8_transposed`,
// `deblock_chroma_lt4_vec`) and `deblock_luma_lt4_vec!` are shared directly
// with these `#[target_feature(enable = "avx2")]` entry points and inline with
// 3-operand VEX encoding. Only the SSE4.1/AVX2 vertical store helpers and the
// branchless horizontal chroma kernel are AVX2-specific.

#[target_feature(enable = "avx2")]
#[inline]
fn store_luma_v_quads_avx2(
    s: &mut PlaneSpanMut<'_>,
    v0: __m128i,
    v1: __m128i,
    v2: __m128i,
    v3: __m128i,
) {
    let (mut h, t) = s.split_rows_mut::<8, 16>().expect("stride >= 8");
    h.next().expect("r0")[2..6].copy_from_slice(&(_mm_extract_epi32::<0>(v0) as u32).to_ne_bytes());
    h.next().expect("r1")[2..6].copy_from_slice(&(_mm_extract_epi32::<1>(v0) as u32).to_ne_bytes());
    h.next().expect("r2")[2..6].copy_from_slice(&(_mm_extract_epi32::<2>(v0) as u32).to_ne_bytes());
    h.next().expect("r3")[2..6].copy_from_slice(&(_mm_extract_epi32::<3>(v0) as u32).to_ne_bytes());
    h.next().expect("r4")[2..6].copy_from_slice(&(_mm_extract_epi32::<0>(v1) as u32).to_ne_bytes());
    h.next().expect("r5")[2..6].copy_from_slice(&(_mm_extract_epi32::<1>(v1) as u32).to_ne_bytes());
    h.next().expect("r6")[2..6].copy_from_slice(&(_mm_extract_epi32::<2>(v1) as u32).to_ne_bytes());
    h.next().expect("r7")[2..6].copy_from_slice(&(_mm_extract_epi32::<3>(v1) as u32).to_ne_bytes());
    h.next().expect("r8")[2..6].copy_from_slice(&(_mm_extract_epi32::<0>(v2) as u32).to_ne_bytes());
    h.next().expect("r9")[2..6].copy_from_slice(&(_mm_extract_epi32::<1>(v2) as u32).to_ne_bytes());
    h.next().expect("r10")[2..6]
        .copy_from_slice(&(_mm_extract_epi32::<2>(v2) as u32).to_ne_bytes());
    h.next().expect("r11")[2..6]
        .copy_from_slice(&(_mm_extract_epi32::<3>(v2) as u32).to_ne_bytes());
    h.next().expect("r12")[2..6]
        .copy_from_slice(&(_mm_extract_epi32::<0>(v3) as u32).to_ne_bytes());
    h.next().expect("r13")[2..6]
        .copy_from_slice(&(_mm_extract_epi32::<1>(v3) as u32).to_ne_bytes());
    h.next().expect("r14")[2..6]
        .copy_from_slice(&(_mm_extract_epi32::<2>(v3) as u32).to_ne_bytes());
    t[2..6].copy_from_slice(&(_mm_extract_epi32::<3>(v3) as u32).to_ne_bytes());
}

#[target_feature(enable = "avx2")]
#[inline]
fn store_chroma_v_pairs_avx2(s: &mut PlaneSpanMut<'_>, pairs: __m128i) {
    let (mut h, t) = s.split_rows_mut::<4, 8>().expect("stride >= 4");
    h.next().expect("row 0")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<0>(pairs) as u16).to_ne_bytes());
    h.next().expect("row 1")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<1>(pairs) as u16).to_ne_bytes());
    h.next().expect("row 2")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<2>(pairs) as u16).to_ne_bytes());
    h.next().expect("row 3")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<3>(pairs) as u16).to_ne_bytes());
    h.next().expect("row 4")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<4>(pairs) as u16).to_ne_bytes());
    h.next().expect("row 5")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<5>(pairs) as u16).to_ne_bytes());
    h.next().expect("row 6")[1..3]
        .copy_from_slice(&(_mm_extract_epi16::<6>(pairs) as u16).to_ne_bytes());
    t[1..3].copy_from_slice(&(_mm_extract_epi16::<7>(pairs) as u16).to_ne_bytes());
}

simd_entry! {
    /// 3-operand AVX2 horizontal luma `lt4` filter.
    #[target_feature(enable = "avx2")]
    fn deblock_luma_lt4_h_avx2(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: Avx2Token,
    ) {
        let mut s = pix.span_mut::<16, 6>(-3, 0);
        let (mut h, r5) = s.split_rows_mut::<16, 6>().expect("stride >= 16");
        let r0 = h.next().expect("row 0");
        let r1 = h.next().expect("row 1");
        let r2 = h.next().expect("row 2");
        let r3 = h.next().expect("row 3");
        let r4 = h.next().expect("row 4");
        let mut p1 = ld16(r1);
        let mut p0 = ld16(r2);
        let mut q0 = ld16(r3);
        let mut q1 = ld16(r4);
        if deblock_luma_lt4_vec!(ld16(r0), p1, p0, q0, q1, ld16(r5), alpha, beta, tc_w) {
            st16(r1, p1);
            st16(r2, p0);
            st16(r3, q0);
            st16(r4, q1);
        }
    }

    /// 3-operand AVX2 vertical luma `lt4` filter.
    #[target_feature(enable = "avx2")]
    fn deblock_luma_lt4_v_avx2(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: Avx2Token,
    ) {
        let mut s = pix.span_mut::<8, 16>(0, -4);
        let (r0, r1, r2, r3, r4, r5, r6, r7) = load_16x8_rows(&s.as_ref());
        let (_c0, p2, mut p1, mut p0, mut q0, mut q1, q2, _c7) =
            transpose_16x8_u8!(r0, r1, r2, r3, r4, r5, r6, r7);
        if deblock_luma_lt4_vec!(p2, p1, p0, q0, q1, q2, alpha, beta, tc_w) {
            let a0 = _mm_unpacklo_epi8(p1, p0);
            let a1 = _mm_unpackhi_epi8(p1, p0);
            let b0 = _mm_unpacklo_epi8(q0, q1);
            let b1 = _mm_unpackhi_epi8(q0, q1);

            store_luma_v_quads_avx2(
                &mut s,
                _mm_unpacklo_epi16(a0, b0),
                _mm_unpackhi_epi16(a0, b0),
                _mm_unpacklo_epi16(a1, b1),
                _mm_unpackhi_epi16(a1, b1),
            );
        }
    }

    /// 3-operand AVX2 horizontal chroma `lt4` filter (Cb+Cr paired) — branchless on compliant `tc`.
    #[target_feature(enable = "avx2")]
    fn deblock_chroma_lt4_h_avx2(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: Avx2Token,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<8, 4>(-2, 0), cr.span_mut::<8, 4>(-2, 0));
        let (mut hb, b3) = sb.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (mut hr, r3) = sr.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (b0, b1, b2) = (
            hb.next().expect("cb 0"),
            hb.next().expect("cb 1"),
            hb.next().expect("cb 2"),
        );
        let (r0, r1, r2) = (
            hr.next().expect("cr 0"),
            hr.next().expect("cr 1"),
            hr.next().expect("cr 2"),
        );
        let p1 = _mm_unpacklo_epi64(ld8(b0), ld8(r0));
        let p0 = _mm_unpacklo_epi64(ld8(b1), ld8(r1));
        let q0 = _mm_unpacklo_epi64(ld8(b2), ld8(r2));
        let q1 = _mm_unpacklo_epi64(ld8(b3), ld8(r3));

        let zero = _mm_setzero_si128();
        let tc_bytes = _mm_cvtsi32_si128(tc_w as i32);
        let tc_x2 = _mm_unpacklo_epi8(tc_bytes, tc_bytes);
        let tc_x2_full = _mm_unpacklo_epi64(tc_x2, tc_x2);
        let tc_gt_0 = _mm_cmpgt_epi8(tc_x2_full, zero);
        let pass = edge_filter_mask_u8(p1, p0, q0, q1, alpha, beta);
        let active = _mm_and_si128(pass, tc_gt_0);

        let (p0_new, q0_new) = if !tc_has_ge64(tc_w) {
            let tc_masked = _mm_and_si128(tc_x2_full, active);
            deblock_p0_q0_u8(p1, p0, q0, q1, tc_masked)
        } else {
            let active_bits = _mm_movemask_epi8(active);
            let mod_lo = (active_bits & 0x00FF) != 0;
            let mod_hi = (active_bits & 0xFF00) != 0;
            if !(mod_lo || mod_hi) {
                return;
            }
            deblock_chroma_lt4_large_tc::<true>(p1, p0, q0, q1, tc_x2, active, mod_lo, mod_hi)
        };
        st8(b1, p0_new);
        st8(b2, q0_new);
        st8(r1, _mm_srli_si128::<8>(p0_new));
        st8(r2, _mm_srli_si128::<8>(q0_new));
    }

    /// 3-operand AVX2 vertical chroma `lt4` filter (Cb+Cr paired).
    #[target_feature(enable = "avx2")]
    fn deblock_chroma_lt4_v_avx2(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: Avx2Token,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
        let (t0, mut t1, mut t2, t3) = load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());

        let (mod_cb, mod_cr) =
            deblock_chroma_lt4_vec::<true>(t0, &mut t1, &mut t2, t3, alpha, beta, tc_w);
        if mod_cb {
            store_chroma_v_pairs_avx2(&mut sb, _mm_unpacklo_epi8(t1, t2));
        }
        if mod_cr {
            store_chroma_v_pairs_avx2(&mut sr, _mm_unpackhi_epi8(t1, t2));
        }
    }
}

// Out-of-line H/V kernel entry points: the public dispatchers below are `#[inline(always)]`
// so callers with compile-time H vs V direction fold away the branch and pass `tc_w: u32`
// in a register without inlining the SIMD bodies into every macroblock call site.

#[cold]
#[inline(never)]
fn deblock_luma_lt4_h_sse2_fallback(
    pix: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_luma_lt4_h(pix, alpha, beta, tc_w, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_luma_lt4_v_sse2_fallback(
    pix: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_luma_lt4_v(pix, alpha, beta, tc_w, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_h_sse2_fallback(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_chroma_lt4_h(cb, cr, alpha, beta, tc_w, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_v_sse2_fallback(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_chroma_lt4_v(cb, cr, alpha, beta, tc_w, sse2_token());
}

#[inline(never)]
fn deblock_luma_lt4_h_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        deblock_luma_lt4_h_avx2(pix, alpha, beta, tc_w, token);
    } else {
        deblock_luma_lt4_h_sse2_fallback(pix, alpha, beta, tc_w);
    }
}

#[inline(never)]
fn deblock_luma_lt4_v_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        deblock_luma_lt4_v_avx2(pix, alpha, beta, tc_w, token);
    } else {
        deblock_luma_lt4_v_sse2_fallback(pix, alpha, beta, tc_w);
    }
}

#[inline(never)]
fn deblock_luma_eq4_h_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_luma_eq4_h(pix, alpha, beta, sse2_token());
}

#[inline(never)]
fn deblock_luma_eq4_v_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_luma_eq4_v(pix, alpha, beta, sse2_token());
}

#[inline(never)]
fn deblock_chroma_lt4_h_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        deblock_chroma_lt4_h_avx2(cb, cr, alpha, beta, tc_w, token);
    } else {
        deblock_chroma_lt4_h_sse2_fallback(cb, cr, alpha, beta, tc_w);
    }
}

#[inline(never)]
fn deblock_chroma_lt4_v_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    if let Some(token) = Avx2Token::try_fast_enabled() {
        deblock_chroma_lt4_v_avx2(cb, cr, alpha, beta, tc_w, token);
    } else {
        deblock_chroma_lt4_v_sse2_fallback(cb, cr, alpha, beta, tc_w);
    }
}

#[inline(never)]
fn deblock_chroma_eq4_h_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_h(cb, cr, alpha, beta, sse2_token());
}

#[inline(never)]
fn deblock_chroma_eq4_v_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_v(cb, cr, alpha, beta, sse2_token());
}

#[inline(never)]
fn deblock_chroma_lt42_h_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_chroma_lt42_h(cbcr, alpha, beta, tc_w, sse2_token());
}

#[inline(never)]
fn deblock_chroma_lt42_v_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_chroma_lt42_v(cbcr, alpha, beta, tc_w, sse2_token());
}

#[inline(never)]
fn deblock_chroma_eq42_h_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_chroma_eq42_h(cbcr, alpha, beta, sse2_token());
}

#[inline(never)]
fn deblock_chroma_eq42_v_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_chroma_eq42_v(cbcr, alpha, beta, sse2_token());
}

#[cold]
#[inline(never)]
fn deblock_luma_lt4_scalar_cold(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_luma_lt4_scalar(pix, step_x, step_y, alpha, beta, tc);
}

#[cold]
#[inline(never)]
fn deblock_luma_eq4_scalar_cold(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_luma_eq4_scalar(pix, step_x, step_y, alpha, beta);
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt4_scalar_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_chroma_lt4_scalar(cb, cr, step_x, step_y, alpha, beta, tc);
}

#[cold]
#[inline(never)]
fn deblock_chroma_eq4_scalar_cold(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_scalar(cb, cr, step_x, step_y, alpha, beta);
}

#[cold]
#[inline(never)]
fn deblock_chroma_lt42_scalar_cold(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_chroma_lt42_scalar(cbcr, step_x, step_y, alpha, beta, tc);
}

#[cold]
#[inline(never)]
fn deblock_chroma_eq42_scalar_cold(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq42_scalar(cbcr, step_x, step_y, alpha, beta);
}

/// Accelerated Luma Lt4 filter (bS < 4).
/// # Preconditions
///
/// The direction guard below (`step_y == 1` / `step_x == 1`) is only half the
/// contract: this kernel addresses in 2D through the cursor, so the other step must
/// also be the cursor's own stride. A caller that satisfies the guard with a
/// different pitch reads and writes the wrong samples; the `debug_assert!` checks it.
#[inline(always)]
pub fn deblock_luma_lt4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    let tc_w = tc_to_u32(tc);
    if alpha <= 0 || beta <= 0 || all_tc_neg_u32(tc_w) {
        return;
    }
    if step_y == 1 && step_x != 1 && pix.stride() >= 16 {
        debug_assert_eq!(step_x, pix.stride() as isize);
        deblock_luma_lt4_h_call(pix, alpha, beta, tc_w);
    } else if step_x == 1 && step_y != 1 && pix.stride() >= 8 {
        debug_assert_eq!(step_y, pix.stride() as isize);
        deblock_luma_lt4_v_call(pix, alpha, beta, tc_w);
    } else {
        deblock_luma_lt4_scalar_cold(pix, step_x, step_y, alpha, beta, tc);
    }
}

/// Accelerated Luma Eq4 filter (bS == 4).
#[inline(always)]
pub fn deblock_luma_eq4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    if step_y == 1 && step_x != 1 && pix.stride() >= 16 {
        debug_assert_eq!(step_x, pix.stride() as isize);
        deblock_luma_eq4_h_call(pix, alpha, beta);
    } else if step_x == 1 && step_y != 1 && pix.stride() >= 8 {
        debug_assert_eq!(step_y, pix.stride() as isize);
        deblock_luma_eq4_v_call(pix, alpha, beta);
    } else {
        deblock_luma_eq4_scalar_cold(pix, step_x, step_y, alpha, beta);
    }
}

/// Accelerated Chroma Lt4 filter (bS < 4).
#[inline(always)]
pub fn deblock_chroma_lt4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    let tc_w = tc_to_u32(tc);
    if alpha <= 0 || beta <= 0 || all_tc_non_pos_u32(tc_w) {
        return;
    }
    if step_y == 1 && step_x != 1 && cb.stride() >= 8 && cr.stride() >= 8 {
        debug_assert_eq!(step_x, cb.stride() as isize);
        debug_assert_eq!(step_x, cr.stride() as isize);
        deblock_chroma_lt4_h_call(cb, cr, alpha, beta, tc_w);
    } else if step_x == 1 && step_y != 1 && cb.stride() >= 4 && cr.stride() >= 4 {
        debug_assert_eq!(step_y, cb.stride() as isize);
        debug_assert_eq!(step_y, cr.stride() as isize);
        deblock_chroma_lt4_v_call(cb, cr, alpha, beta, tc_w);
    } else {
        deblock_chroma_lt4_scalar_cold(cb, cr, step_x, step_y, alpha, beta, tc);
    }
}

/// Accelerated Chroma Eq4 filter (bS == 4).
#[inline(always)]
pub fn deblock_chroma_eq4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    if step_y == 1 && step_x != 1 && cb.stride() >= 8 && cr.stride() >= 8 {
        debug_assert_eq!(step_x, cb.stride() as isize);
        debug_assert_eq!(step_x, cr.stride() as isize);
        deblock_chroma_eq4_h_call(cb, cr, alpha, beta);
    } else if step_x == 1 && step_y != 1 && cb.stride() >= 4 && cr.stride() >= 4 {
        debug_assert_eq!(step_y, cb.stride() as isize);
        debug_assert_eq!(step_y, cr.stride() as isize);
        deblock_chroma_eq4_v_call(cb, cr, alpha, beta);
    } else {
        deblock_chroma_eq4_scalar_cold(cb, cr, step_x, step_y, alpha, beta);
    }
}

// ============================================================================
// Single-plane Chroma (the `*2` variants)
// ============================================================================
//
// The decoder takes this pair, not the one above, when Cb and Cr carry different QPs:
// each plane then has its own `alpha`, `beta` and `tc`, and is filtered on its own.
// Upstream has no assembly for it — `DeblockChromaLt4V2_c` and friends are the only
// implementations in `codec/common/src/deblocking_common.cpp` — so single-plane calls
// run only the low 8-lane half (`TWO_PLANES = false`) of the SSE2 chroma cores.

/// Accelerated single-plane Chroma Lt4 filter (bS < 4) — `DeblockChromaLt4V2_c` /
/// `DeblockChromaLt4H2_c`.
///
/// # Preconditions
///
/// As [`deblock_chroma_lt4`]: the direction guard is only half the contract, and the
/// other step must be the cursor's own stride.
#[inline(always)]
pub fn deblock_chroma_lt42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    let tc_w = tc_to_u32(tc);
    if alpha <= 0 || beta <= 0 || all_tc_non_pos_u32(tc_w) {
        return;
    }
    if step_y == 1 && step_x != 1 && cbcr.stride() >= 8 {
        debug_assert_eq!(step_x, cbcr.stride() as isize);
        deblock_chroma_lt42_h_call(cbcr, alpha, beta, tc_w);
    } else if step_x == 1 && step_y != 1 && cbcr.stride() >= 4 {
        debug_assert_eq!(step_y, cbcr.stride() as isize);
        deblock_chroma_lt42_v_call(cbcr, alpha, beta, tc_w);
    } else {
        deblock_chroma_lt42_scalar_cold(cbcr, step_x, step_y, alpha, beta, tc);
    }
}

/// Accelerated single-plane Chroma Eq4 filter (bS == 4) — `DeblockChromaEq4V2_c` /
/// `DeblockChromaEq4H2_c`. Reach and preconditions as [`deblock_chroma_lt42`].
#[inline(always)]
pub fn deblock_chroma_eq42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    if alpha <= 0 || beta <= 0 {
        return;
    }
    if step_y == 1 && step_x != 1 && cbcr.stride() >= 8 {
        debug_assert_eq!(step_x, cbcr.stride() as isize);
        deblock_chroma_eq42_h_call(cbcr, alpha, beta);
    } else if step_x == 1 && step_y != 1 && cbcr.stride() >= 4 {
        debug_assert_eq!(step_y, cbcr.stride() as isize);
        deblock_chroma_eq42_v_call(cbcr, alpha, beta);
    } else {
        deblock_chroma_eq42_scalar_cold(cbcr, step_x, step_y, alpha, beta);
    }
}

// ============================================================================
// Boundary Strength Calculation (bs_calc)
// ============================================================================

const COLUMN_MAJOR: [u8; 16] = [
    0, 4, 8, 12, // col 0
    1, 5, 9, 13, // col 1
    2, 6, 10, 14, // col 2
    3, 7, 11, 15, // col 3
];

const PACK_EVEN_BYTES_LO: [u8; 16] = [
    0, 2, 4, 6, 8, 10, 12, 14, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80,
];

const PACK_EVEN_BYTES_HI: [u8; 16] = [
    0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0x80, 0, 2, 4, 6, 8, 10, 12, 14,
];

/// The four counts at `idx` of a neighbour's table, as one word.
#[inline]
fn nzc_word(nzc: &[i8; 24], idx: [usize; 4]) -> u32 {
    u32::from_ne_bytes(idx.map(|i| nzc[i] as u8))
}

/// A macroblock's sixteen luma counts as bytes. Only their non-zero-ness is read, so
/// the sign does not matter.
#[inline]
fn nzc_word_bytes(nzc: &[i8; 24]) -> [u8; 16] {
    std::array::from_fn(|i| nzc[i] as u8)
}

/// `BS_NZC_CHECK`'s tail: `2` wherever either of the two blocks has a coefficient.
#[inline]
#[target_feature(enable = "sse2")]
fn nzc_term(cur: __m128i, prev: __m128i) -> __m128i {
    let both = _mm_or_si128(cur, prev);
    let is_zero = _mm_cmpeq_epi8(both, _mm_setzero_si128());
    _mm_andnot_si128(is_zero, _mm_set1_epi8(2))
}

/// The `k`-th group of four motion vectors, as eight halfword lanes.
#[inline]
#[target_feature(enable = "sse2")]
fn ld_mv4<const K: usize>(mv: &[SMVUnitXY; 16]) -> __m128i {
    const { assert!(K < 4, "a macroblock holds four groups of four vectors") };
    let b = 4 * K;
    ld8_i16(&[
        mv[b].iMvX,
        mv[b].iMvY,
        mv[b + 1].iMvX,
        mv[b + 1].iMvY,
        mv[b + 2].iMvX,
        mv[b + 2].iMvY,
        mv[b + 3].iMvX,
        mv[b + 3].iMvY,
    ])
}

/// Four motion vectors gathered from scattered indices — the left neighbour's last
/// column, which is the one place contiguous load cannot serve.
#[inline]
#[target_feature(enable = "sse2")]
fn gather_mv4(mv: &[SMVUnitXY; 16], idx: [usize; 4]) -> __m128i {
    let mut w = [0i16; 8];
    for (j, &i) in idx.iter().enumerate() {
        w[2 * j] = mv[i].iMvX;
        w[2 * j + 1] = mv[i].iMvY;
    }
    ld8_i16(&w)
}

/// `BS_COMPARE_MV`: for four vector pairs, a set mask where either component differs
/// by four or more — the whole-sample threshold `MB_BS_MV`/`SMB_EDGE_MV` test.
///
/// `|a - b| >= 4` is spelled as saturating subtraction each way and the larger of the two,
/// clamping differences past `i16::MAX` to `i16::MAX` (>= 4).
#[inline]
#[target_feature(enable = "sse2")]
fn mv_ge4(a: __m128i, b: __m128i) -> __m128i {
    let d = _mm_max_epi16(_mm_subs_epi16(a, b), _mm_subs_epi16(b, a));
    _mm_cmpgt_epi16(d, _mm_set1_epi16(3))
}

/// The four groups' comparisons folded to sixteen `1`/`0` bytes.
#[inline]
#[target_feature(enable = "ssse3")]
fn mv_term(m: [__m128i; 4]) -> __m128i {
    let b01 = _mm_packs_epi16(m[0], m[1]);
    let b23 = _mm_packs_epi16(m[2], m[3]);

    let or01 = _mm_or_si128(b01, _mm_srli_si128(b01, 1));
    let or23 = _mm_or_si128(b23, _mm_srli_si128(b23, 1));

    let lo = _mm_shuffle_epi8(or01, ld16(&PACK_EVEN_BYTES_LO));
    let hi = _mm_shuffle_epi8(or23, ld16(&PACK_EVEN_BYTES_HI));

    _mm_and_si128(_mm_or_si128(lo, hi), _mm_set1_epi8(1))
}

/// The per-direction mask: the macroblock edge kept or cleared, the three interior
/// edges reduced to what this macroblock kind's rule allows.
#[inline]
#[target_feature(enable = "sse2")]
fn bs_mask(edge_present: bool, inside: u8) -> __m128i {
    let mut m = [inside; 16];
    m[..4].fill(if edge_present { 0xFF } else { 0 });
    ld16(&m)
}

simd_entry! {
    /// Vectorized deblocking boundary strength calculation for one macroblock.
    ///
    /// Accelerated using SSE2/SSSE3 intrinsics:
    /// - `pshufb` for NZC column transpose and MV byte packing
    /// - `pslldq` and `por` for boundary neighbor alignment
    /// - `psubsw`, `pmaxsw`, `pcmpgtw` for MV threshold testing
    /// - `pmaxub` and `pand` for composite strength and edge masking
    #[target_feature(enable = "ssse3")]
    fn bs_calc_ssse3(
        cur_nzc: &[i8; 24],
        cur_mv: &[SMVUnitXY; 16],
        left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
        top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
        inside: u8,
        bs: &mut [[[u8; 4]; 4]; 2],
        _token: Ssse3Token,
    ) {
        let rows = ld16(&nzc_word_bytes(cur_nzc));
        let cols = _mm_shuffle_epi8(rows, ld16(&COLUMN_MAJOR));

        let top_word = top.map_or(0, |(n, _)| nzc_word(n, [12, 13, 14, 15]));
        let left_word = left.map_or(0, |(n, _)| nzc_word(n, [3, 7, 11, 15]));

        let prev_rows = _mm_or_si128(_mm_slli_si128(rows, 4), _mm_cvtsi32_si128(top_word as i32));
        let prev_cols = _mm_or_si128(_mm_slli_si128(cols, 4), _mm_cvtsi32_si128(left_word as i32));

        let (r0, r1, r2, r3) = (
            ld_mv4::<0>(cur_mv),
            ld_mv4::<1>(cur_mv),
            ld_mv4::<2>(cur_mv),
            ld_mv4::<3>(cur_mv),
        );

        let t0 = _mm_unpacklo_epi32(r0, r1);
        let t1 = _mm_unpackhi_epi32(r0, r1);
        let t2 = _mm_unpacklo_epi32(r2, r3);
        let t3 = _mm_unpackhi_epi32(r2, r3);

        let c0 = _mm_unpacklo_epi64(t0, t2);
        let c1 = _mm_unpackhi_epi64(t0, t2);
        let c2 = _mm_unpacklo_epi64(t1, t3);
        let c3 = _mm_unpackhi_epi64(t1, t3);

        let zero_mv = _mm_setzero_si128();
        let prev_r = top.map_or(zero_mv, |(_, m)| ld_mv4::<3>(m));
        let prev_c = left.map_or(zero_mv, |(_, m)| gather_mv4(m, [3, 7, 11, 15]));

        let mv_rows = mv_term([
            mv_ge4(prev_r, r0),
            mv_ge4(r0, r1),
            mv_ge4(r1, r2),
            mv_ge4(r2, r3),
        ]);
        let mv_cols = mv_term([
            mv_ge4(prev_c, c0),
            mv_ge4(c0, c1),
            mv_ge4(c1, c2),
            mv_ge4(c2, c3),
        ]);

        let vertical = _mm_and_si128(
            _mm_max_epu8(nzc_term(cols, prev_cols), mv_cols),
            bs_mask(left.is_some(), inside),
        );
        let horizontal = _mm_and_si128(
            _mm_max_epu8(nzc_term(rows, prev_rows), mv_rows),
            bs_mask(top.is_some(), inside),
        );

        let (v, h) = bs.split_at_mut(1);
        st16(v[0].as_flattened_mut(), vertical);
        st16(h[0].as_flattened_mut(), horizontal);
    }
}

/// The boundary strengths of one macroblock.
///
/// Uses SSE2/SSSE3 intrinsics when SSSE3 is available, falling back to
/// [`bs_calc_scalar`](crate::encoder::deblocking::bs_calc_scalar) otherwise.
#[inline]
pub fn bs_calc(
    cur_nzc: &[i8; 24],
    cur_mv: &[SMVUnitXY; 16],
    left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    inside: u8,
    bs: &mut [[[u8; 4]; 4]; 2],
) {
    if let Some(token) = Ssse3Token::try_fast_enabled() {
        bs_calc_ssse3(cur_nzc, cur_mv, left, top, inside, bs, token);
    } else {
        crate::encoder::deblocking::bs_calc_scalar(cur_nzc, cur_mv, left, top, inside, bs);
    }
}

simd_entry! {
    #[target_feature(enable = "sse2")]
    fn mv_diff_ge4_x4_sse2(a: &[[i16; 2]; 4], b: &[[i16; 2]; 4], _token: Sse2Token) -> u32 {
        let gt = mv_ge4(ld8_i16(a.as_flattened()), ld8_i16(b.as_flattened()));
        let eq0 = _mm_cmpeq_epi32(gt, _mm_setzero_si128());
        let w = _mm_packs_epi32(eq0, eq0);
        let bytes = _mm_packs_epi16(w, w);
        _mm_cvtsi128_si32(_mm_andnot_si128(bytes, _mm_set1_epi8(1))) as u32
    }

    #[target_feature(enable = "sse2")]
    fn mv_diff_ge4_pair_x4_sse2(
        a0: &[[i16; 2]; 4],
        b0: &[[i16; 2]; 4],
        a1: &[[i16; 2]; 4],
        b1: &[[i16; 2]; 4],
        _token: Sse2Token,
    ) -> u32 {
        let gt0 = mv_ge4(ld8_i16(a0.as_flattened()), ld8_i16(b0.as_flattened()));
        let gt1 = mv_ge4(ld8_i16(a1.as_flattened()), ld8_i16(b1.as_flattened()));
        let eq0 = _mm_cmpeq_epi32(_mm_or_si128(gt0, gt1), _mm_setzero_si128());
        let w = _mm_packs_epi32(eq0, eq0);
        let bytes = _mm_packs_epi16(w, w);
        _mm_cvtsi128_si32(_mm_andnot_si128(bytes, _mm_set1_epi8(1))) as u32
    }
}

/// For four `[dx, dy]` MV pairs, returns a packed `u32` whose byte `k` is `1` iff
/// `|a[k][0] - b[k][0]| >= 4 || |a[k][1] - b[k][1]| >= 4`, else `0`.
#[inline(always)]
pub fn mv_diff_ge4_x4(a: &[[i16; 2]; 4], b: &[[i16; 2]; 4]) -> u32 {
    mv_diff_ge4_x4_sse2(a, b, sse2_token())
}

/// Logical OR of `mv_diff_ge4_x4(a0, b0)` and `mv_diff_ge4_x4(a1, b1)` in one pack.
#[inline(always)]
pub fn mv_diff_ge4_pair_x4(
    a0: &[[i16; 2]; 4],
    b0: &[[i16; 2]; 4],
    a1: &[[i16; 2]; 4],
    b1: &[[i16; 2]; 4],
) -> u32 {
    mv_diff_ge4_pair_x4_sse2(a0, b0, a1, b1, sse2_token())
}

// ============================================================================
// Unit Tests & Parity Verification
// ============================================================================

#[cfg(test)]
mod tests {
    use super::super::lanes::to16;
    use super::*;
    use crate::safe::plane::PaddedPlane;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum EdgeProfile {
        /// Every lane has a smooth step (`p ~ 124 +/- 1`, `q ~ 132 +/- 1`): guarantees
        /// `|p0 - q0| in 6..=10`, `|p1 - p0| <= 2`, `|p2 - p0| <= 2`, so every lane trips
        /// when `alpha >= 12` and `beta >= 4`, while `alpha == 24` (`(alpha >> 2) + 2 == 8`)
        /// exercises both strong (`< 8`) and weak (`>= 8`) `eq4` filtering within one edge.
        SmoothStep,
        /// Only the low half of the edge (`t < half_lanes`) is smooth; the high half has
        /// `|p1 - p0| == 60` so `beta <= 18` gates `mod_hi` off.
        LowHalfOnly,
        /// Symmetric twin of `LowHalfOnly`: gates `mod_lo` off at `beta <= 18`.
        HighHalfOnly,
        /// Steep sawtooth across every lane (`|p1 - p0| == 60`), for gating a whole plane
        /// off at `beta <= 18` in two-plane chroma tests.
        SteepAll,
        /// Per-lane mix of `[0, 255]` clamping extremes, asymmetric `p2`/`q2` inner-gate
        /// failures, and `|p0 - q0| in {254, 255}` boundary values at `alpha == 255`.
        MixedAndExtremes,
    }

    fn sample_hash(x: isize, y: isize, seed: u64) -> u64 {
        let mut z = seed
            ^ (x as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (y as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    #[allow(clippy::too_many_arguments)]
    fn make_edge_plane(
        w: usize,
        h: usize,
        pad: usize,
        stride: usize,
        anchor_x: isize,
        anchor_y: isize,
        edge_len: isize,
        is_horiz: bool,
        profile: EdgeProfile,
        seed: u64,
    ) -> PaddedPlane {
        crate::simd::detect_cpu_features();
        let mut p = PaddedPlane::new(w, h, pad, stride);
        let half = edge_len / 2;
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                let (t, d) = if is_horiz {
                    (x - anchor_x, y - anchor_y)
                } else {
                    (y - anchor_y, x - anchor_x)
                };
                let jitter = (sample_hash(x, y, seed) % 3) as i32 - 1;
                let smooth = (if d < 0 { 124 } else { 132 } + jitter) as u8;
                let steep = if (d & 1) == 0 { 40u8 } else { 100u8 };
                let val = match profile {
                    EdgeProfile::SmoothStep => smooth,
                    EdgeProfile::LowHalfOnly => {
                        if t >= 0 && t < half {
                            smooth
                        } else {
                            steep
                        }
                    }
                    EdgeProfile::HighHalfOnly => {
                        if t >= half && t < edge_len {
                            smooth
                        } else {
                            steep
                        }
                    }
                    EdgeProfile::SteepAll => steep,
                    EdgeProfile::MixedAndExtremes => match t.rem_euclid(8) {
                        // Near-0 negative delta (`q0 < p0`).
                        0 => {
                            if d < 0 {
                                2
                            } else {
                                0
                            }
                        }
                        // Near-0 positive step.
                        1 => match d {
                            ..-1 => 0,
                            -1 => 1,
                            0 => 9,
                            _ => 10,
                        },
                        // Near-255 positive step.
                        2 => match d {
                            ..-1 => 254,
                            -1 => 253,
                            _ => 255,
                        },
                        // Near-255 negative step.
                        3 => match d {
                            ..-1 => 255,
                            -1 => 254,
                            0 => 244,
                            _ => 243,
                        },
                        // Outer gate passes, `|p2 - p0| == 25` fails `cond_p2p0` at beta <= 18.
                        4 => match d {
                            -3 => 99,
                            ..-1 => 124,
                            -1 => 124,
                            _ => 132,
                        },
                        // Outer gate passes, `|q2 - q0| == 25` fails `cond_q2q0` at beta <= 18.
                        5 => match d {
                            ..0 => 124,
                            0 | 1 => 132,
                            2 => 157,
                            _ => 132,
                        },
                        // `|p0 - q0| == 254`: passes `< 255`, fails `< 254`.
                        6 => {
                            if d < 0 {
                                1
                            } else {
                                255
                            }
                        }
                        // `|p0 - q0| == 255`: fails even `< 255`.
                        _ => {
                            if d < 0 {
                                0
                            } else {
                                255
                            }
                        }
                    },
                };
                p.set(x, y, val);
            }
        }
        p
    }

    #[test]
    fn test_deblock_luma_lt4_parity() {
        let stride = 64;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let base = make_edge_plane(
                32,
                32,
                16,
                stride,
                8,
                8,
                16,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x1111,
            );
            let mut plane_scalar = base.clone();
            let mut plane_simd = base.clone();

            let alpha = 20;
            let beta = 12;
            let tc = [2i8, 3, 1, 4];

            deblock_luma_lt4_scalar(
                &mut plane_scalar.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            deblock_luma_lt4(
                &mut plane_simd.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            assert_ne!(
                plane_scalar.as_slice(),
                base.as_slice(),
                "luma lt4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                plane_scalar.as_slice(),
                plane_simd.as_slice(),
                "luma lt4 mismatch horiz={is_horiz}"
            );
        }
    }

    #[test]
    fn test_deblock_luma_eq4_parity() {
        let stride = 64;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let base = make_edge_plane(
                32,
                32,
                16,
                stride,
                8,
                8,
                16,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x2222,
            );
            let mut plane_scalar = base.clone();
            let mut plane_simd = base.clone();

            let alpha = 24;
            let beta = 15;

            deblock_luma_eq4_scalar(
                &mut plane_scalar.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
            );
            deblock_luma_eq4(
                &mut plane_simd.cursor_mut(8, 8),
                step_x,
                step_y,
                alpha,
                beta,
            );

            assert_ne!(
                plane_scalar.as_slice(),
                base.as_slice(),
                "luma eq4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                plane_scalar.as_slice(),
                plane_simd.as_slice(),
                "luma eq4 mismatch horiz={is_horiz}"
            );
        }
    }

    #[test]
    fn test_deblock_chroma_lt4_parity() {
        let stride = 32;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let cb_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x3333,
            );
            let cr_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x4444,
            );
            let mut cb_scalar = cb_base.clone();
            let mut cr_scalar = cr_base.clone();
            let mut cb_simd = cb_base.clone();
            let mut cr_simd = cr_base.clone();

            let alpha = 18;
            let beta = 10;
            let tc = [1i8, 2, 0, 3];

            deblock_chroma_lt4_scalar(
                &mut cb_scalar.cursor_mut(4, 4),
                &mut cr_scalar.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            deblock_chroma_lt4(
                &mut cb_simd.cursor_mut(4, 4),
                &mut cr_simd.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
                &tc,
            );

            assert_ne!(
                cb_scalar.as_slice(),
                cb_base.as_slice(),
                "cb lt4 never fired horiz={is_horiz}"
            );
            assert_ne!(
                cr_scalar.as_slice(),
                cr_base.as_slice(),
                "cr lt4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                cb_scalar.as_slice(),
                cb_simd.as_slice(),
                "cb lt4 mismatch horiz={is_horiz}"
            );
            assert_eq!(
                cr_scalar.as_slice(),
                cr_simd.as_slice(),
                "cr lt4 mismatch horiz={is_horiz}"
            );
        }
    }

    #[test]
    fn test_deblock_chroma_eq4_parity() {
        let stride = 32;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let cb_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x5555,
            );
            let cr_base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x6666,
            );
            let mut cb_scalar = cb_base.clone();
            let mut cr_scalar = cr_base.clone();
            let mut cb_simd = cb_base.clone();
            let mut cr_simd = cr_base.clone();

            let alpha = 22;
            let beta = 14;

            deblock_chroma_eq4_scalar(
                &mut cb_scalar.cursor_mut(4, 4),
                &mut cr_scalar.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
            );

            deblock_chroma_eq4(
                &mut cb_simd.cursor_mut(4, 4),
                &mut cr_simd.cursor_mut(4, 4),
                step_x,
                step_y,
                alpha,
                beta,
            );

            assert_ne!(
                cb_scalar.as_slice(),
                cb_base.as_slice(),
                "cb eq4 never fired horiz={is_horiz}"
            );
            assert_ne!(
                cr_scalar.as_slice(),
                cr_base.as_slice(),
                "cr eq4 never fired horiz={is_horiz}"
            );
            assert_eq!(
                cb_scalar.as_slice(),
                cb_simd.as_slice(),
                "cb eq4 mismatch horiz={is_horiz}"
            );
            assert_eq!(
                cr_scalar.as_slice(),
                cr_simd.as_slice(),
                "cr eq4 mismatch horiz={is_horiz}"
            );
        }
    }

    /// The single-plane pair the decoder takes when Cb and Cr have different QPs, over
    /// a small grid that includes the zero and negative `tc` gating whole lines off.
    #[test]
    fn test_deblock_chroma_42_parity() {
        let stride = 32;
        let tcs: [[i8; 4]; 5] = [
            [-1, -1, -1, -1],
            [0, 0, 0, 0],
            [-1, 0, 1, 2],
            [1, 2, 0, 3],
            [25, 25, 25, 25],
        ];
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let base = make_edge_plane(
                16,
                16,
                8,
                stride,
                4,
                4,
                8,
                is_horiz,
                EdgeProfile::SmoothStep,
                0x7777,
            );
            for &alpha in &[0i32, 18, 90, 255] {
                for &beta in &[0i32, 10, 18] {
                    for tc in &tcs {
                        let mut a = base.clone();
                        let mut b = base.clone();
                        deblock_chroma_lt42_scalar(
                            &mut a.cursor_mut(4, 4),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        deblock_chroma_lt42(
                            &mut b.cursor_mut(4, 4),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        if alpha >= 12 && beta >= 4 && tc.iter().any(|&t| t > 0) {
                            assert_ne!(
                                a.as_slice(),
                                base.as_slice(),
                                "chroma lt42 never fired alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                            );
                        } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t <= 0) {
                            assert_eq!(
                                a.as_slice(),
                                base.as_slice(),
                                "chroma lt42 unexpectedly fired alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                            );
                        }
                        assert_eq!(
                            a.as_slice(),
                            b.as_slice(),
                            "chroma lt42 alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                        );
                    }

                    let mut a = base.clone();
                    let mut b = base.clone();
                    deblock_chroma_eq42_scalar(
                        &mut a.cursor_mut(4, 4),
                        step_x,
                        step_y,
                        alpha,
                        beta,
                    );
                    deblock_chroma_eq42(&mut b.cursor_mut(4, 4), step_x, step_y, alpha, beta);
                    if alpha >= 12 && beta >= 4 {
                        assert_ne!(
                            a.as_slice(),
                            base.as_slice(),
                            "chroma eq42 never fired alpha={alpha} beta={beta} horiz={is_horiz}"
                        );
                    } else if alpha == 0 || beta == 0 {
                        assert_eq!(
                            a.as_slice(),
                            base.as_slice(),
                            "chroma eq42 unexpectedly fired alpha={alpha} beta={beta} horiz={is_horiz}"
                        );
                    }
                    assert_eq!(
                        a.as_slice(),
                        b.as_slice(),
                        "chroma eq42 alpha={alpha} beta={beta} horiz={is_horiz}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_bs_calc_parity() {
        use crate::encoder::deblocking::bs_calc_scalar;
        crate::simd::detect_cpu_features();

        let mut seed = 0x123456789abcdef0u64;
        let mut rng = move || {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 32) as u32
        };

        for _ in 0..1000 {
            let mut cur_nzc = [0i8; 24];
            for x in cur_nzc.iter_mut() {
                *x = if (rng() % 3) == 0 {
                    (rng() % 16) as i8
                } else {
                    0
                };
            }
            let mut cur_mv = [SMVUnitXY { iMvX: 0, iMvY: 0 }; 16];
            for m in cur_mv.iter_mut() {
                m.iMvX = (rng() as i16) % 100;
                m.iMvY = (rng() as i16) % 100;
            }

            let has_left = (rng() % 2) != 0;
            let mut left_nzc = [0i8; 24];
            let mut left_mv = [SMVUnitXY { iMvX: 0, iMvY: 0 }; 16];
            let left = if has_left {
                for x in left_nzc.iter_mut() {
                    *x = if (rng() % 3) == 0 {
                        (rng() % 16) as i8
                    } else {
                        0
                    };
                }
                for m in left_mv.iter_mut() {
                    m.iMvX = (rng() as i16) % 100;
                    m.iMvY = (rng() as i16) % 100;
                }
                Some((&left_nzc, &left_mv))
            } else {
                None
            };

            let has_top = (rng() % 2) != 0;
            let mut top_nzc = [0i8; 24];
            let mut top_mv = [SMVUnitXY { iMvX: 0, iMvY: 0 }; 16];
            let top = if has_top {
                for x in top_nzc.iter_mut() {
                    *x = if (rng() % 3) == 0 {
                        (rng() % 16) as i8
                    } else {
                        0
                    };
                }
                for m in top_mv.iter_mut() {
                    m.iMvX = (rng() as i16) % 100;
                    m.iMvY = (rng() as i16) % 100;
                }
                Some((&top_nzc, &top_mv))
            } else {
                None
            };

            let inside_masks = [0x00, 0x02, 0xFF];
            let inside = inside_masks[(rng() % 3) as usize];

            let mut bs_expected = [[[0u8; 4]; 4]; 2];
            let mut bs_actual = [[[0u8; 4]; 4]; 2];

            bs_calc_scalar(&cur_nzc, &cur_mv, left, top, inside, &mut bs_expected);
            bs_calc(&cur_nzc, &cur_mv, left, top, inside, &mut bs_actual);

            assert_eq!(bs_actual, bs_expected, "bs_calc mismatch");

            if let Some(tok) = Ssse3Token::try_new() {
                let mut bs_ssse3 = [[[0u8; 4]; 4]; 2];
                bs_calc_ssse3(&cur_nzc, &cur_mv, left, top, inside, &mut bs_ssse3, tok);
                assert_eq!(bs_ssse3, bs_expected, "bs_calc_ssse3 mismatch");
            }
        }
    }

    simd_entry! {
        #[target_feature(enable = "sse2")]
        fn check_transpose_16x8_roundtrip(rows: &[[u8; 8]; 16], _token: Sse2Token) {
            let r0 = _mm_set_epi64x(i64::from_ne_bytes(rows[8]), i64::from_ne_bytes(rows[0]));
            let r1 = _mm_set_epi64x(i64::from_ne_bytes(rows[9]), i64::from_ne_bytes(rows[1]));
            let r2 = _mm_set_epi64x(i64::from_ne_bytes(rows[10]), i64::from_ne_bytes(rows[2]));
            let r3 = _mm_set_epi64x(i64::from_ne_bytes(rows[11]), i64::from_ne_bytes(rows[3]));
            let r4 = _mm_set_epi64x(i64::from_ne_bytes(rows[12]), i64::from_ne_bytes(rows[4]));
            let r5 = _mm_set_epi64x(i64::from_ne_bytes(rows[13]), i64::from_ne_bytes(rows[5]));
            let r6 = _mm_set_epi64x(i64::from_ne_bytes(rows[14]), i64::from_ne_bytes(rows[6]));
            let r7 = _mm_set_epi64x(i64::from_ne_bytes(rows[15]), i64::from_ne_bytes(rows[7]));

            let (c0, c1, c2, c3, c4, c5, c6, c7) =
                transpose_16x8_u8!(r0, r1, r2, r3, r4, r5, r6, r7);

            let cols = [c0, c1, c2, c3, c4, c5, c6, c7];
            for x in 0..8 {
                let col_arr = to16(cols[x]);
                for y in 0..16 {
                    assert_eq!(col_arr[y], rows[y][x], "mismatch at col {x}, row {y}");
                }
            }

            let (r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out) =
                transpose_16x8_u8!(c0, c1, c2, c3, c4, c5, c6, c7);

            let r_outs = [
                r0_out, r1_out, r2_out, r3_out, r4_out, r5_out, r6_out, r7_out,
            ];
            for i in 0..8 {
                let b_lo = to8(r_outs[i]);
                let b_hi = to8(_mm_srli_si128(r_outs[i], 8));
                assert_eq!(b_lo, rows[i], "roundtrip mismatch at row {i}");
                assert_eq!(b_hi, rows[i + 8], "roundtrip mismatch at row {}", i + 8);
            }
        }

        #[target_feature(enable = "sse2")]
        fn check_transpose_chroma_4x8(
            cb_rows: &[[u8; 4]; 8],
            cr_rows: &[[u8; 4]; 8],
            _token: Sse2Token,
        ) {
            let r0 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[0]) as i32,
                u32::from_ne_bytes(cr_rows[0]) as i32,
                0,
                0,
            );
            let r1 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[1]) as i32,
                u32::from_ne_bytes(cr_rows[1]) as i32,
                0,
                0,
            );
            let r2 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[2]) as i32,
                u32::from_ne_bytes(cr_rows[2]) as i32,
                0,
                0,
            );
            let r3 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[3]) as i32,
                u32::from_ne_bytes(cr_rows[3]) as i32,
                0,
                0,
            );
            let r4 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[4]) as i32,
                u32::from_ne_bytes(cr_rows[4]) as i32,
                0,
                0,
            );
            let r5 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[5]) as i32,
                u32::from_ne_bytes(cr_rows[5]) as i32,
                0,
                0,
            );
            let r6 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[6]) as i32,
                u32::from_ne_bytes(cr_rows[6]) as i32,
                0,
                0,
            );
            let r7 = _mm_setr_epi32(
                u32::from_ne_bytes(cb_rows[7]) as i32,
                u32::from_ne_bytes(cr_rows[7]) as i32,
                0,
                0,
            );

            let (t0, t1, t2, t3) = transpose_chroma_4x8_u8(r0, r1, r2, r3, r4, r5, r6, r7);

            let cols = [t0, t1, t2, t3];
            for x in 0..4 {
                let col_arr = to16(cols[x]);
                for y in 0..8 {
                    assert_eq!(col_arr[y], cb_rows[y][x], "cb mismatch at col {x}, row {y}");
                    assert_eq!(
                        col_arr[y + 8],
                        cr_rows[y][x],
                        "cr mismatch at col {x}, row {y}"
                    );
                }
            }

            let cb_pairs = _mm_unpacklo_epi8(t1, t2);
            let cr_pairs = _mm_unpackhi_epi8(t1, t2);
            let mut out_cb = [[0u8; 2]; 8];
            let mut out_cr = [[0u8; 2]; 8];
            st16(out_cb.as_flattened_mut(), cb_pairs);
            st16(out_cr.as_flattened_mut(), cr_pairs);
            for y in 0..8 {
                assert_eq!(
                    out_cb[y],
                    [cb_rows[y][1], cb_rows[y][2]],
                    "out_cb mismatch at row {y}"
                );
                assert_eq!(
                    out_cr[y],
                    [cr_rows[y][1], cr_rows[y][2]],
                    "out_cr mismatch at row {y}"
                );
            }
        }
    }

    #[test]
    fn test_transpose_16x8_roundtrip() {
        let mut rows = [[0u8; 8]; 16];
        for y in 0..16 {
            for x in 0..8 {
                rows[y][x] = (y * 13 + x * 7 + 42) as u8;
            }
        }
        check_transpose_16x8_roundtrip(&rows, sse2_token());
    }

    #[test]
    fn test_transpose_chroma_4x8() {
        let mut cb_rows = [[0u8; 4]; 8];
        let mut cr_rows = [[0u8; 4]; 8];
        for y in 0..8 {
            for x in 0..4 {
                cb_rows[y][x] = (y * 5 + x * 3 + 10) as u8;
                cr_rows[y][x] = (y * 9 + x * 11 + 50) as u8;
            }
        }
        check_transpose_chroma_4x8(&cb_rows, &cr_rows, sse2_token());
    }

    #[test]
    fn test_deblock_edge_masks_parity() {
        let luma_stride = 64usize;
        let luma_center = 20 * luma_stride + 16; // anchor (0, 4) with pad = 16
        let chroma_stride = 32usize;
        let chroma_center = 12 * chroma_stride + 12; // anchor (4, 4) with pad = 8

        let tcs: [[i8; 4]; 7] = [
            [-1, -1, -1, -1],
            [0, 0, 0, 0],
            [-1, 2, -1, 0],
            [0, 0, -1, 3],
            [3, -1, 0, 4],
            [2, 3, 1, 4],
            [25, 25, 25, 25],
        ];
        let profiles = [
            EdgeProfile::SmoothStep,
            EdgeProfile::LowHalfOnly,
            EdgeProfile::HighHalfOnly,
            EdgeProfile::MixedAndExtremes,
        ];
        let alphas = [0i32, 4, 18, 24, 128, 255];
        let betas = [0i32, 3, 6, 12, 18, 255];

        for is_horiz in [true, false] {
            let (l_step_x, l_step_y) = if is_horiz {
                (luma_stride as isize, 1)
            } else {
                (1, luma_stride as isize)
            };
            let (c_step_x, c_step_y) = if is_horiz {
                (chroma_stride as isize, 1)
            } else {
                (1, chroma_stride as isize)
            };

            for profile in profiles {
                let luma_base =
                    make_edge_plane(32, 32, 16, luma_stride, 0, 4, 16, is_horiz, profile, 0x8888)
                        .as_slice()
                        .to_vec();

                let (cb_prof, cr_prof) = match profile {
                    EdgeProfile::LowHalfOnly => (EdgeProfile::SmoothStep, EdgeProfile::SteepAll),
                    EdgeProfile::HighHalfOnly => (EdgeProfile::SteepAll, EdgeProfile::SmoothStep),
                    other => (other, other),
                };
                let cb_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, cb_prof, 0x9999)
                        .as_slice()
                        .to_vec();
                let cr_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, cr_prof, 0xaaaa)
                        .as_slice()
                        .to_vec();
                let c42_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, profile, 0xbbbb)
                        .as_slice()
                        .to_vec();

                for &alpha in &alphas {
                    for &beta in &betas {
                        let smooth_live =
                            profile == EdgeProfile::SmoothStep && alpha >= 12 && beta >= 4;

                        for tc in &tcs {
                            // 1. Luma lt4
                            let mut a = luma_base.clone();
                            let mut b = luma_base.clone();
                            deblock_luma_lt4_scalar(
                                &mut PlaneCursorMut::new(&mut a, luma_center, luma_stride),
                                l_step_x,
                                l_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_luma_lt4(
                                &mut PlaneCursorMut::new(&mut b, luma_center, luma_stride),
                                l_step_x,
                                l_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if smooth_live && tc.iter().any(|&t| t >= 0) {
                                assert_ne!(
                                    a, luma_base,
                                    "luma lt4 never fired alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                                );
                            } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t < 0) {
                                assert_eq!(a, luma_base, "luma lt4 unexpectedly fired");
                            }
                            assert_eq!(a, b, "luma lt4 span_mut mismatch ({profile:?})");

                            // 2. Two-plane chroma lt4
                            let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                            let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                            deblock_chroma_lt4_scalar(
                                &mut PlaneCursorMut::new(&mut cba, chroma_center, chroma_stride),
                                &mut PlaneCursorMut::new(&mut cra, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt4(
                                &mut PlaneCursorMut::new(&mut cbb, chroma_center, chroma_stride),
                                &mut PlaneCursorMut::new(&mut crb, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if alpha >= 12 && beta >= 4 && beta <= 18 && tc.iter().any(|&t| t > 0) {
                                match profile {
                                    EdgeProfile::SmoothStep => {
                                        assert_ne!(cba, cb_base, "cb lt4 never fired");
                                        assert_ne!(cra, cr_base, "cr lt4 never fired");
                                    }
                                    EdgeProfile::LowHalfOnly => {
                                        assert_ne!(cba, cb_base, "cb lt4 low-half never fired");
                                        assert_eq!(cra, cr_base, "cr lt4 should stay gated off");
                                    }
                                    EdgeProfile::HighHalfOnly => {
                                        assert_eq!(cba, cb_base, "cb lt4 should stay gated off");
                                        assert_ne!(cra, cr_base, "cr lt4 high-half never fired");
                                    }
                                    _ => {}
                                }
                            } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t <= 0) {
                                assert_eq!(cba, cb_base);
                                assert_eq!(cra, cr_base);
                            }
                            assert_eq!(cba, cbb, "cb lt4 span_mut mismatch ({profile:?})");
                            assert_eq!(cra, crb, "cr lt4 span_mut mismatch ({profile:?})");

                            // 3. Single-plane chroma lt42
                            let mut a = c42_base.clone();
                            let mut b = c42_base.clone();
                            deblock_chroma_lt42_scalar(
                                &mut PlaneCursorMut::new(&mut a, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt42(
                                &mut PlaneCursorMut::new(&mut b, chroma_center, chroma_stride),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if smooth_live && tc.iter().any(|&t| t > 0) {
                                assert_ne!(a, c42_base, "chroma lt42 never fired");
                            } else if alpha == 0 || beta == 0 || tc.iter().all(|&t| t <= 0) {
                                assert_eq!(a, c42_base, "chroma lt42 unexpectedly fired");
                            }
                            assert_eq!(a, b, "chroma lt42 span_mut mismatch ({profile:?})");
                        }

                        // 4. Luma eq4
                        let mut a = luma_base.clone();
                        let mut b = luma_base.clone();
                        deblock_luma_eq4_scalar(
                            &mut PlaneCursorMut::new(&mut a, luma_center, luma_stride),
                            l_step_x,
                            l_step_y,
                            alpha,
                            beta,
                        );
                        deblock_luma_eq4(
                            &mut PlaneCursorMut::new(&mut b, luma_center, luma_stride),
                            l_step_x,
                            l_step_y,
                            alpha,
                            beta,
                        );
                        if smooth_live {
                            assert_ne!(a, luma_base, "luma eq4 never fired");
                        } else if alpha == 0 || beta == 0 {
                            assert_eq!(a, luma_base, "luma eq4 unexpectedly fired");
                        }
                        assert_eq!(a, b, "luma eq4 span_mut mismatch ({profile:?})");

                        // 5. Two-plane chroma eq4
                        let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                        let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                        deblock_chroma_eq4_scalar(
                            &mut PlaneCursorMut::new(&mut cba, chroma_center, chroma_stride),
                            &mut PlaneCursorMut::new(&mut cra, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        deblock_chroma_eq4(
                            &mut PlaneCursorMut::new(&mut cbb, chroma_center, chroma_stride),
                            &mut PlaneCursorMut::new(&mut crb, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        if alpha >= 12 && beta >= 4 && beta <= 18 {
                            match profile {
                                EdgeProfile::SmoothStep => {
                                    assert_ne!(cba, cb_base, "cb eq4 never fired");
                                    assert_ne!(cra, cr_base, "cr eq4 never fired");
                                }
                                EdgeProfile::LowHalfOnly => {
                                    assert_ne!(cba, cb_base, "cb eq4 low-half never fired");
                                    assert_eq!(cra, cr_base, "cr eq4 should stay gated off");
                                }
                                EdgeProfile::HighHalfOnly => {
                                    assert_eq!(cba, cb_base, "cb eq4 should stay gated off");
                                    assert_ne!(cra, cr_base, "cr eq4 high-half never fired");
                                }
                                _ => {}
                            }
                        } else if alpha == 0 || beta == 0 {
                            assert_eq!(cba, cb_base);
                            assert_eq!(cra, cr_base);
                        }
                        assert_eq!(cba, cbb, "cb eq4 span_mut mismatch ({profile:?})");
                        assert_eq!(cra, crb, "cr eq4 span_mut mismatch ({profile:?})");

                        // 6. Single-plane chroma eq42
                        let mut a = c42_base.clone();
                        let mut b = c42_base.clone();
                        deblock_chroma_eq42_scalar(
                            &mut PlaneCursorMut::new(&mut a, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        deblock_chroma_eq42(
                            &mut PlaneCursorMut::new(&mut b, chroma_center, chroma_stride),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        if smooth_live {
                            assert_ne!(a, c42_base, "chroma eq42 never fired");
                        } else if alpha == 0 || beta == 0 {
                            assert_eq!(a, c42_base, "chroma eq42 unexpectedly fired");
                        }
                        assert_eq!(a, b, "chroma eq42 span_mut mismatch ({profile:?})");
                    }
                }
            }
        }
    }

    #[test]
    fn test_tc_early_out_predicates() {
        for slot in 0..4 {
            for v in i8::MIN..=i8::MAX {
                for &bg in &[i8::MIN, -1, 0, 1, i8::MAX] {
                    let mut tc = [bg; 4];
                    tc[slot] = v;
                    let w = tc_to_u32(&tc);
                    assert_eq!(
                        all_tc_neg_u32(w),
                        tc.iter().all(|&x| x < 0),
                        "all_tc_neg mismatch for {tc:?}"
                    );
                    assert_eq!(
                        all_tc_non_pos_u32(w),
                        tc.iter().all(|&x| x <= 0),
                        "all_tc_non_pos mismatch for {tc:?}"
                    );
                    assert_eq!(
                        tc_has_ge64(w),
                        tc.iter().any(|&x| x >= 64),
                        "tc_has_ge64 mismatch for {tc:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_8bit_deblock_extremes_and_large_tc_parity() {
        crate::simd::detect_cpu_features();
        // Exhaustively verify 8-bit 16-lane luma/chroma lt4 & chroma eq4 (both runtime
        // dispatch and the direct SSE2 fallback kernels) against scalar across [0, 255]
        // extremes, every H.264 tc (0..=27), boundary tc=63, and large-tc fallback
        // (64, 95, 127) with mixed negative/zero/positive lanes in both H and V orientations.
        let stride = 32usize;
        let center = 8 * stride + 8;
        let tc_cases: &[[i8; 4]] = &[
            [-1, 0, 1, 2],
            [0, 0, 0, 0],
            [0, 1, 13, 25],
            [25, 25, 25, 25],
            [63, 63, -1, 0],
            [64, 0, -1, 63],
            [95, 127, 64, 1],
            [127, 127, 127, 127],
        ];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let mut next_u8 = || -> u8 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (seed >> 56) as u8
        };

        for round in 0..24 {
            let mut luma_base = vec![0u8; stride * 32];
            let mut cb_base = vec![0u8; stride * 24];
            let mut cr_base = vec![0u8; stride * 24];
            if round == 0 {
                // Worst-case 0 / 255 checkerboard extremes to exercise saturation and delta=+-159.
                for y in 0..32 {
                    for x in 0..stride {
                        luma_base[y * stride + x] = match (x + y * 3) & 3 {
                            0 => 0,
                            1 => 255,
                            2 => 1,
                            _ => 254,
                        };
                    }
                }
                for y in 0..24 {
                    for x in 0..stride {
                        cb_base[y * stride + x] = if (x ^ y) & 1 == 0 { 0 } else { 255 };
                        cr_base[y * stride + x] = if (x + y) & 1 == 0 { 255 } else { 0 };
                    }
                }
            } else {
                for b in &mut luma_base {
                    *b = next_u8();
                }
                for b in &mut cb_base {
                    *b = next_u8();
                }
                for b in &mut cr_base {
                    *b = next_u8();
                }
            }

            for &(step_x, step_y) in &[(stride as isize, 1isize), (1isize, stride as isize)] {
                for &(alpha, beta) in &[(255, 255), (255, 18), (63, 12), (25, 7), (4, 2)] {
                    for tc in tc_cases {
                        let mut a = luma_base.clone();
                        let mut b = luma_base.clone();
                        deblock_luma_lt4_scalar(
                            &mut PlaneCursorMut::new(&mut a, center, stride),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        deblock_luma_lt4(
                            &mut PlaneCursorMut::new(&mut b, center, stride),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        assert_eq!(a, b, "luma lt4 mismatch round={round} alpha={alpha} beta={beta} tc={tc:?}");

                        let tc_w = tc_to_u32(tc);
                        if !all_tc_neg_u32(tc_w) {
                            let mut sse2 = luma_base.clone();
                            let mut cur = PlaneCursorMut::new(&mut sse2, center, stride);
                            if step_y == 1 {
                                deblock_luma_lt4_h_sse2_fallback(&mut cur, alpha, beta, tc_w);
                            } else {
                                deblock_luma_lt4_v_sse2_fallback(&mut cur, alpha, beta, tc_w);
                            }
                            assert_eq!(
                                a, sse2,
                                "luma lt4 sse2 fallback mismatch round={round} alpha={alpha} beta={beta} tc={tc:?}"
                            );
                        }

                        let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                        let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                        deblock_chroma_lt4_scalar(
                            &mut PlaneCursorMut::new(&mut cba, center, stride),
                            &mut PlaneCursorMut::new(&mut cra, center, stride),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        deblock_chroma_lt4(
                            &mut PlaneCursorMut::new(&mut cbb, center, stride),
                            &mut PlaneCursorMut::new(&mut crb, center, stride),
                            step_x,
                            step_y,
                            alpha,
                            beta,
                            tc,
                        );
                        assert_eq!(cba, cbb, "cb lt4 mismatch round={round} alpha={alpha} beta={beta} tc={tc:?}");
                        assert_eq!(cra, crb, "cr lt4 mismatch round={round} alpha={alpha} beta={beta} tc={tc:?}");

                        if !all_tc_non_pos_u32(tc_w) {
                            let (mut cb_sse2, mut cr_sse2) = (cb_base.clone(), cr_base.clone());
                            let mut cbc = PlaneCursorMut::new(&mut cb_sse2, center, stride);
                            let mut crc = PlaneCursorMut::new(&mut cr_sse2, center, stride);
                            if step_y == 1 {
                                deblock_chroma_lt4_h_sse2_fallback(
                                    &mut cbc, &mut crc, alpha, beta, tc_w,
                                );
                            } else {
                                deblock_chroma_lt4_v_sse2_fallback(
                                    &mut cbc, &mut crc, alpha, beta, tc_w,
                                );
                            }
                            assert_eq!(
                                cba, cb_sse2,
                                "cb lt4 sse2 fallback mismatch round={round} alpha={alpha} beta={beta} tc={tc:?}"
                            );
                            assert_eq!(
                                cra, cr_sse2,
                                "cr lt4 sse2 fallback mismatch round={round} alpha={alpha} beta={beta} tc={tc:?}"
                            );
                        }
                    }

                    let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                    let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                    deblock_chroma_eq4_scalar(
                        &mut PlaneCursorMut::new(&mut cba, center, stride),
                        &mut PlaneCursorMut::new(&mut cra, center, stride),
                        step_x,
                        step_y,
                        alpha,
                        beta,
                    );
                    deblock_chroma_eq4(
                        &mut PlaneCursorMut::new(&mut cbb, center, stride),
                        &mut PlaneCursorMut::new(&mut crb, center, stride),
                        step_x,
                        step_y,
                        alpha,
                        beta,
                    );
                    assert_eq!(cba, cbb, "cb eq4 mismatch round={round} alpha={alpha} beta={beta}");
                    assert_eq!(cra, crb, "cr eq4 mismatch round={round} alpha={alpha} beta={beta}");
                }
            }
        }
    }

    #[test]
    fn test_mv_diff_ge4_x4_parity() {
        let scalar = |a: &[[i16; 2]; 4], b: &[[i16; 2]; 4]| -> u32 {
            let mut out = 0u32;
            for k in 0..4 {
                let dx = (a[k][0] as i32 - b[k][0] as i32).abs();
                let dy = (a[k][1] as i32 - b[k][1] as i32).abs();
                if dx >= 4 || dy >= 4 {
                    out |= 1u32 << (k * 8);
                }
            }
            out
        };

        let edge_cases: &[([[i16; 2]; 4], [[i16; 2]; 4])] = &[
            (
                [[0, 0], [3, -3], [4, 0], [0, -4]],
                [[0, 0], [0, 0], [0, 0], [0, 0]],
            ),
            (
                [
                    [i16::MAX, i16::MIN],
                    [i16::MIN, i16::MAX],
                    [i16::MAX, i16::MAX],
                    [i16::MIN, i16::MIN],
                ],
                [
                    [i16::MIN, i16::MAX],
                    [i16::MAX, i16::MIN],
                    [i16::MAX - 3, i16::MAX - 3],
                    [i16::MIN + 3, i16::MIN + 4],
                ],
            ),
            (
                [[100, -100], [100, -100], [-32765, 32764], [0, 0]],
                [[103, -97], [104, -100], [-32768, 32767], [3, -3]],
            ),
        ];

        for (a, b) in edge_cases {
            assert_eq!(mv_diff_ge4_x4(a, b), scalar(a, b));
        }

        let mut rng = 0xDEAD_BEEF_CAFE_BABEu64;
        let mut next_i16 = || -> i16 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            (rng >> 48) as i16
        };
        for _ in 0..256 {
            let a0 = std::array::from_fn(|_| [next_i16(), next_i16()]);
            let b0 = std::array::from_fn(|i| {
                let d0 = (next_i16() % 9) as i16;
                let d1 = (next_i16() % 9) as i16;
                [a0[i][0].saturating_add(d0), a0[i][1].saturating_add(d1)]
            });
            let a1 = std::array::from_fn(|_| [next_i16(), next_i16()]);
            let b1 = std::array::from_fn(|i| {
                let d0 = (next_i16() % 9) as i16;
                let d1 = (next_i16() % 9) as i16;
                [a1[i][0].saturating_add(d0), a1[i][1].saturating_add(d1)]
            });
            assert_eq!(mv_diff_ge4_x4(&a0, &b0), scalar(&a0, &b0));
            assert_eq!(
                mv_diff_ge4_pair_x4(&a0, &b0, &a1, &b1),
                scalar(&a0, &b0) | scalar(&a1, &b1)
            );
        }
    }
}
