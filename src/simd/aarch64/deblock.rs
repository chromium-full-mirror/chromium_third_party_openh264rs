// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Deblocking — `DeblockLuma{Lt4,Eq4}{V,H}_AArch64_neon` and
//! `DeblockChroma{Lt4,Eq4}{V,H}_AArch64_neon`, `codec/common/arm64/deblocking_aarch64_neon.S`.
//!
//! Byte lanes throughout, not words: the
//! filter conditions are `uabd` and `cmhi` on bytes (`MASK_MATRIX`); the weak
//! filter's `p1`/`q1` update stays in pure 8-bit lanes via `urhadd`/`uhadd`
//! clamped to `[p1 - tc0, p1 + tc0]` with `uqsub`/`uqadd`/`umin`/`umax`; the
//! `p0`/`q0` delta is `usubl`s and a `shl` into words and one `sqrshrn #3` back;
//! and the clip to `[0, 255]` is the `EXTRACT_DELTA_INTO_TWO_PART` trick — the
//! delta split into a non-negative part and a non-positive part so that
//! `uqadd`/`uqsub` saturate it in. The luma strong filter's taps are
//! `uaddl`/`uaddw` sums and `rshrn`s selected with `bsl`, while chroma strong
//! uses pure 8-bit `urhadd(uhadd(...))`.
//!
//! The 16-line filter cores operate directly in NEON registers; vertical edges
//! skip writeback (and any inverse transpose) when no lane is active, while
//! horizontal chroma `lt4` runs branchless over L1-resident rows. For a vertical
//! edge, luma runs both 8x8 byte transposes in parallel in 128-bit NEON lanes
//! (`vtrn1q`/`vtrn2q`) forward and uses an 8-instruction 4x16 `vzip` with
//! stackless lane extraction back for `lt4` (or one parallel `2x 8x8` transpose
//! for `eq4`), while chroma uses an 8-instruction 4x8 `vtrn` forward and
//! 1-instruction `vzip` plus stackless 16-bit lane stores back.
#![deny(unsafe_code)]

use core::arch::aarch64::*;

use super::lanes::{any_set, ld8, ld8_i16, ld16, st8, st16};
use super::neon_token;
use crate::common::deblocking_common::{
    deblock_chroma_eq4_scalar, deblock_chroma_eq42_scalar, deblock_chroma_lt4_scalar,
    deblock_chroma_lt42_scalar, deblock_luma_eq4_scalar, deblock_luma_lt4_scalar,
};
use crate::safe::plane::{BlockRows, PlaneCursorMut, PlaneSpan, PlaneSpanMut};
use crate::simd::{simd_entry, tokens::NeonToken};

// ============================================================================
// Lane helpers
// ============================================================================

/// `MASK_MATRIX`: `|p0 - q0| <= a_max`, `|p1 - p0| <= b_max`, `|q1 - q0| <= b_max`,
/// where `a_max = min(alpha, 256) - 1` and `b_max = min(beta, 256) - 1` for
/// `alpha > 0 && beta > 0` (matching `< alpha` / `< beta` across the full `i32` range).
#[inline]
#[target_feature(enable = "neon")]
fn mask_matrix(
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    a_max: uint8x16_t,
    b_max: uint8x16_t,
) -> uint8x16_t {
    let m = vcgeq_u8(a_max, vabdq_u8(p0, q0));
    let m = vandq_u8(m, vcgeq_u8(b_max, vabdq_u8(p1, p0)));
    vandq_u8(m, vcgeq_u8(b_max, vabdq_u8(q1, q0)))
}

/// 16-lane 8-bit NEON `p1'` / `q1'` filter:
/// `val = (p2 + avg_p0q0) >> 1; out = clamp(val, p1 - tc_masked, p1 + tc_masked)`.
/// Inactive lanes carry `tc_masked == 0`, leaving `p1` unchanged without blending.
/// Bit-exact for all `u8` inputs and all `tc0 in 0..=127`.
#[inline]
#[target_feature(enable = "neon")]
fn deblock_luma_q1_u8(
    p2: uint8x16_t,
    p1: uint8x16_t,
    avg_p0q0: uint8x16_t,
    tc_masked: uint8x16_t,
) -> uint8x16_t {
    let val = vhaddq_u8(p2, avg_p0q0);
    let lo = vqsubq_u8(p1, tc_masked);
    let hi = vqaddq_u8(p1, tc_masked);
    vminq_u8(vmaxq_u8(val, lo), hi)
}

/// `DIFF_LUMA_LT4_P0_Q0`: `(((q0 - p0) << 2) + (p1 - q1) + 4) >> 3`, saturated to a
/// signed byte by `sqrshrn #3`.
#[inline]
#[target_feature(enable = "neon")]
fn lt4_delta(p1: uint8x16_t, p0: uint8x16_t, q0: uint8x16_t, q1: uint8x16_t) -> int8x16_t {
    let lo = vaddq_s16(
        vreinterpretq_s16_u16(vsubl_u8(vget_low_u8(p1), vget_low_u8(q1))),
        vshlq_n_s16::<2>(vreinterpretq_s16_u16(vsubl_u8(
            vget_low_u8(q0),
            vget_low_u8(p0),
        ))),
    );
    let hi = vaddq_s16(
        vreinterpretq_s16_u16(vsubl_high_u8(p1, q1)),
        vshlq_n_s16::<2>(vreinterpretq_s16_u16(vsubl_high_u8(q0, p0))),
    );
    vcombine_s8(vqrshrn_n_s16::<3>(lo), vqrshrn_n_s16::<3>(hi))
}

/// `EXTRACT_DELTA_INTO_TWO_PART`: `delta` as `pos - neg` with both non-negative, so
/// `p0 + delta` is `uqsub(uqadd(p0, pos), neg)` and saturates to `[0, 255]` on
/// either side.
#[inline]
#[target_feature(enable = "neon")]
fn split_delta(delta: int8x16_t) -> (uint8x16_t, uint8x16_t) {
    let raw = vreinterpretq_u8_s8(delta);
    let pos = vandq_u8(raw, vcgezq_s8(delta));
    (pos, vsubq_u8(pos, raw))
}

/// `DIFF_LUMA_EQ4_P2P1P0` on eight lanes: the strong filter's `p0`, `p1` and `p2`
/// for one side, with `p0` already selected between its strong and weak forms by
/// `strong`. Mirror the taps for the `q` side.
#[inline]
#[target_feature(enable = "neon")]
fn eq4_half(
    p3: uint8x8_t,
    p2: uint8x8_t,
    p1: uint8x8_t,
    p0: uint8x8_t,
    q0: uint8x8_t,
    q1: uint8x8_t,
    strong: uint8x8_t,
) -> (uint8x8_t, uint8x8_t, uint8x8_t) {
    let s = vaddq_u16(vaddl_u8(p2, p1), vaddl_u8(p0, q0)); // p2 + p1 + p0 + q0
    let t = vaddq_u16(vshlq_n_u16::<1>(vaddl_u8(p3, p2)), s); // 2 p3 + 3 p2 + p1 + p0 + q0
    let p1n = vrshrn_n_u16::<2>(s);
    let p2n = vrshrn_n_u16::<3>(t);
    let u = vaddq_u16(vsubl_u8(q1, p2), vshlq_n_u16::<1>(s)); // p2 + 2 p1 + 2 p0 + 2 q0 + q1
    let w = vaddw_u8(vaddw_u8(vaddl_u8(p1, q1), p1), p0); // 2 p1 + p0 + q1
    let p0c = vbsl_u8(strong, vrshrn_n_u16::<3>(u), vrshrn_n_u16::<2>(w));
    (p0c, p1n, p2n)
}

#[inline]
#[target_feature(enable = "neon")]
fn eq4_side(
    p3: uint8x16_t,
    p2: uint8x16_t,
    p1: uint8x16_t,
    p0: uint8x16_t,
    q0: uint8x16_t,
    q1: uint8x16_t,
    strong: uint8x16_t,
) -> (uint8x16_t, uint8x16_t, uint8x16_t) {
    let (a0, a1, a2) = eq4_half(
        vget_low_u8(p3),
        vget_low_u8(p2),
        vget_low_u8(p1),
        vget_low_u8(p0),
        vget_low_u8(q0),
        vget_low_u8(q1),
        vget_low_u8(strong),
    );
    let (b0, b1, b2) = eq4_half(
        vget_high_u8(p3),
        vget_high_u8(p2),
        vget_high_u8(p1),
        vget_high_u8(p0),
        vget_high_u8(q0),
        vget_high_u8(q1),
        vget_high_u8(strong),
    );
    (
        vcombine_u8(a0, b0),
        vcombine_u8(a1, b1),
        vcombine_u8(a2, b2),
    )
}

/// Packs four signed `tc` lanes into one native-endian `u32` register value.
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

/// The luma `tc0` vector: each of the four values repeated across its four lines.
#[inline]
#[target_feature(enable = "neon")]
fn tc_luma(tc_w: u32) -> int8x16_t {
    let v = vcreate_s8(tc_w as u64);
    let z = vzip1_s8(v, v);
    let zz = vreinterpretq_s16_s8(vcombine_s8(z, z));
    vreinterpretq_s8_s16(vzip1q_s16(zz, zz))
}

/// The chroma `tc0` vector — each value over two lines, repeated once per plane.
#[inline]
#[target_feature(enable = "neon")]
fn tc_chroma(tc_w: u32) -> int8x16_t {
    let v = vcreate_s8(tc_w as u64);
    let z = vzip1_s8(v, v);
    vcombine_s8(z, z)
}

/// Eight bytes loaded and duplicated into both halves of a 16-lane vector.
#[inline]
#[target_feature(enable = "neon")]
fn ld8_dup(r: &[u8; 8]) -> uint8x16_t {
    let v = ld8(r);
    vcombine_u8(v, v)
}

/// Packs two 4-byte rows into one 8-byte vector (`a` in lanes `0..4`, `b` in `4..8`).
#[inline]
#[target_feature(enable = "neon")]
fn pack_row_pair_4(a: [u8; 4], b: [u8; 4]) -> uint8x8_t {
    super::lanes::pair4_arr(a, b)
}

/// Two independent 8x8 byte transposes executed in parallel in 128-bit NEON lanes
/// (low 8 bytes and high 8 bytes transposed simultaneously). Its own inverse.
#[inline]
#[target_feature(enable = "neon")]
fn transpose_2x_8x8(r: [uint8x16_t; 8]) -> [uint8x16_t; 8] {
    let b0 = vreinterpretq_u16_u8(vtrn1q_u8(r[0], r[1]));
    let b1 = vreinterpretq_u16_u8(vtrn2q_u8(r[0], r[1]));
    let b2 = vreinterpretq_u16_u8(vtrn1q_u8(r[2], r[3]));
    let b3 = vreinterpretq_u16_u8(vtrn2q_u8(r[2], r[3]));
    let b4 = vreinterpretq_u16_u8(vtrn1q_u8(r[4], r[5]));
    let b5 = vreinterpretq_u16_u8(vtrn2q_u8(r[4], r[5]));
    let b6 = vreinterpretq_u16_u8(vtrn1q_u8(r[6], r[7]));
    let b7 = vreinterpretq_u16_u8(vtrn2q_u8(r[6], r[7]));
    let c0 = vreinterpretq_u32_u16(vtrn1q_u16(b0, b2));
    let c2 = vreinterpretq_u32_u16(vtrn2q_u16(b0, b2));
    let c1 = vreinterpretq_u32_u16(vtrn1q_u16(b1, b3));
    let c3 = vreinterpretq_u32_u16(vtrn2q_u16(b1, b3));
    let c4 = vreinterpretq_u32_u16(vtrn1q_u16(b4, b6));
    let c6 = vreinterpretq_u32_u16(vtrn2q_u16(b4, b6));
    let c5 = vreinterpretq_u32_u16(vtrn1q_u16(b5, b7));
    let c7 = vreinterpretq_u32_u16(vtrn2q_u16(b5, b7));
    [
        vreinterpretq_u8_u32(vtrn1q_u32(c0, c4)),
        vreinterpretq_u8_u32(vtrn1q_u32(c1, c5)),
        vreinterpretq_u8_u32(vtrn1q_u32(c2, c6)),
        vreinterpretq_u8_u32(vtrn1q_u32(c3, c7)),
        vreinterpretq_u8_u32(vtrn2q_u32(c0, c4)),
        vreinterpretq_u8_u32(vtrn2q_u32(c1, c5)),
        vreinterpretq_u8_u32(vtrn2q_u32(c2, c6)),
        vreinterpretq_u8_u32(vtrn2q_u32(c3, c7)),
    ]
}

/// Loads a vertical luma edge's 16 rows × 8 taps (`-4..4`) from a pre-cut span and
/// transposes both 8-row halves simultaneously into eight 16-lane tap vectors (`p3..q3`).
#[inline]
#[target_feature(enable = "neon")]
fn load_luma_16x8_transposed(s: &PlaneSpan<'_>) -> [uint8x16_t; 8] {
    let (mut h, t) = s.split_rows::<8, 16>().expect("stride >= 8");
    let lo = [
        ld8(&h.next().expect("row 0")),
        ld8(&h.next().expect("row 1")),
        ld8(&h.next().expect("row 2")),
        ld8(&h.next().expect("row 3")),
        ld8(&h.next().expect("row 4")),
        ld8(&h.next().expect("row 5")),
        ld8(&h.next().expect("row 6")),
        ld8(&h.next().expect("row 7")),
    ];
    transpose_2x_8x8([
        vcombine_u8(lo[0], ld8(&h.next().expect("row 8"))),
        vcombine_u8(lo[1], ld8(&h.next().expect("row 9"))),
        vcombine_u8(lo[2], ld8(&h.next().expect("row 10"))),
        vcombine_u8(lo[3], ld8(&h.next().expect("row 11"))),
        vcombine_u8(lo[4], ld8(&h.next().expect("row 12"))),
        vcombine_u8(lo[5], ld8(&h.next().expect("row 13"))),
        vcombine_u8(lo[6], ld8(&h.next().expect("row 14"))),
        vcombine_u8(lo[7], ld8(&t())),
    ])
}

/// Loads two vertical chroma edges (8 rows × 4 taps `-2..2` each) and transposes both
/// planes in parallel into four 16-lane tap vectors (Cb in lanes `0..8`, Cr in `8..16`).
#[inline]
#[target_feature(enable = "neon")]
fn load_chroma_4x8_transposed(
    sb: &PlaneSpan<'_>,
    sr: &PlaneSpan<'_>,
) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
    let (mut hb, tb) = sb.split_rows::<4, 8>().expect("stride >= 4");
    let (mut hr, tr) = sr.split_rows::<4, 8>().expect("stride >= 4");
    let b = [
        hb.next().expect("cb 0"),
        hb.next().expect("cb 1"),
        hb.next().expect("cb 2"),
        hb.next().expect("cb 3"),
        hb.next().expect("cb 4"),
        hb.next().expect("cb 5"),
        hb.next().expect("cb 6"),
        tb(),
    ];
    let r = [
        hr.next().expect("cr 0"),
        hr.next().expect("cr 1"),
        hr.next().expect("cr 2"),
        hr.next().expect("cr 3"),
        hr.next().expect("cr 4"),
        hr.next().expect("cr 5"),
        hr.next().expect("cr 6"),
        tr(),
    ];
    let p0 = vcombine_u8(pack_row_pair_4(b[0], b[4]), pack_row_pair_4(r[0], r[4]));
    let p1 = vcombine_u8(pack_row_pair_4(b[1], b[5]), pack_row_pair_4(r[1], r[5]));
    let p2 = vcombine_u8(pack_row_pair_4(b[2], b[6]), pack_row_pair_4(r[2], r[6]));
    let p3 = vcombine_u8(pack_row_pair_4(b[3], b[7]), pack_row_pair_4(r[3], r[7]));

    let q0 = vreinterpretq_u16_u8(vtrn1q_u8(p0, p1));
    let q1 = vreinterpretq_u16_u8(vtrn2q_u8(p0, p1));
    let q2 = vreinterpretq_u16_u8(vtrn1q_u8(p2, p3));
    let q3 = vreinterpretq_u16_u8(vtrn2q_u8(p2, p3));

    (
        vreinterpretq_u8_u16(vtrn1q_u16(q0, q2)),
        vreinterpretq_u8_u16(vtrn1q_u16(q1, q3)),
        vreinterpretq_u8_u16(vtrn2q_u16(q0, q2)),
        vreinterpretq_u8_u16(vtrn2q_u16(q1, q3)),
    )
}

/// Single-plane twin of [`load_chroma_4x8_transposed`]: transposes 8 rows × 4 taps and
/// duplicates the result into both 8-lane halves for the shared 16-lane chroma core.
#[inline]
#[target_feature(enable = "neon")]
fn load_chroma42_4x8_transposed(
    s: &PlaneSpan<'_>,
) -> (uint8x16_t, uint8x16_t, uint8x16_t, uint8x16_t) {
    let (mut h, t) = s.split_rows::<4, 8>().expect("stride >= 4");
    let b = [
        h.next().expect("cbcr 0"),
        h.next().expect("cbcr 1"),
        h.next().expect("cbcr 2"),
        h.next().expect("cbcr 3"),
        h.next().expect("cbcr 4"),
        h.next().expect("cbcr 5"),
        h.next().expect("cbcr 6"),
        t(),
    ];
    let p0 = pack_row_pair_4(b[0], b[4]);
    let p1 = pack_row_pair_4(b[1], b[5]);
    let p2 = pack_row_pair_4(b[2], b[6]);
    let p3 = pack_row_pair_4(b[3], b[7]);

    let q0 = vreinterpret_u16_u8(vtrn1_u8(p0, p1));
    let q1 = vreinterpret_u16_u8(vtrn2_u8(p0, p1));
    let q2 = vreinterpret_u16_u8(vtrn1_u8(p2, p3));
    let q3 = vreinterpret_u16_u8(vtrn2_u8(p2, p3));

    let c0 = vreinterpret_u8_u16(vtrn1_u16(q0, q2));
    let c1 = vreinterpret_u8_u16(vtrn1_u16(q1, q3));
    let c2 = vreinterpret_u8_u16(vtrn2_u16(q0, q2));
    let c3 = vreinterpret_u8_u16(vtrn2_u16(q1, q3));
    (
        vcombine_u8(c0, c0),
        vcombine_u8(c1, c1),
        vcombine_u8(c2, c2),
        vcombine_u8(c3, c3),
    )
}

/// Writes sixteen 4-byte `[p1, p0, q0, q1]` quads directly from NEON lanes into
/// columns `2..6` (`-2..2`) of a vertical luma span without a stack staging buffer.
#[inline]
#[target_feature(enable = "neon")]
fn store_luma_v_quads(
    s: &mut PlaneSpanMut<'_>,
    v0: uint32x4_t,
    v1: uint32x4_t,
    v2: uint32x4_t,
    v3: uint32x4_t,
) {
    let (mut h, t) = s.split_rows_mut::<8, 16>().expect("stride >= 8");
    h.next().expect("r0")[2..6].copy_from_slice(&vgetq_lane_u32::<0>(v0).to_ne_bytes());
    h.next().expect("r1")[2..6].copy_from_slice(&vgetq_lane_u32::<1>(v0).to_ne_bytes());
    h.next().expect("r2")[2..6].copy_from_slice(&vgetq_lane_u32::<2>(v0).to_ne_bytes());
    h.next().expect("r3")[2..6].copy_from_slice(&vgetq_lane_u32::<3>(v0).to_ne_bytes());
    h.next().expect("r4")[2..6].copy_from_slice(&vgetq_lane_u32::<0>(v1).to_ne_bytes());
    h.next().expect("r5")[2..6].copy_from_slice(&vgetq_lane_u32::<1>(v1).to_ne_bytes());
    h.next().expect("r6")[2..6].copy_from_slice(&vgetq_lane_u32::<2>(v1).to_ne_bytes());
    h.next().expect("r7")[2..6].copy_from_slice(&vgetq_lane_u32::<3>(v1).to_ne_bytes());
    h.next().expect("r8")[2..6].copy_from_slice(&vgetq_lane_u32::<0>(v2).to_ne_bytes());
    h.next().expect("r9")[2..6].copy_from_slice(&vgetq_lane_u32::<1>(v2).to_ne_bytes());
    h.next().expect("r10")[2..6].copy_from_slice(&vgetq_lane_u32::<2>(v2).to_ne_bytes());
    h.next().expect("r11")[2..6].copy_from_slice(&vgetq_lane_u32::<3>(v2).to_ne_bytes());
    h.next().expect("r12")[2..6].copy_from_slice(&vgetq_lane_u32::<0>(v3).to_ne_bytes());
    h.next().expect("r13")[2..6].copy_from_slice(&vgetq_lane_u32::<1>(v3).to_ne_bytes());
    h.next().expect("r14")[2..6].copy_from_slice(&vgetq_lane_u32::<2>(v3).to_ne_bytes());
    t[2..6].copy_from_slice(&vgetq_lane_u32::<3>(v3).to_ne_bytes());
}

/// Writes eight interleaved `[p0, q0]` pairs directly from NEON lanes into columns
/// `1..3` (`-1..1`) of a vertical chroma span without a stack staging buffer.
#[inline]
#[target_feature(enable = "neon")]
fn store_chroma_4x8_pairs(s: &mut PlaneSpanMut<'_>, pairs: uint8x16_t) {
    let p = vreinterpretq_u16_u8(pairs);
    let (mut h, t) = s.split_rows_mut::<4, 8>().expect("stride >= 4");
    h.next().expect("row 0")[1..3].copy_from_slice(&vgetq_lane_u16::<0>(p).to_ne_bytes());
    h.next().expect("row 1")[1..3].copy_from_slice(&vgetq_lane_u16::<1>(p).to_ne_bytes());
    h.next().expect("row 2")[1..3].copy_from_slice(&vgetq_lane_u16::<2>(p).to_ne_bytes());
    h.next().expect("row 3")[1..3].copy_from_slice(&vgetq_lane_u16::<3>(p).to_ne_bytes());
    h.next().expect("row 4")[1..3].copy_from_slice(&vgetq_lane_u16::<4>(p).to_ne_bytes());
    h.next().expect("row 5")[1..3].copy_from_slice(&vgetq_lane_u16::<5>(p).to_ne_bytes());
    h.next().expect("row 6")[1..3].copy_from_slice(&vgetq_lane_u16::<6>(p).to_ne_bytes());
    t[1..3].copy_from_slice(&vgetq_lane_u16::<7>(p).to_ne_bytes());
}

// ============================================================================
// The 16-line register-to-register filter cores
// ============================================================================

/// `DeblockLumaLt4V_AArch64_neon`'s body, in NEON registers. Returns `true` iff at
/// least one lane passed the filter mask.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn luma_lt4_vec(
    p2: uint8x16_t,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
    q2: uint8x16_t,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) -> bool {
    let a_max = vdupq_n_u8((alpha.min(256) - 1) as u8);
    let b_max = vdupq_n_u8((beta.min(256) - 1) as u8);
    let tc0 = tc_luma(tc_w);
    let (vp1, vp0, vq0, vq1) = (*p1, *p0, *q0, *q1);

    let flag = vandq_u8(
        vcgezq_s8(tc0),
        mask_matrix(vp1, vp0, vq0, vq1, a_max, b_max),
    );
    if !any_set(flag) {
        return false;
    }

    let tc0_u8 = vreinterpretq_u8_s8(tc0);
    let cond_p = vcgeq_u8(b_max, vabdq_u8(p2, vp0));
    let cond_q = vcgeq_u8(b_max, vabdq_u8(q2, vq0));

    let avg_p0q0 = vrhaddq_u8(vp0, vq0);
    let p1n = deblock_luma_q1_u8(p2, vp1, avg_p0q0, vandq_u8(tc0_u8, vandq_u8(cond_p, flag)));
    let q1n = deblock_luma_q1_u8(q2, vq1, avg_p0q0, vandq_u8(tc0_u8, vandq_u8(cond_q, flag)));

    // Subtracting a `0xFF` mask adds 1 per side (`tc_i = tc0 + cond_p + cond_q`).
    let tc_i = vsubq_s8(
        vsubq_s8(tc0, vreinterpretq_s8_u8(cond_p)),
        vreinterpretq_s8_u8(cond_q),
    );
    let d = vminq_s8(
        vmaxq_s8(lt4_delta(vp1, vp0, vq0, vq1), vnegq_s8(tc_i)),
        tc_i,
    );
    let d = vandq_s8(d, vreinterpretq_s8_u8(flag));
    let (pos, neg) = split_delta(d);

    *p1 = p1n;
    *p0 = vqsubq_u8(vqaddq_u8(vp0, pos), neg);
    *q0 = vqaddq_u8(vqsubq_u8(vq0, pos), neg);
    *q1 = q1n;
    true
}

/// `DeblockLumaEq4V_AArch64_neon`'s body, in NEON registers. Returns `true` iff at
/// least one lane passed the filter mask.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn luma_eq4_vec(
    p3: uint8x16_t,
    p2: &mut uint8x16_t,
    p1: &mut uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: &mut uint8x16_t,
    q2: &mut uint8x16_t,
    q3: uint8x16_t,
    alpha: i32,
    beta: i32,
) -> bool {
    let a_max = vdupq_n_u8((alpha.min(256) - 1) as u8);
    let b_max = vdupq_n_u8((beta.min(256) - 1) as u8);
    let (vp2, vp1, vp0) = (*p2, *p1, *p0);
    let (vq0, vq1, vq2) = (*q0, *q1, *q2);

    let mask = mask_matrix(vp1, vp0, vq0, vq1, a_max, b_max);
    if !any_set(mask) {
        return false;
    }
    let small_max = vdupq_n_u8((((alpha >> 2) + 2).min(256) - 1) as u8);
    let small = vcgeq_u8(small_max, vabdq_u8(vp0, vq0));
    let cond_p = vandq_u8(vcgeq_u8(b_max, vabdq_u8(vp2, vp0)), small);
    let cond_q = vandq_u8(vcgeq_u8(b_max, vabdq_u8(vq2, vq0)), small);

    let (p0c, p1n, p2n) = eq4_side(p3, vp2, vp1, vp0, vq0, vq1, cond_p);
    let (q0c, q1n, q2n) = eq4_side(q3, vq2, vq1, vq0, vp0, vp1, cond_q);
    let sel_p = vandq_u8(cond_p, mask);
    let sel_q = vandq_u8(cond_q, mask);

    *p2 = vbslq_u8(sel_p, p2n, vp2);
    *p1 = vbslq_u8(sel_p, p1n, vp1);
    *p0 = vbslq_u8(mask, p0c, vp0);
    *q0 = vbslq_u8(mask, q0c, vq0);
    *q1 = vbslq_u8(sel_q, q1n, vq1);
    *q2 = vbslq_u8(sel_q, q2n, vq2);
    true
}

/// `DeblockChromaLt4V_AArch64_neon`'s body: Cb in the low eight lanes, Cr in the high
/// eight. Returns `(cb_active, cr_active)`.
#[allow(clippy::too_many_arguments)]
#[inline]
#[target_feature(enable = "neon")]
fn chroma_lt4_vec(
    p1: uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: uint8x16_t,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) -> (bool, bool) {
    let a_max = vdupq_n_u8((alpha.min(256) - 1) as u8);
    let b_max = vdupq_n_u8((beta.min(256) - 1) as u8);
    let tc0 = tc_chroma(tc_w);
    let (vp0, vq0) = (*p0, *q0);

    let flag = vandq_u8(vcgtzq_s8(tc0), mask_matrix(p1, vp0, vq0, q1, a_max, b_max));
    if !any_set(flag) {
        return (false, false);
    }
    let d = vminq_s8(vmaxq_s8(lt4_delta(p1, vp0, vq0, q1), vnegq_s8(tc0)), tc0);
    let d = vandq_s8(d, vreinterpretq_s8_u8(flag));
    let (pos, neg) = split_delta(d);

    *p0 = vqsubq_u8(vqaddq_u8(vp0, pos), neg);
    *q0 = vqaddq_u8(vqsubq_u8(vq0, pos), neg);
    (
        vmaxv_u8(vget_low_u8(flag)) != 0,
        vmaxv_u8(vget_high_u8(flag)) != 0,
    )
}

/// `DeblockChromaEq4V_AArch64_neon`'s body: Cb in the low eight lanes, Cr in the high
/// eight. Returns `(cb_active, cr_active)`.
#[inline]
#[target_feature(enable = "neon")]
fn chroma_eq4_vec(
    p1: uint8x16_t,
    p0: &mut uint8x16_t,
    q0: &mut uint8x16_t,
    q1: uint8x16_t,
    alpha: i32,
    beta: i32,
) -> (bool, bool) {
    let a_max = vdupq_n_u8((alpha.min(256) - 1) as u8);
    let b_max = vdupq_n_u8((beta.min(256) - 1) as u8);
    let (vp0, vq0) = (*p0, *q0);

    let mask = mask_matrix(p1, vp0, vq0, q1, a_max, b_max);
    if !any_set(mask) {
        return (false, false);
    }
    // 16-lane pure 8-bit chroma strong filter:
    //   p0' = (2*p1 + p0 + q1 + 2) >> 2 == vrhadd(vhadd(p0, q1), p1)
    let p0_cand = vrhaddq_u8(vhaddq_u8(vp0, q1), p1);
    let q0_cand = vrhaddq_u8(vhaddq_u8(vq0, p1), q1);

    *p0 = vbslq_u8(mask, p0_cand, vp0);
    *q0 = vbslq_u8(mask, q0_cand, vq0);
    (
        vmaxv_u8(vget_low_u8(mask)) != 0,
        vmaxv_u8(vget_high_u8(mask)) != 0,
    )
}

// ============================================================================
// In-place NEON edge kernels
// ============================================================================

simd_entry! {
    #[target_feature(enable = "neon")]
    fn deblock_luma_lt4_h(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: NeonToken,
    ) {
        let mut s = pix.span_mut::<16, 6>(-3, 0);
        let (mut h, r5) = s.split_rows_mut::<16, 6>().expect("stride >= 16");
        let r0 = h.next().expect("row 0");
        let r1 = h.next().expect("row 1");
        let r2 = h.next().expect("row 2");
        let r3 = h.next().expect("row 3");
        let r4 = h.next().expect("row 4");
        let p2 = ld16(r0);
        let mut p1 = ld16(r1);
        let mut p0 = ld16(r2);
        let mut q0 = ld16(r3);
        let mut q1 = ld16(r4);
        let q2 = ld16(r5);
        if luma_lt4_vec(p2, &mut p1, &mut p0, &mut q0, &mut q1, q2, alpha, beta, tc_w) {
            st16(r1, p1);
            st16(r2, p0);
            st16(r3, q0);
            st16(r4, q1);
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_luma_lt4_v(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: NeonToken,
    ) {
        let mut s = pix.span_mut::<8, 16>(0, -4);
        let [_, p2, mut p1, mut p0, mut q0, mut q1, q2, _] =
            load_luma_16x8_transposed(&s.as_ref());
        if luma_lt4_vec(p2, &mut p1, &mut p0, &mut q0, &mut q1, q2, alpha, beta, tc_w) {
            let a0 = vreinterpretq_u16_u8(vzip1q_u8(p1, p0));
            let a1 = vreinterpretq_u16_u8(vzip2q_u8(p1, p0));
            let b0 = vreinterpretq_u16_u8(vzip1q_u8(q0, q1));
            let b1 = vreinterpretq_u16_u8(vzip2q_u8(q0, q1));
            store_luma_v_quads(
                &mut s,
                vreinterpretq_u32_u16(vzip1q_u16(a0, b0)),
                vreinterpretq_u32_u16(vzip2q_u16(a0, b0)),
                vreinterpretq_u32_u16(vzip1q_u16(a1, b1)),
                vreinterpretq_u32_u16(vzip2q_u16(a1, b1)),
            );
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_luma_eq4_h(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: NeonToken,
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
        let p3 = ld16(r0);
        let mut p2 = ld16(r1);
        let mut p1 = ld16(r2);
        let mut p0 = ld16(r3);
        let mut q0 = ld16(r4);
        let mut q1 = ld16(r5);
        let mut q2 = ld16(r6);
        let q3 = ld16(r7);
        if luma_eq4_vec(
            p3, &mut p2, &mut p1, &mut p0, &mut q0, &mut q1, &mut q2, q3, alpha, beta,
        ) {
            st16(r1, p2);
            st16(r2, p1);
            st16(r3, p0);
            st16(r4, q0);
            st16(r5, q1);
            st16(r6, q2);
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_luma_eq4_v(
        pix: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: NeonToken,
    ) {
        let mut s = pix.span_mut::<8, 16>(0, -4);
        let [c0, mut c1, mut c2, mut c3, mut c4, mut c5, mut c6, c7] =
            load_luma_16x8_transposed(&s.as_ref());
        if luma_eq4_vec(
            c0, &mut c1, &mut c2, &mut c3, &mut c4, &mut c5, &mut c6, c7, alpha, beta,
        ) {
            let rows = transpose_2x_8x8([c0, c1, c2, c3, c4, c5, c6, c7]);
            let (mut h, t) = s.split_rows_mut::<8, 16>().expect("stride >= 8");
            for &row in &rows {
                st8(h.next().expect("top row"), vget_low_u8(row));
            }
            for &row in &rows[..7] {
                st8(h.next().expect("bot row"), vget_high_u8(row));
            }
            st8(t, vget_high_u8(rows[7]));
        }
    }

    /// Branchless horizontal chroma `lt4` filter (Cb+Cr paired): avoids horizontal
    /// mask reductions and unpredictable per-plane branches since inactive lanes
    /// write back unchanged values to L1-resident rows.
    #[target_feature(enable = "neon")]
    fn deblock_chroma_lt4_h(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: NeonToken,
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
        let p1 = vcombine_u8(ld8(b0), ld8(r0));
        let vp0 = vcombine_u8(ld8(b1), ld8(r1));
        let vq0 = vcombine_u8(ld8(b2), ld8(r2));
        let q1 = vcombine_u8(ld8(b3), ld8(r3));

        let a_max = vdupq_n_u8((alpha.min(256) - 1) as u8);
        let b_max = vdupq_n_u8((beta.min(256) - 1) as u8);
        let tc0 = tc_chroma(tc_w);
        let flag = vandq_u8(vcgtzq_s8(tc0), mask_matrix(p1, vp0, vq0, q1, a_max, b_max));
        let d = vminq_s8(vmaxq_s8(lt4_delta(p1, vp0, vq0, q1), vnegq_s8(tc0)), tc0);
        let d = vandq_s8(d, vreinterpretq_s8_u8(flag));
        let (pos, neg) = split_delta(d);
        let p0 = vqsubq_u8(vqaddq_u8(vp0, pos), neg);
        let q0 = vqaddq_u8(vqsubq_u8(vq0, pos), neg);

        st8(b1, vget_low_u8(p0));
        st8(b2, vget_low_u8(q0));
        st8(r1, vget_high_u8(p0));
        st8(r2, vget_high_u8(q0));
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_lt4_v(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: NeonToken,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
        let (t0, mut t1, mut t2, t3) = load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());
        let (mod_cb, mod_cr) = chroma_lt4_vec(t0, &mut t1, &mut t2, t3, alpha, beta, tc_w);
        if mod_cb {
            store_chroma_4x8_pairs(&mut sb, vzip1q_u8(t1, t2));
        }
        if mod_cr {
            store_chroma_4x8_pairs(&mut sr, vzip2q_u8(t1, t2));
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_eq4_h(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: NeonToken,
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
        let p1 = vcombine_u8(ld8(b0), ld8(r0));
        let mut p0 = vcombine_u8(ld8(b1), ld8(r1));
        let mut q0 = vcombine_u8(ld8(b2), ld8(r2));
        let q1 = vcombine_u8(ld8(b3), ld8(r3));
        let (mod_cb, mod_cr) = chroma_eq4_vec(p1, &mut p0, &mut q0, q1, alpha, beta);
        if mod_cb {
            st8(b1, vget_low_u8(p0));
            st8(b2, vget_low_u8(q0));
        }
        if mod_cr {
            st8(r1, vget_high_u8(p0));
            st8(r2, vget_high_u8(q0));
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_eq4_v(
        cb: &mut PlaneCursorMut<'_>,
        cr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: NeonToken,
    ) {
        let (mut sb, mut sr) = (cb.span_mut::<4, 8>(0, -2), cr.span_mut::<4, 8>(0, -2));
        let (t0, mut t1, mut t2, t3) = load_chroma_4x8_transposed(&sb.as_ref(), &sr.as_ref());
        let (mod_cb, mod_cr) = chroma_eq4_vec(t0, &mut t1, &mut t2, t3, alpha, beta);
        if mod_cb {
            store_chroma_4x8_pairs(&mut sb, vzip1q_u8(t1, t2));
        }
        if mod_cr {
            store_chroma_4x8_pairs(&mut sr, vzip2q_u8(t1, t2));
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_lt42_h(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: NeonToken,
    ) {
        let mut s = cbcr.span_mut::<8, 4>(-2, 0);
        let (mut h, r3) = s.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (r0, r1, r2) = (
            h.next().expect("row 0"),
            h.next().expect("row 1"),
            h.next().expect("row 2"),
        );
        let p1 = ld8_dup(r0);
        let mut p0 = ld8_dup(r1);
        let mut q0 = ld8_dup(r2);
        let q1 = ld8_dup(r3);
        let (modified, _) = chroma_lt4_vec(p1, &mut p0, &mut q0, q1, alpha, beta, tc_w);
        if modified {
            st8(r1, vget_low_u8(p0));
            st8(r2, vget_low_u8(q0));
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_lt42_v(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        tc_w: u32,
        _token: NeonToken,
    ) {
        let mut s = cbcr.span_mut::<4, 8>(0, -2);
        let (t0, mut t1, mut t2, t3) = load_chroma42_4x8_transposed(&s.as_ref());
        let (modified, _) = chroma_lt4_vec(t0, &mut t1, &mut t2, t3, alpha, beta, tc_w);
        if modified {
            store_chroma_4x8_pairs(&mut s, vzip1q_u8(t1, t2));
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_eq42_h(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: NeonToken,
    ) {
        let mut s = cbcr.span_mut::<8, 4>(-2, 0);
        let (mut h, r3) = s.split_rows_mut::<8, 4>().expect("stride >= 8");
        let (r0, r1, r2) = (
            h.next().expect("row 0"),
            h.next().expect("row 1"),
            h.next().expect("row 2"),
        );
        let p1 = ld8_dup(r0);
        let mut p0 = ld8_dup(r1);
        let mut q0 = ld8_dup(r2);
        let q1 = ld8_dup(r3);
        let (modified, _) = chroma_eq4_vec(p1, &mut p0, &mut q0, q1, alpha, beta);
        if modified {
            st8(r1, vget_low_u8(p0));
            st8(r2, vget_low_u8(q0));
        }
    }

    #[target_feature(enable = "neon")]
    fn deblock_chroma_eq42_v(
        cbcr: &mut PlaneCursorMut<'_>,
        alpha: i32,
        beta: i32,
        _token: NeonToken,
    ) {
        let mut s = cbcr.span_mut::<4, 8>(0, -2);
        let (t0, mut t1, mut t2, t3) = load_chroma42_4x8_transposed(&s.as_ref());
        let (modified, _) = chroma_eq4_vec(t0, &mut t1, &mut t2, t3, alpha, beta);
        if modified {
            store_chroma_4x8_pairs(&mut s, vzip1q_u8(t1, t2));
        }
    }
}

// ============================================================================
// Out-of-line H/V entry points & inlined edge-direction wrappers
// ============================================================================
//
// Preconditions: the scalar twin addresses in flat byte offsets, so any `(step_x, step_y)`
// pair is meaningful to it. These wrappers address in 2D through the cursor, so the
// direction guard testing `step_y == 1` / `step_x == 1` is only half the contract: the
// other step must also be the cursor's own stride, which the `debug_assert!`s keep true.
//
// The public wrappers are `#[inline(always)]` so callers with compile-time H vs V
// direction fold away the branch and pass `tc_w: u32` in a register without inlining
// the NEON bodies into every macroblock call site.

#[inline(never)]
fn deblock_luma_lt4_h_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_luma_lt4_h(pix, alpha, beta, tc_w, neon_token());
}

#[inline(never)]
fn deblock_luma_lt4_v_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_luma_lt4_v(pix, alpha, beta, tc_w, neon_token());
}

#[inline(never)]
fn deblock_luma_eq4_h_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_luma_eq4_h(pix, alpha, beta, neon_token());
}

#[inline(never)]
fn deblock_luma_eq4_v_call(pix: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_luma_eq4_v(pix, alpha, beta, neon_token());
}

#[inline(never)]
fn deblock_chroma_lt4_h_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_chroma_lt4_h(cb, cr, alpha, beta, tc_w, neon_token());
}

#[inline(never)]
fn deblock_chroma_lt4_v_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
    tc_w: u32,
) {
    deblock_chroma_lt4_v(cb, cr, alpha, beta, tc_w, neon_token());
}

#[inline(never)]
fn deblock_chroma_eq4_h_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_h(cb, cr, alpha, beta, neon_token());
}

#[inline(never)]
fn deblock_chroma_eq4_v_call(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_v(cb, cr, alpha, beta, neon_token());
}

#[inline(never)]
fn deblock_chroma_lt42_h_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_chroma_lt42_h(cbcr, alpha, beta, tc_w, neon_token());
}

#[inline(never)]
fn deblock_chroma_lt42_v_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32, tc_w: u32) {
    deblock_chroma_lt42_v(cbcr, alpha, beta, tc_w, neon_token());
}

#[inline(never)]
fn deblock_chroma_eq42_h_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_chroma_eq42_h(cbcr, alpha, beta, neon_token());
}

#[inline(never)]
fn deblock_chroma_eq42_v_call(cbcr: &mut PlaneCursorMut<'_>, alpha: i32, beta: i32) {
    deblock_chroma_eq42_v(cbcr, alpha, beta, neon_token());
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

/// `DeblockLumaLt4V_AArch64_neon` / `DeblockLumaLt4H_AArch64_neon`.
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
    if step_y == 1 && pix.stride() >= 16 {
        debug_assert_eq!(step_x, pix.stride() as isize);
        deblock_luma_lt4_h_call(pix, alpha, beta, tc_w);
    } else if step_x == 1 && pix.stride() >= 8 {
        debug_assert_eq!(step_y, pix.stride() as isize);
        deblock_luma_lt4_v_call(pix, alpha, beta, tc_w);
    } else {
        deblock_luma_lt4_scalar_cold(pix, step_x, step_y, alpha, beta, tc);
    }
}

/// `DeblockLumaEq4V_AArch64_neon` / `DeblockLumaEq4H_AArch64_neon`.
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
    if step_y == 1 && pix.stride() >= 16 {
        debug_assert_eq!(step_x, pix.stride() as isize);
        deblock_luma_eq4_h_call(pix, alpha, beta);
    } else if step_x == 1 && pix.stride() >= 8 {
        debug_assert_eq!(step_y, pix.stride() as isize);
        deblock_luma_eq4_v_call(pix, alpha, beta);
    } else {
        deblock_luma_eq4_scalar_cold(pix, step_x, step_y, alpha, beta);
    }
}

/// `DeblockChromaLt4V_AArch64_neon` / `DeblockChromaLt4H_AArch64_neon`.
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
    if step_y == 1 && cb.stride() >= 8 && cr.stride() >= 8 {
        debug_assert_eq!(step_x, cb.stride() as isize);
        debug_assert_eq!(step_x, cr.stride() as isize);
        deblock_chroma_lt4_h_call(cb, cr, alpha, beta, tc_w);
    } else if step_x == 1 && cb.stride() >= 4 && cr.stride() >= 4 {
        debug_assert_eq!(step_y, cb.stride() as isize);
        debug_assert_eq!(step_y, cr.stride() as isize);
        deblock_chroma_lt4_v_call(cb, cr, alpha, beta, tc_w);
    } else {
        deblock_chroma_lt4_scalar_cold(cb, cr, step_x, step_y, alpha, beta, tc);
    }
}

/// `DeblockChromaEq4V_AArch64_neon` / `DeblockChromaEq4H_AArch64_neon`.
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
    if step_y == 1 && cb.stride() >= 8 && cr.stride() >= 8 {
        debug_assert_eq!(step_x, cb.stride() as isize);
        debug_assert_eq!(step_x, cr.stride() as isize);
        deblock_chroma_eq4_h_call(cb, cr, alpha, beta);
    } else if step_x == 1 && cb.stride() >= 4 && cr.stride() >= 4 {
        debug_assert_eq!(step_y, cb.stride() as isize);
        debug_assert_eq!(step_y, cr.stride() as isize);
        deblock_chroma_eq4_v_call(cb, cr, alpha, beta);
    } else {
        deblock_chroma_eq4_scalar_cold(cb, cr, step_x, step_y, alpha, beta);
    }
}

// ============================================================================
// Single-plane chroma (the `*2` variants)
// ============================================================================
//
// The decoder takes this pair when Cb and Cr carry different QPs: each plane then has
// its own `alpha`, `beta` and `tc`. Upstream has no assembly for it — the `*2_c` bodies
// in `codec/common/src/deblocking_common.cpp` are the only implementations — but the
// 16-line chroma core is two independent eight-lane halves and `tc_chroma` repeats the
// same four values over each, so one plane's eight lines filter correctly with their
// taps duplicated into both halves. Only the low half is written back.

/// `DeblockChromaLt4V2_c` / `DeblockChromaLt4H2_c`, on one plane.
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
    if step_y == 1 && cbcr.stride() >= 8 {
        debug_assert_eq!(step_x, cbcr.stride() as isize);
        deblock_chroma_lt42_h_call(cbcr, alpha, beta, tc_w);
    } else if step_x == 1 && cbcr.stride() >= 4 {
        debug_assert_eq!(step_y, cbcr.stride() as isize);
        deblock_chroma_lt42_v_call(cbcr, alpha, beta, tc_w);
    } else {
        deblock_chroma_lt42_scalar_cold(cbcr, step_x, step_y, alpha, beta, tc);
    }
}

/// `DeblockChromaEq4V2_c` / `DeblockChromaEq4H2_c`, on one plane.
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
    if step_y == 1 && cbcr.stride() >= 8 {
        debug_assert_eq!(step_x, cbcr.stride() as isize);
        deblock_chroma_eq42_h_call(cbcr, alpha, beta);
    } else if step_x == 1 && cbcr.stride() >= 4 {
        debug_assert_eq!(step_y, cbcr.stride() as isize);
        deblock_chroma_eq42_v_call(cbcr, alpha, beta);
    } else {
        deblock_chroma_eq42_scalar_cold(cbcr, step_x, step_y, alpha, beta);
    }
}

// ============================================================================
// Boundary strength
// ============================================================================
//
// `DeblockingBSCalcEnc_AArch64_neon`, `codec/common/arm64/deblocking_aarch64_neon.S`,
// built there from the `BS_NZC_CHECK` and `BS_MV_CHECK` macros. Both directions'
// sixteen edge positions in one pass: `2` where either 4x4 block has a non-zero
// coefficient count, else `1` where the two motion vectors differ by at least a whole
// sample in either component, else `0`.
//
// The column-major rearrangement of the counts is one `tbl` — the asm's `ins`/`zip1`
// permutation in one instruction. The counts are combined with `orr` and tested against
// zero, which is the scalar's `(a | b) != 0` and cannot overflow a lane, so it holds for
// raw counts as well as normalised ones. The motion-vector difference is a saturating
// subtraction each way and the larger of the two, not `sabd`; see [`mv_ge4`].
//
// Both neighbours arrive as plain arrays the caller looked up through the macroblock
// window, so nothing assumes one contiguous macroblock array or a single reference frame,
// and an absent neighbour (`None`) is defined to give zero.

use crate::encoder::encoder_context::SMVUnitXY;

/// The 4x4 transpose of a macroblock's sixteen block indices: entry `j` is block
/// `4 * (j % 4) + j / 4`, so the four vertical-edge positions of one column land in
/// one word. The asm builds it with two `ins`/`zip1` rounds; `tbl` is the same
/// permutation in one instruction.
const COLUMN_MAJOR: [u8; 16] = [0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15];

/// Four bytes into lanes 12..16, the rest zero — where `ext #12` picks the
/// neighbouring macroblock's edge column up from.
#[inline]
#[target_feature(enable = "neon")]
fn edge_word(w: u32) -> uint8x16_t {
    vreinterpretq_u8_u32(vsetq_lane_u32::<3>(w, vdupq_n_u32(0)))
}

/// The four counts at `idx` of a neighbour's table, as one word.
#[inline]
fn nzc_word(nzc: &[i8; 24], idx: [usize; 4]) -> u32 {
    u32::from_ne_bytes(idx.map(|i| nzc[i] as u8))
}

/// A macroblock's sixteen luma counts as bytes. Only their non-zero-ness is read, so
/// the sign the C++ never sets in them cannot matter.
#[inline]
fn nzc_word_bytes(nzc: &[i8; 24]) -> [u8; 16] {
    std::array::from_fn(|i| nzc[i] as u8)
}

/// `BS_NZC_CHECK`'s tail: `2` wherever either of the two blocks has a coefficient.
#[inline]
#[target_feature(enable = "neon")]
fn nzc_term(cur: uint8x16_t, prev: uint8x16_t) -> uint8x16_t {
    let both = vorrq_u8(cur, prev);
    vandq_u8(vtstq_u8(both, both), vdupq_n_u8(2))
}

/// The `k`-th group of four motion vectors, as eight halfword lanes.
#[inline]
#[target_feature(enable = "neon")]
fn ld_mv4<const K: usize>(mv: &[SMVUnitXY; 16]) -> int16x8_t {
    const { assert!(K < 4, "a macroblock holds four groups of four vectors") };
    gather_mv4(mv, [4 * K, 4 * K + 1, 4 * K + 2, 4 * K + 3])
}

/// Four motion vectors gathered from scattered indices — the left neighbour's last
/// column, which is the one place the asm's contiguous `ld1` cannot serve.
#[inline]
#[target_feature(enable = "neon")]
fn gather_mv4(mv: &[SMVUnitXY; 16], idx: [usize; 4]) -> int16x8_t {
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
/// `|a - b| >= 4` is a saturating subtraction each way and the larger of the two, not
/// `sabd`: `sabd` wraps for a difference past `i16::MAX`, where saturation clamps to
/// `i16::MAX` — still at or above 4 — so this answers the scalar's `i32` question over the
/// whole `i16` range.
#[inline]
#[target_feature(enable = "neon")]
fn mv_ge4(a: int16x8_t, b: int16x8_t) -> uint16x8_t {
    let d = vmaxq_s16(vqsubq_s16(a, b), vqsubq_s16(b, a));
    vcgeq_s16(d, vdupq_n_s16(4))
}

/// The four groups' comparisons folded to sixteen `1`/`0` bytes: `pmax` pairs each
/// vector's two components together, then the halfword masks narrow to bytes.
#[inline]
#[target_feature(enable = "neon")]
fn mv_term(m: [uint16x8_t; 4]) -> uint8x16_t {
    let lo = vpmaxq_u16(m[0], m[1]);
    let hi = vpmaxq_u16(m[2], m[3]);
    vandq_u8(vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)), vdupq_n_u8(1))
}

/// The per-direction mask: the macroblock edge kept or cleared, the three interior
/// edges reduced to what this macroblock kind's rule allows. See
/// [`bs_calc`] for what the caller puts in `inside`.
#[inline]
#[target_feature(enable = "neon")]
fn bs_mask(edge_present: bool, inside: u8) -> uint8x16_t {
    let mut m = [inside; 16];
    m[..4].fill(if edge_present { 0xFF } else { 0 });
    ld16(&m)
}

/// `DeblockingBSCalcEnc_AArch64_neon` — the deblocking boundary strengths of one
/// macroblock, both directions, from plain per-macroblock data.
///
/// `bs[0]` is the vertical (left-hand) edges and `bs[1]` the horizontal (top) ones;
/// within each, `[0]` is the macroblock boundary and `[1..4]` the interior edges, and
/// the four bytes of each are the positions along it. A `None` neighbour gives `0`
/// across that macroblock edge, which is what `DeblockingBSCalc_c` writes when the
/// boundary flag is clear.
///
/// `inside` is ANDed into the interior edges, and is where the three macroblock kinds
/// differ: `0xFF` for a partitioned inter macroblock (`DeblockingBSInsideMBNormal`),
/// `0x02` for `MB_TYPE_16x16`, whose rule is the coefficient term alone
/// (`DeblockingBSInsideMBAvsbase`), and `0x00` for `MB_TYPE_SKIP`, which has no interior
/// edges. On the data the encoder produces the last two masks change nothing — a 16x16
/// partition replicates one vector to all sixteen blocks, so the vector term is already
/// zero, and a skip macroblock has neither coefficients nor differing vectors — but they
/// are applied regardless.
///
/// Nothing here reads a reference index; neither does the scalar it must match.
pub fn bs_calc(
    cur_nzc: &[i8; 24],
    cur_mv: &[SMVUnitXY; 16],
    left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    inside: u8,
    bs: &mut [[[u8; 4]; 4]; 2],
) {
    bs_calc_neon(cur_nzc, cur_mv, left, top, inside, bs, neon_token())
}

/// For four `[dx, dy]` MV pairs, returns a packed `u32` whose byte `k` is `1` iff
/// `|a[k][0] - b[k][0]| >= 4 || |a[k][1] - b[k][1]| >= 4`, else `0`.
#[inline(always)]
pub fn mv_diff_ge4_x4(a: &[[i16; 2]; 4], b: &[[i16; 2]; 4]) -> u32 {
    mv_diff_ge4_x4_neon(a, b, neon_token())
}

/// Logical OR of `mv_diff_ge4_x4(a0, b0)` and `mv_diff_ge4_x4(a1, b1)`.
#[inline(always)]
pub fn mv_diff_ge4_pair_x4(
    a0: &[[i16; 2]; 4],
    b0: &[[i16; 2]; 4],
    a1: &[[i16; 2]; 4],
    b1: &[[i16; 2]; 4],
) -> u32 {
    mv_diff_ge4_pair_x4_neon(a0, b0, a1, b1, neon_token())
}

simd_entry! {
#[target_feature(enable = "neon")]
fn mv_diff_ge4_x4_neon(a: &[[i16; 2]; 4], b: &[[i16; 2]; 4], _token: NeonToken) -> u32 {
    let gt = mv_ge4(ld8_i16(a.as_flattened()), ld8_i16(b.as_flattened()));
    let pair = vpmaxq_u16(gt, gt);
    let bytes = vand_u8(vmovn_u16(pair), vdup_n_u8(1));
    vget_lane_u32::<0>(vreinterpret_u32_u8(bytes))
}

#[target_feature(enable = "neon")]
fn mv_diff_ge4_pair_x4_neon(
    a0: &[[i16; 2]; 4],
    b0: &[[i16; 2]; 4],
    a1: &[[i16; 2]; 4],
    b1: &[[i16; 2]; 4],
    _token: NeonToken,
) -> u32 {
    let gt0 = mv_ge4(ld8_i16(a0.as_flattened()), ld8_i16(b0.as_flattened()));
    let gt1 = mv_ge4(ld8_i16(a1.as_flattened()), ld8_i16(b1.as_flattened()));
    let pair = vpmaxq_u16(vorrq_u16(gt0, gt1), vdupq_n_u16(0));
    let bytes = vand_u8(vmovn_u16(pair), vdup_n_u8(1));
    vget_lane_u32::<0>(vreinterpret_u32_u8(bytes))
}
}

simd_entry! {
#[target_feature(enable = "neon")]
fn bs_calc_neon(
    cur_nzc: &[i8; 24],
    cur_mv: &[SMVUnitXY; 16],
    left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    inside: u8,
    bs: &mut [[[u8; 4]; 4]; 2],
    _token: NeonToken,
) {
    // The counts, in both orders: raster for the horizontal edges, column-major for
    // the vertical ones. Only the sixteen luma entries take part.
    let rows = ld16(&nzc_word_bytes(cur_nzc));
    let cols = vqtbl1q_u8(rows, ld16(&COLUMN_MAJOR));

    // `ext #12` slides the neighbour's edge column in ahead of this macroblock's own
    // first three columns, so lane `i` meets the block across its edge.
    let prev_rows = vextq_u8::<12>(
        edge_word(top.map_or(0, |(n, _)| nzc_word(n, [12, 13, 14, 15]))),
        rows,
    );
    let prev_cols = vextq_u8::<12>(
        edge_word(left.map_or(0, |(n, _)| nzc_word(n, [3, 7, 11, 15]))),
        cols,
    );

    // The vectors, likewise: four rows of four, and their 4x4 transpose.
    let (r0, r1, r2, r3) = (
        ld_mv4::<0>(cur_mv),
        ld_mv4::<1>(cur_mv),
        ld_mv4::<2>(cur_mv),
        ld_mv4::<3>(cur_mv),
    );
    let (z0, z1) = (
        vreinterpretq_s16_u32(vzip1q_u32(
            vreinterpretq_u32_s16(r0),
            vreinterpretq_u32_s16(r2),
        )),
        vreinterpretq_s16_u32(vzip2q_u32(
            vreinterpretq_u32_s16(r0),
            vreinterpretq_u32_s16(r2),
        )),
    );
    let (z2, z3) = (
        vreinterpretq_s16_u32(vzip1q_u32(
            vreinterpretq_u32_s16(r1),
            vreinterpretq_u32_s16(r3),
        )),
        vreinterpretq_s16_u32(vzip2q_u32(
            vreinterpretq_u32_s16(r1),
            vreinterpretq_u32_s16(r3),
        )),
    );
    let (c0, c1) = (
        vreinterpretq_s16_u32(vzip1q_u32(
            vreinterpretq_u32_s16(z0),
            vreinterpretq_u32_s16(z2),
        )),
        vreinterpretq_s16_u32(vzip2q_u32(
            vreinterpretq_u32_s16(z0),
            vreinterpretq_u32_s16(z2),
        )),
    );
    let (c2, c3) = (
        vreinterpretq_s16_u32(vzip1q_u32(
            vreinterpretq_u32_s16(z1),
            vreinterpretq_u32_s16(z3),
        )),
        vreinterpretq_s16_u32(vzip2q_u32(
            vreinterpretq_u32_s16(z1),
            vreinterpretq_u32_s16(z3),
        )),
    );

    let zero_mv = vdupq_n_s16(0);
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

    // `umax`: the coefficient term is 2 and the vector term 1, so the larger is the
    // scalar's "2 if either block has a coefficient, else 1 if the vectors differ".
    let vertical = vandq_u8(
        vmaxq_u8(nzc_term(cols, prev_cols), mv_cols),
        bs_mask(left.is_some(), inside),
    );
    let horizontal = vandq_u8(
        vmaxq_u8(nzc_term(rows, prev_rows), mv_rows),
        bs_mask(top.is_some(), inside),
    );

    let (v, h) = bs.split_at_mut(1);
    st16(v[0].as_flattened_mut(), vertical);
    st16(h[0].as_flattened_mut(), horizontal);
}
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::super::lanes::to16;
    use super::*;
    use crate::safe::plane::PaddedPlane;

    fn make_test_plane(w: usize, h: usize, pad: usize, stride: usize) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, (((x * 17) ^ (y * 31) ^ 0x5a) & 0xff) as u8);
            }
        }
        p
    }

    fn lcg(seed: &mut u64) -> u32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (*seed >> 32) as u32
    }

    /// Noise of amplitude `amp` around a slow ramp — what a reconstructed picture looks
    /// like near a block edge that the filter will actually touch. A pure-noise plane
    /// takes the early-out on nearly every line and tests the compare and nothing else.
    fn smooth_plane(
        w: usize,
        h: usize,
        pad: usize,
        stride: usize,
        amp: u32,
        seed: &mut u64,
    ) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                let base = 96 + ((x + y + 64) / 4) as u32;
                p.set(x, y, (base + lcg(seed) % (amp + 1)).min(255) as u8);
            }
        }
        p
    }

    fn assert_planes_equal(a: &PaddedPlane, b: &PaddedPlane, what: &str) {
        assert_eq!(a.as_slice(), b.as_slice(), "{what}");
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
            let mut a = make_test_plane(32, 32, 16, stride);
            let mut b = a.clone();
            let tc = [2i8, 3, 1, 4];
            deblock_luma_lt4_scalar(&mut a.cursor_mut(8, 8), step_x, step_y, 20, 12, &tc);
            deblock_luma_lt4(&mut b.cursor_mut(8, 8), step_x, step_y, 20, 12, &tc);
            assert_planes_equal(&a, &b, &format!("luma lt4 horiz={is_horiz}"));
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
            let mut a = make_test_plane(32, 32, 16, stride);
            let mut b = a.clone();
            deblock_luma_eq4_scalar(&mut a.cursor_mut(8, 8), step_x, step_y, 24, 15);
            deblock_luma_eq4(&mut b.cursor_mut(8, 8), step_x, step_y, 24, 15);
            assert_planes_equal(&a, &b, &format!("luma eq4 horiz={is_horiz}"));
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
            let mut cb_a = make_test_plane(16, 16, 8, stride);
            let mut cr_a = make_test_plane(16, 16, 8, stride);
            let mut cb_b = cb_a.clone();
            let mut cr_b = cr_a.clone();
            let tc = [1i8, 2, 0, 3];
            deblock_chroma_lt4_scalar(
                &mut cb_a.cursor_mut(4, 4),
                &mut cr_a.cursor_mut(4, 4),
                step_x,
                step_y,
                18,
                10,
                &tc,
            );
            deblock_chroma_lt4(
                &mut cb_b.cursor_mut(4, 4),
                &mut cr_b.cursor_mut(4, 4),
                step_x,
                step_y,
                18,
                10,
                &tc,
            );
            assert_planes_equal(&cb_a, &cb_b, &format!("chroma lt4 cb horiz={is_horiz}"));
            assert_planes_equal(&cr_a, &cr_b, &format!("chroma lt4 cr horiz={is_horiz}"));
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
            let mut cb_a = make_test_plane(16, 16, 8, stride);
            let mut cr_a = make_test_plane(16, 16, 8, stride);
            let mut cb_b = cb_a.clone();
            let mut cr_b = cr_a.clone();
            deblock_chroma_eq4_scalar(
                &mut cb_a.cursor_mut(4, 4),
                &mut cr_a.cursor_mut(4, 4),
                step_x,
                step_y,
                22,
                14,
            );
            deblock_chroma_eq4(
                &mut cb_b.cursor_mut(4, 4),
                &mut cr_b.cursor_mut(4, 4),
                step_x,
                step_y,
                22,
                14,
            );
            assert_planes_equal(&cb_a, &cb_b, &format!("chroma eq4 cb horiz={is_horiz}"));
            assert_planes_equal(&cr_a, &cr_b, &format!("chroma eq4 cr horiz={is_horiz}"));
        }
    }

    /// The single-plane pair the decoder takes when Cb and Cr have different QPs.
    #[test]
    fn test_deblock_chroma_42_parity() {
        let stride = 32;
        for is_horiz in [true, false] {
            let (step_x, step_y) = if is_horiz {
                (stride as isize, 1)
            } else {
                (1, stride as isize)
            };
            let tc = [1i8, 2, 0, 3];

            let mut a = make_test_plane(16, 16, 8, stride);
            let mut b = a.clone();
            deblock_chroma_lt42_scalar(&mut a.cursor_mut(4, 4), step_x, step_y, 18, 10, &tc);
            deblock_chroma_lt42(&mut b.cursor_mut(4, 4), step_x, step_y, 18, 10, &tc);
            assert_planes_equal(&a, &b, &format!("chroma lt42 horiz={is_horiz}"));

            let mut a = make_test_plane(16, 16, 8, stride);
            let mut b = a.clone();
            deblock_chroma_eq42_scalar(&mut a.cursor_mut(4, 4), step_x, step_y, 22, 14);
            deblock_chroma_eq42(&mut b.cursor_mut(4, 4), step_x, step_y, 22, 14);
            assert_planes_equal(&a, &b, &format!("chroma eq42 horiz={is_horiz}"));
        }
    }

    /// Sweeps smooth planes at several noise amplitudes (so the conditions hold on most
    /// lines and fail on some), every direction, and `alpha`/`beta`/`tc` over their whole
    /// tables — `alpha` to 255, `beta` to 18, `tc` from -1 to 25 — including the zero and
    /// negative `tc` that gate lines off.
    #[test]
    fn deblock_parity_sweep() {
        let mut seed = 0x0DDB_1A5E_5BAD_5EEDu64;
        let alphas = [0, 1, 4, 15, 40, 90, 160, 255];
        let betas = [0, 1, 3, 6, 10, 14, 18];
        let tcs: [[i8; 4]; 6] = [
            [0, 0, 0, 0],
            [-1, 0, 1, 2],
            [3, 2, 3, 1],
            [25, 25, 25, 25],
            [1, -1, 13, 0],
            [7, 9, 11, 13],
        ];
        for amp in [2u32, 8, 24, 80] {
            for &alpha in &alphas {
                for &beta in &betas {
                    for tc in &tcs {
                        for is_horiz in [true, false] {
                            let stride = 64;
                            let (step_x, step_y) = if is_horiz {
                                (stride as isize, 1)
                            } else {
                                (1, stride as isize)
                            };
                            let mut a = smooth_plane(32, 32, 16, stride, amp, &mut seed);
                            let mut b = a.clone();
                            deblock_luma_lt4_scalar(
                                &mut a.cursor_mut(8, 8),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_luma_lt4(
                                &mut b.cursor_mut(8, 8),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            assert_planes_equal(
                                &a,
                                &b,
                                &format!(
                                    "luma lt4 amp={amp} alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                                ),
                            );

                            let mut a = smooth_plane(32, 32, 16, stride, amp, &mut seed);
                            let mut b = a.clone();
                            deblock_luma_eq4_scalar(
                                &mut a.cursor_mut(8, 8),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                            );
                            deblock_luma_eq4(&mut b.cursor_mut(8, 8), step_x, step_y, alpha, beta);
                            assert_planes_equal(
                                &a,
                                &b,
                                &format!(
                                    "luma eq4 amp={amp} alpha={alpha} beta={beta} horiz={is_horiz}"
                                ),
                            );

                            let stride = 32;
                            let (step_x, step_y) = if is_horiz {
                                (stride as isize, 1)
                            } else {
                                (1, stride as isize)
                            };
                            let mut cb_a = smooth_plane(16, 16, 8, stride, amp, &mut seed);
                            let mut cr_a = smooth_plane(16, 16, 8, stride, amp, &mut seed);
                            let mut cb_b = cb_a.clone();
                            let mut cr_b = cr_a.clone();
                            deblock_chroma_lt4_scalar(
                                &mut cb_a.cursor_mut(4, 4),
                                &mut cr_a.cursor_mut(4, 4),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt4(
                                &mut cb_b.cursor_mut(4, 4),
                                &mut cr_b.cursor_mut(4, 4),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            assert_planes_equal(
                                &cb_a,
                                &cb_b,
                                &format!(
                                    "chroma lt4 cb amp={amp} alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                                ),
                            );
                            assert_planes_equal(
                                &cr_a,
                                &cr_b,
                                &format!(
                                    "chroma lt4 cr amp={amp} alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                                ),
                            );

                            let mut cb_a = smooth_plane(16, 16, 8, stride, amp, &mut seed);
                            let mut cr_a = smooth_plane(16, 16, 8, stride, amp, &mut seed);
                            let mut cb_b = cb_a.clone();
                            let mut cr_b = cr_a.clone();
                            deblock_chroma_eq4_scalar(
                                &mut cb_a.cursor_mut(4, 4),
                                &mut cr_a.cursor_mut(4, 4),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                            );
                            deblock_chroma_eq4(
                                &mut cb_b.cursor_mut(4, 4),
                                &mut cr_b.cursor_mut(4, 4),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                            );
                            assert_planes_equal(
                                &cb_a,
                                &cb_b,
                                &format!(
                                    "chroma eq4 cb amp={amp} alpha={alpha} beta={beta} horiz={is_horiz}"
                                ),
                            );
                            assert_planes_equal(
                                &cr_a,
                                &cr_b,
                                &format!(
                                    "chroma eq4 cr amp={amp} alpha={alpha} beta={beta} horiz={is_horiz}"
                                ),
                            );

                            // The single-plane pair, on the same planes.
                            let mut a = smooth_plane(16, 16, 8, stride, amp, &mut seed);
                            let mut b = a.clone();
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
                            assert_planes_equal(
                                &a,
                                &b,
                                &format!(
                                    "chroma lt42 amp={amp} alpha={alpha} beta={beta} tc={tc:?} horiz={is_horiz}"
                                ),
                            );

                            let mut a = smooth_plane(16, 16, 8, stride, amp, &mut seed);
                            let mut b = a.clone();
                            deblock_chroma_eq42_scalar(
                                &mut a.cursor_mut(4, 4),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                            );
                            deblock_chroma_eq42(
                                &mut b.cursor_mut(4, 4),
                                step_x,
                                step_y,
                                alpha,
                                beta,
                            );
                            assert_planes_equal(
                                &a,
                                &b,
                                &format!(
                                    "chroma eq42 amp={amp} alpha={alpha} beta={beta} horiz={is_horiz}"
                                ),
                            );
                        }
                    }
                }
            }
        }
    }

    /// The saturating add/sub against samples already at the rails: an edge between a
    /// black and a white block, where `p0 + delta` and `q0 - delta` leave `[0, 255]` and
    /// the scalar's `WelsClip1` is what has to be matched.
    #[test]
    fn deblock_clips_at_the_rails_like_the_scalar() {
        let stride = 64;
        for (dark, light) in [(0u8, 255u8), (2, 250), (255, 0), (0, 40)] {
            for is_horiz in [true, false] {
                let (step_x, step_y) = if is_horiz {
                    (stride as isize, 1)
                } else {
                    (1, stride as isize)
                };
                let mut a = PaddedPlane::new(32, 32, 16, stride);
                for y in -16..48isize {
                    for x in -16..48isize {
                        let before_edge = if is_horiz { y < 8 } else { x < 8 };
                        a.set(x, y, if before_edge { dark } else { light });
                    }
                }
                let mut b = a.clone();
                let tc = [25i8, 25, 25, 25];
                deblock_luma_lt4_scalar(&mut a.cursor_mut(8, 8), step_x, step_y, 255, 18, &tc);
                deblock_luma_lt4(&mut b.cursor_mut(8, 8), step_x, step_y, 255, 18, &tc);
                assert_planes_equal(
                    &a,
                    &b,
                    &format!("lt4 rails ({dark}, {light}) horiz={is_horiz}"),
                );

                let mut a2 = a.clone();
                let mut b2 = a.clone();
                deblock_luma_eq4_scalar(&mut a2.cursor_mut(8, 8), step_x, step_y, 255, 18);
                deblock_luma_eq4(&mut b2.cursor_mut(8, 8), step_x, step_y, 255, 18);
                assert_planes_equal(
                    &a2,
                    &b2,
                    &format!("eq4 rails ({dark}, {light}) horiz={is_horiz}"),
                );
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum EdgeProfile {
        SmoothStep,
        LowHalfOnly,
        HighHalfOnly,
        SteepAll,
        MixedAndExtremes,
    }

    fn make_edge_plane(
        w: usize,
        h: usize,
        pad: usize,
        stride: usize,
        anchor_x: isize,
        anchor_y: isize,
        len: usize,
        is_horiz: bool,
        profile: EdgeProfile,
        seed: u64,
    ) -> PaddedPlane {
        let mut p = PaddedPlane::new(w, h, pad, stride);
        let mut s = seed;
        for y in -(pad as isize)..(h + pad) as isize {
            for x in -(pad as isize)..(w + pad) as isize {
                p.set(x, y, (lcg(&mut s) & 0xff) as u8);
            }
        }
        let half = len / 2;
        for t in 0..len as isize {
            let steep = match profile {
                EdgeProfile::SmoothStep => false,
                EdgeProfile::LowHalfOnly => t >= half as isize,
                EdgeProfile::HighHalfOnly => t < half as isize,
                EdgeProfile::SteepAll => true,
                EdgeProfile::MixedAndExtremes => false,
            };
            let taps: [u8; 8] = if profile == EdgeProfile::MixedAndExtremes {
                match t % 4 {
                    0 => [0, 1, 2, 1, 255, 254, 253, 255],
                    1 => [120, 121, 122, 123, 129, 130, 131, 132],
                    2 => [10, 80, 120, 121, 125, 126, 200, 250],
                    _ => [255, 254, 253, 252, 0, 1, 2, 3],
                }
            } else if steep {
                [20, 20, 20, 80, 160, 220, 220, 220]
            } else {
                let d = (t & 1) as u8;
                [
                    122 + d,
                    123 + d,
                    124 + d,
                    125 + d,
                    131 + d,
                    132 + d,
                    133 + d,
                    134 + d,
                ]
            };
            for (k, &v) in taps.iter().enumerate() {
                let off = k as isize - 4;
                if is_horiz {
                    p.set(anchor_x + t, anchor_y + off, v);
                } else {
                    p.set(anchor_x + off, anchor_y + t, v);
                }
            }
        }
        p
    }

    simd_entry! {
        #[target_feature(enable = "neon")]
        fn check_chroma_4x8_transposes_neon(
            sb: &PlaneSpan<'_>,
            sr: &PlaneSpan<'_>,
            _token: NeonToken,
        ) -> ([[u8; 16]; 4], [[u8; 16]; 4]) {
            let (t0, t1, t2, t3) = load_chroma_4x8_transposed(sb, sr);
            let (s0, s1, s2, s3) = load_chroma42_4x8_transposed(sb);
            (
                [to16(t0), to16(t1), to16(t2), to16(t3)],
                [to16(s0), to16(s1), to16(s2), to16(s3)],
            )
        }
    }

    #[test]
    fn test_chroma_4x8_transposes() {
        let mut cb = PaddedPlane::new(16, 16, 8, 32);
        let mut cr = PaddedPlane::new(16, 16, 8, 32);
        for y in 0..8isize {
            for x in -2..2isize {
                cb.set(4 + x, 4 + y, (y * 16 + (x + 2) + 1) as u8);
                cr.set(4 + x, 4 + y, (0x80 + y * 16 + (x + 2) + 1) as u8);
            }
        }
        let mut ccb = cb.cursor_mut(4, 4);
        let mut ccr = cr.cursor_mut(4, 4);
        let sb = ccb.span_mut::<4, 8>(0, -2);
        let sr = ccr.span_mut::<4, 8>(0, -2);
        let (two, one) = check_chroma_4x8_transposes_neon(&sb.as_ref(), &sr.as_ref(), neon_token());
        for col in 0..4usize {
            for row in 0..8usize {
                let want_cb = (row * 16 + col + 1) as u8;
                let want_cr = (0x80 + row * 16 + col + 1) as u8;
                assert_eq!(two[col][row], want_cb, "two-plane cb col={col} row={row}");
                assert_eq!(
                    two[col][8 + row],
                    want_cr,
                    "two-plane cr col={col} row={row}"
                );
                assert_eq!(
                    one[col][row], want_cb,
                    "single-plane lo col={col} row={row}"
                );
                assert_eq!(
                    one[col][8 + row],
                    want_cb,
                    "single-plane hi col={col} row={row}"
                );
            }
        }
    }

    #[test]
    fn test_deblock_edge_masks_and_early_outs_parity() {
        let luma_stride = 64usize;
        let chroma_stride = 32usize;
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
        let alphas = [-1i32, 0, 4, 18, 24, 128, 255, 256];
        let betas = [-1i32, 0, 3, 6, 12, 18, 255, 256];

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
                    make_edge_plane(32, 32, 16, luma_stride, 0, 4, 16, is_horiz, profile, 0x8888);
                let (cb_prof, cr_prof) = match profile {
                    EdgeProfile::LowHalfOnly => (EdgeProfile::SmoothStep, EdgeProfile::SteepAll),
                    EdgeProfile::HighHalfOnly => (EdgeProfile::SteepAll, EdgeProfile::SmoothStep),
                    other => (other, other),
                };
                let cb_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, cb_prof, 0x9999);
                let cr_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, cr_prof, 0xaaaa);
                let c42_base =
                    make_edge_plane(16, 16, 8, chroma_stride, 4, 4, 8, is_horiz, profile, 0xbbbb);

                for &alpha in &alphas {
                    for &beta in &betas {
                        let smooth_live =
                            profile == EdgeProfile::SmoothStep && alpha >= 12 && beta >= 4;

                        for tc in &tcs {
                            // 1. Luma lt4
                            let mut a = luma_base.clone();
                            let mut b = luma_base.clone();
                            deblock_luma_lt4_scalar(
                                &mut a.cursor_mut(0, 4),
                                l_step_x,
                                l_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_luma_lt4(
                                &mut b.cursor_mut(0, 4),
                                l_step_x,
                                l_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if smooth_live && tc.iter().any(|&t| t >= 0) {
                                assert_ne!(a, luma_base, "luma lt4 never fired");
                            } else if alpha <= 0 || beta <= 0 || tc.iter().all(|&t| t < 0) {
                                assert_eq!(a, luma_base, "luma lt4 unexpectedly fired");
                            }
                            assert_planes_equal(&a, &b, &format!("luma lt4 ({profile:?})"));

                            // 2. Two-plane chroma lt4
                            let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                            let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                            deblock_chroma_lt4_scalar(
                                &mut cba.cursor_mut(4, 4),
                                &mut cra.cursor_mut(4, 4),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt4(
                                &mut cbb.cursor_mut(4, 4),
                                &mut crb.cursor_mut(4, 4),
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
                            } else if alpha <= 0 || beta <= 0 || tc.iter().all(|&t| t <= 0) {
                                assert_eq!(cba, cb_base);
                                assert_eq!(cra, cr_base);
                            }
                            assert_planes_equal(&cba, &cbb, &format!("cb lt4 ({profile:?})"));
                            assert_planes_equal(&cra, &crb, &format!("cr lt4 ({profile:?})"));

                            // 3. Single-plane chroma lt42
                            let mut a = c42_base.clone();
                            let mut b = c42_base.clone();
                            deblock_chroma_lt42_scalar(
                                &mut a.cursor_mut(4, 4),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            deblock_chroma_lt42(
                                &mut b.cursor_mut(4, 4),
                                c_step_x,
                                c_step_y,
                                alpha,
                                beta,
                                tc,
                            );
                            if smooth_live && tc.iter().any(|&t| t > 0) {
                                assert_ne!(a, c42_base, "chroma lt42 never fired");
                            } else if alpha <= 0 || beta <= 0 || tc.iter().all(|&t| t <= 0) {
                                assert_eq!(a, c42_base, "chroma lt42 unexpectedly fired");
                            }
                            assert_planes_equal(&a, &b, &format!("chroma lt42 ({profile:?})"));
                        }

                        // 4. Luma eq4
                        let mut a = luma_base.clone();
                        let mut b = luma_base.clone();
                        deblock_luma_eq4_scalar(
                            &mut a.cursor_mut(0, 4),
                            l_step_x,
                            l_step_y,
                            alpha,
                            beta,
                        );
                        deblock_luma_eq4(&mut b.cursor_mut(0, 4), l_step_x, l_step_y, alpha, beta);
                        if smooth_live {
                            assert_ne!(a, luma_base, "luma eq4 never fired");
                        } else if alpha <= 0 || beta <= 0 {
                            assert_eq!(a, luma_base, "luma eq4 unexpectedly fired");
                        }
                        assert_planes_equal(&a, &b, &format!("luma eq4 ({profile:?})"));

                        // 5. Two-plane chroma eq4
                        let (mut cba, mut cra) = (cb_base.clone(), cr_base.clone());
                        let (mut cbb, mut crb) = (cb_base.clone(), cr_base.clone());
                        deblock_chroma_eq4_scalar(
                            &mut cba.cursor_mut(4, 4),
                            &mut cra.cursor_mut(4, 4),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        deblock_chroma_eq4(
                            &mut cbb.cursor_mut(4, 4),
                            &mut crb.cursor_mut(4, 4),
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
                        } else if alpha <= 0 || beta <= 0 {
                            assert_eq!(cba, cb_base);
                            assert_eq!(cra, cr_base);
                        }
                        assert_planes_equal(&cba, &cbb, &format!("cb eq4 ({profile:?})"));
                        assert_planes_equal(&cra, &crb, &format!("cr eq4 ({profile:?})"));

                        // 6. Single-plane chroma eq42
                        let mut a = c42_base.clone();
                        let mut b = c42_base.clone();
                        deblock_chroma_eq42_scalar(
                            &mut a.cursor_mut(4, 4),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        deblock_chroma_eq42(
                            &mut b.cursor_mut(4, 4),
                            c_step_x,
                            c_step_y,
                            alpha,
                            beta,
                        );
                        if smooth_live {
                            assert_ne!(a, c42_base, "chroma eq42 never fired");
                        } else if alpha <= 0 || beta <= 0 {
                            assert_eq!(a, c42_base, "chroma eq42 unexpectedly fired");
                        }
                        assert_planes_equal(&a, &b, &format!("chroma eq42 ({profile:?})"));
                    }
                }
            }
        }
    }

    #[test]
    fn test_deblock_narrow_stride_fallback_parity() {
        let tc = [2i8, 3, 1, 4];
        let mut seed = 0x1234_5678_9abc_def0u64;
        let base: Vec<u8> = (0..512).map(|_| (lcg(&mut seed) & 0xff) as u8).collect();
        let center = 200usize;

        // Luma narrow stride (< 16 for H, < 8 for V)
        for (stride, step_x, step_y) in [(12usize, 12isize, 1isize), (6usize, 1isize, 6isize)] {
            let (mut a, mut b) = (base.clone(), base.clone());
            deblock_luma_lt4_scalar(
                &mut PlaneCursorMut::new(&mut a, center, stride),
                step_x,
                step_y,
                40,
                18,
                &tc,
            );
            deblock_luma_lt4(
                &mut PlaneCursorMut::new(&mut b, center, stride),
                step_x,
                step_y,
                40,
                18,
                &tc,
            );
            assert_eq!(a, b, "luma lt4 narrow stride={stride}");

            let (mut a, mut b) = (base.clone(), base.clone());
            deblock_luma_eq4_scalar(
                &mut PlaneCursorMut::new(&mut a, center, stride),
                step_x,
                step_y,
                40,
                18,
            );
            deblock_luma_eq4(
                &mut PlaneCursorMut::new(&mut b, center, stride),
                step_x,
                step_y,
                40,
                18,
            );
            assert_eq!(a, b, "luma eq4 narrow stride={stride}");
        }

        // Chroma narrow stride (< 8 for H, < 4 for V)
        for (stride, step_x, step_y) in [(6usize, 6isize, 1isize), (3usize, 1isize, 3isize)] {
            let (mut cba, mut cra) = (base.clone(), base.clone());
            let (mut cbb, mut crb) = (base.clone(), base.clone());
            deblock_chroma_lt4_scalar(
                &mut PlaneCursorMut::new(&mut cba, center, stride),
                &mut PlaneCursorMut::new(&mut cra, center, stride),
                step_x,
                step_y,
                40,
                18,
                &tc,
            );
            deblock_chroma_lt4(
                &mut PlaneCursorMut::new(&mut cbb, center, stride),
                &mut PlaneCursorMut::new(&mut crb, center, stride),
                step_x,
                step_y,
                40,
                18,
                &tc,
            );
            assert_eq!(cba, cbb, "cb lt4 narrow stride={stride}");
            assert_eq!(cra, crb, "cr lt4 narrow stride={stride}");

            let (mut cba, mut cra) = (base.clone(), base.clone());
            let (mut cbb, mut crb) = (base.clone(), base.clone());
            deblock_chroma_eq4_scalar(
                &mut PlaneCursorMut::new(&mut cba, center, stride),
                &mut PlaneCursorMut::new(&mut cra, center, stride),
                step_x,
                step_y,
                40,
                18,
            );
            deblock_chroma_eq4(
                &mut PlaneCursorMut::new(&mut cbb, center, stride),
                &mut PlaneCursorMut::new(&mut crb, center, stride),
                step_x,
                step_y,
                40,
                18,
            );
            assert_eq!(cba, cbb, "cb eq4 narrow stride={stride}");
            assert_eq!(cra, crb, "cr eq4 narrow stride={stride}");

            let (mut a, mut b) = (base.clone(), base.clone());
            deblock_chroma_lt42_scalar(
                &mut PlaneCursorMut::new(&mut a, center, stride),
                step_x,
                step_y,
                40,
                18,
                &tc,
            );
            deblock_chroma_lt42(
                &mut PlaneCursorMut::new(&mut b, center, stride),
                step_x,
                step_y,
                40,
                18,
                &tc,
            );
            assert_eq!(a, b, "chroma lt42 narrow stride={stride}");

            let (mut a, mut b) = (base.clone(), base.clone());
            deblock_chroma_eq42_scalar(
                &mut PlaneCursorMut::new(&mut a, center, stride),
                step_x,
                step_y,
                40,
                18,
            );
            deblock_chroma_eq42(
                &mut PlaneCursorMut::new(&mut b, center, stride),
                step_x,
                step_y,
                40,
                18,
            );
            assert_eq!(a, b, "chroma eq42 narrow stride={stride}");
        }
    }
}
