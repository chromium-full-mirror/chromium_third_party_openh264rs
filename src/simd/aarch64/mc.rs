// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Motion compensation — `McHorVer*_AArch64_neon`, `McChromaWidthEq*_AArch64_neon`,
//! `PixelAvgWidthEq*_AArch64_neon`, paired `mc_chroma_uv{,_avg}`, and weighted
//! prediction (`weight_in_place`, `bi_weight_in_place`), originally mirroring
//! `codec/common/arm64/mc_aarch64_neon.S` and `codec/common/src/mc.cpp`.
//!
//! # The 6-tap filter & fused quarter-pel
//!
//! `FILTER_6TAG_8BITS`: `uaddl` the outer and inner tap pairs, `mla` by 20, `mls` by
//! 5, `sqrshrun #5` — `(v + 16) >> 5` saturated to a byte. The word lanes hold
//! `[-2550, 10710]` and cannot overflow. That body serves the horizontal kernel (taps
//! along the row), the vertical one (taps down a six-row window), and with the
//! `_AVERAGE_WITH_0`/`_1` tails — a rounded average (`vrhadd`) against the centre tap
//! or the one after it — the four axial quarter-pel kernels `McHorVer10/30/01/03`.
//!
//! All remaining eight quarter-pel positions are also fused directly in NEON with no
//! intermediate scratch surface:
//! - `McHorVer12/21/32/23` (`cen_qpel`) average the center output directly against
//!   the vertical or horizontal half-pel result inside [`cen_block`].
//! - `McHorVer11/13/31/33` (`diag_qpel`) slide a 6-row vertical window alongside
//!   each horizontal 6-tap row and average in NEON registers inside [`diag_block`].
//!
//! # The centre kernel
//!
//! For decoder luma partition widths (`W ∈ {4, 8, 16}`), [`cen_block`] runs
//! Horizontal-first (`H -> V`): each input row is filtered horizontally into 16-bit
//! intermediates via two loads + `vext`, keeping a 5-row sliding window that the
//! vertical pass widens to `.4s` (`vmlal_n_s16` / `vmlsl_n_s16` / `vqrshrun_n_s32 #10`).
//! This eliminates 33% of overlapping first-pass columns relative to `V -> H` and
//! avoids horizontal `vextq_s16` shifts while staying exact in 32 bits (where keeping
//! `.8h` lanes via `FILTER_3_IN_16BITS_TO_8BITS` can wrap at `-33150` on adversarial
//! neighbouring taps). Odd encoder search widths (`W ∈ {9, 17}`) retain the `V -> H`
//! path in [`cen_odd_block`].
//!
//! # Shapes, spans and windows
//!
//! Every kernel here takes its block's `W` and `H` as **const parameters** and reads
//! through [`RefSamples::span`](crate::safe::plane::RefSamples::span): one
//! bounds-checked cut per operand per block rather than a row view per row.
//! `common::mc`'s `luma_shaped_frac`, `hor_shaped`, `ver_shaped`, `cen_shaped`,
//! `avg_shaped` and `chroma_shaped` are the dispatch onto those shapes.
//!
//! Inside a kernel the rows come via [`BlockRows::split_views`](crate::safe::plane::BlockRows::split_views)
//! or a [`ROW_GROUP`] at a time through
//! [`BlockRows::window`](crate::safe::plane::BlockRows::window), and the six taps of a
//! filtered row through [`hor_chunk`]. Narrow-stride fallbacks share runtime-sized
//! scalar helpers so cold code is not duplicated per block shape.
//!
//! # Chroma, averaging & weighted prediction
//!
//! - `pixel_avg` and `pixel_avg_in_place` use `vrhadd` (`urhadd`), the single-instruction
//!   form of `uaddl`/`rshrn #1`.
//! - `mc_chroma` uses `umull`/`umlal` by the four byte weights and `rshrn #6`;
//!   `mc_chroma_uv` and `mc_chroma_uv_avg` process Cb and Cr in lockstep across all
//!   seven chroma partition shapes (`W ∈ {8, 4, 2}`), optionally fusing `vrhadd_u8`.
//! - `weight_in_place` and `bi_weight_in_place` vectorize `W ∈ {16, 8, 4}` (pairing
//!   two rows for `W == 4`) with `vmulq_s16`/`vmlaq_s16`, `vrshlq_s16`, `vqaddq_s16`,
//!   and `vqmovun_s16`, sharing runtime-sized scalar helpers for `W == 2` and overflow
//!   fallback cases.
#![deny(unsafe_code)]

use core::arch::aarch64::*;

use super::lanes::{ld4, ld8, ld16, pair4_arr, st4, st8, st16};
use super::neon_token;
use crate::common::copy_mb::copy_block;
use crate::common::mc::{
    McLeaves, WelsClip1, avg_shaped, cen_shaped, chroma_shaped, filter_input_8bit, g_kuiABCD,
    hor_shaped, luma_any, luma_shaped_frac, mc_copy, note_runtime_shape, ver_shaped,
};
use crate::safe::plane::{BlockRows, PlaneCursor, PlaneCursorMut, RefSamples, RowSampleView};
use crate::simd::{simd_entry, tokens::NeonToken};

// ============================================================================
// The 6-tap filter
// ============================================================================

/// `FILTER_6TAG_8BITS_TO_16BITS1`: the unclipped word result over eight lanes.
#[inline]
#[target_feature(enable = "neon")]
fn tap6_8(p: [uint8x8_t; 6]) -> int16x8_t {
    let t = vaddl_u8(p[0], p[5]);
    let t = vmlaq_n_u16(t, vaddl_u8(p[2], p[3]), 20);
    let t = vmlsq_n_u16(t, vaddl_u8(p[1], p[4]), 5);
    vreinterpretq_s16_u16(t)
}

/// `FILTER_6TAG_8BITS_TO_16BITS2`: the same on the high halves.
#[inline]
#[target_feature(enable = "neon")]
fn tap6_hi(p: &[uint8x16_t; 6]) -> int16x8_t {
    let t = vaddl_high_u8(p[0], p[5]);
    let t = vmlaq_n_u16(t, vaddl_high_u8(p[2], p[3]), 20);
    let t = vmlsq_n_u16(t, vaddl_high_u8(p[1], p[4]), 5);
    vreinterpretq_s16_u16(t)
}

#[inline]
#[target_feature(enable = "neon")]
fn tap6_lo(p: &[uint8x16_t; 6]) -> int16x8_t {
    tap6_8([
        vget_low_u8(p[0]),
        vget_low_u8(p[1]),
        vget_low_u8(p[2]),
        vget_low_u8(p[3]),
        vget_low_u8(p[4]),
        vget_low_u8(p[5]),
    ])
}

/// `FILTER_6TAG_8BITS1`: eight clipped bytes.
#[inline]
#[target_feature(enable = "neon")]
fn filter6_8(p: [uint8x8_t; 6]) -> uint8x8_t {
    vqrshrun_n_s16::<5>(tap6_8(p))
}

/// `FILTER_6TAG_8BITS1` + `FILTER_6TAG_8BITS2`: sixteen.
#[inline]
#[target_feature(enable = "neon")]
fn filter6_16(p: &[uint8x16_t; 6]) -> uint8x16_t {
    vqrshrun_high_n_s16::<5>(vqrshrun_n_s16::<5>(tap6_lo(p)), tap6_hi(p))
}

// ============================================================================
// Horizontal: McHorVer20, McHorVer10, McHorVer30
// ============================================================================

/// Rows per window cut.
///
/// A six-tap filter body over up to seventeen rows is past the unroller's threshold, so
/// `y * stride` stays symbolic, and no span length can be shown to contain a symbolic
/// row offset (see [`RefSamples::span`](crate::safe::plane::RefSamples::span)): every
/// per-row bounds check stays. Cutting a window every `ROW_GROUP` rows restores the
/// constant offsets — two checks per operand per group and none inside it, because a
/// constant row index times the window's own narrowed stride provably lands inside its
/// length. Four is the largest group that stays under the threshold for the six-tap
/// filters and it divides every height the codec uses; the 5-, 9- and 17-row refinement
/// blocks leave one row over, which the tail loop takes a row at a time.
const ROW_GROUP: usize = 4;

/// The six taps of `N` outputs at column `x` of borrowed row view `sr`, filtered and
/// stored — `N` is 16, 8 or 4, and `AVG` is [`hor_row`]'s.
///
/// Walking the block with [`BlockRows::split_views`] hands each row as a borrowed
/// `&[u8; SW]` view (`SW = W + 5`), so `sr.sub::<N>(x + k)` reads
/// directly from the backing storage with zero stack copies and zero per-tap bounds
/// checks.
macro_rules! hor_chunk {
    (16, $out:expr, $sr:expr, $x:expr, $avg:expr) => {{
        let (sr, x) = ($sr, $x);
        let t = [
            ld16(&sr.sub::<16>(x)),
            ld16(&sr.sub::<16>(x + 1)),
            ld16(&sr.sub::<16>(x + 2)),
            ld16(&sr.sub::<16>(x + 3)),
            ld16(&sr.sub::<16>(x + 4)),
            ld16(&sr.sub::<16>(x + 5)),
        ];
        let mut v = filter6_16(&t);
        if $avg != 0 {
            v = vrhaddq_u8(v, t[$avg]);
        }
        st16(&mut $out[x..], v);
    }};
    (8, $out:expr, $sr:expr, $x:expr, $avg:expr) => {{
        let (sr, x) = ($sr, $x);
        let t = [
            ld8(&sr.sub::<8>(x)),
            ld8(&sr.sub::<8>(x + 1)),
            ld8(&sr.sub::<8>(x + 2)),
            ld8(&sr.sub::<8>(x + 3)),
            ld8(&sr.sub::<8>(x + 4)),
            ld8(&sr.sub::<8>(x + 5)),
        ];
        let mut v = filter6_8(t);
        if $avg != 0 {
            v = vrhadd_u8(v, t[$avg]);
        }
        st8(&mut $out[x..], v);
    }};
    (4, $out:expr, $sr:expr, $x:expr, $avg:expr) => {{
        let (sr, x) = ($sr, $x);
        let t = [
            ld4(&sr.sub::<4>(x)),
            ld4(&sr.sub::<4>(x + 1)),
            ld4(&sr.sub::<4>(x + 2)),
            ld4(&sr.sub::<4>(x + 3)),
            ld4(&sr.sub::<4>(x + 4)),
            ld4(&sr.sub::<4>(x + 5)),
        ];
        let mut v = filter6_8(t);
        if $avg != 0 {
            v = vrhadd_u8(v, t[$avg]);
        }
        st4(&mut $out[x..], v);
    }};
}

/// One output row of the horizontal filter over borrowed row view `sr`, which starts at
/// `x = -2` and holds `SW = W + 5` bytes.
///
/// `AVG` is 0, or the tap the result is averaged with: 2 (`src[0]`, the
/// `_AVERAGE_WITH_0` kernels, quarter-pel `(1, 0)`) or 3 (`src[1]`,
/// `_AVERAGE_WITH_1`, quarter-pel `(3, 0)`).
macro_rules! hor_row {
    ($out:expr, $sr:expr, $w:expr, $avg:expr) => {{
        let out: &mut [u8; W] = $out;
        let sr = $sr;
        let mut x = 0;
        while x + 16 <= W {
            hor_chunk!(16, out, sr, x, $avg);
            x += 16;
        }
        if x + 8 <= W {
            hor_chunk!(8, out, sr, x, $avg);
            x += 8;
        }
        if x + 4 <= W {
            hor_chunk!(4, out, sr, x, $avg);
            x += 4;
        }
        // The odd column of a 5-, 9- or 17-wide row: one more chunk, ending at it.
        if x < W {
            if W >= 8 {
                hor_chunk!(8, out, sr, W - 8, $avg);
            } else if W >= 4 {
                hor_chunk!(4, out, sr, W - 4, $avg);
            } else {
                while x < W {
                    let w = sr.sub::<6>(x);
                    let mut v = WelsClip1((filter_input_8bit(&w) + 16) >> 5);
                    if $avg != 0 {
                        v = ((v as u32 + w[$avg] as u32 + 1) >> 1) as u8;
                    }
                    out[x] = v;
                    x += 1;
                }
            }
        }
    }};
}

#[cold]
#[inline(never)]
fn hor_narrow<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
    avg: usize,
) {
    assert!(width <= 17);
    let sw = width + 5;
    let mut sr = [0u8; 22];
    let mut out_row = [0u8; 17];
    for y in 0..height as isize {
        for (i, slot) in sr[..sw].iter_mut().enumerate() {
            *slot = src.at(i as isize - 2, y);
        }
        for col in 0..width {
            let w: [u8; 6] = sr[col..col + 6].try_into().expect("six taps");
            let mut v = WelsClip1((filter_input_8bit(&w) + 16) >> 5);
            if avg != 0 {
                v = ((v as u32 + w[avg] as u32 + 1) >> 1) as u8;
            }
            out_row[col] = v;
        }
        dst.row_mut(y, 0, width).copy_from_slice(&out_row[..width]);
    }
}

simd_entry! {
/// The horizontal filter over one const-shape block: one span for the source, one for
/// the destination, walked via `split_views` / `split_rows_mut` with zero per-row checks.
#[target_feature(enable = "neon")]
fn hor_block<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    _token: NeonToken,
) {
    let s = src.span::<SW, H>(0, -2);
    let mut d = dst.span_mut::<W, H>(0, 0);
    if let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<SW, H>(), d.split_rows_mut::<W, H>())
    {
        for out in dh {
            let sr = sh.next().expect("hor head row");
            hor_row!(out, sr, W, AVG);
        }
        hor_row!(dt, st, W, AVG);
    } else {
        hor_narrow::<S>(src, dst, W, H, AVG);
    }
}
}

// ============================================================================
// Vertical: McHorVer02, McHorVer01, McHorVer03
// ============================================================================

#[cold]
#[inline(never)]
fn ver_narrow<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
    avg: usize,
) {
    assert!(width <= 17);
    let load_row = |dy: isize| -> [u8; 17] {
        let mut r = [0u8; 17];
        for (x, slot) in r[..width].iter_mut().enumerate() {
            *slot = src.at(x as isize, dy);
        }
        r
    };
    let (mut r0, mut r1, mut r2, mut r3, mut r4) = (
        load_row(-2),
        load_row(-1),
        load_row(0),
        load_row(1),
        load_row(2),
    );
    let mut out_row = [0u8; 17];
    for y in 0..height as isize {
        let r5 = load_row(y + 3);
        for x in 0..width {
            let w = [r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]];
            let mut v = WelsClip1((filter_input_8bit(&w) + 16) >> 5);
            if avg != 0 {
                v = ((v as u32 + w[avg] as u32 + 1) >> 1) as u8;
            }
            out_row[x] = v;
        }
        dst.row_mut(y, 0, width).copy_from_slice(&out_row[..width]);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
    }
}

/// `McHorVer02WidthEq16_AArch64_neon` (and its `Height17` and `_AVERAGE_WITH_`
/// forms) walked via `split_views` / `split_rows_mut` with zero per-row bounds checks.
#[inline]
#[target_feature(enable = "neon")]
fn ver16_block<S: RefSamples + Copy, const H: usize, const SH: usize, const AVG: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<16, SH>(-2, 0);
    let mut d = dst.span_mut::<16, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<16, SH>(), d.split_rows_mut::<16, H>())
    else {
        ver_narrow::<S>(src, dst, 16, H, AVG);
        return;
    };
    let mut next_r = || ld16(&sh.next().expect("ver16 row").sub::<16>(0));
    let (mut w0, mut w1, mut w2, mut w3, mut w4) =
        (next_r(), next_r(), next_r(), next_r(), next_r());
    for out in dh {
        let w5 = next_r();
        let w = [w0, w1, w2, w3, w4, w5];
        let mut v = filter6_16(&w);
        if AVG != 0 {
            v = vrhaddq_u8(v, w[AVG]);
        }
        st16(out, v);
        (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
    }
    let w5 = ld16(&st.sub::<16>(0));
    let w = [w0, w1, w2, w3, w4, w5];
    let mut v = filter6_16(&w);
    if AVG != 0 {
        v = vrhaddq_u8(v, w[AVG]);
    }
    st16(dt, v);
}

/// `McHorVer02WidthEq8_AArch64_neon` and its forms.
#[inline]
#[target_feature(enable = "neon")]
fn ver8_block<S: RefSamples + Copy, const H: usize, const SH: usize, const AVG: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<8, SH>(-2, 0);
    let mut d = dst.span_mut::<8, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<8, SH>(), d.split_rows_mut::<8, H>())
    else {
        ver_narrow::<S>(src, dst, 8, H, AVG);
        return;
    };
    let mut next_r = || ld8(&sh.next().expect("ver8 row").sub::<8>(0));
    let (mut w0, mut w1, mut w2, mut w3, mut w4) =
        (next_r(), next_r(), next_r(), next_r(), next_r());
    for out in dh {
        let w5 = next_r();
        let w = [w0, w1, w2, w3, w4, w5];
        let mut v = filter6_8(w);
        if AVG != 0 {
            v = vrhadd_u8(v, w[AVG]);
        }
        st8(out, v);
        (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
    }
    let w5 = ld8(&st.sub::<8>(0));
    let w = [w0, w1, w2, w3, w4, w5];
    let mut v = filter6_8(w);
    if AVG != 0 {
        v = vrhadd_u8(v, w[AVG]);
    }
    st8(dt, v);
}

/// `McHorVer02WidthEq4_AArch64_neon` and its forms.
#[inline]
#[target_feature(enable = "neon")]
fn ver4_block<S: RefSamples + Copy, const H: usize, const SH: usize, const AVG: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<4, SH>(-2, 0);
    let mut d = dst.span_mut::<4, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<4, SH>(), d.split_rows_mut::<4, H>())
    else {
        ver_narrow::<S>(src, dst, 4, H, AVG);
        return;
    };
    let mut next_r = || ld4(&sh.next().expect("ver4 row").sub::<4>(0));
    let (mut w0, mut w1, mut w2, mut w3, mut w4) =
        (next_r(), next_r(), next_r(), next_r(), next_r());
    for out in dh {
        let w5 = next_r();
        let w = [w0, w1, w2, w3, w4, w5];
        let mut v = filter6_8(w);
        if AVG != 0 {
            v = vrhadd_u8(v, w[AVG]);
        }
        st4(out, v);
        (w0, w1, w2, w3, w4) = (w1, w2, w3, w4, w5);
    }
    let w5 = ld4(&st.sub::<4>(0));
    let w = [w0, w1, w2, w3, w4, w5];
    let mut v = filter6_8(w);
    if AVG != 0 {
        v = vrhadd_u8(v, w[AVG]);
    }
    st4(dt, v);
}

simd_entry! {
/// The vertical filter at a const shape: the width picks the lane count, and the
/// `match` folds because `W` is a constant.
#[target_feature(enable = "neon")]
fn ver_block<
    S: RefSamples + Copy,
    const W: usize,
    const H: usize,
    const SH: usize,
    const AVG: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    _token: NeonToken,
) {
    const {
        assert!(
            SH == H + 5 && H >= 1 && matches!(AVG, 0 | 2 | 3),
            "ver_block requires SH == H + 5, H >= 1, and AVG in {{0, 2, 3}}"
        );
    }
    match W {
        16 => ver16_block::<S, H, SH, AVG>(src, dst),
        8 => ver8_block::<S, H, SH, AVG>(src, dst),
        4 => ver4_block::<S, H, SH, AVG>(src, dst),
        _ => ver_narrow::<S>(src, dst, W, H, AVG),
    }
}
}

// ============================================================================
// Centre (H -> V) & Fused Quarter-Pel: McHorVer22, 12/21/32/23, 11/13/31/33
// ============================================================================

/// Loads six 16-wide horizontal filter taps from a row view (`SW >= 21`) using two loads
/// (`[0..16]` and `[5..21]`) plus `vextq_u8`.
#[inline]
#[target_feature(enable = "neon")]
fn hor_taps_16<const SW: usize, V: RowSampleView<SW>>(sr: V) -> [uint8x16_t; 6] {
    let t0 = ld16(&sr.sub::<16>(0));
    let t5 = ld16(&sr.sub::<16>(5));
    let hi = vextq_u8::<11>(t5, t5);
    [
        t0,
        vextq_u8::<1>(t0, hi),
        vextq_u8::<2>(t0, hi),
        vextq_u8::<3>(t0, hi),
        vextq_u8::<4>(t0, hi),
        t5,
    ]
}

/// Loads six 8-wide horizontal filter taps from a row view (`SW >= 13`) using two loads
/// (`[0..8]` and `[5..13]`) plus `vext_u8`.
#[inline]
#[target_feature(enable = "neon")]
fn hor_taps_8<const SW: usize, V: RowSampleView<SW>>(sr: V) -> [uint8x8_t; 6] {
    let t0 = ld8(&sr.sub::<8>(0));
    let t5 = ld8(&sr.sub::<8>(5));
    let hi = vext_u8::<3>(t5, t5);
    [
        t0,
        vext_u8::<1>(t0, hi),
        vext_u8::<2>(t0, hi),
        vext_u8::<3>(t0, hi),
        vext_u8::<4>(t0, hi),
        t5,
    ]
}

/// Loads six 4-wide horizontal filter taps (in the low 4 lanes of each `uint8x8_t`) from
/// a row view (`SW >= 9`) using one 8-byte load plus byte 8 and `vext_u8`.
#[inline]
#[target_feature(enable = "neon")]
fn hor_taps_4<const SW: usize, V: RowSampleView<SW>>(sr: V) -> [uint8x8_t; 6] {
    let r0 = ld8(&sr.sub::<8>(0));
    let hi = vdup_n_u8(sr.sample(8));
    [
        r0,
        vext_u8::<1>(r0, hi),
        vext_u8::<2>(r0, hi),
        vext_u8::<3>(r0, hi),
        vext_u8::<4>(r0, hi),
        vext_u8::<5>(r0, hi),
    ]
}

/// Vertical 6-tap pass over six 8-wide horizontal `i16` intermediate rows (`H -> V`).
///
/// Each `h_i` holds exact `i16` horizontal 6-tap intermediates in `[-2550, 10710]`, so
/// pair sums stay in `[-5100, 21420]` (exact in `i16`), and `vmlal_n_s16`/`vmlsl_n_s16`
/// widen cleanly to exact `i32` before `(sum + 512) >> 10` and saturation to `u8`.
#[inline]
#[target_feature(enable = "neon")]
fn cen_ver8_from_i16(
    h0: int16x8_t,
    h1: int16x8_t,
    h2: int16x8_t,
    h3: int16x8_t,
    h4: int16x8_t,
    h5: int16x8_t,
) -> uint8x8_t {
    let h05 = vaddq_s16(h0, h5);
    let h14 = vaddq_s16(h1, h4);
    let h23 = vaddq_s16(h2, h3);
    let s_lo = vmlsl_n_s16(
        vmlal_n_s16(vmovl_s16(vget_low_s16(h05)), vget_low_s16(h23), 20),
        vget_low_s16(h14),
        5,
    );
    let s_hi = vmlsl_high_n_s16(vmlal_high_n_s16(vmovl_high_s16(h05), h23, 20), h14, 5);
    vqmovn_u16(vcombine_u16(
        vqrshrun_n_s32::<10>(s_lo),
        vqrshrun_n_s32::<10>(s_hi),
    ))
}

/// Vertical 6-tap pass over six 4-wide horizontal `i16` intermediate rows (`H -> V`),
/// returning the four clipped bytes in the low half of a `uint8x8_t`.
#[inline]
#[target_feature(enable = "neon")]
fn cen_ver4_from_i16(
    h0: int16x4_t,
    h1: int16x4_t,
    h2: int16x4_t,
    h3: int16x4_t,
    h4: int16x4_t,
    h5: int16x4_t,
) -> uint8x8_t {
    let h05 = vadd_s16(h0, h5);
    let h14 = vadd_s16(h1, h4);
    let h23 = vadd_s16(h2, h3);
    let s = vmlsl_n_s16(vmlal_n_s16(vmovl_s16(h05), h23, 20), h14, 5);
    let u = vqrshrun_n_s32::<10>(s);
    vqmovn_u16(vcombine_u16(u, u))
}

#[cold]
#[inline(never)]
fn cen_narrow<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
    mode: usize,
) {
    assert!(width <= 17);
    let sw = width + 5;
    let hor_row = |dy: isize| -> ([i16; 17], [u8; 17]) {
        let mut row = [0u8; 22];
        for (i, slot) in row[..sw].iter_mut().enumerate() {
            *slot = src.at(i as isize - 2, dy);
        }
        let mut h = [0i16; 17];
        for x in 0..width {
            let t: [u8; 6] = row[x..x + 6].try_into().expect("6 taps");
            h[x] = filter_input_8bit(&t) as i16;
        }
        let mut raw = [0u8; 17];
        if mode == 1 {
            raw[..width].copy_from_slice(&row[2..2 + width]);
        } else if mode == 3 {
            raw[..width].copy_from_slice(&row[3..3 + width]);
        }
        (h, raw)
    };
    let ((mut h0, mut r0), (mut h1, mut r1), (mut h2, mut r2), (mut h3, mut r3), (mut h4, mut r4)) =
        (hor_row(-2), hor_row(-1), hor_row(0), hor_row(1), hor_row(2));
    let mut out_row = [0u8; 17];
    for y in 0..height as isize {
        let (h5, r5) = hor_row(y + 3);
        for x in 0..width {
            let sum = (h0[x] as i32 + h5[x] as i32) - 5 * (h1[x] as i32 + h4[x] as i32)
                + 20 * (h2[x] as i32 + h3[x] as i32);
            let mut v = WelsClip1((sum + 512) >> 10);
            if mode == 1 || mode == 3 {
                let vt = [r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]];
                let ver = WelsClip1((filter_input_8bit(&vt) + 16) >> 5);
                v = ((v as u32 + ver as u32 + 1) >> 1) as u8;
            } else if mode == 2 || mode == 4 {
                let hh = if mode == 2 { h2[x] } else { h3[x] };
                let hor = WelsClip1((hh as i32 + 16) >> 5);
                v = ((v as u32 + hor as u32 + 1) >> 1) as u8;
            }
            out_row[x] = v;
        }
        dst.row_mut(y, 0, width).copy_from_slice(&out_row[..width]);
        (h0, h1, h2, h3, h4) = (h1, h2, h3, h4, h5);
        if mode == 1 || mode == 3 {
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
    }
}

/// Horizontal-first (`H -> V`) 16-wide center 6x6-tap filter (`McHorVer22` and fused
/// `McHorVer12/21/32/23` via `MODE`).
#[inline]
#[target_feature(enable = "neon")]
fn cen16_block<S: RefSamples + Copy, const H: usize, const SH: usize, const MODE: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<21, SH>(-2, -2);
    let mut d = dst.span_mut::<16, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<21, SH>(), d.split_rows_mut::<16, H>())
    else {
        cen_narrow::<S>(src, dst, 16, H, MODE);
        return;
    };

    let load_h =
        |sr: <S::Span<'_> as BlockRows>::View<'_, 21>| -> ((int16x8_t, int16x8_t), uint8x16_t) {
            let t = hor_taps_16(sr);
            let h = (tap6_lo(&t), tap6_hi(&t));
            let raw = if MODE == 1 {
                t[2]
            } else if MODE == 3 {
                t[3]
            } else {
                vdupq_n_u8(0)
            };
            (h, raw)
        };
    let mut next_h = || load_h(sh.next().expect("cen16 row"));
    let ((mut h0, mut r0), (mut h1, mut r1), (mut h2, mut r2), (mut h3, mut r3), (mut h4, mut r4)) =
        (next_h(), next_h(), next_h(), next_h(), next_h());

    let emit = |out: &mut [u8; 16],
                h0: (int16x8_t, int16x8_t),
                h1: (int16x8_t, int16x8_t),
                h2: (int16x8_t, int16x8_t),
                h3: (int16x8_t, int16x8_t),
                h4: (int16x8_t, int16x8_t),
                h5: (int16x8_t, int16x8_t),
                r0: uint8x16_t,
                r1: uint8x16_t,
                r2: uint8x16_t,
                r3: uint8x16_t,
                r4: uint8x16_t,
                r5: uint8x16_t| {
        let lo = cen_ver8_from_i16(h0.0, h1.0, h2.0, h3.0, h4.0, h5.0);
        let hi = cen_ver8_from_i16(h0.1, h1.1, h2.1, h3.1, h4.1, h5.1);
        let mut res = vcombine_u8(lo, hi);
        if MODE == 1 || MODE == 3 {
            let ver = filter6_16(&[r0, r1, r2, r3, r4, r5]);
            res = vrhaddq_u8(res, ver);
        } else if MODE == 2 || MODE == 4 {
            let hh = if MODE == 2 { h2 } else { h3 };
            let hor = vqrshrun_high_n_s16::<5>(vqrshrun_n_s16::<5>(hh.0), hh.1);
            res = vrhaddq_u8(res, hor);
        }
        st16(out, res);
    };

    for out in dh {
        let (h5, r5) = next_h();
        emit(out, h0, h1, h2, h3, h4, h5, r0, r1, r2, r3, r4, r5);
        (h0, h1, h2, h3, h4) = (h1, h2, h3, h4, h5);
        if MODE == 1 || MODE == 3 {
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
    }
    let (h5, r5) = load_h(st);
    emit(dt, h0, h1, h2, h3, h4, h5, r0, r1, r2, r3, r4, r5);
}

/// Horizontal-first (`H -> V`) 8-wide center 6x6-tap filter (`McHorVer22` and fused
/// `McHorVer12/21/32/23` via `MODE`).
#[inline]
#[target_feature(enable = "neon")]
fn cen8_block<S: RefSamples + Copy, const H: usize, const SH: usize, const MODE: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<13, SH>(-2, -2);
    let mut d = dst.span_mut::<8, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<13, SH>(), d.split_rows_mut::<8, H>())
    else {
        cen_narrow::<S>(src, dst, 8, H, MODE);
        return;
    };

    let load_h = |sr: <S::Span<'_> as BlockRows>::View<'_, 13>| -> (int16x8_t, uint8x8_t) {
        let t = hor_taps_8(sr);
        let h = tap6_8(t);
        let raw = if MODE == 1 {
            t[2]
        } else if MODE == 3 {
            t[3]
        } else {
            vdup_n_u8(0)
        };
        (h, raw)
    };
    let mut next_h = || load_h(sh.next().expect("cen8 row"));
    let ((mut h0, mut r0), (mut h1, mut r1), (mut h2, mut r2), (mut h3, mut r3), (mut h4, mut r4)) =
        (next_h(), next_h(), next_h(), next_h(), next_h());

    let emit = |out: &mut [u8; 8],
                h0: int16x8_t,
                h1: int16x8_t,
                h2: int16x8_t,
                h3: int16x8_t,
                h4: int16x8_t,
                h5: int16x8_t,
                r0: uint8x8_t,
                r1: uint8x8_t,
                r2: uint8x8_t,
                r3: uint8x8_t,
                r4: uint8x8_t,
                r5: uint8x8_t| {
        let mut res = cen_ver8_from_i16(h0, h1, h2, h3, h4, h5);
        if MODE == 1 || MODE == 3 {
            let ver = filter6_8([r0, r1, r2, r3, r4, r5]);
            res = vrhadd_u8(res, ver);
        } else if MODE == 2 || MODE == 4 {
            let hh = if MODE == 2 { h2 } else { h3 };
            res = vrhadd_u8(res, vqrshrun_n_s16::<5>(hh));
        }
        st8(out, res);
    };

    for out in dh {
        let (h5, r5) = next_h();
        emit(out, h0, h1, h2, h3, h4, h5, r0, r1, r2, r3, r4, r5);
        (h0, h1, h2, h3, h4) = (h1, h2, h3, h4, h5);
        if MODE == 1 || MODE == 3 {
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
    }
    let (h5, r5) = load_h(st);
    emit(dt, h0, h1, h2, h3, h4, h5, r0, r1, r2, r3, r4, r5);
}

/// Horizontal-first (`H -> V`) 4-wide center 6x6-tap filter (`McHorVer22` and fused
/// `McHorVer12/21/32/23` via `MODE`).
#[inline]
#[target_feature(enable = "neon")]
fn cen4_block<S: RefSamples + Copy, const H: usize, const SH: usize, const MODE: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<9, SH>(-2, -2);
    let mut d = dst.span_mut::<4, H>(0, 0);
    let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_views::<9, SH>(), d.split_rows_mut::<4, H>())
    else {
        cen_narrow::<S>(src, dst, 4, H, MODE);
        return;
    };

    let load_h = |sr: <S::Span<'_> as BlockRows>::View<'_, 9>| -> (int16x4_t, uint8x8_t) {
        let t = hor_taps_4(sr);
        let h = vget_low_s16(tap6_8(t));
        let raw = if MODE == 1 {
            t[2]
        } else if MODE == 3 {
            t[3]
        } else {
            vdup_n_u8(0)
        };
        (h, raw)
    };
    let mut next_h = || load_h(sh.next().expect("cen4 row"));
    let ((mut h0, mut r0), (mut h1, mut r1), (mut h2, mut r2), (mut h3, mut r3), (mut h4, mut r4)) =
        (next_h(), next_h(), next_h(), next_h(), next_h());

    let emit = |out: &mut [u8; 4],
                h0: int16x4_t,
                h1: int16x4_t,
                h2: int16x4_t,
                h3: int16x4_t,
                h4: int16x4_t,
                h5: int16x4_t,
                r0: uint8x8_t,
                r1: uint8x8_t,
                r2: uint8x8_t,
                r3: uint8x8_t,
                r4: uint8x8_t,
                r5: uint8x8_t| {
        let mut res = cen_ver4_from_i16(h0, h1, h2, h3, h4, h5);
        if MODE == 1 || MODE == 3 {
            let ver = filter6_8([r0, r1, r2, r3, r4, r5]);
            res = vrhadd_u8(res, ver);
        } else if MODE == 2 || MODE == 4 {
            let hh = if MODE == 2 { h2 } else { h3 };
            let hor = vqrshrun_n_s16::<5>(vcombine_s16(hh, hh));
            res = vrhadd_u8(res, hor);
        }
        st4(out, res);
    };

    for out in dh {
        let (h5, r5) = next_h();
        emit(out, h0, h1, h2, h3, h4, h5, r0, r1, r2, r3, r4, r5);
        (h0, h1, h2, h3, h4) = (h1, h2, h3, h4, h5);
        if MODE == 1 || MODE == 3 {
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        }
    }
    let (h5, r5) = load_h(st);
    emit(dt, h0, h1, h2, h3, h4, h5, r0, r1, r2, r3, r4, r5);
}

/// The horizontal 6-tap over eight 16-bit intermediates kept in registers `[a | b]`,
/// used for encoder odd-width (`W = 9, 17`) half-pel search buffers.
#[inline]
#[target_feature(enable = "neon")]
fn hor6_16bit_regs(a: int16x8_t, b: int16x8_t) -> uint8x8_t {
    let t0 = a;
    let t1 = vextq_s16::<1>(a, b);
    let t2 = vextq_s16::<2>(a, b);
    let t3 = vextq_s16::<3>(a, b);
    let t4 = vextq_s16::<4>(a, b);
    let t5 = vextq_s16::<5>(a, b);
    let a_lo = vaddl_s16(vget_low_s16(t0), vget_low_s16(t5));
    let a_hi = vaddl_high_s16(t0, t5);
    let b_lo = vaddl_s16(vget_low_s16(t1), vget_low_s16(t4));
    let b_hi = vaddl_high_s16(t1, t4);
    let c_lo = vaddl_s16(vget_low_s16(t2), vget_low_s16(t3));
    let c_hi = vaddl_high_s16(t2, t3);
    let x_lo = vmlsq_n_s32(vmlaq_n_s32(a_lo, c_lo, 20), b_lo, 5);
    let x_hi = vmlsq_n_s32(vmlaq_n_s32(a_hi, c_hi, 20), b_hi, 5);
    vqmovn_u16(vcombine_u16(
        vqrshrun_n_s32::<10>(x_lo),
        vqrshrun_n_s32::<10>(x_hi),
    ))
}

#[inline]
#[target_feature(enable = "neon")]
fn hor6_16bit_regs4(a: int16x8_t, b: int16x8_t) -> uint8x8_t {
    let lo = vget_low_s16(a);
    let hi = vget_high_s16(a);
    let t0 = lo;
    let t1 = vext_s16::<1>(lo, hi);
    let t2 = vext_s16::<2>(lo, hi);
    let t3 = vext_s16::<3>(lo, hi);
    let t4 = hi;
    let t5 = vext_s16::<1>(hi, vget_low_s16(b));
    let a_lo = vaddl_s16(t0, t5);
    let b_lo = vaddl_s16(t1, t4);
    let c_lo = vaddl_s16(t2, t3);
    let x_lo = vmlsq_n_s32(vmlaq_n_s32(a_lo, c_lo, 20), b_lo, 5);
    let u16_lo = vqrshrun_n_s32::<10>(x_lo);
    vqmovn_u16(vcombine_u16(u16_lo, u16_lo))
}

#[inline]
#[target_feature(enable = "neon")]
fn cen_row<R: BlockRows, const SW: usize>(r: &R, y: usize) -> [uint8x8_t; 3] {
    let mut v = [vdup_n_u8(0); 3];
    let (mut j, mut c) = (0usize, 0usize);
    while j + 8 <= SW {
        v[c] = ld8(&r.row::<8>(y, j));
        c += 1;
        j += 8;
    }
    if j < SW {
        v[c] = ld8(&r.row::<8>(y, SW - 8));
    }
    v
}

macro_rules! cen_odd_out_row {
    ($out:expr, $new:expr, $w0:ident, $w1:ident, $w2:ident, $w3:ident, $w4:ident) => {{
        let w5 = $new;
        let out: &mut [u8; W] = $out;
        let zero = vdupq_n_s16(0);

        let t0 = tap6_8([$w0[0], $w1[0], $w2[0], $w3[0], $w4[0], w5[0]]);
        let t1_raw = tap6_8([$w0[1], $w1[1], $w2[1], $w3[1], $w4[1], w5[1]]);
        if W == 17 {
            let t2_raw = tap6_8([$w0[2], $w1[2], $w2[2], $w3[2], $w4[2], w5[2]]);
            ($w0, $w1, $w2, $w3, $w4) = ($w1, $w2, $w3, $w4, w5);
            // `cen_row` loaded chunk 2 at `SW - 8` = `14..22` (overlap 2); shift past it
            // so `t2` starts at column 16.
            let t2 = vextq_s16::<2>(t2_raw, zero);
            let o0 = hor6_16bit_regs(t0, t1_raw);
            let o1 = hor6_16bit_regs(t1_raw, t2);
            st16(out, vcombine_u8(o0, o1));
            let a = vextq_s16::<5>(t1_raw, t2);
            let b = vextq_s16::<5>(t2, zero);
            st4(&mut out[13..], hor6_16bit_regs4(a, b));
        } else {
            ($w0, $w1, $w2, $w3, $w4) = ($w1, $w2, $w3, $w4, w5);
            // `W == 9`, `SW == 14`: chunk 1 sits at `6..14` (overlap 2); shift so `t1`
            // starts at column 8.
            let t1 = vextq_s16::<2>(t1_raw, zero);
            st8(out, hor6_16bit_regs(t0, t1));
            let a = vextq_s16::<5>(t0, t1);
            let b = vextq_s16::<5>(t1, zero);
            st4(&mut out[5..], hor6_16bit_regs4(a, b));
        }
    }};
}

#[inline]
#[target_feature(enable = "neon")]
fn cen_odd_block<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<SW, SH>(-2, -2);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (mut w0, mut w1, mut w2, mut w3, mut w4) = (
        cen_row::<_, SW>(&s, 0),
        cen_row::<_, SW>(&s, 1),
        cen_row::<_, SW>(&s, 2),
        cen_row::<_, SW>(&s, 3),
        cen_row::<_, SW>(&s, 4),
    );
    let mut y = 0;
    while y + ROW_GROUP <= H {
        let g = s.window::<SW>(y + 5, ROW_GROUP);
        let mut gd = d.window_mut::<W>(y, ROW_GROUP);
        for k in 0..ROW_GROUP {
            cen_odd_out_row!(
                gd.row_mut::<W>(k, 0),
                cen_row::<_, SW>(&g, k),
                w0,
                w1,
                w2,
                w3,
                w4
            );
        }
        y += ROW_GROUP;
    }
    while y < H {
        cen_odd_out_row!(
            d.row_mut::<W>(y, 0),
            cen_row::<_, SW>(&s.window::<SW>(y + 5, 1), 0),
            w0,
            w1,
            w2,
            w3,
            w4
        );
        y += 1;
    }
}

#[cold]
#[inline(never)]
fn diag_narrow<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
    vx: isize,
    hy: isize,
) {
    assert!(width <= 17);
    let sw = width + 5;
    let load_v = |dy: isize| -> [u8; 17] {
        let mut r = [0u8; 17];
        for (x, slot) in r[..width].iter_mut().enumerate() {
            *slot = src.at(x as isize + vx, dy);
        }
        r
    };
    let (mut r0, mut r1, mut r2, mut r3, mut r4) =
        (load_v(-2), load_v(-1), load_v(0), load_v(1), load_v(2));
    let mut hr = [0u8; 22];
    let mut out_row = [0u8; 17];
    for y in 0..height as isize {
        let r5 = load_v(y + 3);
        for (i, slot) in hr[..sw].iter_mut().enumerate() {
            *slot = src.at(i as isize - 2, y + hy);
        }
        for x in 0..width {
            let vt = [r0[x], r1[x], r2[x], r3[x], r4[x], r5[x]];
            let ht: [u8; 6] = hr[x..x + 6].try_into().expect("6 taps");
            let ver = WelsClip1((filter_input_8bit(&vt) + 16) >> 5);
            let hor = WelsClip1((filter_input_8bit(&ht) + 16) >> 5);
            out_row[x] = ((hor as u32 + ver as u32 + 1) >> 1) as u8;
        }
        dst.row_mut(y, 0, width).copy_from_slice(&out_row[..width]);
        (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
    }
}

simd_entry! {
/// `McHorVer22` (and fused `McHorVer12/21/32/23` when `MODE != 0`) over one const-shape
/// block. Uses Horizontal-first (`H -> V`) NEON filtering for `W in {16, 8, 4}`.
#[target_feature(enable = "neon")]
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
    _token: NeonToken,
) {
    const {
        assert!(
            SW == W + 5 && SH == H + 5 && H >= 1 && matches!(W, 4 | 8 | 9 | 16 | 17),
            "cen_block supports only cen_shaped widths 4, 8, 9, 16, 17 with SH == H + 5"
        );
        assert!(
            MODE == 0 || (MODE <= 4 && matches!(W, 4 | 8 | 16)),
            "cen_qpel only supports luma partition widths 4, 8, and 16"
        );
    }
    match W {
        16 => cen16_block::<S, H, SH, MODE>(src, dst),
        8 => cen8_block::<S, H, SH, MODE>(src, dst),
        4 => cen4_block::<S, H, SH, MODE>(src, dst),
        _ => cen_odd_block::<S, W, SW, H, SH>(src, dst),
    }
}

/// Fused diagonal quarter-pel filter (`McHorVer11/13/31/33`): slides a 6-row vertical
/// window down `sv` while filtering each row of `sh` horizontally and averaging in NEON
/// registers with no intermediate scratch surface.
#[target_feature(enable = "neon")]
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
    _token: NeonToken,
) {
    const {
        assert!(
            matches!(W, 16 | 8 | 4) && SW == W + 5 && SH == H + 5 && H >= 1,
            "diag_block only supports luma partition widths 4, 8, and 16"
        );
    }
    debug_assert!((vx == 0 || vx == 1) && (hy == 0 || hy == 1));
    let sh = src.span::<SW, H>(hy, -2);
    let sv = src.span::<W, SH>(-2, vx);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (Some((mut sh_h, sh_t)), Some((mut sv_h, sv_t)), Some((dh, dt))) = (
        sh.split_views::<SW, H>(),
        sv.split_views::<W, SH>(),
        d.split_rows_mut::<W, H>(),
    ) else {
        diag_narrow::<S>(src, dst, W, H, vx, hy);
        return;
    };

    if W == 16 {
        let mut next_v = || ld16(&sv_h.next().expect("diag16 ver").sub::<16>(0));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) =
            (next_v(), next_v(), next_v(), next_v(), next_v());
        let mut step = |out: &mut [u8; W], r5: uint8x16_t, hr: <S::Span<'_> as BlockRows>::View<'_, SW>| {
            let ver = filter6_16(&[r0, r1, r2, r3, r4, r5]);
            let hor = filter6_16(&hor_taps_16(hr));
            st16(out, vrhaddq_u8(hor, ver));
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        };
        for out in dh {
            let r5 = next_v();
            step(out, r5, sh_h.next().expect("diag16 hor"));
        }
        step(dt, ld16(&sv_t.sub::<16>(0)), sh_t);
    } else if W == 8 {
        let mut next_v = || ld8(&sv_h.next().expect("diag8 ver").sub::<8>(0));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) =
            (next_v(), next_v(), next_v(), next_v(), next_v());
        let mut step = |out: &mut [u8; W], r5: uint8x8_t, hr: <S::Span<'_> as BlockRows>::View<'_, SW>| {
            let ver = filter6_8([r0, r1, r2, r3, r4, r5]);
            let hor = filter6_8(hor_taps_8(hr));
            st8(out, vrhadd_u8(hor, ver));
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        };
        for out in dh {
            let r5 = next_v();
            step(out, r5, sh_h.next().expect("diag8 hor"));
        }
        step(dt, ld8(&sv_t.sub::<8>(0)), sh_t);
    } else {
        let mut next_v = || ld4(&sv_h.next().expect("diag4 ver").sub::<4>(0));
        let (mut r0, mut r1, mut r2, mut r3, mut r4) =
            (next_v(), next_v(), next_v(), next_v(), next_v());
        let mut step = |out: &mut [u8; W], r5: uint8x8_t, hr: <S::Span<'_> as BlockRows>::View<'_, SW>| {
            let ver = filter6_8([r0, r1, r2, r3, r4, r5]);
            let hor = filter6_8(hor_taps_4(hr));
            st4(out, vrhadd_u8(hor, ver));
            (r0, r1, r2, r3, r4) = (r1, r2, r3, r4, r5);
        };
        for out in dh {
            let r5 = next_v();
            step(out, r5, sh_h.next().expect("diag4 hor"));
        }
        step(dt, ld4(&sv_t.sub::<4>(0)), sh_t);
    }
}
}

// ============================================================================
// Averaging and chroma
// ============================================================================

/// `PixelAvgWidthEq16/8/4_AArch64_neon`, one row: `urhadd` per chunk. The width is
/// a const parameter for the reason [`hor_row`]'s is.
#[inline]
#[target_feature(enable = "neon")]
fn avg_row<const W: usize>(out: &mut [u8; W], a: &[u8; W], b: &[u8; W]) {
    let mut x = 0;
    while x + 16 <= W {
        st16(&mut out[x..], vrhaddq_u8(ld16(&a[x..]), ld16(&b[x..])));
        x += 16;
    }
    if x + 8 <= W {
        st8(&mut out[x..], vrhadd_u8(ld8(&a[x..]), ld8(&b[x..])));
        x += 8;
    }
    if x + 4 <= W {
        st4(&mut out[x..], vrhadd_u8(ld4(&a[x..]), ld4(&b[x..])));
        x += 4;
    }
    while x < W {
        out[x] = ((a[x] as u32 + b[x] as u32 + 1) >> 1) as u8;
        x += 1;
    }
}

simd_entry! {
/// `PixelAvgWidthEq16/8/4_AArch64_neon` over one const-shape block: one span per
/// operand, then `urhadd` per chunk per row.
#[target_feature(enable = "neon")]
fn avg_block<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
    _token: NeonToken,
) {
    let sa = a.span::<W, H>(0, 0);
    let sb = b.span::<W, H>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let mut y = 0;
    while y + ROW_GROUP <= H {
        let (ga, gb) = (sa.window::<W>(y, ROW_GROUP), sb.window::<W>(y, ROW_GROUP));
        let mut gd = d.window_mut::<W>(y, ROW_GROUP);
        for k in 0..ROW_GROUP {
            avg_row::<W>(
                gd.row_mut::<W>(k, 0),
                &ga.row::<W>(k, 0),
                &gb.row::<W>(k, 0),
            );
        }
        y += ROW_GROUP;
    }
    while y < H {
        avg_row::<W>(d.row_mut::<W>(y, 0), &sa.row::<W>(y, 0), &sb.row::<W>(y, 0));
        y += 1;
    }
}
}

/// `McChromaWidthEq8_AArch64_neon`: `umull`/`umlal` by the four byte weights, the
/// bottom row of one output row being the top row of the next.
#[inline]
#[target_feature(enable = "neon")]
fn chroma8_block<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    const { assert!(H > 0 && SH >= H + 1) };
    let s = src.span::<9, SH>(0, 0);
    let mut d = dst.span_mut::<8, H>(0, 0);
    let (wa, wb, wc, wd) = (
        vdup_n_u8(w[0]),
        vdup_n_u8(w[1]),
        vdup_n_u8(w[2]),
        vdup_n_u8(w[3]),
    );
    let (mut a, mut b) = (ld8(&s.row::<8>(0, 0)), ld8(&s.row::<8>(0, 1)));
    for y in 0..H {
        let (c, e) = (ld8(&s.row::<8>(y + 1, 0)), ld8(&s.row::<8>(y + 1, 1)));
        let t = vaddq_u16(
            vmlal_u8(vmull_u8(a, wa), b, wb),
            vmlal_u8(vmull_u8(c, wc), e, wd),
        );
        st8(d.row_mut::<8>(y, 0), vrshrn_n_u16::<6>(t));
        a = c;
        b = e;
    }
}

/// `McChromaWidthEq4_AArch64_neon`, two 4-byte rows packed per 8-lane register.
#[inline]
#[target_feature(enable = "neon")]
fn chroma4_block<S: RefSamples + Copy, const H: usize, const SH: usize>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    const { assert!(H > 0 && SH >= H + 1) };
    let s = src.span::<5, SH>(0, 0);
    let mut d = dst.span_mut::<4, H>(0, 0);
    let (wa, wb, wc, wd) = (
        vdup_n_u8(w[0]),
        vdup_n_u8(w[1]),
        vdup_n_u8(w[2]),
        vdup_n_u8(w[3]),
    );
    let (mut r0a, mut r0b) = (
        u32::from_ne_bytes(s.row::<4>(0, 0)),
        u32::from_ne_bytes(s.row::<4>(0, 1)),
    );
    let mut y = 0;
    while y + 2 <= H {
        let (r1a, r1b) = (
            u32::from_ne_bytes(s.row::<4>(y + 1, 0)),
            u32::from_ne_bytes(s.row::<4>(y + 1, 1)),
        );
        let (r2a, r2b) = (
            u32::from_ne_bytes(s.row::<4>(y + 2, 0)),
            u32::from_ne_bytes(s.row::<4>(y + 2, 1)),
        );
        let a = vreinterpret_u8_u64(vcreate_u64((r0a as u64) | ((r1a as u64) << 32)));
        let b = vreinterpret_u8_u64(vcreate_u64((r0b as u64) | ((r1b as u64) << 32)));
        let c = vreinterpret_u8_u64(vcreate_u64((r1a as u64) | ((r2a as u64) << 32)));
        let e = vreinterpret_u8_u64(vcreate_u64((r1b as u64) | ((r2b as u64) << 32)));
        let t = vaddq_u16(
            vmlal_u8(vmull_u8(a, wa), b, wb),
            vmlal_u8(vmull_u8(c, wc), e, wd),
        );
        let out = vget_lane_u64::<0>(vreinterpret_u64_u8(vrshrn_n_u16::<6>(t)));
        *d.row_mut::<4>(y, 0) = (out as u32).to_ne_bytes();
        *d.row_mut::<4>(y + 1, 0) = ((out >> 32) as u32).to_ne_bytes();
        r0a = r2a;
        r0b = r2b;
        y += 2;
    }
    while y < H {
        let (r1a, r1b) = (
            u32::from_ne_bytes(s.row::<4>(y + 1, 0)),
            u32::from_ne_bytes(s.row::<4>(y + 1, 1)),
        );
        let a = vreinterpret_u8_u64(vcreate_u64(r0a as u64));
        let b = vreinterpret_u8_u64(vcreate_u64(r0b as u64));
        let c = vreinterpret_u8_u64(vcreate_u64(r1a as u64));
        let e = vreinterpret_u8_u64(vcreate_u64(r1b as u64));
        let t = vaddq_u16(
            vmlal_u8(vmull_u8(a, wa), b, wb),
            vmlal_u8(vmull_u8(c, wc), e, wd),
        );
        st4(d.row_mut::<4>(y, 0), vrshrn_n_u16::<6>(t));
        r0a = r1a;
        r0b = r1b;
        y += 1;
    }
}

/// The 2-wide chroma block, which upstream has no NEON routine for: the scalar over
/// the same two spans.
#[inline(always)]
fn chroma_odd_block<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
) {
    let (a, b, c, e) = (w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32);
    let s = src.span::<SW, SH>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        let (r0, r1) = (s.row::<SW>(y, 0), s.row::<SW>(y + 1, 0));
        let out = d.row_mut::<W>(y, 0);
        for j in 0..W {
            out[j] = ((a * r0[j] as i32
                + b * r0[j + 1] as i32
                + c * r1[j] as i32
                + e * r1[j + 1] as i32
                + 32)
                >> 6) as u8;
        }
    }
}

#[cold]
#[inline(never)]
fn chroma_narrow<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
    width: usize,
    height: usize,
    avg_dst: bool,
) {
    let (a, b, c, e) = (w[0] as i32, w[1] as i32, w[2] as i32, w[3] as i32);
    for y in 0..height as isize {
        let out = dst.row_mut(y, 0, width);
        for (j, o) in out.iter_mut().enumerate() {
            let x = j as isize;
            let v = ((a * src.at(x, y) as i32
                + b * src.at(x + 1, y) as i32
                + c * src.at(x, y + 1) as i32
                + e * src.at(x + 1, y + 1) as i32
                + 32)
                >> 6) as u8;
            if avg_dst {
                *o = ((*o as u32 + v as u32 + 1) >> 1) as u8;
            } else {
                *o = v;
            }
        }
    }
}

/// Packs two 2-byte rows (`u` in bytes `0..2`, `v` in bytes `2..4`) into the low half of
/// a `uint8x8_t`.
#[inline]
#[target_feature(enable = "neon")]
fn pair2_arr(u: [u8; 2], v: [u8; 2]) -> uint8x8_t {
    let lo = u16::from_ne_bytes(u) as u64;
    let hi = u16::from_ne_bytes(v) as u64;
    vcreate_u8(lo | (hi << 16))
}

simd_entry! {
/// The bilinear chroma filter at a const shape: the width picks the kernel, and the
/// `match` folds because `W` is a constant.
#[target_feature(enable = "neon")]
fn chroma_block<
    S: RefSamples + Copy,
    const W: usize,
    const SW: usize,
    const H: usize,
    const SH: usize,
>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    w: &[u8; 4],
    _token: NeonToken,
) {
    match W {
        8 => chroma8_block::<S, H, SH>(src, dst, w),
        4 => chroma4_block::<S, H, SH>(src, dst, w),
        _ => chroma_odd_block::<S, W, SW, H, SH>(src, dst, w),
    }
}

/// Paired Cb+Cr NEON bilinear chroma filter, optionally fused with in-place rounded
/// average (`vrhadd_u8`) into `dst` when `AVG_DST` is true.
///
/// Shares weight registers and loop control across both planes:
/// - `W == 8`: processes Cb and Cr 8-wide in lockstep per row.
/// - `W == 4`: packs `[U_row (4B) | V_row (4B)]` into one 8-lane vector (half the SIMD ops).
/// - `W == 2`: packs `[U_row (2B) | V_row (2B)]` into the low 4 lanes of one vector.
#[target_feature(enable = "neon")]
fn chroma_uv_neon<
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
    _token: NeonToken,
) {
    const {
        assert!(
            (W == 8 || W == 4 || W == 2) && SW == W + 1 && SH == H + 1 && H >= 2,
            "chroma_uv_neon supports W in {{8, 4, 2}} with H >= 2"
        );
    }
    let su = src_u.span::<SW, SH>(0, 0);
    let sv = src_v.span::<SW, SH>(0, 0);
    let mut du = dst_u.span_mut::<W, H>(0, 0);
    let mut dv = dst_v.span_mut::<W, H>(0, 0);
    let (
        Some((mut su_h, su_t)),
        Some((mut sv_h, sv_t)),
        Some((du_h, du_t)),
        Some((mut dv_h, dv_t)),
    ) = (
        su.split_views::<SW, SH>(),
        sv.split_views::<SW, SH>(),
        du.split_rows_mut::<W, H>(),
        dv.split_rows_mut::<W, H>(),
    )
    else {
        chroma_narrow::<S>(src_u, dst_u, w, W, H, AVG_DST);
        chroma_narrow::<S>(src_v, dst_v, w, W, H, AVG_DST);
        return;
    };

    let (wa, wb, wc, wd) = (
        vdup_n_u8(w[0]),
        vdup_n_u8(w[1]),
        vdup_n_u8(w[2]),
        vdup_n_u8(w[3]),
    );

    if W == 8 {
        let ru0 = su_h.next().expect("chroma u row 0");
        let rv0 = sv_h.next().expect("chroma v row 0");
        let (mut ua, mut ub) = (ld8(&ru0.sub::<8>(0)), ld8(&ru0.sub::<8>(1)));
        let (mut va, mut vb) = (ld8(&rv0.sub::<8>(0)), ld8(&rv0.sub::<8>(1)));

        macro_rules! step8 {
            ($ru:expr, $rv:expr, $out_u:expr, $out_v:expr) => {{
                let (uc, ue) = (ld8(&$ru.sub::<8>(0)), ld8(&$ru.sub::<8>(1)));
                let (vc, ve) = (ld8(&$rv.sub::<8>(0)), ld8(&$rv.sub::<8>(1)));
                let tu = vaddq_u16(
                    vmlal_u8(vmull_u8(ua, wa), ub, wb),
                    vmlal_u8(vmull_u8(uc, wc), ue, wd),
                );
                let tv = vaddq_u16(
                    vmlal_u8(vmull_u8(va, wa), vb, wb),
                    vmlal_u8(vmull_u8(vc, wc), ve, wd),
                );
                let mut pu = vrshrn_n_u16::<6>(tu);
                let mut pv = vrshrn_n_u16::<6>(tv);
                if AVG_DST {
                    pu = vrhadd_u8(pu, ld8($out_u));
                    pv = vrhadd_u8(pv, ld8($out_v));
                }
                st8($out_u, pu);
                st8($out_v, pv);
                (uc, ue, vc, ve)
            }};
        }

        for out_u in du_h {
            let out_v = dv_h.next().expect("chroma v dst row");
            let ru = su_h.next().expect("chroma u head row");
            let rv = sv_h.next().expect("chroma v head row");
            (ua, ub, va, vb) = step8!(ru, rv, out_u, out_v);
        }
        let _ = step8!(su_t, sv_t, du_t, dv_t);
    } else if W == 4 {
        let ru0 = su_h.next().expect("chroma u row 0");
        let rv0 = sv_h.next().expect("chroma v row 0");
        let mut a = pair4_arr(ru0.sub::<4>(0), rv0.sub::<4>(0));
        let mut b = pair4_arr(ru0.sub::<4>(1), rv0.sub::<4>(1));

        macro_rules! step4 {
            ($ru:expr, $rv:expr, $out_u:expr, $out_v:expr) => {{
                let c = pair4_arr($ru.sub::<4>(0), $rv.sub::<4>(0));
                let e = pair4_arr($ru.sub::<4>(1), $rv.sub::<4>(1));
                let t = vaddq_u16(
                    vmlal_u8(vmull_u8(a, wa), b, wb),
                    vmlal_u8(vmull_u8(c, wc), e, wd),
                );
                let mut p = vrshrn_n_u16::<6>(t);
                let ou = $out_u.first_chunk_mut::<4>().expect("4 bytes");
                let ov = $out_v.first_chunk_mut::<4>().expect("4 bytes");
                if AVG_DST {
                    p = vrhadd_u8(p, pair4_arr(*ou, *ov));
                }
                let out64 = vget_lane_u64::<0>(vreinterpret_u64_u8(p));
                *ou = (out64 as u32).to_ne_bytes();
                *ov = ((out64 >> 32) as u32).to_ne_bytes();
                (c, e)
            }};
        }

        for out_u in du_h {
            let out_v = dv_h.next().expect("chroma v dst row");
            let ru = su_h.next().expect("chroma u head row");
            let rv = sv_h.next().expect("chroma v head row");
            (a, b) = step4!(ru, rv, out_u, out_v);
        }
        let _ = step4!(su_t, sv_t, du_t, dv_t);
    } else {
        // W == 2: pack [U(2B) | V(2B)] in low 32 bits of uint8x8_t.
        let ru0 = su_h.next().expect("chroma u row 0");
        let rv0 = sv_h.next().expect("chroma v row 0");
        let mut a = pair2_arr(ru0.sub::<2>(0), rv0.sub::<2>(0));
        let mut b = pair2_arr(ru0.sub::<2>(1), rv0.sub::<2>(1));

        macro_rules! step2 {
            ($ru:expr, $rv:expr, $out_u:expr, $out_v:expr) => {{
                let c = pair2_arr($ru.sub::<2>(0), $rv.sub::<2>(0));
                let e = pair2_arr($ru.sub::<2>(1), $rv.sub::<2>(1));
                let t = vaddq_u16(
                    vmlal_u8(vmull_u8(a, wa), b, wb),
                    vmlal_u8(vmull_u8(c, wc), e, wd),
                );
                let mut p = vrshrn_n_u16::<6>(t);
                let ou = $out_u.first_chunk_mut::<2>().expect("2 bytes");
                let ov = $out_v.first_chunk_mut::<2>().expect("2 bytes");
                if AVG_DST {
                    p = vrhadd_u8(p, pair2_arr(*ou, *ov));
                }
                let out32 = vget_lane_u32::<0>(vreinterpret_u32_u8(p));
                *ou = (out32 as u16).to_ne_bytes();
                *ov = ((out32 >> 16) as u16).to_ne_bytes();
                (c, e)
            }};
        }

        for out_u in du_h {
            let out_v = dv_h.next().expect("chroma v dst row");
            let ru = su_h.next().expect("chroma u head row");
            let rv = sv_h.next().expect("chroma v head row");
            (a, b) = step2!(ru, rv, out_u, out_v);
        }
        let _ = step2!(su_t, sv_t, du_t, dv_t);
    }
}
}

// ============================================================================
// The entry points, named as the slots they fill
// ============================================================================

/// The NEON leaf set — `McLeaves` over the const-shape blocks above, for the shape
/// dispatch and the quarter-pel composites in `common/mc.rs`.
#[derive(Copy, Clone)]
pub struct NeonLeaves;

impl McLeaves for NeonLeaves {
    /// `McLuma_AArch64_neon` has `McHorVer10/30/01/03` as single kernels; this file's
    /// `AVG` parameter is them. See [`McLeaves::FUSED_QPEL`].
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
        hor_block::<S, W, SW, H, AVG>(src, dst, neon_token())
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
        ver_block::<S, W, H, SH, AVG>(src, dst, neon_token())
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
        cen_block::<S, W, SW, H, SH, 0>(src, dst, neon_token())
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
        cen_block::<S, W, SW, H, SH, MODE>(src, dst, neon_token())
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
        diag_block::<S, W, SW, H, SH>(src, dst, VX, HY, neon_token())
    }
    #[inline(always)]
    fn avg<A: RefSamples, B: RefSamples, const W: usize, const H: usize>(
        self,
        dst: &mut PlaneCursorMut<'_>,
        a: &A,
        b: &B,
    ) {
        avg_block::<A, B, W, H>(dst, a, b, neon_token())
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
        chroma_block::<S, W, SW, H, SH>(src, dst, w, neon_token())
    }
}

/// `PixelAvg_AArch64_neon`.
#[inline]
pub fn pixel_avg<A: RefSamples, B: RefSamples>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
    width: usize,
    height: usize,
) {
    avg_shaped(NeonLeaves, dst, a, b, width, height)
}

#[inline]
#[target_feature(enable = "neon")]
fn avg_in_place_row<const W: usize>(out: &mut [u8; W], src: &[u8; W]) {
    let mut x = 0;
    while x + 16 <= W {
        let v = vrhaddq_u8(ld16(&out[x..]), ld16(&src[x..]));
        st16(&mut out[x..], v);
        x += 16;
    }
    if x + 8 <= W {
        let v = vrhadd_u8(ld8(&out[x..]), ld8(&src[x..]));
        st8(&mut out[x..], v);
        x += 8;
    }
    if x + 4 <= W {
        let v = vrhadd_u8(ld4(&out[x..]), ld4(&src[x..]));
        st4(&mut out[x..], v);
        x += 4;
    }
    while x < W {
        out[x] = ((out[x] as u32 + src[x] as u32 + 1) >> 1) as u8;
        x += 1;
    }
}

simd_entry! {
#[target_feature(enable = "neon")]
fn pixel_avg_in_place_neon<const W: usize, const H: usize, S: RefSamples>(
    dst: &mut PlaneCursorMut<'_>,
    src: &S,
    _token: NeonToken,
) {
    let s = src.span::<W, H>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    if let (Some((mut sh, st)), Some((dh, dt))) =
        (s.split_rows::<W, H>(), d.split_rows_mut::<W, H>())
    {
        for out in dh {
            avg_in_place_row::<W>(out, &sh.next().expect("avg head row"));
        }
        avg_in_place_row::<W>(dt, &st());
    } else {
        let mut y = 0;
        while y + ROW_GROUP <= H {
            let gs = s.window::<W>(y, ROW_GROUP);
            let mut gd = d.window_mut::<W>(y, ROW_GROUP);
            for k in 0..ROW_GROUP {
                avg_in_place_row::<W>(gd.row_mut::<W>(k, 0), &gs.row::<W>(k, 0));
            }
            y += ROW_GROUP;
        }
        while y < H {
            avg_in_place_row::<W>(d.row_mut::<W>(y, 0), &s.row::<W>(y, 0));
            y += 1;
        }
    }
}
}

/// In-place NEON pixel averaging: `dst[y][x] = (dst[y][x] + src[y][x] + 1) >> 1`.
#[inline(always)]
pub fn pixel_avg_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
) {
    pixel_avg_in_place_neon::<W, H, _>(dst, src, neon_token())
}

#[inline(never)]
fn weight_in_place_scalar(
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
    log2_denom: i32,
    w: i32,
    offset: i32,
) {
    let w64 = w as i64;
    let off64 = offset as i64;
    if log2_denom >= 1 {
        let shift = (log2_denom as u32).min(62);
        let round = 1i64 << (shift - 1);
        for y in 0..height as isize {
            for p in dst.row_mut(y, 0, width) {
                let v = (((*p as i64) * w64 + round) >> shift) + off64;
                *p = v.clamp(0, 255) as u8;
            }
        }
    } else {
        for y in 0..height as isize {
            for p in dst.row_mut(y, 0, width) {
                let v = (*p as i64) * w64 + off64;
                *p = v.clamp(0, 255) as u8;
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn weight_8px_neon(
    px: uint8x8_t,
    w_vec: int16x8_t,
    shift_vec: int16x8_t,
    off_vec: int16x8_t,
) -> uint8x8_t {
    let p16 = vreinterpretq_s16_u16(vmovl_u8(px));
    let shifted = vrshlq_s16(vmulq_s16(p16, w_vec), shift_vec);
    vqmovun_s16(vqaddq_s16(shifted, off_vec))
}

#[inline]
#[target_feature(enable = "neon")]
fn weight_row_neon<const W: usize>(
    out: &mut [u8; W],
    w_vec: int16x8_t,
    shift_vec: int16x8_t,
    off_vec: int16x8_t,
) {
    if W == 16 {
        let px = ld16(out);
        let lo = weight_8px_neon(vget_low_u8(px), w_vec, shift_vec, off_vec);
        let hi = weight_8px_neon(vget_high_u8(px), w_vec, shift_vec, off_vec);
        st16(out, vcombine_u8(lo, hi));
    } else if W == 8 {
        let v = weight_8px_neon(ld8(out), w_vec, shift_vec, off_vec);
        st8(out, v);
    } else if W == 4 {
        let v = weight_8px_neon(ld4(out), w_vec, shift_vec, off_vec);
        st4(out, v);
    }
}

simd_entry! {
#[target_feature(enable = "neon")]
fn weight_in_place_neon<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    log2_denom: i32,
    w: i32,
    offset: i32,
    _token: NeonToken,
) {
    let w_vec = vdupq_n_s16(w as i16);
    let shift_vec = vdupq_n_s16(-(log2_denom as i16));
    let off_vec = vdupq_n_s16(offset as i16);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (mut dh, dt) = d.split_rows_mut::<W, H>().expect("stride >= W");
    if W == 4 && H >= 2 && H % 2 == 0 {
        for _ in 0..(H / 2 - 1) {
            let r0 = dh
                .next()
                .expect("weight r0")
                .first_chunk_mut::<4>()
                .expect("4 bytes");
            let r1 = dh
                .next()
                .expect("weight r1")
                .first_chunk_mut::<4>()
                .expect("4 bytes");
            let out = weight_8px_neon(pair4_arr(*r0, *r1), w_vec, shift_vec, off_vec);
            let out64 = vget_lane_u64::<0>(vreinterpret_u64_u8(out));
            *r0 = (out64 as u32).to_ne_bytes();
            *r1 = ((out64 >> 32) as u32).to_ne_bytes();
        }
        let r0 = dh
            .next()
            .expect("weight last r0")
            .first_chunk_mut::<4>()
            .expect("4 bytes");
        let r1 = dt.first_chunk_mut::<4>().expect("4 bytes");
        let out = weight_8px_neon(pair4_arr(*r0, *r1), w_vec, shift_vec, off_vec);
        let out64 = vget_lane_u64::<0>(vreinterpret_u64_u8(out));
        *r0 = (out64 as u32).to_ne_bytes();
        *r1 = ((out64 >> 32) as u32).to_ne_bytes();
    } else {
        for out in dh {
            weight_row_neon::<W>(out, w_vec, shift_vec, off_vec);
        }
        weight_row_neon::<W>(dt, w_vec, shift_vec, off_vec);
    }
}
}

/// In-place NEON weighted prediction:
/// `dst[y][x] = clip_u8(((dst[y][x] * w + round) >> log2_denom) + offset)`.
#[inline(always)]
pub fn weight_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    log2_denom: i32,
    w: i32,
    offset: i32,
) {
    if (0..=7).contains(&log2_denom) && w == (1 << log2_denom) && offset == 0 {
        return;
    }
    if (W == 16 || W == 8 || W == 4)
        && dst.stride() >= W
        && (0..=7).contains(&log2_denom)
        && (-128..=128).contains(&w)
        && (-32768..=32767).contains(&offset)
    {
        weight_in_place_neon::<W, H>(dst, log2_denom, w, offset, neon_token());
    } else {
        weight_in_place_scalar(dst, W, H, log2_denom, w, offset);
    }
}

#[inline(never)]
fn bi_weight_in_place_scalar(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    width: usize,
    height: usize,
    log2_denom: i32,
    w0: i32,
    w1: i32,
    offset: i32,
) {
    let (w0, w1, off) = (w0 as i64, w1 as i64, offset as i64);
    if log2_denom >= 0 {
        let ld = (log2_denom as u32).min(61);
        let shift = ld + 1;
        let round = 1i64 << ld;
        for y in 0..height as isize {
            let sr = src.row(y, 0, width);
            let dr = dst.row_mut(y, 0, width);
            for (d, &s) in dr.iter_mut().zip(sr.iter()) {
                let v = (((*d as i64) * w0 + (s as i64) * w1 + round) >> shift) + off;
                *d = v.clamp(0, 255) as u8;
            }
        }
    } else {
        for y in 0..height as isize {
            let sr = src.row(y, 0, width);
            let dr = dst.row_mut(y, 0, width);
            for (d, &s) in dr.iter_mut().zip(sr.iter()) {
                let v = (*d as i64) * w0 + (s as i64) * w1 + off;
                *d = v.clamp(0, 255) as u8;
            }
        }
    }
}

#[inline]
#[target_feature(enable = "neon")]
fn bi_weight_8px_neon(
    d_px: uint8x8_t,
    s_px: uint8x8_t,
    w0_vec: int16x8_t,
    w1_vec: int16x8_t,
    shift_vec: int16x8_t,
    off_vec: int16x8_t,
) -> uint8x8_t {
    let d16 = vreinterpretq_s16_u16(vmovl_u8(d_px));
    let s16 = vreinterpretq_s16_u16(vmovl_u8(s_px));
    let sum = vmlaq_s16(vmulq_s16(d16, w0_vec), s16, w1_vec);
    let shifted = vrshlq_s16(sum, shift_vec);
    vqmovun_s16(vqaddq_s16(shifted, off_vec))
}

#[inline]
#[target_feature(enable = "neon")]
fn bi_weight_row_neon<const W: usize>(
    out: &mut [u8; W],
    sr: &[u8; W],
    w0_vec: int16x8_t,
    w1_vec: int16x8_t,
    shift_vec: int16x8_t,
    off_vec: int16x8_t,
) {
    if W == 16 {
        let d16 = ld16(out);
        let s16 = ld16(sr);
        let lo = bi_weight_8px_neon(
            vget_low_u8(d16),
            vget_low_u8(s16),
            w0_vec,
            w1_vec,
            shift_vec,
            off_vec,
        );
        let hi = bi_weight_8px_neon(
            vget_high_u8(d16),
            vget_high_u8(s16),
            w0_vec,
            w1_vec,
            shift_vec,
            off_vec,
        );
        st16(out, vcombine_u8(lo, hi));
    } else if W == 8 {
        let v = bi_weight_8px_neon(ld8(out), ld8(sr), w0_vec, w1_vec, shift_vec, off_vec);
        st8(out, v);
    } else if W == 4 {
        let v = bi_weight_8px_neon(ld4(out), ld4(sr), w0_vec, w1_vec, shift_vec, off_vec);
        st4(out, v);
    }
}

simd_entry! {
#[target_feature(enable = "neon")]
fn bi_weight_in_place_neon<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    log2_denom: i32,
    w0: i32,
    w1: i32,
    offset: i32,
    _token: NeonToken,
) {
    let w0_vec = vdupq_n_s16(w0 as i16);
    let w1_vec = vdupq_n_s16(w1 as i16);
    let shift_vec = vdupq_n_s16(-((log2_denom + 1) as i16));
    let off_vec = vdupq_n_s16(offset as i16);

    let s = src.span::<W, H>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (Some((mut sh, st)), Some((mut dh, dt))) =
        (s.split_rows::<W, H>(), d.split_rows_mut::<W, H>())
    else {
        bi_weight_in_place_scalar(dst, src, W, H, log2_denom, w0, w1, offset);
        return;
    };
    if W == 4 && H >= 2 && H % 2 == 0 {
        for _ in 0..(H / 2 - 1) {
            let r0 = dh
                .next()
                .expect("biw r0")
                .first_chunk_mut::<4>()
                .expect("4 bytes");
            let r1 = dh
                .next()
                .expect("biw r1")
                .first_chunk_mut::<4>()
                .expect("4 bytes");
            let s0 = *sh
                .next()
                .expect("biw s0")
                .first_chunk::<4>()
                .expect("4 bytes");
            let s1 = *sh
                .next()
                .expect("biw s1")
                .first_chunk::<4>()
                .expect("4 bytes");
            let out = bi_weight_8px_neon(
                pair4_arr(*r0, *r1),
                pair4_arr(s0, s1),
                w0_vec,
                w1_vec,
                shift_vec,
                off_vec,
            );
            let out64 = vget_lane_u64::<0>(vreinterpret_u64_u8(out));
            *r0 = (out64 as u32).to_ne_bytes();
            *r1 = ((out64 >> 32) as u32).to_ne_bytes();
        }
        let r0 = dh
            .next()
            .expect("biw last r0")
            .first_chunk_mut::<4>()
            .expect("4 bytes");
        let r1 = dt.first_chunk_mut::<4>().expect("4 bytes");
        let s0 = *sh
            .next()
            .expect("biw last s0")
            .first_chunk::<4>()
            .expect("4 bytes");
        let s1 = *st().first_chunk::<4>().expect("4 bytes");
        let out = bi_weight_8px_neon(
            pair4_arr(*r0, *r1),
            pair4_arr(s0, s1),
            w0_vec,
            w1_vec,
            shift_vec,
            off_vec,
        );
        let out64 = vget_lane_u64::<0>(vreinterpret_u64_u8(out));
        *r0 = (out64 as u32).to_ne_bytes();
        *r1 = ((out64 >> 32) as u32).to_ne_bytes();
    } else {
        for out in dh {
            bi_weight_row_neon::<W>(
                out,
                &sh.next().expect("biw src row"),
                w0_vec,
                w1_vec,
                shift_vec,
                off_vec,
            );
        }
        bi_weight_row_neon::<W>(dt, &st(), w0_vec, w1_vec, shift_vec, off_vec);
    }
}
}

/// In-place NEON weighted bi-prediction:
/// `dst[y][x] = clip_u8(((dst[y][x] * w0 + src[y][x] * w1 + (1 << log2_denom)) >> (log2_denom + 1)) + offset)`.
#[inline(never)]
pub fn bi_weight_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    log2_denom: i32,
    w0: i32,
    w1: i32,
    offset: i32,
) {
    if (0..=7).contains(&log2_denom) {
        let one = 1i32 << log2_denom;
        if w0 == one && w1 == one && offset == 0 {
            pixel_avg_in_place::<W, H>(dst, src);
            return;
        }
        let max_sum = (w0.max(0) + w1.max(0)) * 255;
        let min_sum = (w0.min(0) + w1.min(0)) * 255;
        if (W == 16 || W == 8 || W == 4)
            && dst.stride() >= W
            && (-128..=128).contains(&w0)
            && (-128..=128).contains(&w1)
            && max_sum <= 32767
            && min_sum >= -32768
            && (-32768..=32767).contains(&offset)
        {
            bi_weight_in_place_neon::<W, H>(dst, src, log2_denom, w0, w1, offset, neon_token());
            return;
        }
    }
    bi_weight_in_place_scalar(dst, src, W, H, log2_denom, w0, w1, offset);
}

/// `McChroma_AArch64_neon`: the copy path on a whole-sample vector, else the
/// bilinear kernels.
#[inline(always)]
pub fn mc_chroma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    if ((mv_x | mv_y) & 0x07) == 0 {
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
            let tok = neon_token();
            pixel_avg_in_place_neon::<W, H, S>(dst_u, src_u, tok);
            pixel_avg_in_place_neon::<W, H, S>(dst_v, src_v, tok);
        } else {
            copy_block::<W, H, S>(src_u, dst_u);
            copy_block::<W, H, S>(src_v, dst_v);
        }
        return;
    }
    let w = &g_kuiABCD[dy][dx];
    let tok = neon_token();
    match (W, H) {
        (8, 8) => chroma_uv_neon::<S, 8, 9, 8, 9, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        (8, 4) => chroma_uv_neon::<S, 8, 9, 4, 5, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        (4, 8) => chroma_uv_neon::<S, 4, 5, 8, 9, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        (4, 4) => chroma_uv_neon::<S, 4, 5, 4, 5, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        (4, 2) => chroma_uv_neon::<S, 4, 5, 2, 3, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        (2, 4) => chroma_uv_neon::<S, 2, 3, 4, 5, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        (2, 2) => chroma_uv_neon::<S, 2, 3, 2, 3, AVG_DST>(src_u, dst_u, src_v, dst_v, w, tok),
        _ => {
            note_runtime_shape();
            chroma_narrow::<S>(src_u, dst_u, w, W, H, AVG_DST);
            chroma_narrow::<S>(src_v, dst_v, w, W, H, AVG_DST);
        }
    }
}

/// Paired Cb+Cr NEON chroma MC.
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

/// Paired Cb+Cr NEON chroma MC fused with in-place rounded average into `dst`.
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

/// The fractional half of [`mc_chroma`]. Inlined so constant `width` and `height` at
/// the call site fold the shape `match` in [`chroma_shaped`], matching `mc_chroma_c`.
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
    chroma_shaped(NeonLeaves, src, dst, w, width, height)
}

/// `McHorVer20_AArch64_neon` and `McHorVer20Width5Or9Or17_AArch64_neon`.
#[inline]
pub fn mc_hor_ver20<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    hor_shaped::<NeonLeaves, S, 0>(NeonLeaves, src, dst, width, height)
}

/// `McHorVer02_AArch64_neon` and `McHorVer02Height5Or9Or17_AArch64_neon`.
#[inline]
pub fn mc_hor_ver02<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    ver_shaped::<NeonLeaves, S, 0>(NeonLeaves, src, dst, width, height)
}

/// `McHorVer22_AArch64_neon` and `McHorVer22Width5Or9Or17Height5Or9Or17_AArch64_neon`.
#[inline]
pub fn mc_hor_ver22<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    cen_shaped(NeonLeaves, src, dst, width, height)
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
    luma_shaped_frac::<NeonLeaves, S, W, SW, H, SH>(NeonLeaves, src, dst, mv_x, mv_y);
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

/// `McLuma_AArch64_neon`: all 15 fractional quarter-pel positions fused in NEON
/// (`hor`/`ver` `_AVERAGE_WITH_`, `cen_qpel`, and `diag_qpel`) with inline whole-pel copy.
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

/// Whether [`prefetch_rows`] emits hardware prefetch instructions on this target.
pub const HAS_PREFETCH: bool = false;

/// Hints the CPU to prefetch `ROWS` cache lines starting at `buf[offset]` with
/// row step `stride` (no-op on AArch64 while `stdarch_aarch64_prefetch` is unstable).
#[inline(always)]
pub fn prefetch_rows<const ROWS: usize>(_buf: &[u8], _offset: usize, _stride: usize) {}

// ============================================================================
// Unit Tests: Differential Parity Against Scalar Kernels
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    // These MUST be the `_c` scalar kernels, not the same-named dispatchers: the
    // dispatchers route to the very kernels under test.
    use crate::common::mc::{
        bi_weight_in_place_c as scalar_bi_weight_in_place, mc_chroma_avg_c as scalar_mc_chroma_avg,
        mc_chroma_with_frag_mv, mc_copy, mc_hor_ver02_c as scalar_hor_ver02,
        mc_hor_ver20_c as scalar_hor_ver20, mc_hor_ver22_c as scalar_hor_ver22,
        mc_luma_c as scalar_luma, pixel_avg_c as scalar_pixel_avg,
        pixel_avg_in_place_c as scalar_pixel_avg_in_place,
        weight_in_place_c as scalar_weight_in_place,
    };
    use crate::safe::plane::PlaneCursor;

    const STRIDE: usize = 64;
    const ROWS: usize = 64;

    fn filled_plane() -> Vec<u8> {
        let mut v = vec![0u8; STRIDE * ROWS];
        let mut s: u32 = 0xdead_beef;
        for b in v.iter_mut() {
            s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            *b = (s >> 16) as u8;
        }
        v
    }

    /// Columns alternating between the filter's extremes, so the vertical outputs hit
    /// `10710` and `-2550` on neighbouring columns and the centre kernel's horizontal
    /// pass sees its largest intermediates.
    fn adversarial_plane() -> Vec<u8> {
        let mut v = vec![0u8; STRIDE * ROWS];
        for y in 0..ROWS {
            for x in 0..STRIDE {
                // Rows -2, 3 and 0, 1 of the six-tap window high, rows -1, 2 low, on
                // even columns; the opposite on odd columns.
                let high_row = matches!(y % 6, 0 | 2 | 3 | 5);
                let even = x % 2 == 0;
                v[y * STRIDE + x] = if high_row == even { 255 } else { 0 };
            }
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
            scalar_pixel_avg(
                &mut PlaneCursorMut::new(&mut dst_scalar, 10 * STRIDE + 8, STRIDE),
                &ca,
                &cb,
                w,
                h,
            );
            pixel_avg(
                &mut PlaneCursorMut::new(&mut dst_simd, 10 * STRIDE + 8, STRIDE),
                &ca,
                &cb,
                w,
                h,
            );
            assert_eq!(dst_scalar, dst_simd, "pixel_avg mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_chroma_parity() {
        let base = filled_plane();
        let src = PlaneCursor::new(&base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;
        for &(w, h) in &[(8, 8), (8, 4), (4, 8), (4, 4), (4, 2), (2, 4), (2, 2)] {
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
                    mc_chroma(
                        &src,
                        &mut PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE),
                        dx,
                        dy,
                        w,
                        h,
                    );
                    assert_eq!(
                        dst_scalar, dst_simd,
                        "mc_chroma mismatch at {w}x{h} with mv=({dx}, {dy})"
                    );
                }
            }
        }
    }

    fn check_hor20(base: &[u8]) {
        let src = PlaneCursor::new(base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;
        for &(w, h) in &[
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
        ] {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];
            scalar_hor_ver20(
                &src,
                &mut PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE),
                w,
                h,
            );
            mc_hor_ver20(
                &src,
                &mut PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE),
                w,
                h,
            );
            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver20 mismatch at {w}x{h}");
        }
    }

    fn check_ver02(base: &[u8]) {
        let src = PlaneCursor::new(base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;
        for &(w, h) in &[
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
        ] {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];
            scalar_hor_ver02(
                &src,
                &mut PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE),
                w,
                h,
            );
            mc_hor_ver02(
                &src,
                &mut PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE),
                w,
                h,
            );
            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver02 mismatch at {w}x{h}");
        }
    }

    fn check_ver22(base: &[u8]) {
        let src = PlaneCursor::new(base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;
        for &(w, h) in &[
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
        ] {
            let mut dst_scalar = vec![0u8; STRIDE * ROWS];
            let mut dst_simd = vec![0u8; STRIDE * ROWS];
            scalar_hor_ver22(
                &src,
                &mut PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE),
                w,
                h,
            );
            mc_hor_ver22(
                &src,
                &mut PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE),
                w,
                h,
            );
            assert_eq!(dst_scalar, dst_simd, "mc_hor_ver22 mismatch at {w}x{h}");
        }
    }

    #[test]
    fn test_mc_hor_ver20_parity() {
        check_hor20(&filled_plane());
        check_hor20(&adversarial_plane());
    }

    #[test]
    fn test_mc_hor_ver02_parity() {
        check_ver02(&filled_plane());
        check_ver02(&adversarial_plane());
    }

    /// The centre kernel over noise and over the adversarial plane, where a 16-bit
    /// horizontal pass would wrap and the widened one has to agree with the scalar.
    #[test]
    fn test_mc_hor_ver22_parity() {
        check_ver22(&filled_plane());
        check_ver22(&adversarial_plane());
    }

    #[test]
    fn test_mc_luma_parity() {
        for base in [filled_plane(), adversarial_plane()] {
            let src = PlaneCursor::new(&base, 10 * STRIDE + 10, STRIDE);
            let dst_c = 20 * STRIDE + 10;
            for &(w, h) in &[(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)] {
                for qy in 0..4i16 {
                    for qx in 0..4i16 {
                        let mut dst_scalar = vec![0u8; STRIDE * ROWS];
                        let mut dst_simd = vec![0u8; STRIDE * ROWS];
                        scalar_luma(
                            &src,
                            &mut PlaneCursorMut::new(&mut dst_scalar, dst_c, STRIDE),
                            qx,
                            qy,
                            w,
                            h,
                        );
                        mc_luma(
                            &src,
                            &mut PlaneCursorMut::new(&mut dst_simd, dst_c, STRIDE),
                            qx,
                            qy,
                            w,
                            h,
                        );
                        assert_eq!(
                            dst_scalar, dst_simd,
                            "mc_luma mismatch at {w}x{h} with qpos=({qx}, {qy})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_mc_chroma_uv_and_avg_parity() {
        let u_base = filled_plane();
        let mut v_base = u_base.clone();
        for b in v_base.iter_mut() {
            *b = b.wrapping_mul(3).wrapping_add(17);
        }
        let su = PlaneCursor::new(&u_base, 10 * STRIDE + 10, STRIDE);
        let sv = PlaneCursor::new(&v_base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;

        macro_rules! check_shape {
            ($W:literal, $H:literal) => {
                for dy in 0..8i16 {
                    for dx in 0..8i16 {
                        // Unfused mc_chroma_uv
                        let mut du_c = vec![0u8; STRIDE * ROWS];
                        let mut dv_c = vec![0u8; STRIDE * ROWS];
                        let mut du_s = vec![0u8; STRIDE * ROWS];
                        let mut dv_s = vec![0u8; STRIDE * ROWS];
                        if (dx | dy) & 7 == 0 {
                            mc_copy(
                                &su,
                                &mut PlaneCursorMut::new(&mut du_c, dst_c, STRIDE),
                                $W,
                                $H,
                            );
                            mc_copy(
                                &sv,
                                &mut PlaneCursorMut::new(&mut dv_c, dst_c, STRIDE),
                                $W,
                                $H,
                            );
                        } else {
                            mc_chroma_with_frag_mv(
                                &su,
                                &mut PlaneCursorMut::new(&mut du_c, dst_c, STRIDE),
                                dx,
                                dy,
                                $W,
                                $H,
                            );
                            mc_chroma_with_frag_mv(
                                &sv,
                                &mut PlaneCursorMut::new(&mut dv_c, dst_c, STRIDE),
                                dx,
                                dy,
                                $W,
                                $H,
                            );
                        }
                        mc_chroma_uv::<$W, $H, _>(
                            &su,
                            &mut PlaneCursorMut::new(&mut du_s, dst_c, STRIDE),
                            &sv,
                            &mut PlaneCursorMut::new(&mut dv_s, dst_c, STRIDE),
                            dx,
                            dy,
                        );
                        assert_eq!(
                            du_c, du_s,
                            "mc_chroma_uv U mismatch at {}x{} mv=({dx},{dy})",
                            $W, $H
                        );
                        assert_eq!(
                            dv_c, dv_s,
                            "mc_chroma_uv V mismatch at {}x{} mv=({dx},{dy})",
                            $W, $H
                        );

                        // Fused mc_chroma_uv_avg (non-zero initial dst)
                        let mut du_c = v_base.clone();
                        let mut dv_c = u_base.clone();
                        let mut du_s = du_c.clone();
                        let mut dv_s = dv_c.clone();
                        scalar_mc_chroma_avg(
                            &su,
                            &mut PlaneCursorMut::new(&mut du_c, dst_c, STRIDE),
                            dx,
                            dy,
                            $W,
                            $H,
                        );
                        scalar_mc_chroma_avg(
                            &sv,
                            &mut PlaneCursorMut::new(&mut dv_c, dst_c, STRIDE),
                            dx,
                            dy,
                            $W,
                            $H,
                        );
                        mc_chroma_uv_avg::<$W, $H, _>(
                            &su,
                            &mut PlaneCursorMut::new(&mut du_s, dst_c, STRIDE),
                            &sv,
                            &mut PlaneCursorMut::new(&mut dv_s, dst_c, STRIDE),
                            dx,
                            dy,
                        );
                        assert_eq!(
                            du_c, du_s,
                            "mc_chroma_uv_avg U mismatch at {}x{} mv=({dx},{dy})",
                            $W, $H
                        );
                        assert_eq!(
                            dv_c, dv_s,
                            "mc_chroma_uv_avg V mismatch at {}x{} mv=({dx},{dy})",
                            $W, $H
                        );
                    }
                }
            };
        }

        check_shape!(8, 8);
        check_shape!(8, 4);
        check_shape!(4, 8);
        check_shape!(4, 4);
        check_shape!(4, 2);
        check_shape!(2, 4);
        check_shape!(2, 2);
    }

    #[test]
    fn test_pixel_avg_in_place_parity() {
        let src_buf = filled_plane();
        let mut dst_init = src_buf.clone();
        for b in dst_init.iter_mut() {
            *b = b.wrapping_add(73);
        }
        let src = PlaneCursor::new(&src_buf, 10 * STRIDE + 8, STRIDE);
        let dst_c = 12 * STRIDE + 8;

        macro_rules! check_avg {
            ($W:literal, $H:literal) => {
                let mut a = dst_init.clone();
                let mut b = dst_init.clone();
                scalar_pixel_avg_in_place::<$W, $H, _>(
                    &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                    &src,
                );
                pixel_avg_in_place::<$W, $H>(&mut PlaneCursorMut::new(&mut b, dst_c, STRIDE), &src);
                assert_eq!(a, b, "pixel_avg_in_place mismatch at {}x{}", $W, $H);
            };
        }
        check_avg!(16, 16);
        check_avg!(16, 8);
        check_avg!(8, 16);
        check_avg!(8, 8);
        check_avg!(8, 4);
        check_avg!(4, 8);
        check_avg!(4, 4);
        check_avg!(4, 2);
        check_avg!(2, 4);
        check_avg!(2, 2);
    }

    #[test]
    fn test_weight_in_place_parity() {
        let base = filled_plane();
        let dst_c = 12 * STRIDE + 8;
        let cases = [
            (0, 1, 0),
            (0, 1, 10),
            (0, -1, 128),
            (0, 127, -100),
            (0, -128, 300),
            (5, 32, 0),
            (5, 48, -12),
            (5, -64, 128),
            (7, 127, 127),
            (7, 128, -50),
            (7, -128, 127),
            (3, 12, 32767),
            (3, 12, -32768),
        ];

        macro_rules! check_w {
            ($W:literal, $H:literal) => {
                for &(ld, w, off) in &cases {
                    let mut a = base.clone();
                    let mut b = base.clone();
                    scalar_weight_in_place::<$W, $H>(
                        &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                        ld,
                        w,
                        off,
                    );
                    weight_in_place::<$W, $H>(
                        &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                        ld,
                        w,
                        off,
                    );
                    assert_eq!(
                        a, b,
                        "weight_in_place mismatch {}x{} ld={ld} w={w} off={off}",
                        $W, $H
                    );
                }
            };
        }
        check_w!(16, 16);
        check_w!(16, 8);
        check_w!(8, 16);
        check_w!(8, 8);
        check_w!(8, 4);
        check_w!(4, 8);
        check_w!(4, 4);
        check_w!(4, 2);
        check_w!(4, 3); // odd H exercises non-paired W == 4 loop
        check_w!(2, 4);
        check_w!(2, 2);

        // Narrow stride (< W) falls back to weight_in_place_scalar cleanly.
        let mut a = vec![173u8; 4 * 8];
        let mut b = a.clone();
        scalar_weight_in_place::<8, 4>(&mut PlaneCursorMut::new(&mut a, 0, 4), 5, 45, 7);
        weight_in_place::<8, 4>(&mut PlaneCursorMut::new(&mut b, 0, 4), 5, 45, 7);
        assert_eq!(a, b);
    }

    #[test]
    fn test_bi_weight_in_place_parity() {
        let src_buf = filled_plane();
        let mut dst_init = src_buf.clone();
        for b in dst_init.iter_mut() {
            *b = b.wrapping_mul(5).wrapping_add(31);
        }
        let src = PlaneCursor::new(&src_buf, 10 * STRIDE + 8, STRIDE);
        let dst_c = 12 * STRIDE + 8;
        let cases = [
            // Equal weight fast path
            (5, 32, 32, 0),
            // Implicit B-pyramid weights (including w == 128 directly in i16)
            (5, 43, 21, 0),
            (5, 16, 48, 0),
            (5, 128, -64, 0),
            (5, -64, 128, 0),
            (5, 96, -32, 0),
            (5, 64, 0, 0),
            // Explicit weights & offsets across log2_denom 0..=7
            (0, 1, 1, 0),
            (0, 3, -1, 15),
            (3, 12, 4, -20),
            (6, 80, 48, 12),
            (7, 127, 1, -100),
            (7, 128, 0, 10),
            (7, 128, 128, 0),     // equal weights == (1 << log2_denom) fast path
            (7, 128, 128, 5),     // exceeds i16 sum -> scalar fallback
            (7, 127, 127, 0),     // exceeds i16 sum -> scalar fallback
            (7, -128, -128, 255), // exceeds i16 min -> scalar fallback
            (4, 30, -14, 32767),
            (4, 30, -14, -32768),
        ];

        macro_rules! check_biw {
            ($W:literal, $H:literal) => {
                for &(ld, w0, w1, off) in &cases {
                    let mut a = dst_init.clone();
                    let mut b = dst_init.clone();
                    scalar_bi_weight_in_place::<$W, $H>(
                        &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                        &src,
                        ld,
                        w0,
                        w1,
                        off,
                    );
                    bi_weight_in_place::<$W, $H>(
                        &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                        &src,
                        ld,
                        w0,
                        w1,
                        off,
                    );
                    assert_eq!(
                        a, b,
                        "bi_weight_in_place mismatch {}x{} ld={ld} w0={w0} w1={w1} off={off}",
                        $W, $H
                    );
                }
            };
        }
        check_biw!(16, 16);
        check_biw!(16, 8);
        check_biw!(8, 16);
        check_biw!(8, 8);
        check_biw!(8, 4);
        check_biw!(4, 8);
        check_biw!(4, 4);
        check_biw!(4, 2);
        check_biw!(4, 3); // odd H exercises non-paired W == 4 loop
        check_biw!(2, 4);
        check_biw!(2, 2);

        // Narrow stride (< W) falls back to bi_weight_in_place_scalar cleanly.
        let s_narrow = vec![91u8; 4 * 8];
        let mut a = vec![173u8; 4 * 8];
        let mut b = a.clone();
        let sc = PlaneCursor::new(&s_narrow, 0, 4);
        scalar_bi_weight_in_place::<8, 4>(
            &mut PlaneCursorMut::new(&mut a, 0, 4),
            &sc,
            5,
            43,
            21,
            3,
        );
        bi_weight_in_place::<8, 4>(&mut PlaneCursorMut::new(&mut b, 0, 4), &sc, 5, 43, 21, 3);
        assert_eq!(a, b);
    }

    #[test]
    fn test_mc_luma_const_parity() {
        let base = filled_plane();
        let src = PlaneCursor::new(&base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;

        macro_rules! check_const {
            ($W:literal, $H:literal) => {
                for qy in 0..4i16 {
                    for qx in 0..4i16 {
                        let mut a = vec![0u8; STRIDE * ROWS];
                        let mut b = vec![0u8; STRIDE * ROWS];
                        scalar_luma(
                            &src,
                            &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                            qx,
                            qy,
                            $W,
                            $H,
                        );
                        mc_luma_const::<$W, $H, _>(
                            &src,
                            &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                            qx,
                            qy,
                        );
                        assert_eq!(a, b, "mc_luma_const mismatch {}x{} ({qx},{qy})", $W, $H);
                    }
                }
            };
        }
        check_const!(16, 16);
        check_const!(16, 8);
        check_const!(8, 16);
        check_const!(8, 8);
        check_const!(8, 4);
        check_const!(4, 8);
        check_const!(4, 4);
    }

    #[test]
    fn test_narrow_fallbacks_parity() {
        let base = filled_plane();
        let src = PlaneCursor::new(&base, 10 * STRIDE + 10, STRIDE);
        let dst_c = 20 * STRIDE + 10;

        for &(w, h) in &[(16, 16), (8, 8), (4, 4)] {
            for &(qx, qy, avg) in &[(2i16, 0i16, 0usize), (1, 0, 2), (3, 0, 3)] {
                let (mut a, mut b) = (vec![0u8; STRIDE * ROWS], vec![0u8; STRIDE * ROWS]);
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                    qx,
                    qy,
                    w,
                    h,
                );
                hor_narrow(
                    &src,
                    &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                    w,
                    h,
                    avg,
                );
                assert_eq!(a, b, "hor_narrow mismatch {w}x{h} avg={avg}");
            }
            for &(qx, qy, avg) in &[(0i16, 2i16, 0usize), (0, 1, 2), (0, 3, 3)] {
                let (mut a, mut b) = (vec![0u8; STRIDE * ROWS], vec![0u8; STRIDE * ROWS]);
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                    qx,
                    qy,
                    w,
                    h,
                );
                ver_narrow(
                    &src,
                    &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                    w,
                    h,
                    avg,
                );
                assert_eq!(a, b, "ver_narrow mismatch {w}x{h} avg={avg}");
            }
            for &(qx, qy, mode) in &[
                (2i16, 2i16, 0usize),
                (1, 2, 1),
                (2, 1, 2),
                (3, 2, 3),
                (2, 3, 4),
            ] {
                let (mut a, mut b) = (vec![0u8; STRIDE * ROWS], vec![0u8; STRIDE * ROWS]);
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                    qx,
                    qy,
                    w,
                    h,
                );
                cen_narrow(
                    &src,
                    &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                    w,
                    h,
                    mode,
                );
                assert_eq!(a, b, "cen_narrow mismatch {w}x{h} mode={mode}");
            }
            for &(qx, qy, vx, hy) in &[
                (1i16, 1i16, 0isize, 0isize),
                (3, 1, 1, 0),
                (1, 3, 0, 1),
                (3, 3, 1, 1),
            ] {
                let (mut a, mut b) = (vec![0u8; STRIDE * ROWS], vec![0u8; STRIDE * ROWS]);
                scalar_luma(
                    &src,
                    &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                    qx,
                    qy,
                    w,
                    h,
                );
                diag_narrow(
                    &src,
                    &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                    w,
                    h,
                    vx,
                    hy,
                );
                assert_eq!(a, b, "diag_narrow mismatch {w}x{h} ({vx},{hy})");
            }
        }
        for &(w, h) in &[(8, 8), (4, 4), (2, 4), (2, 2)] {
            for (dy, dx) in [(3usize, 5usize), (7, 1)] {
                let weights = &g_kuiABCD[dy][dx];
                let mut a = base.clone();
                let mut b = base.clone();
                scalar_mc_chroma_avg(
                    &src,
                    &mut PlaneCursorMut::new(&mut a, dst_c, STRIDE),
                    dx as i16,
                    dy as i16,
                    w,
                    h,
                );
                chroma_narrow(
                    &src,
                    &mut PlaneCursorMut::new(&mut b, dst_c, STRIDE),
                    weights,
                    w,
                    h,
                    true,
                );
                assert_eq!(a, b, "chroma_narrow avg mismatch {w}x{h} ({dx},{dy})");
            }
        }

        // Also drive narrow-stride fallbacks (`src_stride < W / SW`) through public entry points.
        let narrow_src = PlaneCursor::new(&base, 20, 3);
        for qy in 0..4i16 {
            for qx in 0..4i16 {
                let mut a = vec![0u8; 64];
                let mut b = vec![0u8; 64];
                scalar_luma(
                    &narrow_src,
                    &mut PlaneCursorMut::new(&mut a, 0, 8),
                    qx,
                    qy,
                    4,
                    4,
                );
                mc_luma(
                    &narrow_src,
                    &mut PlaneCursorMut::new(&mut b, 0, 8),
                    qx,
                    qy,
                    4,
                    4,
                );
                assert_eq!(a, b, "narrow-stride mc_luma mismatch 4x4 ({qx},{qy})");
            }
        }
        let narrow_u = PlaneCursor::new(&base, 20, 4);
        let narrow_v = PlaneCursor::new(&base, 40, 4);
        let (mut au, mut av) = (vec![123u8; 64], vec![77u8; 64]);
        let (mut bu, mut bv) = (au.clone(), av.clone());
        scalar_mc_chroma_avg(
            &narrow_u,
            &mut PlaneCursorMut::new(&mut au, 0, 8),
            3,
            5,
            4,
            4,
        );
        scalar_mc_chroma_avg(
            &narrow_v,
            &mut PlaneCursorMut::new(&mut av, 0, 8),
            3,
            5,
            4,
            4,
        );
        mc_chroma_uv_avg::<4, 4, _>(
            &narrow_u,
            &mut PlaneCursorMut::new(&mut bu, 0, 8),
            &narrow_v,
            &mut PlaneCursorMut::new(&mut bv, 0, 8),
            3,
            5,
        );
        assert_eq!(au, bu, "narrow-stride mc_chroma_uv_avg U mismatch");
        assert_eq!(av, bv, "narrow-stride mc_chroma_uv_avg V mismatch");
    }
}
