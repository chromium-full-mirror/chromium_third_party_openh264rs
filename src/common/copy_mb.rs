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

//! # Fixed-shape macroblock copies (`copy_mb.h` / `copy_mb.cpp`)
//!
//! Each copy cuts one bounds-checked span per operand and walks rows via
//! [`BlockRows::split_rows`] / [`PlaneSpanMut::split_rows_mut`](crate::safe::plane::PlaneSpanMut::split_rows_mut),
//! allowing LLVM to lower constant-width copies directly to unaligned vector loads and
//! stores (`movups`/`movq` on x86_64, NEON `ldr`/`str` on AArch64) with zero `unsafe`.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

use crate::safe::plane::{BlockRows, PlaneCursorMut, RefSamples, RowSampleView};

#[cold]
#[inline(never)]
fn copy_block_narrow<const W: usize, const H: usize, S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    let s = src.span::<W, H>(0, 0);
    let mut d = dst.span_mut::<W, H>(0, 0);
    for y in 0..H {
        *d.row_mut::<W>(y, 0) = s.row::<W>(y, 0);
    }
}

/// Copies a `W`x`H` block from `src` to `dst` through one bounds-checked span per operand.
#[inline(always)]
pub(crate) fn copy_block<const W: usize, const H: usize, S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
) {
    {
        let s = src.span::<W, H>(0, 0);
        let mut d = dst.span_mut::<W, H>(0, 0);
        if let (Some((mut sh, st)), Some((mut dh, dt))) =
            (s.split_views::<W, H>(), d.split_rows_mut::<W, H>())
        {
            for _ in 0..(H - 1) {
                *dh.next().expect("copy_block dst row") =
                    sh.next().expect("copy_block src row").sub::<W>(0);
            }
            *dt = st.sub::<W>(0);
            return;
        }
    }
    copy_block_narrow::<W, H, _>(src, dst);
}

#[cold]
#[inline(never)]
fn copy_slice_narrow<const W: usize, const H: usize>(src: &[u8], dst: &mut PlaneCursorMut<'_>) {
    let mut d = dst.span_mut::<W, H>(0, 0);
    let (rows, _) = src[..W * H].as_chunks::<W>();
    for (y, r) in rows.iter().enumerate() {
        *d.row_mut::<W>(y, 0) = *r;
    }
}

/// Copies a packed `W * H` slice (stride `W`) from `src` into `dst`.
#[inline(always)]
pub(crate) fn copy_slice<const W: usize, const H: usize>(src: &[u8], dst: &mut PlaneCursorMut<'_>) {
    let (rows, _) = src[..W * H].as_chunks::<W>();
    let Some((last_row, head_rows)) = rows.split_last() else {
        return;
    };
    {
        let mut d = dst.span_mut::<W, H>(0, 0);
        if let Some((mut dh, dt)) = d.split_rows_mut::<W, H>() {
            for sr in head_rows {
                *dh.next().expect("copy_slice dst row") = *sr;
            }
            *dt = *last_row;
            return;
        }
    }
    copy_slice_narrow::<W, H>(src, dst);
}

/// C++: `WelsCopy8x8_c`.
#[inline(always)]
pub fn copy_8x8<S: RefSamples + Copy>(src: &S, dst: &mut PlaneCursorMut<'_>) {
    copy_block::<8, 8, _>(src, dst);
}

/// C++: `WelsCopy16x8_c`.
#[inline(always)]
pub fn copy_16x8<S: RefSamples + Copy>(src: &S, dst: &mut PlaneCursorMut<'_>) {
    copy_block::<16, 8, _>(src, dst);
}

/// C++: `WelsCopy8x16_c`.
#[inline(always)]
pub fn copy_8x16<S: RefSamples + Copy>(src: &S, dst: &mut PlaneCursorMut<'_>) {
    copy_block::<8, 16, _>(src, dst);
}

/// C++: `WelsCopy16x16_c`.
#[inline(always)]
pub fn copy_16x16<S: RefSamples + Copy>(src: &S, dst: &mut PlaneCursorMut<'_>) {
    copy_block::<16, 16, _>(src, dst);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::plane::PlaneCursor;

    fn plane(stride: usize, rows: usize, seed: u8) -> Vec<u8> {
        (0..stride * rows)
            .map(|i| (i as u8).wrapping_mul(37).wrapping_add(seed))
            .collect()
    }

    fn copy_ref(w: usize, h: usize, src: &PlaneCursor<'_>, dst: &mut PlaneCursorMut<'_>) {
        for y in 0..h as isize {
            for x in 0..w as isize {
                dst.row_mut(y, x, 1)[0] = src.at(x, y);
            }
        }
    }

    fn check(w: usize, h: usize, stride: usize, f: fn(&PlaneCursor<'_>, &mut PlaneCursorMut<'_>)) {
        let (ax, ay) = (3isize, 2isize);
        let rows = h + ay as usize + 2;
        let mut want = plane(stride, rows, 91);
        let mut got = want.clone();

        let s = plane(stride, rows, 0);
        let sc = PlaneCursor::new(&s[..], 0, stride).advance(ax, ay);
        copy_ref(
            w,
            h,
            &sc,
            &mut PlaneCursorMut::new(&mut want[..], 0, stride).advance(ax, ay),
        );
        f(
            &sc,
            &mut PlaneCursorMut::new(&mut got[..], 0, stride).advance(ax, ay),
        );

        assert_eq!(got, want, "{w}x{h} over stride {stride}");
    }

    #[test]
    fn copy_matches_reference_across_strides() {
        for &stride in &[16usize, 24, 33, 64] {
            check(16, 16, stride.max(20), |s, d| copy_16x16(s, d));
            check(8, 8, stride.max(12), |s, d| copy_8x8(s, d));
        }
    }

    #[test]
    fn copy_is_exact_when_rows_are_contiguous() {
        check(16, 16, 16, |s, d| copy_16x16(s, d));
        check(8, 8, 8, |s, d| copy_8x8(s, d));
    }

    #[test]
    fn copy_walks_each_operand_on_its_own_stride() {
        for &(dw, sw) in &[
            (64usize, 16usize),
            (16, 64),
            (33, 16),
            (16, 16),
            (4, 16),
            (16, 4),
            (4, 4),
        ] {
            for (w, h, f) in [
                (
                    16usize,
                    16usize,
                    (|s, d| copy_16x16(s, d)) as fn(&PlaneCursor<'_>, &mut PlaneCursorMut<'_>),
                ),
                (8, 8, |s, d| copy_8x8(s, d)),
            ] {
                let len_d = (h - 1) * dw + w + 2;
                let len_s = (h - 1) * sw + w + 2;
                let mut want: Vec<u8> = (0..len_d).map(|i| (i as u8).wrapping_add(91)).collect();
                let mut got = want.clone();
                let s: Vec<u8> = (0..len_s).map(|i| (i as u8).wrapping_mul(37)).collect();
                let sc = PlaneCursor::new(&s[..], 0, sw);
                copy_ref(w, h, &sc, &mut PlaneCursorMut::new(&mut want[..], 0, dw));
                f(&sc, &mut PlaneCursorMut::new(&mut got[..], 0, dw));
                assert_eq!(got, want, "{w}x{h}, dst stride {dw}, src stride {sw}");
            }
        }
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn copy_rejects_a_block_whose_last_row_overruns() {
        let src = vec![0u8; 16 * 16];
        let mut dst = vec![0u8; 250];
        let s = PlaneCursor::new(&src[..], 0, 16);
        let mut d = PlaneCursorMut::new(&mut dst[..], 0, 16);
        copy_16x16(&s, &mut d);
    }

    #[test]
    #[should_panic(expected = "out of range")]
    fn copy_panics_rather_than_running_off_the_plane() {
        let mut buf = vec![0u8; 16 * 16];
        let src = vec![0u8; 16 * 16];
        let s = PlaneCursor::new(&src, 0, 16);
        let mut d = PlaneCursorMut::new(&mut buf, 0, 16).advance(0, 8);
        copy_16x16(&s, &mut d);
    }

    #[test]
    fn copy_accepts_tight_span_allocation() {
        let stride = 64usize;
        let len16 = 15 * stride + 16;
        let src16: Vec<u8> = (0..len16).map(|i| (i as u8).wrapping_mul(13)).collect();
        let mut dst16 = vec![0u8; len16];
        copy_16x16(
            &PlaneCursor::new(&src16, 0, stride),
            &mut PlaneCursorMut::new(&mut dst16, 0, stride),
        );
        for y in 0..16 {
            assert_eq!(
                &dst16[y * stride..y * stride + 16],
                &src16[y * stride..y * stride + 16]
            );
        }

        let len8 = 7 * stride + 8;
        let src8: Vec<u8> = (0..len8).map(|i| (i as u8).wrapping_mul(19)).collect();
        let mut dst8 = vec![0u8; len8];
        copy_8x8(
            &PlaneCursor::new(&src8, 0, stride),
            &mut PlaneCursorMut::new(&mut dst8, 0, stride),
        );
        for y in 0..8 {
            assert_eq!(
                &dst8[y * stride..y * stride + 8],
                &src8[y * stride..y * stride + 8]
            );
        }
    }

    #[test]
    fn copy_slice_handles_wide_and_narrow_strides() {
        let src16: Vec<u8> = (0..256).map(|i| (i as u8).wrapping_mul(29)).collect();
        for &stride in &[4usize, 16, 24, 64] {
            let len = 15 * stride + 16 + 4;
            let mut want = vec![0xAAu8; len];
            let mut got = want.clone();
            copy_ref(
                16,
                16,
                &PlaneCursor::new(&src16, 0, 16),
                &mut PlaneCursorMut::new(&mut want, 0, stride),
            );
            copy_slice::<16, 16>(&src16, &mut PlaneCursorMut::new(&mut got, 0, stride));
            assert_eq!(got, want, "copy_slice 16x16 stride {stride}");
        }
        let src8: Vec<u8> = (0..64).map(|i| (i as u8).wrapping_mul(41)).collect();
        for &stride in &[4usize, 8, 13, 32] {
            let len = 7 * stride + 8 + 4;
            let mut want = vec![0x55u8; len];
            let mut got = want.clone();
            copy_ref(
                8,
                8,
                &PlaneCursor::new(&src8, 0, 8),
                &mut PlaneCursorMut::new(&mut want, 0, stride),
            );
            copy_slice::<8, 8>(&src8, &mut PlaneCursorMut::new(&mut got, 0, stride));
            assert_eq!(got, want, "copy_slice 8x8 stride {stride}");
        }
    }
}
