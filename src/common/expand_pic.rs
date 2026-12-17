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

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

//! Picture-border expansion, shared by encoder and decoder.
//!
//! `codec/common/inc/expand_pic.h`, `codec/common/src/expand_pic.cpp`.

use crate::safe::plane::PlaneBandMut;

// ============================================================================
// Safe kernel
// ============================================================================

/// C++: `ExpandPictureLuma_c` / `ExpandPictureChroma_c`,
/// `codec/common/src/expand_pic.cpp`.
///
/// Replicates the picture's border into the `pad`-pixel margin on all four
/// sides: the first/last rows are copied up/down `pad` times, each row's
/// first/last samples are smeared left/right, and the four corners take the
/// corner samples.
///
/// `buf` is the plane's full allocation — `(pic_h + 2*pad)` rows of `stride`
/// bytes or more — with the picture's `(0, 0)` at byte `pad * stride + pad`.
///
/// # Panics
/// If the geometry does not hold: `stride < pic_w + 2*pad`, a buffer shorter
/// than `(pic_h + 2*pad) * stride`, or `pic_w`/`pic_h` of zero.
pub fn expand_picture(buf: &mut [u8], stride: usize, pic_w: usize, pic_h: usize, pad: usize) {
    // The only two pads in use, specialised — see `expand_with`.
    match pad {
        PAD_LUMA => expand_with::<PAD_LUMA>(buf, stride, pic_w, pic_h),
        PAD_CHROMA => expand_with::<PAD_CHROMA>(buf, stride, pic_w, pic_h),
        _ => expand_any(buf, stride, pic_w, pic_h, pad),
    }
}

/// `PADDING_LENGTH`, and its chroma half — the only two pads
/// `ExpandPicture`'s call sites pass.
const PAD_LUMA: usize = 32;
const PAD_CHROMA: usize = 16;

/// [`expand_picture`] with the pad known at compile time. With `pad` a runtime
/// parameter each margin fill leaves a `memset` call, two of them inside the
/// per-row loop; a constant width lowers each to a couple of stores.
#[inline]
fn expand_with<const PAD: usize>(buf: &mut [u8], stride: usize, pic_w: usize, pic_h: usize) {
    expand_any(buf, stride, pic_w, pic_h, PAD);
}

/// The pad-as-a-parameter body. See [`expand_picture`] for the contract.
#[inline(always)]
fn expand_any(buf: &mut [u8], stride: usize, pic_w: usize, pic_h: usize, pad: usize) {
    assert!(pic_w > 0 && pic_h > 0, "cannot expand an empty picture");
    assert!(
        stride >= pic_w + 2 * pad,
        "stride {stride} cannot hold a padded row of {pic_w} + 2*{pad}"
    );
    assert!(
        buf.len() >= (pic_h + 2 * pad) * stride,
        "allocation of {} bytes cannot hold {} padded rows of {stride}",
        buf.len(),
        pic_h + 2 * pad
    );

    let origin = pad * stride + pad;
    let last = origin + (pic_h - 1) * stride;
    let tl = buf[origin];
    let tr = buf[origin + pic_w - 1];
    let bl = buf[last];
    let br = buf[last + pic_w - 1];

    // Pad the rows above and below, and their corners.
    for i in 0..pad {
        let strides = (1 + i) * stride;
        let top = origin - strides;
        let bottom = last + strides;

        buf.copy_within(origin..origin + pic_w, top);
        buf.copy_within(last..last + pic_w, bottom);

        buf[top - pad..top].fill(tl);
        buf[top + pic_w..top + pic_w + pad].fill(tr);
        buf[bottom - pad..bottom].fill(bl);
        buf[bottom + pic_w..bottom + pic_w + pad].fill(br);
    }

    // Pad left and right of every picture row.
    for r in 0..pic_h {
        let row = origin + r * stride;
        let left = buf[row];
        let right = buf[row + pic_w - 1];
        buf[row - pad..row].fill(left);
        buf[row + pic_w..row + pic_w + pad].fill(right);
    }
}

/// Incrementally pads the border for macroblock row `mb_y` (`0..mb_h`) in a
/// [`PlaneBandMut`], producing output byte-for-byte identical to [`expand_picture`]
/// after all `mb_y in 0..mb_h` complete.
///
/// - `mb_y == 0`: smears left/right for row 0's pixel rows and replicates row `0`
///   (including top-left / top-right corners) upward into `[-pad .. 0)`. Requires
///   `plane` to cover `[-pad .. min(row_px, pic_h))`.
/// - `0 < mb_y < mb_h - 1`: smears left/right for `[mb_y * row_px .. (mb_y + 1) * row_px)`.
///   Requires `plane` to cover `[mb_y * row_px .. min((mb_y + 1) * row_px, pic_h))`.
/// - `mb_y == mb_h - 1`: smears left/right for `[mb_y * row_px .. pic_h)` and
///   replicates row `pic_h - 1` (including bottom-left / bottom-right corners)
///   downward into `[pic_h .. pic_h + pad)`.
///
/// When `mb_h == 1` (`mb_y == 0 == mb_h - 1`), both top and bottom border padding
/// execute in order after smearing `[0 .. pic_h)`.
pub fn expand_mb_row(
    plane: &mut PlaneBandMut<'_>,
    mb_y: usize,
    mb_h: usize,
    pic_w: usize,
    pic_h: usize,
    pad: usize,
    row_px: usize,
) {
    match pad {
        PAD_LUMA => expand_mb_row_with::<PAD_LUMA>(plane, mb_y, mb_h, pic_w, pic_h, row_px),
        PAD_CHROMA => expand_mb_row_with::<PAD_CHROMA>(plane, mb_y, mb_h, pic_w, pic_h, row_px),
        _ => expand_mb_row_any(plane, mb_y, mb_h, pic_w, pic_h, pad, row_px),
    }
}

#[inline]
fn expand_mb_row_with<const PAD: usize>(
    plane: &mut PlaneBandMut<'_>,
    mb_y: usize,
    mb_h: usize,
    pic_w: usize,
    pic_h: usize,
    row_px: usize,
) {
    expand_mb_row_any(plane, mb_y, mb_h, pic_w, pic_h, PAD, row_px);
}

#[inline(always)]
fn expand_mb_row_any(
    plane: &mut PlaneBandMut<'_>,
    mb_y: usize,
    mb_h: usize,
    pic_w: usize,
    pic_h: usize,
    pad: usize,
    row_px: usize,
) {
    assert!(
        pic_w > 0 && pic_h > 0 && mb_h > 0 && row_px > 0 && mb_y < mb_h,
        "invalid incremental expand geometry: pic=({pic_w}x{pic_h}) mb_y={mb_y}/{mb_h} row_px={row_px}"
    );
    let stride = plane.stride();
    let biased_origin = plane.biased_origin();
    let buf = plane.buf_mut();
    assert!(
        stride >= pic_w + 2 * pad,
        "stride {stride} cannot hold a padded row of {pic_w} + 2*{pad}"
    );

    let y_start = mb_y * row_px;
    let y_end = ((mb_y + 1) * row_px).min(pic_h);
    assert!(
        y_start < y_end,
        "mb_y={mb_y} with row_px={row_px} exceeds pic_h={pic_h}"
    );

    for y in y_start..y_end {
        let row = usize::try_from(biased_origin + (y as isize) * (stride as isize))
            .expect("band row offset must be non-negative");
        assert!(
            row >= pad && row + pic_w + pad <= buf.len(),
            "band does not cover row {y} (row={row}, len={})",
            buf.len()
        );
        let left = buf[row];
        let right = buf[row + pic_w - 1];
        buf[row - pad..row].fill(left);
        buf[row + pic_w..row + pic_w + pad].fill(right);
    }

    if mb_y == 0 {
        let row0 = usize::try_from(biased_origin).expect("band origin must be non-negative");
        assert!(
            row0 >= pad * stride + pad && row0 + pic_w + pad <= buf.len(),
            "band for mb_y == 0 must include top padding"
        );
        for i in 1..=pad {
            let top = row0 - i * stride;
            buf.copy_within(row0 - pad..row0 + pic_w + pad, top - pad);
        }
    }

    if mb_y == mb_h - 1 {
        let last_y = pic_h - 1;
        assert!(
            last_y >= y_start && last_y < y_end,
            "final mb row {mb_y} must cover last picture row {last_y}"
        );
        let last_row = usize::try_from(biased_origin + (last_y as isize) * (stride as isize))
            .expect("last row offset must be non-negative");
        assert!(
            last_row >= pad && last_row + pad * stride + pic_w + pad <= buf.len(),
            "band for mb_y == mb_h - 1 must include bottom padding"
        );
        for i in 1..=pad {
            let bot = last_row + i * stride;
            buf.copy_within(last_row - pad..last_row + pic_w + pad, bot - pad);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::plane::PaddedPlane;

    fn make_seeded_plane(pic_w: usize, pic_h: usize, pad: usize, stride: usize) -> PaddedPlane {
        let mut plane = PaddedPlane::new(pic_w, pic_h, pad, stride);
        let mut rng: u64 = 0x9e37_79b9_7f4a_7c15 ^ ((pic_w as u64) << 16) ^ (pic_h as u64);
        for b in plane.as_mut_slice() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            *b = (rng >> 8) as u8;
        }
        plane
    }

    fn verify_incremental_equivalence(
        pic_w: usize,
        pic_h: usize,
        pad: usize,
        row_px: usize,
        stride: usize,
    ) {
        let mb_h = pic_h.div_ceil(row_px);
        let base = make_seeded_plane(pic_w, pic_h, pad, stride);

        let mut expected = base.clone();
        expand_picture(expected.as_mut_slice(), stride, pic_w, pic_h, pad);

        // 1. Whole-plane band across all MB rows.
        let mut whole_band_pic = base.clone();
        {
            let mut band = PlaneBandMut::from_raw_parts(
                whole_band_pic.as_mut_slice(),
                stride,
                (pad * stride + pad) as isize,
            );
            for mb_y in 0..mb_h {
                expand_mb_row(&mut band, mb_y, mb_h, pic_w, pic_h, pad, row_px);
            }
        }
        assert_eq!(
            whole_band_pic.as_slice(),
            expected.as_slice(),
            "whole-plane band mismatch for {pic_w}x{pic_h} pad={pad} row_px={row_px} stride={stride}"
        );

        // 2. Strict PicWriter tail-isolation simulation: for mb_y > 0, only expose
        // `[split_byte(mb_y)..]` where row `0..mb_y` is read-only / already published.
        let mut tail_pic = base;
        for mb_y in 0..mb_h {
            let start_byte = if mb_y == 0 {
                0
            } else {
                (pad + mb_y * row_px) * stride
            };
            let biased_origin = if mb_y == 0 {
                (pad * stride + pad) as isize
            } else {
                pad as isize - (mb_y * row_px * stride) as isize
            };
            let buf = tail_pic.as_mut_slice();
            let mut band =
                PlaneBandMut::from_raw_parts(&mut buf[start_byte..], stride, biased_origin);
            expand_mb_row(&mut band, mb_y, mb_h, pic_w, pic_h, pad, row_px);
        }
        assert_eq!(
            tail_pic.as_slice(),
            expected.as_slice(),
            "tail-isolated expand_mb_row mismatch for {pic_w}x{pic_h} pad={pad} row_px={row_px} stride={stride}"
        );
    }

    #[test]
    fn expand_mb_row_matches_expand_picture_across_geometries() {
        let align32 = |n: usize| (n + 31) & !31;
        // Luma configurations (pad = 32, row_px = 16)
        for (w, h) in [
            (16, 16),
            (32, 32),
            (48, 48),
            (16, 48),
            (48, 16),
            (176, 144),
            (320, 240),
            (640, 320),
            (1920, 1088),
            (1920, 1080),
        ] {
            let stride = align32(w + 2 * PAD_LUMA);
            verify_incremental_equivalence(w, h, PAD_LUMA, 16, stride);
            // Extra unaligned/wider stride slack
            verify_incremental_equivalence(w, h, PAD_LUMA, 16, stride + 32);
        }

        // Chroma configurations (pad = 16, row_px = 8)
        for (w, h) in [
            (8, 8),
            (16, 16),
            (24, 24),
            (88, 72),
            (160, 120),
            (320, 160),
            (960, 544),
            (960, 540),
        ] {
            let stride = align32(w + 2 * PAD_CHROMA);
            verify_incremental_equivalence(w, h, PAD_CHROMA, 8, stride);
            verify_incremental_equivalence(w, h, PAD_CHROMA, 8, stride + 16);
        }

        // Fallback unspecialized pad = 8, odd width & height
        verify_incremental_equivalence(37, 29, 8, 8, 64);
        verify_incremental_equivalence(16, 16, 8, 16, 40);
    }
}
