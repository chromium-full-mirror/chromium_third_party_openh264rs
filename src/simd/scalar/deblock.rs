// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]
//! Scalar forwards for the `deblock` kernels — see the module header.

use crate::common::deblocking_common::{
    deblock_chroma_eq4_scalar, deblock_chroma_eq42_scalar, deblock_chroma_lt4_scalar,
    deblock_chroma_lt42_scalar, deblock_luma_eq4_scalar, deblock_luma_lt4_scalar,
};
use crate::encoder::encoder_context::SMVUnitXY;
use crate::safe::plane::PlaneCursorMut;

#[inline(always)]
pub fn deblock_luma_lt4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_luma_lt4_scalar(pix, step_x, step_y, alpha, beta, tc)
}

#[inline(always)]
pub fn deblock_luma_eq4(
    pix: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_luma_eq4_scalar(pix, step_x, step_y, alpha, beta)
}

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
    deblock_chroma_lt4_scalar(cb, cr, step_x, step_y, alpha, beta, tc)
}

#[inline(always)]
pub fn deblock_chroma_eq4(
    cb: &mut PlaneCursorMut<'_>,
    cr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq4_scalar(cb, cr, step_x, step_y, alpha, beta)
}

#[inline(always)]
pub fn deblock_chroma_lt42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
    tc: &[i8; 4],
) {
    deblock_chroma_lt42_scalar(cbcr, step_x, step_y, alpha, beta, tc)
}

#[inline(always)]
pub fn deblock_chroma_eq42(
    cbcr: &mut PlaneCursorMut<'_>,
    step_x: isize,
    step_y: isize,
    alpha: i32,
    beta: i32,
) {
    deblock_chroma_eq42_scalar(cbcr, step_x, step_y, alpha, beta)
}

/// Boundary strengths of one macroblock — see
/// [`bs_calc_scalar`](crate::encoder::deblocking::bs_calc_scalar).
#[inline(always)]
pub fn bs_calc(
    cur_nzc: &[i8; 24],
    cur_mv: &[SMVUnitXY; 16],
    left: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    top: Option<(&[i8; 24], &[SMVUnitXY; 16])>,
    inside: u8,
    bs: &mut [[[u8; 4]; 4]; 2],
) {
    crate::encoder::deblocking::bs_calc_scalar(cur_nzc, cur_mv, left, top, inside, bs)
}

#[inline(always)]
fn mv_ge4_one(a: [i16; 2], b: [i16; 2]) -> u32 {
    let dx = (a[0] as i32 - b[0] as i32).wrapping_add(3) as u32;
    let dy = (a[1] as i32 - b[1] as i32).wrapping_add(3) as u32;
    ((dx > 6) | (dy > 6)) as u32
}

/// For four `[dx, dy]` MV pairs, returns a packed `u32` whose byte `k` is `1` iff
/// `|a[k][0] - b[k][0]| >= 4 || |a[k][1] - b[k][1]| >= 4`, else `0`.
#[inline(always)]
pub fn mv_diff_ge4_x4(a: &[[i16; 2]; 4], b: &[[i16; 2]; 4]) -> u32 {
    mv_ge4_one(a[0], b[0])
        | (mv_ge4_one(a[1], b[1]) << 8)
        | (mv_ge4_one(a[2], b[2]) << 16)
        | (mv_ge4_one(a[3], b[3]) << 24)
}

/// Logical OR of `mv_diff_ge4_x4(a0, b0)` and `mv_diff_ge4_x4(a1, b1)`.
#[inline(always)]
pub fn mv_diff_ge4_pair_x4(
    a0: &[[i16; 2]; 4],
    b0: &[[i16; 2]; 4],
    a1: &[[i16; 2]; 4],
    b1: &[[i16; 2]; 4],
) -> u32 {
    mv_diff_ge4_x4(a0, b0) | mv_diff_ge4_x4(a1, b1)
}
