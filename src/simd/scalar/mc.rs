// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]
//! Scalar forwards for the `mc` kernels — see the module header.

use crate::common::mc::{
    bi_weight_in_place_c, mc_chroma_avg_c, mc_chroma_c, mc_hor_ver02_c, mc_hor_ver20_c,
    mc_hor_ver22_c, mc_luma_c, pixel_avg_c, pixel_avg_in_place_c, weight_in_place_c,
};
use crate::safe::plane::{PlaneCursor, PlaneCursorMut, RefSamples};

#[inline(always)]
pub fn pixel_avg<A: RefSamples, B: RefSamples>(
    dst: &mut PlaneCursorMut<'_>,
    a: &A,
    b: &B,
    width: usize,
    height: usize,
) {
    pixel_avg_c(dst, a, b, width, height)
}

#[inline(always)]
pub fn pixel_avg_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
) {
    pixel_avg_in_place_c::<W, H, _>(dst, src)
}

#[inline(always)]
pub fn weight_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    log2_denom: i32,
    w: i32,
    offset: i32,
) {
    weight_in_place_c::<W, H>(dst, log2_denom, w, offset)
}

#[inline(always)]
pub fn bi_weight_in_place<const W: usize, const H: usize>(
    dst: &mut PlaneCursorMut<'_>,
    src: &PlaneCursor<'_>,
    log2_denom: i32,
    w0: i32,
    w1: i32,
    offset: i32,
) {
    bi_weight_in_place_c::<W, H>(dst, src, log2_denom, w0, w1, offset)
}

#[inline(always)]
pub fn mc_chroma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    mc_chroma_c(src, dst, mv_x, mv_y, width, height)
}

#[inline(always)]
pub fn mc_chroma_uv<const W: usize, const H: usize, S: RefSamples + Copy>(
    src_u: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    src_v: &S,
    dst_v: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    mc_chroma(src_u, dst_u, mv_x, mv_y, W, H);
    mc_chroma(src_v, dst_v, mv_x, mv_y, W, H);
}

#[inline(always)]
pub fn mc_chroma_uv_avg<const W: usize, const H: usize, S: RefSamples + Copy>(
    src_u: &S,
    dst_u: &mut PlaneCursorMut<'_>,
    src_v: &S,
    dst_v: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    mc_chroma_avg_c(src_u, dst_u, mv_x, mv_y, W, H);
    mc_chroma_avg_c(src_v, dst_v, mv_x, mv_y, W, H);
}

#[inline(always)]
pub fn mc_hor_ver20<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    mc_hor_ver20_c(src, dst, width, height)
}

#[inline(always)]
pub fn mc_hor_ver02<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    mc_hor_ver02_c(src, dst, width, height)
}

#[inline(always)]
pub fn mc_hor_ver22<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    width: usize,
    height: usize,
) {
    mc_hor_ver22_c(src, dst, width, height)
}

#[inline(always)]
pub fn mc_luma_const<const W: usize, const H: usize, S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
) {
    mc_luma(src, dst, mv_x, mv_y, W, H);
}

#[inline(always)]
pub fn mc_luma<S: RefSamples + Copy>(
    src: &S,
    dst: &mut PlaneCursorMut<'_>,
    mv_x: i16,
    mv_y: i16,
    width: usize,
    height: usize,
) {
    mc_luma_c(src, dst, mv_x, mv_y, width, height)
}

/// Whether [`prefetch_rows`] emits hardware prefetch instructions on this target.
pub const HAS_PREFETCH: bool = false;

/// Cache-line prefetch hint (no-op in scalar builds).
#[inline(always)]
pub fn prefetch_rows<const ROWS: usize>(_buf: &[u8], _offset: usize, _stride: usize) {}
