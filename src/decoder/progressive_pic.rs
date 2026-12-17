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

//! Progressive row-published decoded picture primitive for frame-pipelined
//! multi-threaded H.264 decoding.
//!
//! [`ProgressivePic`] is a thin codecs-domain wrapper over the safe
//! [`RowSplit`] layer (built on [`crate::decoder::frontier_buf::FrontierBuf`],
//! which isolates all interior-mutability `unsafe`):
//!
//! - The single exclusive [`PicWriter`] mutates only the unpublished tail
//!   `[published_rows .. mb_height)` and advances the frontier via
//!   [`PicWriter::publish_up_to`] / [`PicWriter::finish`].
//! - Any number of consumers ([`JobRefReader`] per worker slice, or
//!   [`PicReader`] at whole-frame boundaries) synchronize via `RowSplit`'s
//!   `Release`/`Acquire` + Dekker waiter barrier and read only the immutable
//!   published prefix `[0 .. published_rows)`.
//! - If the writer returns early or unwinds without calling [`PicWriter::finish`],
//!   [`PicWriter`] drops and wakes all waiters with [`RefFailed`] so deadlocks
//!   are structurally impossible.

#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::common::macros::WELS_ALIGN;
use crate::decoder::pic_queue::{PADDING_LENGTH, PICTURE_RESOLUTION_ALIGNMENT};
use crate::decoder::picture::{LIST_A, MB_BLOCK4x4_NUM, MV_A};
pub use crate::decoder::row_split::RefFailed;
use crate::decoder::row_split::{
    PlaneSpecInit, RowLayout, RowSplit, RowSplitJobReader, RowSplitReader, RowSplitWriter,
};
use crate::safe::mb_grid::MbDims;
use crate::safe::plane::{PlaneBand, PlaneBandMut};

pub(crate) const PAD_LUMA: usize = PADDING_LENGTH as usize;
pub(crate) const PAD_CHROMA: usize = PAD_LUMA >> 1;
pub(crate) const ROW_PX_LUMA: usize = 16;
pub(crate) const ROW_PX_CHROMA: usize = 8;

type MvRow = [[i16; MV_A]; MB_BLOCK4x4_NUM];
type RefRow = [i8; MB_BLOCK4x4_NUM];

/// Immutable geometry of one padded Y, U, or V sample plane.
#[derive(Debug, Clone, Copy)]
pub struct PlaneGeom {
    stride: usize,
    origin: usize,
    width: usize,
    height: usize,
    pad: usize,
    row_px: usize,
}

impl PlaneGeom {
    #[inline]
    fn empty(row_px: usize) -> (Self, PlaneSpecInit<u8>) {
        (
            Self {
                stride: 0,
                origin: 0,
                width: 0,
                height: 0,
                pad: 0,
                row_px,
            },
            PlaneSpecInit {
                len: 0,
                layout: RowLayout {
                    top_margin: 0,
                    elems_per_row: 0,
                },
                fill: 128u8,
            },
        )
    }

    fn try_spec(
        width: usize,
        height: usize,
        pad: usize,
        stride: usize,
        rows: usize,
        row_px: usize,
    ) -> Option<(Self, PlaneSpecInit<u8>)> {
        assert!(stride >= width + 2 * pad && stride <= u32::MAX as usize);
        assert!(rows >= height + 2 * pad);
        let len = rows.checked_mul(stride)?;
        let layout = RowLayout {
            top_margin: pad.checked_mul(stride)?,
            elems_per_row: row_px.checked_mul(stride)?,
        };
        Some((
            Self {
                stride,
                origin: pad * stride + pad,
                width,
                height,
                pad,
                row_px,
            },
            PlaneSpecInit {
                len,
                layout,
                fill: 128u8,
            },
        ))
    }
}

/// Immutable per-picture geometry and frame identifier stored in [`ProgressivePic`].
#[derive(Debug)]
pub struct PicHeader {
    frame_id: u64,
    width_px: i32,
    height_px: i32,
    mb_dims: MbDims,
    planes: [PlaneGeom; 3],
}

#[inline(always)]
fn plane_to_band<'a>(g: &PlaneGeom, slice: &'a [u8]) -> PlaneBand<'a> {
    PlaneBand::from_raw_parts(slice, g.stride, g.origin as isize)
}

#[inline(always)]
fn planes_to_bands<'a>(geoms: &[PlaneGeom; 3], slices: [&'a [u8]; 3]) -> [PlaneBand<'a>; 3] {
    [
        plane_to_band(&geoms[0], slices[0]),
        plane_to_band(&geoms[1], slices[1]),
        plane_to_band(&geoms[2], slices[2]),
    ]
}

#[inline(always)]
fn plane_to_band_mut<'a>(g: &PlaneGeom, (start, slice): (usize, &'a mut [u8])) -> PlaneBandMut<'a> {
    if slice.is_empty() {
        PlaneBandMut::empty()
    } else {
        PlaneBandMut::from_raw_parts(slice, g.stride, g.origin as isize - start as isize)
    }
}

#[inline(always)]
fn planes_to_bands_mut<'a>(
    geoms: &[PlaneGeom; 3],
    tails: [(usize, &'a mut [u8]); 3],
) -> [PlaneBandMut<'a>; 3] {
    let [t0, t1, t2] = tails;
    [
        plane_to_band_mut(&geoms[0], t0),
        plane_to_band_mut(&geoms[1], t1),
        plane_to_band_mut(&geoms[2], t2),
    ]
}

#[inline(always)]
fn meta_to_ref<'a>(
    (mb_type, mv, ref_index): (&'a [u32], [&'a [MvRow]; LIST_A], [&'a [RefRow]; LIST_A]),
) -> MbMetaRef<'a> {
    MbMetaRef {
        mb_type,
        mv,
        ref_index,
    }
}

/// Read-only view of macroblock metadata covering published rows `[0 .. ready * mb_width)`
/// or the entire grid (during finalization or writer error concealment).
#[derive(Clone, Copy)]
pub struct MbMetaRef<'a> {
    pub mb_type: &'a [u32],
    pub mv: [&'a [[[i16; MV_A]; MB_BLOCK4x4_NUM]]; LIST_A],
    pub ref_index: [&'a [[i8; MB_BLOCK4x4_NUM]]; LIST_A],
}

/// Per-slice cached view of the colocated (`L1[0]`) picture's macroblock metadata.
///
/// Avoids per-MB `FrontierCache` / `lease_id` checks on B-direct macroblocks:
/// - If `L1[0]` is already complete when the slice starts, caches full-frame
///   [`MbMetaRef`] once for the entire slice (zero atomics, zero waits).
/// - If `L1[0]` is still in flight, stays lazy (never blocks slices or rows without
///   B-direct MBs) and refreshes at most once per newly reached row.
#[derive(Clone, Copy)]
pub(crate) struct ColocMetaCache<'a> {
    reader: Option<&'a JobRefReader>,
    meta: Option<MbMetaRef<'a>>,
    ready_rows: usize,
}

impl<'a> ColocMetaCache<'a> {
    #[cfg(test)]
    #[inline(always)]
    pub(crate) const fn empty() -> Self {
        Self {
            reader: None,
            meta: None,
            ready_rows: 0,
        }
    }

    #[inline]
    pub(crate) fn new(reader: Option<&'a JobRefReader>) -> Self {
        if let Some(r) = reader
            && let Some(meta) = r.cached_full_meta_ref()
        {
            return Self {
                reader: Some(r),
                meta: Some(meta),
                ready_rows: r.pic().mb_dims().mb_height(),
            };
        }
        Self {
            reader,
            meta: None,
            ready_rows: 0,
        }
    }

    /// Ensures `needed_rows` are published and `mb_xy` is in bounds, returning
    /// the cached [`MbMetaRef`] with zero per-MB `FrontierCache` checks on hit.
    #[inline(always)]
    pub(crate) fn ensure_meta(
        &mut self,
        needed_rows: usize,
        mb_xy: usize,
    ) -> Result<MbMetaRef<'a>, RefFailed> {
        if needed_rows <= self.ready_rows
            && let Some(meta) = self.meta
            && mb_xy < meta.mb_type.len()
        {
            return Ok(meta);
        }
        self.ensure_meta_slow(needed_rows, mb_xy)
    }

    #[cold]
    #[inline(never)]
    fn ensure_meta_slow(
        &mut self,
        needed_rows: usize,
        mb_xy: usize,
    ) -> Result<MbMetaRef<'a>, RefFailed> {
        let reader = self.reader.ok_or(RefFailed)?;
        let (ready, meta) = reader.wait_meta_ref(needed_rows)?;
        if mb_xy >= meta.mb_type.len() {
            return Err(RefFailed);
        }
        self.ready_rows = ready;
        self.meta = Some(meta);
        Ok(meta)
    }
}

/// Shared picture buffer supporting safe concurrent row-by-row publication.
pub type ProgressivePic = RowSplit<u8, u32, MvRow, RefRow, PicHeader>;

impl ProgressivePic {
    /// Allocates a new pooled progressive picture aligned like `alloc_picture`.
    #[cfg(test)]
    pub fn try_new(width_px: i32, height_px: i32) -> Option<Arc<Self>> {
        Self::try_new_with_mode(width_px, height_px, false)
    }

    /// Allocates a new pooled progressive picture, omitting pixel sample storage
    /// when `parse_only` is `true` while keeping macroblock metadata arrays intact.
    pub fn try_new_with_mode(width_px: i32, height_px: i32, parse_only: bool) -> Option<Arc<Self>> {
        if width_px <= 0
            || height_px <= 0
            || width_px % 16 != 0
            || height_px % 16 != 0
            || width_px > i32::MAX - 128
            || height_px > i32::MAX - 128
        {
            return None;
        }
        let luma_stride_i32 = WELS_ALIGN(
            width_px + (PADDING_LENGTH << 1),
            PICTURE_RESOLUTION_ALIGNMENT,
        );
        let luma_rows_i32 = WELS_ALIGN(
            height_px + (PADDING_LENGTH << 1),
            PICTURE_RESOLUTION_ALIGNMENT,
        );
        // Match C++ `AllocPicture`'s `i32` `iLumaSize` limit so adversarial
        // `MAX_MB_SIZE x MAX_MB_SIZE` SPS dimensions fail immediately without
        // attempting multi-hundred-GB allocations on high-overcommit hosts.
        luma_stride_i32.checked_mul(luma_rows_i32)?;
        let mb_w = (width_px as usize) >> 4;
        let mb_h = (height_px as usize) >> 4;
        let mb_dims = MbDims::new(mb_w, mb_h);

        let ((g0, s0), (g1, s1), (g2, s2)) = if parse_only {
            let chroma = PlaneGeom::empty(ROW_PX_CHROMA);
            (PlaneGeom::empty(ROW_PX_LUMA), chroma, chroma)
        } else {
            let luma_stride = luma_stride_i32 as usize;
            let luma_rows = luma_rows_i32 as usize;
            let chroma_stride = luma_stride >> 1;
            let chroma_rows = luma_rows >> 1;
            let w = width_px as usize;
            let h = height_px as usize;
            // Cb and Cr share identical stride and origin; `YuvPlaneBands::from_bands` relies on this invariant.
            let chroma = PlaneGeom::try_spec(
                w >> 1,
                h >> 1,
                PAD_CHROMA,
                chroma_stride,
                chroma_rows,
                ROW_PX_CHROMA,
            )?;

            (
                PlaneGeom::try_spec(w, h, PAD_LUMA, luma_stride, luma_rows, ROW_PX_LUMA)?,
                chroma,
                chroma,
            )
        };

        let header = PicHeader {
            frame_id: 0,
            width_px,
            height_px,
            mb_dims,
            planes: [g0, g1, g2],
        };

        RowSplit::try_new_split(
            mb_h,
            mb_w,
            header,
            [s0, s1, s2],
            0u32,
            [[0i16; MV_A]; MB_BLOCK4x4_NUM],
            [0i8; MB_BLOCK4x4_NUM],
        )
    }

    /// Reinitializes a pooled `Arc<ProgressivePic>` for a new frame when
    /// `slot` has no external readers (`Arc::get_mut`), returning the unique
    /// [`PicWriter`] paired with a clonable [`PicReader`].
    pub fn open(
        slot: &mut Arc<Self>,
        frame_id: u64,
        inline: bool,
    ) -> Option<(PicWriter, PicReader)> {
        let (writer, reader) = RowSplit::open_split(slot, |h| h.frame_id = frame_id, inline)?;
        Some((PicWriter { inner: writer }, PicReader { inner: reader }))
    }

    #[inline]
    pub fn frame_id(&self) -> u64 {
        self.header().frame_id
    }

    #[inline]
    pub fn width_px(&self) -> i32 {
        self.header().width_px
    }

    #[inline]
    pub fn height_px(&self) -> i32 {
        self.header().height_px
    }

    #[inline]
    pub fn mb_dims(&self) -> MbDims {
        self.header().mb_dims
    }

    #[inline]
    pub fn has_planes(&self) -> bool {
        self.has_plane(0)
    }

    #[inline]
    pub fn linesize(&self, plane: usize) -> i32 {
        self.header().planes[plane].stride as i32
    }

    #[inline]
    pub fn origin(&self, plane: usize) -> usize {
        self.header().planes[plane].origin
    }

    #[inline]
    pub fn plane_dims(&self, plane: usize) -> (usize, usize) {
        let p = &self.header().planes[plane];
        (p.width, p.height)
    }
}

/// Exclusive single-writer handle owning the unpublished tail of one
/// [`ProgressivePic`].
///
/// `!Clone + Send + !Sync`: cannot be duplicated or shared across threads, and
/// dropping it without calling [`PicWriter::finish`] wakes all waiters with
/// [`RefFailed`].
#[derive(Debug)]
pub struct PicWriter {
    inner: RowSplitWriter<u8, u32, MvRow, RefRow, PicHeader>,
}

impl PicWriter {
    #[inline]
    pub fn pic(&self) -> &ProgressivePic {
        self.inner.split()
    }

    #[inline]
    pub fn published_rows(&self) -> usize {
        self.inner.published_rows()
    }

    /// Returns mutable bands covering unpublished tail rows `[published_rows ..
    /// mb_height)`.
    ///
    /// When `published_rows == 0`, the tail starts at byte 0 (`y = -pad`), allowing
    /// top border expansion (`expand_mb_row` for `mb_y == 0`).
    #[inline]
    pub fn tail_planes_mut(&mut self) -> [PlaneBandMut<'_>; 3] {
        let geoms = self.pic().header().planes;
        let tails = self.inner.tail_planes_mut();
        planes_to_bands_mut(&geoms, tails)
    }

    /// Exposes read-only whole-frame macroblock metadata (`[0 .. total_mbs)`)
    /// to the sole writer while no `&mut` tail borrow is alive (e.g., for
    /// error-concealment availability scanning).
    #[inline]
    pub fn all_mb_meta(&self) -> MbMetaRef<'_> {
        meta_to_ref(self.inner.all_meta())
    }

    /// Simultaneously returns mutable plane tail bands over
    /// `[published_rows .. mb_height)` and read-only whole-frame macroblock
    /// metadata over `[0 .. total_mbs)` for in-flight deblocking on [`PicWriter`].
    #[inline]
    pub fn tail_planes_and_all_mb_meta(&mut self) -> ([PlaneBandMut<'_>; 3], MbMetaRef<'_>) {
        let geoms = self.pic().header().planes;
        let (planes, meta) = self.inner.tail_planes_and_all_meta();
        (planes_to_bands_mut(&geoms, planes), meta_to_ref(meta))
    }

    /// Permanently publishes rows `[0 .. new_p)` to consumers.
    ///
    /// Advances each underlying `FrontierBuf` frontier (`Release`); when
    /// `inline == true`, skips cross-thread `RowProgress` waking and publishes
    /// completion once in [`PicWriter::finish`].
    #[inline]
    pub fn publish_up_to(&mut self, new_p: usize) {
        self.inner.publish_up_to(new_p);
    }

    /// Zero-copy read-only view of all macroblock types while no mutable tail
    /// borrow is active.
    #[inline(always)]
    pub fn mb_type_slice(&self) -> &[u32] {
        self.inner.m0_slice()
    }

    /// Zero-copy read-only view of all motion vectors for `list` while no
    /// mutable tail borrow is active.
    #[inline(always)]
    pub fn mv_slice(&self, list: usize) -> &[MvRow] {
        self.inner.m1_slice(list)
    }

    /// Zero-copy read-only view of all reference indices for `list` while no
    /// mutable tail borrow is active.
    #[inline(always)]
    pub fn ref_index_slice(&self, list: usize) -> &[RefRow] {
        self.inner.m2_slice(list)
    }

    /// Reads macroblock type at `mb_xy` across the whole frame while no mutable
    /// tail borrow is active.
    #[inline(always)]
    pub fn mb_type(&self, mb_xy: usize) -> u32 {
        self.mb_type_slice()[mb_xy]
    }

    /// Zero-copy reference to motion vectors at `mb_xy` for `list` while no
    /// mutable tail borrow is active.
    #[inline(always)]
    pub fn mv_ref(&self, list: usize, mb_xy: usize) -> &MvRow {
        &self.mv_slice(list)[mb_xy]
    }

    /// Zero-copy reference to reference indices at `mb_xy` for `list` while no
    /// mutable tail borrow is active.
    #[inline(always)]
    pub fn ref_index_ref(&self, list: usize, mb_xy: usize) -> &RefRow {
        &self.ref_index_slice(list)[mb_xy]
    }

    /// Returns `true` if `self` and `reader` point to the same underlying
    /// [`ProgressivePic`].
    #[inline]
    pub fn same_pic(&self, reader: &PicReader) -> bool {
        self.inner.same_split(&reader.inner)
    }

    /// Mutates macroblock type at unpublished raster index `mb_xy`.
    #[inline(always)]
    #[track_caller]
    pub fn mb_type_mut(&mut self, mb_xy: usize) -> &mut u32 {
        self.inner.m0_elem_mut(mb_xy)
    }

    /// Mutates motion vectors at unpublished raster index `mb_xy` for `list`.
    #[inline(always)]
    #[track_caller]
    pub fn mv_mut(&mut self, list: usize, mb_xy: usize) -> &mut MvRow {
        self.inner.m1_elem_mut(list, mb_xy)
    }

    /// Mutates reference indices at unpublished raster index `mb_xy` for `list`.
    #[inline(always)]
    #[track_caller]
    pub fn ref_index_mut(&mut self, list: usize, mb_xy: usize) -> &mut RefRow {
        self.inner.m2_elem_mut(list, mb_xy)
    }

    /// Fills `mb_type` across the entire grid before any rows are published.
    pub fn fill_all_mb_type(&mut self, val: u32) {
        self.inner.fill_all_m0(val);
    }

    /// Copies the active Y/U/V samples from a finalized `src` picture when
    /// sample buffers exist and pixel dimensions match.
    pub fn copy_active_planes_from(&mut self, src: &PicReader) -> bool {
        let published = self.published_rows();
        assert!(
            published == 0,
            "copy_active_planes_from requires published_rows == 0 (was {published})"
        );
        if self.same_pic(src)
            || !self.pic().has_planes()
            || !src.has_planes()
            || self.pic().width_px() != src.width_px()
            || self.pic().height_px() != src.height_px()
        {
            return false;
        }
        let Some(src_planes) = src.finalized_planes() else {
            return false;
        };
        let specs = {
            let p = &self.pic().header().planes;
            [
                (
                    p[0].origin,
                    p[0].stride,
                    p[0].width,
                    p[0].height,
                    src.origin(0),
                    src.linesize(0) as usize,
                ),
                (
                    p[1].origin,
                    p[1].stride,
                    p[1].width,
                    p[1].height,
                    src.origin(1),
                    src.linesize(1) as usize,
                ),
                (
                    p[2].origin,
                    p[2].stride,
                    p[2].width,
                    p[2].height,
                    src.origin(2),
                    src.linesize(2) as usize,
                ),
            ]
        };
        let mut dst_bands = self.tail_planes_mut();
        for (i, &(dst_origin, dst_stride, plane_w, plane_h, src_origin, src_stride)) in
            specs.iter().enumerate()
        {
            let dst_buf = dst_bands[i].buf_mut();
            let src_buf = src_planes[i];
            if dst_stride == src_stride {
                let len = dst_stride * plane_h;
                if let (Some(d), Some(s)) = (
                    dst_buf.get_mut(dst_origin..dst_origin + len),
                    src_buf.get(src_origin..src_origin + len),
                ) {
                    d.copy_from_slice(s);
                    continue;
                }
            }
            for y in 0..plane_h {
                let d_off = dst_origin + y * dst_stride;
                let s_off = src_origin + y * src_stride;
                dst_buf[d_off..d_off + plane_w].copy_from_slice(&src_buf[s_off..s_off + plane_w]);
            }
        }
        true
    }

    /// Fills the active Y/U/V sample region `[origin .. origin + height * stride)`
    /// with `val` across all non-empty planes before any rows are published.
    pub fn fill_active_planes(&mut self, val: u8) {
        let published = self.published_rows();
        assert!(
            published == 0,
            "fill_active_planes requires published_rows == 0 (was {published})"
        );
        if !self.pic().has_planes() {
            return;
        }
        let specs = {
            let p = &self.pic().header().planes;
            [
                (p[0].origin, p[0].stride * p[0].height),
                (p[1].origin, p[1].stride * p[1].height),
                (p[2].origin, p[2].stride * p[2].height),
            ]
        };
        let mut dst_bands = self.tail_planes_mut();
        for (i, &(origin, len)) in specs.iter().enumerate() {
            if let Some(slice) = dst_bands[i].buf_mut().get_mut(origin..origin + len) {
                slice.fill(val);
            }
        }
    }

    /// Pads top, bottom, and side reference margins across all MB rows before
    /// publishing (e.g., for synthetic gap or EC reference frames).
    pub fn expand_all_planes_as_reference(&mut self) {
        let published = self.published_rows();
        assert!(
            published == 0,
            "expand_all_planes_as_reference requires published_rows == 0 (was {published})"
        );
        let mb_h = self.pic().mb_dims().mb_height();
        if !self.pic().has_planes() || mb_h == 0 {
            return;
        }
        let specs = {
            let p = &self.pic().header().planes;
            [
                (p[0].width, p[0].height, p[0].pad, p[0].row_px),
                (p[1].width, p[1].height, p[1].pad, p[1].row_px),
                (p[2].width, p[2].height, p[2].pad, p[2].row_px),
            ]
        };
        let mut bands = self.tail_planes_mut();
        for mb_y in 0..mb_h {
            for (i, &(pic_w, pic_h, pad, row_px)) in specs.iter().enumerate() {
                crate::common::expand_pic::expand_mb_row(
                    &mut bands[i],
                    mb_y,
                    mb_h,
                    pic_w,
                    pic_h,
                    pad,
                    row_px,
                );
            }
        }
    }

    /// Aborts publication explicitly, marking the picture failed and waking any
    /// waiting readers with [`RefFailed`].
    #[inline]
    pub fn abort(self) {
        self.inner.abort();
    }

    /// Marks the entire picture finalized and notifies waiting consumers.
    #[inline]
    pub fn finish(self) {
        self.inner.finish();
    }
}

/// Clonable whole-picture reader handle held by the frontend, DPB metadata,
/// reorder queue, and `last_output`.
#[derive(Clone, Debug)]
pub struct PicReader {
    inner: RowSplitReader<u8, u32, MvRow, RefRow, PicHeader>,
}

impl PicReader {
    #[inline]
    pub fn pic(&self) -> &ProgressivePic {
        self.inner.split()
    }

    #[inline]
    pub fn frame_id(&self) -> u64 {
        self.pic().frame_id()
    }

    #[inline]
    pub fn width_px(&self) -> i32 {
        self.pic().width_px()
    }

    #[inline]
    pub fn height_px(&self) -> i32 {
        self.pic().height_px()
    }

    #[inline]
    pub fn has_planes(&self) -> bool {
        self.pic().has_planes()
    }

    #[inline]
    pub fn linesize(&self, plane: usize) -> i32 {
        self.pic().linesize(plane)
    }

    #[inline]
    pub fn origin(&self, plane: usize) -> usize {
        self.pic().origin(plane)
    }

    #[inline]
    pub fn same_pic(&self, other: &Self) -> bool {
        self.inner.same_split(&other.inner)
    }

    #[cfg(test)]
    #[inline]
    pub fn is_finalized(&self) -> bool {
        self.inner.is_finalized()
    }

    #[inline]
    pub fn is_failed(&self) -> bool {
        self.inner.is_failed()
    }

    /// Blocks until the owning writer finishes cleanly or fails.
    pub fn wait_complete(&self) -> Result<(), RefFailed> {
        self.inner.wait_complete()
    }

    /// Mints a per-job [`JobRefReader`] whose thread-local row and
    /// `FrontierCache` progress are seeded to completion if already finalized,
    /// or `0` otherwise.
    #[inline]
    pub fn to_job_reader(&self) -> JobRefReader {
        JobRefReader {
            inner: self.inner.to_job_reader(),
        }
    }

    /// Returns read-only full-buffer plane slices once the picture is finalized.
    #[inline]
    pub fn finalized_planes(&self) -> Option<[&[u8]; 3]> {
        self.inner.finalized_planes()
    }

    /// Returns read-only full-plane [`PlaneBand`]s once finalized.
    #[inline]
    pub fn finalized_plane_bands(&self) -> Option<[PlaneBand<'_>; 3]> {
        let geoms = &self.pic().header().planes;
        let slices = self.inner.finalized_planes()?;
        Some(planes_to_bands(geoms, slices))
    }

    /// Returns full-frame macroblock metadata once finalized.
    #[cfg(test)]
    #[inline]
    pub fn finalized_mb_meta(&self) -> Option<MbMetaRef<'_>> {
        Some(meta_to_ref(self.inner.finalized_meta()?))
    }

    /// Returns a read-only raw pointer to logical `(0, 0)` of `plane` once
    /// finalized, without creating a `&mut [u8]` borrow.
    ///
    /// Callers must treat the pointed-to plane bytes as read-only; mutating them
    /// is UB and races with worker threads reading finalized DPB references.
    #[cfg(test)]
    #[inline]
    pub fn finalized_origin_ptr(&self, plane: usize) -> Option<*const u8> {
        if plane >= 3 {
            return None;
        }
        let slices = self.inner.finalized_planes()?;
        let s = slices[plane];
        if s.is_empty() {
            return None;
        }
        let origin = self.pic().header().planes[plane].origin;
        debug_assert!(origin < s.len());
        Some(s[origin..].as_ptr())
    }
}

/// Per-job consumer reader holding an unforgeable module-private cache of
/// confirmed published rows.
///
/// `Send + !Sync`: intended to move with a single slice/frame job to one worker
/// thread and stay thread-local while decoding.
#[derive(Debug)]
pub struct JobRefReader {
    inner: RowSplitJobReader<u8, u32, MvRow, RefRow, PicHeader>,
}

impl JobRefReader {
    #[inline]
    pub fn pic(&self) -> &ProgressivePic {
        self.inner.split()
    }

    #[inline]
    pub fn has_planes(&self) -> bool {
        self.pic().has_planes()
    }

    #[inline(always)]
    pub fn is_cached_complete(&self) -> bool {
        self.inner.is_cached_complete()
    }

    /// Non-blocking readiness poll for `needed_rows` published sample rows.
    #[inline(always)]
    pub fn try_ensure_rows(&self, needed_rows: usize) -> Result<bool, RefFailed> {
        self.inner.try_ensure_rows(needed_rows)
    }

    /// Full-plane band view once all rows have been confirmed published (zero
    /// atomics once per-plane `FrontierCache`s are populated).
    #[inline(always)]
    pub fn cached_full_plane_bands(&self) -> Option<[PlaneBand<'_>; 3]> {
        let geoms = &self.pic().header().planes;
        let slices = self.inner.cached_full_planes()?;
        Some(planes_to_bands(geoms, slices))
    }

    /// Waits for `needed_rows` and returns `(ready_rows, [PlaneBand; 3])` covering
    /// `[0 .. ready_rows)` (`ready_rows == mb_height` means the full plane
    /// including bottom padding is published).
    #[inline(always)]
    pub fn wait_and_planes(
        &self,
        needed_rows: usize,
    ) -> Result<(usize, [PlaneBand<'_>; 3]), RefFailed> {
        let geoms = &self.pic().header().planes;
        let (ready, slices) = self.inner.wait_planes(needed_rows)?;
        Ok((ready, planes_to_bands(geoms, slices)))
    }

    /// Full-frame macroblock metadata once all rows are confirmed published
    /// (zero atomics once per-buffer `FrontierCache`s are populated).
    #[inline(always)]
    pub(crate) fn cached_full_meta_ref(&self) -> Option<MbMetaRef<'_>> {
        self.inner.cached_full_meta().map(meta_to_ref)
    }

    /// Waits until at least `needed_rows` are published and returns
    /// `(ready_rows, MbMetaRef)` covering `[0 .. ready_rows * mb_width)`.
    /// Returns `Err(RefFailed)` if `needed_rows > mb_height` or the producer aborted.
    #[inline]
    pub(crate) fn wait_meta_ref(
        &self,
        needed_rows: usize,
    ) -> Result<(usize, MbMetaRef<'_>), RefFailed> {
        if needed_rows > self.pic().mb_dims().mb_height() {
            return Err(RefFailed);
        }
        let (ready, raw) = self.inner.wait_meta(needed_rows)?;
        Ok((ready, meta_to_ref(raw)))
    }
}

/// Computes the minimum number of published reference MB rows (`1..=mb_h`)
/// required before `mc_luma` (6-tap, up to `(end_qpel >> 2) + 3`) and
/// `mc_chroma` (bilinear, up to `(end_qpel >> 3) + 1`) can safely read through
/// [`JobRefReader`], where `end_qpel = full_y + (block_h << 2)` for
/// `block_h ∈ {4, 8, 16}`.
#[inline(always)]
pub(crate) fn mc_needed_rows(end_qpel: i32, pic_h: usize, mb_h: usize) -> usize {
    debug_assert!(mb_h > 0 && pic_h > 0);
    let end_luma = (end_qpel >> 2) as isize + 3;
    let need_luma = if end_luma <= 0 {
        1
    } else if end_luma > pic_h as isize {
        mb_h
    } else {
        ((end_luma as usize) + 15) >> 4
    };
    let end_chroma = (end_qpel >> 3) as isize + 1;
    let need_chroma = if end_chroma <= 0 {
        1
    } else if end_chroma > (pic_h >> 1) as isize {
        mb_h
    } else {
        ((end_chroma as usize) + 7) >> 3
    };
    need_luma.max(need_chroma).min(mb_h)
}

#[cfg(test)]
mod miri_tests {
    use super::*;
    use crate::common::expand_pic::{expand_mb_row, expand_picture};
    use crate::safe::plane::PaddedPlane;

    fn expand_padded_plane(p: &mut PaddedPlane, pad: usize) {
        let stride = p.stride();
        let w = p.width();
        let h = p.height();
        expand_picture(p.as_mut_slice(), stride, w, h, pad);
    }

    #[derive(Clone, Copy)]
    struct ExpandGeom {
        mb_h: usize,
        lw: usize,
        lh: usize,
        cw: usize,
        ch: usize,
    }

    impl ExpandGeom {
        fn of(pic: &ProgressivePic) -> Self {
            let (lw, lh) = pic.plane_dims(0);
            let (cw, ch) = pic.plane_dims(1);
            Self {
                mb_h: pic.mb_dims().mb_height(),
                lw,
                lh,
                cw,
                ch,
            }
        }
    }

    fn fill_row_pattern(writer: &mut PicWriter, frame_id: u64, mb_y: usize, mb_w: usize) {
        for mb_x in 0..mb_w {
            let mb_xy = mb_y * mb_w + mb_x;
            *writer.mb_type_mut(mb_xy) = ((frame_id as u32) << 16) | ((mb_xy as u32) + 1);
            let mv_val = ((mb_xy as i16).wrapping_mul(3)).wrapping_sub(frame_id as i16);
            *writer.mv_mut(0, mb_xy) = [[mv_val, mv_val.wrapping_add(1)]; MB_BLOCK4x4_NUM];
            *writer.mv_mut(1, mb_xy) = [[mv_val.wrapping_neg(), 7]; MB_BLOCK4x4_NUM];
            *writer.ref_index_mut(0, mb_xy) = [((mb_xy % 5) as i8); MB_BLOCK4x4_NUM];
            *writer.ref_index_mut(1, mb_xy) = [(((mb_xy + 1) % 3) as i8); MB_BLOCK4x4_NUM];
        }
        let mut planes = writer.tail_planes_mut();
        let lx = mb_w * 16;
        let cx = mb_w * 8;
        let y_base = (mb_y * 16) as isize;
        let c_base = (mb_y * 8) as isize;
        for dy in 0..16isize {
            let y = y_base + dy;
            let mut cy = planes[0].cursor_mut(0, y);
            let row = cy.row_mut(0, 0, lx);
            for (x, px) in row.iter_mut().enumerate() {
                *px = ((frame_id as usize * 31 + (y as usize) * 17 + x * 3) & 0xFF) as u8;
            }
        }
        for dy in 0..8isize {
            let y = c_base + dy;
            let mut cu = planes[1].cursor_mut(0, y);
            let ru = cu.row_mut(0, 0, cx);
            for (x, px) in ru.iter_mut().enumerate() {
                *px = ((frame_id as usize * 19 + (y as usize) * 11 + x * 5 + 3) & 0xFF) as u8;
            }
            let mut cv = planes[2].cursor_mut(0, y);
            let rv = cv.row_mut(0, 0, cx);
            for (x, px) in rv.iter_mut().enumerate() {
                *px = ((frame_id as usize * 13 + (y as usize) * 23 + x * 7 + 9) & 0xFF) as u8;
            }
        }
    }

    fn expand_tail_row(planes: &mut [PlaneBandMut<'_>; 3], mb_y: usize, g: ExpandGeom) {
        expand_mb_row(
            &mut planes[0],
            mb_y,
            g.mb_h,
            g.lw,
            g.lh,
            PAD_LUMA,
            ROW_PX_LUMA,
        );
        expand_mb_row(
            &mut planes[1],
            mb_y,
            g.mb_h,
            g.cw,
            g.ch,
            PAD_CHROMA,
            ROW_PX_CHROMA,
        );
        expand_mb_row(
            &mut planes[2],
            mb_y,
            g.mb_h,
            g.cw,
            g.ch,
            PAD_CHROMA,
            ROW_PX_CHROMA,
        );
    }

    #[test]
    fn boundary_16x16_top_and_bottom_padding() {
        let mut slot = ProgressivePic::try_new(16, 16).expect("alloc 16x16");
        let (mut writer, reader) = ProgressivePic::open(&mut slot, 5, false).expect("open");

        let geom = ExpandGeom::of(writer.pic());
        fill_row_pattern(&mut writer, 5, 0, 1);
        expand_tail_row(&mut writer.tail_planes_mut(), 0, geom);
        writer.publish_up_to(1);

        let mut ref_y = PaddedPlane::new(16, 16, PAD_LUMA, writer.pic().linesize(0) as usize);
        let mut ref_u = PaddedPlane::new(8, 8, PAD_CHROMA, writer.pic().linesize(1) as usize);
        let mut ref_v = PaddedPlane::new(8, 8, PAD_CHROMA, writer.pic().linesize(2) as usize);
        {
            let job = reader.to_job_reader();
            let (ready, bands) = job.wait_and_planes(1).expect("row 0");
            assert!(ready >= 1);
            for y in 0..16isize {
                ref_y
                    .row_mut(y, 0, 16)
                    .copy_from_slice(bands[0].cursor(0, y).row(0, 0, 16));
            }
            for y in 0..8isize {
                ref_u
                    .row_mut(y, 0, 8)
                    .copy_from_slice(bands[1].cursor(0, y).row(0, 0, 8));
                ref_v
                    .row_mut(y, 0, 8)
                    .copy_from_slice(bands[2].cursor(0, y).row(0, 0, 8));
            }
            expand_padded_plane(&mut ref_y, PAD_LUMA);
            expand_padded_plane(&mut ref_u, PAD_CHROMA);
            expand_padded_plane(&mut ref_v, PAD_CHROMA);

            for y in -(PAD_LUMA as isize)..(16 + PAD_LUMA as isize) {
                let len = 16 + 2 * PAD_LUMA;
                assert_eq!(
                    bands[0].cursor(-(PAD_LUMA as isize), y).row(0, 0, len),
                    ref_y.row(y, -(PAD_LUMA as isize), len),
                    "16x16 luma padding mismatch at y={y}"
                );
            }
            for (p, r) in [(&bands[1], &ref_u), (&bands[2], &ref_v)] {
                for y in -(PAD_CHROMA as isize)..(8 + PAD_CHROMA as isize) {
                    let len = 8 + 2 * PAD_CHROMA;
                    assert_eq!(
                        p.cursor(-(PAD_CHROMA as isize), y).row(0, 0, len),
                        r.row(y, -(PAD_CHROMA as isize), len),
                        "16x16 chroma padding mismatch at y={y}"
                    );
                }
            }
        }
        writer.finish();
    }

    #[test]
    fn coloc_meta_cache_progressive_and_out_of_range() {
        assert!(matches!(
            ColocMetaCache::empty().ensure_meta(1, 0),
            Err(RefFailed)
        ));

        let mut slot = ProgressivePic::try_new(32, 32).expect("alloc 32x32");
        {
            let (mut writer, reader) = ProgressivePic::open(&mut slot, 10, false).expect("open");
            *writer.mb_type_mut(0) = 11;
            *writer.mb_type_mut(1) = 22;
            *writer.mb_type_mut(3) = 44;
            writer.publish_up_to(1);

            let job_reader = reader.to_job_reader();
            let mut cache = ColocMetaCache::new(Some(&job_reader));
            assert!(cache.meta.is_none());
            assert_eq!(cache.ensure_meta(1, 0).expect("row 0 mb 0").mb_type[0], 11);
            // Second MB in the same published row hits the cached fast path.
            assert_eq!(cache.ensure_meta(1, 1).expect("row 0 mb 1").mb_type[1], 22);
            assert!(matches!(cache.ensure_meta(3, 0), Err(RefFailed)));
            assert!(matches!(cache.ensure_meta(1, 2), Err(RefFailed)));

            writer.finish();
            assert_eq!(cache.ensure_meta(2, 3).expect("row 1 mb 3").mb_type[3], 44);
            assert!(matches!(cache.ensure_meta(1, 4), Err(RefFailed)));

            let full_reader = reader.to_job_reader();
            let mut full_cache = ColocMetaCache::new(Some(&full_reader));
            assert!(full_cache.meta.is_some());
            assert_eq!(full_cache.ready_rows, 2);
            assert_eq!(
                full_cache.ensure_meta(2, 3).expect("cached full").mb_type[3],
                44
            );
            assert!(matches!(full_cache.ensure_meta(3, 0), Err(RefFailed)));
            assert!(matches!(full_cache.ensure_meta(2, 4), Err(RefFailed)));
        }

        let (writer_abort, reader_abort) =
            ProgressivePic::open(&mut slot, 11, false).expect("open 2");
        let abort_jr = reader_abort.to_job_reader();
        let mut abort_cache = ColocMetaCache::new(Some(&abort_jr));
        writer_abort.abort();
        assert!(matches!(abort_cache.ensure_meta(1, 0), Err(RefFailed)));
    }

    #[test]
    fn parse_only_pic_has_empty_planes_and_valid_mb_meta() {
        let mut pic = ProgressivePic::try_new_with_mode(32, 32, true).expect("alloc parse_only");
        assert!(!pic.has_planes());
        assert_eq!(pic.linesize(0), 0);

        let (mut writer, reader) = ProgressivePic::open(&mut pic, 7, false).expect("open");
        assert!(!reader.has_planes());
        *writer.mb_type_mut(0) = 17;
        *writer.mv_mut(0, 3) = [[5, -3]; MB_BLOCK4x4_NUM];
        *writer.ref_index_mut(1, 2) = [4; MB_BLOCK4x4_NUM];
        assert_eq!(writer.mb_type(0), 17);
        assert_eq!(writer.mv_ref(0, 3)[0], [5, -3]);
        assert_eq!(writer.ref_index_ref(1, 2)[0], 4);
        writer.finish();

        assert!(reader.is_finalized());
        assert_eq!(reader.finalized_planes().map(|p| p[0].len()), Some(0));
        assert!(reader.finalized_origin_ptr(0).is_none());
        let meta = reader.finalized_mb_meta().expect("mb meta");
        assert_eq!(meta.mb_type[0], 17);
        assert_eq!(meta.mv[0][3][0], [5, -3]);
        assert_eq!(meta.ref_index[1][2][0], 4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::safe::plane::RefSamples;

    #[test]
    fn mc_needed_rows_bounds_cover_clipped_spans() {
        for mb_h in [1usize, 2, 4, 68] {
            let pic_w = 32i32;
            let pic_h = (mb_h * 16) as i32;
            let mut slot = ProgressivePic::try_new(pic_w, pic_h).expect("alloc");
            let (writer, reader) = ProgressivePic::open(&mut slot, 0, true).expect("open");
            writer.finish();
            let finalized = reader.finalized_planes().expect("finalized");
            let pic = reader.pic();
            let geoms = &pic.header().planes;

            let mb_ys: &[usize] = if mb_h == 1 {
                &[0]
            } else if mb_h <= 4 {
                &[0, 1, mb_h - 1]
            } else {
                &[0, 1, mb_h / 2, mb_h - 2, mb_h - 1]
            };
            let lo_mv = (-PADDING_LENGTH + 2) * 4;
            let hi_x = (pic_w + PADDING_LENGTH - 19) * 4;
            let hi_y = (pic_h + PADDING_LENGTH - 19) * 4;

            for &mb_y in mb_ys {
                for sub_y in [0i32, 4, 8, 12] {
                    let y_off = (mb_y as i32) * 16 + sub_y;
                    let x_off = if sub_y == 12 { 16 } else { 0 };
                    let mut mv_ys = vec![i16::MIN, 0, i16::MAX];
                    for r in 0..=mb_h as i32 {
                        let rel = r * 64 - y_off * 4;
                        for d in [-80, -32, -16, -4, -1, 0, 1, 4, 16, 32, 80] {
                            if let Ok(v) = i16::try_from(rel + d) {
                                mv_ys.push(v);
                            }
                        }
                    }
                    for mvy in mv_ys {
                        for mvx in [i16::MIN, 0, i16::MAX] {
                            let fx = ((x_off << 2) + mvx as i32).clamp(lo_mv, hi_x);
                            let raw_fy = ((y_off << 2) + mvy as i32).min(hi_y);
                            let fy = raw_fy.max(lo_mv);
                            let (sx_l, sy_l) = ((fx >> 2) as isize, (fy >> 2) as isize);
                            let (sx_c, sy_c) = ((fx >> 3) as isize, (fy >> 3) as isize);

                            for &(bw, bh) in
                                &[(16, 16), (16, 8), (8, 16), (8, 8), (8, 4), (4, 8), (4, 4)]
                            {
                                let end_qpel = raw_fy + (bh << 2);
                                let needed = mc_needed_rows(end_qpel, pic_h as usize, mb_h);
                                assert_eq!(
                                    needed,
                                    mc_needed_rows(fy + (bh << 2), pic_h as usize, mb_h),
                                    "upper-only clamp must match full clamp"
                                );
                                assert!((1..=mb_h).contains(&needed));
                                let band_y = PlaneBand::from_raw_parts(
                                    &finalized[0][..pic.plane_split_elem(0, needed)],
                                    geoms[0].stride,
                                    geoms[0].origin as isize,
                                );
                                let band_u = PlaneBand::from_raw_parts(
                                    &finalized[1][..pic.plane_split_elem(1, needed)],
                                    geoms[1].stride,
                                    geoms[1].origin as isize,
                                );
                                let cur_y = band_y.cursor(sx_l, sy_l);
                                let cur_u = band_u.cursor(sx_c, sy_c);
                                match (bw, bh) {
                                    (16, 16) => {
                                        let _ = (
                                            cur_y.span::<21, 21>(-2, -2),
                                            cur_u.span::<9, 9>(0, 0),
                                        );
                                    }
                                    (16, 8) => {
                                        let _ = (
                                            cur_y.span::<21, 13>(-2, -2),
                                            cur_u.span::<9, 5>(0, 0),
                                        );
                                    }
                                    (8, 16) => {
                                        let _ = (
                                            cur_y.span::<13, 21>(-2, -2),
                                            cur_u.span::<5, 9>(0, 0),
                                        );
                                    }
                                    (8, 8) => {
                                        let _ = (
                                            cur_y.span::<13, 13>(-2, -2),
                                            cur_u.span::<5, 5>(0, 0),
                                        );
                                    }
                                    (8, 4) => {
                                        let _ =
                                            (cur_y.span::<13, 9>(-2, -2), cur_u.span::<5, 3>(0, 0));
                                    }
                                    (4, 8) => {
                                        let _ =
                                            (cur_y.span::<9, 13>(-2, -2), cur_u.span::<3, 5>(0, 0));
                                    }
                                    (4, 4) => {
                                        let _ =
                                            (cur_y.span::<9, 9>(-2, -2), cur_u.span::<3, 3>(0, 0));
                                    }
                                    _ => unreachable!(),
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
