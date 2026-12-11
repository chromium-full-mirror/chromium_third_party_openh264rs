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

#![deny(unsafe_code)]

//! # Decoded Picture Buffer Pool & Recycled Picture Queue
//!
//! C++: `codec/decoder/core/inc/pic_queue.h`, `codec/decoder/core/src/pic_queue.cpp`.
//!
//! The pre-allocated recycled picture buffer pool ([`SPicBuff`]) and the reconstructed
//! picture ([`SPicture`]) memory management for the H.264 / AVC decoder.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

use crate::decoder::error_code::{ERR_INFO_INVALID_PARAM, ERR_INFO_OUT_OF_MEMORY, ERR_NONE};

// ============================================================================
// Constants & Geometry Macro Definitions
// ============================================================================

/// Pixel boundary alignment applied to frame buffer width and height dimensions.
pub const PICTURE_RESOLUTION_ALIGNMENT: i32 = 32;

/// Perimeter reference extension padding in pixels around all 4 edges.
pub const PADDING_LENGTH: i32 = 32;

/// Motion vector list count.
pub const LIST_A: usize = 2;

// ============================================================================
// Data Structures & Enums
// ============================================================================

pub use crate::decoder::picture::SPicture;
use crate::safe::mb_grid::MbDims;
pub use crate::safe::plane::PaddedPlane;
pub use crate::safe::pool::{Pool, PoolRest};

/// A handle to one slot of the decoder's [`PicPool`].
///
/// Identity is slot equality: two pictures are "the same reference" when they occupy
/// the same pool slot, never when they merely share a POC.
pub type PicId = Id;

/// The decoder's recycled picture pool — C++ `SPicBuff` (`pic_queue.h:45-49`).
#[derive(Debug)]
pub struct PicPool {
    /// One slot per pre-allocated picture, sized in [`CreatePicBuff`] and recycled
    /// thereafter.
    ///
    /// `None` is an empty slot, which the partial-failure and teardown paths produce
    /// and every scan tests for.
    slots: Pool<PicSlot>,
    /// The C's `iCurrentIdx` — the circular cursor both prefetch scans advance.
    cursor: i32,
}

/// What one pool slot holds: the picture, owned, or nothing.
pub type PicSlot = Option<Box<SPicture>>;

/// The C's name for [`PicPool`].
pub type SPicBuff = PicPool;

/// A decode bracket's view of the pool: `PicId` → picture, with the pool reached once
/// at the bracket top and nowhere below it.
#[derive(Clone, Copy, Debug)]
pub struct PicRefs<'a> {
    view: PicView<'a>,
}

/// The three states a bracket's view can be in.
///
/// [`Split`](PicView::Split) is the one the decode brackets take; the other two exist
/// because a bracket can open with no pool (`None` before `CreatePicBuff` and after
/// `DestroyPicBuff`) or with no current picture.
#[derive(Clone, Copy, Debug)]
enum PicView<'a> {
    /// No pool.
    None,
    /// A pool with no slot held mutably.
    Whole(&'a PicPool),
    /// [`PicPool::cur_and_rest_mut`]'s half: one slot held mutably by the caller,
    /// every other readable — [`Pool::mut_and_rest`]'s halves. The current picture
    /// is the caller's `&mut`, so this side keeps its *identity* and no address.
    Split {
        rest: PoolRest<'a, PicSlot>,
        cur: PicId,
    },
}

impl<'a> PicRefs<'a> {
    /// The bracket top's derivation, for a scope that holds no picture mutably.
    #[inline]
    pub fn over(pool: Option<&'a PicPool>) -> Self {
        Self {
            view: match pool {
                Some(pool) => PicView::Whole(pool),
                None => PicView::None,
            },
        }
    }

    /// [`PicPool::cur_and_rest_mut`]'s half — the split view, told which slot its
    /// sibling `&mut` came from.
    #[inline]
    fn split(rest: PoolRest<'a, PicSlot>, cur: PicId) -> Self {
        Self {
            view: PicView::Split { rest, cur },
        }
    }

    /// The reader's form of [`classify`](Self::classify): the picture a stored handle
    /// names, resolved against the picture the bracket is holding. Reads of a
    /// reference — POCs, `bIsComplete`, `bIsLongRef`, the colocated macroblock's
    /// motion — take the current picture as just another source.
    ///
    /// The current slot is never resolved through [`PoolRest::get`], which panics on
    /// it; that is what `cur` is for. Motion compensation writes while it reads and
    /// asks [`classify`](Self::classify) directly instead.
    ///
    /// `cur` is an `Option` because a bracket can open on an empty slot: the view still
    /// knows the slot's identity.
    #[inline(always)]
    pub fn resolve<'s>(
        &self,
        slot: Option<PicId>,
        cur: Option<&'s SPicture>,
    ) -> Option<&'s SPicture>
    where
        'a: 's,
    {
        match self.classify(slot) {
            RefSlot::Empty => None,
            RefSlot::Current => cur,
            RefSlot::Other(pic) => Some(pic),
        }
    }

    /// What a stored handle names, telling the picture this bracket is writing apart
    /// from the rest.
    ///
    /// Error concealment's copy paths spell this test `same_picture(pSrcPic, pDstPic)`
    /// and skip a reference that is also their destination. Motion compensation takes
    /// the `Current` arm to `mc_luma_same` (`common/mc.rs`), where source and
    /// destination are one allocation and there is no second cursor to build.
    #[inline(always)]
    pub fn classify(&self, slot: Option<PicId>) -> RefSlot<'a> {
        let Some(id) = slot else {
            return RefSlot::Empty;
        };
        match self.view {
            PicView::None => RefSlot::Empty,
            PicView::Whole(pool) => match pool.slot(id) {
                Some(pic) => RefSlot::Other(pic),
                None => RefSlot::Empty,
            },
            PicView::Split { rest, cur } => {
                if id == cur {
                    id.debug_assert_same_slot(cur);
                    RefSlot::Current // never `rest.get(cur)`, which panics.
                } else {
                    match rest.get(id) {
                        Some(pic) => RefSlot::Other(pic),
                        None => RefSlot::Empty,
                    }
                }
            }
        }
    }
}

/// [`PicRefs::classify`]'s answer.
#[derive(Copy, Clone, Debug)]
pub enum RefSlot<'a> {
    /// No pool, no handle, or an empty slot.
    Empty,
    /// The handle names the picture the bracket holds mutably.
    Current,
    /// A reference picture, disjoint from the bracket's mutable half.
    Other(&'a SPicture),
}

/// Pre-resolved per-slice reference lists (`L0` and `L1`) built once at slice entry.
///
/// Slice reference lists are immutable across all macroblocks of a slice; resolving
/// `PicId`s once avoids per-MB/partition `PicRefs::classify` + `PoolRest::get` lookups
/// and 48-byte by-value `PicRefs` copies.
pub struct SliceRefTable<'a> {
    refs: PicRefs<'a>,
    list: [[RefSlot<'a>; 17]; LIST_A],
    planes_ok: [[bool; 17]; LIST_A],
}

impl<'a> SliceRefTable<'a> {
    /// Resolves active reference-list entries in `ref_lists` (`SRefPic::pRefList`)
    /// once for the slice: neither list on I/SI slices, `LIST_0[..ref_counts[0]]` on
    /// P/SP slices, and `LIST_0[..ref_counts[0]]` + `LIST_1[..ref_counts[1]]` on B
    /// slices. Bounding by the slice header's `uiRefCount` avoids ever dereferencing
    /// unused tail entries.
    pub fn new(
        refs: PicRefs<'a>,
        ref_lists: &[[Option<PicId>; 17]; LIST_A],
        slice_type: crate::common::wels_common_defs::EWelsSliceType,
        ref_counts: [i32; LIST_A],
    ) -> Self {
        use crate::common::wels_common_defs::EWelsSliceType;
        let active_lists = match slice_type {
            EWelsSliceType::B_SLICE => LIST_A,
            EWelsSliceType::P_SLICE | EWelsSliceType::SP_SLICE => 1,
            EWelsSliceType::I_SLICE | EWelsSliceType::SI_SLICE | EWelsSliceType::UNKNOWN_SLICE => {
                0
            }
        };
        let mut list = [[RefSlot::Empty; 17]; LIST_A];
        let mut planes_ok = [[false; 17]; LIST_A];
        for l in 0..active_lists {
            let count = (ref_counts[l].max(0) as usize).min(17);
            for i in 0..count {
                let slot = refs.classify(ref_lists[l][i]);
                planes_ok[l][i] = match slot {
                    RefSlot::Other(pic) => {
                        !pic.plane(0).is_empty()
                            && !pic.plane(1).is_empty()
                            && !pic.plane(2).is_empty()
                    }
                    RefSlot::Current => true,
                    RefSlot::Empty => false,
                };
                list[l][i] = slot;
            }
        }
        Self {
            refs,
            list,
            planes_ok,
        }
    }

    /// Underlying pool view for rare lookups outside the slice's reference lists.
    #[inline(always)]
    pub fn refs(&self) -> PicRefs<'a> {
        self.refs
    }

    /// Classifies `list_idx[ref_idx]` in O(1) without touching the pool.
    #[inline(always)]
    pub fn classify_list(&self, list_idx: usize, ref_idx: usize) -> RefSlot<'a> {
        self.list[list_idx]
            .get(ref_idx)
            .copied()
            .unwrap_or(RefSlot::Empty)
    }

    /// Classifies `list_idx[ref_idx]` for motion compensation, returning `RefSlot::Empty`
    /// if the resolved `Other` picture has unallocated planes.
    #[inline(always)]
    pub fn classify_mc(&self, list_idx: usize, ref_idx: i8) -> RefSlot<'a> {
        if ref_idx < 0 {
            return RefSlot::Empty;
        }
        let idx = ref_idx as usize;
        if idx < 17 && self.planes_ok[list_idx][idx] {
            self.list[list_idx][idx]
        } else {
            RefSlot::Empty
        }
    }

    /// Resolves `list_idx[ref_idx]` against `cur` in O(1).
    #[inline(always)]
    pub fn resolve_list<'s>(
        &self,
        list_idx: usize,
        ref_idx: usize,
        cur: Option<&'s SPicture>,
    ) -> Option<&'s SPicture>
    where
        'a: 's,
    {
        match self.classify_list(list_idx, ref_idx) {
            RefSlot::Empty => None,
            RefSlot::Current => cur,
            RefSlot::Other(pic) => Some(pic),
        }
    }
}

impl RefSlot<'_> {
    /// The resolved picture's `iFramePoc`, or `None` for the arms that carry no
    /// picture — `Current` among them.
    #[inline]
    pub fn poc(&self) -> Option<i32> {
        match self {
            RefSlot::Other(pic) => Some(pic.iFramePoc),
            _ => None,
        }
    }
}

impl PicPool {
    /// Slot count — the C's `iCapacity`.
    #[inline]
    pub fn capacity(&self) -> i32 {
        self.slots.len() as i32
    }

    /// The circular cursor — the C's `iCurrentIdx`.
    #[cfg(test)]
    #[inline]
    pub fn cursor(&self) -> i32 {
        self.cursor
    }

    /// A handle to slot `index`.
    ///
    /// # Panics
    /// If `index` is outside the pool.
    #[inline]
    pub fn id(&self, index: usize) -> PicId {
        self.slots.id(index)
    }

    /// Returns a reference to the picture in slot `id`, or `None` if the slot is empty.
    #[inline]
    pub fn slot(&self, id: PicId) -> Option<&SPicture> {
        self.slots.get(id).as_deref()
    }

    /// [`slot`](Self::slot)'s mutable form, for the paths that write through what they
    /// resolve: the DPB's marks and counts, the AU loop's per-picture stamps, error
    /// concealment's destination.
    #[inline]
    pub fn slot_mut(&mut self, id: PicId) -> Option<&mut SPicture> {
        self.slots.get_mut(id).as_deref_mut()
    }

    /// The picture in slot `index`, or `None` if `index` is outside the pool.
    #[inline]
    pub fn slot_at_mut(&mut self, index: i32) -> Option<&mut SPicture> {
        if index >= 0 && index < self.capacity() {
            let id = self.id(index as usize);
            self.slot_mut(id)
        } else {
            None
        }
    }

    /// The bracket top: the picture being decoded as `&mut`, and a read view of every
    /// other slot — [`Pool::mut_and_rest`] in the decoder's terms. The three slice
    /// brackets, the DPB regions and error concealment's copy operations open with
    /// this, and below one of them the pool is not reached at all, so the whole scope
    /// runs on a single borrow.
    ///
    /// The view carries no address for the current slot: it is answered by identity
    /// (`RefSlot::Current`) and the caller supplies the picture it already holds.
    #[inline]
    pub fn cur_and_rest_mut(&mut self, cur: PicId) -> (Option<&mut SPicture>, PicRefs<'_>) {
        let (slot, rest) = self.slots.mut_and_rest(cur);
        (slot.as_deref_mut(), PicRefs::split(rest, cur))
    }

    /// A whole-pool read view, for a bracket that holds no picture mutably.
    #[inline]
    pub fn refs(&self) -> PicRefs<'_> {
        PicRefs::over(Some(self))
    }

    /// A slot is recyclable when it holds a picture and that picture is
    /// [`SPicture::is_free`] — `!bUsedAsRef && iRefCount <= 0`.
    #[inline]
    fn is_recyclable(&self, index: usize) -> bool {
        match self.slots.get(self.id(index)) {
            Some(pic) => pic.is_free(),
            None => false,
        }
    }

    /// `PrefetchPic`'s two-pass circular scan for a recyclable slot.
    ///
    /// Pass 1 walks `cursor + 1 .. capacity`; pass 2 wraps and walks `0 ..= cursor`.
    /// The cursor lands on the winning index, or, when pass 2 finds nothing, where the
    /// scan stopped. Each failed prefetch leaves the cursor one higher, bounded by the
    /// pool's capacity, so an exhausted pool leaves it at the bound.
    pub fn prefetch_free(&mut self) -> Option<PicId> {
        let capacity = self.capacity();
        if capacity == 0 {
            return None;
        }

        // Pass 1: forward from cursor + 1.
        let mut index = self.cursor + 1;
        while index < capacity {
            if self.is_recyclable(index as usize) {
                self.cursor = index;
                self.stamp_buff_idx(index);
                return Some(self.id(index as usize));
            }
            index += 1;
        }

        // Pass 2: wrap to 0 and walk up to and including the cursor.
        index = 0;
        let mut found = None;
        while index <= self.cursor && index < capacity {
            if self.is_recyclable(index as usize) {
                found = Some(index);
                break;
            }
            index += 1;
        }

        self.cursor = index;
        let found = found?;
        // `index == found` here: the loop above breaks without advancing, and the
        // `found?` above is the only way past a scan that did not.
        self.stamp_buff_idx(found);
        Some(self.id(found as usize))
    }

    /// A pool over pictures that already exist — [`CreatePicBuff`]'s tail, and the way
    /// a fixture puts its own pictures into a pool.
    pub fn over(slots: Vec<PicSlot>) -> Box<Self> {
        let mut pool = Box::new(PicPool {
            slots: Pool::new(slots),
            cursor: 0,
        });
        pool.stamp_slots();
        pool
    }

    /// Tells every picture which slot it is in.
    ///
    /// Called from [`CreatePicBuff`] / [`PicPool::over`] and again after [`DecreasePicBuff`]
    /// reorders or shrinks the pool (`IncreasePicBuff` stamps newly appended slots as it
    /// initializes them). Keeping every picture's [`PicId`] in sync with its current slot
    /// is what makes slot equality a reliable identity where `iPicBuffIdx`, written at
    /// prefetch, is not.
    fn stamp_slots(&mut self) {
        let ids: Vec<PicId> = self.slots.ids().collect();
        for id in ids {
            if let Some(pic) = self.slots.get_mut(id) {
                pic.set_pic_id(id);
            }
        }
    }

    /// Writes `iPicBuffIdx` into the picture at `index`, and answers whether there
    /// was one — the two scans' shared stamp.
    #[inline]
    fn stamp_buff_idx(&mut self, index: i32) -> bool {
        if index < 0 || index >= self.capacity() {
            return false;
        }
        let id = self.id(index as usize);
        match self.slots.get_mut(id) {
            Some(pic) => {
                pic.iPicBuffIdx = index;
                pic.bIsNonExisting = false;
                true
            }
            None => false,
        }
    }
}

pub use crate::decoder::decoder_context::SWelsDecoderContext;

// ============================================================================
// Helper Macros / Inline Functions
// ============================================================================

pub use crate::common::macros::WELS_ALIGN;

use crate::safe::pool::Id;

// ============================================================================
// Picture Memory Lifecycle Functions
// ============================================================================

/// `len` bytes of `fill`, or `None` if the allocation fails.
///
/// `try_reserve_exact` reports an allocation failure, which every caller tests for,
/// rather than aborting the process as `vec![fill; len]` would.
fn try_filled(len: usize, fill: u8) -> Option<Vec<u8>> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).ok()?;
    buf.resize(len, fill);
    Some(buf)
}

/// Allocates and initializes an [`SPicture`] container with its three owned sample
/// planes and its macroblock tracking metadata arrays.
///
/// `None` on allocation failure.
pub fn alloc_picture(bParseOnly: bool, kiPicWidth: i32, kiPicHeight: i32) -> Option<Box<SPicture>> {
    let iPicWidth = WELS_ALIGN(
        kiPicWidth + (PADDING_LENGTH << 1),
        PICTURE_RESOLUTION_ALIGNMENT,
    );
    let iPicHeight = WELS_ALIGN(
        kiPicHeight + (PADDING_LENGTH << 1),
        PICTURE_RESOLUTION_ALIGNMENT,
    );
    let iPicChromaWidth = iPicWidth >> 1;
    let iPicChromaHeight = iPicHeight >> 1;

    let iLumaSize = iPicWidth * iPicHeight;
    let iChromaSize = iPicChromaWidth * iPicChromaHeight;

    let planes: [PaddedPlane; 3] = if bParseOnly {
        // A parse-only decode reconstructs nothing: strides from the geometry, no
        // sample bytes.
        [
            PaddedPlane::empty(iPicWidth as usize),
            PaddedPlane::empty(iPicChromaWidth as usize),
            PaddedPlane::empty(iPicChromaWidth as usize),
        ]
    } else {
        // One allocation per plane, each filled with 128. Nothing walks from one
        // plane into the next, so the planes need not be contiguous.
        let (Some(y), Some(u), Some(v)) = (
            try_filled(iLumaSize as usize, 128),
            try_filled(iChromaSize as usize, 128),
            try_filled(iChromaSize as usize, 128),
        ) else {
            return None;
        };
        // Both origins are `pad*stride + pad` — luma at pad 32, chroma at pad 16.
        // `from_parts` recovers the pad by division, so it checks that identity rather
        // than assuming it, and checks that the allocation is tall enough for the
        // padded picture.
        let origin_y = ((1 + iPicWidth) * PADDING_LENGTH) as usize;
        let origin_c = (((1 + iPicChromaWidth) * PADDING_LENGTH) >> 1) as usize;
        [
            PaddedPlane::from_parts(
                y,
                iPicWidth as usize,
                origin_y,
                kiPicWidth as usize,
                kiPicHeight as usize,
            ),
            PaddedPlane::from_parts(
                u,
                iPicChromaWidth as usize,
                origin_c,
                (kiPicWidth >> 1) as usize,
                (kiPicHeight >> 1) as usize,
            ),
            PaddedPlane::from_parts(
                v,
                iPicChromaWidth as usize,
                origin_c,
                (kiPicWidth >> 1) as usize,
                (kiPicHeight >> 1) as usize,
            ),
        ]
    };
    let _ = iPicChromaHeight;

    // The macroblock count, stated once and handed to the metadata containers.
    let dims = MbDims::new(
        ((kiPicWidth + 15) >> 4) as usize,
        ((kiPicHeight + 15) >> 4) as usize,
    );

    let mut pic = Box::new(SPicture::with_planes(planes, dims));

    pic.iWidthInPixel = kiPicWidth;
    pic.iHeightInPixel = kiPicHeight;
    pic.iFrameNum = -1;
    pic.iRefCount = 0;
    pic.pSetUnRef = None;

    Some(pic)
}

// ============================================================================
// Buffer Pool Lifecycle Helpers (CreatePicBuff / DestroyPicBuff)
// ============================================================================

/// Allocates a [`PicPool`] and pre-allocates `kiSize` [`SPicture`] nodes into it.
///
/// On partial failure everything already built is freed and the result is `None`.
pub fn CreatePicBuff(
    bParseOnly: bool,
    kiSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
) -> Option<Box<PicPool>> {
    let mut slots: Vec<PicSlot> = Vec::new();
    if slots.try_reserve_exact(kiSize.max(0) as usize).is_err() {
        return None;
    }

    {
        for _ in 0..kiSize {
            let pic = alloc_picture(bParseOnly, kiPicWidth, kiPicHeight)?;
            slots.push(Some(pic));
        }

        Some(PicPool::over(slots))
    }
}

/// `IncreasePicBuff` — `decoder.cpp:107`.
///
/// A stream that raises its reference-frame count without changing resolution resizes
/// the pool in place and keeps decoding (`WelsRequestMem`, `decoder.cpp:493-509`).
///
/// Handles survive this: [`Pool::grow`] appends and leaves every existing index and
/// generation alone, and the cursor is carried over because it names a slot that has
/// not moved.
pub fn IncreasePicBuff(
    pool: &mut PicPool,
    bParseOnly: bool,
    kiOldSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
    kiNewSize: i32,
) -> i32 {
    if kiOldSize <= 0 || kiNewSize <= 0 || kiPicWidth <= 0 || kiPicHeight <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }

    let mut extra: Vec<PicSlot> = Vec::new();
    for _ in kiOldSize..kiNewSize {
        let Some(pic) = alloc_picture(bParseOnly, kiPicWidth, kiPicHeight) else {
            return ERR_INFO_OUT_OF_MEMORY;
        };
        extra.push(Some(pic));
    }
    pool.slots.grow(extra);

    // only initialize new slots; old slots must preserve iRefCount pinned by output buffering
    for i in (kiOldSize as usize)..pool.slots.len() {
        let id = pool.slots.id(i);
        if let Some(pic) = pool.slots.get_mut(id).as_deref_mut() {
            pic.set_pic_id(id);
            pic.bUsedAsRef = false;
            pic.bIsLongRef = false;
            pic.iRefCount = 0;
            pic.pSetUnRef = None;
            pic.bIsComplete = false;
            pic.bIsNonExisting = false;
        }
    }
    ERR_NONE
}

/// `DecreasePicBuff` — `decoder.cpp:170`. The shrinking half of the same arm.
///
/// Not a truncation: when the DPB's previously-decoded picture sits beyond the new
/// size it moves to slot 0 and the first `newSize - 1` slots shift up by one, so
/// `order` below is a permutation and [`Pool::reorder_and_shrink`] takes it as one.
/// The pictures no index names are dropped.
///
/// `pPreviousDecodedPictureInDpb` is re-derived here when its picture moves, because
/// identity is the slot. Everything else that could name a slot across this call is
/// cleared rather than remapped:
///
/// * the three reference lists — `WelsResetRefPic`, which `AllocPicBuffOnNewSeqBegin`
///   runs before `SyncPictureResolutionExt` (`decoder.cpp:489`);
/// * every picture's own `pRefPic` graph — cleared below;
/// * the reordering buffers — [`ResetReorderingPictureBuffers`], called below;
/// * `pDec` — the caller nulls it (`decoder.cpp:537`);
/// * `last_output_pic` — cleared below so `Decoder::slice_yuv_planes` cannot dereference
///   a dropped or shifted slot after a mid-call shrink;
/// * `pECRefPic` — rebuilt from `pRefList` at each use (clearing all sixteen before
///   filling them), and `pRefList` is one of the three above.
///
/// A slot that keeps its own value keeps its handles, so a shrink with no reorder
/// invalidates nothing.
///
/// [`ResetReorderingPictureBuffers`]: crate::decoder::decoder_core::ResetReorderingPictureBuffers
pub fn DecreasePicBuff(
    pCtx: &mut SWelsDecoderContext,
    kiOldSize: i32,
    kiPicWidth: i32,
    kiPicHeight: i32,
    kiNewSize: i32,
) -> i32 {
    if kiOldSize <= 0 || kiNewSize <= 0 || kiPicWidth <= 0 || kiPicHeight <= 0 {
        return ERR_INFO_INVALID_PARAM;
    }

    {
        let SWelsDecoderContext {
            pPictReoderingStatus,
            pPictInfoList,
            ..
        } = &mut *pCtx;
        crate::decoder::decoder_core::ResetReorderingPictureBuffers(
            pPictReoderingStatus,
            pPictInfoList,
            false,
        );
    }
    pCtx.last_output_pic = None;
    pCtx.sRefPic.pRefList = [[None; crate::decoder::decoder_context::MAX_DPB_COUNT]; LIST_A];
    pCtx.sRefPic.uiRefCount = [0; LIST_A];

    let old_size = kiOldSize as usize;
    let new_size = kiNewSize as usize;
    // The id is the index; `None` — no previous picture — is encoded as `old_size`,
    // which the tests below read as "not found".
    let prev = pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb;
    let iPrevPicIdx = prev.map_or(old_size, |id| id.index());

    let (order, cursor, prev_moved_to_front): (Vec<usize>, i32, bool) =
        if iPrevPicIdx < old_size && iPrevPicIdx >= new_size {
            // found, and beyond the new size: it becomes slot 0 and the rest shift up
            let mut order = Vec::with_capacity(new_size);
            order.push(iPrevPicIdx);
            order.extend(0..new_size - 1);
            (order, 0, true)
        } else {
            // either not found, or already inside the new size and staying put
            let cursor = if iPrevPicIdx < new_size {
                iPrevPicIdx as i32
            } else {
                0
            };
            ((0..new_size).collect(), cursor, false)
        };

    let Some(pool) = pCtx.pPicBuff.as_deref_mut() else {
        return ERR_INFO_INVALID_PARAM;
    };
    // The pictures no new index names are dropped here.
    drop(pool.slots.reorder_and_shrink(&order));
    pool.cursor = cursor;
    // Re-stamp slot identities after reorder/shrink so every surviving picture's
    // `pic_id()` (and `iPicBuffIdx` when moved) matches its post-reorder slot.
    pool.stamp_slots();

    // Every picture's reference graph is reset by initializing all slots to None.
    for id in pool.slots.ids().collect::<Vec<_>>() {
        if let Some(pic) = pool.slots.get_mut(id).as_deref_mut() {
            pic.pRefPic = [[None; 17]; LIST_A];
            if prev_moved_to_front {
                pic.iPicBuffIdx = id.index() as i32;
            }
        }
    }
    ResetPoolPictureFlags(pool);

    if prev_moved_to_front {
        // Re-derived, not carried: the picture moved, so its old id names another slot
        // now and would fault the generation check in a debug build.
        let front = pool.id(0);
        pCtx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(front);
    }
    ERR_NONE
}

/// The five per-picture fields `DecreasePicBuff` resets over the whole pool
/// (`decoder.cpp:240-246`). `IncreasePicBuff` only initializes newly appended slots.
fn ResetPoolPictureFlags(pool: &mut PicPool) {
    for id in pool.slots.ids().collect::<Vec<_>>() {
        if let Some(pic) = pool.slots.get_mut(id).as_deref_mut() {
            pic.bUsedAsRef = false;
            pic.bIsLongRef = false;
            pic.iRefCount = 0;
            pic.pSetUnRef = None;
            pic.bIsComplete = false;
            pic.bIsNonExisting = false;
        }
    }
}

/// Releases every picture the pool addresses, then the pool.
///
/// The reordering buffers are reset first, ahead of any early return: they outlive the
/// pool, so otherwise `sPictInfoList` keeps POCs and `iPicBuffIdx` values naming slots
/// of a pool that has been freed and rebuilt, and `EmitBufferedPicture` indexes the new
/// pool with the old picture's index. A pool rebuild inside one session
/// (`WelsFreeDynamicMemory`) comes through here too.
pub fn DestroyPicBuff(pCtx: &mut SWelsDecoderContext, pool: Option<Box<PicPool>>) {
    // The pair is destructured for disjointness alone.
    let SWelsDecoderContext {
        pPictReoderingStatus,
        pPictInfoList,
        ..
    } = &mut *pCtx;
    crate::decoder::decoder_core::ResetReorderingPictureBuffers(
        pPictReoderingStatus,
        pPictInfoList,
        false,
    );
    pCtx.last_output_pic = None;
    pCtx.sRefPic.pRefList = [[None; crate::decoder::decoder_context::MAX_DPB_COUNT]; LIST_A];
    pCtx.sRefPic.uiRefCount = [0; LIST_A];

    drop(pool);
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::{SDecodingParam, parse_only};

    #[test]
    fn test_picture_alignment_geometry() {
        let width = 320;
        let height = 240;
        let aligned_w = WELS_ALIGN(width + (PADDING_LENGTH << 1), PICTURE_RESOLUTION_ALIGNMENT);
        let aligned_h = WELS_ALIGN(height + (PADDING_LENGTH << 1), PICTURE_RESOLUTION_ALIGNMENT);

        assert_eq!(aligned_w, 384);
        assert_eq!(aligned_h, 320);
        assert_eq!(aligned_w % 32, 0);
        assert_eq!(aligned_h % 32, 0);
    }

    #[test]
    fn test_alloc_and_free_picture() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let mut pic = alloc_picture(false, 160, 120).expect("the picture allocates");
            let p_pic: &mut SPicture = &mut pic;
            assert_eq!(p_pic.iWidthInPixel, 160);
            assert_eq!(p_pic.iHeightInPixel, 120);
            assert!(!p_pic.data_ptr(0).is_null());

            // stride = WELS_ALIGN(160 + 64, 32) = 224, rows = WELS_ALIGN(120 + 64, 32)
            // = 192, so the luma allocation is 224*192 and the padded picture needs
            // 224*(120+64) — the alignment leaves eight spare rows, and `from_parts`
            // accepts that.
            assert_eq!(p_pic.linesize(0), 224);
            assert_eq!(p_pic.linesize(1), 112);
            assert_eq!(p_pic.plane(0).pad(), 32);
            assert_eq!(p_pic.plane(1).pad(), 16);
            assert_eq!(p_pic.plane(0).origin(), (1 + 224) * 32);
            assert_eq!(p_pic.plane(1).origin(), ((1 + 112) * 32) >> 1);
            assert_eq!(p_pic.plane(0).as_slice().len(), 224 * 192);
            assert_eq!(p_pic.plane(1).as_slice().len(), 112 * 96);
            // The 128 fill covers the whole allocation, corners included.
            assert!(p_pic.plane(0).as_slice().iter().all(|&b| b == 128));
            assert_eq!(p_pic.plane(0).at(-32, -32), 128);

            drop(pic);
        }
    }

    /// The `bParseOnly` arm: strides from the geometry, no sample memory, and a null
    /// `data_ptr`, which callers test with `.is_null()`.
    #[test]
    fn test_alloc_picture_parse_only_carries_strides_and_no_bytes() {
        let param = SDecodingParam {
            bParseOnly: true,
            ..Default::default()
        };
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let pCtx = &mut *ctx;
            assert!(
                parse_only(&pCtx.pParam),
                "the accessor reads the field the callee used to reach for itself"
            );
            let mut pic =
                alloc_picture(parse_only(&pCtx.pParam), 160, 120).expect("the picture allocates");
            let p_pic: &mut SPicture = &mut pic;
            assert_eq!(p_pic.linesize(0), 224);
            assert_eq!(p_pic.linesize(1), 112);
            assert_eq!(p_pic.linesize(2), 112);
            assert!(p_pic.plane(0).is_empty());
            assert!(p_pic.data_ptr(0).is_null());
            assert!(p_pic.data_ptr(1).is_null());
            assert!(p_pic.data_ptr(2).is_null());
            drop(pic);
        }
    }

    #[test]
    fn test_prefetch_pic_circular_scan() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let pCtx = &mut *ctx;
            let mut pool = CreatePicBuff(false, 4, 64, 64).expect("pool");

            // First prefetch gets index 1 (Pass 1 scan from iCurrentIdx + 1)
            let slot1 = pool.prefetch_free().expect("slot 1 is free");
            assert_eq!(slot1.index(), 1);
            assert_eq!(pool.cursor(), 1);

            // Mark pic1 as used as reference
            pool.slot_mut(slot1).unwrap().bUsedAsRef = true;

            // Second prefetch skips index 1, finds index 2
            let slot2 = pool.prefetch_free().expect("slot 2 is free");
            assert_eq!(slot2.index(), 2);
            assert_eq!(pool.cursor(), 2);

            DestroyPicBuff(pCtx, Some(pool));
        }
    }

    /// A reference list entry can name the picture being decoded — `pRefList[i]` is
    /// filled from a `ref_idx` the bitstream chooses — so it has to resolve to
    /// `RefSlot::Current`. `PoolRest::get` panics on the slot its split lends out, so
    /// answering out of the rest would turn a decodable stream into an abort.
    #[test]
    fn f42_a_reference_list_entry_naming_the_current_picture_resolves_not_panics() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        let mut pool = CreatePicBuff(false, 3, 64, 64).expect("pool");
        let (cur, other) = (pool.id(1), pool.id(2));

        {
            let (pCur, refs) = pool.cur_and_rest_mut(cur);
            let pCur = pCur.expect("the current slot holds a picture");

            // A reference resolution naming the current slot resolves: it neither
            // panics through `rest` nor answers `Empty`.
            assert!(
                matches!(refs.classify(Some(cur)), RefSlot::Current),
                "a list entry naming the slot the bracket holds is `Current`"
            );

            // Interleaved write-through-current and read-through-reference, as motion
            // compensation off a self-referencing list does. Each read resolves afresh.
            pCur.iFramePoc = 77;
            assert_eq!(
                refs.resolve(Some(cur), Some(pCur)).map(|p| p.iFramePoc),
                Some(77)
            );
            pCur.iFramePoc = 78;
            assert_eq!(
                refs.resolve(Some(cur), Some(pCur)).map(|p| p.iFramePoc),
                Some(78),
                "the reference answer is the caller's own borrow, so it cannot go stale"
            );

            // The ordinary case still goes through the rest, and is a different
            // picture.
            let pOther = refs
                .resolve(Some(other), Some(pCur))
                .expect("slot 2 holds a picture");
            assert_eq!(pOther.pic_id(), Some(other));
            assert_ne!(pOther.pic_id(), pCur.pic_id());
        }

        {
            DestroyPicBuff(&mut ctx, Some(pool));
        }
    }

    /// Destroying the pool resets the reordering buffers, because they outlive it: a
    /// pool rebuild inside one session (`WelsFreeDynamicMemory`) would otherwise index
    /// the new pool with the old one's `iPicBuffIdx`.
    #[test]
    fn destroying_the_pool_resets_the_reordering_buffers() {
        use crate::decoder::decoder_context::IMinInt32;

        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        // A decode's leavings: two buffered pictures naming pool slots 2 and 3.
        ctx.pPictReoderingStatus.iLargestBufferedPicIndex = 1;
        ctx.pPictReoderingStatus.iNumOfPicts = 2;
        ctx.pPictReoderingStatus.iOutputSeqNum = 3;
        ctx.pPictReoderingStatus.iPrevCoreSeqNum = 3;
        ctx.pPictInfoList[0].iPOC = 4;
        ctx.pPictInfoList[0].iPicBuffIdx = 2;
        ctx.pPictInfoList[1].iPOC = 8;
        ctx.pPictInfoList[1].iPicBuffIdx = 3;

        {
            let pool = CreatePicBuff(false, 4, 64, 64);
            assert!(pool.is_some());
            DestroyPicBuff(&mut ctx, pool);
        }

        // `fullReset = false`, so the loop covers `iLargestBufferedPicIndex + 1` entries
        // — the two that were written — and leaves the untouched tail alone.
        assert_eq!(ctx.pPictReoderingStatus.iNumOfPicts, 0);
        assert_eq!(ctx.pPictReoderingStatus.iLargestBufferedPicIndex, 0);
        assert_eq!(ctx.pPictReoderingStatus.iOutputSeqNum, 0);
        assert_eq!(ctx.pPictReoderingStatus.iPrevCoreSeqNum, IMinInt32);
        assert_eq!(ctx.pPictReoderingStatus.iMinPOC, IMinInt32);
        for i in 0..2 {
            assert_eq!(
                ctx.pPictInfoList[i].iPicBuffIdx, -1,
                "slot {i} still names the freed pool"
            );
            assert_eq!(ctx.pPictInfoList[i].iPOC, IMinInt32, "slot {i}");
        }
    }

    /// `same_picture`'s slot arm — two **pooled** pictures carrying one POC are still
    /// two references.
    #[test]
    fn pooled_pictures_are_identified_by_slot_not_by_poc() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let mut pool = CreatePicBuff(false, 2, 64, 64).expect("pool");
            let (id_a, id_b) = (pool.id(0), pool.id(1));

            assert_eq!(
                pool.slot(id_a).unwrap().pic_id(),
                Some(id_a),
                "a picture knows its slot"
            );
            assert_eq!(pool.slot(id_b).unwrap().pic_id(), Some(id_b));

            pool.slot_mut(id_a).unwrap().iFramePoc = 4;
            pool.slot_mut(id_b).unwrap().iFramePoc = 4; // duplicate POC, distinct slots
            assert_ne!(id_a, id_b, "two slots are two distinct handles");
            assert_ne!(
                pool.slot(id_a).unwrap().pic_id(),
                pool.slot(id_b).unwrap().pic_id()
            );

            // A picture outside the pool has no slot.
            let loose = SPicture::default();
            assert_eq!(loose.pic_id(), None);

            DestroyPicBuff(&mut ctx, Some(pool));
        }
    }

    /// Pass 2 and the cursor's exhausted state. With every slot held as a reference the
    /// scan finds nothing, and each failed call leaves the cursor one higher until it
    /// reaches `capacity` and stays there; a slot released behind the cursor is then
    /// only reachable by the wrap.
    #[test]
    fn prefetch_wraps_and_survives_an_exhausted_pool() {
        let param = SDecodingParam::default();
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;

        {
            let mut pool = CreatePicBuff(false, 3, 64, 64).expect("pool");
            assert_eq!(pool.capacity(), 3);

            // Every slot in use: the two passes both come up empty, and the cursor
            // climbs one per call and then stops at the capacity rather than past it.
            for i in 0..3 {
                let id = pool.id(i);
                pool.slot_mut(id).unwrap().bUsedAsRef = true;
            }
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 1);
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 2);
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 3);
            assert!(pool.prefetch_free().is_none());
            assert_eq!(pool.cursor(), 3, "an exhausted cursor stays at the bound");

            // Free slot 0 — behind the cursor, so only the wrap can reach it.
            let zero = pool.id(0);
            pool.slot_mut(zero).unwrap().bUsedAsRef = false;
            let got = pool.prefetch_free().expect("the wrap reaches slot 0");
            assert_eq!(got, pool.id(0));
            assert_eq!(pool.cursor(), 0);
            assert_eq!(
                pool.slot(got).unwrap().iPicBuffIdx,
                0,
                "the winner learns its slot"
            );

            DestroyPicBuff(&mut ctx, Some(pool));
        }
    }

    #[test]
    fn test_increase_pic_buff_preserves_old_slot_ref_count_and_flags() {
        let mut pool = CreatePicBuff(false, 3, 64, 64).expect("pool");
        assert_eq!(pool.capacity(), 3);

        // Pin slot 0 with iRefCount and bUsedAsRef
        let id0 = pool.id(0);
        let pic0 = pool.slot_mut(id0).unwrap();
        pic0.iRefCount = 2;
        pic0.bUsedAsRef = true;
        pic0.bIsLongRef = true;
        pic0.bIsComplete = true;

        // Increase pool from 3 to 5 slots
        let ret = IncreasePicBuff(&mut pool, false, 3, 64, 64, 5);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(pool.capacity(), 5);

        // Slot 0 must preserve its reference count, flags, and PicId
        let pic0_after = pool.slot(id0).unwrap();
        assert_eq!(pic0_after.pic_id(), Some(id0));
        assert_eq!(pic0_after.iRefCount, 2);
        assert!(pic0_after.bUsedAsRef);
        assert!(pic0_after.bIsLongRef);
        assert!(pic0_after.bIsComplete);

        // Newly added slots (3 and 4) must be initialized with their PicId, zero ref count, and false flags
        let id3 = pool.id(3);
        let pic3 = pool.slot(id3).unwrap();
        assert_eq!(pic3.pic_id(), Some(id3));
        assert_eq!(pic3.iRefCount, 0);
        assert!(!pic3.bUsedAsRef);
        assert!(!pic3.bIsLongRef);
        assert!(!pic3.bIsComplete);

        let id4 = pool.id(4);
        let pic4 = pool.slot(id4).unwrap();
        assert_eq!(pic4.pic_id(), Some(id4));
        assert_eq!(pic4.iRefCount, 0);
        assert!(!pic4.bUsedAsRef);
        assert!(!pic4.bIsLongRef);
        assert!(!pic4.bIsComplete);
    }

    #[test]
    fn test_decrease_pic_buff_restamps_pic_ids_and_buff_idx_on_reorder() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut pool = CreatePicBuff(false, 5, 64, 64).expect("pool");
        let id4 = pool.id(4);
        {
            let pic4 = pool.slot_mut(id4).unwrap();
            pic4.iFramePoc = 42;
            pic4.iPicBuffIdx = 4;
        }
        ctx.pPicBuff = Some(pool);
        ctx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(id4);
        ctx.last_output_pic = Some(crate::decoder::decoder_context::OutputPicRef {
            id: id4,
            dst: [0; 3],
            offsets: [0; 3],
        });

        // Shrink 5 -> 3: previous picture at slot 4 moves to slot 0, slots 0..2 shift to 1..3.
        let ret = DecreasePicBuff(&mut ctx, 5, 64, 64, 3);
        assert_eq!(ret, ERR_NONE);
        assert!(
            ctx.last_output_pic.is_none(),
            "DecreasePicBuff must invalidate cached last_output_pic handles"
        );

        let pool = ctx.pPicBuff.as_ref().unwrap();
        assert_eq!(pool.capacity(), 3);
        let front = pool.id(0);
        assert_eq!(
            ctx.pLastDecPicInfo.pPreviousDecodedPictureInDpb,
            Some(front)
        );
        for i in 0..3 {
            let id = pool.id(i);
            let pic = pool.slot(id).unwrap();
            assert_eq!(
                pic.pic_id(),
                Some(id),
                "slot {i} PicId must match its new slot"
            );
            assert_eq!(pic.iPicBuffIdx, i as i32, "slot {i} iPicBuffIdx must match");
        }
        assert_eq!(pool.slot(front).unwrap().iFramePoc, 42);
    }

    #[test]
    fn test_slice_ref_table_ignores_inactive_lists_with_stale_handles() {
        use crate::common::wels_common_defs::EWelsSliceType;

        // Simulate stale B-slice handles from a larger DPB (slot 7 > new pool capacity 3).
        let big_pool = CreatePicBuff(false, 8, 64, 64).expect("big pool");
        let stale_hi = big_pool.id(7);
        let stale_lo = big_pool.id(5);
        drop(big_pool);

        let mut small_pool = CreatePicBuff(false, 3, 64, 64).expect("small pool");
        let cur = small_pool.id(0);
        let valid_ref = small_pool.id(1);
        let (_cur_pic, refs) = small_pool.cur_and_rest_mut(cur);

        // I-slice: both lists may carry stale handles without dereferencing the pool.
        let mut stale_lists = [[None; 17]; LIST_A];
        stale_lists[0][0] = Some(stale_hi);
        stale_lists[1][0] = Some(stale_hi);
        stale_lists[1][1] = Some(stale_lo);
        let i_tbl = SliceRefTable::new(refs, &stale_lists, EWelsSliceType::I_SLICE, [1, 1]);
        assert!(matches!(i_tbl.classify_list(0, 0), RefSlot::Empty));
        assert!(matches!(i_tbl.classify_list(1, 0), RefSlot::Empty));

        // P-slice: resolves LIST_0[..uiRefCount[0]] only and ignores both LIST_1 and
        // any stale tail entries at or beyond `uiRefCount[0]`.
        let mut p_lists = [[None; 17]; LIST_A];
        p_lists[0][0] = Some(valid_ref);
        p_lists[0][1] = Some(stale_lo);
        p_lists[1][0] = Some(stale_hi);
        let p_tbl = SliceRefTable::new(refs, &p_lists, EWelsSliceType::P_SLICE, [1, 1]);
        assert!(matches!(p_tbl.classify_list(0, 0), RefSlot::Other(_)));
        assert!(matches!(p_tbl.classify_list(0, 1), RefSlot::Empty));
        assert!(matches!(p_tbl.classify_list(1, 0), RefSlot::Empty));

        // B-slice: resolves both active prefixes and ignores stale tail entries beyond
        // each list's header `uiRefCount`.
        let mut b_lists = [[None; 17]; LIST_A];
        b_lists[0][0] = Some(valid_ref);
        b_lists[0][1] = Some(stale_lo);
        b_lists[1][0] = Some(valid_ref);
        b_lists[1][1] = Some(stale_hi);
        let b_tbl = SliceRefTable::new(refs, &b_lists, EWelsSliceType::B_SLICE, [1, 1]);
        assert!(matches!(b_tbl.classify_list(0, 0), RefSlot::Other(_)));
        assert!(matches!(b_tbl.classify_list(0, 1), RefSlot::Empty));
        assert!(matches!(b_tbl.classify_list(1, 0), RefSlot::Other(_)));
        assert!(matches!(b_tbl.classify_list(1, 1), RefSlot::Empty));
    }

    #[test]
    fn test_decrease_and_destroy_pic_buff_clear_ref_lists() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        let pool = CreatePicBuff(false, 8, 64, 64).expect("pool");
        let id7 = pool.id(7);
        ctx.sRefPic.pRefList[0][0] = Some(id7);
        ctx.sRefPic.pRefList[1][0] = Some(id7);
        ctx.sRefPic.uiRefCount = [1, 1];
        ctx.pPicBuff = Some(pool);

        assert_eq!(DecreasePicBuff(&mut ctx, 8, 64, 64, 3), ERR_NONE);
        assert!(ctx.sRefPic.pRefList[0].iter().all(Option::is_none));
        assert!(ctx.sRefPic.pRefList[1].iter().all(Option::is_none));
        assert_eq!(ctx.sRefPic.uiRefCount, [0, 0]);

        let id2 = ctx.pPicBuff.as_ref().unwrap().id(2);
        ctx.sRefPic.pRefList[0][0] = Some(id2);
        ctx.sRefPic.pRefList[1][0] = Some(id2);
        ctx.sRefPic.uiRefCount = [1, 1];
        let pool = ctx.pPicBuff.take();
        DestroyPicBuff(&mut ctx, pool);
        assert!(ctx.sRefPic.pRefList[0].iter().all(Option::is_none));
        assert!(ctx.sRefPic.pRefList[1].iter().all(Option::is_none));
        assert_eq!(ctx.sRefPic.uiRefCount, [0, 0]);
    }
}
