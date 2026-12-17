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
//! The pre-allocated progressive picture pool ([`ProgressivePicPool`]) and
//! frontend DPB metadata entries ([`DpbEntry`]) for the H.264 / AVC decoder.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

use std::sync::Arc;

use crate::decoder::decoder_context::MAX_DPB_COUNT;
use crate::decoder::progressive_pic::{PicReader, PicWriter, ProgressivePic};

// ============================================================================
// Constants & Geometry Macro Definitions
// ============================================================================

/// Pixel boundary alignment applied to frame buffer width and height dimensions.
pub const PICTURE_RESOLUTION_ALIGNMENT: i32 = 32;

/// Perimeter reference extension padding in pixels around all 4 edges.
pub const PADDING_LENGTH: i32 = 32;

// ============================================================================
// Progressive Picture Pool & DPB Entry
// ============================================================================

/// Progressive picture pool backed by `Arc<ProgressivePic>` slots, allowing
/// `PicWriter` / `PicReader` recycling whenever `Arc::strong_count == 1`.
#[derive(Debug)]
pub struct ProgressivePicPool {
    slots: Vec<Arc<ProgressivePic>>,
    cursor: usize,
    width_px: i32,
    height_px: i32,
    parse_only: bool,
    next_frame_id: u64,
}

impl ProgressivePicPool {
    /// Allocates `capacity` progressive pictures (empty planes when `parse_only`).
    pub fn try_new(
        parse_only: bool,
        capacity: usize,
        width_px: i32,
        height_px: i32,
    ) -> Option<Self> {
        if capacity == 0 {
            return None;
        }
        let mut slots = Vec::new();
        slots.try_reserve_exact(capacity).ok()?;
        for _ in 0..capacity {
            slots.push(ProgressivePic::try_new_with_mode(
                width_px, height_px, parse_only,
            )?);
        }
        Some(Self {
            slots,
            cursor: 0,
            width_px,
            height_px,
            parse_only,
            next_frame_id: 1,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Allocates a monotonic non-zero frame identifier for a decoded/gap frame.
    #[inline]
    pub fn alloc_frame_id(&mut self) -> u64 {
        let id = self.next_frame_id;
        self.next_frame_id = self.next_frame_id.wrapping_add(1);
        if self.next_frame_id == 0 {
            self.next_frame_id = 1;
        }
        id
    }

    #[inline]
    pub fn next_frame_id(&self) -> u64 {
        self.next_frame_id
    }

    #[inline]
    pub fn set_next_frame_id(&mut self, id: u64) {
        self.next_frame_id = id.max(1);
    }

    /// Round-robin scans from `cursor` for an unpinned slot (`strong_count == 1`),
    /// resets it for the next frame, and returns `(PicWriter, PicReader)`.
    pub fn acquire(&mut self, inline: bool) -> Option<(PicWriter, PicReader)> {
        let len = self.slots.len();
        if len == 0 {
            return None;
        }
        let start = self.cursor % len;
        for offset in 0..len {
            let idx = (start + offset) % len;
            if Arc::strong_count(&self.slots[idx]) == 1 {
                let frame_id = self.alloc_frame_id();
                let pair = ProgressivePic::open(&mut self.slots[idx], frame_id, inline)?;
                self.cursor = (idx + 1) % len;
                return Some(pair);
            }
        }
        None
    }

    /// Allocates a standalone picture outside the fixed slot ring when all pooled
    /// slots are temporarily pinned (e.g., buffered in `ReorderQueue` during a
    /// multi-AU call). Dropping the returned handles frees the picture automatically.
    pub fn alloc_detached(&mut self, inline: bool) -> Option<(PicWriter, PicReader)> {
        let mut pic =
            ProgressivePic::try_new_with_mode(self.width_px, self.height_px, self.parse_only)?;
        let frame_id = self.alloc_frame_id();
        ProgressivePic::open(&mut pic, frame_id, inline)
    }

    /// Expands the pool to `new_capacity` without invalidating existing slots.
    pub fn grow(&mut self, new_capacity: usize) -> bool {
        if new_capacity <= self.slots.len() {
            return true;
        }
        let add = new_capacity - self.slots.len();
        let mut extra = Vec::new();
        if extra.try_reserve_exact(add).is_err() {
            return false;
        }
        for _ in 0..add {
            let Some(pic) =
                ProgressivePic::try_new_with_mode(self.width_px, self.height_px, self.parse_only)
            else {
                return false;
            };
            extra.push(pic);
        }
        self.slots.extend(extra);
        true
    }

    /// Shrinks the pool to `new_capacity.max(1)` while letting external
    /// `PicReader`s keep their `Arc` handles alive until dropped.
    ///
    /// Free slots (`Arc::strong_count == 1`) are partitioned to the front
    /// before truncation, and any remaining pinned slots inside the kept prefix
    /// are replaced with fresh allocations so all `target` slots are free.
    pub fn shrink(&mut self, new_capacity: usize) -> bool {
        let target = new_capacity.max(1);
        let mut free_slots = Vec::new();
        let mut pinned_slots = Vec::new();
        for slot in self.slots.drain(..) {
            if Arc::strong_count(&slot) == 1 {
                free_slots.push(slot);
            } else {
                pinned_slots.push(slot);
            }
        }
        free_slots.extend(pinned_slots);
        free_slots.truncate(target);
        for slot in &mut free_slots {
            if Arc::strong_count(slot) > 1 {
                let Some(fresh) = ProgressivePic::try_new_with_mode(
                    self.width_px,
                    self.height_px,
                    self.parse_only,
                ) else {
                    self.slots = free_slots;
                    self.cursor = 0;
                    return false;
                };
                *slot = fresh;
            }
        }
        self.slots = free_slots;
        self.cursor = 0;
        true
    }
}

/// Frontend-owned DPB metadata entry wrapping an immutable [`PicReader`].
#[derive(Clone, Debug)]
pub struct DpbEntry {
    pub pic: PicReader,
    pub frame_id: u64,
    pub frame_num: i32,
    pub frame_wrap_num: i32,
    pub frame_poc: i32,
    pub is_long_ref: bool,
    pub long_term_frame_idx: i32,
    pub long_term_pic_num: u32,
    pub is_complete: bool,
    pub is_non_existing: bool,
    pub idr_flag: bool,
    pub quality_id: u8,
    pub sps_id: i32,
    pub timestamp: u64,
    pub mb_num: i32,
    pub ref_list_l0_pocs: [Option<i32>; MAX_DPB_COUNT],
}

impl DpbEntry {
    /// Creates a DPB entry initialized from `pic`'s frame id and geometry.
    pub fn from_reader(pic: PicReader) -> Self {
        let frame_id = pic.frame_id();
        let mb_num = pic.pic().mb_dims().count() as i32;
        Self {
            pic,
            frame_id,
            frame_num: -1,
            frame_wrap_num: -1,
            frame_poc: 0,
            is_long_ref: false,
            long_term_frame_idx: -1,
            long_term_pic_num: 0,
            is_complete: false,
            is_non_existing: false,
            idr_flag: false,
            quality_id: 0xFF,
            sps_id: -1,
            timestamp: 0,
            mb_num,
            ref_list_l0_pocs: [None; MAX_DPB_COUNT],
        }
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::macros::WELS_ALIGN;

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
}

#[cfg(test)]
mod miri_tests {
    use super::*;

    #[test]
    fn progressive_pool_acquire_pin_recycle_grow_shrink_and_parse_only() {
        let mut pool = ProgressivePicPool::try_new(false, 2, 32, 32).expect("pool");
        assert_eq!(pool.capacity(), 2);
        assert_eq!((pool.width_px, pool.height_px), (32, 32));
        assert!(!pool.parse_only);
        assert!(ProgressivePicPool::try_new(false, 0, 32, 32).is_none());

        let (w1, r1) = pool.acquire(true).expect("slot 0");
        assert_eq!(r1.frame_id(), 1);
        let r1_addr = std::ptr::from_ref(r1.pic()).addr();
        w1.finish();

        // While `r1` is pinned, acquire wraps past slot 0 and picks slot 1.
        let (w2, r2) = pool.acquire(true).expect("slot 1");
        assert_eq!(r2.frame_id(), 2);
        assert_ne!(std::ptr::from_ref(r2.pic()).addr(), r1_addr);
        w2.finish();

        // Both slots pinned: acquire returns None.
        assert!(pool.acquire(true).is_none());

        // Growing the pool adds free slots while preserving existing pinned handles.
        assert!(pool.grow(4));
        assert_eq!(pool.capacity(), 4);
        let (w3, r3) = pool.acquire(true).expect("slot 2");
        assert_eq!(r3.frame_id(), 3);
        w3.finish();

        let entry = DpbEntry::from_reader(r3.clone());
        assert_eq!(entry.frame_id, 3);
        assert_eq!(
            (entry.pic.width_px(), entry.pic.height_px(), entry.mb_num),
            (32, 32, 4)
        );

        // Exhaust slot 3 too, verify exhaustion, then drop `r1` so slot 0 recycles cleanly.
        let (w3b, _r3b) = pool.acquire(true).expect("slot 3");
        assert_eq!(_r3b.frame_id(), 4);
        w3b.finish();
        assert!(pool.acquire(true).is_none());

        drop(r1);
        let (w4, r4) = pool.acquire(true).expect("recycle slot 0");
        assert_eq!(r4.frame_id(), 5);
        assert_eq!(std::ptr::from_ref(r4.pic()).addr(), r1_addr);
        w4.finish();

        // Shrinking below `r3`'s index keeps pinned readers (`r2`, `r3`, `_r3b`, `r4`)
        // valid and readable while replacing any pinned slots so the new sequence
        // always has `target` free slots for acquiring.
        assert!(pool.shrink(2));
        assert_eq!(pool.capacity(), 2);
        assert!(r2.is_finalized());
        assert!(r3.is_finalized());
        assert_eq!(r3.frame_id(), 3);
        assert_eq!(entry.pic.width_px(), 32);
        let (w5, _r5) = pool.acquire(true).expect("post-shrink slot 0");
        w5.finish();
        let (w6, _r6) = pool.acquire(true).expect("post-shrink slot 1");
        w6.finish();
        assert!(pool.acquire(true).is_none());

        let mut parse_pool = ProgressivePicPool::try_new(true, 1, 32, 32).expect("parse pool");
        assert!(parse_pool.parse_only);
        let (pw, pr) = parse_pool.acquire(true).expect("parse slot");
        assert!(!pr.has_planes());
        pw.finish();
        assert!(pr.finalized_origin_ptr(0).is_none());

        // When the pool is full, `alloc_detached` allocates an independent picture
        // with monotonic `frame_id` without modifying `pool.capacity()` or pooled slots.
        assert!(pool.acquire(true).is_none());
        let cap_before = pool.capacity();
        let (dw, dr) = pool
            .alloc_detached(true)
            .expect("detached alloc when pool is full");
        assert_eq!(pool.capacity(), cap_before);
        assert!(dr.frame_id() > _r6.frame_id());
        assert!(!dr.same_pic(&r2) && !dr.same_pic(&r3) && !dr.same_pic(&r4));
        dw.finish();
        assert!(dr.is_finalized());
        assert!(pool.acquire(true).is_none());
    }
}
