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
//! The lazy progressive picture pool ([`ProgressivePicPool`]) and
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

/// Reason [`ProgressivePicPool::acquire`] could not return a picture slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AcquireError {
    /// Every slot up to `max_capacity` is currently pinned by an external handle.
    Full,
    /// Allocating a new backing picture while below `max_capacity` failed.
    OutOfMemory,
}

/// Progressive picture pool backed by lazily allocated `Arc<ProgressivePic>`
/// slots, recycling `PicWriter` / `PicReader` in LIFO reclaim order (with ties
/// between slots unpinned in the same check broken by acquire order) whenever
/// `Arc::strong_count == 1`.
#[derive(Debug)]
pub struct ProgressivePicPool {
    /// Lazily allocated backing slots (`slots.len() <= max_capacity`).
    slots: Vec<Arc<ProgressivePic>>,
    /// Indices into `slots` that were pinned (`strong_count > 1`) when last
    /// checked, maintained in acquire order (oldest first, newest last) so that
    /// when multiple slots become free between two `acquire()` calls, the more
    /// recently acquired one lands on top of `free`.
    pinned: Vec<usize>,
    /// LIFO stack of indices into `slots` known to be free (`strong_count == 1`).
    /// The top (`free.last()`) is the most recently reclaimed slot.
    free: Vec<usize>,
    /// Logical maximum slot capacity (reported by [`Self::capacity`]).
    max_capacity: usize,
    width_px: i32,
    height_px: i32,
    parse_only: bool,
    next_frame_id: u64,
}

impl ProgressivePicPool {
    /// Creates a lazy pool with logical capacity `capacity`, eagerly allocating
    /// only the first slot (empty planes when `parse_only`) to validate
    /// geometry and reserve the initial buffer.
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
        let mut pinned = Vec::new();
        pinned.try_reserve_exact(capacity).ok()?;
        let mut free = Vec::new();
        free.try_reserve_exact(capacity).ok()?;

        let first = ProgressivePic::try_new_with_mode(width_px, height_px, parse_only)?;
        slots.push(first);
        free.push(0);

        Some(Self {
            slots,
            pinned,
            free,
            max_capacity: capacity,
            width_px,
            height_px,
            parse_only,
            next_frame_id: 1,
        })
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.max_capacity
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

    /// Moves any pinned slots whose external readers have all dropped
    /// (`strong_count == 1`) onto the top of the LIFO `free` stack.
    fn reclaim_free(&mut self) {
        let slots = &self.slots;
        let free = &mut self.free;
        self.pinned.retain(|&idx| {
            if Arc::strong_count(&slots[idx]) == 1 {
                free.push(idx);
                false
            } else {
                true
            }
        });
    }

    /// Reclaims any newly unpinned slots (`strong_count == 1`), pops the most
    /// recently reclaimed slot in LIFO order (or lazily allocates a new slot while
    /// below `max_capacity`), resets it for the next frame, and returns
    /// `(PicWriter, PicReader)`.
    pub fn acquire(&mut self, inline: bool) -> Result<(PicWriter, PicReader), AcquireError> {
        self.reclaim_free();
        if let Some(idx) = self.free.pop() {
            let frame_id = self.alloc_frame_id();
            let Some(pair) = ProgressivePic::open(&mut self.slots[idx], frame_id, inline) else {
                self.free.push(idx);
                return Err(AcquireError::Full);
            };
            self.pinned.push(idx);
            return Ok(pair);
        }
        if self.slots.len() < self.max_capacity {
            let mut pic =
                ProgressivePic::try_new_with_mode(self.width_px, self.height_px, self.parse_only)
                    .ok_or(AcquireError::OutOfMemory)?;
            let frame_id = self.alloc_frame_id();
            let pair = ProgressivePic::open(&mut pic, frame_id, inline)
                .ok_or(AcquireError::OutOfMemory)?;
            let idx = self.slots.len();
            self.slots.push(pic);
            self.pinned.push(idx);
            return Ok(pair);
        }
        Err(AcquireError::Full)
    }

    /// Allocates a standalone picture outside the lazy slot pool when all pooled
    /// slots are temporarily pinned (e.g., buffered in `ReorderQueue` during a
    /// multi-AU call). Dropping the returned handles frees the picture automatically.
    pub fn alloc_detached(&mut self, inline: bool) -> Option<(PicWriter, PicReader)> {
        let mut pic =
            ProgressivePic::try_new_with_mode(self.width_px, self.height_px, self.parse_only)?;
        let frame_id = self.alloc_frame_id();
        ProgressivePic::open(&mut pic, frame_id, inline)
    }

    /// Expands the pool's logical capacity to `new_capacity` without eagerly
    /// allocating new backing pictures or invalidating existing slots.
    pub fn grow(&mut self, new_capacity: usize) -> bool {
        if new_capacity <= self.max_capacity {
            return true;
        }
        if self
            .slots
            .try_reserve(new_capacity - self.slots.len())
            .is_err()
            || self
                .pinned
                .try_reserve(new_capacity - self.pinned.len())
                .is_err()
            || self
                .free
                .try_reserve(new_capacity - self.free.len())
                .is_err()
        {
            return false;
        }
        self.max_capacity = new_capacity;
        true
    }

    /// Shrinks the pool to `new_capacity.max(1).min(self.max_capacity)` while
    /// letting external `PicReader`s keep their `Arc` handles alive until dropped.
    ///
    /// Retains up to `target` most-recently-reclaimed slots in LIFO order and
    /// releases pinned or excess free slots so the new sequence can acquire up
    /// to `target` fresh slots (reusing retained free slots first and lazily
    /// allocating any shortfall).
    pub fn shrink(&mut self, new_capacity: usize) -> bool {
        let target = new_capacity.max(1).min(self.max_capacity);
        self.reclaim_free();
        let mut old_slots: Vec<Option<Arc<ProgressivePic>>> = Vec::new();
        if old_slots.try_reserve_exact(self.slots.len()).is_err() {
            return false;
        }
        old_slots.extend(self.slots.drain(..).map(Some));
        let keep_start = self.free.len().saturating_sub(target);
        for &old_idx in &self.free[keep_start..] {
            if let Some(pic) = old_slots[old_idx].take() {
                self.slots.push(pic);
            }
        }
        self.pinned.clear();
        self.free.clear();
        self.free.extend(0..self.slots.len());
        self.max_capacity = target;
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
        assert_eq!(pool.slots.len(), 1);
        assert_eq!((pool.width_px, pool.height_px), (32, 32));
        assert!(!pool.parse_only);
        assert!(ProgressivePicPool::try_new(false, 0, 32, 32).is_none());

        let (w1, r1) = pool.acquire(true).expect("slot 0");
        assert_eq!(r1.frame_id(), 1);
        assert_eq!(pool.slots.len(), 1);
        let r1_addr = std::ptr::from_ref(r1.pic()).addr();
        w1.finish();

        // While `r1` is pinned, acquire lazily allocates slot 1.
        let (w2, r2) = pool.acquire(true).expect("slot 1");
        assert_eq!(r2.frame_id(), 2);
        assert_eq!(pool.slots.len(), 2);
        assert_ne!(std::ptr::from_ref(r2.pic()).addr(), r1_addr);
        w2.finish();

        // Both slots pinned: acquire returns `AcquireError::Full`.
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));

        // Growing expands logical capacity lazily without preallocating slots.
        assert!(pool.grow(4));
        assert_eq!(pool.capacity(), 4);
        assert_eq!(pool.slots.len(), 2);
        let (w3, r3) = pool.acquire(true).expect("slot 2");
        assert_eq!(r3.frame_id(), 3);
        assert_eq!(pool.slots.len(), 3);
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
        assert_eq!(pool.slots.len(), 4);
        w3b.finish();
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));

        drop(r1);
        let (w4, r4) = pool.acquire(true).expect("recycle slot 0");
        assert_eq!(r4.frame_id(), 5);
        assert_eq!(pool.slots.len(), 4);
        assert_eq!(std::ptr::from_ref(r4.pic()).addr(), r1_addr);
        w4.finish();

        // Shrinking when all 4 slots are pinned (`r2`, `r3`, `_r3b`, `r4`) keeps those
        // external readers valid and readable, drops the pool's pinned refs, and lets
        // the new sequence lazily allocate up to `target`.
        assert!(pool.shrink(2));
        assert_eq!(pool.capacity(), 2);
        assert_eq!(pool.slots.len(), 0);
        assert!(r2.is_finalized());
        assert!(r3.is_finalized());
        assert_eq!(r3.frame_id(), 3);
        assert_eq!(entry.pic.width_px(), 32);
        let (w5, _r5) = pool.acquire(true).expect("post-shrink slot 0");
        assert_eq!(pool.slots.len(), 1);
        w5.finish();
        let (w6, _r6) = pool.acquire(true).expect("post-shrink slot 1");
        assert_eq!(pool.slots.len(), 2);
        w6.finish();
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));

        let mut parse_pool = ProgressivePicPool::try_new(true, 1, 32, 32).expect("parse pool");
        assert!(parse_pool.parse_only);
        let (pw, pr) = parse_pool.acquire(true).expect("parse slot");
        assert!(!pr.has_planes());
        pw.finish();
        assert!(pr.finalized_origin_ptr(0).is_none());

        // When the pool is full, `alloc_detached` allocates an independent picture
        // with monotonic `frame_id` without modifying `pool.capacity()` or pooled slots.
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));
        let cap_before = pool.capacity();
        let (dw, dr) = pool
            .alloc_detached(true)
            .expect("detached alloc when pool is full");
        assert_eq!(pool.capacity(), cap_before);
        assert!(dr.frame_id() > _r6.frame_id());
        assert!(!dr.same_pic(&r2) && !dr.same_pic(&r3) && !dr.same_pic(&r4));
        dw.finish();
        assert!(dr.is_finalized());
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));
    }

    #[test]
    fn progressive_pool_lifo_reuse_and_lazy_cap() {
        let mut pool = ProgressivePicPool::try_new(false, 6, 32, 32).expect("pool");
        assert_eq!(pool.capacity(), 6);
        assert_eq!(pool.slots.len(), 1);

        let (w0, r0) = pool.acquire(true).expect("slot 0");
        w0.finish();
        let (w1, r1) = pool.acquire(true).expect("slot 1");
        w1.finish();
        let (w2, r2) = pool.acquire(true).expect("slot 2");
        w2.finish();
        assert_eq!(pool.slots.len(), 3);

        let addr0 = std::ptr::from_ref(r0.pic()).addr();
        let addr1 = std::ptr::from_ref(r1.pic()).addr();
        let addr2 = std::ptr::from_ref(r2.pic()).addr();
        assert_ne!(addr0, addr1);
        assert_ne!(addr1, addr2);
        assert_ne!(addr0, addr2);

        // Drop `r0` and `r1` together; the more recently acquired `r1` lands on top
        // of `free` and is reused first while `r0` remains free without extra allocs.
        drop(r0);
        drop(r1);
        let (w3, r3) = pool.acquire(true).expect("reuse r1");
        w3.finish();
        assert_eq!(std::ptr::from_ref(r3.pic()).addr(), addr1);
        assert_eq!(pool.slots.len(), 3);

        // Drop `r2` while `addr0` is still sitting in `free`: LIFO picks `addr2` next.
        drop(r2);
        let (w4, r4) = pool.acquire(true).expect("reuse r2 (LIFO)");
        w4.finish();
        assert_eq!(std::ptr::from_ref(r4.pic()).addr(), addr2);
        assert_eq!(pool.slots.len(), 3);

        // Dropping `r3` then `r4` with `addr0` already in `free` gives LIFO stack
        // bottom-to-top `[addr0, addr1, addr2]`.
        drop(r3);
        drop(r4);
        assert!(pool.shrink(2));
        assert_eq!(pool.capacity(), 2);
        assert_eq!(pool.slots.len(), 2);

        // `shrink(2)` retained the 2 most-recently-freed slots (`addr1`, `addr2`) in
        // LIFO order (`addr2` popped first, then `addr1`) and dropped oldest `addr0`.
        let (w5, r5) = pool.acquire(true).expect("post-shrink newest");
        w5.finish();
        assert_eq!(std::ptr::from_ref(r5.pic()).addr(), addr2);

        let (w6, r6) = pool.acquire(true).expect("post-shrink second newest");
        w6.finish();
        assert_eq!(std::ptr::from_ref(r6.pic()).addr(), addr1);
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));
    }

    #[test]
    fn progressive_pool_acquire_distinguishes_oom_from_full() {
        let mut pool = ProgressivePicPool::try_new(false, 2, 32, 32).expect("pool");
        let (w0, r0) = pool.acquire(true).expect("slot 0");
        w0.finish();
        assert_eq!(pool.slots.len(), 1);

        // Force lazy allocation of slot 1 to fail in `try_new_with_mode` without
        // exhausting process memory.
        let saved_width = pool.width_px;
        let saved_frame_id = pool.next_frame_id();
        pool.width_px = 0;
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::OutOfMemory));
        assert_eq!(pool.slots.len(), 1);
        assert_eq!(pool.next_frame_id(), saved_frame_id);

        // Reclaiming slot 0 still succeeds without allocating.
        drop(r0);
        let (w0b, _r0b) = pool.acquire(true).expect("recycle slot 0");
        w0b.finish();
        assert_eq!(pool.slots.len(), 1);

        // Restoring allocation fills capacity and then reports `Full`.
        pool.width_px = saved_width;
        let (w1, _r1) = pool.acquire(true).expect("slot 1");
        w1.finish();
        assert_eq!(pool.slots.len(), 2);
        assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));
    }
}
