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

//! Safe `#![forbid(unsafe_code)]` row-published picture synchronization layer
//! ([`RowSplit`]) built on top of inline [`FrontierBuf`] fields.
//!
//! All interior-mutability `unsafe` lives inside the small domain-agnostic
//! [`crate::decoder::frontier_buf`] primitive (`FrontierBuf<T>`,
//! `FrontierWriteCap<T>`, `FrontierCache<T>`). This module adds row/margin
//! layout arithmetic ([`RowLayout`]), blocking waiter synchronization
//! ([`RowProgress`] with Dekker `SeqCst` wakeup avoidance and `FAILED`/`FINISHED`
//! tracking), and drop-time failure propagation ([`RefFailed`]) entirely in safe
//! Rust, so any row-accounting bug panics cleanly instead of causing aliasing UB.

#![forbid(unsafe_code)]

use std::cell::Cell;
use std::fmt;
use std::sync::atomic::{AtomicUsize, Ordering, fence};
use std::sync::{Arc, Condvar, Mutex};

use crate::decoder::frontier_buf::{FrontierBuf, FrontierCache, FrontierWriteCap};

/// High bit in [`RowProgress::state`] encoding that the owning writer aborted
/// or panicked before finishing.
const FAILED_BIT: usize = 1usize << (usize::BITS - 1);
/// Second-highest bit in [`RowProgress::state`] encoding that `finish()`
/// completed cleanly. Separating this from the row count ensures readers cannot
/// observe completion before `finish()` consumes the writer.
const FINISHED_BIT: usize = 1usize << (usize::BITS - 2);
const ROW_MASK: usize = !(FAILED_BIT | FINISHED_BIT);

/// Error returned when a producer aborted or panicked before publishing the
/// requested rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RefFailed;

impl fmt::Display for RefFailed {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("referenced picture failed before publishing required rows")
    }
}

impl std::error::Error for RefFailed {}

/// Monotonic row-publication barrier shared between one writer and any number
/// of reader handles.
#[repr(align(64))]
struct RowProgress {
    state: AtomicUsize,
    waiters: AtomicUsize,
    lock: Mutex<()>,
    cvar: Condvar,
}

struct WaiterGuard<'a>(&'a AtomicUsize);

impl<'a> WaiterGuard<'a> {
    #[inline]
    fn new(waiters: &'a AtomicUsize) -> Self {
        waiters.fetch_add(1, Ordering::Relaxed);
        Self(waiters)
    }
}

impl Drop for WaiterGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

impl RowProgress {
    fn new() -> Self {
        Self {
            state: AtomicUsize::new(0),
            waiters: AtomicUsize::new(0),
            lock: Mutex::new(()),
            cvar: Condvar::new(),
        }
    }

    fn reset(&mut self) {
        *self.state.get_mut() = 0;
        *self.waiters.get_mut() = 0;
    }

    #[inline(always)]
    fn load_raw(&self) -> usize {
        self.state.load(Ordering::Acquire)
    }

    #[inline]
    fn publish(&self, new_p: usize) {
        debug_assert!((new_p & !ROW_MASK) == 0);
        self.state.store(new_p, Ordering::Release);
        fence(Ordering::SeqCst);
        if self.waiters.load(Ordering::Relaxed) > 0 {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cvar.notify_all();
        }
    }

    #[inline]
    fn finish(&self, total_rows: usize, inline: bool) {
        debug_assert!((total_rows & !ROW_MASK) == 0);
        self.state
            .store(FINISHED_BIT | total_rows, Ordering::Release);
        if !inline {
            fence(Ordering::SeqCst);
            if self.waiters.load(Ordering::Relaxed) > 0 {
                let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.cvar.notify_all();
            }
        } else {
            debug_assert_eq!(
                self.waiters.load(Ordering::Relaxed),
                0,
                "inline RowSplitWriter::finish called with active waiters"
            );
        }
    }

    fn fail(&self, published_rows: usize, inline: bool) {
        self.state
            .store(FAILED_BIT | (published_rows & ROW_MASK), Ordering::Release);
        if !inline {
            let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
            self.cvar.notify_all();
        } else {
            fence(Ordering::SeqCst);
            if self.waiters.load(Ordering::Relaxed) > 0 {
                let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
                self.cvar.notify_all();
            }
            if !std::thread::panicking() {
                debug_assert_eq!(
                    self.waiters.load(Ordering::Relaxed),
                    0,
                    "inline RowSplitWriter::fail called with active waiters"
                );
            }
        }
    }

    #[inline(always)]
    fn wait_rows(&self, needed_rows: usize, total_rows: usize) -> Result<usize, RefFailed> {
        assert!(
            needed_rows <= total_rows,
            "requested {needed_rows} rows out of {total_rows}"
        );
        let s = self.state.load(Ordering::Acquire);
        if (s & FAILED_BIT) != 0 {
            return Err(RefFailed);
        }
        let rows = s & ROW_MASK;
        if rows >= needed_rows {
            return Ok(rows);
        }
        self.wait_rows_slow(needed_rows)
    }

    #[inline(always)]
    fn wait_finished(&self) -> Result<(), RefFailed> {
        let s = self.state.load(Ordering::Acquire);
        if (s & FAILED_BIT) != 0 {
            return Err(RefFailed);
        }
        if (s & FINISHED_BIT) != 0 {
            return Ok(());
        }
        self.wait_finished_slow()
    }

    #[cold]
    #[inline(never)]
    fn wait_rows_slow(&self, needed_rows: usize) -> Result<usize, RefFailed> {
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let _waiter = WaiterGuard::new(&self.waiters);
        // Pair symmetrically with `publish` / `finish`'s `fence(SeqCst)` so
        // neither side can miss the other's store under weak memory ordering or
        // TCG emulation.
        fence(Ordering::SeqCst);
        loop {
            let s = self.state.load(Ordering::Acquire);
            if (s & FAILED_BIT) != 0 {
                return Err(RefFailed);
            }
            let rows = s & ROW_MASK;
            if rows >= needed_rows {
                return Ok(rows);
            }
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }

    #[cold]
    #[inline(never)]
    fn wait_finished_slow(&self) -> Result<(), RefFailed> {
        let mut g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let _waiter = WaiterGuard::new(&self.waiters);
        fence(Ordering::SeqCst);
        loop {
            let s = self.state.load(Ordering::Acquire);
            if (s & FAILED_BIT) != 0 {
                return Err(RefFailed);
            }
            if (s & FINISHED_BIT) != 0 {
                return Ok(());
            }
            g = self.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// Linear element-frontier mapping for a [`FrontierBuf<T>`].
///
/// Row `0` sits after `top_margin` elements, and each logical row advances the
/// published split boundary by `elems_per_row`. When `published_rows == 0`, the
/// boundary is `0` (granting exclusive tail ownership over top margins/padding);
/// when `published_rows >= total_rows`, the boundary is `len` (covering trailing
/// bottom margins/padding).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowLayout {
    pub top_margin: usize,
    pub elems_per_row: usize,
}

impl RowLayout {
    #[inline(always)]
    pub fn split_elem(&self, published_rows: usize, total_rows: usize, len: usize) -> usize {
        if len == 0 || published_rows == 0 {
            0
        } else if published_rows < total_rows {
            let idx = self.top_margin + published_rows * self.elems_per_row;
            debug_assert!(idx <= len);
            idx
        } else {
            len
        }
    }
}

/// Initialization parameters for one plane buffer inside [`RowSplit::try_new_split`].
#[derive(Debug, Clone, Copy)]
pub struct PlaneSpecInit<P> {
    pub len: usize,
    pub layout: RowLayout,
    pub fill: P,
}

#[cold]
#[inline(never)]
#[track_caller]
fn panic_tail_oob(idx: usize, start: usize, len: usize) -> ! {
    panic!("mb_xy {idx} outside unpublished tail [{start}..{len})");
}

#[inline(always)]
#[track_caller]
fn index_tail_mut<'a, T>(
    buf: &'a FrontierBuf<T>,
    cap: &'a mut FrontierWriteCap<T>,
    idx: usize,
) -> &'a mut T {
    // `FrontierBuf::try_alloc` guarantees `len <= isize::MAX`, so
    // `idx.wrapping_sub(start) >= tail.len()` catches both `idx < start` and `idx >= len`.
    let (start, tail) = buf.tail_mut(cap);
    let off = idx.wrapping_sub(start);
    if off >= tail.len() {
        panic_tail_oob(idx, start, buf.len());
    }
    &mut tail[off]
}

/// Structural two-group row-published shared state with header `H`:
/// 3 inline sample planes `[FrontierBuf<P>; 3]` plus 5 inline per-MB metadata
/// grids `(FrontierBuf<M0>, [FrontierBuf<M1>; 2], [FrontierBuf<M2>; 2])`.
pub struct RowSplit<P, M0, M1, M2, H> {
    header: H,
    planes: [FrontierBuf<P>; 3],
    plane_layouts: [RowLayout; 3],
    m0: FrontierBuf<M0>,
    m1: [FrontierBuf<M1>; 2],
    m2: [FrontierBuf<M2>; 2],
    total_rows: usize,
    meta_cols: usize,
    progress: RowProgress,
}

impl<P, M0, M1, M2, H: fmt::Debug> fmt::Debug for RowSplit<P, M0, M1, M2, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowSplit")
            .field("header", &self.header)
            .field("total_rows", &self.total_rows)
            .field("state", &self.progress.load_raw())
            .finish()
    }
}

impl<P, M0, M1, M2, H> RowSplit<P, M0, M1, M2, H> {
    /// Allocates a new `Arc<RowSplit<P, M0, M1, M2, H>>`.
    pub fn try_new_split(
        total_rows: usize,
        meta_cols: usize,
        header: H,
        plane_specs: [PlaneSpecInit<P>; 3],
        m0_fill: M0,
        m1_fill: M1,
        m2_fill: M2,
    ) -> Option<Arc<Self>>
    where
        P: Clone,
        M0: Clone,
        M1: Clone,
        M2: Clone,
    {
        if total_rows == 0 || total_rows >= FINISHED_BIT {
            return None;
        }
        let meta_len = total_rows.checked_mul(meta_cols)?;
        if meta_len > isize::MAX as usize {
            return None;
        }

        let [s0, s1, s2] = plane_specs;
        let alloc_plane = |spec: PlaneSpecInit<P>| -> Option<(FrontierBuf<P>, RowLayout)> {
            if spec.len == 0 {
                return Some((FrontierBuf::empty(), spec.layout));
            }
            let max_end = spec
                .layout
                .top_margin
                .checked_add(total_rows.checked_mul(spec.layout.elems_per_row)?)?;
            if max_end > spec.len {
                return None;
            }
            Some((FrontierBuf::try_alloc(spec.len, spec.fill)?, spec.layout))
        };
        let (p0, l0) = alloc_plane(s0)?;
        let (p1, l1) = alloc_plane(s1)?;
        let (p2, l2) = alloc_plane(s2)?;

        let m0 = FrontierBuf::try_alloc(meta_len, m0_fill)?;
        let m1_0 = FrontierBuf::try_alloc(meta_len, m1_fill.clone())?;
        let m1_1 = FrontierBuf::try_alloc(meta_len, m1_fill)?;
        let m2_0 = FrontierBuf::try_alloc(meta_len, m2_fill.clone())?;
        let m2_1 = FrontierBuf::try_alloc(meta_len, m2_fill)?;

        Some(Arc::new(Self {
            header,
            planes: [p0, p1, p2],
            plane_layouts: [l0, l1, l2],
            m0,
            m1: [m1_0, m1_1],
            m2: [m2_0, m2_1],
            total_rows,
            meta_cols,
            progress: RowProgress::new(),
        }))
    }

    /// Reinitializes a pooled `Arc<RowSplit<...>>` for a new write cycle when no
    /// external handles remain (`Arc::get_mut`).
    pub fn open_split(
        slot: &mut Arc<Self>,
        update_header: impl FnOnce(&mut H),
        inline: bool,
    ) -> Option<(
        RowSplitWriter<P, M0, M1, M2, H>,
        RowSplitReader<P, M0, M1, M2, H>,
    )> {
        let split = Arc::get_mut(slot)?;
        let p0 = split.planes[0].open();
        let p1 = split.planes[1].open();
        let p2 = split.planes[2].open();
        let m0 = split.m0.open();
        let m1_0 = split.m1[0].open();
        let m1_1 = split.m1[1].open();
        let m2_0 = split.m2[0].open();
        let m2_1 = split.m2[1].open();
        update_header(&mut split.header);
        split.progress.reset();
        let total_rows = split.total_rows;
        Some((
            RowSplitWriter {
                inner: Arc::clone(slot),
                planes: [p0, p1, p2],
                m0,
                m1: [m1_0, m1_1],
                m2: [m2_0, m2_1],
                published_rows: 0,
                total_rows,
                inline,
                finished: false,
            },
            RowSplitReader {
                inner: Arc::clone(slot),
            },
        ))
    }

    #[inline(always)]
    pub fn header(&self) -> &H {
        &self.header
    }

    #[inline(always)]
    pub fn has_plane(&self, plane: usize) -> bool {
        self.planes[plane].len() > 0
    }

    #[inline(always)]
    pub(crate) fn plane_split_elem(&self, plane: usize, rows: usize) -> usize {
        self.plane_layouts[plane].split_elem(rows, self.total_rows, self.planes[plane].len())
    }
}

/// Exclusive single-writer handle owning the unpublished tail `[published_rows ..
/// total_rows)` of one [`RowSplit`].
///
/// `!Clone + Send + !Sync`: dropping without calling [`RowSplitWriter::finish`]
/// wakes all waiters with [`RefFailed`].
pub struct RowSplitWriter<P, M0, M1, M2, H> {
    inner: Arc<RowSplit<P, M0, M1, M2, H>>,
    planes: [FrontierWriteCap<P>; 3],
    m0: FrontierWriteCap<M0>,
    m1: [FrontierWriteCap<M1>; 2],
    m2: [FrontierWriteCap<M2>; 2],
    published_rows: usize,
    total_rows: usize,
    inline: bool,
    finished: bool,
}

impl<P, M0, M1, M2, H: fmt::Debug> fmt::Debug for RowSplitWriter<P, M0, M1, M2, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowSplitWriter")
            .field("header", &self.inner.header)
            .field("published_rows", &self.published_rows)
            .field("total_rows", &self.total_rows)
            .field("inline", &self.inline)
            .field("finished", &self.finished)
            .finish()
    }
}

impl<P, M0, M1, M2, H> RowSplitWriter<P, M0, M1, M2, H> {
    #[inline(always)]
    pub fn split(&self) -> &RowSplit<P, M0, M1, M2, H> {
        &self.inner
    }

    #[inline]
    pub fn same_split(&self, reader: &RowSplitReader<P, M0, M1, M2, H>) -> bool {
        Arc::ptr_eq(&self.inner, &reader.inner)
    }

    #[inline(always)]
    pub fn published_rows(&self) -> usize {
        self.published_rows
    }

    /// Returns `(start_elem, &mut [start_elem .. len))` for all 3 planes.
    #[inline(always)]
    pub fn tail_planes_mut(&mut self) -> [(usize, &mut [P]); 3] {
        let [p0, p1, p2] = &mut self.planes;
        [
            self.inner.planes[0].tail_mut(p0),
            self.inner.planes[1].tail_mut(p1),
            self.inner.planes[2].tail_mut(p2),
        ]
    }

    /// Exposes read-only whole-frame metadata while no `&mut` tail borrow is active.
    #[inline(always)]
    pub fn all_meta(&self) -> (&[M0], [&[M1]; 2], [&[M2]; 2]) {
        (
            self.inner.m0.as_slice(&self.m0),
            [
                self.inner.m1[0].as_slice(&self.m1[0]),
                self.inner.m1[1].as_slice(&self.m1[1]),
            ],
            [
                self.inner.m2[0].as_slice(&self.m2[0]),
                self.inner.m2[1].as_slice(&self.m2[1]),
            ],
        )
    }

    /// Simultaneously returns mutable plane tails and read-only whole-frame metadata.
    #[inline(always)]
    pub fn tail_planes_and_all_meta(
        &mut self,
    ) -> ([(usize, &mut [P]); 3], (&[M0], [&[M1]; 2], [&[M2]; 2])) {
        let [p0, p1, p2] = &mut self.planes;
        let planes = [
            self.inner.planes[0].tail_mut(p0),
            self.inner.planes[1].tail_mut(p1),
            self.inner.planes[2].tail_mut(p2),
        ];
        let meta = (
            self.inner.m0.as_slice(&self.m0),
            [
                self.inner.m1[0].as_slice(&self.m1[0]),
                self.inner.m1[1].as_slice(&self.m1[1]),
            ],
            [
                self.inner.m2[0].as_slice(&self.m2[0]),
                self.inner.m2[1].as_slice(&self.m2[1]),
            ],
        );
        (planes, meta)
    }

    #[inline(always)]
    pub fn m0_slice(&self) -> &[M0] {
        self.inner.m0.as_slice(&self.m0)
    }

    #[inline(always)]
    pub fn m1_slice(&self, list: usize) -> &[M1] {
        self.inner.m1[list].as_slice(&self.m1[list])
    }

    #[inline(always)]
    pub fn m2_slice(&self, list: usize) -> &[M2] {
        self.inner.m2[list].as_slice(&self.m2[list])
    }

    #[inline(always)]
    #[track_caller]
    pub fn m0_elem_mut(&mut self, idx: usize) -> &mut M0 {
        index_tail_mut(&self.inner.m0, &mut self.m0, idx)
    }

    #[inline(always)]
    #[track_caller]
    pub fn m1_elem_mut(&mut self, list: usize, idx: usize) -> &mut M1 {
        index_tail_mut(&self.inner.m1[list], &mut self.m1[list], idx)
    }

    #[inline(always)]
    #[track_caller]
    pub fn m2_elem_mut(&mut self, list: usize, idx: usize) -> &mut M2 {
        index_tail_mut(&self.inner.m2[list], &mut self.m2[list], idx)
    }

    /// Fills `m0` across `[0 .. total_rows * meta_cols)` before any rows are published.
    pub fn fill_all_m0(&mut self, val: M0)
    where
        M0: Clone,
    {
        assert!(
            self.published_rows == 0,
            "fill_all_m0 requires published_rows == 0 (was {})",
            self.published_rows
        );
        let (start, tail) = self.inner.m0.tail_mut(&mut self.m0);
        debug_assert_eq!(start, 0);
        tail.fill(val);
    }

    #[inline]
    pub fn publish_up_to(&mut self, new_p: usize) {
        assert!(
            new_p >= self.published_rows && new_p <= self.total_rows,
            "non-monotonic or out-of-range publish {new_p} (current {}, total_rows {})",
            self.published_rows,
            self.total_rows
        );
        if new_p == self.published_rows {
            return;
        }
        // Advance all 8 frontiers BEFORE publishing `RowProgress::state` so any
        // reader waking on `new_p` is guaranteed to observe every frontier
        // already at or past its split offset.
        self.inner.planes[0].advance(&mut self.planes[0], self.inner.plane_split_elem(0, new_p));
        self.inner.planes[1].advance(&mut self.planes[1], self.inner.plane_split_elem(1, new_p));
        self.inner.planes[2].advance(&mut self.planes[2], self.inner.plane_split_elem(2, new_p));
        let meta_end = new_p * self.inner.meta_cols;
        self.inner.m0.advance(&mut self.m0, meta_end);
        self.inner.m1[0].advance(&mut self.m1[0], meta_end);
        self.inner.m1[1].advance(&mut self.m1[1], meta_end);
        self.inner.m2[0].advance(&mut self.m2[0], meta_end);
        self.inner.m2[1].advance(&mut self.m2[1], meta_end);
        self.published_rows = new_p;
        if !self.inline {
            self.inner.progress.publish(new_p);
        }
    }

    #[inline]
    pub fn abort(self) {
        drop(self);
    }

    #[inline]
    pub fn finish(mut self) {
        self.inner.planes[0].advance_all(&mut self.planes[0]);
        self.inner.planes[1].advance_all(&mut self.planes[1]);
        self.inner.planes[2].advance_all(&mut self.planes[2]);
        self.inner.m0.advance_all(&mut self.m0);
        self.inner.m1[0].advance_all(&mut self.m1[0]);
        self.inner.m1[1].advance_all(&mut self.m1[1]);
        self.inner.m2[0].advance_all(&mut self.m2[0]);
        self.inner.m2[1].advance_all(&mut self.m2[1]);
        self.published_rows = self.total_rows;
        self.finished = true;
        self.inner.progress.finish(self.total_rows, self.inline);
    }
}

impl<P, M0, M1, M2, H> Drop for RowSplitWriter<P, M0, M1, M2, H> {
    fn drop(&mut self) {
        if !self.finished {
            self.inner.progress.fail(self.published_rows, self.inline);
        }
    }
}

/// Clonable reader handle for a [`RowSplit`].
pub struct RowSplitReader<P, M0, M1, M2, H> {
    inner: Arc<RowSplit<P, M0, M1, M2, H>>,
}

impl<P, M0, M1, M2, H> Clone for RowSplitReader<P, M0, M1, M2, H> {
    #[inline]
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<P, M0, M1, M2, H: fmt::Debug> fmt::Debug for RowSplitReader<P, M0, M1, M2, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowSplitReader")
            .field("header", &self.inner.header)
            .field("finalized", &self.is_finalized())
            .field("failed", &self.is_failed())
            .finish()
    }
}

impl<P, M0, M1, M2, H> RowSplitReader<P, M0, M1, M2, H> {
    #[inline(always)]
    pub fn split(&self) -> &RowSplit<P, M0, M1, M2, H> {
        &self.inner
    }

    #[inline]
    pub fn same_split(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }

    #[inline]
    pub fn is_finalized(&self) -> bool {
        let s = self.inner.progress.load_raw();
        (s & FAILED_BIT) == 0 && (s & FINISHED_BIT) != 0
    }

    #[inline]
    pub fn is_failed(&self) -> bool {
        (self.inner.progress.load_raw() & FAILED_BIT) != 0
    }

    pub fn wait_complete(&self) -> Result<(), RefFailed> {
        self.inner.progress.wait_finished()
    }

    #[inline]
    pub fn to_job_reader(&self) -> RowSplitJobReader<P, M0, M1, M2, H> {
        let finalized = self.is_finalized();
        let cached = if finalized { self.inner.total_rows } else { 0 };
        RowSplitJobReader {
            planes: [
                self.inner.planes[0].new_cache(finalized),
                self.inner.planes[1].new_cache(finalized),
                self.inner.planes[2].new_cache(finalized),
            ],
            m0: self.inner.m0.new_cache(finalized),
            m1: [
                self.inner.m1[0].new_cache(finalized),
                self.inner.m1[1].new_cache(finalized),
            ],
            m2: [
                self.inner.m2[0].new_cache(finalized),
                self.inner.m2[1].new_cache(finalized),
            ],
            inner: Arc::clone(&self.inner),
            cached_ready: Cell::new(cached),
        }
    }

    #[inline]
    pub fn finalized_planes(&self) -> Option<[&[P]; 3]> {
        if !self.is_finalized() {
            return None;
        }
        let p0 = self.inner.planes[0].published();
        let p1 = self.inner.planes[1].published();
        let p2 = self.inner.planes[2].published();
        debug_assert_eq!(p0.len(), self.inner.planes[0].len());
        debug_assert_eq!(p1.len(), self.inner.planes[1].len());
        debug_assert_eq!(p2.len(), self.inner.planes[2].len());
        Some([p0, p1, p2])
    }

    #[cfg(test)]
    #[inline]
    pub fn finalized_meta(&self) -> Option<(&[M0], [&[M1]; 2], [&[M2]; 2])> {
        if !self.is_finalized() {
            return None;
        }
        Some((
            self.inner.m0.published(),
            [self.inner.m1[0].published(), self.inner.m1[1].published()],
            [self.inner.m2[0].published(), self.inner.m2[1].published()],
        ))
    }
}

/// Per-job thread-local consumer reader caching confirmed published rows and
/// per-buffer [`FrontierCache`] frontiers.
pub struct RowSplitJobReader<P, M0, M1, M2, H> {
    inner: Arc<RowSplit<P, M0, M1, M2, H>>,
    planes: [FrontierCache<P>; 3],
    m0: FrontierCache<M0>,
    m1: [FrontierCache<M1>; 2],
    m2: [FrontierCache<M2>; 2],
    cached_ready: Cell<usize>,
}

impl<P, M0, M1, M2, H: fmt::Debug> fmt::Debug for RowSplitJobReader<P, M0, M1, M2, H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RowSplitJobReader")
            .field("header", &self.inner.header)
            .field("cached_ready", &self.cached_ready.get())
            .finish()
    }
}

impl<P, M0, M1, M2, H> RowSplitJobReader<P, M0, M1, M2, H> {
    #[inline(always)]
    pub fn split(&self) -> &RowSplit<P, M0, M1, M2, H> {
        &self.inner
    }

    /// Returns `true` if all `total_rows` rows are already cached ready.
    #[inline(always)]
    pub fn is_cached_complete(&self) -> bool {
        self.cached_ready.get() == self.inner.total_rows
    }

    #[inline(always)]
    pub fn ensure_rows(&self, needed_rows: usize) -> Result<usize, RefFailed> {
        let total = self.inner.total_rows;
        assert!(
            needed_rows <= total,
            "requested {needed_rows} rows out of {total}"
        );
        let ready = self.cached_ready.get();
        if ready > 0 && ready >= needed_rows {
            return Ok(ready);
        }
        let observed = self.inner.progress.wait_rows(needed_rows, total)?;
        debug_assert!(observed >= ready && observed <= total);
        self.cached_ready.set(observed);
        Ok(observed)
    }

    /// Non-blocking check for whether `needed_rows` rows are published,
    /// refreshing `cached_ready` via one `Acquire` load if needed without ever
    /// locking or sleeping.
    #[inline(always)]
    pub fn try_ensure_rows(&self, needed_rows: usize) -> Result<bool, RefFailed> {
        let total = self.inner.total_rows;
        assert!(
            needed_rows <= total,
            "requested {needed_rows} rows out of {total}"
        );
        let ready = self.cached_ready.get();
        if ready > 0 && ready >= needed_rows {
            return Ok(true);
        }
        let s = self.inner.progress.load_raw();
        if (s & FAILED_BIT) != 0 {
            return Err(RefFailed);
        }
        let rows = s & ROW_MASK;
        if rows > ready {
            self.cached_ready.set(rows);
        }
        Ok(rows >= needed_rows)
    }

    /// Full-plane fast path once `to_job_reader`, `ensure_rows`, or
    /// `try_ensure_rows` has confirmed all `total_rows` are published (zero
    /// atomics once per-plane [`FrontierCache`]s are populated).
    #[inline(always)]
    pub fn cached_full_planes(&self) -> Option<[&[P]; 3]> {
        if self.cached_ready.get() != self.inner.total_rows {
            return None;
        }
        Some([
            self.inner.planes[0].published_full_or_refresh(&self.planes[0])?,
            self.inner.planes[1].published_full_or_refresh(&self.planes[1])?,
            self.inner.planes[2].published_full_or_refresh(&self.planes[2])?,
        ])
    }

    /// Full-metadata fast path once `to_job_reader`, `ensure_rows`, or
    /// `try_ensure_rows` has confirmed all `total_rows` are published (zero
    /// atomics once per-buffer [`FrontierCache`]s are populated). All 5
    /// returned slices share exact length `total_rows * meta_cols`.
    #[inline(always)]
    pub fn cached_full_meta(&self) -> Option<(&[M0], [&[M1]; 2], [&[M2]; 2])> {
        if self.cached_ready.get() != self.inner.total_rows {
            return None;
        }
        Some((
            self.inner.m0.published_full_or_refresh(&self.m0)?,
            [
                self.inner.m1[0].published_full_or_refresh(&self.m1[0])?,
                self.inner.m1[1].published_full_or_refresh(&self.m1[1])?,
            ],
            [
                self.inner.m2[0].published_full_or_refresh(&self.m2[0])?,
                self.inner.m2[1].published_full_or_refresh(&self.m2[1])?,
            ],
        ))
    }

    #[inline(always)]
    pub fn wait_planes(&self, needed_rows: usize) -> Result<(usize, [&[P]; 3]), RefFailed> {
        let ready = self.ensure_rows(needed_rows)?;
        let e0 = self.inner.plane_split_elem(0, ready);
        let e1 = self.inner.plane_split_elem(1, ready);
        let e2 = self.inner.plane_split_elem(2, ready);
        let p0 = self.inner.planes[0]
            .published_at_least(&self.planes[0], e0)
            .expect("plane 0 frontier behind RowProgress");
        let p1 = self.inner.planes[1]
            .published_at_least(&self.planes[1], e1)
            .expect("plane 1 frontier behind RowProgress");
        let p2 = self.inner.planes[2]
            .published_at_least(&self.planes[2], e2)
            .expect("plane 2 frontier behind RowProgress");
        Ok((ready, [&p0[..e0], &p1[..e1], &p2[..e2]]))
    }

    #[allow(clippy::type_complexity)]
    #[inline(always)]
    pub fn wait_meta(
        &self,
        needed_rows: usize,
    ) -> Result<(usize, (&[M0], [&[M1]; 2], [&[M2]; 2])), RefFailed> {
        let ready = self.ensure_rows(needed_rows)?;
        let avail = ready * self.inner.meta_cols;
        let m0 = self
            .inner
            .m0
            .published_at_least(&self.m0, avail)
            .expect("m0 frontier behind RowProgress");
        let m1_0 = self.inner.m1[0]
            .published_at_least(&self.m1[0], avail)
            .expect("m1[0] frontier behind RowProgress");
        let m1_1 = self.inner.m1[1]
            .published_at_least(&self.m1[1], avail)
            .expect("m1[1] frontier behind RowProgress");
        let m2_0 = self.inner.m2[0]
            .published_at_least(&self.m2[0], avail)
            .expect("m2[0] frontier behind RowProgress");
        let m2_1 = self.inner.m2[1]
            .published_at_least(&self.m2[1], avail)
            .expect("m2[1] frontier behind RowProgress");
        Ok((
            ready,
            (
                &m0[..avail],
                [&m1_0[..avail], &m1_1[..avail]],
                [&m2_0[..avail], &m2_1[..avail]],
            ),
        ))
    }
}

#[cfg(test)]
mod miri_tests {
    use super::*;
    use std::sync::Barrier;

    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    struct TestHeader {
        round: u64,
    }

    type TestSplit = RowSplit<u8, u32, [i16; 2], i8, TestHeader>;
    type TestWriter = RowSplitWriter<u8, u32, [i16; 2], i8, TestHeader>;
    type TestReader = RowSplitReader<u8, u32, [i16; 2], i8, TestHeader>;
    type TestJobReader = RowSplitJobReader<u8, u32, [i16; 2], i8, TestHeader>;

    fn make_split(
        rows: usize,
        top_margin: usize,
        elems_per_row: usize,
        bottom_margin: usize,
        cols: usize,
    ) -> Option<Arc<TestSplit>> {
        let total_a = top_margin
            .checked_add(rows.checked_mul(elems_per_row)?)?
            .checked_add(bottom_margin)?;
        let layout_a = RowLayout {
            top_margin,
            elems_per_row,
        };
        let empty_spec = PlaneSpecInit {
            len: 0,
            layout: RowLayout {
                top_margin: 128,
                elems_per_row: 64,
            },
            fill: 0u8,
        };
        RowSplit::try_new_split(
            rows,
            cols,
            TestHeader { round: 0 },
            [
                PlaneSpecInit {
                    len: total_a,
                    layout: layout_a,
                    fill: 0u8,
                },
                empty_spec,
                empty_spec,
            ],
            0u32,
            [0i16; 2],
            0i8,
        )
    }

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn handle_send_sync_bounds() {
        assert_send::<TestSplit>();
        assert_sync::<TestSplit>();
        assert_send::<TestWriter>();
        assert_send::<TestReader>();
        assert_sync::<TestReader>();
        assert_send::<TestJobReader>();
    }

    #[test]
    fn open_lifecycle_and_validation() {
        let empty_plane = PlaneSpecInit {
            len: 0,
            layout: RowLayout {
                top_margin: 0,
                elems_per_row: 0,
            },
            fill: 0u8,
        };
        assert!(
            RowSplit::<u8, u32, i16, i8, ()>::try_new_split(0, 1, (), [empty_plane; 3], 0, 0, 0,)
                .is_none()
        );
        assert!(
            RowSplit::<u8, u32, i16, i8, ()>::try_new_split(
                FINISHED_BIT,
                1,
                (),
                [empty_plane; 3],
                0,
                0,
                0,
            )
            .is_none()
        );
        // Oversized layout (`top_margin + rows * elems_per_row > len`) is rejected.
        let bad_plane = PlaneSpecInit {
            len: 15,
            layout: RowLayout {
                top_margin: 4,
                elems_per_row: 3,
            },
            fill: 0u8,
        };
        assert!(
            RowSplit::<u8, u32, i16, i8, ()>::try_new_split(
                4,
                1,
                (),
                [bad_plane, empty_plane, empty_plane],
                0,
                0,
                0,
            )
            .is_none()
        );
        // Arithmetic overflow in plane layout or meta_len is rejected cleanly.
        let overflow_plane = PlaneSpecInit {
            len: 16,
            layout: RowLayout {
                top_margin: usize::MAX,
                elems_per_row: 1,
            },
            fill: 0u8,
        };
        assert!(
            RowSplit::<u8, u32, i16, i8, ()>::try_new_split(
                4,
                1,
                (),
                [overflow_plane, empty_plane, empty_plane],
                0,
                0,
                0,
            )
            .is_none()
        );
        assert!(
            RowSplit::<u8, u32, i16, i8, ()>::try_new_split(
                4,
                usize::MAX / 2,
                (),
                [empty_plane; 3],
                0,
                0,
                0,
            )
            .is_none()
        );

        let mut slot = make_split(4, 2, 8, 2, 3).expect("alloc split");
        assert_eq!(slot.total_rows, 4);
        assert_eq!(slot.planes[0].len(), 36);
        assert!(!slot.has_plane(1));

        let (writer, reader) =
            RowSplit::open_split(&mut slot, |h| h.round = 10, false).expect("open 1");
        assert!(RowSplit::open_split(&mut slot, |h| h.round = 11, false).is_none());
        assert!(writer.same_split(&reader));
        assert!(reader.same_split(&reader));
        assert!(!reader.is_finalized());
        assert!(reader.finalized_planes().is_none());
        assert!(reader.finalized_meta().is_none());

        let jr = reader.to_job_reader();
        writer.finish();
        assert!(reader.is_finalized());
        let planes = reader.finalized_planes().expect("finalized planes");
        let meta = reader.finalized_meta().expect("finalized meta");
        assert_eq!(planes[0].len(), 36);
        assert!(planes[1].is_empty());
        assert_eq!(meta.0.len(), 12);

        drop(jr);
        assert!(RowSplit::open_split(&mut slot, |h| h.round = 12, false).is_none());
        drop(reader);

        let (writer2, reader2) =
            RowSplit::open_split(&mut slot, |h| h.round = 12, true).expect("open 2");
        assert_eq!(writer2.split().header().round, 12);
        assert!(writer2.inline);
        writer2.finish();
        assert!(reader2.is_finalized());
    }

    #[test]
    fn concurrent_single_writer_multi_reader_and_interleaved_all_meta() {
        #[cfg(miri)]
        const N_READERS: usize = 2;
        #[cfg(not(miri))]
        const N_READERS: usize = 4;
        #[cfg(miri)]
        const ROWS: usize = 4;
        #[cfg(not(miri))]
        const ROWS: usize = 12;
        #[cfg(miri)]
        const ROUNDS: u64 = 2;
        #[cfg(not(miri))]
        const ROUNDS: u64 = 4;
        const TOP: usize = 4;
        const ROW_STRIDE: usize = 8;
        const BOT: usize = 4;
        const COLS: usize = 3;

        let mut slot = make_split(ROWS, TOP, ROW_STRIDE, BOT, COLS).expect("alloc split");
        for round in 0..ROUNDS {
            let (mut writer, reader) =
                RowSplit::open_split(&mut slot, |h| h.round = round, false).expect("open");

            std::thread::scope(|scope| {
                for r_idx in 0..N_READERS {
                    let job = reader.to_job_reader();
                    let r_clone = reader.clone();
                    scope.spawn(move || {
                        assert!(job.cached_full_planes().is_none());
                        assert!(job.cached_full_meta().is_none());
                        for r in 0..ROWS {
                            let (p_ready, planes) = job.wait_planes(r + 1).expect("wait_planes");
                            assert!(p_ready >= r + 1);
                            let (ready, (m0, [m1_0, m1_1], [m2_0, m2_1])) =
                                job.wait_meta(r + 1).expect("wait_meta");
                            assert!(ready >= r + 1);
                            assert!(planes[1].is_empty());

                            // Top margin is readable once row 0 is published.
                            assert_eq!(planes[0][0], ((round as usize + 0xAA) & 0xFF) as u8);
                            let row_start = TOP + r * ROW_STRIDE;
                            for off in 0..ROW_STRIDE {
                                let k = (off + r_idx) % ROW_STRIDE;
                                assert_eq!(
                                    planes[0][row_start + k],
                                    ((round as usize * 17 + r * 31 + k) & 0xFF) as u8
                                );
                            }
                            let b_base = r * COLS;
                            for c in 0..COLS {
                                let idx = b_base + c;
                                assert_eq!(m0[idx], ((round as u32) << 16) | (idx as u32 + 1));
                                assert_eq!(m1_0[idx], [-(idx as i16 + round as i16), idx as i16]);
                                assert_eq!(m1_1[idx], [idx as i16, 7]);
                                assert_eq!(m2_0[idx], (idx % 5) as i8);
                                assert_eq!(m2_1[idx], ((idx + 1) % 3) as i8);
                            }
                        }

                        // Once all rows are cached, fast paths succeed without atomics.
                        let full_planes = job.cached_full_planes().expect("cached_full_planes");
                        assert_eq!(full_planes[0].len(), TOP + ROWS * ROW_STRIDE + BOT);
                        let (full_m0, _, _) = job.cached_full_meta().expect("cached_full_meta");
                        assert_eq!(full_m0.len(), ROWS * COLS);

                        r_clone.wait_complete().expect("wait_complete");
                        let fp = r_clone.finalized_planes().expect("finalized_planes");
                        let (_, _, [fm2_0, _]) = r_clone.finalized_meta().expect("finalized_meta");
                        assert_eq!(*fp[0].last().unwrap(), ((round + 0x55) & 0xFF) as u8);
                        assert_eq!(fm2_0.len(), ROWS * COLS);
                    });
                }

                for r in 0..ROWS {
                    {
                        let mut planes = writer.tail_planes_mut();
                        let (start_a, tail_a) = (planes[0].0, &mut planes[0].1);
                        if r == 0 {
                            assert_eq!(start_a, 0);
                            tail_a[..TOP].fill(((round as usize + 0xAA) & 0xFF) as u8);
                        }
                        let off = TOP + r * ROW_STRIDE - start_a;
                        for k in 0..ROW_STRIDE {
                            tail_a[off + k] = ((round as usize * 17 + r * 31 + k) & 0xFF) as u8;
                        }
                        if r + 1 == ROWS {
                            let end_a = TOP + ROWS * ROW_STRIDE - start_a;
                            tail_a[end_a..].fill(((round as usize + 0x55) & 0xFF) as u8);
                        }
                        assert_eq!(planes[1].0, 0);
                        assert!(planes[1].1.is_empty());
                    }
                    for c in 0..COLS {
                        let idx = r * COLS + c;
                        *writer.m0_elem_mut(idx) = ((round as u32) << 16) | (idx as u32 + 1);
                        *writer.m1_elem_mut(0, idx) = [-(idx as i16 + round as i16), idx as i16];
                        *writer.m1_elem_mut(1, idx) = [idx as i16, 7];
                        *writer.m2_elem_mut(0, idx) = (idx % 5) as i8;
                        *writer.m2_elem_mut(1, idx) = ((idx + 1) % 3) as i8;
                    }

                    writer.publish_up_to(r + 1);

                    // Interleave writer whole-frame `all_meta` read and simultaneous
                    // `tail_planes_and_all_meta` writes while readers inspect `[0..=r]`.
                    let (m0_all, _, _) = writer.all_meta();
                    assert_eq!(
                        m0_all[r * COLS],
                        ((round as u32) << 16) | ((r * COLS) as u32 + 1)
                    );

                    let (mut p_tails, (m0_w, _, _)) = writer.tail_planes_and_all_meta();
                    assert_eq!(m0_w.len(), ROWS * COLS);
                    let (t_start, ref mut t_slice) = p_tails[0];
                    if r + 1 < ROWS {
                        assert_eq!(t_start, TOP + (r + 1) * ROW_STRIDE);
                        t_slice[0] ^= 0x00;
                    } else {
                        assert!(t_slice.is_empty());
                    }
                }
                writer.finish();
            });
            drop(reader);
        }
    }

    #[test]
    fn writer_drop_and_panic_wake_waiters_with_ref_failed() {
        let mut slot = make_split(4, 2, 4, 2, 2).expect("alloc");
        let (mut writer, reader) =
            RowSplit::open_split(&mut slot, |h| h.round = 1, false).expect("open");
        let barrier = Arc::new(Barrier::new(3));

        std::thread::scope(|scope| {
            let b1 = Arc::clone(&barrier);
            let jr = reader.to_job_reader();
            let h1 = scope.spawn(move || {
                b1.wait();
                jr.wait_planes(3).map(|_| ())
            });

            let b2 = Arc::clone(&barrier);
            let r2 = reader.clone();
            let h2 = scope.spawn(move || {
                b2.wait();
                r2.wait_complete()
            });

            writer.publish_up_to(1);
            barrier.wait();
            writer.abort();

            assert_eq!(h1.join().expect("reader 1"), Err(RefFailed));
            assert_eq!(h2.join().expect("reader 2"), Err(RefFailed));
        });

        assert!(reader.is_failed());
        assert!(!reader.is_finalized());
        assert_eq!(
            reader.to_job_reader().wait_meta(1).map(|_| ()),
            Err(RefFailed)
        );

        #[cfg(panic = "unwind")]
        {
            drop(reader);
            let (mut writer_p, reader_p) =
                RowSplit::open_split(&mut slot, |h| h.round = 2, false).expect("open 2");
            let barrier_p = Arc::new(Barrier::new(2));
            std::thread::scope(|scope| {
                let bp = Arc::clone(&barrier_p);
                let jr = reader_p.to_job_reader();
                let rh = scope.spawn(move || {
                    bp.wait();
                    jr.wait_meta(3).map(|_| ())
                });
                let wh = scope.spawn(move || {
                    writer_p.publish_up_to(1);
                    barrier_p.wait();
                    panic!("simulated producer panic");
                });
                assert!(wh.join().is_err());
                assert_eq!(rh.join().expect("reader"), Err(RefFailed));
            });
            assert!(reader_p.is_failed());
            assert!(!reader_p.is_finalized());
        }
    }

    #[test]
    fn publish_all_rows_without_finish_is_not_finalized() {
        let mut slot = make_split(2, 2, 4, 2, 2).expect("alloc");
        let (mut writer, reader) =
            RowSplit::open_split(&mut slot, |h| h.round = 9, false).expect("open");
        writer.publish_up_to(1);
        writer.publish_up_to(2);

        assert!(!reader.is_finalized());
        assert!(!reader.is_failed());
        assert!(reader.to_job_reader().wait_planes(2).is_ok());
        assert!(reader.finalized_planes().is_none());
        assert!(reader.finalized_meta().is_none());

        let barrier = Arc::new(Barrier::new(2));
        std::thread::scope(|scope| {
            let b = Arc::clone(&barrier);
            let r = reader.clone();
            let h = scope.spawn(move || {
                b.wait();
                r.wait_complete()
            });
            barrier.wait();
            drop(writer);
            assert_eq!(h.join().expect("waiter"), Err(RefFailed));
        });

        assert!(reader.is_failed());
        assert!(!reader.is_finalized());
        assert_eq!(reader.to_job_reader().ensure_rows(0), Err(RefFailed));
    }

    #[test]
    #[should_panic(expected = "outside unpublished tail")]
    fn elem_mut_rejects_already_published_index() {
        let mut slot = make_split(2, 2, 4, 2, 2).expect("alloc");
        let (mut writer, _reader) = RowSplit::open_split(&mut slot, |_| {}, false).expect("open");
        writer.publish_up_to(1);
        let _ = writer.m0_elem_mut(1);
    }

    #[test]
    #[should_panic(expected = "outside unpublished tail")]
    fn elem_mut_rejects_out_of_bounds_index() {
        let mut slot = make_split(2, 2, 4, 2, 2).expect("alloc");
        let (mut writer, _reader) = RowSplit::open_split(&mut slot, |_| {}, false).expect("open");
        let _ = writer.m1_elem_mut(0, 4);
    }

    #[test]
    fn try_ensure_rows_polls_progress_and_detects_abort() {
        let mut slot = make_split(3, 2, 4, 2, 2).expect("alloc");
        let (mut writer, reader) =
            RowSplit::open_split(&mut slot, |h| h.round = 11, false).expect("open");
        let jr = reader.to_job_reader();

        assert!(!jr.is_cached_complete());
        assert_eq!(jr.try_ensure_rows(1), Ok(false));

        writer.publish_up_to(2);
        assert_eq!(jr.try_ensure_rows(2), Ok(true));
        assert_eq!(jr.try_ensure_rows(3), Ok(false));
        assert!(!jr.is_cached_complete());

        writer.finish();
        assert_eq!(jr.try_ensure_rows(3), Ok(true));
        assert!(jr.is_cached_complete());
        assert!(jr.cached_full_planes().is_some());

        drop(jr);
        drop(reader);
        let (mut writer2, reader2) =
            RowSplit::open_split(&mut slot, |h| h.round = 12, false).expect("open 2");
        let jr2 = reader2.to_job_reader();
        writer2.publish_up_to(1);
        assert_eq!(jr2.try_ensure_rows(1), Ok(true));
        writer2.abort();
        assert_eq!(jr2.try_ensure_rows(2), Err(RefFailed));
        assert_eq!(reader2.to_job_reader().try_ensure_rows(1), Err(RefFailed));
    }
}
