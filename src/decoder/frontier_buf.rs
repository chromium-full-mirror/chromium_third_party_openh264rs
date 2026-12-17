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

//! Generic single-writer, multi-reader monotonic frontier buffer ([`FrontierBuf`]).
//!
//! Isolates all interior-mutability `unsafe` needed for progressive
//! cross-thread publication into one small, domain-agnostic primitive whose
//! invariants are locally checkable without any codec or row-layout reasoning:
//!
//! 1. **Unique writer & safe recycling:** [`FrontierBuf::open`] takes
//!    `&mut self` (statically proving no external shared borrows exist, e.g.
//!    via `Arc::get_mut` on an enclosing struct), issues a process-wide unique
//!    [`LeaseId`] (`lease_id`), resets `frontier` to `0`, and mints a single
//!    [`FrontierWriteCap<T>`] (`!Clone + Send + !Sync`) bound to that lease.
//!    Every write/read-all/cached-read operation checks
//!    `cap.lease_id == self.lease_id` (`cache.lease_id == self.lease_id`), so
//!    stale handles from any earlier lease or different buffer panic instead
//!    of aliasing.
//! 2. **Monotonic frontier & disjointness:** [`FrontierBuf::advance`] asserts
//!    `cap.frontier <= new_frontier <= len`, updates `cap.frontier`, and stores
//!    to the cache-line-isolated `AtomicUsize` with `Ordering::Release`.
//!    [`FrontierBuf::tail_mut`] mutates strictly `[cap.frontier .. len)`.
//!    Readers observe published prefixes `[0 .. end)` only via
//!    `Ordering::Acquire` loads (directly via [`FrontierBuf::published`] or
//!    cached in a lease-checked [`FrontierCache<T>`]), guaranteeing
//!    `end <= cap.frontier` and strict disjointness.
//! 3. **Whole-buffer writer reads:** [`FrontierBuf::as_slice`] takes `&cap` on
//!    a `!Sync + !Clone` capability, so Rust's borrow checker proves no `&mut`
//!    tail borrow coexists while readers hold only shared `&[T]` prefixes.
//! 4. **Strict provenance / Miri aliasing:** All slice projections derive raw
//!    pointers directly from `Vec::as_ptr()` + `UnsafeCell::raw_get` without
//!    ever constructing a full-buffer `&[UnsafeCell<T>]` or
//!    `&mut [UnsafeCell<T>]`.

#![deny(unsafe_code)]

use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

/// Process-wide unique identifier for one exclusive write lease issued by
/// [`FrontierBuf::open`].
#[derive(Clone, Copy, PartialEq, Eq)]
struct LeaseId(u64);

impl LeaseId {
    const UNOPENED: Self = Self(0);

    #[inline]
    fn next() -> Self {
        static NEXT_LEASE_ID: AtomicU64 = AtomicU64::new(1);
        let id = NEXT_LEASE_ID.fetch_add(1, Ordering::Relaxed);
        assert!(id < u64::MAX / 2, "FrontierBuf lease_id counter exhausted");
        Self(id)
    }
}

#[cold]
#[inline(never)]
#[track_caller]
fn panic_lease_mismatch(kind: &'static str) -> ! {
    panic!("{kind} lease_id mismatch");
}

#[cold]
#[inline(never)]
#[track_caller]
fn panic_advance_oob(new_frontier: usize, current: usize, len: usize) -> ! {
    panic!(
        "non-monotonic or out-of-range frontier advance {new_frontier} (current {current}, len {len})"
    );
}

/// Cache-line-isolated atomic frontier preventing false sharing between
/// producer `advance()` stores and reader `buf.as_ptr()` / `len` / `lease_id` loads.
#[repr(align(64))]
struct AlignedAtomic(AtomicUsize);

/// Inline monotonic-frontier buffer backed by `Vec<UnsafeCell<T>>`.
pub struct FrontierBuf<T> {
    // INVARIANT: Never deref `buf` into `&[UnsafeCell<T>]` or
    // `&mut [UnsafeCell<T>]`. Only call inherent `.len()` and `.as_ptr()` +
    // `UnsafeCell::raw_get` so Stacked/Tree Borrows retag strictly disjoint
    // prefix and tail slices.
    buf: Vec<UnsafeCell<T>>,
    lease_id: LeaseId,
    frontier: AlignedAtomic,
}

#[allow(unsafe_code)]
// SAFETY: `FrontierBuf<T>` exposes no direct element access; shared reads only
// slice `Acquire`-confirmed prefixes `[0 .. end)` (or whole buffer under
// `&FrontierWriteCap` without active `&mut`), mutable writes require the unique
// lease-matched `&mut FrontierWriteCap` over `[frontier .. len)`, and
// `T: Send + Sync`.
unsafe impl<T: Send + Sync> Sync for FrontierBuf<T> {}

/// Exclusive, non-clonable writer capability minted by [`FrontierBuf::open`].
///
/// `!Clone + Send + !Sync`.
pub struct FrontierWriteCap<T> {
    lease_id: LeaseId,
    frontier: usize,
    _marker: PhantomData<(Cell<()>, fn() -> T)>,
}

/// Thread-local reader cache bound to one open lease of a [`FrontierBuf<T>`].
///
/// `Send + !Sync`.
pub struct FrontierCache<T> {
    lease_id: LeaseId,
    cached: Cell<usize>,
    _marker: PhantomData<fn() -> T>,
}

impl<T> FrontierBuf<T> {
    /// Creates an empty [`FrontierBuf<T>`] with length `0`.
    #[inline]
    pub fn empty() -> Self {
        Self {
            buf: Vec::new(),
            lease_id: LeaseId::UNOPENED,
            frontier: AlignedAtomic(AtomicUsize::new(0)),
        }
    }

    /// Fallibly allocates a `len`-element [`FrontierBuf<T>`] filled with `fill`.
    pub fn try_alloc(len: usize, fill: T) -> Option<Self>
    where
        T: Clone,
    {
        if len > isize::MAX as usize {
            return None;
        }
        let mut buf = Vec::new();
        buf.try_reserve_exact(len).ok()?;
        buf.resize_with(len, || UnsafeCell::new(fill.clone()));
        Some(Self {
            buf,
            lease_id: LeaseId::UNOPENED,
            frontier: AlignedAtomic(AtomicUsize::new(0)),
        })
    }

    /// Starts a fresh write lease under exclusive `&mut self`, resetting the
    /// frontier to `0`, revoking all prior capabilities/caches, and minting
    /// the unique [`FrontierWriteCap<T>`] for this lease.
    #[inline]
    pub fn open(&mut self) -> FrontierWriteCap<T> {
        let lease_id = LeaseId::next();
        self.lease_id = lease_id;
        *self.frontier.0.get_mut() = 0;
        FrontierWriteCap {
            lease_id,
            frontier: 0,
            _marker: PhantomData,
        }
    }

    /// Returns the total element length of the buffer.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Returns the currently published immutable prefix `[0 .. frontier)`.
    #[inline(always)]
    pub fn published(&self) -> &[T] {
        let end = self.frontier.0.load(Ordering::Acquire);
        debug_assert!(end <= self.buf.len());
        #[allow(unsafe_code)]
        // SAFETY: `end` was loaded with `Ordering::Acquire` from `self.frontier`,
        // which only advances monotonically via `advance` (`Release`) while no
        // `open(&mut self)` reset can run while `&self` exists.
        unsafe {
            self.prefix(end)
        }
    }

    /// Creates a thread-local [`FrontierCache<T>`] bound to the current lease.
    ///
    /// When `sync_now` is `true`, performs one `Acquire` load immediately to
    /// seed the cache (useful for already-finalized buffers).
    #[inline(always)]
    pub fn new_cache(&self, sync_now: bool) -> FrontierCache<T> {
        let cached = if sync_now {
            self.frontier.0.load(Ordering::Acquire)
        } else {
            0
        };
        FrontierCache {
            lease_id: self.lease_id,
            cached: Cell::new(cached),
            _marker: PhantomData,
        }
    }

    /// Returns the full buffer `[0 .. len)` if completely published, using zero
    /// atomics once completion has been cached.
    #[inline(always)]
    pub fn published_full_or_refresh(&self, cache: &FrontierCache<T>) -> Option<&[T]> {
        self.published_at_least(cache, self.buf.len())
    }

    /// Returns a published prefix of length `>= needed` if available, hitting
    /// the cached frontier without atomics whenever possible.
    #[inline(always)]
    pub fn published_at_least(&self, cache: &FrontierCache<T>, needed: usize) -> Option<&[T]> {
        if cache.lease_id != self.lease_id {
            panic_lease_mismatch("FrontierCache");
        }
        let c = cache.cached.get();
        if c >= needed {
            #[allow(unsafe_code)]
            // SAFETY: `cache.lease_id == self.lease_id` proves no `open(&mut self)`
            // reset occurred since `cache` was created, and `c` was only populated
            // from `0` or `Acquire` loads of `self.frontier` (`c <= writer.frontier`).
            return Some(unsafe { self.prefix(c) });
        }
        self.published_at_least_slow(cache, needed)
    }

    #[cold]
    #[inline(never)]
    fn published_at_least_slow(&self, cache: &FrontierCache<T>, needed: usize) -> Option<&[T]> {
        let end = self.frontier.0.load(Ordering::Acquire);
        cache.cached.set(end);
        if end >= needed {
            #[allow(unsafe_code)]
            // SAFETY: `end` was just observed via `Ordering::Acquire` on `self.frontier`.
            Some(unsafe { self.prefix(end) })
        } else {
            None
        }
    }

    /// Returns `(frontier, &mut [frontier .. len))` over the unpublished tail.
    #[inline(always)]
    pub fn tail_mut<'a>(&'a self, cap: &'a mut FrontierWriteCap<T>) -> (usize, &'a mut [T]) {
        if cap.lease_id != self.lease_id {
            panic_lease_mismatch("FrontierWriteCap");
        }
        let start = cap.frontier;
        #[allow(unsafe_code)]
        // SAFETY: `cap.lease_id == self.lease_id` and `&mut cap` prove unique write
        // ownership for this open lease (`FrontierWriteCap` is `!Clone + !Sync`
        // and minted once per unique `lease_id` under `&mut self`), `start <= len`,
        // and readers only observe prefixes strictly below `cap.frontier`.
        let tail = unsafe { self.raw_tail_mut(start) };
        (start, tail)
    }

    /// Exposes the entire buffer `[0 .. len)` read-only while no `&mut` tail
    /// borrow is active on `cap`.
    #[inline(always)]
    pub fn as_slice<'a>(&'a self, cap: &'a FrontierWriteCap<T>) -> &'a [T] {
        if cap.lease_id != self.lease_id {
            panic_lease_mismatch("FrontierWriteCap");
        }
        #[allow(unsafe_code)]
        // SAFETY: `cap.lease_id == self.lease_id` and `&cap` on `!Clone + !Sync`
        // `FrontierWriteCap` statically prove no writer `&mut` borrow exists on
        // `[frontier .. len)` during `'a`, while readers hold only `&[T]`.
        unsafe {
            self.prefix(self.buf.len())
        }
    }

    /// Monotonically advances the published frontier to `new_frontier`.
    #[inline(always)]
    pub fn advance(&self, cap: &mut FrontierWriteCap<T>, new_frontier: usize) {
        if cap.lease_id != self.lease_id {
            panic_lease_mismatch("FrontierWriteCap");
        }
        let len = self.buf.len();
        if new_frontier < cap.frontier || new_frontier > len {
            panic_advance_oob(new_frontier, cap.frontier, len);
        }
        cap.frontier = new_frontier;
        self.frontier.0.store(new_frontier, Ordering::Release);
    }

    /// Advances the published frontier to `len`, publishing the entire buffer.
    #[inline(always)]
    pub fn advance_all(&self, cap: &mut FrontierWriteCap<T>) {
        if cap.lease_id != self.lease_id {
            panic_lease_mismatch("FrontierWriteCap");
        }
        let len = self.buf.len();
        cap.frontier = len;
        self.frontier.0.store(len, Ordering::Release);
    }

    /// # Safety
    /// - `end <= self.buf.len()`.
    /// - No mutable reference or concurrent write may access `[0 .. end)` for `'_`.
    #[inline(always)]
    #[allow(unsafe_code)]
    unsafe fn prefix(&self, end: usize) -> &[T] {
        debug_assert!(end <= self.buf.len());
        let ptr = UnsafeCell::raw_get(self.buf.as_ptr()) as *const T;
        // SAFETY: `Vec::as_ptr()` is aligned and non-null even for empty `Vec`,
        // `end <= len`, and caller guarantees `[0 .. end)` is immutable for `'_`.
        unsafe { std::slice::from_raw_parts(ptr, end) }
    }

    /// # Safety
    /// - `start <= self.buf.len()`.
    /// - Caller holds exclusive write ownership over `[start .. len)` with no
    ///   coexisting shared or mutable references overlapping `[start .. len)` for `'_`.
    #[inline(always)]
    #[allow(
        unsafe_code,
        clippy::mut_from_ref,
        reason = "Disjoint unpublished tail [start..len) is exclusively owned by &mut FrontierWriteCap; taking `&self` avoids constructing `&mut [UnsafeCell<T>]` over published elements."
    )]
    unsafe fn raw_tail_mut(&self, start: usize) -> &mut [T] {
        let len = self.buf.len();
        debug_assert!(start <= len);
        let tail_len = len - start;
        // SAFETY: `start <= len` keeps `as_ptr().add(start)` in bounds or
        // one-past-end (valid for `tail_len == 0` and empty `Vec`); caller
        // guarantees exclusive ownership of `[start .. len)` for `'_`.
        unsafe {
            let ptr = UnsafeCell::raw_get(self.buf.as_ptr().add(start));
            std::slice::from_raw_parts_mut(ptr, tail_len)
        }
    }
}

/// Unit tests covering `FrontierBuf`'s `unsafe` aliasing and lease-ID invariants.
///
/// Run the crate-wide Miri suite with:
/// `MIRIFLAGS="-Zmiri-strict-provenance -Zmiri-preemption-rate=0.5" cargo +nightly miri test --no-default-features --lib -- ::miri_tests::`
#[cfg(test)]
mod miri_tests {
    use super::*;
    use std::sync::Arc;

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn send_sync_bounds() {
        assert_send::<FrontierBuf<u8>>();
        assert_sync::<FrontierBuf<u8>>();
        assert_send::<FrontierWriteCap<u8>>();
        assert_send::<FrontierCache<u8>>();
    }

    #[test]
    fn empty_and_recycle_lifecycle() {
        let mut empty = FrontierBuf::<u8>::empty();
        assert_eq!(empty.len(), 0);
        assert!(empty.published().is_empty());
        let mut cap = empty.open();
        let (start, tail) = empty.tail_mut(&mut cap);
        assert_eq!(start, 0);
        assert!(tail.is_empty());
        assert!(empty.as_slice(&cap).is_empty());
        empty.advance(&mut cap, 0);
        empty.advance_all(&mut cap);

        let mut slot = Arc::new(FrontierBuf::try_alloc(16, 0u32).expect("alloc"));
        assert_eq!(slot.len(), 16);
        let mut cap = Arc::get_mut(&mut slot).expect("unique").open();
        let cache = slot.new_cache(false);

        {
            let (start, tail) = slot.tail_mut(&mut cap);
            assert_eq!(start, 0);
            for (i, elem) in tail.iter_mut().enumerate() {
                *elem = (i as u32) + 10;
            }
        }
        assert!(slot.published_at_least(&cache, 1).is_none());
        slot.advance(&mut cap, 6);
        assert_eq!(slot.published(), &[10, 11, 12, 13, 14, 15]);
        assert_eq!(slot.published_at_least(&cache, 6).unwrap().len(), 6);
        assert!(slot.published_full_or_refresh(&cache).is_none());

        {
            let (start, tail) = slot.tail_mut(&mut cap);
            assert_eq!(start, 6);
            assert_eq!(tail.len(), 10);
            tail[0] = 99;
        }
        assert_eq!(slot.as_slice(&cap)[6], 99);
        slot.advance_all(&mut cap);
        assert_eq!(slot.published_full_or_refresh(&cache).unwrap()[6], 99);

        // Starting a new cycle under `&mut` resets the frontier and invalidates old handles.
        let cap2 = Arc::get_mut(&mut slot).expect("unique 2").open();
        assert!(slot.published().is_empty());
        assert_eq!(slot.as_slice(&cap2)[6], 99);
    }

    #[test]
    fn concurrent_writer_readers_and_interleaved_as_slice() {
        #[cfg(miri)]
        const N_READERS: usize = 2;
        #[cfg(not(miri))]
        const N_READERS: usize = 4;
        #[cfg(miri)]
        const LEN: usize = 16;
        #[cfg(not(miri))]
        const LEN: usize = 128;

        let mut slot = Arc::new(FrontierBuf::try_alloc(LEN, 0u32).expect("alloc"));
        for round in 0..3u32 {
            let mut cap = Arc::get_mut(&mut slot).expect("unique").open();
            std::thread::scope(|scope| {
                for _ in 0..N_READERS {
                    let shared = Arc::clone(&slot);
                    let cache = shared.new_cache(false);
                    scope.spawn(move || {
                        for k in 1..=LEN {
                            let pref = loop {
                                if let Some(s) = shared.published_at_least(&cache, k) {
                                    break s;
                                }
                                std::thread::yield_now();
                            };
                            assert_eq!(pref[k - 1], round * 1000 + k as u32);
                        }
                        let full = shared.published_full_or_refresh(&cache).expect("full");
                        assert_eq!(full.len(), LEN);
                        assert_eq!(shared.published().len(), LEN);
                    });
                }

                for k in 0..LEN {
                    {
                        let (start, tail) = slot.tail_mut(&mut cap);
                        assert_eq!(start, k);
                        tail[0] = round * 1000 + (k as u32) + 1;
                    }
                    slot.advance(&mut cap, k + 1);
                    assert_eq!(slot.as_slice(&cap)[k], round * 1000 + (k as u32) + 1);
                }
            });
        }
    }

    #[test]
    fn finalized_raw_ptr_coexists_with_shared_reads() {
        let mut slot = Arc::new(FrontierBuf::try_alloc(16, 0u8).expect("alloc"));
        let mut cap = Arc::get_mut(&mut slot).expect("unique").open();
        {
            let (start, tail) = slot.tail_mut(&mut cap);
            assert_eq!(start, 0);
            for (i, b) in tail.iter_mut().enumerate() {
                *b = (i as u8).wrapping_mul(7);
            }
        }
        slot.advance_all(&mut cap);
        drop(cap);

        std::thread::scope(|scope| {
            for _ in 0..2 {
                let s = Arc::clone(&slot);
                scope.spawn(move || {
                    let slice = s.published();
                    let raw = slice[4..].as_ptr().cast_mut();
                    #[allow(unsafe_code)]
                    // SAFETY: `raw` points to finalized immutable memory for `'scope`.
                    let val = unsafe { *raw };
                    assert_eq!(val, slice[4]);
                });
            }
        });
    }

    #[test]
    fn zero_frontier_published_coexists_with_active_tail_mut() {
        let mut buf = FrontierBuf::try_alloc(8, 0u32).expect("alloc");
        let mut cap = buf.open();
        let cache = buf.new_cache(false);
        let (start, tail) = buf.tail_mut(&mut cap);
        assert_eq!(start, 0);
        assert!(buf.published().is_empty());
        assert_eq!(buf.published_at_least(&cache, 0), Some(&[][..]));
        tail[0] = 42;
        tail[7] = 99;
        assert_eq!(buf.as_slice(&cap)[0], 42);
        assert_eq!(buf.as_slice(&cap)[7], 99);
    }

    #[test]
    #[should_panic(expected = "FrontierWriteCap lease_id mismatch")]
    fn stale_write_cap_rejected_after_reopen() {
        let mut buf = FrontierBuf::try_alloc(8, 0u8).expect("alloc");
        let mut stale = buf.open();
        let _fresh = buf.open();
        let _ = buf.tail_mut(&mut stale);
    }

    #[test]
    #[should_panic(expected = "FrontierCache lease_id mismatch")]
    fn stale_cache_rejected_after_reopen() {
        let mut buf = FrontierBuf::try_alloc(8, 0u8).expect("alloc");
        let mut cap = buf.open();
        buf.advance_all(&mut cap);
        let stale_cache = buf.new_cache(true);
        let _fresh = buf.open();
        let _ = buf.published_at_least(&stale_cache, 1);
    }

    #[test]
    #[should_panic(expected = "FrontierWriteCap lease_id mismatch")]
    fn foreign_write_cap_rejected() {
        let mut buf_a = FrontierBuf::try_alloc(8, 0u8).expect("alloc a");
        let mut buf_b = FrontierBuf::try_alloc(8, 0u8).expect("alloc b");
        let mut cap_a = buf_a.open();
        let _cap_b = buf_b.open();
        let _ = buf_b.tail_mut(&mut cap_a);
    }

    #[test]
    #[should_panic(expected = "non-monotonic or out-of-range frontier advance")]
    fn advance_rejects_regression() {
        let mut buf = FrontierBuf::try_alloc(8, 0u8).expect("alloc");
        let mut cap = buf.open();
        buf.advance(&mut cap, 4);
        buf.advance(&mut cap, 3);
    }

    #[test]
    #[should_panic(expected = "non-monotonic or out-of-range frontier advance")]
    fn advance_rejects_past_len() {
        let mut buf = FrontierBuf::try_alloc(8, 0u8).expect("alloc");
        let mut cap = buf.open();
        buf.advance(&mut cap, 9);
    }
}
