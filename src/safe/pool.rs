// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]

//! A slot arena addressed by copyable handles.
//!
//! One pooled picture can be referenced through multiple aliases at once (reference
//! lists, current/reconstruction targets, `pRefPic`, …). None of those aliases owns
//! it; they are all "which slot". With one owner and `Copy` handles, reference graphs
//! stay plain data.
//!
//! Identity is handle equality: each entry's `Id` identifies the slot it was allocated
//! into.
//!
//! Generic over `T`, wrapped by the encoder's `SrcPicPool`/`SrcPicId` and
//! `RecPicPool`/`RecPicId` types (`encoder/picture.rs`).

use std::num::NonZeroU32;
#[cfg(debug_assertions)]
use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(debug_assertions)]
static NEXT_POOL_ID: AtomicU32 = AtomicU32::new(1);

// ---------------------------------------------------------------------------
// Handles
// ---------------------------------------------------------------------------

/// A handle to a slot in a [`Pool`].
///
/// # Staleness
///
/// Recycling can hand out a slot that an old handle still names, and the handle
/// keeps working — it names the new occupant. In a debug build each pool carries a
/// unique `pool_id` that every accessor checks, so cross-pool handles panic
/// immediately there.
///
/// # Representation
///
/// The field holds `slot + 1`, so `Id` has a niche and `Option<Id>` is one word with no
/// separate discriminant, keeping handle arrays compact and `==` one comparison.
#[derive(Clone, Copy, Debug)]
pub struct Id {
    /// `slot + 1`. Never read directly — [`Id::index`] subtracts the bias.
    index: NonZeroU32,
    #[cfg(debug_assertions)]
    pool_id: u32,
}

impl Id {
    /// The slot this handle names.
    #[inline]
    pub fn index(self) -> usize {
        self.index.get() as usize - 1
    }
}

impl PartialEq for Id {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.index == other.index
    }
}

impl Eq for Id {}

impl std::hash::Hash for Id {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.index.hash(state);
    }
}

// ---------------------------------------------------------------------------
// Pool
// ---------------------------------------------------------------------------

/// A fixed set of slots, owned in one place and addressed by [`Id`].
#[derive(Debug)]
pub struct Pool<T> {
    slots: Vec<T>,
    #[cfg(debug_assertions)]
    pool_id: u32,
}

impl<T> Pool<T> {
    /// Takes ownership of `slots`. The pool is sized once at initialisation and
    /// recycled thereafter.
    pub fn new(slots: Vec<T>) -> Self {
        #[cfg(debug_assertions)]
        let pool_id = NEXT_POOL_ID.fetch_add(1, Ordering::Relaxed);
        Self {
            slots,
            #[cfg(debug_assertions)]
            pool_id,
        }
    }

    /// Number of slots.
    #[inline]
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Whether the pool has no slots.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// A handle to slot `index`.
    ///
    /// # Panics
    /// If `index` is out of range.
    #[inline]
    pub fn id(&self, index: usize) -> Id {
        assert!(
            index < self.slots.len(),
            "slot {index} outside a pool of {}",
            self.slots.len()
        );
        self.handle(index)
    }

    /// [`id`](Self::id) without the range assert — for callers that have just read
    /// the index out of the slot vector itself.
    #[inline]
    fn handle(&self, index: usize) -> Id {
        Id {
            index: NonZeroU32::new(index as u32 + 1).expect("slot index + 1 is non-zero"),
            #[cfg(debug_assertions)]
            pool_id: self.pool_id,
        }
    }

    /// Every slot with its handle.
    #[cfg(test)]
    pub fn iter(&self) -> impl Iterator<Item = (Id, &T)> + '_ {
        self.slots
            .iter()
            .enumerate()
            .map(|(i, slot)| (self.handle(i), slot))
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn check(&self, id: Id) {
        assert_eq!(
            self.pool_id, id.pool_id,
            "handle from pool {} used on pool {}",
            id.pool_id, self.pool_id
        );
        assert!(
            id.index() < self.slots.len(),
            "handle {} outside a pool of {}",
            id.index(),
            self.slots.len()
        );
    }

    #[cfg(not(debug_assertions))]
    #[inline]
    fn check(&self, _id: Id) {}

    /// The slot `id` names.
    ///
    /// # Panics
    /// If `id` is out of range, or — in a debug build only — belongs to another pool.
    #[inline]
    pub fn get(&self, id: Id) -> &T {
        self.check(id);
        &self.slots[id.index()]
    }

    /// Mutable form of [`get`](Self::get).
    #[inline]
    pub fn get_mut(&mut self, id: Id) -> &mut T {
        self.check(id);
        &mut self.slots[id.index()]
    }

    /// Two slots mutably at once.
    ///
    /// # Panics
    /// If `a == b`.
    pub fn pair_mut(&mut self, a: Id, b: Id) -> (&mut T, &mut T) {
        self.check(a);
        self.check(b);
        assert_ne!(a, b, "pair_mut on one slot ({})", a.index());
        let [x, y] = self
            .slots
            .get_disjoint_mut([a.index(), b.index()])
            .expect("pool handles must be distinct and in range");
        (x, y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pool_of(n: usize) -> Pool<i32> {
        Pool::new((0..n as i32).map(|i| i * 10).collect())
    }

    #[test]
    fn handles_address_their_slots() {
        let p = pool_of(4);
        assert_eq!(p.len(), 4);
        for i in 0..4 {
            assert_eq!(*p.get(p.id(i)), i as i32 * 10);
            assert_eq!(p.id(i).index(), i);
        }
    }

    #[test]
    fn an_optional_handle_costs_no_more_than_a_handle() {
        // `Id`'s field is `slot + 1`, so `None` is the zero and needs no discriminant.
        assert_eq!(size_of::<Option<Id>>(), size_of::<Id>());
        // The bias is invisible from outside: slot 0 round-trips.
        assert_eq!(pool_of(1).id(0).index(), 0);
    }

    #[test]
    fn identity_is_handle_equality() {
        let p = pool_of(4);
        assert_eq!(p.id(2), p.id(2));
        assert_ne!(p.id(2), p.id(3));
    }

    #[test]
    fn iteration_pairs_handles_with_slots() {
        let p = pool_of(3);
        let seen: Vec<(usize, i32)> = p.iter().map(|(id, v)| (id.index(), *v)).collect();
        assert_eq!(seen, vec![(0, 0), (1, 10), (2, 20)]);
        // The `find_free` shape: search by predicate, return the handle.
        let found = p.iter().find(|(_, v)| **v == 10).map(|(id, _)| id);
        assert_eq!(found, Some(p.id(1)));
    }

    #[test]
    fn get_mut_writes_through() {
        let mut p = pool_of(3);
        let id = p.id(1);
        *p.get_mut(id) = 99;
        assert_eq!(*p.get(id), 99);
    }

    #[test]
    fn pair_mut_hands_out_two_disjoint_slots() {
        let mut p = pool_of(4);
        let (a, b) = p.pair_mut(p.id(0), p.id(3));
        *a += 1;
        *b += 2;
        assert_eq!(*a, 1);
        assert_eq!(*b, 32);
    }

    #[test]
    #[should_panic(expected = "pair_mut on one slot")]
    fn pair_mut_rejects_aliasing() {
        let mut p = pool_of(4);
        let id = p.id(2);
        p.pair_mut(id, id);
    }

    #[test]
    #[should_panic(expected = "outside a pool")]
    fn id_rejects_an_out_of_range_slot() {
        let p = pool_of(2);
        p.id(2);
    }

    /// A handle from a dropped pool must not silently validate against a freshly
    /// constructed pool, even when its slot index is in bounds.
    #[cfg(debug_assertions)]
    #[test]
    #[should_panic(expected = "handle from pool")]
    fn a_handle_from_a_dropped_pool_is_rejected_by_a_new_pool() {
        let old = pool_of(4);
        let stale = old.id(0);
        drop(old);
        let fresh = pool_of(4);
        let _ = fresh.get(stale);
    }
}
