// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]

//! Safe vocabulary types for the codec.
//!
//! Index/position types (`BsCursor`, `MbIndex`, [`pool::Id`], etc.) do not borrow buffers;
//! buffers are passed in as parameters or wrapped in ephemeral lifetime-carrying views
//! ([`plane::PlaneCursor`], [`plane::PlaneCursorMut`], [`plane::PlaneBand`],
//! [`plane::PlaneBandMut`], [`plane::PlaneSpan`], [`plane::PlaneSpanMut`],
//! [`mb_grid::MbWindow`], [`mb_grid::MbSplit`], [`mb_grid::MbSlice`],
//! [`mvd_cost::MvdCostCursor`]).
//!
//! Bounds come from slice indexing: beyond validating their construction
//! invariant these types add no checks of their own, they arrange for the
//! arithmetic to land in a slice index, so an out-of-range access panics.

pub mod bits;
pub mod err;
pub mod mb_grid;
pub mod mvd_cost;
pub mod plane;
pub mod pool;

/// Fallibly allocates a `Vec` of `len` copies of `value`, returning `Err(())`
/// instead of aborting on allocation failure or capacity overflow.
pub fn try_vec<T: Clone>(len: usize, value: T) -> Result<Vec<T>, ()> {
    let mut buf = Vec::new();
    buf.try_reserve_exact(len).map_err(|_| ())?;
    buf.resize(len, value);
    Ok(buf)
}

/// Deterministic PRNG for the property-style unit tests in this module.
#[cfg(test)]
#[path = "prng.rs"]
pub(crate) mod prng;

#[cfg(test)]
mod bits_differential_tests;
#[cfg(test)]
mod plane_differential_tests;

/// Unit tests for [`prng`].
#[cfg(test)]
mod prng_tests {
    use super::prng::Prng;

    #[test]
    fn deterministic_for_a_seed() {
        let a: Vec<u64> = (0..8).map(|_| Prng::new(12345).next_u64()).collect();
        assert!(a.iter().all(|&v| v == a[0]), "same seed, same first draw");

        let mut p = Prng::new(12345);
        let first: Vec<u64> = (0..8).map(|_| p.next_u64()).collect();
        let mut q = Prng::new(12345);
        let second: Vec<u64> = (0..8).map(|_| q.next_u64()).collect();
        assert_eq!(first, second);
    }

    #[test]
    fn zero_seed_does_not_stick() {
        let mut p = Prng::new(0);
        let v: Vec<u64> = (0..4).map(|_| p.next_u64()).collect();
        assert!(v.iter().all(|&x| x != 0));
    }

    #[test]
    fn ranges_are_respected() {
        let mut p = Prng::new(7);
        for _ in 0..1000 {
            let v = p.range_i32(-33, 33);
            assert!((-33..=33).contains(&v), "range_i32 out of range: {v}");
            assert!(p.below(5) < 5);
        }
    }
}
