// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Pure Rust port of Cisco's OpenH264 video codec library.
#![deny(unsafe_code)]
// Identifiers keep the C++ names.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(
    dead_code,
    unused_variables,
    unused_imports,
    unused_qualifications,
    unused_assignments,
    unused_mut,
    unreachable_patterns,
    unused_parens,
    unsafe_op_in_unsafe_fn,
    unused_unsafe
)]
// Avoid `eprint!`/`eprintln!`/`print!`/`println!`/`dbg!` in library code: Rust's print
// macros panic on stderr/stdout I/O errors such as EPIPE, which aborts across FFI / with
// `panic = "abort"`.
#![cfg_attr(
    not(test),
    deny(clippy::print_stderr, clippy::print_stdout, clippy::dbg_macro)
)]

pub mod api;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod common;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod decoder;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod encoder;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod processing;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod safe;
#[cfg(not(feature = "bench-internals"))]
pub(crate) mod simd;

#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod common;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod decoder;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod encoder;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod processing;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod safe;
#[cfg(feature = "bench-internals")]
#[doc(hidden)]
pub mod simd;

pub use crate::api::codec_api::*;

/// Marker for non-ZST `Copy` types whose all-zero bit pattern is a valid value.
///
/// # Safety
/// Implementors must have `size_of::<Self>() > 0`, and any value whose bytes
/// are all zero must be valid.
#[allow(unsafe_code)]
pub(crate) unsafe trait Zeroable: Copy {}
#[allow(unsafe_code)]
// SAFETY: `u8` is non-ZST and all-zero bytes represent `0u8`.
unsafe impl Zeroable for u8 {}
#[allow(unsafe_code)]
// SAFETY: `u16` is non-ZST and all-zero bytes represent `0u16`.
unsafe impl Zeroable for u16 {}
#[allow(unsafe_code)]
// SAFETY: `u32` is non-ZST and all-zero bytes represent `0u32`.
unsafe impl Zeroable for u32 {}

/// Fallibly allocates a zero-filled `Vec<T>` of length `len` via `alloc_zeroed`,
/// keeping untouched pages demand-zeroed instead of eagerly `memset`-ing them.
/// Returns `Err(())` on allocation failure or size overflow instead of aborting.
pub(crate) fn try_vec_zeroed<T: Zeroable>(len: usize) -> Result<Vec<T>, ()> {
    const { assert!(size_of::<T>() > 0) };
    if len == 0 {
        return Ok(Vec::new());
    }
    let layout = std::alloc::Layout::array::<T>(len).map_err(|_| ())?;
    #[allow(unsafe_code)]
    // SAFETY: `len > 0` and `size_of::<T>() > 0`, so `layout.size() > 0`.
    // `alloc_zeroed` uses the global allocator with the exact alignment and
    // byte size (`len * size_of::<T>() <= isize::MAX`) expected by `Vec` for
    // `capacity == len`, and zeroes every byte (valid per `Zeroable`). `ptr`
    // is checked non-null before passing ownership to `Vec::from_raw_parts`.
    unsafe {
        let ptr = std::alloc::alloc_zeroed(layout).cast::<T>();
        if ptr.is_null() {
            return Err(());
        }
        Ok(Vec::from_raw_parts(ptr, len, len))
    }
}

#[derive(Clone, Debug)]
pub struct AnnexBUnits<'a> {
    bitstream: &'a [u8],
    curr: Option<(usize, usize)>,
}

impl<'a> AnnexBUnits<'a> {
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.curr.is_none()
    }
}

// Keep out of `WelsDecodeBs` / `decode_mt_raw` so SWAR constants stay in registers without spills.
#[inline(never)]
fn find_start_code(bitstream: &[u8], start: usize) -> Option<(usize, usize)> {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;

    let scan_start = start.checked_add(2)?;
    if scan_start >= bitstream.len() {
        return None;
    }

    let tail = &bitstream[scan_start..];
    let (chunks, rem) = tail.as_chunks::<8>();
    // Bit 7 marks whether `bitstream[base - 1]` may be 0 (no false negatives; `z >> 56` from
    // the prior chunk can have borrow-chain false positives such as trailing `00 01`, which
    // are filtered by the exact check below).
    let mut prev_z_hi = if bitstream[scan_start - 1] == 0 {
        0x80u64
    } else {
        0u64
    };
    let mut base = scan_start;

    for chunk in chunks {
        let w = u64::from_le_bytes(*chunk);
        // Mycroft zero/one byte tests (no false negatives; rare borrow-chain false
        // positives such as `01 00 00` are filtered by the exact check below).
        let z = w.wrapping_sub(LO) & !w & HI;
        let x = w ^ LO;
        let o = x.wrapping_sub(LO) & !x & HI;
        let mut mask = ((z << 8) | prev_z_hi) & o;
        prev_z_hi = z >> 56;

        while mask != 0 {
            let p = base + (mask.trailing_zeros() as usize >> 3);
            if bitstream[p] == 1 && bitstream[p - 1] == 0 && bitstream[p - 2] == 0 {
                return if p >= start + 3 && bitstream[p - 3] == 0 {
                    Some((p - 3, p + 1))
                } else {
                    Some((p - 2, p + 1))
                };
            }
            mask &= mask - 1;
        }
        base += 8;
    }

    for (off, &b) in rem.iter().enumerate() {
        if b == 1 {
            let p = base + off;
            if bitstream[p - 1] == 0 && bitstream[p - 2] == 0 {
                return if p >= start + 3 && bitstream[p - 3] == 0 {
                    Some((p - 3, p + 1))
                } else {
                    Some((p - 2, p + 1))
                };
            }
        }
    }

    None
}

impl<'a> Iterator for AnnexBUnits<'a> {
    type Item = &'a [u8];

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        let (start, scan_from) = self.curr?;
        let next = find_start_code(self.bitstream, scan_from);
        self.curr = next;
        let end = match next {
            Some((next_start, _)) => next_start,
            None => self.bitstream.len(),
        };
        Some(&self.bitstream[start..end])
    }
}

pub fn split_annexb_units(bitstream: &[u8]) -> AnnexBUnits<'_> {
    AnnexBUnits {
        bitstream,
        curr: find_start_code(bitstream, 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn find_start_code_ref(bitstream: &[u8], mut i: usize) -> Option<(usize, usize)> {
        let len = bitstream.len();
        while i.saturating_add(2) < len {
            if bitstream[i] == 0 && bitstream[i + 1] == 0 {
                if bitstream[i + 2] == 1 {
                    return Some((i, i + 3));
                } else if i + 3 < len && bitstream[i + 2] == 0 && bitstream[i + 3] == 1 {
                    return Some((i, i + 4));
                }
            }
            if let Some(pos) = bitstream[i + 1..].iter().position(|&b| b == 0) {
                i += 1 + pos;
            } else {
                break;
            }
        }
        None
    }

    #[test]
    fn find_start_code_matches_scalar_reference() {
        let check_buf = |buf: &[u8]| {
            for s in 0..=buf.len() {
                assert_eq!(find_start_code(buf, s), find_start_code_ref(buf, s));
            }
            let mut want = Vec::new();
            let mut curr = find_start_code_ref(buf, 0);
            while let Some((start, scan_from)) = curr {
                let next = find_start_code_ref(buf, scan_from);
                want.push(&buf[start..next.map_or(buf.len(), |(end, _)| end)]);
                curr = next;
            }
            assert_eq!(split_annexb_units(buf).collect::<Vec<_>>(), want);
        };

        assert_eq!(find_start_code(&[0, 0, 1], usize::MAX), None);
        for &case in &[
            &[][..],
            &[0, 0],
            &[0, 0, 1],
            &[0, 0, 0, 1],
            &[0, 0, 0, 0, 1, 0x67],
            &[1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            &[0, 1, 1, 0, 1, 0, 0, 1, 0, 0, 0],
            &[0xFF, 0, 1, 0, 0, 1, 0x61, 0, 0, 0, 1, 0x65],
            &[0, 0, 1, 0, 0, 0, 1, 0, 0, 1],
        ] {
            check_buf(case);
        }

        for sc in [&b"\x00\x00\x01"[..], &b"\x00\x00\x00\x01"[..]] {
            for offset in 0..=12 {
                let mut buf = vec![0xAAu8; offset + sc.len() + 3];
                buf[offset..offset + sc.len()].copy_from_slice(sc);
                check_buf(&buf);
            }
        }

        const ALPHABET: [u8; 8] = [0, 0, 0, 1, 1, 2, 3, 0xFF];
        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next_u64 = || {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            seed.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for _ in 0..200 {
            let len = (next_u64() as usize) % 49;
            let buf: Vec<u8> = (0..len)
                .map(|_| ALPHABET[(next_u64() as usize) % ALPHABET.len()])
                .collect();
            check_buf(&buf);
        }
    }
}
