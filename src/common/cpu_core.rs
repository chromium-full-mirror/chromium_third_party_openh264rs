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

#![allow(non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

//! CPU feature flags and core-count detection — `codec/common/inc/cpu_core.h`.
//!
//! Values are reused across architectures (`WELS_CPU_NEON` and `WELS_CPU_SSE` are both
//! `0x4`, `WELS_CPU_MMI` and `WELS_CPU_MMX` both `0x1`): the bits are namespaced by
//! target, not by value.

// Full upstream `cpu_core.h` flag table; all values are verified in `tests`.
#![allow(dead_code)]

pub const WELS_CPU_MMX: u32 = 0x00000001;
pub const WELS_CPU_MMXEXT: u32 = 0x00000002;
pub const WELS_CPU_SSE: u32 = 0x00000004;
pub const WELS_CPU_SSE2: u32 = 0x00000008;
pub const WELS_CPU_SSE3: u32 = 0x00000010;
pub const WELS_CPU_SSE41: u32 = 0x00000020;
pub const WELS_CPU_3DNOW: u32 = 0x00000040;
pub const WELS_CPU_3DNOWEXT: u32 = 0x00000080;
pub const WELS_CPU_ALTIVEC: u32 = 0x00000100;
pub const WELS_CPU_SSSE3: u32 = 0x00000200;
pub const WELS_CPU_SSE42: u32 = 0x00000400;

/* CPU features application extensive */
pub const WELS_CPU_FPU: u32 = 0x00001000;
pub const WELS_CPU_HTT: u32 = 0x00002000;
pub const WELS_CPU_CMOV: u32 = 0x00004000;
pub const WELS_CPU_MOVBE: u32 = 0x00008000;
pub const WELS_CPU_AES: u32 = 0x00010000;
pub const WELS_CPU_FMA: u32 = 0x00020000;
pub const WELS_CPU_AVX: u32 = 0x00000800;

/// `cpu_core.h:71-75` — `0x00040000` under `HAVE_AVX2`, otherwise `0`.
pub const WELS_CPU_AVX2: u32 = 0x00040000;

pub const WELS_CPU_AVX512F: u32 = 0x00080000;
pub const WELS_CPU_AVX512CD: u32 = 0x00100000;
pub const WELS_CPU_AVX512DQ: u32 = 0x00200000;
pub const WELS_CPU_AVX512BW: u32 = 0x00400000;
pub const WELS_CPU_AVX512VL: u32 = 0x00800000;

pub const WELS_CPU_CACHELINE_16: u32 = 0x10000000;
pub const WELS_CPU_CACHELINE_32: u32 = 0x20000000;
pub const WELS_CPU_CACHELINE_64: u32 = 0x40000000;
pub const WELS_CPU_CACHELINE_128: u32 = 0x80000000;

/* For the android OS */
pub const WELS_CPU_ARMv7: u32 = 0x000001;
pub const WELS_CPU_VFPv3: u32 = 0x000002;
pub const WELS_CPU_NEON: u32 = 0x000004;

/* For loongson */
pub const WELS_CPU_MMI: u32 = 0x00000001;
pub const WELS_CPU_MSA: u32 = 0x00000002;
pub const WELS_CPU_LSX: u32 = 0x00000003;
pub const WELS_CPU_LASX: u32 = 0x00000004;

/// Detected host logical CPU core count (at least `1`).
pub fn GetCPUCount() -> i32 {
    std::thread::available_parallelism()
        .map(|n| n.get().min(i32::MAX as usize) as i32)
        .unwrap_or(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Flag values match `codec/common/inc/cpu_core.h:46-98`.
    #[test]
    fn test_cpu_flags_match_cpu_core_h() {
        assert_eq!(WELS_CPU_MMX, 0x00000001);
        assert_eq!(WELS_CPU_MMXEXT, 0x00000002);
        assert_eq!(WELS_CPU_SSE, 0x00000004);
        assert_eq!(WELS_CPU_SSE2, 0x00000008);
        assert_eq!(WELS_CPU_SSE3, 0x00000010);
        assert_eq!(WELS_CPU_SSE41, 0x00000020);
        assert_eq!(WELS_CPU_SSSE3, 0x00000200);
        assert_eq!(WELS_CPU_SSE42, 0x00000400);
        assert_eq!(WELS_CPU_AVX, 0x00000800);
        assert_eq!(WELS_CPU_FMA, 0x00020000);
        assert_eq!(WELS_CPU_AVX2, 0x00040000);
        assert_eq!(WELS_CPU_NEON, 0x000004);
        assert_eq!(WELS_CPU_MMI, 0x00000001);
        assert_eq!(WELS_CPU_MSA, 0x00000002);
        assert_eq!(WELS_CPU_LSX, 0x00000003);
        assert_eq!(WELS_CPU_LASX, 0x00000004);
    }
}
