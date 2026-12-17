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

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]
#![forbid(unsafe_code)]

//! Types shared by the encoder and the decoder.
//!
//! C++: `codec/common/inc/wels_common_defs.h`.

use crate::safe::plane::PlaneCursor;

/// NAL Unit Type (5 bits) per ITU-T H.264 / AVC and Annex G (SVC).
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum EWelsNalUnitType {
    NAL_UNIT_UNSPEC_0 = 0,
    NAL_UNIT_CODED_SLICE = 1,
    NAL_UNIT_CODED_SLICE_DPA = 2,
    NAL_UNIT_CODED_SLICE_DPB = 3,
    NAL_UNIT_CODED_SLICE_DPC = 4,
    NAL_UNIT_CODED_SLICE_IDR = 5,
    NAL_UNIT_SEI = 6,
    NAL_UNIT_SPS = 7,
    NAL_UNIT_PPS = 8,
    NAL_UNIT_AU_DELIMITER = 9,
    NAL_UNIT_END_OF_SEQ = 10,
    NAL_UNIT_END_OF_STR = 11,
    NAL_UNIT_FILLER_DATA = 12,
    NAL_UNIT_SPS_EXT = 13,
    NAL_UNIT_PREFIX = 14,
    NAL_UNIT_SUBSET_SPS = 15,
    NAL_UNIT_DEPTH_PARAM = 16,
    NAL_UNIT_RESV_17 = 17,
    NAL_UNIT_RESV_18 = 18,
    NAL_UNIT_AUX_CODED_SLICE = 19,
    NAL_UNIT_CODED_SLICE_EXT = 20,
    NAL_UNIT_MVC_SLICE_EXT = 21,
    NAL_UNIT_RESV_22 = 22,
    NAL_UNIT_RESV_23 = 23,
    NAL_UNIT_UNSPEC_24 = 24,
    NAL_UNIT_UNSPEC_25 = 25,
    NAL_UNIT_UNSPEC_26 = 26,
    NAL_UNIT_UNSPEC_27 = 27,
    NAL_UNIT_UNSPEC_28 = 28,
    NAL_UNIT_UNSPEC_29 = 29,
    NAL_UNIT_UNSPEC_30 = 30,
    NAL_UNIT_UNSPEC_31 = 31,
}

impl Default for EWelsNalUnitType {
    fn default() -> Self {
        EWelsNalUnitType::NAL_UNIT_UNSPEC_0
    }
}

impl From<i32> for EWelsNalUnitType {
    fn from(val: i32) -> Self {
        match val {
            0 => EWelsNalUnitType::NAL_UNIT_UNSPEC_0,
            1 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE,
            2 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_DPA,
            3 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_DPB,
            4 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_DPC,
            5 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_IDR,
            6 => EWelsNalUnitType::NAL_UNIT_SEI,
            7 => EWelsNalUnitType::NAL_UNIT_SPS,
            8 => EWelsNalUnitType::NAL_UNIT_PPS,
            9 => EWelsNalUnitType::NAL_UNIT_AU_DELIMITER,
            10 => EWelsNalUnitType::NAL_UNIT_END_OF_SEQ,
            11 => EWelsNalUnitType::NAL_UNIT_END_OF_STR,
            12 => EWelsNalUnitType::NAL_UNIT_FILLER_DATA,
            13 => EWelsNalUnitType::NAL_UNIT_SPS_EXT,
            14 => EWelsNalUnitType::NAL_UNIT_PREFIX,
            15 => EWelsNalUnitType::NAL_UNIT_SUBSET_SPS,
            16 => EWelsNalUnitType::NAL_UNIT_DEPTH_PARAM,
            17 => EWelsNalUnitType::NAL_UNIT_RESV_17,
            18 => EWelsNalUnitType::NAL_UNIT_RESV_18,
            19 => EWelsNalUnitType::NAL_UNIT_AUX_CODED_SLICE,
            20 => EWelsNalUnitType::NAL_UNIT_CODED_SLICE_EXT,
            21 => EWelsNalUnitType::NAL_UNIT_MVC_SLICE_EXT,
            22 => EWelsNalUnitType::NAL_UNIT_RESV_22,
            23 => EWelsNalUnitType::NAL_UNIT_RESV_23,
            24 => EWelsNalUnitType::NAL_UNIT_UNSPEC_24,
            25 => EWelsNalUnitType::NAL_UNIT_UNSPEC_25,
            26 => EWelsNalUnitType::NAL_UNIT_UNSPEC_26,
            27 => EWelsNalUnitType::NAL_UNIT_UNSPEC_27,
            28 => EWelsNalUnitType::NAL_UNIT_UNSPEC_28,
            29 => EWelsNalUnitType::NAL_UNIT_UNSPEC_29,
            30 => EWelsNalUnitType::NAL_UNIT_UNSPEC_30,
            31 => EWelsNalUnitType::NAL_UNIT_UNSPEC_31,
            _ => EWelsNalUnitType::NAL_UNIT_UNSPEC_0,
        }
    }
}

/// NAL Reference IDC (2 bits) indicating reference priority.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum EWelsNalRefIdc {
    NRI_PRI_LOWEST = 0,
    NRI_PRI_LOW = 1,
    NRI_PRI_HIGH = 2,
    NRI_PRI_HIGHEST = 3,
}

impl Default for EWelsNalRefIdc {
    fn default() -> Self {
        EWelsNalRefIdc::NRI_PRI_LOWEST
    }
}

/// 1-Byte Base AVC NAL Unit Header.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SNalUnitHeader {
    pub uiForbiddenZeroBit: u8,
    pub uiNalRefIdc: u8,
    pub eNalUnitType: EWelsNalUnitType,
    pub uiReservedOneByte: u8,
}

impl Default for SNalUnitHeader {
    fn default() -> Self {
        Self {
            uiForbiddenZeroBit: 0,
            uiNalRefIdc: 0,
            eNalUnitType: EWelsNalUnitType::NAL_UNIT_UNSPEC_0,
            uiReservedOneByte: 0,
        }
    }
}

/// Extended SVC NAL Unit Header.
#[repr(C)]
#[derive(Debug, Copy, Clone)]
pub struct SNalUnitHeaderExt {
    pub sNalUnitHeader: SNalUnitHeader,
    pub bIdrFlag: bool,
    pub uiPriorityId: u8,
    pub iNoInterLayerPredFlag: i8,
    pub uiDependencyId: u8,
    pub uiQualityId: u8,
    pub uiTemporalId: u8,
    pub bUseRefBasePicFlag: bool,
    pub bDiscardableFlag: bool,
    pub bOutputFlag: bool,
    pub uiReservedThree2Bits: u8,
    pub uiLayerDqId: u8,
    pub bNalExtFlag: bool,
}

impl Default for SNalUnitHeaderExt {
    fn default() -> Self {
        Self {
            sNalUnitHeader: SNalUnitHeader::default(),
            bIdrFlag: false,
            uiPriorityId: 0,
            iNoInterLayerPredFlag: 0,
            uiDependencyId: 0,
            uiQualityId: 0,
            uiTemporalId: 0,
            bUseRefBasePicFlag: false,
            bDiscardableFlag: false,
            bOutputFlag: false,
            uiReservedThree2Bits: 0,
            uiLayerDqId: 0,
            bNalExtFlag: false,
        }
    }
}

/// `EWelsSliceType` — `codec/common/inc/wels_common_defs.h:163`.
///
/// `P_SLICE` is 0 and `I_SLICE` is 2.
#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub enum EWelsSliceType {
    #[default]
    P_SLICE = 0,
    B_SLICE = 1,
    I_SLICE = 2,
    SP_SLICE = 3,
    SI_SLICE = 4,
    #[allow(dead_code)]
    UNKNOWN_SLICE = 5,
}

// ============================================================================
// Macroblock Type Bitflags — `codec/common/inc/wels_common_defs.h`
// ============================================================================

pub const MB_TYPE_INTRA4x4: u32 = 0x0000_0001;
pub const MB_TYPE_INTRA16x16: u32 = 0x0000_0002;
pub const MB_TYPE_INTRA8x8: u32 = 0x0000_0004;
pub const MB_TYPE_16x16: u32 = 0x0000_0008;
pub const MB_TYPE_16x8: u32 = 0x0000_0010;
pub const MB_TYPE_8x16: u32 = 0x0000_0020;
pub const MB_TYPE_8x8: u32 = 0x0000_0040;
pub const MB_TYPE_8x8_REF0: u32 = 0x0000_0080;
pub const MB_TYPE_SKIP: u32 = 0x0000_0100;
pub const MB_TYPE_INTRA_PCM: u32 = 0x0000_0200;
pub const MB_TYPE_INTRA_BL: u32 = 0x0000_0400;
pub const MB_TYPE_DIRECT: u32 = 0x0000_0800;
pub const MB_TYPE_P0L0: u32 = 0x0000_1000;
pub const MB_TYPE_P1L0: u32 = 0x0000_2000;
pub const MB_TYPE_P0L1: u32 = 0x0000_4000;
pub const MB_TYPE_P1L1: u32 = 0x0000_8000;
pub const MB_TYPE_BACKGROUND: u32 = 0x0001_0000;

pub const MB_TYPE_L0: u32 = MB_TYPE_P0L0 | MB_TYPE_P1L0;
pub const MB_TYPE_L1: u32 = MB_TYPE_P0L1 | MB_TYPE_P1L1;
pub const MB_TYPE_INTRA: u32 =
    MB_TYPE_INTRA4x4 | MB_TYPE_INTRA16x16 | MB_TYPE_INTRA8x8 | MB_TYPE_INTRA_PCM;
pub const MB_TYPE_INTER: u32 = MB_TYPE_16x16
    | MB_TYPE_16x8
    | MB_TYPE_8x16
    | MB_TYPE_8x8
    | MB_TYPE_8x8_REF0
    | MB_TYPE_SKIP
    | MB_TYPE_DIRECT;

// ============================================================================
// PSNR — `codec/common/src/utils.cpp:74-125`
// ============================================================================

/// `CONST_FACTOR_PSNR` — utils.cpp:78. `10.0 / log(10.0)`, in `double`.
pub const CONST_FACTOR_PSNR: f64 = 4.342944819032518;

/// `CALC_PSNR` — utils.cpp:79. The multiply `65025.0 * w * h` is `double`; only
/// the final result narrows to `float`.
#[inline]
pub fn CALC_PSNR(w: i32, h: i32, s: i64) -> f32 {
    (CONST_FACTOR_PSNR * (65025.0f64 * w as f64 * h as f64 / s as f64).ln()) as f32
}

/// `WelsCalcPsnr` — `codec/common/src/utils.cpp:101`. The mean-square error of
/// `tar` against `refc` over a `kiWidth` x `kiHeight` rectangle, as a PSNR in dB.
///
/// Returns the `99.99` sentinel for an exact match. `iSqe` accumulates in `i64` and
/// the per-pixel difference is `i32`; both widths are part of the contract.
pub fn calc_psnr(
    tar: &PlaneCursor<'_>,
    refc: &PlaneCursor<'_>,
    kiWidth: i32,
    kiHeight: i32,
) -> f32 {
    let mut iSqe: i64 = 0;

    for y in 0..kiHeight {
        let t = tar.row(y as isize, 0, kiWidth as usize);
        let r = refc.row(y as isize, 0, kiWidth as usize);
        for (a, b) in t.iter().zip(r.iter()) {
            let kiT = *a as i32 - *b as i32;
            iSqe += (kiT * kiT) as i64;
        }
    }
    if iSqe == 0 {
        return 99.99;
    }
    CALC_PSNR(kiWidth, kiHeight, iSqe)
}

#[cfg(test)]
mod psnr_tests {
    use super::*;

    /// Pins the PSNR of identical, bit-flipped, inverted and pseudo-random planes,
    /// and of a pair with distinct strides.
    #[test]
    fn test_wels_calc_psnr_matches_cxx() {
        const W: i32 = 32;
        const H: i32 = 16;
        let n = (W * H) as usize;
        let a: Vec<u8> = (0..n).map(|i| (i * 7) as u8).collect();
        let mut b: Vec<u8> = a.clone();

        let call = |t: &[u8], ts: i32, r: &[u8], rs: i32, w: i32, h: i32| {
            calc_psnr(
                &PlaneCursor::new(t, 0, ts as usize),
                &PlaneCursor::new(r, 0, rs as usize),
                w,
                h,
            )
        };

        // Exactly equal planes return the 99.99 sentinel, not +inf.
        assert_eq!(call(&a, W, &b, W, W, H), 99.99);

        for i in 0..n {
            b[i] = a[i] ^ 1;
        }
        assert!((call(&a, W, &b, W, W, H) - 48.130802).abs() < 1e-4);

        for i in 0..n {
            b[i] = 255 - a[i];
        }
        assert!((call(&a, W, &b, W, W, H) - 4.737283).abs() < 1e-4);

        let mut s: u32 = 12345;
        for i in 0..n {
            s = s.wrapping_mul(1103515245).wrapping_add(12345);
            b[i] = ((s >> 16) & 0xff) as u8;
        }
        assert!((call(&a, W, &b, W, W, H) - 8.052674).abs() < 1e-4);

        // Distinct target and reference strides.
        assert!((call(&a, 40, &b, 48, 20, 8) - 7.720985).abs() < 1e-4);
    }
}
