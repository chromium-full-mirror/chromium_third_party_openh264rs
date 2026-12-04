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
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

//! Exponential-Golomb entropy decoding and bitstream parsing routines —
//! `codec/decoder/core/inc/dec_golomb.h`.

use crate::safe::bits::BsCursor;

// Error and status return codes — `error_code.h`.
pub use crate::decoder::error_code::ERR_NONE;

// Lookup Tables

/// CAVLC Coded Block Pattern (CBP) lookup table for Intra 4x4 macroblocks (YUV 4:2:0).
pub const g_kuiIntra4x4CbpTable: [u8; 48] = [
    47, 31, 15, 0, 23, 27, 29, 30, 7, 11, 13, 14, 39, 43, 45, 46, // 0..15
    16, 3, 5, 10, 12, 19, 21, 26, 28, 35, 37, 42, 44, 1, 2, 4, // 16..31
    8, 17, 18, 20, 24, 6, 9, 22, 25, 32, 33, 34, 36, 40, 38, 41, // 32..47
];

/// CAVLC Coded Block Pattern (CBP) lookup table for Intra 4x4 monochrome macroblocks (YUV 4:0:0).
pub const g_kuiIntra4x4CbpTable400: [u8; 16] =
    [15, 0, 7, 11, 13, 14, 3, 5, 10, 12, 1, 2, 4, 8, 6, 9];

/// CAVLC Coded Block Pattern (CBP) lookup table for Inter macroblocks (YUV 4:2:0).
pub const g_kuiInterCbpTable: [u8; 48] = [
    0, 16, 1, 2, 4, 8, 32, 3, 5, 10, 12, 15, 47, 7, 11, 13, // 0..15
    14, 6, 9, 31, 35, 37, 42, 44, 33, 34, 36, 40, 39, 43, 45, 46, // 16..31
    17, 18, 20, 24, 19, 21, 26, 28, 23, 27, 29, 30, 22, 25, 38, 41, // 32..47
];

/// CAVLC Coded Block Pattern (CBP) lookup table for Inter monochrome macroblocks (YUV 4:0:0).
pub const g_kuiInterCbpTable400: [u8; 16] = [0, 1, 2, 4, 8, 3, 5, 10, 12, 15, 7, 11, 13, 14, 6, 9];

// Helper Functions

/// Reads arbitrary `iNumBits` (1..32) from the bitstream.
#[inline(always)]
pub fn BsGetBits(buf: &[u8], pBs: &mut BsCursor, iNumBits: i32, pCode: &mut u32) -> i32 {
    match pBs.get_bits(buf, iNumBits) {
        Ok(value) => {
            *pCode = value;
            ERR_NONE
        }
        Err(err) => err.0,
    }
}

/// Reads a single bit from the bitstream.
#[inline(always)]
pub fn BsGetOneBit(buf: &[u8], pBs: &mut BsCursor, pCode: &mut u32) -> u32 {
    BsGetBits(buf, pBs, 1, pCode) as u32
}

/// Decodes an unsigned Exponential-Golomb (`ue(v)`) code from the bitstream.
#[inline(always)]
pub fn BsGetUe(buf: &[u8], pBs: &mut BsCursor, pCode: &mut u32) -> u32 {
    match pBs.get_ue(buf) {
        Ok(value) => {
            *pCode = value;
            ERR_NONE as u32
        }
        Err(err) => err.0 as u32,
    }
}

/// Decodes a signed Exponential-Golomb (`se(v)`) code from the bitstream.
#[inline(always)]
pub fn BsGetSe(buf: &[u8], pBs: &mut BsCursor, pCode: &mut i32) -> i32 {
    match pBs.get_se(buf) {
        Ok(value) => {
            *pCode = value;
            ERR_NONE
        }
        Err(err) => err.0,
    }
}

/// Decodes a truncated Exponential-Golomb (`te(v)`) code constrained by range `iRange`.
#[inline(always)]
pub fn BsGetTe0(buf: &[u8], pBs: &mut BsCursor, iRange: i32, pCode: &mut u32) -> i32 {
    // `iRange == 1` consumes no bits, so it is answered even with a spent reader.
    if iRange == 1 {
        *pCode = 0;
        return ERR_NONE;
    }
    match pBs.get_te0(buf, iRange) {
        Ok(value) => {
            *pCode = value;
            ERR_NONE
        }
        Err(err) => err.0,
    }
}

/// Checks whether additional RBSP syntax elements remain before `rbsp_trailing_bits()`.
#[inline(always)]
pub fn CheckMoreRBSPData(pBsAux: &BsCursor) -> bool {
    // A state query, not a read: no buffer needed.
    pBsAux.check_more_rbsp_data()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::bit_stream::{BsReader, DecInitBits, READER_SLOP, RawDataBuffer};

    /// The reader family reads `READER_SLOP` bytes past the RBSP, so the tests
    /// supply it.
    fn with_slop(payload: &[u8]) -> Vec<u8> {
        let mut v = payload.to_vec();
        v.extend_from_slice(&[0u8; READER_SLOP]);
        v
    }

    #[test]
    fn test_bs_get_ue_values() {
        // Bitstream encoding:
        // '1' (0b10000000 = 0x80) -> codeNum = 0
        // '010' (0b01000000 = 0x40) -> codeNum = 1
        // '011' (0b01100000 = 0x60) -> codeNum = 2
        // '00100' (0b00100000 = 0x20) -> codeNum = 3
        let buf = with_slop(&[0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        let mut bs = BsReader::default();

        let err = DecInitBits(&mut bs, &RawDataBuffer::from_vec(buf.clone()), 0, 64);
        assert_eq!(err, ERR_NONE);

        let mut code: u32 = 999;
        let ret = BsGetUe(&buf, &mut bs.cursor, &mut code);
        assert_eq!(ret, ERR_NONE as u32);
        assert_eq!(code, 0);
    }

    #[test]
    fn test_bs_get_se_values() {
        // '010' = ue(1) -> se(+1)
        // '011' = ue(2) -> se(-1)
        let buf = with_slop(&[0b01001100, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        let mut bs = BsReader::default();

        DecInitBits(&mut bs, &RawDataBuffer::from_vec(buf.clone()), 0, 64);

        let mut se_code1: i32 = 0;
        let ret1 = BsGetSe(&buf, &mut bs.cursor, &mut se_code1);
        assert_eq!(ret1, ERR_NONE);
        assert_eq!(se_code1, 1);

        let mut se_code2: i32 = 0;
        let ret2 = BsGetSe(&buf, &mut bs.cursor, &mut se_code2);
        assert_eq!(ret2, ERR_NONE);
        assert_eq!(se_code2, -1);
    }

    #[test]
    fn test_bs_get_te0() {
        let buf = with_slop(&[0b10100000, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]);
        let mut bs = BsReader::default();

        DecInitBits(&mut bs, &RawDataBuffer::from_vec(buf.clone()), 0, 64);

        let mut code: u32 = 99;
        // iRange = 1: returns 0 directly without bit consumption
        let ret = BsGetTe0(&buf, &mut bs.cursor, 1, &mut code);
        assert_eq!(ret, ERR_NONE);
        assert_eq!(code, 0);

        // iRange = 2: reads 1 bit (which is '1') -> code = 1 ^ 1 = 0
        let ret2 = BsGetTe0(&buf, &mut bs.cursor, 2, &mut code);
        assert_eq!(ret2, ERR_NONE);
        assert_eq!(code, 0);
    }
}
