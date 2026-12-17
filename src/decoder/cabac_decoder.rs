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

//! CABAC decoder engine — `cabac_decoder.h`, `cabac_decoder.cpp`.
//!
//! # Read extents
//!
//! Only two functions load bytes; nothing else in this file touches the buffer. Every
//! `Decode*` entry point reaches it through [`Read32BitsCabac`] alone.
//!
//! [`InitCabacDecEngineFromBS`] — the 5-byte prime, max index `len + 2`.
//! `curr = pos - remaining_bytes` with `remaining_bytes = ((-left_bits) >> 3) + 2 ∈
//! [0, 4]` (`left_bits ∈ [-16, 15]` on every path that reaches here), guarded by
//! `curr <= len - 2`, then loads `curr[0..=4]`. **Needs `avail >= len + 3`**, so this is
//! the one site that takes the wider [`RawDataBuffer::window_from`] window rather than
//! the RBSP one, and it reads through `get`: a violated contract is an error return, not
//! a panic and not a read past the allocation.
//!
//! [`Read32BitsCabac`] — the 4/3/2/1 end ladder, max index `len - 1`, because its
//! selector is measured against `pBuffEnd`:
//!
//! | `iLeftBytes` | loads | largest index |
//! |---|---|---|
//! | `<= 0` | none — error return | — |
//! | `1` / `2` / `3` | `curr[0..n)` | `curr + n - 1 = len - 1` |
//! | `>= 4` | `curr[0..4)` | `curr + 3 <= len - 1` |
//!
//! It needs `avail >= len` and nothing more, so it takes a slice of exactly `len` bytes
//! ([`RawDataBuffer::rbsp_window`]) and `buf.len()` *is* `pBuffEnd - pBuffStart`.
//! `iLeftBytes` is genuinely negative in practice: init leaves the position at
//! `curr + 5 <= len + 3`, so a stream truncated into its first CABAC bytes enters the
//! ladder at `-3`, takes the `<= 0` arm and returns `ERR_CABAC_NO_BS_TO_READ` having
//! loaded nothing. The predicate is therefore the **comparison** `pos >= len` and not a
//! subtraction: `len - pos` in `usize` would wrap to a huge positive and select the
//! 4-byte arm.
//!
//! [`RestoreCabacDecEngineToBS`] loads nothing — position only.
//!
//! `len` = `cursor.len()` = `pBuffEnd - pBuffStart`, the logical RBSP end. The readable
//! extent past it is derived from the owning [`RawDataBuffer`] at call time
//! (`window_from`); `window.len() >= len + 4` structurally, since `WelsDecodeBs` sizes
//! every payload with four bytes to spare, which covers the prime's `len + 2`.
#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![forbid(unsafe_code)]

pub const WELS_CABAC_HALF: u32 = 0x01FE;
pub const WELS_CABAC_QUARTER: u32 = 0x0100;
/// Bit position of the LSB of the 9-bit active CABAC interval inside `uiOffset`.
///
/// Layout of `uiOffset` (`u64`):
/// - bits `48..=40`: active 9-bit interval (`low < range << 40`)
/// - bits `39..=(s + 1)`: lookahead bitstream bits (`bits_left = 39 - s`)
/// - bit `s`: trailing sentinel `1` bit (`0..=39`)
/// - bits `(s - 1)..=0`: zeros
///
/// Shifting left on renorm/bypass moves the sentinel upward; `(low as u32) == 0` fires
/// once `s >= 32` (every ~32 bits consumed — half as often as a 16-bit refill) with
/// `2..=7` lookahead bits still buffered, eliminating the `iBitsLeft` register completely.
const ACTIVE_SHIFT: u32 = 40;
pub use crate::common::cabac_tables::{
    WELS_CONTEXT_COUNT, g_kiCabacGlobalContextIdx, g_kuiCabacRangeLps, g_kuiStateTransTable,
};
pub const WELS_QP_MAX: i32 = 51;

use crate::decoder::error_code::{
    ERR_CABAC_NO_BS_TO_READ, ERR_CABAC_UNEXPECTED_VALUE, ERR_INFO_INVALID_ACCESS,
    ERR_LEVEL_MB_DATA, ERR_NONE, GENERATE_ERROR_NO,
};

pub const I_SLICE: u8 = 2;

pub use crate::common::macros::WELS_CLIP3_I32 as WELS_CLIP3;

pub const g_kRenormTable256: [u8; 256] = [
    6, 6, 6, 6, 6, 6, 6, 6, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4,
    3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

pub const g_kMvdBinPos2Ctx: [i16; 8] = [0, 1, 2, 3, 3, 3, 3, 3];

/// Packed CABAC context state: `(uiState << 1) | uiMPS` (`0..=127`).
///
/// Storing state and MPS in a single byte halves context-table footprint (920 B → 460 B)
/// and lets [`CABAC_RANGE_LPS_FLAT`] and [`CABAC_NEXT_STATE`] execute without branches.
#[repr(transparent)]
#[derive(Debug, Copy, Clone, PartialEq, Eq, Default)]
pub struct SWelsCabacCtx(pub u8);

impl SWelsCabacCtx {
    #[inline(always)]
    pub const fn new(state: u8, mps: u8) -> Self {
        Self(((state & 0x3f) << 1) | (mps & 1))
    }
}

/// Single-base lookup table struct so every inlined `decode_bin` shares one RIP-relative
/// base register across all three table accesses.
#[repr(C)]
struct CabacTables {
    /// Branchless renormalization shift for `new_range in 0..512`:
    /// `0` for `new_range >= 256` and `g_kRenormTable256[new_range]` (`1..=6`) for `< 256`.
    norm_shift: [u8; 512],
    /// Flat LPS range indexed by `((range & 0xC0) << 1) + ctx.0` (max `384 + 255 = 639 < 640`,
    /// so Rust elides the bounds check without an extra `& 0x7F` mask).
    range_lps: [u8; 640],
    /// Unified 256-byte context transition table indexed by `flipped = is_lps ? !ctx.0 : ctx.0`:
    /// - `0..=127` (MPS): MPS transition (`flipped & 1 == mps == decoded bit`)
    /// - `128..=255` (LPS, `255 - ctx.0`): LPS transition including the `state == 0` MPS flip
    ///   (`flipped & 1 == mps ^ 1 == decoded bit`)
    next_state: [u8; 256],
}

const fn build_cabac_tables() -> CabacTables {
    let mut norm_shift = [0u8; 512];
    let mut r = 0usize;
    while r < 256 {
        norm_shift[r] = g_kRenormTable256[r];
        r += 1;
    }

    let mut range_lps = [0u8; 640];
    let mut q = 0usize;
    while q < 4 {
        let mut sm = 0usize;
        while sm < 128 {
            range_lps[(q << 7) + sm] = g_kuiCabacRangeLps[sm >> 1][q];
            sm += 1;
        }
        q += 1;
    }

    let mut next_state = [0u8; 256];
    let mut sm = 0usize;
    while sm < 128 {
        let state = sm >> 1;
        let mps = (sm & 1) as u8;
        // MPS: flipped == sm
        next_state[sm] = (g_kuiStateTransTable[state][1] << 1) | mps;
        // LPS: flipped == !sm (255 - sm); flip MPS when state == 0
        let lps_mps = mps ^ if state == 0 { 1 } else { 0 };
        next_state[sm ^ 0xFF] = (g_kuiStateTransTable[state][0] << 1) | lps_mps;
        sm += 1;
    }

    CabacTables {
        norm_shift,
        range_lps,
        next_state,
    }
}

static CABAC_TABLES: CabacTables = build_cabac_tables();

/// The decoder context's four CABAC model tables — `sWelsCabacContexts`'s own type.
pub type CabacModelTables = [[[SWelsCabacCtx; WELS_CONTEXT_COUNT]; WELS_QP_MAX as usize + 1]; 4];

/// The arithmetic-decoding engine state — a **detached position**.
///
/// `uiRange` and `uiOffset` are the arithmetic state (`uiOffset` packs the 9 active
/// bits, the buffered lookahead bits, and a trailing sentinel `1` bit whose position
/// encodes `bits_left`); `pos` replaces the C++ pointer triple
/// `pBuffStart`/`pBuffCurr`/`pBuffEnd`. The buffer is the caller's and is passed per
/// call, and its RBSP end is `buf.len()` of the window ([`RawDataBuffer::rbsp_window`]).
///
/// `SWelsCabacDecEngine::default()` zeroes this at allocation, and a zeroed
/// engine is inert rather than null-pointered: `pos = 0` with an empty window takes the
/// ladder's error arm.
#[repr(C)]
#[derive(Debug, Copy, Clone, Default, PartialEq, Eq)]
pub struct SWelsCabacDecEngine {
    pub uiOffset: u64,
    pub pos: usize,
    pub uiRange: u32,
}

pub use crate::decoder::bit_stream::{BsReader, RawDataBuffer};

const fn build_cabac_model_tables() -> CabacModelTables {
    let mut contexts = [[[SWelsCabacCtx(0); WELS_CONTEXT_COUNT]; WELS_QP_MAX as usize + 1]; 4];
    let mut iModel = 0;
    while iModel < 4 {
        let mut iQp = 0i32;
        while iQp <= WELS_QP_MAX {
            let mut iIdx = 0;
            while iIdx < WELS_CONTEXT_COUNT {
                let m = g_kiCabacGlobalContextIdx[iIdx][iModel][0] as i32;
                let n = g_kiCabacGlobalContextIdx[iIdx][iModel][1] as i32;
                let iPreCtxState = WELS_CLIP3(((m * iQp) >> 4) + n, 1, 126);
                let (uiStateIdx, uiValMps) = if iPreCtxState <= 63 {
                    ((63 - iPreCtxState) as u8, 0)
                } else {
                    ((iPreCtxState - 64) as u8, 1)
                };
                contexts[iModel][iQp as usize][iIdx] = SWelsCabacCtx::new(uiStateIdx, uiValMps);
                iIdx += 1;
            }
            iQp += 1;
        }
        iModel += 1;
    }
    contexts
}

pub static G_WELS_CABAC_CONTEXTS: CabacModelTables = build_cabac_model_tables();

#[inline]
pub fn WelsCabacContextInit(
    active: &mut [SWelsCabacCtx; WELS_CONTEXT_COUNT],
    eSliceType: u8,
    iCabacInitIdc: i32,
    iQp: i32,
) {
    let iIdx = if eSliceType as i32 == I_SLICE as i32 {
        0
    } else {
        (iCabacInitIdc + 1) as usize
    };
    let qp_idx = iQp as usize;
    let model_idx = iIdx;
    *active = G_WELS_CABAC_CONTEXTS[model_idx][qp_idx];
}

// 2. Decoding engine initialization
/// Primes the engine from the CAVLC cursor's position — the only place in this module
/// that reads past the RBSP (`len + 2`, needing `avail >= len + 3`).
///
/// # The rewind cannot underflow
///
/// `curr = pos - remaining_bytes` with `remaining_bytes ∈ [0, 4]` (from
/// `left_bits ∈ [-16, 15]`). Every path into this function has primed the cursor since
/// the last write to `pos` — `DecInitBits` → `BsCursor::init` sets `pos = 4` for the
/// slice-header path, and `InitReadBits` → `init_read_bits` does `pos += 4` for the
/// I_PCM re-entry — and both leave **`pos >= 4`**. The bound is tight: a cursor primed
/// and not yet advanced gives `pos = 4, remaining_bytes = 4`, landing exactly on
/// `curr = 0`.
#[inline]
pub fn InitCabacDecEngineFromBS(
    pDecEngine: &mut SWelsCabacDecEngine,
    pBsAux: &mut BsReader,
    raw: &RawDataBuffer,
) -> i32 {
    {
        let pos = pBsAux.cursor.pos() as isize;
        let len = pBsAux.cursor.len() as isize;
        let iRemainingBits = -pBsAux.cursor.left_bits();
        let iRemainingBytes = ((iRemainingBits >> 3) + 2) as isize;
        debug_assert!(
            (0..=4).contains(&iRemainingBytes),
            "left_bits {} out of [-16, 15]",
            pBsAux.cursor.left_bits()
        );
        debug_assert!(
            pos >= iRemainingBytes,
            "CABAC init rewind underflows: pos {} - {} (a primed cursor has pos >= 4)",
            pos,
            iRemainingBytes
        );
        let iCurr = pos - iRemainingBytes;
        // `pCurr >= pEndBuf - 1`, in offsets. Signed on both sides so a zero-length
        // window compares rather than wraps.
        if iCurr >= len - 1 {
            return ERR_INFO_INVALID_ACCESS;
        }
        let curr = iCurr as usize;

        // The wider window, derived from the owning buffer at call time. The guard above
        // bounds `curr <= len - 2`, so `curr + 5 <= len + 3 <= window.len()`; the `get`
        // is therefore unreachable-None, and routes a violated contract to the error
        // path instead of past the end of the allocation.
        let buf = raw.window_from(pBsAux.start);
        let b = match buf.get(curr..curr + 5) {
            Some(b) => b,
            None => return ERR_INFO_INVALID_ACCESS,
        };

        let mut uiOffset = ((b[0] as u64) << 16) | ((b[1] as u64) << 8) | (b[2] as u64);
        uiOffset <<= 16;
        uiOffset |= ((b[3] as u64) << 8) | (b[4] as u64);

        // Place the 40 primed bits at `48..=9` (9 active bits at `48..=40`, 31 lookahead
        // bits at `39..=9`) with the trailing sentinel `1` at bit `8` (`bits_left = 31`).
        pDecEngine.uiOffset = ((uiOffset << 1) | 1) << 8;
        pDecEngine.pos = curr + 5;
        pDecEngine.uiRange = WELS_CABAC_HALF;
        pBsAux.cursor.hand_off_to_cabac();

        ERR_NONE
    }
}

/// Hands the position back to the CAVLC cursor. Loads nothing; only the position moves.
///
/// # The rewind cannot underflow either
///
/// `pos - (bits_left >> 3)` with `bits_left <= 63` (init sets 31; `Read32BitsCabac`
/// adds at most 32 before any consumer subtracts), so the rewind is at most 7 bytes.
/// The quantity is invariant under a refill — `pos += k` and `bits_left += 8k` cancel —
/// and only *increases* under renormalisation, starting from `curr + 5 - 3 = curr + 2`.
/// On the error path `bits_left` goes negative, the arithmetic shift goes negative and
/// the position moves *forward*, which is why this is done in `isize` and cast once.
#[inline]
pub fn RestoreCabacDecEngineToBS(pDecEngine: &mut SWelsCabacDecEngine, pBsAux: &mut BsReader) {
    {
        let bits_left = pDecEngine.bits_left();
        let back = (bits_left >> 3) as isize;
        let pos = pDecEngine.pos as isize - back;
        debug_assert!(pos >= 0, "CABAC restore rewind underflows: pos {}", pos);
        pDecEngine.pos = pos as usize;
        pDecEngine.uiOffset = 0;
        pBsAux.cursor.restore_from_cabac(pDecEngine.pos);
    }
}

// 3. Actual decoding
/// The refill — the 4/3/2/1 end ladder, bounded by `len - 1`.
///
/// `win` is the RBSP window ([`RawDataBuffer::rbsp_window`]): `win.len()` **is** the C++
/// `pBuffEnd - pBuffStart`, so the selector is the slice's own length and the engine
/// computes no extent of its own.
///
/// The `pos >= win.len()` test is `iLeftBytes <= 0` written as a comparison rather than a
/// subtraction: `pos` legitimately exceeds `win.len()` after init on a truncated stream,
/// and `win.len() - pos` in `usize` would wrap to a huge positive and select the 4-byte
/// arm.
///
/// The arms use `first_chunk::<N>()` so the width is a *type* and the bounds checks fold.
/// `>= 4` is tested first to put the common case at the top; the four widths are a
/// disjoint partition, so the order is free. The final `else` is `tail.len() == 1` — `0`
/// was rejected by the guard above — and its `tail[0]` folds on that fact.
///
/// Refills are deliberately outlined behind the `#[cold] #[inline(never)]` helper
/// (`refill_cabac_sentinel`) so the hot bin decoders stay small; `#[inline(always)]`
/// inlines `Read32BitsCabac` into that cold helper without an extra call frame.
#[inline(always)]
pub fn Read32BitsCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    uiValue: &mut u32,
    iNumBitsRead: &mut i32,
) -> i32 {
    {
        let pos = pDecEngine.pos;
        *iNumBitsRead = 0;
        *uiValue = 0;
        if pos >= win.len() {
            return GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ);
        }
        let tail = &win[pos..];
        let (v, n, width) = if let Some(b) = tail.first_chunk::<4>() {
            (u32::from_be_bytes(*b), 32, 4)
        } else if let Some(b) = tail.first_chunk::<3>() {
            (
                ((b[0] as u32) << 16) | ((b[1] as u32) << 8) | (b[2] as u32),
                24,
                3,
            )
        } else if let Some(b) = tail.first_chunk::<2>() {
            (((b[0] as u32) << 8) | (b[1] as u32), 16, 2)
        } else {
            (tail[0] as u32, 8, 1)
        };
        *uiValue = v;
        pDecEngine.pos = pos + width;
        *iNumBitsRead = n;
        ERR_NONE
    }
}

#[cold]
#[inline(never)]
fn refill_cabac_sentinel(win: &[u8], pos: usize, low: u64) -> Result<(usize, u64), i32> {
    let s = low.trailing_zeros();
    if s >= 64 {
        return Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_CABAC_NO_BS_TO_READ,
        ));
    }
    let mut tmp = SWelsCabacDecEngine {
        uiOffset: low,
        pos,
        uiRange: 0,
    };
    let mut uiVal: u32 = 0;
    let mut iNumBitsRead: i32 = 0;
    let iErrorInfo = Read32BitsCabac(win, &mut tmp, &mut uiVal, &mut iNumBitsRead);
    if iNumBitsRead > 0 {
        let n = iNumBitsRead as u32;
        // Clear the old sentinel at bit `s` (>= 32), insert `n` new bits at `s..=(s - n + 1)`,
        // and place the new sentinel at bit `s - n` (>= 0).
        let clean_low = low ^ (1u64 << s);
        let s_new = s - n;
        let refilled = clean_low | ((((uiVal as u64) << 1) | 1) << s_new);
        if iErrorInfo != 0 && s_new >= ACTIVE_SHIFT {
            return Err(iErrorInfo);
        }
        Ok((tmp.pos, refilled))
    } else {
        if iErrorInfo != 0 && s >= ACTIVE_SHIFT {
            return Err(iErrorInfo);
        }
        Ok((tmp.pos, low))
    }
}

#[cold]
#[inline(never)]
fn decode_exp_bypass_vals(
    win: &[u8],
    pos: usize,
    range: u32,
    low: u64,
    mut iCount: i32,
) -> Result<(u32, usize, u64), i32> {
    let mut eng = SWelsCabacDecEngine {
        uiOffset: low,
        pos,
        uiRange: range,
    };
    let mut iSymTmp: i32 = 0;
    let mut iSymTmp2: i32 = 0;

    loop {
        let uiCode = eng.decode_bypass(win)?;
        if uiCode == 1 {
            iSymTmp += 1 << iCount;
            iCount += 1;
        }
        if uiCode == 0 || iCount == 16 {
            break;
        }
    }

    if iCount == 16 {
        return Err(GENERATE_ERROR_NO(
            ERR_LEVEL_MB_DATA,
            ERR_CABAC_UNEXPECTED_VALUE,
        ));
    }

    while iCount > 0 {
        iCount -= 1;
        let uiCode = eng.decode_bypass(win)?;
        iSymTmp2 = (iSymTmp2 << 1) | (uiCode as i32);
    }

    Ok(((iSymTmp + iSymTmp2) as u32, eng.pos, eng.uiOffset))
}

impl SWelsCabacDecEngine {
    /// Number of buffered lookahead bits below the 9-bit active interval.
    #[inline(always)]
    pub fn bits_left(&self) -> i32 {
        if self.uiOffset == 0 {
            0
        } else {
            (ACTIVE_SHIFT as i32 - 1) - (self.uiOffset.trailing_zeros() as i32)
        }
    }

    /// Decodes one context-adaptive bin with branchless LPS/MPS selection and renorm.
    #[inline(always)]
    pub fn decode_bin(&mut self, win: &[u8], ctx: &mut SWelsCabacCtx) -> Result<u32, i32> {
        let state_mps = ctx.0;
        let range = self.uiRange;
        let low = self.uiOffset;

        let idx = ((range as usize & 0xC0) << 1) + (state_mps as usize);
        let range_lps = CABAC_TABLES.range_lps[idx] as u32;
        let range_mps = range.wrapping_sub(range_lps);
        let range_mps_shifted = (range_mps as u64) << ACTIVE_SHIFT;

        let is_lps = low >= range_mps_shifted;
        let new_low =
            core::hint::select_unpredictable(is_lps, low.wrapping_sub(range_mps_shifted), low);
        let new_range = core::hint::select_unpredictable(is_lps, range_lps, range_mps);
        let flipped = core::hint::select_unpredictable(is_lps, !state_mps, state_mps);

        ctx.0 = CABAC_TABLES.next_state[flipped as usize];
        let bit = (flipped & 1) as u32;

        let renorm = CABAC_TABLES.norm_shift[(new_range as usize) & 0x1FF] as u32;
        self.uiRange = new_range << renorm;
        let shifted_low = new_low << renorm;
        if (shifted_low as u32) == 0 {
            let (new_pos, refilled_low) = refill_cabac_sentinel(win, self.pos, shifted_low)?;
            self.pos = new_pos;
            self.uiOffset = refilled_low;
        } else {
            self.uiOffset = shifted_low;
        }
        Ok(bit)
    }

    /// Decodes one equiprobable bypass bin without branching on the decoded bit.
    #[inline(always)]
    pub fn decode_bypass(&mut self, win: &[u8]) -> Result<u32, i32> {
        let low2 = self.uiOffset << 1;
        let range_shifted = (self.uiRange as u64) << ACTIVE_SHIFT;
        let is_one = low2 >= range_shifted;
        let one_mask = (is_one as u64).wrapping_neg();
        let next_low = low2.wrapping_sub(range_shifted & one_mask);
        if (next_low as u32) == 0 {
            let (new_pos, refilled_low) = refill_cabac_sentinel(win, self.pos, next_low)?;
            self.pos = new_pos;
            self.uiOffset = refilled_low;
        } else {
            self.uiOffset = next_low;
        }
        Ok(is_one as u32)
    }

    /// Decodes one bypass sign bit and conditionally negates `val` without branching.
    #[inline(always)]
    pub fn decode_bypass_sign(&mut self, win: &[u8], val: i32) -> Result<i32, i32> {
        let low2 = self.uiOffset << 1;
        let range_shifted = (self.uiRange as u64) << ACTIVE_SHIFT;
        let is_neg = low2 >= range_shifted;
        let neg_mask = (is_neg as u64).wrapping_neg();
        let next_low = low2.wrapping_sub(range_shifted & neg_mask);
        if (next_low as u32) == 0 {
            let (new_pos, refilled_low) = refill_cabac_sentinel(win, self.pos, next_low)?;
            self.pos = new_pos;
            self.uiOffset = refilled_low;
        } else {
            self.uiOffset = next_low;
        }
        let sign_mask = neg_mask as i32;
        Ok((val ^ sign_mask).wrapping_sub(sign_mask))
    }

    #[inline(always)]
    pub fn decode_exp_bypass(&mut self, win: &[u8], iCount: i32) -> Result<u32, i32> {
        let (val, new_pos, new_low) =
            decode_exp_bypass_vals(win, self.pos, self.uiRange, self.uiOffset, iCount)?;
        self.pos = new_pos;
        self.uiOffset = new_low;
        Ok(val)
    }

    #[inline(always)]
    pub fn decode_ueg_level(&mut self, win: &[u8], ctx: &mut SWelsCabacCtx) -> Result<u32, i32> {
        let mut uiCode: u32 = 0;
        while uiCode < 13 {
            if self.decode_bin(win, ctx)? == 0 {
                return Ok(uiCode);
            }
            uiCode += 1;
        }
        let suffix = self.decode_exp_bypass(win, 0)?;
        Ok(13 + suffix)
    }

    #[inline(always)]
    pub fn decode_unary_bin(
        &mut self,
        win: &[u8],
        pBinCtx: &mut [SWelsCabacCtx],
        iCtxOffset: usize,
    ) -> Result<u32, i32> {
        if self.decode_bin(win, &mut pBinCtx[0])? == 0 {
            return Ok(0);
        }
        let ctx_tail = &mut pBinCtx[iCtxOffset];
        let mut sym_val: u32 = 0;
        loop {
            let code = self.decode_bin(win, ctx_tail)?;
            sym_val += 1;
            if code == 0 {
                return Ok(sym_val);
            }
        }
    }

    #[inline(always)]
    pub fn decode_ueg_mv(
        &mut self,
        win: &[u8],
        pBinCtx: &mut [SWelsCabacCtx; 4],
    ) -> Result<u32, i32> {
        if self.decode_bin(win, &mut pBinCtx[0])? == 0 {
            return Ok(0);
        }
        let mut uiCount: usize = 1;
        let mut code: u32 = 0;
        let mut uiTmp: u32;
        loop {
            let ctx_offset = g_kMvdBinPos2Ctx[uiCount] as usize;
            uiCount += 1;
            uiTmp = self.decode_bin(win, &mut pBinCtx[ctx_offset & 3])?;
            code += 1;
            if uiTmp == 0 || uiCount == 8 {
                break;
            }
        }
        if uiTmp != 0 {
            let suffix = self.decode_exp_bypass(win, 3)?;
            code += suffix + 1;
        }
        Ok(code)
    }
}

#[inline(always)]
pub fn DecodeBinCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    pBinCtx: &mut SWelsCabacCtx,
    uiBit: &mut u32,
) -> i32 {
    match pDecEngine.decode_bin(win, pBinCtx) {
        Ok(bit) => {
            *uiBit = bit;
            ERR_NONE
        }
        Err(err) => err,
    }
}

#[inline(always)]
pub fn DecodeTerminateCabac(
    win: &[u8],
    pDecEngine: &mut SWelsCabacDecEngine,
    uiBinVal: &mut u32,
) -> i32 {
    let uiRange = pDecEngine.uiRange - 2;
    let uiOffset = pDecEngine.uiOffset;

    if uiOffset >= ((uiRange as u64) << ACTIVE_SHIFT) {
        *uiBinVal = 1;
    } else {
        *uiBinVal = 0;
        // Renorm
        if uiRange < WELS_CABAC_QUARTER {
            let iRenorm = g_kRenormTable256[(uiRange as u8) as usize] as u32;
            pDecEngine.uiRange = uiRange << iRenorm;
            let shifted_low = uiOffset << iRenorm;
            if (shifted_low as u32) == 0 {
                match refill_cabac_sentinel(win, pDecEngine.pos, shifted_low) {
                    Ok((new_pos, refilled_low)) => {
                        pDecEngine.pos = new_pos;
                        pDecEngine.uiOffset = refilled_low;
                        return ERR_NONE;
                    }
                    Err(err) => return err,
                }
            }
            pDecEngine.uiOffset = shifted_low;
            return ERR_NONE;
        } else {
            pDecEngine.uiRange = uiRange;
            return ERR_NONE;
        }
    }
    ERR_NONE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_context::SWelsDecoderContext;

    #[test]
    fn test_renorm_table_bounds() {
        assert_eq!(g_kRenormTable256.len(), 256);
        assert_eq!(g_kRenormTable256[0], 6);
        assert_eq!(g_kRenormTable256[7], 6);
        assert_eq!(g_kRenormTable256[8], 5);
        assert_eq!(g_kRenormTable256[128], 1);
        assert_eq!(g_kRenormTable256[255], 1);
    }

    #[test]
    fn test_cabac_global_init() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.eSliceType = crate::decoder::slice::EWelsSliceType::I_SLICE;
        WelsCabacContextInit(
            &mut ctx.inline_worker.cabac_ctx,
            crate::decoder::slice::EWelsSliceType::I_SLICE as u8,
            0,
            26,
        );
        // The active contexts *are* the model row the two indices select.
        assert_eq!(
            ctx.inline_worker.cabac_ctx.as_ref(),
            &G_WELS_CABAC_CONTEXTS[0][26]
        );
    }

    // -----------------------------------------------------------------------
    // The CAVLC↔CABAC handoff: both readers live in one position space, and the
    // handoff is a `usize` in each direction.
    // -----------------------------------------------------------------------

    use crate::decoder::bit_stream::{DecInitBits, READER_SLOP};

    /// An RBSP buffer with standard decoder parsing slack headroom.
    fn rbsp_with_slack(payload: &[u8]) -> Vec<u8> {
        let mut v = payload.to_vec();
        v.extend_from_slice(&[0u8; READER_SLOP + 1]);
        v
    }

    #[test]
    fn cavlc_to_cabac_and_back_restores_the_cursor_at_a_known_offset() {
        // 16 bytes of RBSP; the CAVLC side consumes 20 bits, so the handoff
        // happens mid-byte with a partially-spent accumulator — the case where
        // `iRemainingBytes`'s rewind actually does something.
        let payload: [u8; 16] = [
            0xA5, 0x3C, 0x91, 0x08, 0xFF, 0x00, 0x7E, 0x12, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE,
            0xF0, 0x11,
        ];
        let raw = RawDataBuffer::from_vec(rbsp_with_slack(&payload));
        let mut bs = BsReader::default();
        let mut engine = SWelsCabacDecEngine::default();

        {
            let err = DecInitBits(&mut bs, &raw, 0, (payload.len() * 8) as i32);
            assert_eq!(err, ERR_NONE);

            let (b, cursor) = bs.split(&raw);
            for n in [8, 8, 4] {
                cursor.get_bits(b, n).expect("20 bits of a 16-byte RBSP");
            }
            let bits_consumed = 20;
            // Where the CAVLC side stands: `pos` is the refill point, and the
            // accumulator holds the bits between the two.
            let pos_before = bs.cursor.pos();
            let left_before = bs.cursor.left_bits();

            assert_eq!(
                InitCabacDecEngineFromBS(&mut engine, &mut bs, &raw),
                ERR_NONE
            );

            // The engine started where the *bits* had got to, not where the
            // refill pointer had: `curr = pos - ((-left_bits >> 3) + 2)`, and it
            // primed five bytes from there.
            let remaining_bytes = (((-left_before) >> 3) + 2) as usize;
            assert_eq!(engine.pos, pos_before - remaining_bytes + 5);
            assert_eq!(engine.bits_left(), 31);
            assert_eq!(engine.uiRange, WELS_CABAC_HALF);
            // The handoff spent the cursor's accumulator, and the position is
            // untouched until the engine gives it back.
            assert_eq!(bs.cursor.left_bits(), 0);
            assert_eq!(bs.cursor.pos(), pos_before);

            // Consume some bins so the engine's position is genuinely its own,
            // then hand back.
            let win = raw.rbsp_window(&bs);
            assert_eq!(
                win.len(),
                payload.len(),
                "the window is the RBSP, not the allocation"
            );
            let mut ctx = SWelsCabacCtx::new(20, 1);
            let mut bit: u32 = 0;
            for _ in 0..64 {
                assert_eq!(
                    DecodeBinCabac(win, &mut engine, &mut ctx, &mut bit),
                    ERR_NONE
                );
            }
            let engine_pos = engine.pos;
            let engine_bits = engine.bits_left();

            RestoreCabacDecEngineToBS(&mut engine, &mut bs);

            // One `usize`, both directions, and the full cursor state after it.
            assert_eq!(engine.pos, engine_pos - ((engine_bits >> 3) as usize));
            assert_eq!(bs.cursor.pos(), engine.pos);
            assert_eq!(bs.cursor.cur_bits(), 0);
            assert_eq!(bs.cursor.left_bits(), 0);
            assert_eq!(bs.cursor.cavlc_bit_pos_state(), 0);
            assert_eq!(engine.bits_left(), 0);
            // `len`/`bits` describe the RBSP and must survive the whole trip.
            assert_eq!(bs.cursor.len(), payload.len());
            assert_eq!(bs.cursor.bits(), (payload.len() * 8) as i32);

            // And the cursor is usable again: re-prime and read.
            let (b, cursor) = bs.split(&raw);
            assert_eq!(
                crate::decoder::bit_stream::InitReadBits(b, cursor, 1),
                ERR_NONE
            );
            assert!(cursor.get_bits(b, 8).is_ok());
            let _ = bits_consumed;
        }
    }

    #[test]
    fn the_end_ladder_stops_at_the_rbsp_and_never_reads_the_slack() {
        // The ladder is bounded by `len`, not by `avail`. Drive the engine off
        // the end of a short RBSP and assert it errors with the position at
        // `len` rather than walking into the slack bytes the allocation has.
        let payload: [u8; 8] = [0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF];
        let buf = rbsp_with_slack(&payload);
        let mut engine = SWelsCabacDecEngine::default();
        let win = &buf[..payload.len()];

        {
            let mut value: u32 = 0;
            let mut bits: i32 = 0;
            // Walk the ladder from the last four bytes down: 4, then 3/2/1.
            engine.pos = 4;
            assert_eq!(
                Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                ERR_NONE
            );
            assert_eq!((bits, engine.pos), (32, 8));
            // At the end: no bytes left, error, nothing loaded, position frozen.
            assert_eq!(
                Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ)
            );
            assert_eq!((value, bits, engine.pos), (0, 0, 8));

            for (start, want_bits, want_pos) in [(5usize, 24, 8), (6, 16, 8), (7, 8, 8)] {
                engine.pos = start;
                assert_eq!(
                    Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                    ERR_NONE
                );
                assert_eq!((bits, engine.pos), (want_bits, want_pos));
            }

            // `pos` past the end — reachable after init on a truncated stream,
            // where `iLeftBytes` is negative. The comparison form must take the
            // error arm; a `usize` subtraction would wrap and select the 4-byte
            // load.
            for start in [9usize, 12, 64] {
                engine.pos = start;
                assert_eq!(
                    Read32BitsCabac(win, &mut engine, &mut value, &mut bits),
                    GENERATE_ERROR_NO(ERR_LEVEL_MB_DATA, ERR_CABAC_NO_BS_TO_READ)
                );
                assert_eq!(engine.pos, start);
            }
        }
    }

    #[test]
    fn init_rejects_a_position_at_the_end_guard_rather_than_reading_there() {
        // The guard is `pCurr >= pEndBuf - 1`, and the rewind is what puts
        // `pCurr` behind `pos`. A cursor parked at the very end of a short RBSP
        // must be refused, not primed.
        let payload: [u8; 5] = [0x80, 0x00, 0x00, 0x00, 0x00];
        let raw = RawDataBuffer::from_vec(rbsp_with_slack(&payload));
        let mut bs = BsReader::default();
        let mut engine = SWelsCabacDecEngine::default();
        {
            assert_eq!(
                DecInitBits(&mut bs, &raw, 0, (payload.len() * 8) as i32),
                ERR_NONE
            );
            // Park the cursor one past the end so the rewind lands on the guard:
            // at pos == len with left_bits == 0, remaining_bytes == 2 and
            // curr == len - 2 is still inside.
            bs.cursor.set_pos(payload.len() + 1);
            bs.cursor.restore_from_cabac(payload.len() + 1); // left_bits = 0
            assert_eq!(
                InitCabacDecEngineFromBS(&mut engine, &mut bs, &raw),
                ERR_INFO_INVALID_ACCESS
            );
            // Nothing was written into the engine.
            assert_eq!(engine, SWelsCabacDecEngine::default());
        }
    }
}
