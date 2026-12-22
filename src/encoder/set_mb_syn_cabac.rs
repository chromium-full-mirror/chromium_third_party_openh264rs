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

//! # CABAC Binary Arithmetic Encoding Engine
//!
//! C++: `codec/encoder/core/inc/set_mb_syn_cabac.h`,
//! `codec/encoder/core/src/set_mb_syn_cabac.cpp`.
//!
//! The Context-Adaptive Binary Arithmetic Coding (CABAC) entropy encoder for
//! H.264 / AVC: the 64-bit low register (`cabac_low_t`), the context state models
//! (`SStateCtx` / `SCabacCtx`), regular bin decisions, equiprobable and Exp-Golomb
//! bypass coding, the slice terminating symbol and RBSP flush, and carry propagation
//! across output bytes.

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
// ============================================================================
// Constants & Bit-Width Definitions
// ============================================================================
#![forbid(unsafe_code)]
use crate::encoder::encoder_context::sWelsEncCtx;

/// Maximum Quantization Parameter (QP) defined in H.264 standard.
pub const WELS_QP_MAX: i32 = 51;

use crate::common::cabac_tables::{
    g_kiCabacGlobalContextIdx, g_kuiCabacRangeLps, g_kuiStateTransTable,
};

/// Number of CABAC contexts actually indexed by the encoder (`0..276`, Tables 9-12..9-21).
/// Contexts `276..460` are for interlaced field coding and the 8x8 transform, neither of
/// which this encoder emits.
pub const ENC_CONTEXT_COUNT: usize = 276;

/// Internal arithmetic coding lower interval register type (64-bit unsigned).
pub type cabac_low_t = u64;

/// Total bit-width of the `cabac_low_t` arithmetic interval register (64 bits).
pub const CABAC_LOW_WIDTH: usize = cabac_low_t::BITS as usize;

// ============================================================================
// Data Structures
// ============================================================================

/// Packed representation of a CABAC probability context model state and MPS flag.
///
/// Bit layout of `m_uiStateMps`:
/// - Bit 0: Most Probable Symbol (`MPS`, either `0` or `1`).
/// - Bits 1..6: Probability State Index $\sigma \in [0, 63]$.
/// - Bit 7: Always 0.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct SStateCtx {
    pub m_uiStateMps: u8,
}

impl SStateCtx {
    #[inline(always)]
    pub const fn new(ui_state_mps: u8) -> Self {
        Self {
            m_uiStateMps: ui_state_mps,
        }
    }
}

/// Output-buffer cursor state, kept separate from the context array and arithmetic
/// registers so cold flush calls never alias `m_sStateCtx` or `m_uiRange`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct CabacOut {
    /// Offset of this slice's first byte in the output buffer, not the allocation's
    /// base. `PropagateCarry`'s backward walk stops here.
    pub buf_start: usize,
    /// One past the last byte the caller intends the coder to use.
    pub buf_end: usize,
    /// Current byte-write cursor, as an offset into the output buffer.
    pub buf_cur: usize,
    /// Whether any write exceeded buffer capacity.
    pub overflow: bool,
}

impl CabacOut {
    /// Returns whether any write exceeded buffer capacity.
    #[inline(always)]
    pub fn is_overflow(&self) -> bool {
        self.overflow || self.buf_cur > self.buf_end
    }
}

/// Full runtime state of the CABAC binary arithmetic encoding engine.
///
/// The arithmetic registers and [`CabacOut`] sit together at the front (first 56 bytes on
/// 64-bit targets), followed by the 276 active context states.
#[repr(C)]
#[derive(Copy, Clone, Debug)]
pub struct SCabacCtx {
    /// 64-bit arithmetic coding lower bound interval register ($L$).
    pub m_uiLow: cabac_low_t,
    /// Number of valid active bits accumulated in `m_uiLow`.
    pub m_iLowBitCnt: i32,
    /// Number of pending renormalization left-shifts.
    pub m_iRenormCnt: i32,
    /// Current arithmetic coding interval range ($R \in [256, 510]$).
    pub m_uiRange: u32,
    /// Detached output-buffer cursor and overflow flag.
    pub out: CabacOut,
    /// Array of 276 packed probability context model state machines (`0..276`).
    pub m_sStateCtx: [SStateCtx; ENC_CONTEXT_COUNT],
}

impl Default for SCabacCtx {
    fn default() -> Self {
        Self {
            m_uiLow: 0,
            m_iLowBitCnt: 0,
            m_iRenormCnt: 0,
            m_uiRange: 0,
            out: CabacOut::default(),
            m_sStateCtx: [SStateCtx { m_uiStateMps: 0 }; ENC_CONTEXT_COUNT],
        }
    }
}

impl SCabacCtx {
    /// Returns whether any write exceeded buffer capacity.
    #[inline(always)]
    pub fn is_overflow(&self) -> bool {
        self.out.is_overflow()
    }

    /// Explicitly sets the overflow status.
    #[inline(always)]
    pub fn set_overflow(&mut self, overflow: bool) {
        self.out.overflow = overflow;
    }

    /// Copies the four hot arithmetic registers into a by-value [`CabacEngine`].
    #[inline(always)]
    pub fn begin_local(&self) -> CabacEngine {
        CabacEngine {
            low: self.m_uiLow,
            bit_cnt: self.m_iLowBitCnt,
            renorm_cnt: self.m_iRenormCnt,
            range: self.m_uiRange,
        }
    }

    /// Commits a [`CabacEngine`] back into this context.
    #[inline(always)]
    pub fn end_local(&mut self, eng: CabacEngine) {
        self.m_uiLow = eng.low;
        self.m_iLowBitCnt = eng.bit_cnt;
        self.m_iRenormCnt = eng.renorm_cnt;
        self.m_uiRange = eng.range;
    }
}

/// Register-resident copy of [`SCabacCtx`]'s four arithmetic registers, used alongside
/// `&mut CabacOut` and `&mut SStateCtx` so cold flushes never alias contexts or `range`.
#[derive(Copy, Clone, Debug, Default)]
pub struct CabacEngine {
    pub low: cabac_low_t,
    pub bit_cnt: i32,
    pub renorm_cnt: i32,
    pub range: u32,
}

impl CabacEngine {
    #[inline(always)]
    pub fn update_low(&mut self, buf: &mut [u8], out: &mut CabacOut) {
        let total = self.bit_cnt + self.renorm_cnt;
        if total < (CABAC_LOW_WIDTH as i32) {
            self.bit_cnt = total;
            self.low = self.low.wrapping_shl(self.renorm_cnt as u32);
        } else {
            let (low, new_cnt) =
                flush_low_nontrivial(buf, out, self.low, self.bit_cnt, self.renorm_cnt);
            self.low = low;
            self.bit_cnt = new_cnt;
        }
        self.renorm_cnt = 0;
    }

    /// Encodes one regular bin against `ctx` without repeating context bounds checks or
    /// duplicating the `range_lps` lookup across the MPS/LPS arms.
    #[inline(always)]
    pub fn encode_decision(
        &mut self,
        buf: &mut [u8],
        out: &mut CabacOut,
        ctx: &mut SStateCtx,
        bin: u32,
    ) {
        let sm = ctx.m_uiStateMps;
        let range = self.range;
        let row = ENC_TABLES.range_lps[sm as usize];
        let range_lps = (row >> ((range >> 3) & 24)) & 0xFF;
        let range_mps = range.wrapping_sub(range_lps);
        if (sm & 1) == (bin as u8) {
            let need_renorm = range_mps < 256;
            self.range = if need_renorm {
                range_mps << 1
            } else {
                range_mps
            };
            self.renorm_cnt += i32::from(need_renorm);
            ctx.m_uiStateMps = ENC_TABLES.next_mps[sm as usize];
        } else {
            ctx.m_uiStateMps = ENC_TABLES.next_lps[sm as usize];
            self.update_low(buf, out);
            self.low = self.low.wrapping_add(range_mps as u64);
            let renorm = ENC_TABLES.clz5[(range_lps >> 3) as usize] as u32;
            self.range = range_lps << renorm;
            self.renorm_cnt = renorm as i32;
        }
    }

    /// Encodes one equiprobable bypass bin (`bin` is `0` or `1`).
    #[inline(always)]
    pub fn encode_bypass_one(&mut self, buf: &mut [u8], out: &mut CabacOut, bin: u32) {
        let mask = bin.wrapping_neg();
        self.renorm_cnt += 1;
        self.update_low(buf, out);
        self.low = self.low.wrapping_add((mask & self.range) as u64);
    }

    /// Encodes an order-`exp_bits` unsigned Exp-Golomb bypass suffix without taking the
    /// address of `self` (so the caller's registers stay unspilled).
    #[inline(always)]
    pub fn encode_ue_bypass(
        &mut self,
        buf: &mut [u8],
        out: &mut CabacOut,
        exp_bits: i32,
        val: u32,
    ) {
        let (low, bit_cnt) = encode_ue_bypass_scalars(
            buf,
            out,
            self.low,
            self.bit_cnt,
            self.renorm_cnt,
            self.range,
            exp_bits,
            val,
        );
        self.low = low;
        self.bit_cnt = bit_cnt;
        self.renorm_cnt = 0;
    }
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn encode_ue_bypass_scalars(
    buf: &mut [u8],
    out: &mut CabacOut,
    low: cabac_low_t,
    bit_cnt: i32,
    renorm_cnt: i32,
    range: u32,
    exp_bits: i32,
    val: u32,
) -> (cabac_low_t, i32) {
    let mut eng = CabacEngine {
        low,
        bit_cnt,
        renorm_cnt,
        range,
    };
    let mut suf = val as i32;
    let mut k = exp_bits;
    loop {
        if suf >= (1 << k) {
            eng.encode_bypass_one(buf, out, 1);
            suf -= 1 << k;
            k += 1;
        } else {
            eng.encode_bypass_one(buf, out, 0);
            while k > 0 {
                k -= 1;
                eng.encode_bypass_one(buf, out, ((suf >> k) & 1) as u32);
            }
            break;
        }
    }
    (eng.low, eng.bit_cnt)
}

// ============================================================================
// Lookup Tables
// ============================================================================

/// 5-bit count-leading-zeros lookup table for LPS range renormalization shifts.
const CLZ5_TABLE: [u8; 32] = [
    6, 5, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// Single-base lookup table so every inlined bin decision shares one base register and
/// indexes directly by packed `state_mps: u8` with no bounds checks or re-packing.
#[repr(C)]
struct CabacEncTables {
    /// Four `qRangeIdx = 0..4` LPS ranges packed as bytes of a `u32`, indexed by
    /// `state_mps: u8` so the load depends only on `state_mps` and not on `range`
    /// (breaking the L1D load out of the loop-carried `range` dependency chain).
    range_lps: [u32; 256],
    /// Next packed `(state << 1) | mps` after an MPS bin, indexed by `state_mps: u8`.
    next_mps: [u8; 256],
    /// Next packed `(state << 1) | mps` after an LPS bin (including the `state == 0` flip).
    next_lps: [u8; 256],
    /// LPS renormalization shift (`1..=6`), indexed by `range_lps >> 3`.
    clz5: [u8; 32],
}

const fn build_enc_tables() -> CabacEncTables {
    let mut range_lps = [0u32; 256];
    let mut next_mps = [0u8; 256];
    let mut next_lps = [0u8; 256];

    let mut sm = 0usize;
    while sm < 128 {
        let state = sm >> 1;
        let mps = (sm & 1) as u8;
        let packed = (g_kuiCabacRangeLps[state][0] as u32)
            | ((g_kuiCabacRangeLps[state][1] as u32) << 8)
            | ((g_kuiCabacRangeLps[state][2] as u32) << 16)
            | ((g_kuiCabacRangeLps[state][3] as u32) << 24);
        range_lps[sm] = packed;
        range_lps[sm | 128] = packed;
        let m = (g_kuiStateTransTable[state][1] << 1) | mps;
        let flip = if state == 0 { 1u8 } else { 0u8 };
        let l = (g_kuiStateTransTable[state][0] << 1) | (mps ^ flip);
        next_mps[sm] = m;
        next_mps[sm | 128] = m;
        next_lps[sm] = l;
        next_lps[sm | 128] = l;
        sm += 1;
    }

    CabacEncTables {
        range_lps,
        next_mps,
        next_lps,
        clz5: CLZ5_TABLE,
    }
}

static ENC_TABLES: CabacEncTables = build_enc_tables();

// ============================================================================
// Core Arithmetic Functions
// ============================================================================

/// Traverses backwards from `iBufCur - 1` towards `iBufStart`, propagating a carry bit.
///
/// If byte `buf[iBufCur - 1]` overflows (`0xFF + 1 = 0x00`), the carry bit ripples
/// backwards to the preceding byte until a non-overflowing byte is incremented.
///
/// Two properties of the loop condition are load-bearing:
///
/// * It is `>`, not `>=`, and is checked before the decrement, so `iBufCur - 1` is
///   only ever evaluated where `iBufCur > iBufStart >= 0`. On `usize` the alternative
///   wraps to `usize::MAX`.
/// * The bound is `iBufStart`, the slice's first byte, not `0`: the walk must not
///   cross into a previous slice's bytes.
///
/// The `!= 0` early exit stops the ripple at the first byte that was not `0xFF`;
/// memory safety does not depend on it.
#[cold]
#[inline(never)]
pub fn PropagateCarry(buf: &mut [u8], mut iBufCur: usize, iBufStart: usize) {
    if iBufStart >= buf.len() {
        return;
    }
    iBufCur = iBufCur.min(buf.len());
    while iBufCur > iBufStart {
        iBufCur -= 1;
        let val = buf[iBufCur].wrapping_add(1);
        buf[iBufCur] = val;
        if val != 0 {
            break;
        }
    }
}

/// Inverse of [`PropagateCarry`]: subtracts 1 with borrow walking backwards from
/// `iBufCur - 1` towards `iBufStart`, restoring any carried `0x00` bytes back to `0xFF`
/// and decrementing the first non-zero byte.
#[inline]
pub fn UnpropagateCarry(buf: &mut [u8], mut iBufCur: usize, iBufStart: usize) {
    if iBufStart >= buf.len() {
        return;
    }
    iBufCur = iBufCur.min(buf.len());
    while iBufCur > iBufStart {
        iBufCur -= 1;
        let prev = buf[iBufCur];
        buf[iBufCur] = prev.wrapping_sub(1);
        if prev != 0 {
            break;
        }
    }
}

const fn build_enc_cabac_contexts()
-> [[[SStateCtx; ENC_CONTEXT_COUNT]; (WELS_QP_MAX + 1) as usize]; 4] {
    let mut contexts = [[[SStateCtx::new(0); ENC_CONTEXT_COUNT]; (WELS_QP_MAX + 1) as usize]; 4];
    let mut iModel = 0;
    while iModel < 4 {
        let mut iQp = 0;
        while iQp <= (WELS_QP_MAX as usize) {
            let mut iIdx = 0;
            while iIdx < ENC_CONTEXT_COUNT {
                let m = g_kiCabacGlobalContextIdx[iIdx][iModel][0] as i32;
                let n = g_kiCabacGlobalContextIdx[iIdx][iModel][1] as i32;
                let raw = ((m * (iQp as i32)) >> 4) + n;
                let iPreCtxState = if raw < 1 {
                    1
                } else if raw > 126 {
                    126
                } else {
                    raw
                };
                let (uiStateIdx, uiValMps) = if iPreCtxState <= 63 {
                    ((63 - iPreCtxState) as u8, 0u8)
                } else {
                    ((iPreCtxState - 64) as u8, 1u8)
                };
                contexts[iModel][iQp][iIdx] =
                    SStateCtx::new((uiStateIdx as u32 * 2 + uiValMps as u32) as u8);
                iIdx += 1;
            }
            iQp += 1;
        }
        iModel += 1;
    }
    contexts
}

pub static G_WELS_ENC_CABAC_CONTEXTS: [[[SStateCtx; ENC_CONTEXT_COUNT];
    (WELS_QP_MAX + 1) as usize]; 4] = build_enc_cabac_contexts();

/// Initializes the slice's active context models from a precomputed table.
#[inline]
pub fn WelsCabacContextInitFromContexts(
    pCbCtx: &mut SCabacCtx,
    contexts: &[[[SStateCtx; ENC_CONTEXT_COUNT]; (WELS_QP_MAX + 1) as usize]; 4],
    eSliceType: i32,
    iGlobalQp: i32,
    iModel: i32,
) {
    let iIdx = if eSliceType == 2 {
        0usize
    } else {
        (iModel + 1) as usize
    };
    let qp = (iGlobalQp.clamp(0, WELS_QP_MAX)) as usize;
    let model_idx = iIdx.min(3);
    pCbCtx.m_sStateCtx.copy_from_slice(&contexts[model_idx][qp]);
}

/// `WelsCabacContextInit` — set_mb_syn_cabac.cpp:86. Copies the model row for
/// this slice type and QP into the slice's own [`ENC_CONTEXT_COUNT`] (276) context states.
pub extern "C" fn WelsCabacContextInit(pCtx: &sWelsEncCtx, pCbCtx: &mut SCabacCtx, iModel: i32) {
    let pEncCtx = pCtx;
    WelsCabacContextInitFromContexts(
        pCbCtx,
        &G_WELS_ENC_CABAC_CONTEXTS,
        pEncCtx.eSliceType as i32,
        pEncCtx.iGlobalQp,
        iModel,
    );
}

/// Prepares the CABAC arithmetic encoding engine registers at the beginning of a slice NAL unit.
///
/// `iStart` is the slice's first byte as an offset into the output buffer, and
/// `iEnd` the caller's intended limit.
pub extern "C" fn WelsCabacEncodeInit(pCbCtx: &mut SCabacCtx, iStart: usize, iEnd: usize) {
    pCbCtx.m_uiLow = 0;
    pCbCtx.m_iLowBitCnt = 9;
    pCbCtx.m_iRenormCnt = 0;
    pCbCtx.m_uiRange = 510;
    pCbCtx.out = CabacOut {
        buf_start: iStart,
        buf_end: iEnd,
        buf_cur: iStart,
        overflow: iStart > iEnd,
    };
}

/// Flushes accumulated bits from `uiLow` to the output bitstream when bit capacity
/// reaches/exceeds 64 bits. Takes only scalar state and [`CabacOut`] so callers can keep
/// `m_sStateCtx` and `m_uiRange` live across the call without aliasing.
#[cold]
#[inline(never)]
fn flush_low_nontrivial(
    buf: &mut [u8],
    out: &mut CabacOut,
    mut uiLow: cabac_low_t,
    mut iLowBitCnt: i32,
    mut iRenormCnt: i32,
) -> (cabac_low_t, i32) {
    let end_limit = out.buf_end.min(buf.len());
    let mut iBufCur = out.buf_cur;
    let mut overflow = out.overflow;
    let buf_start = out.buf_start;

    loop {
        let kiInc = (CABAC_LOW_WIDTH as i32) - 1 - iLowBitCnt;
        uiLow = uiLow.wrapping_shl(kiInc as u32);
        if (uiLow & (1u64 << ((CABAC_LOW_WIDTH as u32) - 1))) != 0 && !overflow {
            PropagateCarry(buf, iBufCur, buf_start);
        }

        if !overflow && end_limit.saturating_sub(iBufCur) >= 6 {
            let bytes = (uiLow >> 15).to_be_bytes();
            buf[iBufCur..iBufCur + 6].copy_from_slice(&bytes[2..8]);
        } else {
            overflow = true;
        }
        iBufCur = iBufCur.saturating_add(6);

        iRenormCnt -= kiInc;
        iLowBitCnt = 15;
        uiLow &= (1u64 << iLowBitCnt) - 1;

        if (iLowBitCnt + iRenormCnt) <= ((CABAC_LOW_WIDTH as i32) - 1) {
            break;
        }
    }

    out.buf_cur = iBufCur;
    out.overflow = overflow;
    (
        uiLow.wrapping_shl(iRenormCnt as u32),
        iLowBitCnt + iRenormCnt,
    )
}

/// Inline fast path for updating the 64-bit lower bound register `m_uiLow`.
#[inline(always)]
pub fn WelsCabacEncodeUpdateLow_(buf: &mut [u8], pCbCtx: &mut SCabacCtx) {
    let bit_cnt = pCbCtx.m_iLowBitCnt;
    let renorm = pCbCtx.m_iRenormCnt;
    let total = bit_cnt + renorm;
    if total < (CABAC_LOW_WIDTH as i32) {
        pCbCtx.m_iLowBitCnt = total;
        pCbCtx.m_uiLow = pCbCtx.m_uiLow.wrapping_shl(renorm as u32);
    } else {
        let (low, new_cnt) =
            flush_low_nontrivial(buf, &mut pCbCtx.out, pCbCtx.m_uiLow, bit_cnt, renorm);
        pCbCtx.m_uiLow = low;
        pCbCtx.m_iLowBitCnt = new_cnt;
    }
    pCbCtx.m_iRenormCnt = 0;
}

/// Encodes a regular context-modeled binary symbol (`uiBin`).
///
/// `iCtx` must be in `[0, ENC_CONTEXT_COUNT - 1]`.
#[inline(always)]
pub fn WelsCabacEncodeDecision(buf: &mut [u8], pCbCtx: &mut SCabacCtx, iCtx: i32, uiBin: u32) {
    let mut eng = pCbCtx.begin_local();
    let SCabacCtx {
        ref mut out,
        m_sStateCtx: ref mut ctx,
        ..
    } = *pCbCtx;
    eng.encode_decision(buf, out, &mut ctx[iCtx as usize], uiBin);
    pCbCtx.end_local(eng);
}

/// Encodes an equiprobable bypass binary decision ($p = 0.5$).
#[inline(always)]
pub fn WelsCabacEncodeBypassOne(buf: &mut [u8], pCbCtx: &mut SCabacCtx, uiBin: i32) {
    let mut eng = pCbCtx.begin_local();
    eng.encode_bypass_one(buf, &mut pCbCtx.out, uiBin as u32);
    pCbCtx.end_local(eng);
}

/// Encodes terminating syntax elements (`end_of_slice_flag` or `I_PCM` type).
#[inline]
pub fn WelsCabacEncodeTerminate(buf: &mut [u8], pCbCtx: &mut SCabacCtx, uiBin: u32) {
    pCbCtx.m_uiRange = pCbCtx.m_uiRange.wrapping_sub(2);
    if uiBin != 0 {
        WelsCabacEncodeUpdateLow_(buf, pCbCtx);
        pCbCtx.m_uiLow = pCbCtx.m_uiLow.wrapping_add(pCbCtx.m_uiRange as u64);

        let kiRenormAmount: i32 = 7;
        pCbCtx.m_uiRange = 2 << (kiRenormAmount as u32);
        pCbCtx.m_iRenormCnt = kiRenormAmount;

        WelsCabacEncodeUpdateLow_(buf, pCbCtx);
        pCbCtx.m_uiLow |= 0x80;
    } else {
        let kiRenormAmount = ((pCbCtx.m_uiRange >> 8) ^ 1) as i32;
        pCbCtx.m_uiRange <<= kiRenormAmount as u32;
        pCbCtx.m_iRenormCnt += kiRenormAmount;
    }
}

/// Encodes an unsigned integer via multi-bin Exp-Golomb bypass coding.
#[inline]
pub fn WelsCabacEncodeUeBypass(buf: &mut [u8], pCbCtx: &mut SCabacCtx, iExpBits: i32, uiVal: u32) {
    let mut eng = pCbCtx.begin_local();
    eng.encode_ue_bypass(buf, &mut pCbCtx.out, iExpBits, uiVal);
    pCbCtx.end_local(eng);
}

/// Finalizes and flushes the CABAC bitstream at the end of a slice NAL unit.
#[inline]
pub fn WelsCabacEncodeFlush(buf: &mut [u8], pCbCtx: &mut SCabacCtx) {
    WelsCabacEncodeTerminate(buf, pCbCtx, 1);

    let mut uiLow = pCbCtx.m_uiLow;
    let mut iLowBitCnt = pCbCtx.m_iLowBitCnt;
    let out = &mut pCbCtx.out;
    let mut iBufCur = out.buf_cur;

    let shift = (CABAC_LOW_WIDTH as i32) - 1 - iLowBitCnt;
    if shift >= 0 && shift < 64 {
        uiLow = uiLow.wrapping_shl(shift as u32);
    }
    if (uiLow & (1u64 << ((CABAC_LOW_WIDTH as u32) - 1))) != 0 && !out.overflow {
        PropagateCarry(buf, iBufCur, out.buf_start);
    }
    let end_limit = out.buf_end.min(buf.len());
    // One byte per iteration while `iLowBitCnt -= 8` stays
    // non-negative — at most 7, since `iLowBitCnt <= 63`.
    loop {
        iLowBitCnt -= 8;
        if iLowBitCnt < 0 {
            break;
        }
        if !out.overflow && iBufCur < end_limit {
            buf[iBufCur] = (uiLow >> ((CABAC_LOW_WIDTH as u32) - 9)) as u8;
        } else {
            out.overflow = true;
        }
        iBufCur += 1;
        uiLow = uiLow.wrapping_shl(8);
    }

    out.buf_cur = iBufCur;
}

/// Returns the current byte write cursor, as an offset into the
/// output buffer.
#[inline(always)]
pub fn WelsCabacEncodePos(pCbCtx: &SCabacCtx) -> usize {
    pCbCtx.out.buf_cur
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cabac_encode_init_and_flush() {
        let mut cb_ctx = SCabacCtx::default();
        let mut buf = vec![0u8; 1024];
        let len = buf.len();

        WelsCabacEncodeInit(&mut cb_ctx, 0, len);
        assert_eq!(cb_ctx.m_uiLow, 0);
        assert_eq!(cb_ctx.m_iLowBitCnt, 9);
        assert_eq!(cb_ctx.m_uiRange, 510);
        assert_eq!(cb_ctx.out.buf_cur, 0);

        WelsCabacEncodeBypassOne(&mut buf, &mut cb_ctx, 1);
        WelsCabacEncodeBypassOne(&mut buf, &mut cb_ctx, 0);

        WelsCabacEncodeFlush(&mut buf, &mut cb_ctx);
        assert!(WelsCabacEncodePos(&cb_ctx) > 0);
    }

    /// The walk stops at `out.buf_start`, leaving the byte below it — a previous
    /// slice's — alone.
    #[test]
    fn test_propagate_carry() {
        let mut buf = [5u8, 0xFFu8, 0u8];
        PropagateCarry(&mut buf, 2, 0);
        assert_eq!(buf[0], 6);
        assert_eq!(buf[1], 0);

        // Same bytes, but the slice starts at 1. The 0xFF still wraps, and the
        // carry out of it must be dropped rather than reaching buf[0].
        let mut buf = [5u8, 0xFFu8, 0u8];
        PropagateCarry(&mut buf, 2, 1);
        assert_eq!(buf[1], 0);
        assert_eq!(buf[0], 5, "carry escaped below out.buf_start");

        // The degenerate case the comparison exists for: cur == start, where a
        // `pos - 1` would wrap a usize.
        let mut buf = [0xFFu8; 2];
        PropagateCarry(&mut buf, 0, 0);
        assert_eq!(buf, [0xFF, 0xFF]);
    }

    #[test]
    fn test_cabac_undersized_buffer_overflow() {
        let mut cb_ctx = SCabacCtx::default();
        let mut buf = vec![0u8; 2]; // Undersized buffer: only 2 bytes!
        WelsCabacEncodeInit(&mut cb_ctx, 0, buf.len());

        for i in 0i32..100 {
            WelsCabacEncodeBypassOne(&mut buf, &mut cb_ctx, i & 1);
        }
        WelsCabacEncodeFlush(&mut buf, &mut cb_ctx);

        assert!(cb_ctx.is_overflow());
    }

    #[test]
    fn test_enc_tables_match_normative() {
        for sm in 0u8..=255 {
            let idx = sm as usize;
            let mirror = (sm ^ 0x80) as usize;
            assert_eq!(ENC_TABLES.range_lps[idx], ENC_TABLES.range_lps[mirror]);
            assert_eq!(ENC_TABLES.next_mps[idx], ENC_TABLES.next_mps[mirror]);
            assert_eq!(ENC_TABLES.next_lps[idx], ENC_TABLES.next_lps[mirror]);

            let state = (idx & 0x7f) >> 1;
            let mps = sm & 1;
            for range in 256u32..=510 {
                let q = ((range & 0xff) >> 6) as usize;
                let got = (ENC_TABLES.range_lps[idx] >> ((range >> 3) & 24)) & 0xff;
                assert_eq!(
                    got, g_kuiCabacRangeLps[state][q] as u32,
                    "sm={sm} range={range} q={q}"
                );
            }

            let exp_mps = (g_kuiStateTransTable[state][1] << 1) | mps;
            let exp_lps = (g_kuiStateTransTable[state][0] << 1) | (mps ^ u8::from(state == 0));
            assert_eq!(ENC_TABLES.next_mps[idx], exp_mps, "sm={sm}");
            assert_eq!(ENC_TABLES.next_lps[idx], exp_lps, "sm={sm}");
        }

        for state in 0..63 {
            for q in 0..4 {
                let r = g_kuiCabacRangeLps[state][q] as u32;
                let shift = ENC_TABLES.clz5[(r >> 3) as usize];
                assert!(
                    (256..=510).contains(&(r << shift)),
                    "state={state} q={q} r={r} shift={shift}"
                );
            }
        }
    }

    fn next_u64(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    /// Round-trips `CabacEngine` and the `WelsCabacEncode{Decision,BypassOne,UeBypass}`
    /// wrappers against `SWelsCabacDecEngine` across `state = 0..63` x `mps`, `ue_bypass`
    /// boundaries (`exp_bits` 0 and 3), multi-iteration `flush_low_nontrivial`, carry
    /// propagation with a `0xFF` prefix sentinel, and a mixed PRNG stream.
    #[test]
    fn test_cabac_engine_roundtrip() {
        use crate::decoder::bit_stream::{BsReader, DecInitBits, READER_SLOP, RawDataBuffer};
        use crate::decoder::cabac_decoder::{
            DecodeTerminateCabac, InitCabacDecEngineFromBS, SWelsCabacCtx, SWelsCabacDecEngine,
        };
        use crate::decoder::error_code::ERR_NONE;
        const UE: [u32; 24] = [
            0, 1, 2, 3, 6, 7, 8, 14, 15, 16, 23, 24, 30, 31, 55, 56, 62, 63, 126, 127, 1022, 1023,
            8192, 32753,
        ];
        #[derive(Copy, Clone)]
        enum Op {
            Bin(usize, u32),
            Bypass(u32),
            Ue(i32, u32),
            Set(usize, u8),
            Reset,
            CheckRenorm,
        }
        use Op::*;

        let push_mix = |ops: &mut Vec<Op>, mut s: u64, n: usize| {
            for _ in 0..n {
                let v = next_u64(&mut s);
                let op = match v & 7 {
                    0..=4 => Bin(
                        ((v >> 3) as usize) % ENC_CONTEXT_COUNT,
                        ((v >> 19) & 1) as u32,
                    ),
                    5 | 6 => Bypass(((v >> 3) & 1) as u32),
                    _ => {
                        let k = if (v & 8) != 0 { 3 } else { 0 };
                        Ue(k, ((v >> 16) as u32) & ((1 << ((v >> 4) % 15)) - 1))
                    }
                };
                ops.push(op);
            }
        };

        let mut main_ops = Vec::new();
        for sm in 0u8..126 {
            for flip in 0..2 {
                main_ops.extend([Set(0, sm), Bin(0, u32::from((sm & 1) ^ flip))]);
            }
        }
        main_ops.extend([Reset, Set(0, 0), Set(1, 1)]);
        for k in [0, 3] {
            for &val in &UE {
                main_ops.extend([Bin(0, 0), Ue(k, val)]);
            }
        }
        push_mix(&mut main_ops, 0x9e37_79b9_7f4a_7c15, 8_000);

        let mut multi_ops = Vec::new();
        for rep in 0..8 {
            multi_ops.extend((0..rep).map(|_| Bypass(0)));
            multi_ops.extend((0..256).map(|i| Set(i, (i & 1) as u8)));
            multi_ops.extend((0..256).map(|i| Bin(i, (i & 1) as u32)));
            multi_ops.extend([CheckRenorm, Bin(0, 1)]);
        }

        let mut carry_ops = Vec::new();
        for i in 0..800 {
            if i % 3 == 0 {
                carry_ops.extend([Set(i % 64, 0), Bin(i % 64, 1)]);
            } else {
                carry_ops.push(Bypass(1));
            }
        }
        push_mix(&mut carry_ops, 0xa5a5_5a5a_1234_5678, 4_000);

        for (name, start, st, qp, ops) in [
            ("main", 0usize, 0i32, 26i32, main_ops),
            ("multi_flush", 0, 1, 20, multi_ops),
            ("carry_subslice", 17, 1, 12, carry_ops),
        ] {
            let mut b = vec![0xA5u8; 8192];
            b[..start].fill(0xFF);
            let mut c = SCabacCtx::default();
            WelsCabacContextInitFromContexts(&mut c, &G_WELS_ENC_CABAC_CONTEXTS, st, qp, 0);
            let init = c.m_sStateCtx;
            WelsCabacEncodeInit(&mut c, start, b.len());
            let mut e = c.begin_local();
            for (step, &op) in ops.iter().enumerate() {
                let wrap = (step & 1) != 0;
                match op {
                    Bin(i, bit) if wrap => {
                        c.end_local(e);
                        WelsCabacEncodeDecision(&mut b, &mut c, i as i32, bit);
                        e = c.begin_local();
                    }
                    Bypass(bit) if wrap => {
                        c.end_local(e);
                        WelsCabacEncodeBypassOne(&mut b, &mut c, bit as i32);
                        e = c.begin_local();
                    }
                    Ue(k, val) if wrap => {
                        c.end_local(e);
                        WelsCabacEncodeUeBypass(&mut b, &mut c, k, val);
                        e = c.begin_local();
                    }
                    Bin(i, bit) => {
                        e.encode_decision(&mut b, &mut c.out, &mut c.m_sStateCtx[i], bit)
                    }
                    Bypass(bit) => e.encode_bypass_one(&mut b, &mut c.out, bit),
                    Ue(k, val) => e.encode_ue_bypass(&mut b, &mut c.out, k, val),
                    Set(i, sm) => c.m_sStateCtx[i] = SStateCtx::new(sm),
                    Reset => c.m_sStateCtx = init,
                    CheckRenorm => assert!(e.renorm_cnt >= 103, "{name} step={step}"),
                }
            }
            c.end_local(e);
            WelsCabacEncodeFlush(&mut b, &mut c);
            let cur = c.out.buf_cur;
            assert!(!c.is_overflow(), "{name}");
            assert!(b[..start].iter().all(|&x| x == 0xFF), "{name} prefix");
            assert!(b[cur..].iter().all(|&x| x == 0xA5), "{name} tail");

            let rbsp_len = cur - start;
            let mut padded = b[start..cur].to_vec();
            padded.resize(rbsp_len + READER_SLOP + 1, 0);
            let raw = RawDataBuffer::from_vec(padded);
            let (mut bs, mut dec) = (BsReader::default(), SWelsCabacDecEngine::default());
            assert_eq!(
                DecInitBits(&mut bs, &raw, 0, (rbsp_len * 8) as i32),
                ERR_NONE
            );
            assert_eq!(InitCabacDecEngineFromBS(&mut dec, &mut bs, &raw), ERR_NONE);
            let win = &raw.window_from(0)[..rbsp_len];
            let mut dctx = init.map(|s| SWelsCabacCtx(s.m_uiStateMps));
            for (step, op) in ops.into_iter().enumerate() {
                match op {
                    Bin(i, bit) => {
                        assert_eq!(dec.decode_bin(win, &mut dctx[i]), Ok(bit), "{name} #{step}")
                    }
                    Bypass(bit) => assert_eq!(dec.decode_bypass(win), Ok(bit), "{name} #{step}"),
                    Ue(k, val) => {
                        assert_eq!(dec.decode_exp_bypass(win, k), Ok(val), "{name} #{step}")
                    }
                    Set(i, sm) => dctx[i] = SWelsCabacCtx(sm),
                    Reset => dctx = init.map(|s| SWelsCabacCtx(s.m_uiStateMps)),
                    CheckRenorm => {}
                }
            }
            let mut term = 0;
            assert_eq!(DecodeTerminateCabac(win, &mut dec, &mut term), ERR_NONE);
            assert_eq!(term, 1, "{name} terminate");
            assert_eq!(
                dctx.map(|s| s.0),
                c.m_sStateCtx.map(|s| s.m_uiStateMps),
                "{name} ctx"
            );
        }
    }

    #[test]
    fn test_cabac_engine_overflow_boundaries() {
        let cases = [
            ("start_gt_end", 16, 5, 4, 50, true, true),
            ("cap_5", 32, 4, 9, 400, true, true),
            ("cap_6", 32, 4, 10, 400, true, true),
            ("cap_7_mid_flush", 32, 4, 11, 64, false, true),
            ("cap_12_mid_flush", 32, 4, 16, 128, false, true),
            ("end_gt_len", 8, 0, 100, 400, true, true),
        ];
        for (name, len, start, end, steps, pre_ovf, ovf) in cases {
            let mut b = vec![0xA5u8; len];
            b[..start].fill(0xFF);
            let mut c = SCabacCtx::default();
            WelsCabacContextInitFromContexts(&mut c, &G_WELS_ENC_CABAC_CONTEXTS, 0, 26, 0);
            WelsCabacEncodeInit(&mut c, start, end);
            let mut e = c.begin_local();
            let mut s = 0x1234_5678_9abc_def0 ^ (steps as u64) ^ ((end as u64) << 16);
            for _ in 0..steps {
                let v = next_u64(&mut s);
                if (v & 7) < 6 {
                    let i = ((v >> 3) as usize) % ENC_CONTEXT_COUNT;
                    e.encode_decision(
                        &mut b,
                        &mut c.out,
                        &mut c.m_sStateCtx[i],
                        ((v >> 19) & 1) as u32,
                    );
                } else {
                    e.encode_bypass_one(&mut b, &mut c.out, ((v >> 3) & 1) as u32);
                }
            }
            c.end_local(e);
            assert_eq!(c.is_overflow(), pre_ovf, "{name} pre-flush");
            WelsCabacEncodeFlush(&mut b, &mut c);
            assert_eq!(c.is_overflow(), ovf, "{name} post-flush");
            let written = if start > end {
                start
            } else {
                c.out.buf_cur.min(end.min(len))
            };
            assert!(b[..start].iter().all(|&x| x == 0xFF), "{name} prefix");
            assert!(b[written..].iter().all(|&x| x == 0xA5), "{name} tail");
        }
    }
}
