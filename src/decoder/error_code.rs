// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

// Copyright (c) 2009-2013, Cisco Systems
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

//! Decoder error codes matching `codec/decoder/core/inc/error_code.h`.
//!
//! All decoder modules share this single canonical set so cross-module error
//! comparisons (`==` / `!=`) never collide across independently numbered constants.

#![forbid(unsafe_code)]
#![allow(non_upper_case_globals)]

use crate::api::types::DECODING_STATE;

// Decoding status bitmasks (`codec_def.h`), derived directly from `DECODING_STATE`.
pub const dsErrorFree: i32 = DECODING_STATE::dsErrorFree.0;
pub const dsFramePending: i32 = DECODING_STATE::dsFramePending.0;
pub const dsRefLost: i32 = DECODING_STATE::dsRefLost.0;
pub const dsBitstreamError: i32 = DECODING_STATE::dsBitstreamError.0;
pub const dsNoParamSets: i32 = DECODING_STATE::dsNoParamSets.0;
pub const dsDataErrorConcealed: i32 = DECODING_STATE::dsDataErrorConcealed.0;
pub const dsRefListNullPtrs: i32 = DECODING_STATE::dsRefListNullPtrs.0;
pub const dsOutOfMemory: i32 = DECODING_STATE::dsOutOfMemory.0;

pub const ERR_NONE: i32 = 0;
pub const ERR_INVALID_PARAMETERS: i32 = 1;
pub const ERR_INVALID_INTRA4X4_MODE: i32 = -1;

pub const ERR_LEVEL_PARAM_SETS: i32 = 4;
pub const ERR_LEVEL_SLICE_HEADER: i32 = 5;
pub const ERR_LEVEL_SLICE_DATA: i32 = 6;
pub const ERR_LEVEL_MB_DATA: i32 = 7;

#[inline(always)]
pub const fn GENERATE_ERROR_NO(iErrLevel: i32, iErrInfo: i32) -> i32 {
    (iErrLevel << 16) | (iErrInfo & 0xFFFF)
}

// Common system-level errors (1..=1000)
pub const ERR_INFO_OUT_OF_MEMORY: i32 = 1;
pub const ERR_INFO_INVALID_ACCESS: i32 = 2;
pub const ERR_INFO_INVALID_PTR: i32 = 3;
pub const ERR_INFO_INVALID_PARAM: i32 = 4;
pub const ERR_INFO_READ_OVERFLOW: i32 = 11;
pub const ERR_INFO_READ_LEADING_ZERO: i32 = 12;

// H.264 syntax parser errors (1001..=10000)
pub const ERR_INFO_NO_PARAM_SETS: i32 = 1002;
pub const ERR_INFO_SPS_ID_OVERFLOW: i32 = 1004;
pub const ERR_INFO_PPS_ID_OVERFLOW: i32 = 1005;
pub const ERR_INFO_INVALID_POC_TYPE: i32 = 1008;
pub const ERR_INFO_REF_COUNT_OVERFLOW: i32 = 1010;
pub const ERR_INFO_INVALID_CROPPING_DATA: i32 = 1012;
pub const ERR_INFO_UNSUPPORTED_VUI_HRD: i32 = 1013;
pub const ERR_INFO_INVALID_SLICEGROUP: i32 = 1014;
pub const ERR_INFO_INVALID_FRAME_NUM: i32 = 1016;
pub const ERR_INFO_INVALID_IDR_PIC_ID: i32 = 1017;
pub const ERR_INFO_INVALID_REDUNDANT_PIC_CNT: i32 = 1018;
pub const ERR_INFO_INVALID_MAX_NUM_REF_FRAMES: i32 = 1019;
pub const ERR_INFO_INVALID_MAX_MB_SIZE: i32 = 1020;
pub const ERR_INFO_INVALID_FIRST_MB_IN_SLICE: i32 = 1021;
pub const ERR_INFO_INVALID_NUM_REF_IDX_L0_ACTIVE_MINUS1: i32 = 1022;
pub const ERR_INFO_INVALID_NUM_REF_IDX_L1_ACTIVE_MINUS1: i32 = 1023;
pub const ERR_INFO_INVALID_SLICE_ALPHA_C0_OFFSET_DIV2: i32 = 1024;
pub const ERR_INFO_INVALID_SLICE_BETA_OFFSET_DIV2: i32 = 1025;
pub const ERR_INFO_FMO_INIT_FAIL: i32 = 1026;
pub const ERR_INFO_INVALID_CABAC_INIT_IDC: i32 = 1028;
pub const ERR_INFO_INVALID_QP: i32 = 1029;
pub const ERR_INFO_INVALID_PIC_INIT_QS: i32 = 1030;
pub const ERR_INFO_INVALID_CHROMA_QP_INDEX_OFFSET: i32 = 1031;
pub const ERR_INFO_INVALID_PIC_INIT_QP: i32 = 1032;
pub const ERR_INFO_INVALID_LOG2_MAX_FRAME_NUM_MINUS4: i32 = 1033;
pub const ERR_INFO_INVALID_LOG2_MAX_PIC_ORDER_CNT_LSB_MINUS4: i32 = 1034;
pub const ERR_INFO_INVALID_NUM_REF_FRAME_IN_PIC_ORDER_CNT_CYCLE: i32 = 1035;
pub const ERR_INFO_INVALID_DBLOCKING_IDC: i32 = 1036;
pub const ERR_INFO_INVALID_MB_TYPE: i32 = 1037;
pub const ERR_INFO_INVALID_MB_SKIP_RUN: i32 = 1038;
pub const ERR_INFO_INVALID_SPS_ID: i32 = 1039;
pub const ERR_INFO_INVALID_PPS_ID: i32 = 1040;
pub const ERR_INFO_INVALID_SUB_MB_TYPE: i32 = 1041;
pub const ERR_INFO_INVALID_REF_INDEX: i32 = 1044;
pub const ERR_INFO_INVALID_CBP: i32 = 1045;
pub const ERR_INFO_CAVLC_INVALID_LEVEL: i32 = 1048;
pub const ERR_INFO_CAVLC_INVALID_TOTAL_COEFF_OR_TRAILING_ONES: i32 = 1049;
pub const ERR_INFO_CAVLC_INVALID_ZERO_LEFT: i32 = 1050;
pub const ERR_INFO_CAVLC_INVALID_RUN_BEFORE: i32 = 1051;
pub const ERR_INFO_INVALID_I4x4_PRED_MODE: i32 = 1053;
pub const ERR_INFO_INVALID_I16x16_PRED_MODE: i32 = 1054;
pub const ERR_INFO_INVALID_I_CHROMA_PRED_MODE: i32 = 1055;
pub const ERR_INFO_INVALID_LUMA_LOG2_WEIGHT_DENOM: i32 = 1056;
pub const ERR_INFO_INVALID_CHROMA_LOG2_WEIGHT_DENOM: i32 = 1057;
pub const ERR_INFO_INVALID_LUMA_WEIGHT: i32 = 1058;
pub const ERR_INFO_INVALID_CHROMA_WEIGHT: i32 = 1059;
pub const ERR_INFO_INVALID_LUMA_OFFSET: i32 = 1060;
pub const ERR_INFO_INVALID_CHROMA_OFFSET: i32 = 1061;
pub const ERR_INFO_UNSUPPORTED_NON_BASELINE: i32 = 1062;
pub const ERR_INFO_UNSUPPORTED_FMOTYPE: i32 = 1063;
pub const ERR_INFO_UNSUPPORTED_MBAFF: i32 = 1064;
pub const ERR_INFO_UNSUPPORTED_ILP: i32 = 1065;
pub const ERR_INFO_UNSUPPORTED_MGS: i32 = 1068;
pub const ERR_INFO_UNSUPPORTED_SLICESKIP: i32 = 1071;
pub const ERR_INFO_REFERENCE_PIC_LOST: i32 = 1075;
pub const ERR_INFO_INVALID_ESS: i32 = 1079;
pub const ERR_INFO_INVALID_SLICE_TYPE: i32 = 1080;
pub const ERR_INFO_INVALID_REF_MARKING: i32 = 1081;
pub const ERR_INFO_INVALID_REF_REORDERING: i32 = 1082;

// Logic errors (10001..=65535)
pub const ERR_INFO_DUPLICATE_FRAME_NUM: i32 = 10005;
pub const ERR_INFO_INVALID_MMCO_NUM: i32 = 10006;
pub const ERR_INFO_INVALID_MMCO_OPCODE_BASE: i32 = 10007;
pub const ERR_INFO_INVALID_MMCO_REF_NUM_OVERFLOW: i32 = 10011;
pub const ERR_INFO_INVALID_MMCO_REF_NUM_NOT_ENOUGH: i32 = 10012;
pub const ERR_INFO_INVALID_MMCO_LONG_TERM_IDX_EXCEED_MAX: i32 = 10013;
pub const ERR_CABAC_NO_BS_TO_READ: i32 = 10014;
pub const ERR_CABAC_UNEXPECTED_VALUE: i32 = 10015;
pub const ERR_SCALING_LIST_DELTA_SCALE: i32 = 10016;
pub const ERR_INFO_WIDTH_MISMATCH: i32 = 10017;
pub const ERR_INFO_MB_RECON_FAIL: i32 = 10018;
pub const ERR_INFO_MB_NUM_EXCEED_FAIL: i32 = 10019;
pub const ERR_INFO_BS_INCOMPLETE: i32 = 10020;
pub const ERR_INFO_MB_NUM_INADEQUATE: i32 = 10021;
pub const ERR_INFO_PARSEONLY_PENDING: i32 = 10022;
pub const ERR_INFO_PARSEONLY_ERROR: i32 = 10023;
