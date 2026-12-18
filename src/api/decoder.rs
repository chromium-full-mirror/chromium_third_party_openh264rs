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

//! Safe Rust H.264 / SVC Decoder core (`Decoder`) and display reordering buffer.
//!
//! Ported from `welsDecoderExt.cpp`. Used by both safe Rust callers and the C++ bridge (`cxx_api`).

#![allow(non_snake_case, non_camel_case_types, non_upper_case_globals)]
#![deny(unsafe_code)]

use std::ffi::c_void;
use std::ptr;
use std::sync::Mutex;

#[cfg(any(feature = "cxx-api", test))]
use super::types::{CM_INIT_EXPECTED, DECODER_OPTION, VIDEO_BITSTREAM_TYPE};
use super::types::{
    CM_INIT_PARA_ERROR, CM_MALLOC_MEM_ERROR, CM_RESULT_SUCCESS, DECODING_STATE, ERROR_CON_IDC,
    SBufferInfo, SDecoderCapability, SDecoderStatistics, SDecodingParam, SParserBsInfo,
    SVuiSarInfo, TraceUserCtx, WelsTraceCallback,
};
use crate::decoder::bit_stream::RawDataBuffer;
use crate::decoder::decoder_context::{SBufferedBufferInfo, parser_bs};
use crate::decoder::decoder_core::{
    ERR_NONE, MIN_ACCESS_UNIT_CAPACITY, OutputStatisticsLog, ResetDecStatNums,
    WelsDecoderLastDecPicInfoDefaults, WelsDecoderSpsPpsDefaults, WelsInitStaticMemory,
    apply_st_error_and_stats_side_effects, capture_frame_dpb_snapshot,
};
use crate::decoder::reorder_queue::{OutputHandle, stamp_dst_planes_reader};
use crate::decoder::thread_pool::{MtPipeline, clamp_requested_threads};

struct MtSession {
    /// Declared before `ctx` so `MtPipeline` drops and joins worker threads
    /// before `WelsEndDecoder` / pool teardown runs.
    mt: MtPipeline,
    ctx: Box<crate::decoder::decoder_core::SWelsDecoderContext>,
}

enum DecoderSession {
    Single(Box<crate::decoder::decoder_core::SWelsDecoderContext>),
    Multi(Mutex<MtSession>),
}

/// The H.264 decoder, as a Rust type.
///
/// Owns the decoder session (single-threaded inline context or frame-pipelined
/// multithreaded worker pool + context) and the trace object. Decoded frames
/// stay in the decoder's own picture buffer until the next decode/flush call
/// and are read through [`SBufferInfo::y_rows`], [`SBufferInfo::u_rows`], and
/// [`SBufferInfo::v_rows`] (with raw plane pointers exposed only at the
/// `cxx_api` C++ boundary).
pub struct Decoder {
    /// Active decoder session; torn down via `take()` before joining threads.
    session: Option<DecoderSession>,
    /// Pre-configured thread count (`DECODER_OPTION_NUM_OF_THREADS`), preserved
    /// across `initialize()` / `uninitialize()` / fatal error resets.
    requested_threads: i32,
    /// The trace object the context's own `sLogCtx` names.
    pub(crate) trace: Box<crate::common::wels_trace::welsCodecTrace>,
    /// This object's own record of `DECODER_OPTION_END_OF_STREAM`, which `GetOption`
    /// reads back.
    pub(crate) end_of_stream: bool,
    /// O(1) pool slot + cropped slice offsets from the most recent `decode` or `flush`
    /// call that produced a picture (`iBufferStatus == 1`), or `None` otherwise.
    pub(crate) last_output: Option<OutputHandle>,
}

impl Drop for Decoder {
    fn drop(&mut self) {
        let _ = self.uninitialize();
    }
}

impl Default for Decoder {
    fn default() -> Self {
        Self::new()
    }
}

/// Clamps the raw integer error concealment mode into valid range.
/// Upstream: `decoder.cpp` and `welsDecoderExt.cpp`.
///
/// The clamp runs on the wire integer, which is an `int` there and an eight-variant
/// enum here.
pub(crate) fn ec_idc_from_raw(raw: i32) -> ERROR_CON_IDC {
    match raw.clamp(
        ERROR_CON_IDC::ERROR_CON_DISABLE as i32,
        ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE as i32,
    ) {
        0 => ERROR_CON_IDC::ERROR_CON_DISABLE,
        1 => ERROR_CON_IDC::ERROR_CON_FRAME_COPY,
        2 => ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        3 => ERROR_CON_IDC::ERROR_CON_FRAME_COPY_CROSS_IDR,
        4 => ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR,
        5 => ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE,
        6 => ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
        _ => ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE,
    }
}

/// Parses bitstream type; values other than SVC/AVC default to `VIDEO_BITSTREAM_DEFAULT`.
/// Upstream: `decoder.cpp`.
#[cfg(any(feature = "cxx-api", test))]
#[allow(dead_code)]
pub(crate) fn video_bs_type_from_raw(raw: i32) -> VIDEO_BITSTREAM_TYPE {
    match raw {
        0 => VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_AVC,
        1 => VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_SVC,
        _ => super::types::VIDEO_BITSTREAM_DEFAULT,
    }
}

impl Decoder {
    #[inline]
    fn with_ctx<R>(
        &self,
        f: impl FnOnce(&crate::decoder::decoder_core::SWelsDecoderContext) -> R,
    ) -> Option<R> {
        match self.session.as_ref()? {
            DecoderSession::Single(p_ctx) => Some(f(p_ctx)),
            DecoderSession::Multi(mutex) => {
                let g = mutex.lock().unwrap_or_else(|e| e.into_inner());
                Some(f(&g.ctx))
            }
        }
    }

    #[inline]
    fn with_ctx_mut<R>(
        &mut self,
        f: impl FnOnce(&mut crate::decoder::decoder_core::SWelsDecoderContext) -> R,
    ) -> Option<R> {
        match self.session.as_mut()? {
            DecoderSession::Single(p_ctx) => Some(f(p_ctx)),
            DecoderSession::Multi(mutex) => {
                let mt_sess = mutex.get_mut().unwrap_or_else(|e| e.into_inner());
                Some(f(&mut mt_sess.ctx))
            }
        }
    }

    /// Creates a new uninitialized [`Decoder`].
    pub fn new() -> Self {
        let mut trace = Box::new(crate::common::wels_trace::welsCodecTrace::new());
        // The trace object's constructor sets `WELS_LOG_WARNING`, the encoder's
        // default; the decoder's own default is `WELS_LOG_ERROR` (`welsDecoderExt.cpp:164`).
        trace.SetTraceLevel(crate::common::wels_trace::WELS_LOG_ERROR as u32);
        Self {
            session: None,
            requested_threads: 0,
            trace,
            end_of_stream: false,
            last_output: None,
        }
    }

    /// Initializes the decoder context with the specified parameters.
    ///
    /// Returns `cmResultSuccess` or a `CM_*` code. Safe Rust callers supply typed
    /// enum fields (`VIDEO_BITSTREAM_DEFAULT` is an alias for `VIDEO_BITSTREAM_SVC`);
    /// raw wire values from C++ are clamped and normalized in `cxx_api` before reaching
    /// this method.
    pub fn initialize(&mut self, pParam: &SDecodingParam) -> i32 {
        self.last_output = None;
        self.end_of_stream = false;
        // A second `Initialize` on a live decoder rebuilds: join workers and
        // tear down the previous session's reordering buffer, statistics, last
        // decoded-picture record and decode timestamps cleanly.
        let _ = self.uninitialize();

        let effective_threads = if pParam.bParseOnly {
            0
        } else {
            self.requested_threads
        };

        // Heap-allocated context (its large inline tables are boxed inside `Default`).
        let mut ctx_box = crate::decoder::decoder_context::SWelsDecoderContext::new_boxed();
        // The caller's parameters go in before `WelsDecoderDefaults`, because
        // everything built below this line may read them.
        ctx_box.pParam = *pParam;
        ctx_box.pipeline_threads = effective_threads;
        // These defaults are not zeros: `iPrevFrameNum` starts at -1.
        WelsDecoderLastDecPicInfoDefaults(&mut ctx_box.pLastDecPicInfo);
        // A fresh reordering buffer.
        ctx_box.reorder_queue.reset();
        let log_ctx = self.trace.log_context();
        crate::decoder::decoder_core::WelsDecoderDefaults(&mut ctx_box, Some(&log_ctx));
        WelsDecoderSpsPpsDefaults(&mut ctx_box.sSpsPpsCtx);
        if WelsInitStaticMemory(&mut ctx_box) != 0 {
            // The failure path is the `Box` going out of scope.
            return CM_INIT_PARA_ERROR;
        }

        // `DecoderConfigParam` runs on every `Initialize`, and its `InitErrorCon` does
        // two things nothing else does:
        //
        //  * clears `bFreezeOutput`, which `WelsDecoderDefaults` sets true. The only
        //    other site that clears it is the "complete non-ECed IDR" arm of
        //    `DecodeFrameConstruction`, so without it a stream whose first IDR is
        //    missing or damaged stays frozen and emits nothing until a clean IDR
        //    arrives.
        //  * sets `sCopyFunc.bInstalled = true`. `implement_error_con_worker` checks
        //    `ec.copy_installed`, so with `bInstalled == false` slice-copy and
        //    MV-copy error concealment run without copying reference pixels.
        crate::decoder::decoder_core::DecoderConfigParam(&mut ctx_box, pParam);

        if effective_threads >= 2 {
            // Size the active accumulator buffer for a single AU instead of `MAX_BUFFERED_NUM`.
            // If worker thread creation or single-AU buffer allocation fails (e.g. under
            // thread/cgroup limits during an automatic reset), degrade gracefully to
            // single-threaded mode rather than leaving the decoder uninitialized.
            if let Ok(mt) = MtPipeline::try_new(effective_threads as usize)
                && let Ok(single_raw) = RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY)
            {
                ctx_box.sRawData = single_raw;
                self.session = Some(DecoderSession::Multi(Mutex::new(MtSession {
                    mt,
                    ctx: ctx_box,
                })));
            } else {
                crate::decoder::decoder_core::WelsLog(
                    ctx_box.sLogCtx,
                    crate::decoder::decoder_core::WELS_LOG_WARNING,
                    "Failed to initialize multithreaded decoder pool; falling back to single-threaded mode",
                );
                ctx_box.pipeline_threads = 1;
                self.session = Some(DecoderSession::Single(ctx_box));
            }
        } else {
            self.session = Some(DecoderSession::Single(ctx_box));
        }

        CM_RESULT_SUCCESS
    }

    /// Uninitializes the decoder context and frees active resources.
    pub fn uninitialize(&mut self) -> i32 {
        self.last_output = None;
        self.end_of_stream = false;
        if let Some(session) = self.session.take() {
            match session {
                DecoderSession::Single(mut pCtx) => {
                    crate::decoder::decoder_core::WelsEndDecoder(&mut pCtx);
                }
                DecoderSession::Multi(mutex) => {
                    let MtSession { mt, mut ctx } =
                        mutex.into_inner().unwrap_or_else(|e| e.into_inner());
                    drop(mt);
                    crate::decoder::decoder_core::WelsEndDecoder(&mut ctx);
                }
            }
        }
        CM_RESULT_SUCCESS
    }

    /// The number of frames held inside the decoder's worker pipeline and
    /// display-reordering buffer — `DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER`.
    ///
    /// Mid-stream (`!end_of_stream`), returns `(in_flight + reorder_queue.len())`
    /// without blocking worker threads. At EOS (`end_of_stream == true`), drains
    /// remaining in-flight workers into `reorder_queue` first and returns its length.
    /// Non-statistics `WelsLog` messages emitted during that locked EOS drain are
    /// dropped (not deferred) to prevent trace-callback mutex reentrancy; statistics
    /// logging is deferred to the next mutable call.
    pub fn frames_remaining(&self) -> i32 {
        match self.session.as_ref() {
            None => 0,
            Some(DecoderSession::Single(pCtx)) => pCtx.reorder_queue.len() as i32,
            Some(DecoderSession::Multi(mutex)) => {
                let mut g = mutex.lock().unwrap_or_else(|e| e.into_inner());
                let mt_sess = &mut *g;
                if mt_sess.mt.has_deferred_fatal_reset() {
                    return 0;
                }
                if !self.end_of_stream {
                    (mt_sess.mt.in_flight_len() + mt_sess.ctx.reorder_queue.len()) as i32
                } else {
                    if mt_sess.mt.has_pending_work(&mt_sess.ctx) {
                        let _ = mt_sess.mt.drain_all(&mut mt_sess.ctx, false);
                    }
                    if mt_sess.mt.has_deferred_fatal_reset() {
                        return 0;
                    }
                    mt_sess.ctx.reorder_queue.len() as i32
                }
            }
        }
    }

    /// `DECODER_OPTION_NUM_OF_THREADS` — configured decoding thread count (`0..=8`),
    /// or `0` while initialized with `bParseOnly == true` (or `1` if worker pool
    /// creation degraded to single-threaded fallback).
    pub fn num_of_threads(&self) -> i32 {
        self.with_ctx(|pCtx| pCtx.pipeline_threads)
            .unwrap_or(self.requested_threads)
    }

    /// `DECODER_OPTION_NUM_OF_THREADS` — configures worker thread count before
    /// `initialize()` (or after `uninitialize()`).
    ///
    /// Calling while initialized returns `CM_INIT_PARA_ERROR` without mutating
    /// active state. Otherwise clamps `threads <= 0` → `0`, `1` → `1`, and `>= 2`
    /// → `min(threads, min(GetCPUCount(), 8))`, returning `CM_RESULT_SUCCESS`.
    ///
    /// When effective `threads >= 2`, decoding uses an N-frame pipeline under a
    /// **one-access-unit-per-call** contract: both [`Self::decode`] and
    /// [`Self::decode_no_delay`] return at most one frame per call, introduce up
    /// to `N - 1` calls of output latency (drained via
    /// [`Self::set_end_of_stream`](true) + [`Self::decode`](`None`, ..) /
    /// [`Self::flush`]), and evict surplus queued outputs produced within a
    /// single multi-AU call so memory stays bounded.
    #[must_use]
    pub fn set_num_of_threads(&mut self, threads: i32) -> i32 {
        if self.has_ctx() {
            return CM_INIT_PARA_ERROR;
        }
        self.requested_threads = clamp_requested_threads(threads);
        CM_RESULT_SUCCESS
    }

    /// Test-only helper that configures worker threads without clamping to
    /// `available_parallelism()`, allowing unit tests to exercise the MT
    /// pipeline even on 1-vCPU runners.
    #[cfg(test)]
    pub(crate) fn set_num_of_threads_for_test(&mut self, threads: i32) -> i32 {
        if self.has_ctx() {
            return CM_INIT_PARA_ERROR;
        }
        self.requested_threads = threads.clamp(0, crate::decoder::thread_pool::MAX_DECODER_THREADS);
        CM_RESULT_SUCCESS
    }

    /// `DECODER_OPTION_END_OF_STREAM`, both ways.
    pub fn end_of_stream(&self) -> bool {
        self.end_of_stream
    }

    pub fn set_end_of_stream(&mut self, eos: bool) {
        self.end_of_stream = eos;
        self.with_ctx_mut(|pCtx| {
            pCtx.bEndOfStreamFlag = eos;
        });
    }

    /// The concealment mode the decoder is actually running with — the context's
    /// own `pParam`, which is the block `SetOption` writes.
    pub fn error_concealment(&self) -> Option<ERROR_CON_IDC> {
        self.with_ctx(|pCtx| pCtx.pParam.eEcActiveIdc)
    }

    /// Sets error concealment mode, clamping the input and updating active error concealment kernels.
    /// Refuses configuration when parse-only mode is active. Upstream: `welsDecoderExt.cpp`.
    pub fn set_error_concealment(&mut self, raw: i32) -> i32 {
        let val = ec_idc_from_raw(raw);
        let Some(session) = self.session.as_mut() else {
            return DECODING_STATE::dsInitialOptExpected.0;
        };
        let fatal_reinit = match session {
            DecoderSession::Single(pCtx) => {
                if pCtx.pParam.bParseOnly && val != ERROR_CON_IDC::ERROR_CON_DISABLE {
                    return CM_INIT_PARA_ERROR;
                }
                pCtx.pParam.eEcActiveIdc = val;
                crate::decoder::error_concealment::InitErrorCon(pCtx);
                return CM_RESULT_SUCCESS;
            }
            DecoderSession::Multi(mutex) => {
                let mt_sess = mutex.get_mut().unwrap_or_else(|e| e.into_inner());
                if mt_sess.ctx.pParam.bParseOnly && val != ERROR_CON_IDC::ERROR_CON_DISABLE {
                    return CM_INIT_PARA_ERROR;
                }
                mt_sess.mt.flush_deferred_logs(&mut mt_sess.ctx);
                if mt_sess.mt.has_deferred_fatal_reset() {
                    mt_sess.mt.take_deferred_fatal_reset().map(|c| {
                        let prior_err = mt_sess.mt.take_deferred_error_code();
                        (c, prior_err, mt_sess.ctx.sLogCtx, mt_sess.ctx.pParam)
                    })
                } else {
                    let drain = mt_sess.mt.drain_all(&mut mt_sess.ctx, true);
                    if let Some(code) = drain.fatal_reset {
                        let prior_err = mt_sess.mt.take_deferred_error_code() | drain.error_code;
                        Some((code, prior_err, mt_sess.ctx.sLogCtx, mt_sess.ctx.pParam))
                    } else {
                        if drain.error_code != 0 {
                            mt_sess.mt.push_deferred_error_code(drain.error_code);
                        }
                        mt_sess.ctx.pParam.eEcActiveIdc = val;
                        crate::decoder::error_concealment::InitErrorCon(&mut mt_sess.ctx);
                        return CM_RESULT_SUCCESS;
                    }
                }
            }
        };
        if let Some((code, prior_err, log_ctx, mut param)) = fatal_reinit {
            crate::decoder::decoder_core::WelsLog(
                log_ctx,
                crate::decoder::decoder_core::WELS_LOG_INFO,
                &format!("ResetDecoder(), context error code is {}", code | prior_err),
            );
            param.eEcActiveIdc = val;
            let init_rc = self.initialize(&param);
            if init_rc != CM_RESULT_SUCCESS {
                return init_rc;
            }
            let carry_err = prior_err
                | if (code & DECODING_STATE::dsOutOfMemory.0) == 0 {
                    code
                } else {
                    0
                };
            if carry_err != 0
                && let Some(DecoderSession::Multi(mutex)) = self.session.as_mut()
            {
                mutex
                    .get_mut()
                    .unwrap_or_else(|e| e.into_inner())
                    .mt
                    .push_deferred_error_code(carry_err);
            }
            return if (code & DECODING_STATE::dsOutOfMemory.0) != 0 {
                CM_MALLOC_MEM_ERROR
            } else {
                CM_RESULT_SUCCESS
            };
        }
        CM_RESULT_SUCCESS
    }

    /// Returns a snapshot of decoder statistics (`DECODER_OPTION_GET_STATISTICS`), or `None` if uninitialized.
    /// Average frame decoding speeds are computed on the fly. Upstream: `welsDecoderExt.cpp`.
    pub fn statistics(&self) -> Option<SDecoderStatistics> {
        self.with_ctx(|pCtx| {
            let mut out = pCtx.pDecoderStatistics;
            if out.uiDecodedFrameCount != 0 {
                out.fAverageFrameSpeedInMs =
                    (pCtx.dDecTime / f64::from(out.uiDecodedFrameCount)) as f32;
                out.fActualAverageFrameSpeedInMs = (pCtx.dDecTime
                    / f64::from(
                        out.uiDecodedFrameCount
                            .wrapping_add(out.uiFreezingIDRNum)
                            .wrapping_add(out.uiFreezingNonIDRNum),
                    )) as f32;
            }
            out
        })
    }

    /// The trace destination, as typed setters rather than an option blob. Each
    /// pushes the settings into the context's copy of the log context.
    pub fn set_trace_level(&mut self, level: u32) {
        self.trace.SetTraceLevel(level);
        self.sync_log_ctx();
    }

    /// # Safety
    ///
    /// As [`crate::api::encoder::Encoder::set_trace_callback`], for this decoder's lifetime.
    #[allow(unsafe_code)]
    pub unsafe fn set_trace_callback(&mut self, callback: WelsTraceCallback) {
        self.trace.SetTraceCallback(callback);
        self.sync_log_ctx();
        crate::common::wels_trace::WelsLog(
            self.trace.m_sLogCtx,
            crate::common::wels_trace::WELS_LOG_INFO,
            "CWelsDecoder::SetOption():DECODER_OPTION_TRACE_CALLBACK callback set.",
        );
    }

    // -----------------------------------------------------------------------
    // Typed `CWelsDecoder::GetOption` queries — `welsDecoderExt.cpp`.
    //
    // `cxx_api` adapts raw option IDs and pointers onto these typed methods.
    // -----------------------------------------------------------------------

    /// Whether the context exists yet. `GetOption` answers `cmInitExpected` for
    /// every id but `NUM_OF_THREADS` when it does not (`welsDecoderExt.cpp`).
    pub fn has_ctx(&self) -> bool {
        self.session.is_some()
    }

    #[cfg(feature = "cxx-api")]
    pub(crate) fn is_parse_only(&self) -> bool {
        self.with_ctx(|p_ctx| p_ctx.pParam.bParseOnly)
            .unwrap_or(false)
    }

    /// Returns feedback on whether the current access unit contains VCL NAL units (`DECODER_OPTION_VCL_NAL`),
    /// or `None` if the decoder is uninitialized.
    pub fn feedback_vcl_nal(&self) -> Option<i32> {
        self.with_ctx(|pCtx| pCtx.iFeedbackVclNalInAu)
    }

    /// Returns the temporal layer ID feedback for the current access unit (`DECODER_OPTION_TEMPORAL_ID`),
    /// or `None` if the decoder is uninitialized.
    pub fn feedback_temporal_id(&self) -> Option<i32> {
        self.with_ctx(|pCtx| pCtx.iFeedbackTidInAu)
    }

    /// Returns whether the current picture is marked as a reference picture (`DECODER_OPTION_IS_REF_PIC`),
    /// or `None` if the decoder is uninitialized. The stored `nal_ref_idc` is clamped to 0/1 on the way
    /// out, but −1 is left alone.
    pub fn feedback_is_ref_pic(&self) -> Option<i32> {
        self.with_ctx(|pCtx| {
            let iVal = pCtx.iFeedbackNalRefIdc;
            if iVal > 0 { 1 } else { iVal }
        })
    }

    /// Returns the frame number of the last decoded picture (`DECODER_OPTION_FRAME_NUM`),
    /// or `None` if the decoder is uninitialized.
    pub fn frame_num(&self) -> Option<i32> {
        self.with_ctx(|pCtx| pCtx.iFrameNum)
    }

    /// Returns the IDR picture ID (`DECODER_OPTION_IDR_PIC_ID`), or `None` if uninitialized.
    /// The underlying field is a `uint16_t` and crosses as `int`.
    pub fn cur_idr_pic_id(&self) -> Option<i32> {
        self.with_ctx(|pCtx| i32::from(pCtx.uiCurIdrPicId))
    }

    /// Returns whether the current AU contains a long-term reference marking syntax element
    /// (`DECODER_OPTION_LTR_MARKING_FLAG`), or `None` if uninitialized.
    pub fn ltr_marking_flag(&self) -> Option<i32> {
        self.with_ctx(|pCtx| i32::from(pCtx.bCurAuContainLtrMarkSeFlag))
    }

    /// Returns the frame number of the AU marked as a long-term reference (`DECODER_OPTION_LTR_MARKED_FRAME_NUM`),
    /// or `None` if uninitialized.
    pub fn ltr_marked_frame_num(&self) -> Option<i32> {
        self.with_ctx(|pCtx| pCtx.iFrameNumOfAuMarkedLtr)
    }

    /// Returns the profile IDC of the active SPS (`DECODER_OPTION_PROFILE`). Returns `None`
    /// if the decoder is uninitialized, or `Some(None)` if no SPS has been activated yet.
    pub fn active_sps_profile(&self) -> Option<Option<i32>> {
        self.with_ctx(|pCtx| {
            crate::decoder::decoder_context::active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .map(|sps| i32::from(sps.uiProfileIdc))
        })
    }

    /// Returns the level IDC of the active SPS (`DECODER_OPTION_LEVEL`). Returns `None`
    /// if the decoder is uninitialized, or `Some(None)` if no SPS has been activated yet.
    pub fn active_sps_level(&self) -> Option<Option<i32>> {
        self.with_ctx(|pCtx| {
            crate::decoder::decoder_context::active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .map(|sps| i32::from(sps.uiLevelIdc))
        })
    }

    /// Populates sample aspect ratio (SAR) information from the active SPS's VUI parameters
    /// (`DECODER_OPTION_GET_SAR_INFO`). The caller's struct is zeroed and then filled from
    /// the active SPS's VUI, so a stream whose VUI carries no aspect ratio reads back zeros.
    pub fn sar_info(&self) -> Option<Option<SVuiSarInfo>> {
        self.with_ctx(|pCtx| {
            crate::decoder::decoder_context::active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps).map(
                |sps| SVuiSarInfo {
                    uiSarWidth: sps.sVui.uiSarWidth,
                    uiSarHeight: sps.sVui.uiSarHeight,
                    bOverscanAppropriateFlag: sps.sVui.bOverscanAppropriateFlag,
                },
            )
        })
    }

    /// Returns the interval (in milliseconds) between decoder statistics logs (`DECODER_OPTION_STATISTICS_LOG_INTERVAL`).
    pub fn statistics_log_interval(&self) -> Option<u32> {
        self.with_ctx(|pCtx| pCtx.pDecoderStatistics.iStatisticsLogInterval)
    }

    pub fn set_statistics_log_interval(&mut self, interval: u32) -> bool {
        self.with_ctx_mut(|pCtx| {
            pCtx.pDecoderStatistics.iStatisticsLogInterval = interval;
        })
        .is_some()
    }

    /// Handles initialization when a null parameter struct is passed.
    ///
    /// On the impl because the message needs the trace object; the thunk only has to
    /// notice the null. Upstream: `welsDecoderExt.cpp`.
    #[cfg(any(feature = "cxx-api", test))]
    #[allow(dead_code)]
    pub(crate) fn report_init_null_param(&mut self) -> i32 {
        crate::common::wels_trace::WelsLog(
            self.trace.m_sLogCtx,
            crate::common::wels_trace::WELS_LOG_ERROR,
            "CWelsDecoder::Initialize(), invalid input argument.",
        );
        CM_INIT_PARA_ERROR
    }

    /// # Safety
    ///
    /// `ctx` is handed back to the trace callback on every message until it is
    /// replaced or this decoder is dropped, so it must stay valid for that long.
    /// It is the caller's, and this crate never dereferences it.
    #[allow(unsafe_code)]
    pub unsafe fn set_trace_callback_context(&mut self, ctx: *mut c_void) {
        self.trace
            .SetTraceCallbackContext(TraceUserCtx::from_abi(ctx));
        self.sync_log_ctx();
    }

    /// Decodes an access unit into reconstructed YUV planar buffers.
    ///
    /// Ported from `CWelsDecoder::DecodeFrame2WithCtx` in `welsDecoderExt.cpp`.
    ///
    /// `src` is one access unit (or individual NAL units split across calls),
    /// or `None` for the end-of-stream flush that `(NULL, 0)` means on the C
    /// interface. Because each call returns at most one output frame, feeding
    /// multiple complete access units in a single call drops surplus ready
    /// frames in both single-threaded and multithreaded modes.
    ///
    /// When `pDstInfo.iBufferStatus == 1`, the decoded planes can be accessed
    /// safely via [`SBufferInfo::yuv_planes`], [`SBufferInfo::y_rows`],
    /// [`SBufferInfo::u_rows`], [`SBufferInfo::v_rows`], or
    /// [`SBufferInfo::as_source_picture`].
    ///
    /// # Output Window & Mutability
    ///
    /// Decoded plane slices borrow this decoder's internal read-only picture
    /// buffer (do not mutate output pixels in place; in multithreaded mode workers
    /// concurrently read finalized DPB reference frames) until the next mutating
    /// call on this decoder ([`Self::decode`], [`Self::decode_no_delay`],
    /// [`Self::flush`], [`Self::uninitialize`], or re-initialization). Passing a
    /// stale `SBufferInfo` from an earlier call after another decode/flush call
    /// returns `None` when a different DPB slot (or no frame) is active, or reads
    /// the newly overwritten slot contents if the same non-reference buffer slot
    /// was reused in-place.
    pub fn decode(&mut self, src: Option<&[u8]>, pDstInfo: &mut SBufferInfo) -> DECODING_STATE {
        let mut ppDst = [ptr::null(); 3];
        self.decode_raw(src, &mut ppDst, pDstInfo)
    }

    pub(crate) fn decode_raw(
        &mut self,
        src: Option<&[u8]>,
        ppDst: &mut [*const u8; 3],
        pDstInfo: &mut SBufferInfo,
    ) -> DECODING_STATE {
        self.last_output = None;
        let is_multi = matches!(self.session, Some(DecoderSession::Multi(_)));
        if is_multi {
            return self.decode_mt_raw(src, src.is_none(), ppDst, pDstInfo);
        }

        let Some(DecoderSession::Single(ctx_box)) = self.session.as_mut() else {
            return DECODING_STATE::dsInitialOptExpected;
        };
        let p_ctx = &mut **ctx_box;
        p_ctx.last_output_pic = None;
        p_ctx.iErrorCode = DECODING_STATE::dsErrorFree.0;
        // `dDecTime` is a millisecond accumulator; its one reader is
        // `DECODER_OPTION_GET_STATISTICS`'s two speed fields.
        let dec_started = std::time::Instant::now();

        // ------------------------------------------------------------------
        // The per-call reset block — `welsDecoderExt.cpp`. Every field here is
        // read back through `GetOption`.
        ppDst[0] = ptr::null();
        ppDst[1] = ptr::null();
        ppDst[2] = ptr::null();
        p_ctx.iFeedbackVclNalInAu = crate::decoder::decoder_core::FEEDBACK_UNKNOWN_NAL;
        // The whole `SBufferInfo` is zeroed and only `uiInBsTimeStamp` survives,
        // being the caller's input on this slot.
        let uiInBsTimeStamp = pDstInfo.uiInBsTimeStamp;
        *pDstInfo = SBufferInfo::default();
        pDstInfo.uiInBsTimeStamp = uiInBsTimeStamp;
        // Reset long-term reference fields.
        p_ctx.bCurAuContainLtrMarkSeFlag = false;
        p_ctx.iFrameNumOfAuMarkedLtr = 0;
        p_ctx.iFrameNum = -1;
        // Reset feedback fields.
        p_ctx.iFeedbackTidInAu = -1;
        p_ctx.iFeedbackNalRefIdc = -1;
        pDstInfo.uiOutYuvTimeStamp = 0;
        p_ctx.uiTimeStamp = uiInBsTimeStamp;

        if let Some(src) = src {
            if !src.is_empty() {
                self.end_of_stream = false;
            }
            p_ctx.bEndOfStreamFlag = false;
            crate::decoder::decoder_core::WelsDecodeBs(
                &mut *p_ctx,
                src,
                src.len() as i32,
                ppDst,
                pDstInfo,
                ptr::null_mut(),
            );
        } else {
            // `WelsDecodeBs` runs on both arms, so `DecodeFrame2 (NULL, 0, …)` always
            // reconstructs and this arm is not gated on end of stream:
            // `DecodeFrameNoDelay`'s second call is a null call made before it.
            p_ctx.bEndOfStreamFlag = true;
            // `DecodeFrameConstruction` reads this flag: with it set, an incomplete
            // frame returns `ERR_INFO_MB_NUM_INADEQUATE` instead of falling through to
            // the output path and emitting a partial frame.
            p_ctx.bInstantDecFlag = true;
            crate::decoder::decoder_core::WelsDecodeBs(
                &mut *p_ctx,
                &[],
                0,
                ppDst,
                pDstInfo,
                ptr::null_mut(),
            );
        }
        p_ctx.bInstantDecFlag = false; // reset no-delay flag

        // ------------------------------------------------------------------
        // The error-reporting block — `welsDecoderExt.cpp`.
        // ------------------------------------------------------------------
        let nal_type = p_ctx.sCurNalHead.eNalUnitType;
        if let Some(reset_code) =
            apply_st_error_and_stats_side_effects(&mut *p_ctx, nal_type, pDstInfo)
        {
            let sPrevParam = p_ctx.pParam;
            crate::decoder::decoder_core::WelsLog(
                p_ctx.sLogCtx,
                crate::decoder::decoder_core::WELS_LOG_INFO,
                &format!("ResetDecoder(), context error code is {}", p_ctx.iErrorCode),
            );
            let _ = self.initialize(&sPrevParam);
            pDstInfo.iBufferStatus = 0;
            return DECODING_STATE(reset_code);
        }

        let error_code = p_ctx.iErrorCode;
        p_ctx.dDecTime += dec_started.elapsed().as_secs_f64() * 1e3;
        if error_code != 0 || pDstInfo.iBufferStatus == 1 {
            OutputStatisticsLog(&mut *p_ctx);
        }
        ReorderPicturesInDisplay(&mut *p_ctx, ppDst, pDstInfo);
        if pDstInfo.iBufferStatus == 1 {
            self.last_output = p_ctx.last_output_pic.take();
            if self.last_output.is_none() {
                *ppDst = [ptr::null(); 3];
                pDstInfo.pDst = [ptr::null(); 3];
                pDstInfo.iBufferStatus = 0;
            }
        }
        DECODING_STATE(error_code)
    }

    fn decode_mt_raw(
        &mut self,
        src: Option<&[u8]>,
        finalize_au: bool,
        ppDst: &mut [*const u8; 3],
        pDstInfo: &mut SBufferInfo,
    ) -> DECODING_STATE {
        self.last_output = None;
        ppDst[0] = ptr::null();
        ppDst[1] = ptr::null();
        ppDst[2] = ptr::null();
        let uiInBsTimeStamp = pDstInfo.uiInBsTimeStamp;
        *pDstInfo = SBufferInfo::default();
        pDstInfo.uiInBsTimeStamp = uiInBsTimeStamp;

        enum MtDecodeAction {
            Done(DECODING_STATE),
            Reset {
                reset_code: i32,
                deferred_err: i32,
                log_err_code: i32,
                log_ctx: crate::decoder::decoder_core::SLogContext,
                prev_param: SDecodingParam,
                retry_src: bool,
            },
        }

        if src.is_some_and(|s| !s.is_empty()) {
            self.end_of_stream = false;
        }
        let is_eos = self.end_of_stream;
        let action = {
            let Some(DecoderSession::Multi(mutex)) = self.session.as_mut() else {
                return DECODING_STATE::dsInitialOptExpected;
            };
            let mt_sess = mutex.get_mut().unwrap_or_else(|e| e.into_inner());
            let (mt, p_ctx) = (&mut mt_sess.mt, &mut *mt_sess.ctx);

            p_ctx.last_output_pic = None;
            p_ctx.iErrorCode = DECODING_STATE::dsErrorFree.0;
            mt.flush_deferred_logs(p_ctx);

            if let Some(reset_code) = mt.take_deferred_fatal_reset() {
                let deferred_err = mt.take_deferred_error_code();
                MtDecodeAction::Reset {
                    reset_code,
                    deferred_err,
                    log_err_code: reset_code | deferred_err,
                    log_ctx: p_ctx.sLogCtx,
                    prev_param: p_ctx.pParam,
                    retry_src: src.is_some_and(|s| !s.is_empty()),
                }
            } else {
                let dec_started = std::time::Instant::now();
                let deferred_err = mt.take_deferred_error_code();

                p_ctx.iFeedbackVclNalInAu = crate::decoder::decoder_core::FEEDBACK_UNKNOWN_NAL;
                p_ctx.bCurAuContainLtrMarkSeFlag = false;
                p_ctx.iFrameNumOfAuMarkedLtr = 0;
                p_ctx.iFrameNum = -1;
                p_ctx.iFeedbackTidInAu = -1;
                p_ctx.iFeedbackNalRefIdc = -1;
                pDstInfo.uiOutYuvTimeStamp = 0;
                p_ctx.uiTimeStamp = uiInBsTimeStamp;
                p_ctx.bEndOfStreamFlag = src.is_none();

                let mt_out = mt.mt_decode_bs(p_ctx, src, finalize_au, src.is_none() && is_eos);
                p_ctx.bInstantDecFlag = false;

                if let Some(reset_code) = mt_out.fatal_reset {
                    MtDecodeAction::Reset {
                        reset_code,
                        deferred_err,
                        log_err_code: mt_out.error_code | deferred_err,
                        log_ctx: p_ctx.sLogCtx,
                        prev_param: p_ctx.pParam,
                        retry_src: false,
                    }
                } else {
                    p_ctx.dDecTime += dec_started.elapsed().as_secs_f64() * 1e3;
                    if let Some(q) = p_ctx.reorder_queue.pop_ready(false) {
                        *pDstInfo = q.buffer_info.into_buffer_info();
                        self.last_output =
                            stamp_dst_planes_reader(&q.pic, &q.frame_crop, ppDst, pDstInfo);
                    }
                    p_ctx.iErrorCode = DECODING_STATE::dsErrorFree.0;
                    MtDecodeAction::Done(DECODING_STATE(deferred_err | mt_out.error_code))
                }
            }
        };

        match action {
            MtDecodeAction::Done(state) => state,
            MtDecodeAction::Reset {
                reset_code,
                deferred_err,
                log_err_code,
                log_ctx,
                prev_param,
                retry_src,
            } => {
                crate::decoder::decoder_core::WelsLog(
                    log_ctx,
                    crate::decoder::decoder_core::WELS_LOG_INFO,
                    &format!("ResetDecoder(), context error code is {}", log_err_code),
                );
                let init_rc = self.initialize(&prev_param);
                pDstInfo.iBufferStatus = 0;
                if retry_src && init_rc == CM_RESULT_SUCCESS {
                    pDstInfo.uiInBsTimeStamp = uiInBsTimeStamp;
                    let retry_state = if finalize_au {
                        self.decode_no_delay_raw(src, ppDst, pDstInfo)
                    } else {
                        self.decode_raw(src, ppDst, pDstInfo)
                    };
                    return DECODING_STATE(reset_code | deferred_err | retry_state.0);
                }
                DECODING_STATE(reset_code | deferred_err)
            }
        }
    }

    /// Parses bitstream syntax for one access unit without pixel reconstruction.
    ///
    /// Ported from `CWelsDecoder::DecodeParser` in `welsDecoderExt.cpp`.
    ///
    /// `src` is one access unit, or `None` for the `(NULL, 0)` end-of-stream call.
    ///
    /// # Output Window
    ///
    /// On the call that completes a frame, `pDstInfo` describes this decoder's
    /// internal parse-only buffers (`iNalNum` lengths and their concatenated bytes),
    /// accessible via [`SParserBsInfo::nal_lengths`], [`SParserBsInfo::dst_buf`],
    /// and [`SParserBsInfo::nals`] until the next call on this decoder. After a
    /// subsequent `decode_parser` call, the internal buffer is reused or overwritten;
    /// a stale `SParserBsInfo` returns empty slices when `iNalNum` no longer matches
    /// the latest completed frame, or reads the newly overwritten bytes if the new
    /// frame has the same `iNalNum`.
    pub fn decode_parser(
        &mut self,
        src: Option<&[u8]>,
        pDstInfo: &mut SParserBsInfo,
    ) -> DECODING_STATE {
        pDstInfo.iNalNum = 0;
        pDstInfo.pNalLenInByte = ptr::null_mut();
        pDstInfo.pDstBuff = ptr::null_mut();
        pDstInfo.iSpsWidthInPixel = 0;
        pDstInfo.iSpsHeightInPixel = 0;
        self.last_output = None;
        let Some(DecoderSession::Single(ctx_box)) = self.session.as_mut() else {
            crate::common::wels_trace::WelsLog(
                self.trace.m_sLogCtx,
                crate::common::wels_trace::WELS_LOG_ERROR,
                "Call DecodeParser without Initialize.",
            );
            return DECODING_STATE::dsInitialOptExpected;
        };
        let p_ctx = &mut **ctx_box;
        // `:1189-1193` — the mode check.
        if !p_ctx.pParam.bParseOnly {
            crate::common::wels_trace::WelsLog(
                self.trace.m_sLogCtx,
                crate::common::wels_trace::WELS_LOG_ERROR,
                "bParseOnly should be true for this API calling! \n",
            );
            p_ctx.iErrorCode |= DECODING_STATE::dsInvalidArgument.0;
            return DECODING_STATE::dsInvalidArgument;
        }
        let dec_started = std::time::Instant::now();

        if src.is_some() {
            p_ctx.bEndOfStreamFlag = false;
        } else {
            // "for CONSOLE MODE, when decoding LAST AU, kiSrcLen==0 && kpSrc==NULL"
            p_ctx.bEndOfStreamFlag = true;
            p_ctx.bInstantDecFlag = true;
        }

        p_ctx.iErrorCode = DECODING_STATE::dsErrorFree.0;
        // "add protection to disable EC here" (`:1216`).
        p_ctx.pParam.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
        p_ctx.iFeedbackNalRefIdc = -1;
        if !p_ctx.bFramePending {
            // `:1219-1220`. Every slot is written by `pNalLenInByte[iNalNum++] = …`
            // before anything reads it, and the one reader sums `0..iNalNum`.
            if let Some(p) = parser_bs(&mut p_ctx.pParserBsInfo) {
                p.iNalNum = 0;
                p.pNalLenInByte.fill(0);
            }
        }
        p_ctx.uiTimeStamp = pDstInfo.uiInBsTimeStamp;
        pDstInfo.uiOutBsTimeStamp = 0;

        // `:1230`. The picture-output parameters are never reached in parse-only mode:
        // `DecodeFrameConstruction` returns out of its `bParseOnly` arm before the
        // reconstruction path touches either. Locals here; nothing reads them back.
        let mut ppDstUnused: [*const u8; 3] = [ptr::null(); 3];
        let mut sDstInfoUnused = SBufferInfo::default();
        let (bs, len): (&[u8], i32) = match src {
            Some(s) => (s, s.len() as i32),
            None => (&[], 0),
        };
        crate::decoder::decoder_core::WelsDecodeBs(
            &mut *p_ctx,
            bs,
            len,
            &mut ppDstUnused,
            &mut sDstInfoUnused,
            ptr::null_mut(),
        );

        // `:1231-1236` — out of memory rebuilds the decoder over the saved parameter
        // block, the rebuild being the recovery.
        if p_ctx.iErrorCode & DECODING_STATE::dsOutOfMemory.0 != 0 {
            let sPrevParam = p_ctx.pParam;
            let _ = self.initialize(&sPrevParam);
            return DECODING_STATE::dsOutOfMemory;
        }

        // `:1238-1249` — the copy-out, field by field; the two raw pointers are minted
        // from the `Vec`s that own the bytes.
        let bFrameDone = !p_ctx.bFramePending;
        if bFrameDone {
            let filled = match parser_bs(&mut p_ctx.pParserBsInfo) {
                Some(p) if p.iNalNum != 0 => {
                    pDstInfo.iNalNum = p.iNalNum;
                    pDstInfo.pNalLenInByte = p.pNalLenInByte.as_mut_ptr();
                    pDstInfo.pDstBuff = p.pDstBuff.as_mut_ptr();
                    pDstInfo.iSpsWidthInPixel = p.iSpsWidthInPixel;
                    pDstInfo.iSpsHeightInPixel = p.iSpsHeightInPixel;
                    // Nothing writes the decoder-side `uiInBsTimeStamp`, so the
                    // caller's input timestamp is overwritten with zero on every
                    // completed frame.
                    pDstInfo.uiInBsTimeStamp = p.uiInBsTimeStamp;
                    pDstInfo.uiOutBsTimeStamp = p.uiOutBsTimeStamp;
                    true
                }
                _ => false,
            };
            if filled && p_ctx.iErrorCode == ERR_NONE {
                let stat = &mut p_ctx.pDecoderStatistics;
                stat.uiDecodedFrameCount = stat.uiDecodedFrameCount.wrapping_add(1);
                if stat.uiDecodedFrameCount == 0 {
                    ResetDecStatNums(stat);
                    stat.uiDecodedFrameCount = stat.uiDecodedFrameCount.wrapping_add(1);
                }
            }
        }

        p_ctx.bInstantDecFlag = false; // reset no-delay flag

        if p_ctx.iErrorCode != 0 && p_ctx.bPrintFrameErrorTraceFlag {
            crate::common::wels_trace::WelsLog(
                self.trace.m_sLogCtx,
                crate::common::wels_trace::WELS_LOG_INFO,
                &format!("decode failed, failure type:{} \n", p_ctx.iErrorCode),
            );
            p_ctx.bPrintFrameErrorTraceFlag = false;
        }
        p_ctx.dDecTime += dec_started.elapsed().as_secs_f64() * 1e3;
        DECODING_STATE(p_ctx.iErrorCode)
    }

    /// Drains the display reordering buffer only. The decoder core itself is flushed by the caller
    /// through [`Self::decode`] with `None` after signalling end of stream.
    ///
    /// Upstream: `CWelsDecoder::FlushFrame` in `welsDecoderExt.cpp`.
    ///
    /// Same output window as [`Self::decode`].
    pub fn flush(&mut self, pDstInfo: &mut SBufferInfo) -> DECODING_STATE {
        let mut ppDst = [ptr::null(); 3];
        self.flush_raw(&mut ppDst, pDstInfo)
    }

    pub(crate) fn flush_raw(
        &mut self,
        ppDst: &mut [*const u8; 3],
        pDstInfo: &mut SBufferInfo,
    ) -> DECODING_STATE {
        ppDst[0] = ptr::null();
        ppDst[1] = ptr::null();
        ppDst[2] = ptr::null();
        // Upstream `CWelsDecoder::FlushFrame` treats `pDstInfo` as a pure out-parameter.
        *pDstInfo = SBufferInfo::default();
        self.last_output = None;
        // With no context there is no reordering state to drain: the buffers are the
        // context's own fields.
        let Some(session) = self.session.as_mut() else {
            return DECODING_STATE::dsErrorFree;
        };
        match session {
            DecoderSession::Single(p_ctx) => {
                p_ctx.last_output_pic = None;
                if p_ctx.bEndOfStreamFlag
                    && !p_ctx.reorder_queue.is_empty()
                    && let Some(q) = p_ctx.reorder_queue.pop_ready(true)
                {
                    *pDstInfo = q.buffer_info.into_buffer_info();
                    p_ctx.last_output_pic =
                        stamp_dst_planes_reader(&q.pic, &q.frame_crop, ppDst, pDstInfo);
                    if pDstInfo.iBufferStatus == 1 {
                        self.last_output = p_ctx.last_output_pic.take();
                    }
                }
                DECODING_STATE::dsErrorFree
            }
            DecoderSession::Multi(mutex) => {
                let reset = {
                    let mt_sess = mutex.get_mut().unwrap_or_else(|e| e.into_inner());
                    let (mt, p_ctx) = (&mut mt_sess.mt, &mut *mt_sess.ctx);
                    p_ctx.last_output_pic = None;
                    mt.flush_deferred_logs(p_ctx);
                    if let Some(code) = mt.take_deferred_fatal_reset() {
                        let deferred_err = mt.take_deferred_error_code();
                        Some((code, deferred_err, p_ctx.sLogCtx, p_ctx.pParam))
                    } else if p_ctx.bEndOfStreamFlag {
                        let drain_out = if mt.has_pending_work(p_ctx) {
                            mt.drain_all(p_ctx, true)
                        } else {
                            Default::default()
                        };
                        if let Some(code) = drain_out.fatal_reset {
                            let deferred_err = mt.take_deferred_error_code() | drain_out.error_code;
                            Some((code, deferred_err, p_ctx.sLogCtx, p_ctx.pParam))
                        } else {
                            let deferred_err = mt.take_deferred_error_code() | drain_out.error_code;
                            if let Some(q) = p_ctx.reorder_queue.pop_ready(true) {
                                *pDstInfo = q.buffer_info.into_buffer_info();
                                self.last_output =
                                    stamp_dst_planes_reader(&q.pic, &q.frame_crop, ppDst, pDstInfo);
                                if !p_ctx.reorder_queue.is_empty() {
                                    if deferred_err != 0 {
                                        mt.push_deferred_error_code(deferred_err);
                                    }
                                    return DECODING_STATE::dsErrorFree;
                                }
                            }
                            return DECODING_STATE(deferred_err);
                        }
                    } else {
                        return DECODING_STATE::dsErrorFree;
                    }
                };
                if let Some((code, deferred_err, log_ctx, param)) = reset {
                    crate::decoder::decoder_core::WelsLog(
                        log_ctx,
                        crate::decoder::decoder_core::WELS_LOG_INFO,
                        &format!(
                            "ResetDecoder(), context error code is {}",
                            code | deferred_err
                        ),
                    );
                    let _ = self.initialize(&param);
                    return DECODING_STATE(code | deferred_err);
                }
                DECODING_STATE::dsErrorFree
            }
        }
    }

    pub(crate) fn slice_yuv_planes(
        &self,
        dst: &[*const u8; 3],
        y_len: usize,
        uv_len: usize,
    ) -> Option<(&[u8], &[u8], &[u8])> {
        let out = self.last_output.as_ref()?;
        if dst[0].is_null() || dst.map(|p| p as usize) != out.dst {
            return None;
        }
        let planes = out.pic.finalized_planes()?;
        let [off0, off1, off2] = out.offsets;
        Some((
            planes[0].get(off0..off0.checked_add(y_len)?)?,
            planes[1].get(off1..off1.checked_add(uv_len)?)?,
            planes[2].get(off2..off2.checked_add(uv_len)?)?,
        ))
    }

    pub(crate) fn slice_parser_nal_lengths(&self, ptr: *const i32, count: usize) -> &[i32] {
        let Some(DecoderSession::Single(p_ctx)) = self.session.as_ref() else {
            return &[];
        };
        if p_ctx.bFramePending {
            return &[];
        }
        let Some(p) = p_ctx.pParserBsInfo.as_deref() else {
            return &[];
        };
        let active_count = usize::try_from(p.iNalNum).unwrap_or(0);
        if ptr.is_null() || count == 0 || count != active_count || ptr != p.pNalLenInByte.as_ptr() {
            return &[];
        }
        p.pNalLenInByte.get(..count).unwrap_or(&[])
    }

    pub(crate) fn slice_parser_dst_buf(&self, ptr: *const u8, len: usize) -> &[u8] {
        let Some(DecoderSession::Single(p_ctx)) = self.session.as_ref() else {
            return &[];
        };
        if p_ctx.bFramePending {
            return &[];
        }
        let Some(p) = p_ctx.pParserBsInfo.as_deref() else {
            return &[];
        };
        if ptr.is_null() || len == 0 || ptr != p.pDstBuff.as_ptr() {
            return &[];
        }
        p.pDstBuff.get(..len).unwrap_or(&[])
    }

    /// Returns the decoder's actual H.264 capability descriptor (`WelsGetDecoderCapability`).
    ///
    /// Advertises Progressive High Profile (`profile_idc = 100`, `constraint_set4_flag = 1`,
    /// ITU-T H.264 Annex A.2.4.1) at Level 5.2 (`level_idc = 52`), matching what `ParseSps`
    /// and `GetLevelLimits` actually decode (8-bit 4:2:0/4:0:0 progressive, CABAC, B-slices,
    /// 8x8 transform, custom scaling lists, weighted prediction; no interlaced/MBAFF and no
    /// redundant pictures). High Profile `MaxCPB` and `MaxBR` include Annex A.3.3's 1.25x
    /// factor over Table A-1's 240,000 base.
    pub const fn capability() -> SDecoderCapability {
        SDecoderCapability {
            iProfileIdc: 100,
            iProfileIop: 0x08,
            iLevelIdc: 52,
            iMaxMbps: 2_073_600,
            iMaxFs: 36_864,
            iMaxCpb: 300_000,
            iMaxDpb: 184_320,
            iMaxBr: 300_000,
            bRedPicCap: false,
        }
    }

    /// Decodes a frame immediately without waiting for the next AU boundary.
    ///
    /// When `num_of_threads() <= 1`, runs synchronously with zero latency by
    /// calling [`Self::decode`] twice (with `src` and `None`, ORing the two
    /// `DECODING_STATE` results). When `num_of_threads() >= 2`, runs through the
    /// frame-pipelined MT queue: reconstruction starts at once, while output can
    /// still arrive up to `N - 1` calls later and must be drained via EOS +
    /// [`Self::flush`]. Ported from `CWelsDecoder::DecodeFrameNoDelay` in
    /// `welsDecoderExt.cpp`.
    pub fn decode_no_delay(
        &mut self,
        src: Option<&[u8]>,
        pDstInfo: &mut SBufferInfo,
    ) -> DECODING_STATE {
        let mut ppDst = [ptr::null(); 3];
        self.decode_no_delay_raw(src, &mut ppDst, pDstInfo)
    }

    pub(crate) fn decode_no_delay_raw(
        &mut self,
        src: Option<&[u8]>,
        ppDst: &mut [*const u8; 3],
        pDstInfo: &mut SBufferInfo,
    ) -> DECODING_STATE {
        if matches!(self.session, Some(DecoderSession::Multi(_))) {
            return self.decode_mt_raw(src, true, ppDst, pDstInfo);
        }
        let first = self.decode_raw(src, ppDst, pDstInfo);
        let second = self.decode_raw(None, ppDst, pDstInfo);
        DECODING_STATE(first.0 | second.0)
    }

    /// Dispatches raw option configuration by ID. Upstream: `CWelsDecoder::SetOption` in `welsDecoderExt.cpp`.
    ///
    /// # Safety
    ///
    /// `pOption` must be null or point at a readable, aligned object of the type
    /// `eOptionId` names, for the duration of this call (or for the decoder's lifetime
    /// in the case of `DECODER_OPTION_TRACE_CALLBACK_CONTEXT`).
    #[cfg(any(feature = "cxx-api", test))]
    #[allow(unsafe_code, dead_code)]
    pub(crate) unsafe fn set_option_raw(&mut self, eOptionId: i32, pOption: *mut c_void) -> i32 {
        // Upstream: `welsDecoderExt.cpp`. Nine arms, and two head clauses:
        //
        //   1. `NUM_OF_THREADS` first, and it operates on the decoder object's
        //      configured count before `initialize()` (returning `CM_INIT_PARA_ERROR`
        //      when initialized or passed null `pOption`);
        //   2. then, for every other id except the three trace ones, a missing
        //      context is `dsInitialOptExpected`.
        let opt = DECODER_OPTION::from_raw(eOptionId);
        if opt == Some(DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS) {
            if self.has_ctx() || pOption.is_null() {
                return CM_INIT_PARA_ERROR;
            }
            // SAFETY: `pOption` is non-null and, by `set_option_raw`'s `# Safety`
            // contract for `DECODER_OPTION_NUM_OF_THREADS`, points to a readable,
            // aligned `i32` (`int`) for this call.
            let threads = unsafe { pOption.cast::<i32>().read() };
            return self.set_num_of_threads(threads);
        }
        let ctx_needed = !matches!(
            opt,
            Some(
                DECODER_OPTION::DECODER_OPTION_TRACE_LEVEL
                    | DECODER_OPTION::DECODER_OPTION_TRACE_CALLBACK
                    | DECODER_OPTION::DECODER_OPTION_TRACE_CALLBACK_CONTEXT
            )
        );
        if ctx_needed && !self.has_ctx() {
            return DECODING_STATE::dsInitialOptExpected.0;
        }
        let Some(eOptionId) = opt else {
            return CM_INIT_PARA_ERROR;
        };

        match eOptionId {
            // `pOption` is tested per arm, and the arms disagree about what a
            // null means: `END_OF_STREAM` and `ERROR_CON_IDC` reject it, the
            // trace ones dereference it, `STATISTICS_LOG_INTERVAL` reaches the
            // trailing `cmInitParaError`.
            DECODER_OPTION::DECODER_OPTION_END_OF_STREAM => {
                if pOption.is_null() {
                    return CM_INIT_PARA_ERROR;
                }
                self.set_end_of_stream(unsafe { pOption.cast::<i32>().read() } != 0);
                CM_RESULT_SUCCESS
            }
            DECODER_OPTION::DECODER_OPTION_ERROR_CON_IDC => {
                if pOption.is_null() {
                    return CM_INIT_PARA_ERROR;
                }
                // The blob is an `int`, run through
                // `WELS_CLIP3 (iVal, ERROR_CON_DISABLE, …FREEZE_RES_CHANGE)`
                // before the store (`welsDecoderExt.cpp`). Reading it as
                // `*const ERROR_CON_IDC` would be undefined for anything outside
                // 0..=7, which is exactly the range the clamp enforces, so it
                // crosses as an `i32` and becomes an `ERROR_CON_IDC` only once
                // `Decoder::set_error_concealment` has clamped it — which is also
                // where the parse-only refusal lives.
                self.set_error_concealment(unsafe { pOption.cast::<i32>().read() })
            }
            // The three trace options — `welsDecoderExt.cpp`. These are
            // the three ids that work without a context.
            DECODER_OPTION::DECODER_OPTION_TRACE_LEVEL
            | DECODER_OPTION::DECODER_OPTION_TRACE_CALLBACK
            | DECODER_OPTION::DECODER_OPTION_TRACE_CALLBACK_CONTEXT => {
                if pOption.is_null() {
                    return CM_INIT_PARA_ERROR;
                }
                match eOptionId {
                    DECODER_OPTION::DECODER_OPTION_TRACE_LEVEL => {
                        self.set_trace_level(unsafe { pOption.cast::<u32>().read() });
                    }
                    DECODER_OPTION::DECODER_OPTION_TRACE_CALLBACK => unsafe {
                        self.set_trace_callback(pOption.cast::<WelsTraceCallback>().read());
                    },
                    // The one value whose window outlives the call — see the
                    // contract.
                    _ => unsafe {
                        self.set_trace_callback_context(pOption.cast::<*mut c_void>().read());
                    },
                }
                CM_RESULT_SUCCESS
            }
            // Get-only options in `welsDecoderExt.cpp`; setting them returns `cmInitParaError`.
            DECODER_OPTION::DECODER_OPTION_GET_STATISTICS
            | DECODER_OPTION::DECODER_OPTION_GET_SAR_INFO => CM_INIT_PARA_ERROR,
            // A null `pOption` is `cmInitParaError`.
            DECODER_OPTION::DECODER_OPTION_STATISTICS_LOG_INTERVAL => {
                if pOption.is_null() {
                    return CM_INIT_PARA_ERROR;
                }
                if self.set_statistics_log_interval(unsafe { pOption.cast::<u32>().read() }) {
                    CM_RESULT_SUCCESS
                } else {
                    DECODING_STATE::dsInitialOptExpected.0
                }
            }
            // `:583` — an id with no arm is an error.
            _ => CM_INIT_PARA_ERROR,
        }
    }

    /// Dispatches raw option query by ID. Upstream: `CWelsDecoder::GetOption` in `welsDecoderExt.cpp`.
    ///
    /// # Safety
    ///
    /// `pOption` must be null or point at a writable, aligned object of the type
    /// `eOptionId` names, for the duration of this call.
    #[cfg(any(feature = "cxx-api", test))]
    #[allow(unsafe_code, dead_code)]
    pub(crate) unsafe fn get_option_raw(&self, eOptionId: i32, pOption: *mut c_void) -> i32 {
        // Upstream: `welsDecoderExt.cpp`. Three head clauses, in this order:
        //
        //   1. `NUM_OF_THREADS` is answered before the context is looked at —
        //      it is the object's field, not the context's, and it is the one id
        //      that works on an uninitialized decoder;
        //   2. then `pDecContext == NULL` -> `cmInitExpected`;
        //   3. then `pOption == NULL` -> `cmInitParaError`.
        //
        // So a null `pOption` on an uninitialized decoder reports
        // `cmInitExpected`, not `cmInitParaError`.
        let opt = DECODER_OPTION::from_raw(eOptionId);
        if opt == Some(DECODER_OPTION::DECODER_OPTION_NUM_OF_THREADS) {
            if pOption.is_null() {
                return CM_INIT_PARA_ERROR;
            }
            // SAFETY: `pOption` is non-null and, by `get_option_raw`'s `# Safety`
            // contract for `DECODER_OPTION_NUM_OF_THREADS`, points to a writable,
            // aligned `i32` (`int`) for this call.
            unsafe { pOption.cast::<i32>().write(self.num_of_threads()) };
            return CM_RESULT_SUCCESS;
        }
        if !self.has_ctx() {
            return CM_INIT_EXPECTED;
        }
        if pOption.is_null() {
            return CM_INIT_PARA_ERROR;
        }
        let Some(eOptionId) = opt else {
            return CM_INIT_PARA_ERROR;
        };

        // Past the head clauses every arm below has a context, so each accessor's
        // `Option` is `Some`.
        macro_rules! write_i32 {
            ($v:expr) => {{
                let Some(v) = $v else {
                    return CM_INIT_EXPECTED;
                };
                unsafe { pOption.cast::<i32>().write(v) };
                return CM_RESULT_SUCCESS;
            }};
        }

        match eOptionId {
            DECODER_OPTION::DECODER_OPTION_END_OF_STREAM => {
                write_i32!(Some(i32::from(self.end_of_stream())))
            }
            // The four `LONG_TERM_REF` arms.
            DECODER_OPTION::DECODER_OPTION_IDR_PIC_ID => write_i32!(self.cur_idr_pic_id()),
            DECODER_OPTION::DECODER_OPTION_FRAME_NUM => write_i32!(self.frame_num()),
            DECODER_OPTION::DECODER_OPTION_LTR_MARKING_FLAG => {
                write_i32!(self.ltr_marking_flag())
            }
            DECODER_OPTION::DECODER_OPTION_LTR_MARKED_FRAME_NUM => {
                write_i32!(self.ltr_marked_frame_num())
            }
            DECODER_OPTION::DECODER_OPTION_VCL_NAL => write_i32!(self.feedback_vcl_nal()),
            DECODER_OPTION::DECODER_OPTION_TEMPORAL_ID => {
                write_i32!(self.feedback_temporal_id())
            }
            DECODER_OPTION::DECODER_OPTION_IS_REF_PIC => {
                write_i32!(self.feedback_is_ref_pic())
            }
            // Upstream: `welsDecoderExt.cpp`. The mode the decoder actually runs
            // with is only visible through this option.
            DECODER_OPTION::DECODER_OPTION_ERROR_CON_IDC => {
                write_i32!(self.error_concealment().map(|idc| idc as i32))
            }
            // Option GET_STATISTICS. Upstream: `welsDecoderExt.cpp`.
            DECODER_OPTION::DECODER_OPTION_GET_STATISTICS => {
                let Some(stats) = self.statistics() else {
                    return CM_INIT_EXPECTED;
                };
                unsafe { pOption.cast::<SDecoderStatistics>().write(stats) };
                CM_RESULT_SUCCESS
            }
            // An `unsigned int` on this id, in both directions.
            DECODER_OPTION::DECODER_OPTION_STATISTICS_LOG_INTERVAL => {
                let Some(v) = self.statistics_log_interval() else {
                    return CM_INIT_EXPECTED;
                };
                unsafe { pOption.cast::<u32>().write(v) };
                CM_RESULT_SUCCESS
            }
            // `:664-672`. The caller's struct is zeroed before the SPS check, so
            // a refusal still leaves zeros rather than the caller's stack.
            DECODER_OPTION::DECODER_OPTION_GET_SAR_INFO => {
                unsafe { pOption.cast::<SVuiSarInfo>().write(SVuiSarInfo::default()) };
                let Some(sar) = self.sar_info() else {
                    return CM_INIT_EXPECTED;
                };
                let Some(sar) = sar else {
                    return CM_INIT_EXPECTED;
                };
                unsafe { pOption.cast::<SVuiSarInfo>().write(sar) };
                CM_RESULT_SUCCESS
            }
            DECODER_OPTION::DECODER_OPTION_PROFILE => {
                let Some(v) = self.active_sps_profile() else {
                    return CM_INIT_EXPECTED;
                };
                write_i32!(v)
            }
            DECODER_OPTION::DECODER_OPTION_LEVEL => {
                let Some(v) = self.active_sps_level() else {
                    return CM_INIT_EXPECTED;
                };
                write_i32!(v)
            }
            DECODER_OPTION::DECODER_OPTION_NUM_OF_FRAMES_REMAINING_IN_BUFFER => {
                // `:688-694`. The count is the context's own.
                unsafe { pOption.cast::<i32>().write(self.frames_remaining()) };
                CM_RESULT_SUCCESS
            }
            // `:696` — an id with no arm is an error, not a silent success.
            _ => CM_INIT_PARA_ERROR,
        }
    }

    fn sync_log_ctx(&mut self) {
        let log_ctx = self.trace.log_context();
        self.with_ctx_mut(|pCtx| {
            pCtx.sLogCtx = log_ctx;
        });
    }
}

/// Matches `DECODING_STATE CWelsDecoder::ReorderPicturesInDisplay (...)`.
///
/// A stream that cannot reorder — baseline, a POC type this decoder derives no POC
/// for, or a VUI that promises output order is decoding order — is handed its
/// picture the moment it is decoded. Everything else goes into
/// [`ReorderQueue`](crate::decoder::reorder_queue::ReorderQueue)
/// and comes out by Annex C.4.5.3 bumping.
fn ReorderPicturesInDisplay(
    pCtx: &mut crate::decoder::decoder_core::SWelsDecoderContext,
    ppDst: &mut [*const u8; 3],
    pDstInfo: &mut SBufferInfo,
) {
    let stored_snap = pCtx.last_frame_dpb_snapshot.take();
    if pDstInfo.iBufferStatus != 1 {
        return;
    }
    debug_assert!(
        stored_snap.is_some()
            || crate::decoder::decoder_context::active_sps(&pCtx.sSpsPpsCtx, pCtx.active_sps)
                .is_none(),
        "expected pre-WriteBackActiveParameters DPB snapshot when iBufferStatus == 1"
    );
    let Some(snap) = stored_snap.or_else(|| capture_frame_dpb_snapshot(pCtx)) else {
        return;
    };
    if !snap.reorder_pictures && pCtx.reorder_queue.is_empty() {
        return;
    }
    let Some(pic) = pCtx
        .last_output_pic
        .as_ref()
        .map(|h| h.pic.clone())
        .or_else(|| {
            pCtx.pLastDecPicInfo
                .pPreviousDecodedPictureInDpb
                .as_ref()
                .map(|e| e.pic.clone())
        })
    else {
        return;
    };
    let buf_info = SBufferedBufferInfo::from_buffer_info(pDstInfo);
    pDstInfo.iBufferStatus = 0;
    pCtx.last_output_pic = None;
    pCtx.reorder_queue
        .push_frame(pic, buf_info, snap.frame_poc, &snap);
    if let Some(q) = pCtx.reorder_queue.pop_ready(false) {
        *pDstInfo = q.buffer_info.into_buffer_info();
        pCtx.last_output_pic = stamp_dst_planes_reader(&q.pic, &q.frame_crop, ppDst, pDstInfo);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::bit_stream::TestBitWriter;
    use crate::decoder::pic_queue::{AcquireError, DpbEntry, ProgressivePicPool};
    use crate::decoder::reorder_queue::FrameDpbSnapshot;

    fn push_ipcm_mb(w: &mut TestBitWriter, mb_type: u32, y_val: u8) {
        w.write_ue(mb_type);
        w.byte_align_zero();
        w.write_bytes(&[y_val; 256]);
        w.write_bytes(&[128u8; 128]);
    }

    fn make_mt_decoder(threads: i32, ec: ERROR_CON_IDC) -> Decoder {
        let mut dec = Decoder::new();
        assert_eq!(dec.set_num_of_threads_for_test(threads), CM_RESULT_SUCCESS);
        let mut param = SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = ec;
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_SVC;
        assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);
        if threads >= 2 {
            assert!(
                dec.num_of_threads() >= 2,
                "expected MT threads >= 2 when requested {threads}, got {}",
                dec.num_of_threads()
            );
        }
        dec
    }

    #[derive(Debug, PartialEq, Eq)]
    struct DecodedFrame {
        width: i32,
        height: i32,
        timestamp: u64,
        yuv: Vec<u8>,
    }

    fn solid_yuv(y_val: u8, w: usize, h: usize) -> Vec<u8> {
        let mut yuv = vec![y_val; w * h];
        yuv.resize(w * h + (w * h) / 2, 128);
        yuv
    }

    fn collect_decoded_frame(dec: &Decoder, info: &SBufferInfo, out: &mut Vec<DecodedFrame>) {
        if info.iBufferStatus != 1 {
            return;
        }
        let sys = info.UsrData.sys();
        let mut yuv = Vec::with_capacity((sys.iWidth * sys.iHeight * 3 / 2).max(0) as usize);
        for row in info.y_rows(dec) {
            yuv.extend_from_slice(row);
        }
        for row in info.u_rows(dec) {
            yuv.extend_from_slice(row);
        }
        for row in info.v_rows(dec) {
            yuv.extend_from_slice(row);
        }
        out.push(DecodedFrame {
            width: sys.iWidth,
            height: sys.iHeight,
            timestamp: info.uiOutYuvTimeStamp,
            yuv,
        });
    }

    fn decode_all_frames(
        dec: &mut Decoder,
        aus: &[&[u8]],
        no_delay: bool,
    ) -> (Vec<DecodedFrame>, i32) {
        let mut frames = Vec::new();
        let mut err_union = 0i32;
        dec.set_end_of_stream(false);
        for (idx, &au) in aus.iter().enumerate() {
            let mut info = SBufferInfo::default();
            info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
            let st = if no_delay {
                dec.decode_no_delay(Some(au), &mut info)
            } else {
                dec.decode(Some(au), &mut info)
            };
            err_union |= st.0;
            collect_decoded_frame(dec, &info, &mut frames);
        }
        dec.set_end_of_stream(true);
        let mut info = SBufferInfo::default();
        let st = if no_delay {
            dec.decode_no_delay(None, &mut info)
        } else {
            dec.decode(None, &mut info)
        };
        err_union |= st.0;
        collect_decoded_frame(dec, &info, &mut frames);
        for _ in 0..dec.frames_remaining() {
            let mut finfo = SBufferInfo::default();
            let fst = dec.flush(&mut finfo);
            err_union |= fst.0;
            collect_decoded_frame(dec, &finfo, &mut frames);
        }
        (frames, err_union)
    }

    fn run_aus_with(
        aus: &[&[u8]],
        threads: i32,
        ec: ERROR_CON_IDC,
        no_delay: bool,
    ) -> (Vec<DecodedFrame>, i32, SDecoderStatistics) {
        let mut dec = make_mt_decoder(threads, ec);
        let (frames, err_union) = decode_all_frames(&mut dec, aus, no_delay);
        let stats = dec.statistics().expect("statistics");
        dec.uninitialize();
        for f in &frames {
            assert!(f.width > 0 && f.height > 0);
        }
        (frames, err_union, stats)
    }

    fn assert_stats_parity(label: &str, got: &SDecoderStatistics, want: &SDecoderStatistics) {
        let fields = |s: &SDecoderStatistics| {
            (
                (
                    s.uiWidth,
                    s.uiHeight,
                    s.uiProfile,
                    s.uiLevel,
                    s.uiDecodedFrameCount,
                    s.uiResolutionChangeTimes,
                    s.iAvgLumaQp,
                    s.uiIDRCorrectNum,
                ),
                (
                    s.uiEcIDRNum,
                    s.uiEcFrameNum,
                    s.uiIDRLostNum,
                    s.uiFreezingIDRNum,
                    s.uiFreezingNonIDRNum,
                    s.uiAvgEcRatio,
                    s.uiAvgEcPropRatio,
                ),
                (
                    s.iSpsReportErrorNum,
                    s.iSubSpsReportErrorNum,
                    s.iPpsReportErrorNum,
                    s.iSpsNoExistNalNum,
                    s.iSubSpsNoExistNalNum,
                    s.iPpsNoExistNalNum,
                    s.iCurrentActiveSpsId,
                    s.iCurrentActivePpsId,
                    s.iStatisticsLogInterval,
                ),
            )
        };
        assert_eq!(fields(got), fields(want), "{label}: statistics mismatch");
    }

    fn concat_nals(parts: &[&[u8]]) -> Vec<u8> {
        parts.iter().copied().flatten().copied().collect()
    }

    fn make_sps(
        profile: u32,
        sps_id: u32,
        poc_type: u32,
        num_ref: u32,
        mb_w: u32,
        mb_h: u32,
        reorder_vui: Option<(u32, u32)>,
    ) -> Vec<u8> {
        let mut w = TestBitWriter::new();
        w.write_bits(8, profile);
        w.write_bits(8, if profile == 66 { 0xC0 } else { 0x00 });
        w.write_bits(8, 10);
        w.write_ue(sps_id);
        w.write_ue(0); // log2_max_frame_num_minus4 (=4)
        w.write_ue(poc_type);
        if poc_type == 0 {
            w.write_ue(0); // log2_max_poc_lsb_minus4 (=4)
        }
        w.write_ue(num_ref);
        w.write_bit(0); // gaps_in_frame_num_value_allowed_flag = 0
        w.write_ue(mb_w - 1);
        w.write_ue(mb_h - 1);
        w.write_bits(
            4,
            if reorder_vui.is_some() {
                0b1101
            } else {
                0b1100
            },
        );
        if let Some((max_reorder, max_buf)) = reorder_vui {
            w.write_bits(9, 0b0_0000_0001); // only bitstream_restriction_flag = 1
            w.write_bit(1); // motion_vectors_over_pic_boundaries_flag
            w.write_ue(0);
            w.write_ue(0);
            w.write_ue(10);
            w.write_ue(10);
            w.write_ue(max_reorder);
            w.write_ue(max_buf);
        }
        w.into_annexb(0x67)
    }

    fn make_pps(pps_id: u32, sps_id: u32) -> Vec<u8> {
        let mut w = TestBitWriter::new();
        w.write_ue(pps_id);
        w.write_ue(sps_id);
        w.write_bits(2, 0); // CAVLC, bottom_field=0
        w.write_ue(0); // num_slice_groups_minus1
        w.write_ue(0); // num_ref_idx_l0_default_active_minus1
        w.write_ue(0); // num_ref_idx_l1_default_active_minus1
        w.write_bits(3, 0); // weighted_pred=0, weighted_bipred=0
        w.write_ue(0); // pic_init_qp_minus26
        w.write_ue(0); // pic_init_qs_minus26
        w.write_ue(0); // chroma_qp_index_offset
        w.write_bits(3, 0); // deblock_ctl=0, cip=0, red=0
        w.into_annexb(0x68)
    }

    fn make_idr_ipcm(
        pps_id: u32,
        idr_pic_id: u32,
        poc_lsb: Option<u32>,
        no_output_prior: bool,
        first_mb: u32,
        mb_count: usize,
        y_val: u8,
    ) -> Vec<u8> {
        let mut w = TestBitWriter::new();
        w.write_ue(first_mb);
        w.write_ue(7); // I_SLICE (constrained IDR)
        w.write_ue(pps_id);
        w.write_bits(4, 0); // frame_num = 0
        w.write_ue(idr_pic_id);
        if let Some(lsb) = poc_lsb {
            w.write_bits(4, lsb);
        }
        w.write_bit(u32::from(no_output_prior));
        w.write_bit(0); // long_term_reference_flag = 0
        w.write_ue(0); // slice_qp_delta
        for _ in 0..mb_count {
            push_ipcm_mb(&mut w, 25, y_val);
        }
        w.into_annexb(0x65)
    }

    fn make_p_ipcm(
        fn_val: u32,
        poc_lsb: Option<u32>,
        mmco5: bool,
        mb_count: usize,
        y_val: u8,
    ) -> Vec<u8> {
        let mut w = TestBitWriter::new();
        w.write_ue(0);
        w.write_ue(0); // P_SLICE
        w.write_ue(0);
        w.write_bits(4, fn_val);
        if let Some(lsb) = poc_lsb {
            w.write_bits(4, lsb);
        }
        w.write_bits(2, 0); // override=0, rplr_l0=0
        if mmco5 {
            w.write_bit(1); // adaptive_ref_pic_marking_mode_flag = 1
            w.write_ue(5); // MMCO_RESET
            w.write_ue(0); // MMCO_END
        } else {
            w.write_bit(0);
        }
        w.write_ue(0);
        for _ in 0..mb_count {
            w.write_ue(0); // mb_skip_run = 0
            push_ipcm_mb(&mut w, 30, y_val);
        }
        w.into_annexb(0x61)
    }

    fn make_nonref_b_ipcm(fn_val: u32, poc_lsb: u32, y_val: u8) -> Vec<u8> {
        let mut w = TestBitWriter::new();
        w.write_ue(0);
        w.write_ue(1); // B_SLICE
        w.write_ue(0);
        w.write_bits(4, fn_val);
        w.write_bits(4, poc_lsb);
        w.write_bit(1); // direct_spatial_mv_pred_flag = 1
        w.write_bits(3, 0); // override=0, rplr_l0=0, rplr_l1=0
        w.write_ue(0);
        w.write_ue(0); // mb_skip_run = 0
        push_ipcm_mb(&mut w, 48, y_val);
        w.into_annexb(0x01)
    }

    #[test]
    fn decoder_is_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Decoder>();
    }

    #[test]
    fn flush_releases_pool_ref_count_and_runs_deferred_set_unref() {
        let mut dec = Decoder::new();
        let mut param = SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

        {
            let Some(DecoderSession::Single(ctx)) = dec.session.as_mut() else {
                panic!("expected Single initialized session");
            };
            let mut pool = ProgressivePicPool::try_new(false, 2, 32, 32).expect("pool allocates");

            let (pw0, r0) = pool.acquire(true).expect("first slot");
            pw0.finish();

            let (pw1, r1) = pool.acquire(true).expect("second slot");
            pw1.finish();

            // Pool capacity is 2 and both slots are held -> exhausted.
            assert_eq!(pool.acquire(true).err(), Some(AcquireError::Full));

            // Pin second slot in DPB as short-term ref while first is only held by ReorderQueue.
            let mut e1 = DpbEntry::from_reader(r1.clone());
            e1.frame_poc = 4;
            ctx.sRefPic.pShortRefList[0][0] = Some(e1);
            ctx.sRefPic.uiShortRefCount[0] = 1;

            let snap = FrameDpbSnapshot {
                reorder_pictures: true,
                dpb_size: 4,
                core_seq_num: 1,
                ..FrameDpbSnapshot::default()
            };
            let mut info0 = SBufferInfo::default();
            info0.iBufferStatus = 1;
            info0.UsrData.sys_mut().iWidth = 32;
            info0.UsrData.sys_mut().iHeight = 32;
            ctx.reorder_queue.push_frame(
                r0,
                SBufferedBufferInfo::from_buffer_info(&info0),
                2,
                &snap,
            );

            let mut info1 = SBufferInfo::default();
            info1.iBufferStatus = 1;
            info1.UsrData.sys_mut().iWidth = 32;
            info1.UsrData.sys_mut().iHeight = 32;
            ctx.reorder_queue.push_frame(
                r1,
                SBufferedBufferInfo::from_buffer_info(&info1),
                4,
                &snap,
            );

            ctx.pPicBuff = Some(Box::new(pool));
        }

        assert_eq!(dec.frames_remaining(), 2);

        dec.set_end_of_stream(true);
        let mut out0 = SBufferInfo::default();
        assert_eq!(dec.flush(&mut out0), DECODING_STATE::dsErrorFree);
        assert_eq!(out0.iBufferStatus, 1);
        assert_eq!(dec.frames_remaining(), 1);

        let mut out1 = SBufferInfo::default();
        assert_eq!(dec.flush(&mut out1), DECODING_STATE::dsErrorFree);
        assert_eq!(out1.iBufferStatus, 1);
        assert_eq!(dec.frames_remaining(), 0);

        // `out1` superseded `out0` in `dec.last_output`, dropping all readers for slot 0 so
        // it is immediately recyclable; slot 1 remains pinned by `sRefPic` + `dec.last_output`.
        let Some(DecoderSession::Single(ctx)) = dec.session.as_mut() else {
            panic!("expected Single initialized session");
        };
        let pool = ctx.pPicBuff.as_deref_mut().unwrap();
        let (pw_recycled, _r_recycled) =
            pool.acquire(true).expect("slot 0 must be free after flush");
        assert_eq!(
            pool.acquire(true).err(),
            Some(AcquireError::Full),
            "slot 1 must still be pinned by DPB and last_output"
        );
        pw_recycled.abort();
        drop(_r_recycled);
    }

    #[test]
    fn mt_multislice_per_slice_rplr_and_mixed_slice_types() {
        let sps = make_sps(66, 0, 2, 3, 2, 2, None);
        let pps = make_pps(0, 0);
        let idr = make_idr_ipcm(0, 0, None, false, 0, 4, 40);
        let au0 = concat_nals(&[&sps, &pps, &idr]);
        let au1 = make_p_ipcm(1, None, false, 4, 200);

        let mut au2_s0 = TestBitWriter::new();
        au2_s0.write_ue(0);
        au2_s0.write_ue(0);
        au2_s0.write_ue(0);
        au2_s0.write_bits(4, 2);
        au2_s0.write_bits(3, 0);
        au2_s0.write_ue(0);
        au2_s0.write_ue(2); // skip MB 0,1

        let mut au2_s1 = TestBitWriter::new();
        au2_s1.write_ue(2);
        au2_s1.write_ue(0);
        au2_s1.write_ue(0);
        au2_s1.write_bits(4, 2);
        au2_s1.write_bit(1); // num_ref_idx_active_override_flag
        au2_s1.write_ue(1);
        au2_s1.write_bit(1); // ref_pic_list_modification_flag_l0
        au2_s1.write_ue(0);
        au2_s1.write_ue(1); // abs_diff_pic_num_minus1 = 1 -> frame_num 0
        au2_s1.write_ue(3);
        au2_s1.write_bit(0);
        au2_s1.write_ue(0);
        au2_s1.write_ue(2); // skip MB 2,3

        let mut au3_s0 = TestBitWriter::new();
        au3_s0.write_ue(0);
        au3_s0.write_ue(2); // I slice in top half
        au3_s0.write_ue(0);
        au3_s0.write_bits(4, 3);
        au3_s0.write_ue(0);
        for _ in 0..2 {
            push_ipcm_mb(&mut au3_s0, 25, 100);
        }

        let mut au3_s1 = TestBitWriter::new();
        au3_s1.write_ue(2);
        au3_s1.write_ue(0); // P slice in bottom half -> frame_num 0
        au3_s1.write_ue(0);
        au3_s1.write_bits(4, 3);
        au3_s1.write_bit(0);
        au3_s1.write_bit(1);
        au3_s1.write_ue(0);
        au3_s1.write_ue(2);
        au3_s1.write_ue(3);
        au3_s1.write_ue(0);
        au3_s1.write_ue(2);

        let au2 = concat_nals(&[&au2_s0.into_annexb(0x41), &au2_s1.into_annexb(0x41)]);
        let au3 = concat_nals(&[&au3_s0.into_annexb(0x01), &au3_s1.into_annexb(0x01)]);
        let aus: [&[u8]; 4] = [&au0, &au1, &au2, &au3];

        // Confirm AU 2 and AU 3 actually produced distinct top/bottom row luma.
        let (check_frames, check_st, _) =
            run_aus_with(&aus, 1, ERROR_CON_IDC::ERROR_CON_DISABLE, true);
        assert_eq!(check_st, 0);
        let row_samples: Vec<(u8, u8)> = check_frames
            .iter()
            .map(|f| (f.yuv[0], f.yuv[16 * 32]))
            .collect();
        assert_eq!(
            row_samples,
            vec![(40, 40), (200, 200), (200, 40), (100, 40)]
        );

        for no_delay in [false, true] {
            let (expected, st1, stats1) =
                run_aus_with(&aus, 1, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
            assert_eq!(st1, 0);
            assert_eq!(expected.len(), 4);
            for threads in [2, 4] {
                let (got, st, stats) =
                    run_aus_with(&aus, threads, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
                assert_eq!(st, 0);
                assert_eq!(
                    got, expected,
                    "per-slice RPLR/I+P mismatch (threads={threads})"
                );
                assert_stats_parity(
                    &format!("per-slice RPLR/I+P threads={threads}"),
                    &stats,
                    &stats1,
                );
            }
        }
    }

    #[test]
    fn mt_mmco5_with_b_frame_reordering_parity() {
        let sps = make_sps(77, 0, 0, 3, 1, 1, None);
        let pps = make_pps(0, 0);
        let idr = make_idr_ipcm(0, 0, Some(0), false, 0, 1, 30);
        let au0 = concat_nals(&[&sps, &pps, &idr]);
        let au1 = make_p_ipcm(1, Some(4), false, 1, 90);
        let au2 = make_nonref_b_ipcm(2, 2, 60);
        let au3 = make_p_ipcm(2, Some(8), true, 1, 150);
        let au4 = make_p_ipcm(1, Some(4), false, 1, 210);
        let au5 = make_nonref_b_ipcm(2, 2, 180);
        let aus: [&[u8]; 6] = [&au0, &au1, &au2, &au3, &au4, &au5];
        let expected_yuvs: Vec<Vec<u8>> = [30u8, 60, 90, 150, 180, 210]
            .into_iter()
            .map(|y| solid_yuv(y, 16, 16))
            .collect();

        for no_delay in [false, true] {
            let (expected, st1, stats1) =
                run_aus_with(&aus, 1, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
            assert_eq!(st1, 0);
            let got_yuvs1: Vec<&[u8]> = expected.iter().map(|f| f.yuv.as_slice()).collect();
            let expected_slices: Vec<&[u8]> = expected_yuvs.iter().map(|v| v.as_slice()).collect();
            assert_eq!(got_yuvs1, expected_slices, "ST display order mismatch");

            for threads in [2, 4] {
                let (got, st, stats) =
                    run_aus_with(&aus, threads, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
                assert_eq!(st, 0);
                assert_eq!(
                    got, expected,
                    "MMCO5+B display order/pixel mismatch (threads={threads})"
                );
                assert_stats_parity(&format!("MMCO5+B threads={threads}"), &stats, &stats1);
            }
        }
    }

    #[test]
    fn mt_frame_gap_ec_disable_returns_ds_ref_lost() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);
        let idr = make_idr_ipcm(0, 0, None, false, 0, 1, 40);
        let au0 = concat_nals(&[&sps, &pps, &idr]);

        let mut gap_p = TestBitWriter::new();
        gap_p.write_ue(0);
        gap_p.write_ue(0);
        gap_p.write_ue(0);
        gap_p.write_bits(4, 2); // frame_num = 2 after 0 -> gap!
        gap_p.write_bits(3, 0);
        gap_p.write_ue(0);
        gap_p.write_ue(1);
        let au_gap = gap_p.into_annexb(0x41);

        for threads in [1, 2] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_DISABLE);
            let (idr_frames, idr_st) = decode_all_frames(&mut dec, &[&au0], true);
            assert_eq!(idr_st, 0);
            assert_eq!(
                idr_frames.len(),
                1,
                "threads={threads}: IDR must emit before gap"
            );

            dec.set_end_of_stream(false);
            let mut gap_info = SBufferInfo::default();
            let st = dec.decode_no_delay(Some(&au_gap), &mut gap_info);
            assert_eq!(
                st,
                DECODING_STATE::dsRefLost,
                "threads={threads}: frame gap must return exact dsRefLost, got {st:?}"
            );
            assert_eq!(gap_info.iBufferStatus, 0);
            dec.uninitialize();
        }
    }

    #[test]
    fn st_mark_failure_does_not_duplicate_previous_frame_in_reorder() {
        let sps = make_sps(77, 0, 0, 2, 1, 1, None);
        let pps = make_pps(0, 0);
        let idr = make_idr_ipcm(0, 0, Some(0), false, 0, 1, 40);
        let au0 = concat_nals(&[&sps, &pps, &idr]);
        let au1 = make_p_ipcm(1, Some(4), false, 1, 120);
        let au2_dup_fn = make_p_ipcm(1, Some(8), false, 1, 200);

        let y120_yuv = solid_yuv(120, 16, 16);
        let mut dec = make_mt_decoder(1, ERROR_CON_IDC::ERROR_CON_DISABLE);
        let (emitted, _) = decode_all_frames(&mut dec, &[&au0, &au1, &au2_dup_fn], false);
        assert!(
            !emitted
                .iter()
                .any(|f| f.timestamp == 3000 && f.yuv == y120_yuv),
            "mark failure must not duplicate previous picture (Y=120) with ts=3000"
        );
        dec.uninitialize();
    }

    #[test]
    fn mt_nodelay_consecutive_idrs_same_idr_pic_id_do_not_drop_frames() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);
        let idr1 = make_idr_ipcm(0, 0, None, false, 0, 1, 40);
        let idr2 = make_idr_ipcm(0, 0, None, false, 0, 1, 180);
        let au_with_ps1 = concat_nals(&[&sps, &pps, &idr1]);
        let au_with_ps2 = concat_nals(&[&sps, &pps, &idr2]);

        // Case A: repeated SPS+PPS before second IDR with idr_pic_id=0.
        // Case B: bare IDRs back-to-back sharing idr_pic_id=0.
        for (label, aus) in [
            (
                "repeated_ps",
                [au_with_ps1.as_slice(), au_with_ps2.as_slice()],
            ),
            ("bare_idr", [au_with_ps1.as_slice(), idr2.as_slice()]),
        ] {
            let (want, st0, stats0) =
                run_aus_with(&aus, 1, ERROR_CON_IDC::ERROR_CON_SLICE_COPY, true);
            assert_eq!(st0, 0, "{label}: ST decode failed");
            assert_eq!(want.len(), 2, "{label}: expected 2 ST frames");
            assert_eq!(want[0].yuv, solid_yuv(40, 16, 16));
            assert_eq!(want[1].yuv, solid_yuv(180, 16, 16));

            for threads in [2, 4] {
                let (got, st, stats) =
                    run_aus_with(&aus, threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY, true);
                assert_eq!(st, 0, "{label} threads={threads}: MT decode failed");
                assert_eq!(
                    got, want,
                    "{label} threads={threads}: MT dropped/altered IDR"
                );
                assert_stats_parity(&format!("{label} threads={threads}"), &stats, &stats0);
            }
        }
    }

    #[test]
    fn mt_nodelay_overwritten_sps_idr_does_not_merge_or_panic() {
        let sps_small = make_sps(66, 0, 2, 1, 5, 10, None);
        let pps = make_pps(0, 0);
        let idr_slice0 = make_idr_ipcm(0, 0, None, false, 0, 36, 50);
        let call1 = concat_nals(&[&sps_small, &pps, &idr_slice0]);

        let sps_large = make_sps(66, 0, 2, 1, 10, 10, None);
        // first_mb_in_slice = 99 (> 5*10, <= 10*10) would OOB if merged against old geometry.
        let idr_slice1 = make_idr_ipcm(0, 0, None, false, 99, 1, 120);
        let call2 = concat_nals(&[&sps_large, &idr_slice1]);

        for threads in [1, 4] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
            let _ = decode_all_frames(&mut dec, &[&call1, &call2], true);
            dec.uninitialize();
        }
    }

    #[test]
    fn mt_reordering_res_change_no_output_of_prior_pics_parity() {
        let sps1 = make_sps(77, 0, 0, 2, 1, 1, Some((2, 3)));
        let pps1 = make_pps(0, 0);
        let idr1 = make_idr_ipcm(0, 0, Some(0), false, 0, 1, 20);
        let au0 = concat_nals(&[&sps1, &pps1, &idr1]);
        let au1 = make_p_ipcm(1, Some(6), false, 1, 60);
        let au2 = make_nonref_b_ipcm(2, 2, 30);
        let au3 = make_p_ipcm(2, Some(4), false, 1, 40);
        let au4 = make_p_ipcm(3, Some(8), false, 1, 80);
        let au5 = make_p_ipcm(4, Some(10), false, 1, 100);

        // Use sps_id=1 / pps_id=1 so sps1 (sps_id=0, max_num_reorder_frames=2)
        // stays intact when ST runs `ReorderPicturesInDisplay` on `au5`.
        let sps2 = make_sps(77, 1, 0, 2, 2, 2, None);
        let pps2 = make_pps(1, 1);
        let idr2 = make_idr_ipcm(1, 1, Some(0), true, 0, 4, 200);
        let au6 = concat_nals(&[&sps2, &pps2, &idr2]);

        let aus: [&[u8]; 7] = [&au0, &au1, &au2, &au3, &au4, &au5, &au6];
        let (want, st1, stats1) = run_aus_with(&aus, 1, ERROR_CON_IDC::ERROR_CON_DISABLE, false);
        assert_eq!(st1, 0);
        assert_eq!(
            want.iter().map(|f| f.yuv.clone()).collect::<Vec<_>>(),
            vec![
                solid_yuv(20, 16, 16),
                solid_yuv(30, 16, 16),
                solid_yuv(40, 16, 16),
                solid_yuv(60, 16, 16),
                solid_yuv(200, 32, 32),
            ]
        );

        for threads in [2, 4] {
            let (got, st, stats) =
                run_aus_with(&aus, threads, ERROR_CON_IDC::ERROR_CON_DISABLE, false);
            assert_eq!(st, 0, "threads={threads}: unexpected error state {st:#x}");
            assert_eq!(got, want, "threads={threads}: dropped/reordered frames");
            assert_stats_parity(
                &format!("no_output_of_prior_pics threads={threads}"),
                &stats,
                &stats1,
            );
        }
    }

    #[test]
    fn mt_oversized_sps_triggers_oom_instead_of_error_free() {
        let sps_oom = make_sps(66, 0, 2, 1, 36864, 36864, None);
        let pps0 = make_pps(0, 0);
        let idr0_bad = make_idr_ipcm(0, 0, None, false, 0, 1, 100);
        let bad_au = concat_nals(&[&sps_oom, &pps0, &idr0_bad]);

        let sps_ok = make_sps(66, 0, 2, 1, 1, 1, None);
        let idr0_ok = make_idr_ipcm(0, 0, None, false, 0, 1, 77);
        let good_au = concat_nals(&[&sps_ok, &pps0, &idr0_ok]);

        let sps_oom_mid = make_sps(66, 1, 2, 1, 36864, 36864, None);
        let pps1 = make_pps(1, 1);
        let idr1_bad = make_idr_ipcm(1, 1, None, false, 0, 1, 100);
        let bad_au_mid = concat_nals(&[&sps_oom_mid, &pps1, &idr1_bad]);

        for threads in [1, 4] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_DISABLE);
            let (_, st_union) = decode_all_frames(&mut dec, &[&bad_au], false);
            assert_ne!(
                st_union & DECODING_STATE::dsOutOfMemory.0,
                0,
                "threads={threads}: cold-start oversized SPS must surface dsOutOfMemory"
            );

            // Clean stream decodes without stale OOM and allocates `pPicBuff`.
            let (frames, st_good) = decode_all_frames(&mut dec, &[&good_au], false);
            assert_eq!(st_good, 0);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].yuv, solid_yuv(77, 16, 16));

            // Mid-stream resolution-change OOM after memory was already allocated.
            let (_, st_mid_union) = decode_all_frames(&mut dec, &[&good_au, &bad_au_mid], false);
            assert_ne!(
                st_mid_union & DECODING_STATE::dsOutOfMemory.0,
                0,
                "threads={threads}: mid-stream oversized SPS must surface dsOutOfMemory"
            );

            // Clean recovery after mid-stream OOM reset.
            let (frames, st_rec) = decode_all_frames(&mut dec, &[&good_au], false);
            assert_eq!(st_rec, 0);
            assert_eq!(frames.len(), 1);
            assert_eq!(frames[0].yuv, solid_yuv(77, 16, 16));
            dec.uninitialize();
        }
    }

    #[test]
    fn mt_ec_disable_corrupted_slice_does_not_set_concealed_flag() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);
        let idr = make_idr_ipcm(0, 0, None, false, 0, 1, 40);
        let au0 = concat_nals(&[&sps, &pps, &idr]);

        // Valid P slice header (frame_num=1) with out-of-range mb_skip_run so
        // `WelsDecodeSlice` fails mid-slice without reconstructing any MBs.
        let mut bad_p = TestBitWriter::new();
        bad_p.write_ue(0);
        bad_p.write_ue(0); // P
        bad_p.write_ue(0);
        bad_p.write_bits(4, 1);
        bad_p.write_bits(3, 0);
        bad_p.write_ue(0);
        bad_p.write_ue(999);
        let au_bad_p = bad_p.into_annexb(0x41);

        let (want, st1, _) = run_aus_with(
            &[&au0, &au_bad_p],
            1,
            ERROR_CON_IDC::ERROR_CON_DISABLE,
            false,
        );
        assert_eq!(want.len(), 1);
        assert_eq!(want[0].yuv, solid_yuv(40, 16, 16));
        assert_eq!(st1 & DECODING_STATE::dsDataErrorConcealed.0, 0);

        for threads in [2, 4] {
            let (got, st, _) = run_aus_with(
                &[&au0, &au_bad_p],
                threads,
                ERROR_CON_IDC::ERROR_CON_DISABLE,
                false,
            );
            assert_eq!(
                got, want,
                "threads={threads}: damaged slice must be suppressed"
            );
            assert_eq!(
                st & DECODING_STATE::dsDataErrorConcealed.0,
                0,
                "threads={threads}: ERROR_CON_DISABLE must not set dsDataErrorConcealed"
            );
            assert_ne!(
                st & DECODING_STATE::dsBitstreamError.0,
                0,
                "threads={threads}: expected dsBitstreamError, got {st:#x}"
            );
        }
    }

    #[test]
    fn mt_frame_num_gap_evicting_full_dpb_does_not_oom() {
        // 6-bit frame_num (log2_max_frame_num_minus4 = 2), num_ref_frames = 15,
        // and gaps_in_frame_num_value_allowed_flag = 1.
        let mut sps_w = TestBitWriter::new();
        sps_w.write_bits(8, 66); // Baseline
        sps_w.write_bits(8, 0xC0);
        sps_w.write_bits(8, 31); // Level 3.1
        sps_w.write_ue(0); // seq_parameter_set_id
        sps_w.write_ue(2); // log2_max_frame_num_minus4 -> 6 bits
        sps_w.write_ue(2); // pic_order_cnt_type = 2
        sps_w.write_ue(15); // max_num_ref_frames = 15
        sps_w.write_bit(1); // gaps_in_frame_num_value_allowed_flag = 1
        sps_w.write_ue(0); // pic_width_in_mbs_minus1 (1 MB)
        sps_w.write_ue(0); // pic_height_in_map_units_minus1 (1 MB)
        sps_w.write_bits(4, 0b1100); // frame_mbs_only=1, direct_8x8=1, crop=0, vui=0
        let sps = sps_w.into_annexb(0x67);
        let pps = make_pps(0, 0);

        let make_idr_6bit = |y_val: u8| {
            let mut w = TestBitWriter::new();
            w.write_ue(0); // first_mb_in_slice
            w.write_ue(7); // I_SLICE
            w.write_ue(0); // pps_id
            w.write_bits(6, 0); // frame_num (6 bits)
            w.write_ue(0); // idr_pic_id
            w.write_bits(2, 0); // no_output_of_prior_pics=0, long_term_reference=0
            w.write_ue(0); // slice_qp_delta
            push_ipcm_mb(&mut w, 25, y_val);
            w.into_annexb(0x65)
        };
        let make_p_6bit = |fn_val: u32, y_val: u8| {
            let mut w = TestBitWriter::new();
            w.write_ue(0); // first_mb_in_slice
            w.write_ue(0); // P_SLICE
            w.write_ue(0); // pps_id
            w.write_bits(6, fn_val); // frame_num (6 bits)
            w.write_bits(2, 0); // override=0, rplr_l0=0
            w.write_bit(0); // adaptive_ref_pic_marking_mode_flag = 0
            w.write_ue(0); // slice_qp_delta
            w.write_ue(0); // mb_skip_run = 0
            push_ipcm_mb(&mut w, 30, y_val);
            w.into_annexb(0x61)
        };

        let au0 = concat_nals(&[&sps, &pps, &make_idr_6bit(20)]);
        let mut owned_aus: Vec<Vec<u8>> = vec![au0];
        for fn_val in 1..=14u32 {
            owned_aus.push(make_p_6bit(fn_val, (20 + fn_val * 5) as u8));
        }
        // Gap of 15 (14 -> 30): evicts all 15 DPB refs and fills 15 synthetic gap frames.
        owned_aus.push(make_p_6bit(30, 160));
        owned_aus.push(make_p_6bit(31, 170));
        // Repeated SPS immediately before a non-IDR gap (31 -> 47).
        owned_aus.push(concat_nals(&[&sps, &make_p_6bit(47, 180)]));
        owned_aus.push(make_p_6bit(48, 190));

        let aus: Vec<&[u8]> = owned_aus.iter().map(Vec::as_slice).collect();
        for no_delay in [false, true] {
            let (want, st1, stats1) =
                run_aus_with(&aus, 1, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
            assert_eq!(st1, 0, "no_delay={no_delay}: ST state={st1:#x}");
            assert_eq!(want.len(), 19);

            for threads in [2, 3, 8] {
                let (got, st, stats) =
                    run_aus_with(&aus, threads, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
                assert_eq!(
                    st, 0,
                    "no_delay={no_delay}, threads={threads}: unexpected state {st:#x}"
                );
                assert_eq!(
                    got, want,
                    "no_delay={no_delay}, threads={threads}: frame parity mismatch"
                );
                assert_stats_parity(
                    &format!("frame_num gap no_delay={no_delay} threads={threads}"),
                    &stats,
                    &stats1,
                );
            }
        }
    }

    #[test]
    fn mt_deferred_fatal_reset_still_decodes_next_input_au() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);
        let idr = make_idr_ipcm(0, 0, None, false, 0, 1, 88);
        let au0 = concat_nals(&[&sps, &pps, &idr]);

        let mut want_dec = make_mt_decoder(1, ERROR_CON_IDC::ERROR_CON_DISABLE);
        let mut want = Vec::new();
        let mut info1 = SBufferInfo::default();
        info1.uiInBsTimeStamp = 4242;
        assert_eq!(
            want_dec.decode_no_delay(Some(&au0), &mut info1),
            DECODING_STATE::dsErrorFree
        );
        collect_decoded_frame(&want_dec, &info1, &mut want);
        want_dec.uninitialize();
        assert_eq!(want.len(), 1);
        assert_eq!(want[0].timestamp, 4242);

        let mut dec = Decoder::new();
        assert_eq!(dec.set_num_of_threads_for_test(2), CM_RESULT_SUCCESS);
        let mut param = SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_SVC;
        assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);
        let Some(DecoderSession::Multi(mutex)) = dec.session.as_mut() else {
            panic!("expected Multi session with set_num_of_threads_for_test(2)");
        };
        mutex
            .get_mut()
            .unwrap()
            .mt
            .set_deferred_fatal_reset_for_test(DECODING_STATE::dsOutOfMemory.0);
        assert_eq!(
            dec.frames_remaining(),
            0,
            "deferred fatal reset must report 0 remaining frames"
        );

        let mut got = Vec::new();
        let mut info = SBufferInfo::default();
        info.uiInBsTimeStamp = 4242;
        let st = dec.decode_no_delay(Some(&au0), &mut info);
        assert_eq!(st, DECODING_STATE::dsOutOfMemory);
        collect_decoded_frame(&dec, &info, &mut got);

        dec.set_end_of_stream(true);
        let mut eos_info = SBufferInfo::default();
        assert_eq!(
            dec.decode_no_delay(None, &mut eos_info),
            DECODING_STATE::dsErrorFree
        );
        collect_decoded_frame(&dec, &eos_info, &mut got);
        for _ in 0..dec.frames_remaining() {
            let mut finfo = SBufferInfo::default();
            assert_eq!(dec.flush(&mut finfo), DECODING_STATE::dsErrorFree);
            collect_decoded_frame(&dec, &finfo, &mut got);
        }
        dec.uninitialize();
        assert_eq!(got, want);
    }

    #[test]
    fn mt_failed_idr_then_all_intra_p_drops_p_with_no_param_sets_ec_disabled() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);

        // IDR with valid slice header (passes dispatch) and invalid mb_type=999 (fails worker).
        let mut bad_idr = TestBitWriter::new();
        bad_idr.write_ue(0);
        bad_idr.write_ue(7); // I_SLICE
        bad_idr.write_ue(0); // pps_id
        bad_idr.write_bits(4, 0); // frame_num
        bad_idr.write_ue(0); // idr_pic_id
        bad_idr.write_bits(2, 0); // no_output=0, ltr=0
        bad_idr.write_ue(0); // slice_qp_delta
        bad_idr.write_ue(999); // invalid mb_type
        let au0 = concat_nals(&[&sps, &pps, &bad_idr.into_annexb(0x65)]);

        let au1 = make_p_ipcm(1, None, false, 1, 120);
        let au2 = make_idr_ipcm(0, 1, None, false, 0, 1, 180);
        let au3 = make_p_ipcm(1, None, false, 1, 210);

        for no_delay in [false, true] {
            let (want_lost, st1_lost, stats1_lost) =
                run_aus_with(&[&au0, &au1], 1, ERROR_CON_IDC::ERROR_CON_DISABLE, no_delay);
            assert!(want_lost.is_empty());
            assert_ne!(st1_lost & DECODING_STATE::dsNoParamSets.0, 0);

            let (want_rec, st1_rec, stats1_rec) = run_aus_with(
                &[&au0, &au1, &au2, &au3],
                1,
                ERROR_CON_IDC::ERROR_CON_DISABLE,
                no_delay,
            );
            assert_eq!(want_rec.len(), 2);
            assert_ne!(st1_rec & DECODING_STATE::dsNoParamSets.0, 0);

            for threads in [2, 4] {
                let (got_lost, st_lost, stats_lost) = run_aus_with(
                    &[&au0, &au1],
                    threads,
                    ERROR_CON_IDC::ERROR_CON_DISABLE,
                    no_delay,
                );
                assert!(
                    got_lost.is_empty(),
                    "threads={threads}, no_delay={no_delay}: P after failed IDR must be dropped"
                );
                assert_ne!(
                    st_lost & DECODING_STATE::dsNoParamSets.0,
                    0,
                    "threads={threads}, no_delay={no_delay}: expected dsNoParamSets, got {st_lost:#x}"
                );
                assert_stats_parity(
                    &format!("failed IDR lost P (no_delay={no_delay}, threads={threads})"),
                    &stats_lost,
                    &stats1_lost,
                );

                let (got_rec, st_rec, stats_rec) = run_aus_with(
                    &[&au0, &au1, &au2, &au3],
                    threads,
                    ERROR_CON_IDC::ERROR_CON_DISABLE,
                    no_delay,
                );
                assert_eq!(
                    got_rec, want_rec,
                    "threads={threads}, no_delay={no_delay}: recovery parity mismatch"
                );
                assert_ne!(
                    st_rec & DECODING_STATE::dsNoParamSets.0,
                    0,
                    "threads={threads}, no_delay={no_delay}: expected dsNoParamSets"
                );
                assert_stats_parity(
                    &format!("failed IDR recovery (no_delay={no_delay}, threads={threads})"),
                    &stats_rec,
                    &stats1_rec,
                );
            }
        }
    }

    /// Regression for M6: an AVC (`profile_idc = 66`) stream using `NAL_UNIT_PREFIX`
    /// (`dep_id = 1`) whose active slice is narrower than the allocated picture
    /// buffer must not panic on `index_tail_mut` during progressive row publishing.
    #[test]
    fn mt_narrower_slice_than_picture_buffer_does_not_panic() {
        let make_l30_sps = |sps_id: u32, mb_w: u32, mb_h: u32| -> Vec<u8> {
            let mut w = TestBitWriter::new();
            w.write_bits(8, 66); // Baseline
            w.write_bits(8, 0xC0);
            w.write_bits(8, 30); // Level 3.0 (MaxFS = 1620 MBs)
            w.write_ue(sps_id);
            w.write_ue(0); // log2_max_frame_num_minus4 (=4)
            w.write_ue(2); // poc_type = 2
            w.write_ue(1); // num_ref = 1
            w.write_bit(0); // gaps_allowed = 0
            w.write_ue(mb_w - 1);
            w.write_ue(mb_h - 1);
            w.write_bits(4, 0b1100);
            w.into_annexb(0x67)
        };
        let sps0 = make_l30_sps(0, 20, 10);
        let pps0 = make_pps(0, 0);
        let sps1 = make_l30_sps(1, 10, 10);
        let pps1 = make_pps(1, 1);

        let make_prefix = |dep_id: u8, idr_flag: bool| -> Vec<u8> {
            let b0 = 0x80 | if idr_flag { 0x40 } else { 0x00 };
            let b1 = 0x80 | ((dep_id & 0x07) << 4);
            let b2 = 0x07;
            // nal_ref_idc = 3, nal_unit_type = 14 (NAL_UNIT_PREFIX) -> 0x6E;
            // prefix_nal_unit_svc: store_ref_base_pic=0, additional_ext=0, rbsp_stop=1 -> 0x20.
            vec![0, 0, 0, 1, 0x6E, b0, b1, b2, 0x20]
        };

        let idr_wide = make_idr_ipcm(0, 0, None, false, 0, 20 * 10, 60);
        let prefix_idr = make_prefix(1, true);
        let idr_narrow = make_idr_ipcm(1, 0, None, false, 0, 10 * 10, 110);
        let au0 = concat_nals(&[
            &sps0,
            &pps0,
            &sps1,
            &pps1,
            &idr_wide,
            &prefix_idr,
            &idr_narrow,
        ]);

        let prefix_non_idr = make_prefix(1, false);
        let mut i_narrow = TestBitWriter::new();
        i_narrow.write_ue(0); // first_mb
        i_narrow.write_ue(2); // I_SLICE (non-IDR reference)
        i_narrow.write_ue(1); // pps_id = 1 -> sps1 (10x10)
        i_narrow.write_bits(4, 1); // frame_num = 1
        i_narrow.write_bit(0); // adaptive_ref_pic_marking_mode_flag = 0
        i_narrow.write_ue(0); // slice_qp_delta
        for _ in 0..(10 * 10) {
            push_ipcm_mb(&mut i_narrow, 25, 150);
        }
        let au1 = concat_nals(&[&prefix_non_idr, &i_narrow.into_annexb(0x61)]);

        for threads in [1, 2] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
            let mut frames = Vec::new();
            let mut info0 = SBufferInfo::default();
            let st0 = dec.decode_no_delay(Some(&au0), &mut info0);
            collect_decoded_frame(&dec, &info0, &mut frames);
            // Confirm the pool really stayed at the wider 20x10 geometry (`320x160`)
            // while `au1` will decode a narrower 10x10 (`160x160`) reference slice.
            let pool_dims = dec.with_ctx(|c| (c.iImgWidthInPixel, c.iImgHeightInPixel));
            assert_eq!(
                pool_dims,
                Some((320, 160)),
                "threads={threads}: pool must be 20x10 MBs before au1"
            );
            let mut info1 = SBufferInfo::default();
            let st1 = dec.decode_no_delay(Some(&au1), &mut info1);
            collect_decoded_frame(&dec, &info1, &mut frames);
            if threads >= 2 {
                let in_flight = match dec.session.as_ref() {
                    Some(DecoderSession::Multi(m)) => m.lock().unwrap().mt.in_flight_len(),
                    _ => 0,
                };
                assert_eq!(
                    in_flight, 1,
                    "au1 must dispatch to an MT worker against the wider 20x10 pool"
                );
            }
            dec.set_end_of_stream(true);
            let mut eos_info = SBufferInfo::default();
            let st_eos = dec.decode_no_delay(None, &mut eos_info);
            collect_decoded_frame(&dec, &eos_info, &mut frames);
            for _ in 0..dec.frames_remaining() {
                let mut finfo = SBufferInfo::default();
                let _ = dec.flush(&mut finfo);
                collect_decoded_frame(&dec, &finfo, &mut frames);
            }
            dec.uninitialize();
            assert_eq!(
                st0.0 | st1.0 | st_eos.0,
                0,
                "threads={threads}: mismatched slice/pic width must decode cleanly without worker panic (st0={:#x}, st1={:#x}, eos={:#x})",
                st0.0,
                st1.0,
                st_eos.0
            );
            assert_eq!(frames.len(), 2, "threads={threads}: expected 2 frames");
            assert_eq!((frames[1].width, frames[1].height), (160, 160));
        }
    }

    /// Regression for M2: feeding a multi-slice picture after a `frame_num` gap
    /// one slice per `decode_no_delay` call in MT mode must keep `inline_partial`
    /// open and emit 1 complete frame matching ST (no duplicate picture or
    /// `ERR_INFO_DUPLICATE_FRAME_NUM`).
    #[test]
    fn mt_nodelay_continuation_slice_after_inline_gap_fill_completes_single_frame() {
        // SPS with gaps_in_frame_num_value_allowed_flag = 1, 2x1 MBs (32x16).
        let mut sps_w = TestBitWriter::new();
        sps_w.write_bits(8, 66);
        sps_w.write_bits(8, 0xC0);
        sps_w.write_bits(8, 10);
        sps_w.write_ue(0); // sps_id
        sps_w.write_ue(0); // log2_max_frame_num_minus4 (=4)
        sps_w.write_ue(2); // poc_type = 2
        sps_w.write_ue(2); // num_ref = 2
        sps_w.write_bit(1); // gaps_in_frame_num_value_allowed_flag = 1
        sps_w.write_ue(1); // mb_w - 1 (=1 -> 2 MBs)
        sps_w.write_ue(0); // mb_h - 1 (=0 -> 1 MB)
        sps_w.write_bits(4, 0b1100);
        let sps = sps_w.into_annexb(0x67);
        let pps = make_pps(0, 0);

        let idr0 = concat_nals(&[&sps, &pps, &make_idr_ipcm(0, 0, None, false, 0, 2, 50)]);
        let make_p_slice = |first_mb: u32, fn_val: u32, y_val: u8| -> Vec<u8> {
            let mut w = TestBitWriter::new();
            w.write_ue(first_mb);
            w.write_ue(0); // P_SLICE
            w.write_ue(0); // pps_id
            w.write_bits(4, fn_val);
            w.write_bits(3, 0); // override, rplr, adaptive_marking
            w.write_ue(0); // slice_qp_delta
            w.write_ue(0); // mb_skip_run = 0
            push_ipcm_mb(&mut w, 30, y_val);
            w.into_annexb(0x61)
        };
        // Gap from frame_num 0 -> 3, split across 2 slices fed in separate calls.
        let gap_slice0 = make_p_slice(0, 3, 120);
        let gap_slice1 = make_p_slice(1, 3, 180);
        let follow_p = concat_nals(&[&make_p_slice(0, 4, 200), &make_p_slice(1, 4, 210)]);

        let inputs: [&[u8]; 4] = [&idr0, &gap_slice0, &gap_slice1, &follow_p];
        let (want, st1, _) = run_aus_with(&inputs, 1, ERROR_CON_IDC::ERROR_CON_SLICE_COPY, true);
        assert_eq!(st1, 0);
        assert_eq!(
            want.len(),
            3,
            "expected IDR + 1 merged gap frame + follow P"
        );

        for threads in [2, 4] {
            let (got, st, _) =
                run_aus_with(&inputs, threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY, true);
            assert_eq!(
                st, 0,
                "threads={threads}: split inline gap-fill AU must not fail (got {st:#x})"
            );
            assert_eq!(
                got, want,
                "threads={threads}: split inline gap-fill AU must match ST bit-for-bit"
            );
        }
    }

    /// Regression for M3: resuming decoding after EOS without calling
    /// `set_end_of_stream(false)` must clear `self.end_of_stream` on the first
    /// non-empty input so `frames_remaining()` does not stall workers mid-stream.
    #[test]
    fn mt_eos_flag_clears_on_next_non_empty_input() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);
        let au0 = concat_nals(&[&sps, &pps, &make_idr_ipcm(0, 0, None, false, 0, 1, 40)]);
        let au1 = make_p_ipcm(1, None, false, 1, 80);

        let mut dec = make_mt_decoder(2, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        let mut info = SBufferInfo::default();
        assert_eq!(
            dec.decode(Some(&au0), &mut info),
            DECODING_STATE::dsErrorFree
        );
        dec.set_end_of_stream(true);
        assert!(dec.end_of_stream());
        assert_eq!(dec.decode(None, &mut info), DECODING_STATE::dsErrorFree);
        for _ in 0..dec.frames_remaining() {
            let mut finfo = SBufferInfo::default();
            let _ = dec.flush(&mut finfo);
        }
        assert!(dec.end_of_stream());

        // Resume WITHOUT calling `set_end_of_stream(false)`: non-empty input
        // clears `end_of_stream` so `frames_remaining()` stays non-blocking.
        assert_eq!(
            dec.decode_no_delay(Some(&au0), &mut info),
            DECODING_STATE::dsErrorFree
        );
        assert!(
            !dec.end_of_stream(),
            "non-empty decode must clear stale end_of_stream flag"
        );
        // `au0` is still in flight (`threads = 2`, 1 frame queued): polling
        // `frames_remaining()` must NOT drain `in_flight` to 0.
        assert_eq!(dec.frames_remaining(), 1);
        let in_flight = match dec.session.as_ref() {
            Some(DecoderSession::Multi(m)) => m.lock().unwrap().mt.in_flight_len(),
            _ => panic!("expected Multi session"),
        };
        assert_eq!(
            in_flight, 1,
            "mid-stream frames_remaining() after EOS reuse must not drain in-flight workers"
        );

        assert_eq!(
            dec.decode_no_delay(Some(&au1), &mut info),
            DECODING_STATE::dsErrorFree
        );
        dec.uninitialize();
    }

    /// Regression for M5: deferred error codes must be preserved across fatal
    /// resets in `decode_mt_raw`, `flush_raw`, and `set_error_concealment`.
    #[test]
    fn mt_deferred_error_codes_preserved_across_resets() {
        let sps = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps = make_pps(0, 0);
        let au0 = concat_nals(&[&sps, &pps, &make_idr_ipcm(0, 0, None, false, 0, 1, 90)]);

        // 1) `decode_mt_raw` reset preserves prior `deferred_error_code`.
        let mut dec = make_mt_decoder(2, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        if let Some(DecoderSession::Multi(m)) = dec.session.as_mut() {
            let mt = &mut m.get_mut().unwrap().mt;
            mt.push_deferred_error_code(DECODING_STATE::dsDataErrorConcealed.0);
            mt.set_deferred_fatal_reset_for_test(DECODING_STATE::dsOutOfMemory.0);
        }
        let mut info = SBufferInfo::default();
        let st = dec.decode_no_delay(Some(&au0), &mut info);
        assert_eq!(
            st.0,
            DECODING_STATE::dsOutOfMemory.0 | DECODING_STATE::dsDataErrorConcealed.0
        );
        dec.uninitialize();

        // 2) `flush_raw` reset preserves prior `deferred_error_code`.
        let mut dec = make_mt_decoder(2, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        if let Some(DecoderSession::Multi(m)) = dec.session.as_mut() {
            let mt = &mut m.get_mut().unwrap().mt;
            mt.push_deferred_error_code(DECODING_STATE::dsBitstreamError.0);
            mt.set_deferred_fatal_reset_for_test(DECODING_STATE::dsRefListNullPtrs.0);
        }
        let mut finfo = SBufferInfo::default();
        let st = dec.flush(&mut finfo);
        assert_eq!(
            st.0,
            DECODING_STATE::dsRefListNullPtrs.0 | DECODING_STATE::dsBitstreamError.0
        );
        dec.uninitialize();

        // 3) `set_error_concealment` on `dsRefListNullPtrs` + prior deferred err
        //    carries both into the re-initialized pipeline instead of swallowing them.
        let mut dec = make_mt_decoder(2, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        if let Some(DecoderSession::Multi(m)) = dec.session.as_mut() {
            let mt = &mut m.get_mut().unwrap().mt;
            mt.push_deferred_error_code(DECODING_STATE::dsDataErrorConcealed.0);
            mt.set_deferred_fatal_reset_for_test(DECODING_STATE::dsRefListNullPtrs.0);
        }
        assert_eq!(
            dec.set_error_concealment(ERROR_CON_IDC::ERROR_CON_FRAME_COPY as i32),
            CM_RESULT_SUCCESS
        );
        let mut next_info = SBufferInfo::default();
        let next_st = dec.decode_no_delay(Some(&au0), &mut next_info);
        assert_ne!(
            next_st.0 & DECODING_STATE::dsRefListNullPtrs.0,
            0,
            "set_error_concealment must carry dsRefListNullPtrs across re-init (got {:#x})",
            next_st.0
        );
        assert_ne!(
            next_st.0 & DECODING_STATE::dsDataErrorConcealed.0,
            0,
            "set_error_concealment must carry prior deferred error across re-init (got {:#x})",
            next_st.0
        );
        dec.uninitialize();
    }

    /// Regression for Low Pipeline #5: split-AU rollback must not erase
    /// `uiIDRLostNum` increments performed by retirements in between.
    #[test]
    fn mt_split_au_rollback_preserves_ui_idr_lost_num() {
        let sps = make_sps(66, 0, 2, 1, 2, 1, None);
        let pps = make_pps(0, 0);

        let mut bad_idr = TestBitWriter::new();
        bad_idr.write_ue(0);
        bad_idr.write_ue(7);
        bad_idr.write_ue(0);
        bad_idr.write_bits(4, 0);
        bad_idr.write_ue(0);
        bad_idr.write_bits(2, 0);
        bad_idr.write_ue(0);
        bad_idr.write_ue(999); // invalid mb_type -> IDR fails
        let au_bad_idr = concat_nals(&[&sps, &pps, &bad_idr.into_annexb(0x65)]);
        let au_p = make_p_ipcm(1, None, false, 2, 100);
        let idr_s0 = make_idr_ipcm(0, 1, None, false, 0, 1, 140);
        let idr_s1 = make_idr_ipcm(0, 1, None, false, 1, 1, 180);

        let inputs: [&[u8]; 4] = [&au_bad_idr, &au_p, &idr_s0, &idr_s1];
        let (_, _, stats_st) = run_aus_with(&inputs, 1, ERROR_CON_IDC::ERROR_CON_DISABLE, true);
        let (_, _, stats_mt) = run_aus_with(&inputs, 2, ERROR_CON_IDC::ERROR_CON_DISABLE, true);
        assert_eq!(stats_st.uiIDRLostNum, 1);
        assert_eq!(
            stats_mt.uiIDRLostNum, stats_st.uiIDRLostNum,
            "split-AU rollback must not erase uiIDRLostNum incremented during retirement"
        );
    }

    /// Regression for Low Pipeline #7: multiple malformed NALs in a single
    /// `decode()` call must trigger error/stats side effects once (matching ST),
    /// not once per failed NAL.
    #[test]
    fn mt_multiple_malformed_nals_in_one_call_counted_once() {
        // Three malformed SPS/non-VCL NALs concatenated in one call.
        let malformed_call: Vec<u8> = [
            &[0u8, 0, 0, 1, 0x67, 0xFF][..],
            &[0u8, 0, 0, 1, 0x67, 0xFE][..],
            &[0u8, 0, 0, 1, 0x68, 0xFF][..],
        ]
        .concat();

        let mut st_dec = make_mt_decoder(1, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        let mut mt_dec = make_mt_decoder(2, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        let mut st_info = SBufferInfo::default();
        let mut mt_info = SBufferInfo::default();
        let st_ret = st_dec.decode(Some(&malformed_call), &mut st_info);
        let mt_ret = mt_dec.decode(Some(&malformed_call), &mut mt_info);
        assert_eq!(mt_ret, st_ret);

        let st_ignored = st_dec.with_ctx(|c| c.iIgnoredErrorInfoPacketCount).unwrap();
        let mt_ignored = mt_dec.with_ctx(|c| c.iIgnoredErrorInfoPacketCount).unwrap();
        assert_eq!(
            mt_ignored, st_ignored,
            "multi-malformed-NAL call must apply error side effects once like ST"
        );
        st_dec.uninitialize();
        mt_dec.uninitialize();
    }

    #[test]
    fn st_resolution_change_early_exit_keeps_prior_output_pinned() {
        let aud: &[u8] = &[0, 0, 0, 1, 0x09, 0x10];

        let sps1 = make_sps(66, 0, 2, 1, 1, 1, None);
        let pps1 = make_pps(0, 0);
        let idr1 = make_idr_ipcm(0, 0, None, false, 0, 1, 77);

        let sps2 = make_sps(66, 1, 2, 1, 2, 1, None);
        let pps2 = make_pps(1, 1);
        let mut bad_idr2 = TestBitWriter::new();
        bad_idr2.write_ue(0); // first_mb_in_slice
        bad_idr2.write_ue(7); // I_SLICE
        bad_idr2.write_ue(1); // pps_id = 1
        bad_idr2.write_bits(4, 0); // frame_num = 0
        bad_idr2.write_ue(1); // idr_pic_id = 1
        bad_idr2.write_bits(2, 0); // no_output_of_prior_pics=0, long_term_reference=0
        bad_idr2.write_ue(0); // slice_qp_delta
        bad_idr2.write_ue(999); // invalid mb_type -> early exit after SyncPictureResolutionExt
        let bad_idr2_nal = bad_idr2.into_annexb(0x65);

        let combined = concat_nals(&[
            &sps1,
            &pps1,
            &idr1,
            aud,
            &sps2,
            &pps2,
            &bad_idr2_nal,
            aud,
        ]);

        let mut dec = make_mt_decoder(1, ERROR_CON_IDC::ERROR_CON_DISABLE);
        let mut pp_dst = [ptr::null(); 3];
        let mut info = SBufferInfo::default();
        let _ = dec.decode_raw(Some(&combined), &mut pp_dst, &mut info);

        assert_eq!(
            dec.with_ctx(|c| (c.iImgWidthInPixel, c.iImgHeightInPixel)),
            Some((32, 16)),
            "AU2 must have triggered SyncPictureResolutionExt reallocation"
        );
        assert_eq!(info.iBufferStatus, 1);
        let pinned = dec
            .last_output
            .as_ref()
            .expect("AU1 output must stay pinned in last_output");
        assert_eq!(pinned.dst, pp_dst.map(|p| p as usize));
        assert!(!pp_dst[0].is_null() && !pp_dst[1].is_null() && !pp_dst[2].is_null());
        let sys = info.UsrData.sys();
        assert_eq!((sys.iWidth, sys.iHeight), (16, 16));

        let rows: Vec<&[u8]> = info.y_rows(&dec).collect();
        assert_eq!(rows.len(), 16);
        for row in rows {
            assert_eq!(row, &[77u8; 16]);
        }

        dec.uninitialize();

        // Main profile with display reordering: AU2 (POC 8) followed in the same
        // ST call by a resolution-changing IDR (POC 0) that exits early must enter
        // `reorder_queue` with AU2's POC (8), not the failed IDR's POC (0), so
        // queued P(4) still emits before P(8).
        let sps_m1 = make_sps(77, 0, 0, 2, 1, 1, Some((1, 3)));
        let sps_m2 = make_sps(77, 1, 0, 2, 2, 1, Some((1, 3)));
        let mut bad_idr_m = TestBitWriter::new();
        for v in [0, 7, 1] {
            bad_idr_m.write_ue(v);
        }
        bad_idr_m.write_bits(4, 0); // frame_num = 0
        bad_idr_m.write_ue(1); // idr_pic_id = 1
        bad_idr_m.write_bits(4, 0); // pic_order_cnt_lsb = 0
        bad_idr_m.write_bits(2, 0); // no_output_of_prior_pics=0, ltr=0
        bad_idr_m.write_ue(0); // slice_qp_delta
        bad_idr_m.write_ue(999); // invalid mb_type -> early exit after SyncPictureResolutionExt
        let bad_idr_m_nal = bad_idr_m.into_annexb(0x65);

        let m_au0 = concat_nals(&[
            &sps_m1,
            &pps1,
            &make_idr_ipcm(0, 0, Some(0), false, 0, 1, 10),
            aud,
        ]);
        let m_au1 = concat_nals(&[&make_p_ipcm(1, Some(4), false, 1, 40), aud]);
        let m_au2_and_bad_idr = concat_nals(&[
            &make_p_ipcm(2, Some(8), false, 1, 80),
            aud,
            &sps_m2,
            &pps2,
            &bad_idr_m_nal,
            aud,
        ]);

        let mut dec = make_mt_decoder(1, ERROR_CON_IDC::ERROR_CON_DISABLE);
        let mut out_y = Vec::new();
        for chunk in [&m_au0[..], &m_au1[..], &m_au2_and_bad_idr[..]] {
            let mut info = SBufferInfo::default();
            let _ = dec.decode(Some(chunk), &mut info);
            if info.iBufferStatus == 1 {
                out_y.push(info.yuv_planes(&dec).expect("valid yuv").0[0]);
            }
        }
        dec.set_end_of_stream(true);
        for _ in 0..dec.frames_remaining() {
            let mut info = SBufferInfo::default();
            let _ = dec.flush(&mut info);
            if info.iBufferStatus == 1 {
                out_y.push(info.yuv_planes(&dec).expect("valid yuv").0[0]);
            }
        }
        assert_eq!(out_y, vec![10, 40, 80]);
        dec.uninitialize();
    }

    #[test]
    fn failed_res_shrink_idr_resets_stale_frame_crop() {
        let mut sps0 = TestBitWriter::new();
        for (bits, v) in [(8, 66), (8, 0xC0), (8, 10)] {
            sps0.write_bits(bits, v);
        }
        for v in [0, 0, 2, 1] {
            sps0.write_ue(v);
        }
        sps0.write_bit(0);
        sps0.write_ue(0); // 16 px wide
        sps0.write_ue(3); // 64 px tall
        sps0.write_bits(3, 0b111); // frame_mbs_only=1, direct_8x8=1, crop=1
        for v in [0, 0, 24, 0] {
            sps0.write_ue(v); // crop_top = 24 -> 16 px tall output
        }
        sps0.write_bit(0); // vui = 0
        let au1 = concat_nals(&[
            &sps0.into_annexb(0x67),
            &make_pps(0, 0),
            &make_idr_ipcm(0, 0, None, false, 0, 4, 55),
        ]);

        let mut bad_idr1 = TestBitWriter::new();
        for v in [0, 7, 1] {
            bad_idr1.write_ue(v); // first_mb=0, I_SLICE, pps_id=1
        }
        bad_idr1.write_bits(4, 0);
        bad_idr1.write_ue(1); // idr_pic_id = 1
        bad_idr1.write_bits(2, 0);
        bad_idr1.write_ue(0);
        bad_idr1.write_ue(999); // invalid mb_type -> fail before frame construction
        let au2 = concat_nals(&[
            &make_sps(66, 1, 2, 1, 1, 1, None),
            &make_pps(1, 1),
            &bad_idr1.into_annexb(0x65),
        ]);

        let mut p2 = TestBitWriter::new();
        for v in [0, 0, 1] {
            p2.write_ue(v); // first_mb=0, P_SLICE, pps_id=1
        }
        p2.write_bits(4, 1); // frame_num = 1
        p2.write_bits(3, 0); // override=0, rplr=0, adaptive_marking=0
        p2.write_ue(0);
        p2.write_ue(0);
        push_ipcm_mb(&mut p2, 30, 123);
        let au3 = p2.into_annexb(0x61);

        let push_frame = |dec: &Decoder, info: &SBufferInfo, out: &mut Vec<(i32, i32, u8)>| {
            if info.iBufferStatus != 1 {
                return;
            }
            let sys = info.UsrData.sys();
            let (y, _, _) = info.yuv_planes(dec).expect("valid non-null yuv_planes");
            out.push((sys.iWidth, sys.iHeight, y[0]));
        };

        for threads in [1, 2] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
            let (mut frames, mut info) = (Vec::new(), SBufferInfo::default());
            for (au, next_ec) in [
                (&au1[..], Some(ERROR_CON_IDC::ERROR_CON_DISABLE as i32)),
                (&au2[..], Some(ERROR_CON_IDC::ERROR_CON_SLICE_COPY as i32)),
                (&au3[..], None),
            ] {
                let _ = dec.decode_no_delay(Some(au), &mut info);
                push_frame(&dec, &info, &mut frames);
                if let Some(ec) = next_ec {
                    assert_eq!(dec.set_error_concealment(ec), CM_RESULT_SUCCESS);
                }
            }
            dec.set_end_of_stream(true);
            let _ = dec.decode_no_delay(None, &mut info);
            push_frame(&dec, &info, &mut frames);
            for _ in 0..dec.frames_remaining() {
                let _ = dec.flush(&mut info);
                push_frame(&dec, &info, &mut frames);
            }
            dec.uninitialize();
            assert_eq!(frames, vec![(16, 16, 55), (16, 16, 123)], "threads={threads}");
        }
    }

    #[test]
    fn mt_ingest_nal_cap_triggers_oom_reset() {
        use crate::decoder::nalu::MAX_AU_NALS;

        let sps = make_sps(66, 0, 2, 1, 2, 1, None);
        let pps = make_pps(0, 0);
        let mut cont_w = TestBitWriter::new();
        for v in [1, 7, 0] {
            cont_w.write_ue(v); // first_mb=1, I_SLICE, pps_id=0
        }
        cont_w.write_bits(4, 0); // frame_num=0
        cont_w.write_ue(0); // idr_pic_id=0
        cont_w.write_bits(2, 0); // no_output_prior=0, ltr=0
        cont_w.write_ue(0); // slice_qp_delta=0
        cont_w.write_bit(1); // rbsp_stop_one_bit
        let cont = cont_w.into_annexb(0x65);

        let mut at_cap = concat_nals(&[&sps, &pps, &make_idr_ipcm(0, 0, None, false, 0, 1, 77)]);
        for _ in 1..MAX_AU_NALS {
            at_cap.extend_from_slice(&cont);
        }
        for threads in [1, 2] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
            let mut info = SBufferInfo::default();
            let st_ok = dec.decode(Some(&at_cap), &mut info);
            assert_eq!(
                st_ok.0 & DECODING_STATE::dsOutOfMemory.0,
                0,
                "threads={threads}: exactly {MAX_AU_NALS} NALs in one AU must not OOM"
            );
            let st_oom = dec.decode(Some(&cont), &mut info);
            assert_ne!(
                st_oom.0 & DECODING_STATE::dsOutOfMemory.0,
                0,
                "threads={threads}: expected dsOutOfMemory on >{MAX_AU_NALS} NALs in one AU"
            );
            dec.uninitialize();
        }
    }

    #[test]
    fn mt_ec_disable_truncated_non_idr_aborts_and_rejects_dependent() {
        let sps = make_sps(66, 0, 2, 1, 2, 1, None);
        let pps = make_pps(0, 0);
        let au0 = concat_nals(&[&sps, &pps, &make_idr_ipcm(0, 0, None, false, 0, 2, 55)]);

        let make_p = |frame_num: u32, n_mbs: usize, y: u8| {
            let mut p = TestBitWriter::new();
            for v in [0, 0, 0] {
                p.write_ue(v);
            }
            p.write_bits(4, frame_num);
            p.write_bits(3, 0);
            p.write_ue(0);
            for _ in 0..n_mbs {
                p.write_ue(0); // mb_skip_run
                push_ipcm_mb(&mut p, 30, y);
            }
            p.write_bit(1);
            p.byte_align_zero();
            p.into_annexb(0x61)
        };
        let au1 = make_p(1, 1, 88);
        let au2 = make_p(2, 2, 123);
        let au3 = make_p(3, 2, 150);

        for threads in [1, 2] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_DISABLE);
            let mut outputs = Vec::new();
            let mut states = Vec::new();
            for au in [&au0[..], &au1[..], &au2[..], &au3[..]] {
                let mut info = SBufferInfo::default();
                let st = dec.decode(Some(au), &mut info);
                states.push(st.0);
                if info.iBufferStatus == 1 {
                    let y = info.yuv_planes(&dec).expect("valid yuv").0;
                    outputs.push(y[0]);
                }
            }
            dec.set_end_of_stream(true);
            for _ in 0..2 {
                let mut info = SBufferInfo::default();
                let st = dec.decode(None, &mut info);
                states.push(st.0);
                if info.iBufferStatus == 1 {
                    let y = info.yuv_planes(&dec).expect("valid yuv").0;
                    outputs.push(y[0]);
                }
            }
            assert_eq!(outputs, vec![55], "threads={threads}: only clean IDR must output");
            let union = states.iter().fold(0, |a, &b| a | b);
            assert_ne!(union & DECODING_STATE::dsBitstreamError.0, 0, "threads={threads}");
            assert_ne!(union & DECODING_STATE::dsRefLost.0, 0, "threads={threads}");

            // A clean recovery IDR still decodes and outputs after prior failed frames.
            let recovery_idr = concat_nals(&[
                &sps,
                &pps,
                &make_idr_ipcm(0, 1, None, false, 0, 2, 66),
            ]);
            let mut info = SBufferInfo::default();
            let _ = dec.decode(Some(&recovery_idr), &mut info);
            if info.iBufferStatus == 1 {
                outputs.push(info.yuv_planes(&dec).expect("valid yuv").0[0]);
            }
            dec.set_end_of_stream(true);
            for _ in 0..2 {
                let mut info = SBufferInfo::default();
                let _ = dec.decode(None, &mut info);
                if info.iBufferStatus == 1 {
                    outputs.push(info.yuv_planes(&dec).expect("valid yuv").0[0]);
                }
            }
            assert_eq!(outputs, vec![55, 66], "threads={threads}");
            dec.uninitialize();
        }
    }

    #[test]
    fn same_id_sps_overwrite_preserves_prior_au_reorder_snapshot() {
        let aud: &[u8] = &[0, 0, 0, 1, 0x09, 0x10];
        let sps_main = make_sps(77, 0, 0, 2, 1, 1, Some((2, 4)));
        let sps_base = make_sps(66, 0, 0, 2, 1, 1, None);
        let pps = make_pps(0, 0);

        let au0 = concat_nals(&[
            &sps_main,
            &pps,
            &make_idr_ipcm(0, 0, Some(0), false, 0, 1, 10),
            aud,
        ]);
        let au1 = concat_nals(&[&make_p_ipcm(1, Some(4), false, 1, 40), aud]);
        // Appending same-ID Baseline `sps_base` triggers AU2 boundary & `WriteBackActiveParameters`
        // before reorder; AU2 must still use `sps_main` so POC 2 emits before POC 4.
        let au2_with_next_sps = concat_nals(&[&make_p_ipcm(2, Some(2), false, 1, 20), &sps_base]);

        for threads in [1, 2] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
            let mut out = Vec::new();
            let push_out = |dec: &Decoder, info: &SBufferInfo, out: &mut Vec<u8>| {
                if info.iBufferStatus == 1 {
                    out.push(info.yuv_planes(dec).expect("valid yuv").0[0]);
                }
            };
            for chunk in [&au0[..], &au1[..], &au2_with_next_sps[..]] {
                let mut info = SBufferInfo::default();
                let _ = dec.decode(Some(chunk), &mut info);
                push_out(&dec, &info, &mut out);
            }
            dec.set_end_of_stream(true);
            let mut info = SBufferInfo::default();
            let _ = dec.decode(None, &mut info);
            push_out(&dec, &info, &mut out);
            for _ in 0..dec.frames_remaining() {
                let mut info = SBufferInfo::default();
                let _ = dec.flush(&mut info);
                push_out(&dec, &info, &mut out);
            }
            dec.uninitialize();
            assert_eq!(out, vec![10, 20, 40], "threads={threads}");
        }
    }

    #[test]
    fn mt_retiring_older_idr_preserves_newer_frontend_param_sets_lost() {
        let aud: &[u8] = &[0, 0, 0, 1, 0x09, 0x10];
        let au0 = concat_nals(&[
            &make_sps(66, 0, 2, 1, 1, 1, None),
            &make_pps(0, 0),
            &make_idr_ipcm(0, 0, None, false, 0, 1, 55),
            aud,
        ]);
        let garbage = [1u8, 2, 3, 4];
        let au1 = concat_nals(&[&make_p_ipcm(1, None, false, 1, 99), aud]);

        for threads in [1, 2] {
            let mut dec = Decoder::new();
            assert_eq!(dec.set_num_of_threads_for_test(threads), CM_RESULT_SUCCESS);
            let mut param = SDecodingParam::default();
            param.uiTargetDqLayer = u8::MAX;
            param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
            param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_TYPE::VIDEO_BITSTREAM_AVC;
            assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

            let mut outputs = Vec::new();
            let mut state_union = 0i32;
            let push_out = |dec: &Decoder, info: &SBufferInfo, outputs: &mut Vec<u8>| {
                if info.iBufferStatus == 1 {
                    outputs.push(info.yuv_planes(dec).expect("valid yuv").0[0]);
                }
            };
            for chunk in [&au0[..], &garbage[..], &au1[..]] {
                let mut info = SBufferInfo::default();
                state_union |= dec.decode(Some(chunk), &mut info).0;
                push_out(&dec, &info, &mut outputs);
            }
            dec.set_end_of_stream(true);
            let mut info = SBufferInfo::default();
            state_union |= dec.decode(None, &mut info).0;
            push_out(&dec, &info, &mut outputs);
            for _ in 0..dec.frames_remaining() {
                state_union |= dec.flush(&mut info).0;
                push_out(&dec, &info, &mut outputs);
            }
            assert_eq!(outputs, vec![55], "threads={threads}");
            assert_ne!(
                state_union & DECODING_STATE::dsNoParamSets.0,
                0,
                "threads={threads}"
            );
            dec.uninitialize();
        }
    }

    #[test]
    fn mt_init_au_start_rollback_preserves_multislice_au_counters() {
        let sps = make_sps(66, 0, 2, 1, 2, 1, None);
        let pps = make_pps(0, 0);
        let au0 = concat_nals(&[
            &sps,
            &pps,
            &make_idr_ipcm(0, 0, None, false, 0, 1, 55),
            &make_idr_ipcm(0, 0, None, false, 1, 1, 55),
        ]);
        let make_p_slice = |first_mb: u32, y: u8| {
            let mut p = TestBitWriter::new();
            p.write_ue(first_mb);
            p.write_ue(0); // P_SLICE
            p.write_ue(0); // pps_id
            p.write_bits(4, 1); // frame_num = 1
            p.write_bits(3, 0); // override=0, rplr=0, adaptive_marking=0
            p.write_ue(0); // slice_qp_delta
            p.write_ue(0); // mb_skip_run
            push_ipcm_mb(&mut p, 30, y);
            p.into_annexb(0x61)
        };
        let au1 = concat_nals(&[&make_p_slice(0, 111), &make_p_slice(1, 222)]);

        let mut dec = make_mt_decoder(2, ERROR_CON_IDC::ERROR_CON_DISABLE);
        let mut frames = Vec::new();
        let mut push_frame = |dec: &Decoder, info: &SBufferInfo| {
            if info.iBufferStatus == 1 {
                let y = info.yuv_planes(dec).expect("valid yuv").0;
                frames.push((y[0], y[16]));
            }
        };

        let mut info = SBufferInfo::default();
        assert_eq!(dec.decode_no_delay(Some(&au0), &mut info), DECODING_STATE::dsErrorFree);
        push_frame(&dec, &info);
        // Simulate an older `bParamSetsLostFlag` while `au0` is still in flight:
        // Pass-1 `init_access_unit_start` fails, drains `au0` (clearing the flag),
        // and Pass-2 must retry with both slices of `au1` still intact.
        if let Some(DecoderSession::Multi(m)) = &dec.session {
            let mut g = m.lock().unwrap();
            assert_eq!(g.mt.in_flight_len(), 1);
            g.ctx.bParamSetsLostFlag = true;
        }
        assert_eq!(dec.decode_no_delay(Some(&au1), &mut info), DECODING_STATE::dsErrorFree);
        push_frame(&dec, &info);
        dec.set_end_of_stream(true);
        assert_eq!(dec.decode_no_delay(None, &mut info), DECODING_STATE::dsErrorFree);
        push_frame(&dec, &info);
        for _ in 0..dec.frames_remaining() {
            assert_eq!(dec.flush(&mut info), DECODING_STATE::dsErrorFree);
            push_frame(&dec, &info);
        }
        assert_eq!(frames, vec![(55, 55), (111, 222)]);
        dec.uninitialize();
    }
}
