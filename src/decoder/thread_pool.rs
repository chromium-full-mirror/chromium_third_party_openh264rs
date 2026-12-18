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
#![forbid(unsafe_code)]

//! Safe `#![forbid(unsafe_code)]` persistent worker pool and frame-pipelined
//! multithreaded decoding frontend (`MtPipeline`).
//!
//! Each worker thread (`openh264-dec-{k}`, `2 <= N <= MAX_DECODER_THREADS`)
//! owns a persistent [`WorkerState`] and communicates over a cache-line-aligned
//! 1-slot `Mutex<SlotInner>` + `Condvar`. The caller thread retains sole
//! ownership of the DPB, parameter-set tables, `ReorderQueue`, and pool
//! recycling, retiring frames strictly in FIFO decoding order.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::api::types::ERROR_CON_IDC::ERROR_CON_DISABLE;
use crate::common::cpu_core::GetCPUCount;
use crate::common::wels_trace::{SLogContext, WELS_LOG_QUIET};
use crate::decoder::bit_stream::{RESERVED_NAL_BYTES, RawDataBuffer};
use crate::decoder::decoder_context::{
    MAX_LAYER_NUM, SBufferedBufferInfo, SNalUnitHeader, SNalUnitHeaderExt, SWelsDecoderContext,
    SpsRef, active_sps, au_has_nals, cur_au, sps_of, sps_ref_of,
};
use crate::decoder::decoder_core::{
    AllocPicBuffOnNewSeqBegin, BASE_QUALITY_ID, CheckSliceNeedReconstruct, ConstructAccessUnit,
    DecodeFinishUpdate, DerivePictureOrderCountForNal, GetTargetDqId, HandleReferenceLost,
    IS_VCL_NAL, InitRefPicList, MAX_AU_RAW_BYTES, MAX_RECYCLED_SLICE_JOBS_CAP,
    MIN_ACCESS_UNIT_CAPACITY,
    NAL_UNIT_AU_DELIMITER, NAL_UNIT_CODED_SLICE_IDR, NAL_UNIT_PPS, NAL_UNIT_SEI, NAL_UNIT_SPS,
    NAL_UNIT_SUBSET_SPS, OutputStatisticsLog, SBufferInfo, WELS_LOG_DEBUG, WELS_LOG_WARNING,
    WelsDqLayerDecodeStart, WelsLog, apply_st_error_and_stats_side_effects, capture_ec_snapshot,
    capture_frame_dpb_snapshot, capture_frontend_checkpoint, check_ref_pics,
    create_implicit_weight_table, finish_decoded_frame_tail, finish_frame_construction_common,
    finish_inline_partial_pic, init_access_unit_start, prepare_b_slice_direct_tables,
    resolve_seq_pool_geometry, restore_frontend_checkpoint,
};
use crate::decoder::error_code::{
    ERR_INFO_OUT_OF_MEMORY, ERR_INFO_REF_COUNT_OVERFLOW, ERR_NONE, dsBitstreamError,
    dsDataErrorConcealed, dsErrorFree, dsNoParamSets, dsOutOfMemory, dsRefLost,
};
use crate::decoder::frame_job::{
    FrameJob, FrameRefTagMap, FrameResult, FrontendCheckpoint, SliceJob, SliceRefBindings,
    WorkerState,
};
use crate::decoder::nalu::{
    CheckAccessUnitBoundaryExt, EWelsNalUnitType, IS_PARAM_SETS_NALS, MAX_AU_NALS,
    MAX_NAL_UNIT_NUM_IN_AU, OVERWRITE_PPS, OVERWRITE_SPS, OVERWRITE_SUBSETSPS, ParseNalHeader,
    ParseNonVclNal, SAccessUnit, SNalUnit,
};
use crate::decoder::parameter_sets::SPosOffset;
use crate::decoder::pic_queue::{AcquireError, DpbEntry};
use crate::decoder::reorder_queue::FrameDpbSnapshot;
use crate::decoder::slice::SSliceHeader;
use crate::split_annexb_units;

/// Temporarily suppresses direct `sLogCtx` trace callbacks on `ctx` when
/// `allow_direct_trace == false` (e.g. `frames_remaining()` EOS drain),
/// preventing reentrant calls into `Decoder` methods while `MtSession` mutex
/// is locked, and restores the prior `SLogContext` on drop/unwind.
///
/// Note: non-statistics `WelsLog` messages emitted during that locked drain are
/// dropped rather than deferred (only `OutputStatisticsLog` is deferred to the
/// next mutable API call via `deferred_stats_log`).
struct QuietLogGuard<'a> {
    ctx: &'a mut SWelsDecoderContext,
    saved: Option<SLogContext>,
}

impl<'a> QuietLogGuard<'a> {
    fn new(ctx: &'a mut SWelsDecoderContext, allow_direct_trace: bool) -> Self {
        let saved = if allow_direct_trace {
            None
        } else {
            let prev = ctx.sLogCtx;
            ctx.sLogCtx.pfLog = None;
            ctx.sLogCtx.iTraceLevel = WELS_LOG_QUIET;
            Some(prev)
        };
        Self { ctx, saved }
    }
}

impl Drop for QuietLogGuard<'_> {
    fn drop(&mut self) {
        if let Some(saved) = self.saved {
            self.ctx.sLogCtx = saved;
        }
    }
}

/// Hard upper bound on frame-pipelined worker threads (`DECODER_OPTION_NUM_OF_THREADS`).
pub const MAX_DECODER_THREADS: i32 = 8;

/// Maximum NAL units merged into one split access unit via [`MtPipeline::try_merge_split_au`].
const MAX_SPLIT_AU_MERGE_NALS: usize = 256;

/// Upper bound on recycled `RawDataBuffer` size kept in `MtPipeline::au_freelist`.
const MAX_RECYCLED_RAW_BUFFER_BYTES: usize = 4 * 1024 * 1024;

/// Maximum NAL slots retained in an `SAccessUnit` recycled by `recycle_au_pair`.
const MAX_RECYCLED_AU_NALS: usize = MAX_NAL_UNIT_NUM_IN_AU * 4;

/// Clamps caller-requested thread count using [`GetCPUCount`] and [`MAX_DECODER_THREADS`].
///
/// * `n <= 0` → `0` (synchronous single-threaded inline execution).
/// * `n == 1` → `1` (synchronous single-threaded inline execution).
/// * `n >= 2` → `min(n, min(GetCPUCount(), MAX_DECODER_THREADS))` (on a 1-core host,
///   clamps to `1` and executes synchronously inline).
#[inline]
pub fn clamp_requested_threads(requested: i32) -> i32 {
    if requested <= 0 {
        0
    } else if requested == 1 {
        1
    } else {
        let cap = GetCPUCount().clamp(1, MAX_DECODER_THREADS);
        requested.min(cap)
    }
}

/// Outcome returned from one worker slot upon job completion.
pub enum WorkerOutcome {
    Done(FrameResult),
    Panicked,
}

enum PoolWork {
    Frame(FrameJob),
    #[cfg(test)]
    TestHook(Box<dyn FnOnce() + Send>),
}

enum SlotState {
    Idle,
    Pending(PoolWork),
    Running,
    Done(WorkerOutcome),
}

struct SlotInner {
    state: SlotState,
    shutdown: bool,
    dead: bool,
}

#[repr(align(128))]
struct WorkerSlot {
    lock: Mutex<SlotInner>,
    cvar: Condvar,
}

impl WorkerSlot {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            lock: Mutex::new(SlotInner {
                state: SlotState::Idle,
                shutdown: false,
                dead: false,
            }),
            cvar: Condvar::new(),
        })
    }
}

struct WorkerExitGuard {
    slot: Arc<WorkerSlot>,
}

impl Drop for WorkerExitGuard {
    fn drop(&mut self) {
        let mut g = self.slot.lock.lock().unwrap_or_else(|e| e.into_inner());
        g.dead = true;
        if matches!(g.state, SlotState::Running | SlotState::Pending(_)) {
            g.state = SlotState::Done(WorkerOutcome::Panicked);
        }
        self.slot.cvar.notify_all();
    }
}

fn worker_main(slot: Arc<WorkerSlot>) {
    let _exit_guard = WorkerExitGuard {
        slot: Arc::clone(&slot),
    };
    let mut ws = WorkerState::new_boxed();
    loop {
        let work = {
            let mut g = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                if g.shutdown {
                    return;
                }
                match std::mem::replace(&mut g.state, SlotState::Idle) {
                    SlotState::Pending(job) => {
                        g.state = SlotState::Running;
                        break job;
                    }
                    other => {
                        g.state = other;
                    }
                }
                g = slot.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
            }
        };

        let result = catch_unwind(AssertUnwindSafe(|| match work {
            PoolWork::Frame(job) => ws.execute_frame_job(job),
            #[cfg(test)]
            PoolWork::TestHook(f) => {
                f();
                FrameResult::default()
            }
        }));
        let outcome = match result {
            Ok(res) => WorkerOutcome::Done(res),
            Err(_) => {
                ws = WorkerState::new_boxed();
                WorkerOutcome::Panicked
            }
        };

        {
            let mut g = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
            g.state = SlotState::Done(outcome);
            slot.cvar.notify_all();
            if g.shutdown {
                return;
            }
        }
    }
}

/// Persistent worker pool owning `N` decoder worker threads (`2 <= N <= MAX_DECODER_THREADS`).
pub struct DecoderThreadPool {
    slots: Vec<Arc<WorkerSlot>>,
    handles: Vec<JoinHandle<()>>,
}

impl DecoderThreadPool {
    /// Spawns `num_threads` persistent worker threads (`openh264-dec-{k}`).
    pub fn try_new(num_threads: usize) -> std::io::Result<Self> {
        let mut slots = Vec::with_capacity(num_threads);
        for _ in 0..num_threads {
            slots.push(WorkerSlot::new());
        }
        let mut pool = Self {
            slots,
            handles: Vec::with_capacity(num_threads),
        };
        for k in 0..num_threads {
            let slot = Arc::clone(&pool.slots[k]);
            let handle = thread::Builder::new()
                .name(format!("openh264-dec-{k}"))
                .spawn(move || worker_main(slot))?;
            pool.handles.push(handle);
        }
        Ok(pool)
    }

    #[inline]
    pub fn num_threads(&self) -> usize {
        self.slots.len()
    }

    /// Submits a [`FrameJob`] to idle worker slot `slot_idx`.
    pub fn submit(&self, slot_idx: usize, job: FrameJob) {
        self.submit_work(slot_idx, PoolWork::Frame(job));
    }

    fn submit_work(&self, slot_idx: usize, work: PoolWork) {
        let slot = &self.slots[slot_idx];
        let mut g = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
        if g.dead {
            drop(work);
            g.state = SlotState::Done(WorkerOutcome::Panicked);
            slot.cvar.notify_all();
            return;
        }
        assert!(
            matches!(g.state, SlotState::Idle),
            "submitted work to non-idle worker slot {slot_idx}"
        );
        g.state = SlotState::Pending(work);
        slot.cvar.notify_all();
    }

    /// Returns `true` if worker slot `slot_idx` has exited and cannot accept work.
    pub fn is_slot_dead(&self, slot_idx: usize) -> bool {
        self.slots[slot_idx]
            .lock
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .dead
    }

    /// Replaces an exited worker slot with a freshly spawned worker thread,
    /// returning `true` when the slot is live and ready for reuse.
    pub fn try_respawn_slot(&mut self, slot_idx: usize) -> bool {
        if !self.is_slot_dead(slot_idx) {
            return true;
        }
        let new_slot = WorkerSlot::new();
        let slot_for_thread = Arc::clone(&new_slot);
        let Ok(new_handle) = thread::Builder::new()
            .name(format!("openh264-dec-{slot_idx}"))
            .spawn(move || worker_main(slot_for_thread))
        else {
            return false;
        };
        let old_handle = std::mem::replace(&mut self.handles[slot_idx], new_handle);
        let _ = old_handle.join();
        self.slots[slot_idx] = new_slot;
        true
    }

    #[cfg(test)]
    pub(crate) fn submit_hook_for_test(&self, slot_idx: usize, f: impl FnOnce() + Send + 'static) {
        self.submit_work(slot_idx, PoolWork::TestHook(Box::new(f)));
    }

    /// Waits for worker slot `slot_idx` to finish and claims its [`WorkerOutcome`].
    pub fn take_result(&self, slot_idx: usize) -> WorkerOutcome {
        let slot = &self.slots[slot_idx];
        let mut g = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            match std::mem::replace(&mut g.state, SlotState::Idle) {
                SlotState::Done(outcome) => return outcome,
                other => {
                    g.state = other;
                }
            }
            if g.dead {
                g.state = SlotState::Idle;
                return WorkerOutcome::Panicked;
            }
            g = slot.cvar.wait(g).unwrap_or_else(|e| e.into_inner());
        }
    }
}

impl Drop for DecoderThreadPool {
    fn drop(&mut self) {
        for slot in &self.slots {
            // Drop any unstarted Pending jobs outside the mutex so their PicWriters
            // mark `failed = true` and wake running downstream consumers before join().
            let stale = {
                let mut g = slot.lock.lock().unwrap_or_else(|e| e.into_inner());
                g.shutdown = true;
                let stale = if !matches!(g.state, SlotState::Running) {
                    Some(std::mem::replace(&mut g.state, SlotState::Idle))
                } else {
                    None
                };
                slot.cvar.notify_all();
                stale
            };
            drop(stale);
        }
        for handle in self.handles.drain(..) {
            let _ = handle.join();
        }
    }
}

#[inline]
fn reset_au_for_reuse(au: &mut SAccessUnit) {
    au.uiAvailUnitsNum = 0;
    au.uiActualUnitsNum = 0;
    au.uiStartPos = 0;
    au.uiEndPos = 0;
    au.bCompletedAuFlag = false;
}

type SavedAuCounters = (u32, u32, u32, u32, bool);

#[inline]
fn save_au_counters(ctx: &SWelsDecoderContext) -> Option<SavedAuCounters> {
    ctx.access_unit.as_deref().map(|au| {
        (
            au.uiAvailUnitsNum,
            au.uiActualUnitsNum,
            au.uiStartPos,
            au.uiEndPos,
            au.bCompletedAuFlag,
        )
    })
}

#[inline]
fn rollback_dispatch(
    ctx: &mut SWelsDecoderContext,
    ckpt: FrontendCheckpoint,
    saved_au: Option<SavedAuCounters>,
) {
    restore_frontend_checkpoint(ctx, ckpt);
    if let (Some(au), Some((avail, actual, start, end, completed))) =
        (cur_au(&mut ctx.access_unit), saved_au)
    {
        au.uiAvailUnitsNum = avail;
        au.uiActualUnitsNum = actual;
        au.uiStartPos = start;
        au.uiEndPos = end;
        au.bCompletedAuFlag = completed;
    }
}

fn copy_nal_rbsp_into(
    src_raw: &RawDataBuffer,
    dst_raw: &mut RawDataBuffer,
    nal: &mut SNalUnit,
) -> Result<(), ()> {
    let reader = &nal.sNalData.sVclNal.sSliceBitsRead;
    let src_start = reader.start;
    let payload_len = reader.cursor.len();
    let src_end = src_start.checked_add(payload_len).ok_or(())?;
    let src_bytes = src_raw.bytes().get(src_start..src_end).ok_or(())?;
    dst_raw.ensure_remaining_single_au(payload_len + RESERVED_NAL_BYTES, MAX_AU_RAW_BYTES)?;
    let new_start = dst_raw.append_raw(src_bytes);
    dst_raw.zero_reserved();
    nal.sNalData.sVclNal.sSliceBitsRead.start = new_start;
    Ok(())
}

fn append_nal_to_au(au: &mut SAccessUnit, nal: &SNalUnit) -> Result<(), ()> {
    let idx = au.uiAvailUnitsNum as usize;
    if idx >= MAX_AU_NALS as usize {
        return Err(());
    }
    if idx >= au.nal_units.len() {
        au.nal_units.try_reserve(1).map_err(|_| ())?;
        au.nal_units.push(Box::new(*nal));
    } else {
        *au.nal_units[idx] = *nal;
    }
    au.uiAvailUnitsNum += 1;
    Ok(())
}

/// Metadata held for one dispatched worker frame until FIFO retirement.
struct InFlightFrame {
    slot_idx: usize,
    frame_id: u64,
    entry: DpbEntry,
    checkpoint: Option<FrontendCheckpoint>,
    access_unit: Box<SAccessUnit>,
    cur_nal_head: SNalUnitHeader,
    ui_time_stamp: u64,
    b_new_seq_begin: bool,
    resolved_new_seq_begin: bool,
    frame_crop: SPosOffset,
    mb_w: usize,
    mb_h: usize,
    idr_flag: bool,
    dpb_snapshot: Option<FrameDpbSnapshot>,
    bound_ref_ids: FrameRefTagMap,
    bound_ref_failed_dispatch: bool,
    all_ref_complete_dispatch: bool,
    initial_error_code: i32,
    was_instant_dispatched: bool,
    closed_by_next_au: bool,
    param_set_generation: u64,
    param_sets_lost_after_dispatch: bool,
    last_nal_hdr_ext: SNalUnitHeaderExt,
    last_slice_header: SSliceHeader,
}

/// Result of one [`MtPipeline::mt_decode_bs`] or drain operation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MtCallOutcome {
    pub error_code: i32,
    pub fatal_reset: Option<i32>,
}

/// Authoritative serial frontend coordinator for multithreaded decoding.
pub(crate) struct MtPipeline {
    pool: DecoderThreadPool,
    free_slots: Vec<usize>,
    in_flight: VecDeque<InFlightFrame>,
    au_freelist: Vec<(RawDataBuffer, Box<SAccessUnit>)>,
    slice_jobs_freelist: Vec<Vec<SliceJob>>,
    retired_failed_ids: VecDeque<u64>,
    deferred_error_code: i32,
    deferred_fatal_reset: Option<i32>,
    deferred_stats_log: bool,
    pending_au_error_code: i32,
    retired_param_sets_lost: bool,
    inline_partial_nal_head: SNalUnitHeader,
    inline_partial_ts: u64,
}

impl MtPipeline {
    /// Creates a pipeline with `num_threads` persistent workers (`2..=8`) and
    /// `num_threads` pre-allocated backup `(RawDataBuffer, SAccessUnit)` pairs.
    pub fn try_new(num_threads: usize) -> std::io::Result<Self> {
        let pool = DecoderThreadPool::try_new(num_threads)?;
        let free_slots = (0..num_threads).rev().collect();
        let mut au_freelist = Vec::with_capacity(num_threads + 1);
        for _ in 0..num_threads {
            let raw = RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY)
                .map_err(|()| std::io::Error::other("RawDataBuffer OOM"))?;
            let au = SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU);
            au_freelist.push((raw, au));
        }
        let mut slice_jobs_freelist = Vec::with_capacity(num_threads + 1);
        for _ in 0..num_threads {
            slice_jobs_freelist.push(Vec::with_capacity(4));
        }
        Ok(Self {
            pool,
            free_slots,
            in_flight: VecDeque::with_capacity(num_threads),
            au_freelist,
            slice_jobs_freelist,
            retired_failed_ids: VecDeque::with_capacity(64),
            deferred_error_code: 0,
            deferred_fatal_reset: None,
            deferred_stats_log: false,
            pending_au_error_code: 0,
            retired_param_sets_lost: false,
            inline_partial_nal_head: SNalUnitHeader::default(),
            inline_partial_ts: 0,
        })
    }

    #[cfg(test)]
    pub(crate) fn set_deferred_fatal_reset_for_test(&mut self, code: i32) {
        self.deferred_fatal_reset = Some(code);
    }

    #[inline]
    pub fn in_flight_len(&self) -> usize {
        self.in_flight.len()
    }

    #[inline]
    pub fn has_pending_work(&self, ctx: &SWelsDecoderContext) -> bool {
        !self.in_flight.is_empty() || ctx.inline_partial.is_some()
    }

    #[inline]
    pub fn has_deferred_fatal_reset(&self) -> bool {
        self.deferred_fatal_reset.is_some()
    }

    #[inline]
    pub fn take_deferred_fatal_reset(&mut self) -> Option<i32> {
        self.deferred_fatal_reset.take()
    }

    #[inline]
    pub fn take_deferred_error_code(&mut self) -> i32 {
        std::mem::take(&mut self.deferred_error_code)
    }

    #[inline]
    pub fn push_deferred_error_code(&mut self, err: i32) {
        self.deferred_error_code |= err;
    }

    /// Emits any deferred statistics log lines queued during an earlier immutable
    /// `frames_remaining()` EOS drain onto the caller's thread.
    pub fn flush_deferred_logs(&mut self, ctx: &mut SWelsDecoderContext) {
        if std::mem::take(&mut self.deferred_stats_log) {
            OutputStatisticsLog(ctx);
        }
    }

    fn pop_au_pair(&mut self) -> Result<(RawDataBuffer, Box<SAccessUnit>), ()> {
        if let Some((mut raw, mut au)) = self.au_freelist.pop() {
            raw.rewind();
            reset_au_for_reuse(&mut au);
            return Ok((raw, au));
        }
        let raw = RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY)?;
        let au = SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU);
        Ok((raw, au))
    }

    fn recycle_au_pair(&mut self, mut raw: RawDataBuffer, mut au: Box<SAccessUnit>) {
        if raw.len() < MIN_ACCESS_UNIT_CAPACITY
            || raw.len() > MAX_RECYCLED_RAW_BUFFER_BYTES
            || self.au_freelist.len() >= self.pool.num_threads() + 2
        {
            return;
        }
        if au.nal_units.capacity() > MAX_RECYCLED_AU_NALS {
            au.nal_units.truncate(MAX_NAL_UNIT_NUM_IN_AU);
            au.nal_units.shrink_to_fit();
        }
        raw.rewind();
        reset_au_for_reuse(&mut au);
        self.au_freelist.push((raw, au));
    }

    fn pop_slice_jobs(&mut self) -> Vec<SliceJob> {
        if let Some(mut v) = self.slice_jobs_freelist.pop() {
            v.clear();
            v
        } else {
            Vec::with_capacity(4)
        }
    }

    fn recycle_slice_jobs(&mut self, mut v: Vec<SliceJob>) {
        if v.capacity() > MAX_RECYCLED_SLICE_JOBS_CAP
            || self.slice_jobs_freelist.len() >= self.pool.num_threads() + 2
        {
            return;
        }
        v.clear();
        self.slice_jobs_freelist.push(v);
    }

    /// Extracts any already-parsed trailing NALs beyond `au.uiEndPos` into a
    /// fresh `(RawDataBuffer, Box<SAccessUnit>)` so the dispatching AU holds only
    /// `0..=uiEndPos`.
    fn extract_trailing_nals(
        &mut self,
        ctx: &mut SWelsDecoderContext,
    ) -> Result<Option<(RawDataBuffer, Box<SAccessUnit>)>, ()> {
        let Some(au) = cur_au(&mut ctx.access_unit) else {
            return Ok(None);
        };
        let end_pos = au.uiEndPos;
        let avail = au.uiAvailUnitsNum;
        if avail <= end_pos + 1 {
            return Ok(None);
        }
        let (mut next_raw, mut next_au) = self.pop_au_pair()?;
        for idx in (end_pos + 1)..avail {
            if let Some(nal_ref) = au.node(idx as usize) {
                let mut trailing = *nal_ref;
                copy_nal_rbsp_into(&ctx.sRawData, &mut next_raw, &mut trailing)?;
                append_nal_to_au(&mut next_au, &trailing)?;
            }
        }
        if let Some(au_mut) = cur_au(&mut ctx.access_unit) {
            au_mut.uiAvailUnitsNum = end_pos + 1;
        }
        if next_au.uiAvailUnitsNum > 0 {
            next_au.uiEndPos = next_au.uiAvailUnitsNum - 1;
            next_au.uiStartPos = 0;
        }
        Ok(Some((next_raw, next_au)))
    }

    /// Installs `replacement` (or a fresh recycled pair) onto `ctx`, returning
    /// the previously held `(RawDataBuffer, Box<SAccessUnit>)`.
    fn take_ctx_au_pair(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        replacement: Option<(RawDataBuffer, Box<SAccessUnit>)>,
    ) -> Result<(RawDataBuffer, Box<SAccessUnit>), ()> {
        let (new_raw, new_au) = match replacement {
            Some(pair) => pair,
            None => self.pop_au_pair()?,
        };
        ctx.slice_hdr_nal = None;
        let old_raw = std::mem::replace(&mut ctx.sRawData, new_raw);
        let old_au = match ctx.access_unit.as_mut() {
            Some(ctx_au) => std::mem::replace(ctx_au, new_au),
            None => {
                ctx.access_unit = Some(new_au);
                SAccessUnit::with_nodes(MAX_NAL_UNIT_NUM_IN_AU)
            }
        };
        Ok((old_raw, old_au))
    }

    fn will_fill_frame_num_gaps(
        ctx: &SWelsDecoderContext,
        sps_ref: Option<SpsRef>,
        frame_num: i32,
    ) -> bool {
        let Some(sps) = sps_of(&ctx.sSpsPpsCtx, sps_ref) else {
            return false;
        };
        if !sps.bGapsInFrameNumValueAllowedFlag {
            return false;
        }
        let prev = ctx.pLastDecPicInfo.iPrevFrameNum;
        if prev < 0 {
            return false;
        }
        let wrap = (1i32 << sps.uiLog2MaxFrameNum.clamp(4, 16)) - 1;
        let target = frame_num & wrap;
        let prev_wrapped = prev & wrap;
        target != prev_wrapped && target != ((prev_wrapped + 1) & wrap)
    }

    /// Pure read-only check before `WelsDecodeInitAccessUnitStart` deciding
    /// whether this AU must run inline (e.g. multi-layer SVC) or requires draining
    /// workers first (only on pool geometry/capacity change or gap fill).
    fn precheck_au(ctx: &SWelsDecoderContext, au: &SAccessUnit) -> (bool, bool) {
        if au.uiAvailUnitsNum == 0 {
            return (false, false);
        }
        let target_dq_id = GetTargetDqId(ctx.uiTargetDqId, &ctx.pParam);
        let end = (au.uiEndPos as usize).min(au.uiAvailUnitsNum as usize - 1);
        let Some(first) = au.node(0) else {
            return (false, false);
        };
        let first_dq_id = first.sNalHeaderExt.uiLayerDqId;
        let first_dep = first.sNalHeaderExt.uiDependencyId;
        let first_qual = first.sNalHeaderExt.uiQualityId;
        if first_dq_id > target_dq_id {
            return (true, true);
        }

        let mut has_idr_nal = false;
        let mut multi_layer_svc = !ctx.sSpsPpsCtx.bAvcBasedFlag;
        let mut tmp_layer_sps: [Option<SpsRef>; MAX_LAYER_NUM] = [None; MAX_LAYER_NUM];
        let mut first_non_idr_sh: Option<&SSliceHeader> = None;

        for idx in 0..=end {
            let Some(nal) = au.node(idx) else {
                continue;
            };
            let ext = &nal.sNalHeaderExt;
            let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            if ext.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR || ext.bIdrFlag {
                has_idr_nal = true;
            } else if first_non_idr_sh.is_none() {
                first_non_idr_sh = Some(sh);
            }
            if ext.uiDependencyId != first_dep || ext.uiQualityId != first_qual {
                multi_layer_svc = true;
            }
            if ext.uiLayerDqId > target_dq_id {
                return (true, true);
            }
            let did = ext.uiDependencyId as usize;
            if did < MAX_LAYER_NUM {
                tmp_layer_sps[did] = sps_ref_of(&ctx.sSpsPpsCtx, sh.sps_ref);
            }
        }
        if multi_layer_svc {
            return (true, true);
        }

        // Run gap-filling AUs inline so `dispatch_completed_au`'s rollback
        // checkpoint never pins evicted DPB slots while `WelsFillFrameNumGaps`
        // allocates synthetic frames.
        if !has_idr_nal
            && let Some(sh) = first_non_idr_sh
            && Self::will_fill_frame_num_gaps(ctx, sh.sps_ref, sh.iFrameNum)
        {
            return (true, true);
        }

        let mut new_seq = ctx.bNewSeqBegin || has_idr_nal;
        let max_active = (0..MAX_LAYER_NUM)
            .rev()
            .find(|&i| ctx.sSpsPpsCtx.pActiveLayerSps[i].is_some())
            .unwrap_or(0);
        let max_cur = (0..MAX_LAYER_NUM)
            .rev()
            .find(|&i| tmp_layer_sps[i].is_some())
            .unwrap_or(0);
        if max_cur != max_active
            || tmp_layer_sps[max_cur] != ctx.sSpsPpsCtx.pActiveLayerSps[max_active]
        {
            new_seq = true;
        }
        for i in 0..MAX_LAYER_NUM {
            if ctx.sSpsPpsCtx.pActiveLayerSps[i].is_some()
                && tmp_layer_sps[i].is_some()
                && ctx.sSpsPpsCtx.pActiveLayerSps[i] != tmp_layer_sps[i]
            {
                new_seq = true;
            }
            if let Some(sps) = sps_of(&ctx.sSpsPpsCtx, tmp_layer_sps[i]) {
                let w = (sps.iMbWidth << 4) as i32;
                let h = (sps.iMbHeight << 4) as i32;
                if w > ctx.iImgWidthInPixel
                    || h > ctx.iImgHeightInPixel
                    || w > ctx.iPicWidthReq
                    || h > ctx.iPicHeightReq
                {
                    new_seq = true;
                }
            }
        }

        if new_seq || !ctx.bHaveGotMemory || ctx.pPicBuff.is_none() {
            if !ctx.bHaveGotMemory || ctx.pPicBuff.is_none() {
                return (false, true);
            }
            if Self::pool_geometry_changes_for_au(ctx, au, end, &tmp_layer_sps) {
                return (false, true);
            }
        }

        (false, false)
    }

    fn pool_geometry_changes_for_au(
        ctx: &SWelsDecoderContext,
        au: &SAccessUnit,
        end: usize,
        tmp_layer_sps: &[Option<SpsRef>; MAX_LAYER_NUM],
    ) -> bool {
        let Some(first) = au.node(0) else {
            return true;
        };
        let active_ref = first.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader.sps_ref;
        let Some(geom) =
            resolve_seq_pool_geometry(ctx, active_ref, tmp_layer_sps, Some(au), 0, end)
        else {
            return true;
        };
        let req_w_px = (geom.mb_w << 4) as i32;
        let req_h_px = (geom.mb_h << 4) as i32;
        let cur_cap = ctx.pPicBuff.as_deref().map_or(0, |p| p.capacity());
        req_w_px != ctx.iImgWidthInPixel
            || req_h_px != ctx.iImgHeightInPixel
            || cur_cap != geom.target_cap
    }

    /// Drains all in-flight worker frames strictly in FIFO order, pushing any
    /// emitted pictures onto `ctx.reorder_queue`.
    pub fn drain_all_in_flight(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        allow_direct_trace: bool,
    ) -> MtCallOutcome {
        let guard = QuietLogGuard::new(ctx, allow_direct_trace);
        let mut out = MtCallOutcome::default();
        while !self.in_flight.is_empty() {
            let step = self.retire_oldest(guard.ctx, allow_direct_trace);
            out.error_code |= step.error_code;
            if let Some(fatal) = step.fatal_reset {
                out.fatal_reset = Some(fatal);
                return out;
            }
        }
        out
    }

    /// Drains all in-flight worker frames and finalizes any open inline partial
    /// picture (used at EOS, `frames_remaining()` drain, `flush()`, and
    /// `set_error_concealment()`).
    pub fn drain_all(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        allow_direct_trace: bool,
    ) -> MtCallOutcome {
        let guard = QuietLogGuard::new(ctx, allow_direct_trace);
        let mut out = self.drain_all_in_flight(guard.ctx, allow_direct_trace);
        if out.fatal_reset.is_some() {
            return out;
        }
        let close_out = self.close_inline_partial(guard.ctx, allow_direct_trace);
        out.error_code |= close_out.error_code;
        out.fatal_reset = close_out.fatal_reset;
        out
    }

    fn propagate_incomplete_dpb_to_checkpoints(&mut self, frame_id: u64) {
        for inf in &mut self.in_flight {
            if let Some(ckpt) = inf.checkpoint.as_mut() {
                ckpt.mark_dpb_entry_incomplete(frame_id);
            }
        }
    }

    fn propagate_param_sets_lost_to_checkpoints(&mut self) {
        for inf in &mut self.in_flight {
            if let Some(ckpt) = inf.checkpoint.as_mut() {
                ckpt.b_param_sets_lost_flag = true;
            }
            if inf.resolved_new_seq_begin {
                break;
            }
        }
    }

    fn propagate_idr_lost_to_checkpoints(&mut self) {
        for inf in &mut self.in_flight {
            if let Some(ckpt) = inf.checkpoint.as_mut() {
                ckpt.stat_idr_lost_num = ckpt.stat_idr_lost_num.wrapping_add(1);
            }
        }
    }

    fn record_retired_failed_id(&mut self, frame_id: u64) {
        if frame_id == 0 || self.retired_failed_ids.contains(&frame_id) {
            return;
        }
        if self.retired_failed_ids.len() >= 64 {
            self.retired_failed_ids.pop_front();
        }
        self.retired_failed_ids.push_back(frame_id);
    }

    #[inline]
    fn is_retired_failed_id(&self, frame_id: u64) -> bool {
        frame_id != 0 && self.retired_failed_ids.contains(&frame_id)
    }

    #[inline]
    fn note_frontend_param_sets_lost(&mut self) {
        for frame in &mut self.in_flight {
            frame.param_sets_lost_after_dispatch = true;
        }
    }

    fn apply_frontend_error_side_effects(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        nal_type: EWelsNalUnitType,
        dst_info: &mut SBufferInfo,
    ) -> Option<i32> {
        let before = ctx.bParamSetsLostFlag;
        let fatal = apply_st_error_and_stats_side_effects(ctx, nal_type, dst_info);
        if !before && ctx.bParamSetsLostFlag {
            self.note_frontend_param_sets_lost();
        }
        fatal
    }

    #[inline]
    fn has_in_flight_idr_after_ps_loss(&self) -> bool {
        self.in_flight
            .iter()
            .any(|f| f.resolved_new_seq_begin && !f.param_sets_lost_after_dispatch)
    }

    fn release_slot(&mut self, slot_idx: usize) {
        if self.pool.try_respawn_slot(slot_idx) {
            self.free_slots.push(slot_idx);
        }
    }

    /// Retires the oldest in-flight frame in FIFO decoding order.
    fn retire_oldest(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        allow_direct_trace: bool,
    ) -> MtCallOutcome {
        let Some(frame) = self.in_flight.pop_front() else {
            return MtCallOutcome::default();
        };
        let outcome = self.pool.take_result(frame.slot_idx);
        self.release_slot(frame.slot_idx);
        self.retire_taken_frame(ctx, frame, outcome, allow_direct_trace)
    }

    /// Commits a popped `InFlightFrame` and its worker `outcome` in FIFO order.
    fn retire_taken_frame(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        mut frame: InFlightFrame,
        outcome: WorkerOutcome,
        allow_direct_trace: bool,
    ) -> MtCallOutcome {
        match outcome {
            WorkerOutcome::Panicked => {
                ctx.mark_dpb_entry_incomplete(frame.frame_id);
                self.propagate_incomplete_dpb_to_checkpoints(frame.frame_id);
                if frame.resolved_new_seq_begin {
                    self.retired_failed_ids.clear();
                }
                self.record_retired_failed_id(frame.frame_id);
                drop(frame.access_unit);
                ctx.iErrorCode = frame.initial_error_code | dsBitstreamError;
                let mut dst_info = SBufferInfo::default();
                let nal_type = if frame.idr_flag {
                    NAL_UNIT_CODED_SLICE_IDR
                } else {
                    frame.cur_nal_head.eNalUnitType
                };
                let newer_frontend_ps_loss =
                    ctx.bParamSetsLostFlag && frame.param_sets_lost_after_dispatch;
                if newer_frontend_ps_loss {
                    ctx.bParamSetsLostFlag = self.retired_param_sets_lost;
                }
                let param_sets_lost_before = ctx.bParamSetsLostFlag;
                let fatal = apply_st_error_and_stats_side_effects(ctx, nal_type, &mut dst_info);
                if !param_sets_lost_before && ctx.bParamSetsLostFlag {
                    self.propagate_param_sets_lost_to_checkpoints();
                }
                if ctx.bParamSetsLostFlag {
                    self.retired_param_sets_lost = true;
                }
                if let Some(code) = fatal {
                    if !allow_direct_trace {
                        self.deferred_error_code |= code;
                        self.deferred_fatal_reset = Some(code);
                    }
                    return MtCallOutcome {
                        error_code: code,
                        fatal_reset: Some(code),
                    };
                }
                if newer_frontend_ps_loss {
                    ctx.bParamSetsLostFlag = true;
                } else if self.has_in_flight_idr_after_ps_loss() {
                    ctx.bParamSetsLostFlag = false;
                }
                if allow_direct_trace {
                    OutputStatisticsLog(ctx);
                } else {
                    self.deferred_stats_log = true;
                }
                if let Some(snap) = frame.dpb_snapshot {
                    ctx.reorder_queue.apply_dropped_frame_signals(&snap);
                }
                let call_err = ctx.iErrorCode;
                ctx.iErrorCode = dsErrorFree;
                if !allow_direct_trace {
                    self.deferred_error_code |= call_err;
                }
                MtCallOutcome {
                    error_code: call_err,
                    fatal_reset: None,
                }
            }

            WorkerOutcome::Done(mut res) => {
                debug_assert_eq!(res.frame_id, frame.frame_id);
                self.recycle_slice_jobs(std::mem::take(&mut res.slice_jobs_recycle));
                self.recycle_au_pair(res.raw_data, frame.access_unit);

                let total_mbs = frame.mb_w.saturating_mul(frame.mb_h) as i32;
                let ec_disabled = ctx.pParam.eEcActiveIdc == ERROR_CON_DISABLE;
                let bound_ref_failed = frame.bound_ref_failed_dispatch
                    || (!self.retired_failed_ids.is_empty()
                        && frame
                            .bound_ref_ids
                            .seen_ids()
                            .iter()
                            .any(|&id| self.is_retired_failed_id(id)));
                if frame.resolved_new_seq_begin {
                    // `AllocPicBuffOnNewSeqBegin` cleared the DPB at dispatch and all
                    // older frames have retired in FIFO order, so no in-flight or future
                    // frame can reference any pre-sequence `frame_id`.
                    self.retired_failed_ids.clear();
                }
                let newer_frontend_ps_loss =
                    ctx.bParamSetsLostFlag && frame.param_sets_lost_after_dispatch;
                if newer_frontend_ps_loss {
                    ctx.bParamSetsLostFlag = self.retired_param_sets_lost;
                }
                let truncated_ec_disabled = ec_disabled && res.total_mb_rec != total_mbs;
                let lost_keyframe_waiting = ec_disabled
                    && (ctx.bParamSetsLostFlag || self.retired_param_sets_lost)
                    && !frame.idr_flag;
                let mut combined_err = frame.initial_error_code | res.err_code;
                if res.ret != ERR_NONE && combined_err == 0 {
                    combined_err |= dsBitstreamError;
                }
                if truncated_ec_disabled {
                    combined_err |= dsBitstreamError;
                }
                if bound_ref_failed {
                    combined_err |= dsRefLost;
                }

                let all_ref_complete = frame.all_ref_complete_dispatch
                    && !bound_ref_failed
                    && (res.err_code & dsBitstreamError) == 0
                    && res.ret == ERR_NONE
                    && !res.rplr_error
                    && !res.list0_empty_on_inter
                    && !res.used_l0_incomplete;

                let mut pic_complete = all_ref_complete
                    && res.total_mb_rec == total_mbs
                    && !frame.entry.pic.is_failed()
                    && !res.slice_recon_damaged
                    && !res.ec_ran;
                if res.total_mb_rec == total_mbs
                    && frame.idr_flag
                    && combined_err == dsErrorFree
                    && !res.slice_recon_damaged
                    && !frame.entry.pic.is_failed()
                {
                    pic_complete = true;
                }
                if lost_keyframe_waiting {
                    combined_err |= dsRefLost | dsNoParamSets;
                    pic_complete = false;
                    ctx.pDecoderStatistics.uiIDRLostNum += 1;
                    self.propagate_idr_lost_to_checkpoints();
                }
                frame.entry.is_complete = pic_complete;
                if !pic_complete {
                    ctx.mark_dpb_entry_incomplete(frame.frame_id);
                    self.propagate_incomplete_dpb_to_checkpoints(frame.frame_id);
                }

                let skip_output = frame.entry.pic.is_failed()
                    || res.slice_recon_damaged
                    || truncated_ec_disabled
                    || (ec_disabled && (res.ret != ERR_NONE || bound_ref_failed))
                    || lost_keyframe_waiting;

                ctx.iErrorCode = combined_err;
                if !all_ref_complete && !skip_output {
                    ctx.iErrorCode |= dsDataErrorConcealed;
                }

                let mut unused_pp = [std::ptr::null(); 3];
                let mut dst_info = SBufferInfo::default();
                dst_info.uiInBsTimeStamp = frame.ui_time_stamp;
                if !skip_output {
                    let dfc_ret = finish_frame_construction_common(
                        ctx,
                        &mut frame.entry,
                        frame.mb_w,
                        frame.mb_h,
                        res.qp_stats,
                        frame.resolved_new_seq_begin,
                        None,
                        Some(frame.frame_crop),
                        frame.idr_flag,
                        res.total_mb_rec,
                        res.mb_eced_num,
                        res.mb_eced_prop_num,
                        res.slice_recon_damaged,
                        false,
                        &mut unused_pp,
                        &mut dst_info,
                    );
                    if dfc_ret != ERR_NONE {
                        dst_info.iBufferStatus = 0;
                        frame.entry.is_complete = false;
                        ctx.mark_dpb_entry_incomplete(frame.frame_id);
                        self.propagate_incomplete_dpb_to_checkpoints(frame.frame_id);
                        self.record_retired_failed_id(frame.frame_id);
                    }
                }
                if frame.entry.pic.is_failed() || (ec_disabled && skip_output) {
                    self.record_retired_failed_id(frame.frame_id);
                }

                let err_nal_type = if frame.idr_flag {
                    NAL_UNIT_CODED_SLICE_IDR
                } else {
                    frame.cur_nal_head.eNalUnitType
                };
                let param_sets_lost_before = ctx.bParamSetsLostFlag;
                let fatal = apply_st_error_and_stats_side_effects(ctx, err_nal_type, &mut dst_info);
                if !param_sets_lost_before && ctx.bParamSetsLostFlag {
                    self.propagate_param_sets_lost_to_checkpoints();
                }
                if ctx.bParamSetsLostFlag {
                    self.retired_param_sets_lost = true;
                } else if frame.idr_flag && !skip_output {
                    self.retired_param_sets_lost = false;
                }
                if let Some(code) = fatal {
                    if !allow_direct_trace {
                        self.deferred_error_code |= code;
                        self.deferred_fatal_reset = Some(code);
                    }
                    return MtCallOutcome {
                        error_code: code,
                        fatal_reset: Some(code),
                    };
                }
                if newer_frontend_ps_loss {
                    ctx.bParamSetsLostFlag = true;
                } else if self.has_in_flight_idr_after_ps_loss() {
                    ctx.bParamSetsLostFlag = false;
                }

                if ctx.iErrorCode != 0 || dst_info.iBufferStatus == 1 {
                    if allow_direct_trace {
                        OutputStatisticsLog(ctx);
                    } else {
                        self.deferred_stats_log = true;
                    }
                }

                if let Some(snap) = frame.dpb_snapshot {
                    if dst_info.iBufferStatus == 1 && !frame.entry.pic.is_failed() {
                        let buf_info = SBufferedBufferInfo::from_buffer_info(&dst_info);
                        ctx.reorder_queue.push_frame(
                            frame.entry.pic,
                            buf_info,
                            frame.entry.frame_poc,
                            &snap,
                        );
                    } else {
                        ctx.reorder_queue.apply_dropped_frame_signals(&snap);
                    }
                }

                let call_err = ctx.iErrorCode;
                ctx.iErrorCode = dsErrorFree;
                if !allow_direct_trace {
                    self.deferred_error_code |= call_err;
                }
                MtCallOutcome {
                    error_code: call_err,
                    fatal_reset: None,
                }
            }
        }
    }

    /// Executes the currently ready AU `[0..=uiEndPos]` in `ctx` either on the
    /// worker pool (preferred fast path) or synchronously inline after draining
    /// workers (multi-layer SVC or frontend errors).
    fn dispatch_completed_au(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        au_initial_error: i32,
        was_instant_dispatched: bool,
        keep_inline_partial_open: bool,
    ) -> MtCallOutcome {
        if !au_has_nals(ctx) {
            return MtCallOutcome::default();
        }
        // Capture the trigger NAL header (matching ST `decode_raw`'s
        // `p_ctx.sCurNalHead`) before any trailing extraction or retirement.
        let cur_nal_head = ctx.sCurNalHead;
        let trailing = match self.extract_trailing_nals(ctx) {
            Ok(pair) => pair,
            Err(()) => {
                ctx.iErrorCode |= dsOutOfMemory;
                return MtCallOutcome {
                    error_code: dsOutOfMemory,
                    fatal_reset: Some(dsOutOfMemory),
                };
            }
        };

        let (mut needs_inline, needs_drain) = ctx
            .access_unit
            .as_deref()
            .map_or((true, true), |au| Self::precheck_au(ctx, au));

        let mut total_err = 0i32;

        while self.free_slots.is_empty() && !self.in_flight.is_empty() {
            let retire_out = self.retire_oldest(ctx, true);
            total_err |= retire_out.error_code;
            if let Some(fatal) = retire_out.fatal_reset {
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                return MtCallOutcome {
                    error_code: total_err,
                    fatal_reset: Some(fatal),
                };
            }
        }
        if ctx.inline_partial.is_some() || self.free_slots.is_empty() {
            needs_inline = true;
        }

        if needs_inline {
            let drain_out = self.drain_all_in_flight(ctx, true);
            total_err |= drain_out.error_code;
            if let Some(fatal) = drain_out.fatal_reset {
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                return MtCallOutcome {
                    error_code: total_err,
                    fatal_reset: Some(fatal),
                };
            }
            let inline_out = self.run_current_au_inline(
                ctx,
                au_initial_error,
                cur_nal_head,
                keep_inline_partial_open,
            );
            total_err |= inline_out.error_code;
            if let Some(fatal) = inline_out.fatal_reset {
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                return MtCallOutcome {
                    error_code: total_err,
                    fatal_reset: Some(fatal),
                };
            }
            let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing) else {
                return MtCallOutcome {
                    error_code: dsOutOfMemory,
                    fatal_reset: Some(dsOutOfMemory),
                };
            };
            self.recycle_au_pair(old_raw, old_au);
            ctx.iErrorCode = dsErrorFree;
            return MtCallOutcome {
                error_code: total_err,
                fatal_reset: None,
            };
        }

        if needs_drain && !self.in_flight.is_empty() {
            let drain_out = self.drain_all_in_flight(ctx, true);
            total_err |= drain_out.error_code;
            if let Some(fatal) = drain_out.fatal_reset {
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                return MtCallOutcome {
                    error_code: total_err,
                    fatal_reset: Some(fatal),
                };
            }
        }

        let mut trailing_opt = trailing;
        loop {
            if self.free_slots.is_empty() {
                let retire_out = self.retire_oldest(ctx, true);
                total_err |= retire_out.error_code;
                if let Some(fatal) = retire_out.fatal_reset {
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    return MtCallOutcome {
                        error_code: total_err,
                        fatal_reset: Some(fatal),
                    };
                }
            }

            let ckpt = capture_frontend_checkpoint(ctx);
            let saved_au_counters = save_au_counters(ctx);
            let pre_b_new_seq_begin = ctx.bNewSeqBegin;
            let ui_time_stamp = ctx.uiTimeStamp;
            ctx.iErrorCode = au_initial_error;

            let mut dummy_dst_info = SBufferInfo::default();
            let init_err =
                init_access_unit_start(ctx, &mut dummy_dst_info, self.in_flight.is_empty());
            if init_err != ERR_NONE {
                if !self.in_flight.is_empty() {
                    rollback_dispatch(ctx, ckpt, saved_au_counters);
                    let drain_out = self.drain_all_in_flight(ctx, true);
                    total_err |= drain_out.error_code;
                    if let Some(fatal) = drain_out.fatal_reset {
                        if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                            self.recycle_au_pair(old_raw, old_au);
                        }
                        return MtCallOutcome {
                            error_code: total_err,
                            fatal_reset: Some(fatal),
                        };
                    }
                    continue;
                }
                if ctx.iErrorCode == dsErrorFree {
                    ctx.iErrorCode |= dsBitstreamError;
                }
                DecodeFinishUpdate(ctx);
                let fatal = self.apply_frontend_error_side_effects(
                    ctx,
                    cur_nal_head.eNalUnitType,
                    &mut dummy_dst_info,
                );
                total_err |= ctx.iErrorCode;
                if fatal.is_none() {
                    OutputStatisticsLog(ctx);
                }
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                ctx.iErrorCode = dsErrorFree;
                return MtCallOutcome {
                    error_code: fatal.unwrap_or(total_err),
                    fatal_reset: fatal,
                };
            }

            if ctx.bNewSeqBegin {
                if !self.in_flight.is_empty() && {
                    let cur_cap = ctx.pPicBuff.as_deref().map_or(0, |p| p.capacity());
                    let geom_mismatch = ctx.access_unit.as_deref().is_none_or(|au| {
                        resolve_seq_pool_geometry(
                            ctx,
                            ctx.active_sps,
                            &ctx.sSpsPpsCtx.pActiveLayerSps,
                            Some(au),
                            au.uiStartPos as usize,
                            au.uiEndPos as usize,
                        )
                        .is_none_or(|geom| {
                            let req_w_px = (geom.mb_w << 4) as i32;
                            let req_h_px = (geom.mb_h << 4) as i32;
                            req_w_px != ctx.iImgWidthInPixel
                                || req_h_px != ctx.iImgHeightInPixel
                                || cur_cap != geom.target_cap
                        })
                    });
                    !ctx.bHaveGotMemory || ctx.pPicBuff.is_none() || geom_mismatch
                } {
                    rollback_dispatch(ctx, ckpt, saved_au_counters);
                    let drain_out = self.drain_all_in_flight(ctx, true);
                    total_err |= drain_out.error_code;
                    if let Some(fatal) = drain_out.fatal_reset {
                        if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                            self.recycle_au_pair(old_raw, old_au);
                        }
                        return MtCallOutcome {
                            error_code: total_err,
                            fatal_reset: Some(fatal),
                        };
                    }
                    continue;
                }
                let alloc_err = AllocPicBuffOnNewSeqBegin(ctx);
                if alloc_err != ERR_NONE {
                    if !self.in_flight.is_empty() {
                        rollback_dispatch(ctx, ckpt, saved_au_counters);
                        let drain_out = self.drain_all_in_flight(ctx, true);
                        total_err |= drain_out.error_code;
                        if let Some(fatal) = drain_out.fatal_reset {
                            if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt)
                            {
                                self.recycle_au_pair(old_raw, old_au);
                            }
                            return MtCallOutcome {
                                error_code: total_err,
                                fatal_reset: Some(fatal),
                            };
                        }
                        continue;
                    }
                    if ctx.iErrorCode == dsErrorFree {
                        ctx.iErrorCode |= if alloc_err == ERR_INFO_OUT_OF_MEMORY {
                            dsOutOfMemory
                        } else {
                            dsBitstreamError
                        };
                    }
                    let fatal = if (ctx.iErrorCode & dsOutOfMemory) != 0 {
                        Some(dsOutOfMemory)
                    } else {
                        self.apply_frontend_error_side_effects(
                            ctx,
                            cur_nal_head.eNalUnitType,
                            &mut dummy_dst_info,
                        )
                    };
                    total_err |= ctx.iErrorCode;
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    ctx.iErrorCode = dsErrorFree;
                    return MtCallOutcome {
                        error_code: fatal.unwrap_or(total_err),
                        fatal_reset: fatal,
                    };
                }
            }

            let Some((start_idx, end_idx)) = ctx
                .access_unit
                .as_deref()
                .map(|au| (au.uiStartPos as usize, au.uiEndPos as usize))
            else {
                return MtCallOutcome {
                    error_code: dsBitstreamError,
                    fatal_reset: None,
                };
            };

            let target_dq_id = GetTargetDqId(ctx.uiTargetDqId, &ctx.pParam);
            ctx.uiNalRefIdc = 0;

            if let Some((sps_ref, iFrameNum, bIdr)) = ctx
                .access_unit
                .as_deref()
                .and_then(|au| au.node(start_idx))
                .map(|nal| {
                    let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                    let idr = nal.sNalHeaderExt.bIdrFlag
                        || nal.sNalHeaderExt.sNalUnitHeader.eNalUnitType
                            == NAL_UNIT_CODED_SLICE_IDR;
                    (sh.sps_ref, sh.iFrameNum, idr)
                })
                && !bIdr
                && Self::will_fill_frame_num_gaps(ctx, sps_ref, iFrameNum)
            {
                rollback_dispatch(ctx, ckpt, saved_au_counters);
                let drain_out = self.drain_all_in_flight(ctx, true);
                total_err |= drain_out.error_code;
                if let Some(fatal) = drain_out.fatal_reset {
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    return MtCallOutcome {
                        error_code: total_err,
                        fatal_reset: Some(fatal),
                    };
                }
                let inline_out = self.run_current_au_inline(
                    ctx,
                    au_initial_error,
                    cur_nal_head,
                    keep_inline_partial_open,
                );
                total_err |= inline_out.error_code;
                if let Some(fatal) = inline_out.fatal_reset {
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    return MtCallOutcome {
                        error_code: total_err,
                        fatal_reset: Some(fatal),
                    };
                }
                let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) else {
                    return MtCallOutcome {
                        error_code: dsOutOfMemory,
                        fatal_reset: Some(dsOutOfMemory),
                    };
                };
                self.recycle_au_pair(old_raw, old_au);
                ctx.iErrorCode = dsErrorFree;
                return MtCallOutcome {
                    error_code: total_err,
                    fatal_reset: None,
                };
            }

            if ctx.iTotalNumMbRec != 0 {
                ctx.iTotalNumMbRec = 0;
            }
            let _ = DerivePictureOrderCountForNal(ctx, Some(start_idx));

            let Some(first_nal) = ctx
                .access_unit
                .as_deref()
                .and_then(|au| au.node(start_idx))
                .copied()
            else {
                rollback_dispatch(ctx, ckpt, saved_au_counters);
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                return MtCallOutcome {
                    error_code: total_err | dsBitstreamError,
                    fatal_reset: None,
                };
            };

            let first_sh = first_nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
            let (mb_w, mb_h) = active_sps(&ctx.sSpsPpsCtx, ctx.active_sps)
                .map(|s| (s.iMbWidth as usize, s.iMbHeight as usize))
                .unwrap_or((
                    first_sh.iMbWidth.max(0) as usize,
                    first_sh.iMbHeight.max(0) as usize,
                ));

            let has_reorder_queued = !ctx.reorder_queue.is_empty();
            let in_flight_empty = self.in_flight.is_empty();
            let acquire_res = match ctx.pPicBuff.as_deref_mut() {
                Some(pool) => match pool.acquire(false) {
                    Ok(pair) => Ok(pair),
                    Err(AcquireError::Full) if in_flight_empty && has_reorder_queued => {
                        pool.alloc_detached(false).ok_or(AcquireError::OutOfMemory)
                    }
                    Err(err) => Err(err),
                },
                None => Err(AcquireError::Full),
            };
            let (pic_writer, pic_reader) = match acquire_res {
                Ok(pair) => pair,
                Err(_) => {
                    rollback_dispatch(ctx, ckpt, saved_au_counters);
                    if !self.in_flight.is_empty() {
                        let retire_out = self.retire_oldest(ctx, true);
                        total_err |= retire_out.error_code;
                        if let Some(fatal) = retire_out.fatal_reset {
                            if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt)
                            {
                                self.recycle_au_pair(old_raw, old_au);
                            }
                            return MtCallOutcome {
                                error_code: total_err,
                                fatal_reset: Some(fatal),
                            };
                        }
                        continue;
                    }
                    ctx.iErrorCode |= dsOutOfMemory;
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    return MtCallOutcome {
                        error_code: dsOutOfMemory,
                        fatal_reset: Some(dsOutOfMemory),
                    };
                }
            };

            let frame_id = pic_reader.frame_id();
            let mut entry = DpbEntry::from_reader(pic_reader);
            entry.mb_num = (mb_w * mb_h) as i32;
            entry.frame_num = first_sh.iFrameNum;
            entry.frame_poc = ctx.pLastDecPicInfo.iCurFramePoc;
            entry.idr_flag = first_nal.sNalHeaderExt.bIdrFlag;
            entry.timestamp = first_nal.uiTimeStamp;
            if let Some(sps) = active_sps(&ctx.sSpsPpsCtx, ctx.active_sps) {
                entry.sps_id = sps.iSpsId;
            }

            let mut slices = self.pop_slice_jobs();
            let mut frame_ref_tags = FrameRefTagMap::default();
            let mut bound_ref_failed_dispatch = false;
            let mut all_ref_complete_dispatch = true;
            let mut last_nal_hdr_ext = first_nal.sNalHeaderExt;
            let mut last_slice_header = first_sh;
            let mut last_marking = first_sh.sRefMarking;
            let mut last_sps_ref = first_sh.sps_ref;
            let mut last_frame_num = first_sh.iFrameNum;
            let mut last_ts = first_nal.uiTimeStamp;
            let mut need_drain_and_inline = false;
            let mut need_retry_after_retire = false;

            for idx in start_idx..=end_idx {
                let cur_poc = ctx.pLastDecPicInfo.iCurFramePoc;
                if let Some(nal_mut) = cur_au(&mut ctx.access_unit).and_then(|au| au.node_mut(idx))
                {
                    nal_mut
                        .sNalData
                        .sVclNal
                        .sSliceHeaderExt
                        .sSliceHeader
                        .iPicOrderCnt = cur_poc;
                }
                let Some(nal) = ctx
                    .access_unit
                    .as_deref()
                    .and_then(|au| au.node(idx))
                    .copied()
                else {
                    need_drain_and_inline = true;
                    break;
                };
                let hdr_ext = nal.sNalHeaderExt;
                let pShExt = nal.sNalData.sVclNal.sSliceHeaderExt;
                let pSh = pShExt.sSliceHeader;
                last_ts = nal.uiTimeStamp;
                last_frame_num = pSh.iFrameNum;
                ctx.pLastDecPicInfo.iCurPicFrameNum = pSh.iFrameNum;
                ctx.bRPLRError = false;
                let b_reconstruct = CheckSliceNeedReconstruct(hdr_ext.uiLayerDqId, target_dq_id);
                ctx.uiNalRefIdc = hdr_ext.sNalUnitHeader.uiNalRefIdc;
                WelsDqLayerDecodeStart(ctx, Some(idx), pSh.sps_ref, pSh.pps_id);

                let pic_dims = entry.pic.pic().mb_dims();
                let slice_mb_w = pSh.iMbWidth.max(0) as usize;
                let slice_mb_h = pSh.iMbHeight.max(0) as usize;
                let mb_total = slice_mb_w.saturating_mul(slice_mb_h);
                let grid_ok = pSh.iMbWidth > 0 && pSh.iMbHeight > 0;
                let pic_ok = slice_mb_w <= pic_dims.mb_width()
                    && slice_mb_h <= pic_dims.mb_height()
                    && mb_total <= pic_dims.count()
                    && (ctx.pParam.bParseOnly
                        || ((pSh.iMbWidth << 4) <= ctx.iImgWidthInPixel
                            && (pSh.iMbHeight << 4) <= ctx.iImgHeightInPixel));
                if !grid_ok || !pic_ok {
                    need_drain_and_inline = true;
                    break;
                }

                let (Some(sps), Some(pps)) = (
                    ctx.sSpsPpsCtx.sps_arc(pSh.sps_ref),
                    ctx.sSpsPpsCtx.pps_arc(pSh.pps_id),
                ) else {
                    need_drain_and_inline = true;
                    break;
                };
                if sps.iMbWidth != pSh.iMbWidth as u32 || sps.iMbHeight != pSh.iMbHeight as u32 {
                    need_drain_and_inline = true;
                    break;
                }

                if !sps.bGapsInFrameNumValueAllowedFlag {
                    let uiLog2MaxFrameNum = sps.uiLog2MaxFrameNum;
                    let kb_idr_flag = hdr_ext.bIdrFlag
                        || hdr_ext.sNalUnitHeader.eNalUnitType == NAL_UNIT_CODED_SLICE_IDR;
                    let i_prev_fn = ctx.pLastDecPicInfo.iPrevFrameNum;
                    let wrap = (1i32 << uiLog2MaxFrameNum.clamp(4, 16)) - 1;
                    if !kb_idr_flag
                        && pSh.iFrameNum != i_prev_fn
                        && pSh.iFrameNum != ((i_prev_fn + 1) & wrap)
                    {
                        WelsLog(
                            ctx.sLogCtx,
                            WELS_LOG_WARNING,
                            "referencing pictures lost due frame gaps exist",
                        );
                        all_ref_complete_dispatch = false;
                        ctx.iErrorCode |= dsRefLost;
                        if ctx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                            need_drain_and_inline = true;
                            break;
                        }
                    }
                }

                if hdr_ext.uiDependencyId == (target_dq_id & 0x7F) >> 4
                    && hdr_ext.uiQualityId == BASE_QUALITY_ID
                {
                    let ref_ret = InitRefPicList(
                        ctx,
                        Some(&pSh),
                        Some(&pSh.pRefPicListReordering),
                        hdr_ext.uiQualityId,
                        pSh.iPicOrderCnt,
                    );
                    if ref_ret != ERR_NONE {
                        if ref_ret == ERR_INFO_REF_COUNT_OVERFLOW
                            || ref_ret == ERR_INFO_OUT_OF_MEMORY
                        {
                            if !self.in_flight.is_empty() {
                                need_retry_after_retire = true;
                                break;
                            }
                            pic_writer.abort();
                            drop(entry);
                            self.recycle_slice_jobs(slices);
                            ctx.iErrorCode |= dsOutOfMemory;
                            if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt)
                            {
                                self.recycle_au_pair(old_raw, old_au);
                            }
                            return MtCallOutcome {
                                error_code: dsOutOfMemory,
                                fatal_reset: Some(dsOutOfMemory),
                            };
                        }
                        ctx.bRPLRError = true;
                        all_ref_complete_dispatch = false;
                        HandleReferenceLost(ctx);
                        if ctx.sLogCtx.is_enabled(WELS_LOG_DEBUG) {
                            WelsLog(
                                ctx.sLogCtx,
                                WELS_LOG_DEBUG,
                                &format!(
                                    "reference picture introduced by this frame is lost during transmission! uiTId: {}",
                                    hdr_ext.uiTemporalId
                                ),
                            );
                        }
                        if ctx.pParam.eEcActiveIdc == ERROR_CON_DISABLE {
                            need_drain_and_inline = true;
                            break;
                        }
                    }
                }

                let ref_pics_ok = check_ref_pics(&ctx.sRefPic, pSh.eSliceType);
                let mut bindings = SliceRefBindings::from_dpb_lists_with_tags(
                    &ctx.sRefPic.pRefList,
                    ctx.sRefPic.uiRefCount,
                    pSh.uiRefCount,
                    pSh.eSliceType,
                    ref_pics_ok,
                    &mut frame_ref_tags,
                );
                // Already-retired failed DPB entries have `is_complete == false`,
                // so clean streams skip atomic `is_failed()` loads completely;
                // still-in-flight failures are caught via `retired_failed_ids` at retirement.
                if !bound_ref_failed_dispatch && !bindings.all_active_complete {
                    'check_failed: for list in 0..bindings.active_counts.len() {
                        for i in 0..(bindings.active_counts[list] as usize) {
                            if ctx.sRefPic.pRefList[list][i]
                                .as_ref()
                                .is_some_and(|e| e.pic.is_failed())
                            {
                                bound_ref_failed_dispatch = true;
                                break 'check_failed;
                            }
                        }
                    }
                }
                bindings.rplr_error = ctx.bRPLRError;
                if hdr_ext.uiQualityId == BASE_QUALITY_ID {
                    bindings.use_weighted_pred = pps.bWeightedPredFlag;
                    bindings.use_weighted_bipred = pps.uiWeightedBipredIdc != 0;
                    if pps.bWeightedPredFlag || pps.uiWeightedBipredIdc != 0 {
                        bindings.pred_weight_table = Some(pSh.sPredWeightTable);
                    }
                    if pSh.eSliceType == crate::decoder::slice::EWelsSliceType::B_SLICE {
                        // ITU-T H.264 8.4.3: implicit weights index modified
                        // RefPicList0/1 (post-RPLR, clause 8.2.4.3), after `InitRefPicList`.
                        create_implicit_weight_table(
                            &ctx.sRefPic,
                            pps.uiWeightedBipredIdc,
                            &pSh,
                            &mut bindings,
                        );
                    }
                }
                if pSh.eSliceType == crate::decoder::slice::EWelsSliceType::B_SLICE {
                    prepare_b_slice_direct_tables(ctx, &pSh, &mut bindings);
                }

                last_nal_hdr_ext = hdr_ext;
                last_slice_header = pSh;
                if hdr_ext.uiQualityId == BASE_QUALITY_ID {
                    last_marking = pSh.sRefMarking;
                }
                last_sps_ref = pSh.sps_ref;

                slices.push(SliceJob {
                    nal_header_ext: hdr_ext,
                    slice_header_ext: pShExt,
                    bits_read: nal.sNalData.sVclNal.sSliceBitsRead,
                    sps,
                    pps,
                    param_set_generation: ctx.sSpsPpsCtx.uiParamSetGeneration,
                    refs: bindings,
                    need_reconstruct: b_reconstruct,
                    layer_dq_id: hdr_ext.uiLayerDqId,
                    sps_ref: pSh.sps_ref,
                });
            }

            if need_retry_after_retire {
                pic_writer.abort();
                drop(entry);
                self.recycle_slice_jobs(slices);
                rollback_dispatch(ctx, ckpt, saved_au_counters);
                let retire_out = self.retire_oldest(ctx, true);
                total_err |= retire_out.error_code;
                if let Some(fatal) = retire_out.fatal_reset {
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    return MtCallOutcome {
                        error_code: total_err,
                        fatal_reset: Some(fatal),
                    };
                }
                continue;
            }

            if need_drain_and_inline
                || slices.is_empty()
                || last_nal_hdr_ext.uiLayerDqId != target_dq_id
            {
                pic_writer.abort();
                drop(entry);
                self.recycle_slice_jobs(slices);
                rollback_dispatch(ctx, ckpt, saved_au_counters);
                let drain_out = self.drain_all_in_flight(ctx, true);
                total_err |= drain_out.error_code;
                if let Some(fatal) = drain_out.fatal_reset {
                    if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                        self.recycle_au_pair(old_raw, old_au);
                    }
                    return MtCallOutcome {
                        error_code: total_err,
                        fatal_reset: Some(fatal),
                    };
                }
                let inline_out = self.run_current_au_inline(
                    ctx,
                    au_initial_error,
                    cur_nal_head,
                    keep_inline_partial_open,
                );
                total_err |= inline_out.error_code;
                if let Ok((old_raw, old_au)) = self.take_ctx_au_pair(ctx, trailing_opt) {
                    self.recycle_au_pair(old_raw, old_au);
                }
                ctx.iErrorCode = dsErrorFree;
                return MtCallOutcome {
                    error_code: total_err,
                    fatal_reset: inline_out.fatal_reset,
                };
            }

            // Capture dispatch-order frame state before retiring/rotating buffers.
            let captured_new_seq_begin = ctx.bNewSeqBegin;
            if captured_new_seq_begin {
                if let Some(crop) = sps_of(&ctx.sSpsPpsCtx, last_sps_ref).map(|s| s.sFrameCrop) {
                    ctx.sFrameCrop = crop;
                }
                // Clear speculatively so subsequent inter frames decode in parallel;
                // retirement sets `bParamSetsLostFlag` again if this IDR fails.
                ctx.bParamSetsLostFlag = false;
            }
            let frame_crop = ctx.sFrameCrop;
            let frame_avc_based = ctx.sSpsPpsCtx.bAvcBasedFlag;
            let cur_seq_max_w = ctx.iCurSeqIntervalMaxPicWidth;
            let param_set_generation = ctx.sSpsPpsCtx.uiParamSetGeneration;

            entry.timestamp = last_ts;
            entry.frame_num = last_frame_num;
            entry.frame_poc = ctx.pLastDecPicInfo.iCurFramePoc;
            entry.idr_flag = last_nal_hdr_ext.bIdrFlag;
            entry.is_complete = all_ref_complete_dispatch;

            let ec = capture_ec_snapshot(ctx, entry.frame_poc, entry.idr_flag, true);
            let is_ref_pic = ctx.uiNalRefIdc > 0;
            ctx.bUsedAsRef = is_ref_pic;

            let mark_err = match finish_decoded_frame_tail(
                ctx,
                &mut entry,
                is_ref_pic,
                &last_marking,
                &last_nal_hdr_ext,
                last_sps_ref,
                last_frame_num,
                false,
                true,
                None,
            ) {
                Ok(()) => ERR_NONE,
                Err(e) => e,
            };
            let dispatch_initial_err = ctx.iErrorCode
                | if mark_err != ERR_NONE {
                    dsBitstreamError
                } else {
                    0
                };

            ctx.pLastDecPicInfo.sLastNalHdrExt = last_nal_hdr_ext;
            ctx.pLastDecPicInfo.sLastSliceHeader = last_slice_header;
            let dpb_snapshot = capture_frame_dpb_snapshot(ctx);
            ctx.slice_hdr_nal = None;
            ctx.bAuReadyFlag = false;
            ctx.iTotalNumMbRec = 0;

            let Ok((frame_raw_data, frame_au)) = self.take_ctx_au_pair(ctx, trailing_opt.take())
            else {
                pic_writer.abort();
                drop(entry);
                self.recycle_slice_jobs(slices);
                return MtCallOutcome {
                    error_code: total_err | dsOutOfMemory,
                    fatal_reset: Some(dsOutOfMemory),
                };
            };

            DecodeFinishUpdate(ctx);
            ctx.iErrorCode = dsErrorFree;

            let pic_mb_dims = pic_writer.pic().mb_dims();
            let allow_progressive_publish =
                FrameJob::slices_allow_progressive_publish(&slices, ec.ec_mode)
                    && slices.iter().all(|s| {
                        let sh = &s.slice_header_ext.sSliceHeader;
                        sh.iMbWidth as usize == pic_mb_dims.mb_width()
                            && sh.iMbHeight as usize == pic_mb_dims.mb_height()
                    });
            let slot_idx = self
                .free_slots
                .pop()
                .expect("free_slots must have at least one slot before submit");

            let job = FrameJob {
                frame_id,
                pic_writer,
                raw_data: frame_raw_data,
                slices,
                is_ref_pic,
                allow_progressive_publish,
                ec,
                avc_based_flag: frame_avc_based,
                cur_seq_interval_max_pic_width: cur_seq_max_w,
                instant_dec_flag: was_instant_dispatched,
                parse_only: ctx.pParam.bParseOnly,
                mb_width: mb_w,
                mb_height: mb_h,
            };
            self.pool.submit(slot_idx, job);

            self.in_flight.push_back(InFlightFrame {
                slot_idx,
                frame_id,
                entry,
                checkpoint: was_instant_dispatched.then_some(ckpt),
                access_unit: frame_au,
                cur_nal_head,
                ui_time_stamp,
                b_new_seq_begin: pre_b_new_seq_begin,
                resolved_new_seq_begin: captured_new_seq_begin,
                frame_crop,
                mb_w,
                mb_h,
                idr_flag: last_nal_hdr_ext.bIdrFlag,
                dpb_snapshot,
                bound_ref_ids: frame_ref_tags,
                bound_ref_failed_dispatch,
                all_ref_complete_dispatch,
                initial_error_code: dispatch_initial_err,
                was_instant_dispatched,
                closed_by_next_au: false,
                param_set_generation,
                param_sets_lost_after_dispatch: false,
                last_nal_hdr_ext,
                last_slice_header,
            });

            if self.free_slots.is_empty() || self.in_flight.len() >= self.pool.num_threads() {
                let retire_out = self.retire_oldest(ctx, true);
                total_err |= retire_out.error_code;
                if let Some(fatal) = retire_out.fatal_reset {
                    return MtCallOutcome {
                        error_code: total_err,
                        fatal_reset: Some(fatal),
                    };
                }
            }

            return MtCallOutcome {
                error_code: total_err,
                fatal_reset: None,
            };
        }
    }

    fn commit_inline_output(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        nal_head: SNalUnitHeader,
        dst_info: &mut SBufferInfo,
        allow_direct_trace: bool,
    ) -> MtCallOutcome {
        let stored_snap = ctx.last_frame_dpb_snapshot.take();
        let pic = if dst_info.iBufferStatus == 1 {
            ctx.last_output_pic
                .as_ref()
                .map(|h| h.pic.clone())
                .or_else(|| {
                    ctx.pLastDecPicInfo
                        .pPreviousDecodedPictureInDpb
                        .as_ref()
                        .map(|e| e.pic.clone())
                })
        } else {
            None
        };

        let fatal = self.apply_frontend_error_side_effects(ctx, nal_head.eNalUnitType, dst_info);
        self.retired_param_sets_lost = ctx.bParamSetsLostFlag;
        if let Some(code) = fatal {
            ctx.last_output_pic = None;
            if !allow_direct_trace {
                self.deferred_error_code |= code;
                self.deferred_fatal_reset = Some(code);
            }
            return MtCallOutcome {
                error_code: code,
                fatal_reset: Some(code),
            };
        }
        if ctx.iErrorCode != 0 || dst_info.iBufferStatus == 1 {
            if allow_direct_trace {
                OutputStatisticsLog(ctx);
            } else {
                self.deferred_stats_log = true;
            }
        }
        debug_assert!(
            dst_info.iBufferStatus != 1
                || stored_snap.is_some()
                || active_sps(&ctx.sSpsPpsCtx, ctx.active_sps).is_none(),
            "expected pre-WriteBackActiveParameters DPB snapshot when inline output is ready"
        );
        let snap = stored_snap.or_else(|| capture_frame_dpb_snapshot(ctx));
        if dst_info.iBufferStatus == 1 {
            if let (Some(pic), Some(snap)) = (pic, snap) {
                let buf_info = SBufferedBufferInfo::from_buffer_info(dst_info);
                ctx.reorder_queue
                    .push_frame(pic, buf_info, snap.frame_poc, &snap);
            }
        } else if let Some(snap) = snap
            && (snap.has_mmco5 || snap.no_output_of_prior_pics)
        {
            ctx.reorder_queue.apply_dropped_frame_signals(&snap);
        }
        ctx.last_output_pic = None;
        let call_err = ctx.iErrorCode;
        ctx.iErrorCode = dsErrorFree;
        if !allow_direct_trace {
            self.deferred_error_code |= call_err;
        }
        MtCallOutcome {
            error_code: call_err,
            fatal_reset: None,
        }
    }

    fn close_inline_partial(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        allow_direct_trace: bool,
    ) -> MtCallOutcome {
        if ctx.inline_partial.is_none() {
            return MtCallOutcome::default();
        }
        if ctx.iTotalNumMbRec == 0 {
            ctx.inline_partial = None;
            return MtCallOutcome::default();
        }
        ctx.iErrorCode = dsErrorFree;
        ctx.last_frame_dpb_snapshot = None;
        let mut pp_dst = [std::ptr::null(); 3];
        let mut dst_info = SBufferInfo::default();
        dst_info.uiInBsTimeStamp = self.inline_partial_ts;
        let _ = finish_inline_partial_pic(ctx, &mut pp_dst, &mut dst_info);
        DecodeFinishUpdate(ctx);
        ctx.bInstantDecFlag = false;
        ctx.inline_partial = None;
        ctx.iTotalNumMbRec = 0;
        let nal_head = self.inline_partial_nal_head;
        self.commit_inline_output(ctx, nal_head, &mut dst_info, allow_direct_trace)
    }

    fn run_current_au_inline(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        au_initial_error: i32,
        nal_head: SNalUnitHeader,
        keep_partial_open: bool,
    ) -> MtCallOutcome {
        ctx.iErrorCode = au_initial_error;
        ctx.last_frame_dpb_snapshot = None;
        ctx.bInstantDecFlag = keep_partial_open;
        let mut pp_dst = [std::ptr::null(); 3];
        let mut dst_info = SBufferInfo::default();
        dst_info.uiInBsTimeStamp = ctx.uiTimeStamp;
        let cu_ret = ConstructAccessUnit(ctx, &mut pp_dst, &mut dst_info);
        if cu_ret == ERR_INFO_OUT_OF_MEMORY {
            ctx.iErrorCode |= dsOutOfMemory;
        }
        if keep_partial_open
            && ctx.inline_partial.is_some()
            && ctx.iTotalNumMbRec != 0
            && dst_info.iBufferStatus == 0
        {
            ctx.bInstantDecFlag = false;
            self.inline_partial_nal_head = nal_head;
            self.inline_partial_ts = ctx.uiTimeStamp;
            let fatal = self.apply_frontend_error_side_effects(
                ctx,
                nal_head.eNalUnitType,
                &mut dst_info,
            );
            self.retired_param_sets_lost = ctx.bParamSetsLostFlag;
            if let Some(code) = fatal {
                ctx.inline_partial = None;
                ctx.iTotalNumMbRec = 0;
                ctx.last_output_pic = None;
                return MtCallOutcome {
                    error_code: code,
                    fatal_reset: Some(code),
                };
            }
            if ctx.iErrorCode != 0 {
                OutputStatisticsLog(ctx);
            }
            ctx.last_output_pic = None;
            let call_err = ctx.iErrorCode;
            ctx.iErrorCode = dsErrorFree;
            return MtCallOutcome {
                error_code: call_err,
                fatal_reset: None,
            };
        }
        if ctx.inline_partial.is_some() && ctx.iTotalNumMbRec != 0 {
            let _ = finish_inline_partial_pic(ctx, &mut pp_dst, &mut dst_info);
        }
        DecodeFinishUpdate(ctx);
        ctx.bInstantDecFlag = false;
        ctx.inline_partial = None;
        ctx.iTotalNumMbRec = 0;
        self.commit_inline_output(ctx, nal_head, &mut dst_info, true)
    }

    /// Checks whether the newly parsed VCL NAL in `ctx.access_unit` belongs to
    /// the previously instant-dispatched frame `in_flight.back()`, retiring a
    /// complete `back` or rolling back and merging an incomplete `back` if so.
    ///
    /// Returns `(merged_into_ctx, outcome)`.
    fn try_merge_split_au(&mut self, ctx: &mut SWelsDecoderContext) -> (bool, MtCallOutcome) {
        let Some(avail) = ctx.access_unit.as_deref().map(|au| au.uiAvailUnitsNum) else {
            return (false, MtCallOutcome::default());
        };
        if avail != 1 {
            return (false, MtCallOutcome::default());
        }
        let Some(back) = self.in_flight.back() else {
            return (false, MtCallOutcome::default());
        };
        if !back.was_instant_dispatched || back.closed_by_next_au {
            return (false, MtCallOutcome::default());
        }
        let Some(cur_nal) = ctx
            .access_unit
            .as_deref()
            .and_then(|au| au.node(0))
            .copied()
        else {
            return (
                false,
                MtCallOutcome {
                    error_code: dsOutOfMemory,
                    fatal_reset: Some(dsOutOfMemory),
                },
            );
        };
        let cur_sh = &cur_nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
        let is_boundary = back.param_set_generation != ctx.sSpsPpsCtx.uiParamSetGeneration
            || cur_sh.iMbWidth != back.last_slice_header.iMbWidth
            || cur_sh.iMbHeight != back.last_slice_header.iMbHeight
            || CheckAccessUnitBoundaryExt(
                sps_of(&ctx.sSpsPpsCtx, cur_sh.sps_ref),
                &back.last_nal_hdr_ext,
                &cur_nal.sNalHeaderExt,
                &back.last_slice_header,
                cur_sh,
            );
        if is_boundary {
            if let Some(back_mut) = self.in_flight.back_mut() {
                back_mut.closed_by_next_au = true;
                back_mut.checkpoint = None;
            }
            return (false, MtCallOutcome::default());
        }
        if back.access_unit.uiAvailUnitsNum as usize >= MAX_SPLIT_AU_MERGE_NALS {
            if let Some(back_mut) = self.in_flight.back_mut() {
                back_mut.closed_by_next_au = true;
                back_mut.checkpoint = None;
            }
            self.pending_au_error_code |= dsBitstreamError;
            return (false, MtCallOutcome::default());
        }

        // Same-header candidate across instant-dispatched calls: inspect `back`'s
        // completion first so an already-complete picture (such as consecutive
        // IDRs with `idr_pic_id == 0`) retires cleanly instead of being dropped.
        let back = self.in_flight.pop_back().unwrap();
        let outcome = self.pool.take_result(back.slot_idx);
        self.release_slot(back.slot_idx);

        if let WorkerOutcome::Done(ref res) = outcome
            && res.total_mb_rec == back.mb_w.saturating_mul(back.mb_h) as i32
            && res.ret == ERR_NONE
            && !res.slice_recon_damaged
            && !res.ec_ran
        {
            let mut out = self.drain_all_in_flight(ctx, true);
            if out.fatal_reset.is_some() {
                if let WorkerOutcome::Done(res) = outcome {
                    self.recycle_slice_jobs(res.slice_jobs_recycle);
                    self.recycle_au_pair(res.raw_data, back.access_unit);
                }
                return (false, out);
            }
            if back.resolved_new_seq_begin && !back.param_sets_lost_after_dispatch {
                ctx.bParamSetsLostFlag = false;
            }
            let step = self.retire_taken_frame(ctx, back, outcome, true);
            out.error_code |= step.error_code;
            out.fatal_reset = out.fatal_reset.or(step.fatal_reset);
            return (false, out);
        }

        drop(back.entry);
        let back_raw = match outcome {
            WorkerOutcome::Done(res) => {
                self.recycle_slice_jobs(res.slice_jobs_recycle);
                res.raw_data
            }
            WorkerOutcome::Panicked => {
                drop(back.access_unit);
                let saved_next_new_seq = ctx.bNextNewSeqBegin;
                let saved_cur_nal_head = ctx.sCurNalHead;
                let saved_ui_time_stamp = ctx.uiTimeStamp;
                if let Some(ckpt) = back.checkpoint {
                    restore_frontend_checkpoint(ctx, ckpt);
                }
                ctx.sCurNalHead = saved_cur_nal_head;
                ctx.uiTimeStamp = saved_ui_time_stamp;
                ctx.bNewSeqBegin = ctx.bNewSeqBegin || back.b_new_seq_begin;
                ctx.bNextNewSeqBegin = saved_next_new_seq;
                ctx.bAuReadyFlag = false;
                self.pending_au_error_code |= back.initial_error_code | dsBitstreamError;
                return (false, MtCallOutcome::default());
            }
        };

        let saved_next_new_seq = ctx.bNextNewSeqBegin;
        let saved_cur_nal_head = ctx.sCurNalHead;
        let saved_ui_time_stamp = ctx.uiTimeStamp;
        if let Some(ckpt) = back.checkpoint {
            restore_frontend_checkpoint(ctx, ckpt);
        }
        ctx.sCurNalHead = saved_cur_nal_head;
        ctx.uiTimeStamp = saved_ui_time_stamp;
        ctx.bNewSeqBegin = ctx.bNewSeqBegin || back.b_new_seq_begin;
        ctx.bNextNewSeqBegin = saved_next_new_seq;
        ctx.bAuReadyFlag = false;

        let mut merged_raw = back_raw;
        let mut merged_au = back.access_unit;
        merged_au.uiStartPos = 0;
        if merged_au.uiAvailUnitsNum > 0 {
            merged_au.uiEndPos = merged_au.uiAvailUnitsNum - 1;
        }
        let mut merged_cur = cur_nal;
        if copy_nal_rbsp_into(&ctx.sRawData, &mut merged_raw, &mut merged_cur).is_err()
            || append_nal_to_au(&mut merged_au, &merged_cur).is_err()
        {
            return (
                false,
                MtCallOutcome {
                    error_code: dsOutOfMemory,
                    fatal_reset: Some(dsOutOfMemory),
                },
            );
        }
        merged_au.uiEndPos = merged_au.uiAvailUnitsNum - 1;

        let Ok((discard_raw, discard_au)) =
            self.take_ctx_au_pair(ctx, Some((merged_raw, merged_au)))
        else {
            return (
                false,
                MtCallOutcome {
                    error_code: dsOutOfMemory,
                    fatal_reset: Some(dsOutOfMemory),
                },
            );
        };
        self.recycle_au_pair(discard_raw, discard_au);
        self.pending_au_error_code |= back.initial_error_code;
        (true, MtCallOutcome::default())
    }

    /// Demuxes `src` Annex-B NAL units, dispatches completed AUs to worker threads,
    /// handles split-AU merges and EOS drains, and returns accumulated call error state.
    pub fn mt_decode_bs(
        &mut self,
        ctx: &mut SWelsDecoderContext,
        src: Option<&[u8]>,
        finalize_au: bool,
        is_eos: bool,
    ) -> MtCallOutcome {
        let mut out = MtCallOutcome::default();

        if let Some(input_slice) = src
            && !input_slice.is_empty()
        {
            ctx.bEndOfStreamFlag = false;
            let units = split_annexb_units(input_slice);
            if units.is_empty() {
                ctx.iErrorCode = dsBitstreamError;
                let mut dst_info = SBufferInfo::default();
                let nal_type = ctx.sCurNalHead.eNalUnitType;
                let fatal = self.apply_frontend_error_side_effects(ctx, nal_type, &mut dst_info);
                if fatal.is_none() {
                    OutputStatisticsLog(ctx);
                }
                return MtCallOutcome {
                    error_code: fatal.unwrap_or(dsBitstreamError),
                    fatal_reset: fatal,
                };
            }

            let fifo_before = ctx.reorder_queue.fifo_len();
            let fifo_cap = fifo_before.max(1);
            let mut aus_dispatched_in_call = 0usize;
            let mut in_call_err = 0i32;

            for unit in units {
                if !au_has_nals(ctx) {
                    ctx.sRawData.rewind();
                }
                let prev_raw_cur = ctx.sRawData.cur();
                let prev_au_avail = ctx
                    .access_unit
                    .as_deref()
                    .map_or(0, |au| au.uiAvailUnitsNum);

                let payload_slice = if unit.starts_with(&[0, 0, 0, 1]) {
                    &unit[4..]
                } else if unit.starts_with(&[0, 0, 1]) {
                    &unit[3..]
                } else {
                    unit
                };
                let src_nal = if unit.starts_with(&[0, 0, 0, 1]) {
                    &unit[1..]
                } else {
                    unit
                };

                let need_bytes = payload_slice.len() + RESERVED_NAL_BYTES;
                if ctx
                    .sRawData
                    .ensure_remaining_single_au(need_bytes, MAX_AU_RAW_BYTES)
                    .is_err()
                {
                    out.error_code |= dsOutOfMemory;
                    out.fatal_reset = Some(dsOutOfMemory);
                    return out;
                }
                let (payload_start, payload_len) = ctx.sRawData.append_ebsp_stripped(payload_slice);
                ctx.sRawData.zero_reserved();

                ctx.iErrorCode = dsErrorFree;
                let ps_lost_before_unit = ctx.bParamSetsLostFlag;
                let mut consumed_bytes = 0i32;
                let mut nal_header = SNalUnitHeader::default();
                let p_payload = ParseNalHeader(
                    ctx,
                    &mut nal_header,
                    payload_start,
                    payload_len as i32,
                    src_nal,
                    &mut consumed_bytes,
                );
                if (ctx.iErrorCode & dsOutOfMemory) != 0
                    || (!ctx.bAuReadyFlag
                        && ctx
                            .access_unit
                            .as_deref()
                            .is_some_and(|au| au.uiAvailUnitsNum > MAX_AU_NALS))
                {
                    out.error_code |= dsOutOfMemory;
                    out.fatal_reset = Some(dsOutOfMemory);
                    return out;
                }

                let mut dispatched_this_unit = false;
                let mut merged_this_unit = false;

                if let Some(nal_start) = p_payload {
                    let nal_type = nal_header.eNalUnitType;
                    if IS_PARAM_SETS_NALS(nal_type) {
                        ParseNonVclNal(
                            ctx,
                            nal_start,
                            (payload_len as i32) - consumed_bytes,
                            src_nal,
                        );
                    }
                    if !ps_lost_before_unit && ctx.bParamSetsLostFlag {
                        self.note_frontend_param_sets_lost();
                    }
                    let unit_err = ctx.iErrorCode;
                    if unit_err != 0 {
                        out.error_code |= unit_err;
                    }

                    if IS_VCL_NAL(ctx.sCurNalHead.eNalUnitType, 1) {
                        if ctx.inline_partial.is_some()
                            && ctx.iTotalNumMbRec != 0
                            && !ctx.bAuReadyFlag
                            && let Some(au) = ctx.access_unit.as_deref()
                            && au.uiAvailUnitsNum == 1
                            && let Some(nal) = au.node(0)
                        {
                            let sh = &nal.sNalData.sVclNal.sSliceHeaderExt.sSliceHeader;
                            if CheckAccessUnitBoundaryExt(
                                sps_of(&ctx.sSpsPpsCtx, sh.sps_ref),
                                &ctx.pLastDecPicInfo.sLastNalHdrExt,
                                &nal.sNalHeaderExt,
                                &ctx.pLastDecPicInfo.sLastSliceHeader,
                                sh,
                            ) {
                                let close_out = self.close_inline_partial(ctx, true);
                                out.error_code |= close_out.error_code;
                                if let Some(fatal) = close_out.fatal_reset {
                                    out.fatal_reset = Some(fatal);
                                    return out;
                                }
                            }
                        }

                        let (merged, merge_out) = self.try_merge_split_au(ctx);
                        merged_this_unit = merged;
                        out.error_code |= merge_out.error_code;
                        if let Some(fatal) = merge_out.fatal_reset {
                            out.fatal_reset = Some(fatal);
                            return out;
                        }
                        if ctx.bAuReadyFlag && au_has_nals(ctx) {
                            let au_err = self.pending_au_error_code | in_call_err;
                            self.pending_au_error_code = unit_err;
                            in_call_err = 0;
                            let step = self.dispatch_completed_au(ctx, au_err, false, false);
                            dispatched_this_unit = true;
                            out.error_code |= step.error_code;
                            if let Some(fatal) = step.fatal_reset {
                                out.fatal_reset = Some(fatal);
                                return out;
                            }
                            aus_dispatched_in_call += 1;
                            if aus_dispatched_in_call > 1 {
                                ctx.reorder_queue.evict_oldest_fifo_above(fifo_cap);
                            }
                        } else if unit_err != 0 {
                            if au_has_nals(ctx) {
                                self.pending_au_error_code |= unit_err;
                            } else {
                                in_call_err |= unit_err;
                            }
                        }
                    } else {
                        if unit_err != 0 {
                            in_call_err |= unit_err;
                        }
                        let closes_split = matches!(
                            nal_type,
                            NAL_UNIT_AU_DELIMITER
                                | NAL_UNIT_SEI
                                | NAL_UNIT_SPS
                                | NAL_UNIT_SUBSET_SPS
                                | NAL_UNIT_PPS
                                | EWelsNalUnitType::NAL_UNIT_END_OF_SEQ
                                | EWelsNalUnitType::NAL_UNIT_END_OF_STR
                        );
                        if closes_split && let Some(back_mut) = self.in_flight.back_mut() {
                            back_mut.closed_by_next_au = true;
                            back_mut.checkpoint = None;
                        }
                        let boundary =
                            if nal_type == NAL_UNIT_AU_DELIMITER || nal_type == NAL_UNIT_SEI {
                                true
                            } else if nal_type == NAL_UNIT_SPS {
                                (ctx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SPS) != 0
                            } else if nal_type == NAL_UNIT_SUBSET_SPS {
                                (ctx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_SUBSETSPS) != 0
                            } else if nal_type == NAL_UNIT_PPS {
                                (ctx.sSpsPpsCtx.iOverwriteFlags & OVERWRITE_PPS) != 0
                            } else {
                                false
                            };
                        if boundary && au_has_nals(ctx) {
                            if let Some(au) = cur_au(&mut ctx.access_unit)
                                && !ctx.bAuReadyFlag
                            {
                                au.uiEndPos = au.uiAvailUnitsNum - 1;
                                ctx.bAuReadyFlag = true;
                            }
                            let au_err = self.pending_au_error_code | in_call_err;
                            self.pending_au_error_code = 0;
                            in_call_err = 0;
                            let step = self.dispatch_completed_au(ctx, au_err, false, false);
                            dispatched_this_unit = true;
                            out.error_code |= step.error_code;
                            if let Some(fatal) = step.fatal_reset {
                                out.fatal_reset = Some(fatal);
                                return out;
                            }
                            aus_dispatched_in_call += 1;
                            if aus_dispatched_in_call > 1 {
                                ctx.reorder_queue.evict_oldest_fifo_above(fifo_cap);
                            }
                        } else if (boundary || closes_split)
                            && !au_has_nals(ctx)
                            && ctx.inline_partial.is_some()
                        {
                            let close_out = self.close_inline_partial(ctx, true);
                            out.error_code |= close_out.error_code;
                            if let Some(fatal) = close_out.fatal_reset {
                                out.fatal_reset = Some(fatal);
                                return out;
                            }
                        }
                    }
                } else {
                    if !ps_lost_before_unit && ctx.bParamSetsLostFlag {
                        self.note_frontend_param_sets_lost();
                    }
                    let unit_err = ctx.iErrorCode;
                    in_call_err |= unit_err;
                    out.error_code |= unit_err;
                    if ctx.bAuReadyFlag && au_has_nals(ctx) {
                        // `discard_nal_and_close_au` closed a multi-slice AU under
                        // `ERROR_CON_DISABLE`; dispatch it with the failure bit.
                        let au_err = self.pending_au_error_code | in_call_err;
                        self.pending_au_error_code = 0;
                        in_call_err = 0;
                        let step = self.dispatch_completed_au(ctx, au_err, false, false);
                        dispatched_this_unit = true;
                        out.error_code |= step.error_code;
                        if let Some(fatal) = step.fatal_reset {
                            out.fatal_reset = Some(fatal);
                            return out;
                        }
                        aus_dispatched_in_call += 1;
                        if aus_dispatched_in_call > 1 {
                            ctx.reorder_queue.evict_oldest_fifo_above(fifo_cap);
                        }
                    }
                }

                if !dispatched_this_unit && !merged_this_unit {
                    let cur_au_avail = ctx
                        .access_unit
                        .as_deref()
                        .map_or(0, |au| au.uiAvailUnitsNum);
                    if cur_au_avail == 0 {
                        ctx.sRawData.rewind();
                    } else if cur_au_avail <= prev_au_avail {
                        ctx.sRawData.rewind_to(prev_raw_cur);
                    }
                }

                if !dispatched_this_unit {
                    DecodeFinishUpdate(ctx);
                }
            }

            if finalize_au && au_has_nals(ctx) {
                if let Some(au) = cur_au(&mut ctx.access_unit) {
                    au.uiEndPos = au.uiAvailUnitsNum - 1;
                }
                ctx.bAuReadyFlag = true;
                let au_err = std::mem::take(&mut self.pending_au_error_code) | in_call_err;
                in_call_err = 0;
                let step = self.dispatch_completed_au(ctx, au_err, true, !is_eos);
                out.error_code |= step.error_code;
                if let Some(fatal) = step.fatal_reset {
                    out.fatal_reset = Some(fatal);
                    return out;
                }
                aus_dispatched_in_call += 1;
                if aus_dispatched_in_call > 1 {
                    ctx.reorder_queue.evict_oldest_fifo_above(fifo_cap);
                }
            }

            if in_call_err != 0 {
                let mut dst_info = SBufferInfo::default();
                ctx.iErrorCode = in_call_err;
                let fatal = self.apply_frontend_error_side_effects(
                    ctx,
                    ctx.sCurNalHead.eNalUnitType,
                    &mut dst_info,
                );
                if let Some(code) = fatal {
                    out.error_code |= code;
                    out.fatal_reset = Some(code);
                    return out;
                }
                OutputStatisticsLog(ctx);
            }
        } else if (finalize_au || is_eos) && au_has_nals(ctx) {
            if let Some(au) = cur_au(&mut ctx.access_unit) {
                au.uiEndPos = au.uiAvailUnitsNum - 1;
            }
            ctx.bAuReadyFlag = true;
            let au_err = std::mem::take(&mut self.pending_au_error_code);
            let step = self.dispatch_completed_au(ctx, au_err, true, !is_eos);
            out.error_code |= step.error_code;
            if let Some(fatal) = step.fatal_reset {
                out.fatal_reset = Some(fatal);
                return out;
            }
        }

        if src.is_none() && is_eos && self.has_pending_work(ctx) {
            let drain_out = self.drain_all(ctx, true);
            out.error_code |= drain_out.error_code;
            if let Some(fatal) = drain_out.fatal_reset {
                out.fatal_reset = Some(fatal);
            }
        }

        ctx.iErrorCode = out.error_code;
        out
    }
}

#[cfg(test)]
mod miri_tests {
    use super::*;
    use crate::decoder::progressive_pic::ProgressivePic;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Duration;

    fn assert_send<T: Send>() {}

    #[test]
    fn send_bounds() {
        assert_send::<DecoderThreadPool>();
        assert_send::<MtPipeline>();
        assert_send::<WorkerOutcome>();
    }

    #[test]
    fn clamp_requested_threads_respects_bounds() {
        let cap = GetCPUCount().clamp(1, MAX_DECODER_THREADS);
        assert_eq!(clamp_requested_threads(-10), 0);
        assert_eq!(clamp_requested_threads(0), 0);
        assert_eq!(clamp_requested_threads(1), 1);
        assert_eq!(clamp_requested_threads(2), 2.min(cap));
        assert_eq!(clamp_requested_threads(64), cap);
        assert!(clamp_requested_threads(64) <= MAX_DECODER_THREADS);
    }

    #[test]
    fn pool_executes_jobs_in_parallel_and_recycles_slots() {
        let pool = DecoderThreadPool::try_new(4).expect("spawn pool");
        let counter = Arc::new(AtomicUsize::new(0));
        for round in 0..5 {
            for slot in 0..4 {
                let c = Arc::clone(&counter);
                pool.submit_hook_for_test(slot, move || {
                    c.fetch_add(1, Ordering::Relaxed);
                });
            }
            for slot in 0..4 {
                assert!(matches!(pool.take_result(slot), WorkerOutcome::Done(_)));
            }
            assert_eq!(counter.load(Ordering::Relaxed), (round + 1) * 4);
        }
    }

    #[test]
    fn pool_drop_with_in_flight_dependency_chain_does_not_deadlock() {
        let mut pic0 = ProgressivePic::try_new(16, 16).expect("pic0");
        let (pw0, pr0) = ProgressivePic::open(&mut pic0, 1, false).expect("open");
        let reader_for_w1 = pr0.to_job_reader();

        let started0 = Arc::new(AtomicBool::new(false));
        let started1 = Arc::new(AtomicBool::new(false));
        let finished1 = Arc::new(AtomicBool::new(false));
        let started0_w = Arc::clone(&started0);
        let started1_w = Arc::clone(&started1);
        let finished1_w = Arc::clone(&finished1);

        let pool = DecoderThreadPool::try_new(2).expect("spawn 2T pool");
        // Worker 0 starts, sleeps briefly, then drops `pw0` without calling finish() -> failed=true.
        pool.submit_hook_for_test(0, move || {
            started0_w.store(true, Ordering::Release);
            thread::sleep(Duration::from_millis(10));
            drop(pw0);
        });
        // Worker 1 waits on row 1 from Worker 0's pic -> must wake cleanly on `RefFailed` when dropped.
        pool.submit_hook_for_test(1, move || {
            started1_w.store(true, Ordering::Release);
            let res = reader_for_w1.wait_and_planes(1);
            assert!(res.is_err());
            finished1_w.store(true, Ordering::Release);
        });

        while !started0.load(Ordering::Acquire) || !started1.load(Ordering::Acquire) {
            thread::yield_now();
        }
        drop(pool);
        assert!(finished1.load(Ordering::Acquire));
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn pool_contains_worker_panic_wakes_waiters_and_recovers() {
        let mut pic0 = ProgressivePic::try_new(16, 16).expect("pic0");
        let (pw0, pr0) = ProgressivePic::open(&mut pic0, 1, false).expect("open");
        let reader_for_w1 = pr0.to_job_reader();

        let pool = DecoderThreadPool::try_new(2).expect("spawn 2T pool");
        pool.submit_hook_for_test(0, move || {
            let _keep_pw = pw0;
            panic!("simulated worker panic");
        });
        pool.submit_hook_for_test(1, move || {
            let res = reader_for_w1.wait_and_planes(1);
            assert!(res.is_err(), "panic drop of PicWriter must wake consumer");
        });

        assert!(matches!(pool.take_result(0), WorkerOutcome::Panicked));
        assert!(matches!(pool.take_result(1), WorkerOutcome::Done(_)));

        // Slot 0 remains usable with a freshly rebuilt WorkerState after panic recovery.
        let ok = Arc::new(AtomicBool::new(false));
        let ok_w = Arc::clone(&ok);
        pool.submit_hook_for_test(0, move || {
            ok_w.store(true, Ordering::Release);
        });
        assert!(matches!(pool.take_result(0), WorkerOutcome::Done(_)));
        assert!(ok.load(Ordering::Acquire));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::decoder::decoder_core::{WelsInitStaticMemory, WelsOpenDecoder};
    use crate::decoder::progressive_pic::ProgressivePic;

    #[test]
    fn mt_pipeline_end_to_end_two_frame_ipcm_decode() {
        // Exercises `MtPipeline` + `DecoderThreadPool` + `ProgressivePic` +
        // `RowSplit` + `FrontierBuf` end-to-end without host-core clamping.
        use crate::api::types::ERROR_CON_IDC;
        use crate::decoder::bit_stream::TestBitWriter;
        use crate::decoder::decoder_core::{
            DecoderConfigParam, WelsDecoderDefaults, WelsDecoderLastDecPicInfoDefaults,
            WelsDecoderSpsPpsDefaults,
        };

        let mut sps_w = TestBitWriter::new();
        sps_w.write_bits(8, 66);
        sps_w.write_bits(8, 0xC0);
        sps_w.write_bits(8, 10);
        sps_w.write_ue(0); // sps_id
        sps_w.write_ue(0); // log2_max_frame_num_minus4 (=4)
        sps_w.write_ue(2); // poc_type = 2
        sps_w.write_ue(1); // num_ref = 1
        sps_w.write_bit(0); // gaps_allowed = 0
        sps_w.write_ue(0); // mb_w - 1 (=0 -> 16px)
        sps_w.write_ue(0); // mb_h - 1 (=0 -> 16px)
        sps_w.write_bits(4, 0b1100);
        let sps = sps_w.into_annexb(0x67);

        let mut pps_w = TestBitWriter::new();
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_bits(2, 0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_bits(3, 0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_ue(0);
        pps_w.write_bits(3, 0);
        let pps = pps_w.into_annexb(0x68);

        let make_ipcm = |is_idr: bool, fn_val: u32, y_val: u8| -> Vec<u8> {
            let mut w = TestBitWriter::new();
            w.write_ue(0); // first_mb
            w.write_ue(if is_idr { 7 } else { 0 });
            w.write_ue(0); // pps_id
            w.write_bits(4, fn_val);
            if is_idr {
                w.write_ue(0); // idr_pic_id
                w.write_bits(2, 0); // no_output_prior, ltr
            } else {
                w.write_bits(3, 0); // override, rplr, adaptive_marking
            }
            w.write_ue(0); // slice_qp_delta
            if !is_idr {
                w.write_ue(0); // mb_skip_run = 0
            }
            w.write_ue(if is_idr { 25 } else { 30 }); // I_PCM
            w.byte_align_zero();
            w.write_bytes(&[y_val; 256]);
            w.write_bytes(&[128u8; 128]);
            w.into_annexb(if is_idr { 0x65 } else { 0x61 })
        };

        let mut au0 = Vec::new();
        au0.extend_from_slice(&sps);
        au0.extend_from_slice(&pps);
        au0.extend_from_slice(&make_ipcm(true, 0, 77));
        let au1 = make_ipcm(false, 1, 144);

        let mut ctx = SWelsDecoderContext::new_boxed();
        let mut param = crate::api::types::SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
        ctx.pParam = param;
        ctx.pipeline_threads = 2;
        WelsDecoderLastDecPicInfoDefaults(&mut ctx.pLastDecPicInfo);
        ctx.reorder_queue.reset();
        WelsDecoderDefaults(&mut ctx, None);
        WelsDecoderSpsPpsDefaults(&mut ctx.sSpsPpsCtx);
        assert_eq!(WelsInitStaticMemory(&mut ctx), ERR_NONE);
        DecoderConfigParam(&mut ctx, &param);
        ctx.sRawData = RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY).expect("raw");

        let mut mt = MtPipeline::try_new(2).expect("2T pipeline");
        let o0 = mt.mt_decode_bs(&mut ctx, Some(&au0), true, false);
        assert_eq!(o0.error_code, ERR_NONE);
        let o1 = mt.mt_decode_bs(&mut ctx, Some(&au1), true, false);
        assert_eq!(o1.error_code, ERR_NONE);
        let o_eos = mt.mt_decode_bs(&mut ctx, None, true, true);
        assert_eq!(o_eos.error_code, ERR_NONE);

        let mut ys = Vec::new();
        while let Some(q) = ctx.reorder_queue.pop_ready(true) {
            let planes = q.pic.finalized_planes().expect("finalized");
            let off = q.pic.pic().origin(0);
            ys.push(planes[0][off]);
        }
        assert_eq!(ys, vec![77, 144]);
        drop(mt);
        crate::decoder::decoder_core::WelsEndDecoder(&mut ctx);
    }

    #[test]
    fn mt_pipeline_init_and_empty_drain_clean() {
        let mut ctx = SWelsDecoderContext::new_boxed();
        assert_eq!(WelsInitStaticMemory(&mut ctx), ERR_NONE);
        assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);
        let mut mt = MtPipeline::try_new(2).expect("mt pipeline");
        let out = mt.mt_decode_bs(&mut ctx, None, false, false);
        assert_eq!(out.error_code, ERR_NONE);
        assert_eq!(out.fatal_reset, None);
        assert_eq!(mt.in_flight_len(), 0);
        ctx.slice_hdr_nal = Some(2);
        let (old_raw, old_au) = mt.take_ctx_au_pair(&mut ctx, None).unwrap();
        assert_eq!(ctx.slice_hdr_nal, None);
        mt.recycle_au_pair(old_raw, old_au);
    }

    #[test]
    fn try_respawn_slot_replaces_dead_worker() {
        let mut pool = DecoderThreadPool::try_new(2).expect("2T pool");
        // Mark slot 0 dead after letting it exit normally via shutdown flag.
        {
            let mut g = pool.slots[0].lock.lock().unwrap();
            g.shutdown = true;
            pool.slots[0].cvar.notify_all();
        }
        while !pool.is_slot_dead(0) {
            thread::yield_now();
        }
        assert!(pool.is_slot_dead(0));
        assert!(pool.try_respawn_slot(0));
        assert!(!pool.is_slot_dead(0));

        let ran = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ran_w = Arc::clone(&ran);
        pool.submit_hook_for_test(0, move || {
            ran_w.store(true, std::sync::atomic::Ordering::Release);
        });
        assert!(matches!(pool.take_result(0), WorkerOutcome::Done(_)));
        assert!(ran.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn frontend_checkpoint_mark_dpb_entry_incomplete_updates_all_lists() {
        use crate::decoder::decoder_context::LIST_0;

        let mut ctx = SWelsDecoderContext::new_boxed();
        assert_eq!(WelsInitStaticMemory(&mut ctx), ERR_NONE);
        assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);

        let mut pic42 = ProgressivePic::try_new(16, 16).expect("pic42");
        let (pw42, pr42) = ProgressivePic::open(&mut pic42, 42, true).expect("open42");
        pw42.finish();
        let mut e42 = DpbEntry::from_reader(pr42);
        e42.is_complete = true;

        let mut pic99 = ProgressivePic::try_new(16, 16).expect("pic99");
        let (pw99, pr99) = ProgressivePic::open(&mut pic99, 99, true).expect("open99");
        pw99.finish();
        let mut e99 = DpbEntry::from_reader(pr99);
        e99.is_complete = true;

        ctx.sRefPic.pShortRefList[LIST_0][0] = Some(e42.clone());
        ctx.sRefPic.pShortRefList[LIST_0][1] = Some(e99);
        ctx.sRefPic.uiShortRefCount[LIST_0] = 2;
        ctx.sRefPic.pLongRefList[LIST_0][0] = Some(e42.clone());
        ctx.sRefPic.uiLongRefCount[LIST_0] = 1;
        ctx.pLastDecPicInfo.pPreviousDecodedPictureInDpb = Some(e42);

        let mut ckpt = capture_frontend_checkpoint(&ctx);
        ckpt.mark_dpb_entry_incomplete(42);
        ckpt.b_param_sets_lost_flag = true;

        assert_eq!(
            ckpt.s_ref_pic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| (e.frame_id, e.is_complete)),
            Some((42, false))
        );
        assert_eq!(
            ckpt.s_ref_pic.pShortRefList[LIST_0][1]
                .as_ref()
                .map(|e| (e.frame_id, e.is_complete)),
            Some((99, true))
        );
        assert_eq!(
            ckpt.s_ref_pic.pLongRefList[LIST_0][0]
                .as_ref()
                .map(|e| (e.frame_id, e.is_complete)),
            Some((42, false))
        );
        assert_eq!(
            ckpt.last_dec_pic_info
                .pPreviousDecodedPictureInDpb
                .as_ref()
                .map(|e| (e.frame_id, e.is_complete)),
            Some((42, false))
        );

        restore_frontend_checkpoint(&mut ctx, ckpt);
        assert!(ctx.bParamSetsLostFlag);
        assert_eq!(
            ctx.sRefPic.pShortRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.is_complete),
            Some(false)
        );
        assert_eq!(
            ctx.sRefPic.pLongRefList[LIST_0][0]
                .as_ref()
                .map(|e| e.is_complete),
            Some(false)
        );
        assert_eq!(
            ctx.pLastDecPicInfo
                .pPreviousDecodedPictureInDpb
                .as_ref()
                .map(|e| e.is_complete),
            Some(false)
        );
    }

    #[test]
    fn mt_decode_bs_reclaims_raw_buffer_on_filler_and_discarded_nals() {
        use crate::decoder::bit_stream::TestBitWriter;

        let mut ctx = SWelsDecoderContext::new_boxed();
        assert_eq!(WelsInitStaticMemory(&mut ctx), ERR_NONE);
        assert_eq!(WelsOpenDecoder(&mut ctx), ERR_NONE);
        let initial_len = ctx.sRawData.len();
        let mut mt = MtPipeline::try_new(2).expect("mt pipeline");

        // Build a 64 KiB NAL_UNIT_FILLER_DATA payload and feed >3 MiB (> initial_len)
        // without any VCL slice.
        let mut filler = vec![0x00, 0x00, 0x00, 0x01, 0x0C];
        filler.resize(65536, 0xFF);
        for _ in 0..50 {
            let out = mt.mt_decode_bs(&mut ctx, Some(&filler), false, false);
            assert_eq!(out.fatal_reset, None);
        }
        assert_eq!(ctx.sRawData.len(), initial_len);
        assert_eq!(ctx.sRawData.cur(), 0);

        // Now keep one pending VCL slice in `ctx.access_unit` (`finalize_au = false`) and
        // stream >2.5 MiB of filler + discarded malformed VCL NALs on top of it (with EC on
        // so `discard_nal_and_close_au` keeps the partial AU open in `ctx`).
        ctx.pParam.eEcActiveIdc =
            crate::decoder::error_concealment::ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
        let mut sps = TestBitWriter::new();
        sps.write_bits(8, 66);
        sps.write_bits(8, 0xC0);
        sps.write_bits(8, 10);
        sps.write_ue(0);
        sps.write_ue(0);
        sps.write_ue(2);
        sps.write_ue(1);
        sps.write_bit(0);
        sps.write_ue(0);
        sps.write_ue(0);
        sps.write_bits(4, 0b1100);

        let mut pps = TestBitWriter::new();
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bits(2, 0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bits(3, 0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bits(3, 0);

        let mut idr = TestBitWriter::new();
        idr.write_ue(0);
        idr.write_ue(7);
        idr.write_ue(0);
        idr.write_bits(4, 0);
        idr.write_ue(0);
        idr.write_bits(2, 0);
        idr.write_ue(0);
        idr.write_ue(25);
        idr.byte_align_zero();
        idr.write_bytes(&[77u8; 256]);
        idr.write_bytes(&[128u8; 128]);

        let mut start_au = Vec::new();
        start_au.extend_from_slice(&sps.into_annexb(0x67));
        start_au.extend_from_slice(&pps.into_annexb(0x68));
        start_au.extend_from_slice(&idr.into_annexb(0x65));

        let out = mt.mt_decode_bs(&mut ctx, Some(&start_au), false, false);
        assert_eq!(out.fatal_reset, None);
        assert!(au_has_nals(&mut ctx));
        let cur_after_slice = ctx.sRawData.cur();
        assert!(cur_after_slice > 0 && cur_after_slice < initial_len);

        let bad_vcl = [0x00, 0x00, 0x00, 0x01, 0x41, 0xFF, 0xFF];
        for _ in 0..40 {
            let out = mt.mt_decode_bs(&mut ctx, Some(&filler), false, false);
            assert_eq!(out.fatal_reset, None);
            let out_bad = mt.mt_decode_bs(&mut ctx, Some(&bad_vcl), false, false);
            assert_eq!(out_bad.fatal_reset, None);
        }
        assert_eq!(ctx.sRawData.len(), initial_len);
        assert_eq!(ctx.sRawData.cur(), cur_after_slice);
    }

    #[test]
    fn mt_decode_bs_does_not_double_count_error_across_pending_au_and_in_call() {
        use crate::decoder::bit_stream::TestBitWriter;

        let mut sps = TestBitWriter::new();
        sps.write_bits(8, 66);
        sps.write_bits(8, 0xC0);
        sps.write_bits(8, 10);
        sps.write_ue(0);
        sps.write_ue(0);
        sps.write_ue(2);
        sps.write_ue(1);
        sps.write_bit(0);
        sps.write_ue(0);
        sps.write_ue(0);
        sps.write_bits(4, 0b1100);

        let mut pps = TestBitWriter::new();
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bits(2, 0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bits(3, 0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_ue(0);
        pps.write_bits(3, 0);

        let mut idr = TestBitWriter::new();
        idr.write_ue(0);
        idr.write_ue(7);
        idr.write_ue(0);
        idr.write_bits(4, 0);
        idr.write_ue(0);
        idr.write_bits(2, 0);
        idr.write_ue(0);
        idr.write_ue(25);
        idr.byte_align_zero();
        idr.write_bytes(&[77u8; 256]);
        idr.write_bytes(&[128u8; 128]);

        let make_p = |frame_num: u32, y_val: u8| {
            let mut p = TestBitWriter::new();
            p.write_ue(0);
            p.write_ue(0); // P_SLICE
            p.write_ue(0);
            p.write_bits(4, frame_num);
            p.write_bits(2, 0); // override=0, rplr_l0=0
            p.write_bit(0); // adaptive_ref_pic_marking_mode_flag=0
            p.write_ue(0);
            p.write_ue(0); // mb_skip_run=0
            p.write_ue(30); // I_PCM in P_SLICE
            p.byte_align_zero();
            p.write_bytes(&[y_val; 256]);
            p.write_bytes(&[128u8; 128]);
            p.into_annexb(0x61)
        };

        let mut param = crate::api::types::SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = crate::decoder::error_concealment::ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
        let mut ctx = SWelsDecoderContext::new_boxed();
        ctx.pParam = param;
        ctx.pipeline_threads = 2;
        crate::decoder::decoder_core::WelsDecoderLastDecPicInfoDefaults(&mut ctx.pLastDecPicInfo);
        crate::decoder::decoder_core::WelsDecoderDefaults(&mut ctx, None);
        crate::decoder::decoder_core::WelsDecoderSpsPpsDefaults(&mut ctx.sSpsPpsCtx);
        assert_eq!(WelsInitStaticMemory(&mut ctx), ERR_NONE);
        crate::decoder::decoder_core::DecoderConfigParam(&mut ctx, &param);
        let mut mt = MtPipeline::try_new(2).expect("mt pipeline");

        // Decode IDR first so `bPrintFrameErrorTraceFlag == true` and
        // `iIgnoredErrorInfoPacketCount == 0` for the non-IDR sequence below.
        let mut init_stream = Vec::new();
        init_stream.extend_from_slice(&sps.into_annexb(0x67));
        init_stream.extend_from_slice(&pps.into_annexb(0x68));
        init_stream.extend_from_slice(&idr.into_annexb(0x65));
        let out0 = mt.mt_decode_bs(&mut ctx, Some(&init_stream), true, false);
        assert_eq!(out0.fatal_reset, None);
        let drain0 = mt.drain_all_in_flight(&mut ctx, true);
        assert_eq!(drain0.fatal_reset, None);
        assert!(ctx.bPrintFrameErrorTraceFlag);
        assert_eq!(ctx.iIgnoredErrorInfoPacketCount, 0);

        // Feed [P1, corrupt non-overwriting PPS, P2] in one `finalize_au = false` call:
        // P1's boundary transfers `in_call_err` into `au_err` without double-counting at call end.
        let bad_pps = [0x00, 0x00, 0x00, 0x01, 0x68, 0xFF];
        let mut chunk = Vec::new();
        chunk.extend_from_slice(&make_p(1, 90));
        chunk.extend_from_slice(&bad_pps);
        chunk.extend_from_slice(&make_p(2, 110));
        let out1 = mt.mt_decode_bs(&mut ctx, Some(&chunk), false, false);
        assert_eq!(out1.fatal_reset, None);
        assert_ne!(out1.error_code & dsBitstreamError, 0);
        // `in_call_err` was moved into P1's `au_err`, so end-of-call didn't fire stats yet.
        assert!(ctx.bPrintFrameErrorTraceFlag);
        assert_eq!(ctx.iIgnoredErrorInfoPacketCount, 0);

        let drain1 = mt.drain_all_in_flight(&mut ctx, true);
        assert_eq!(drain1.fatal_reset, None);
        // P1's retirement applies error side effects once (clears print flag, no extra ignored count).
        assert!(!ctx.bPrintFrameErrorTraceFlag);
        assert_eq!(ctx.iIgnoredErrorInfoPacketCount, 0);
    }

    #[test]
    fn mt_ingest_and_recycle_bounds_enforced() {
        use crate::decoder::decoder_core::clear_slice_jobs_scratch;

        let mut raw = RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY).unwrap();
        assert!(
            raw.ensure_remaining_single_au(9 * 1024 * 1024, MAX_AU_RAW_BYTES)
                .is_ok()
        );
        assert_eq!(raw.len(), MAX_AU_RAW_BYTES);
        assert!(
            raw.ensure_remaining_single_au(MAX_AU_RAW_BYTES + 1, MAX_AU_RAW_BYTES)
                .is_err()
        );

        let mut st_raw = RawDataBuffer::try_new_zeroed(MIN_ACCESS_UNIT_CAPACITY).unwrap();
        assert!(st_raw.grow(3 * 1024 * 1024).is_ok());
        assert_eq!(st_raw.len(), MAX_AU_RAW_BYTES);
        assert!(st_raw.grow(MAX_AU_RAW_BYTES).is_err());

        let mut mt = MtPipeline::try_new(2).expect("mt pipeline");
        let (rec_raw, _) = mt.pop_au_pair().unwrap();
        let oversized_au = SAccessUnit::with_nodes(MAX_AU_NALS as usize + 16);
        mt.recycle_au_pair(rec_raw, oversized_au);
        assert!(!mt.au_freelist.is_empty());
        assert!(
            mt.au_freelist
                .iter()
                .all(|(_, au)| au.nal_units.capacity() <= MAX_RECYCLED_AU_NALS)
        );

        let before_len = mt.slice_jobs_freelist.len();
        mt.recycle_slice_jobs(Vec::with_capacity(MAX_RECYCLED_SLICE_JOBS_CAP + 32));
        assert_eq!(mt.slice_jobs_freelist.len(), before_len);

        let mut scratch = Vec::with_capacity(MAX_RECYCLED_SLICE_JOBS_CAP + 32);
        clear_slice_jobs_scratch(&mut scratch);
        assert!(scratch.capacity() <= MAX_RECYCLED_SLICE_JOBS_CAP);
    }
}
