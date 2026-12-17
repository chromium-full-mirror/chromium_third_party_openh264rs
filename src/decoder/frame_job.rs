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

//! Self-contained `'static + Send` per-frame decode job payloads, worker state,
//! reference-picture bindings, and frame statistics summaries.

use std::cell::Cell;
use std::sync::Arc;

use crate::common::wels_common_defs::EWelsSliceType;
use crate::decoder::bit_stream::{BsReader, RawDataBuffer};
use crate::decoder::cabac_decoder::{SWelsCabacCtx, SWelsCabacDecEngine};
use crate::decoder::deblocking::{expand_mb_row_planes, finalize_frame_deblocking_bands};
use crate::decoder::decode_slice::{
    IntraPredConstraint, construct_slice_worker, decode_slice_worker, g_kuiDequantCoeff,
    g_kuiMatrixV,
};
use crate::decoder::decoder_context::{
    LIST_0, LIST_A, MAX_DPB_COUNT, MAX_LAYER_NUM, PGetIntraPred8x8Func, PGetIntraPredFunc,
    PIdctFourResAddPredFunc, PIdctResAddPred8x8Func, PIdctResAddPredFunc, RECON_COEFF_BATCH,
    SNalUnitHeader, SNalUnitHeaderExt, SPosOffset, SRefPic, SWelsLastDecPicInfo, SliceCtx, SpsRef,
    WELS_CONTEXT_COUNT,
};
use crate::decoder::decoder_core::{BASE_QUALITY_ID, DqLayerState, LIST_1, init_worker_funcs};
use crate::decoder::error_code::{ERR_NONE, dsBitstreamError};
use crate::decoder::error_concealment::{
    ERROR_CON_IDC, implement_error_con_worker, need_error_con,
};
use crate::decoder::parameter_sets::{SPps, SSps};
use crate::decoder::parse_mb_syn_cavlc::{InitVlcTable, SVlcTable};
use crate::decoder::pic_queue::DpbEntry;
use crate::decoder::progressive_pic::{ColocMetaCache, JobRefReader, PicReader, PicWriter};
use crate::decoder::slice::{SPredWeightTable, SRefPicMarking, SSliceHeaderExt};
use crate::safe::mb_grid::MbDims;
use crate::simd::detect_cpu_features;

/// Allocates `[val; N]` directly on the heap via `Vec`, avoiding an `N`-element
/// temporary array on the caller's stack.
fn boxed_array<T: Clone, const N: usize>(val: T) -> Box<[T; N]> {
    let Ok(arr) = vec![val; N].into_boxed_slice().try_into() else {
        unreachable!()
    };
    arr
}

/// Frame-scoped bijective `frame_id -> u8` tag map (`0 -> 0`, active refs -> `1..=64`)
/// shared across all slices of one frame so multi-slice pictures assign identical
/// tags across slice boundaries for deblocking `bS` comparisons.
#[derive(Clone, Debug)]
pub struct FrameRefTagMap {
    seen_ids: [u64; 64],
    len: usize,
}

impl Default for FrameRefTagMap {
    fn default() -> Self {
        Self {
            seen_ids: [0; 64],
            len: 0,
        }
    }
}

impl FrameRefTagMap {
    /// Returns the dense non-zero `u8` tag for `frame_id` (`0` maps to `0`).
    #[inline]
    pub fn tag_for(&mut self, frame_id: u64) -> u8 {
        if frame_id == 0 {
            return 0;
        }
        if let Some(pos) = self.seen_ids[..self.len]
            .iter()
            .position(|&id| id == frame_id)
        {
            return (pos + 1) as u8;
        }
        if self.len < self.seen_ids.len() {
            let pos = self.len;
            self.seen_ids[pos] = frame_id;
            self.len += 1;
            return (pos + 1) as u8;
        }
        255
    }

    /// Returns the deduplicated non-zero reference `frame_id`s bound to this frame.
    #[inline]
    pub fn seen_ids(&self) -> &[u64] {
        &self.seen_ids[..self.len]
    }
}

/// Assigns dense non-zero `u8` reference tags (`1..=64`) across `LIST_0` and
/// `LIST_1` entries using `tag_map` (`0` maps to `0`).
///
/// Guarantees that two references receive the same `u8` tag if and only if they
/// share the same non-zero `frame_id`, independent of DPB slot resizing and slice
/// list order while preserving `deblocking.rs`'s SWAR `u32` boundary-strength fast path.
pub fn build_ref_tag_luts_with_map(
    tag_map: &mut FrameRefTagMap,
    ref_frame_ids: &[[u64; MAX_DPB_COUNT]; LIST_A],
    ref_count: &[u8; LIST_A],
) -> [[u8; MAX_DPB_COUNT]; LIST_A] {
    let mut tags = [[0u8; MAX_DPB_COUNT]; LIST_A];
    for list in 0..LIST_A {
        let count = (ref_count[list] as usize).min(MAX_DPB_COUNT);
        for i in 0..count {
            tags[list][i] = tag_map.tag_for(ref_frame_ids[list][i]);
        }
    }
    tags
}

/// Immutable per-slice reference bindings and precomputed weighted/direct
/// prediction tables captured on the frontend and moved into a [`SliceJob`].
pub struct SliceRefBindings {
    pub ref_list: [[Option<JobRefReader>; MAX_DPB_COUNT]; LIST_A],
    pub ref_frame_ids: [[u64; MAX_DPB_COUNT]; LIST_A],
    pub ref_tag_lut: [[u8; MAX_DPB_COUNT]; LIST_A],
    pub ref_complete: [[bool; MAX_DPB_COUNT]; LIST_A],
    pub active_counts: [u8; LIST_A],
    pub all_active_complete: bool,
    pub pred_weight_table: Option<SPredWeightTable>,
    pub use_weighted_pred: bool,
    pub use_weighted_bipred: bool,
    pub coloc_is_long_ref: bool,
    pub col_to_l0_map: [i8; MAX_DPB_COUNT],
    pub mv_scale_l0: [i16; MAX_DPB_COUNT],
    pub ref_pics_ok: bool,
    pub rplr_error: bool,
    pub list0_empty_on_inter: bool,
    used_l0_incomplete: Cell<bool>,
}

impl Default for SliceRefBindings {
    fn default() -> Self {
        Self {
            ref_list: std::array::from_fn(|_| std::array::from_fn(|_| None)),
            ref_frame_ids: [[0; MAX_DPB_COUNT]; LIST_A],
            ref_tag_lut: [[0; MAX_DPB_COUNT]; LIST_A],
            ref_complete: [[false; MAX_DPB_COUNT]; LIST_A],
            active_counts: [0; LIST_A],
            all_active_complete: false,
            pred_weight_table: None,
            use_weighted_pred: false,
            use_weighted_bipred: false,
            coloc_is_long_ref: false,
            col_to_l0_map: [0; MAX_DPB_COUNT],
            mv_scale_l0: [0; MAX_DPB_COUNT],
            ref_pics_ok: true,
            rplr_error: false,
            list0_empty_on_inter: false,
            used_l0_incomplete: Cell::new(false),
        }
    }
}

impl SliceRefBindings {
    /// Binds active reference entries for `slice_type` up to each list's active
    /// count (skipping unused tail slots) and mints deduplicated `frame_id` tags
    /// from a frame-scoped [`FrameRefTagMap`].
    pub fn from_dpb_lists_with_tags(
        ref_lists: &[[Option<DpbEntry>; MAX_DPB_COUNT]; LIST_A],
        ui_ref_count: [u8; LIST_A],
        hdr_ref_count: [i32; LIST_A],
        slice_type: EWelsSliceType,
        ref_pics_ok: bool,
        tag_map: &mut FrameRefTagMap,
    ) -> Self {
        let mut bindings = Self {
            ref_pics_ok,
            list0_empty_on_inter: slice_type != EWelsSliceType::I_SLICE
                && slice_type != EWelsSliceType::SI_SLICE
                && ui_ref_count[LIST_0] == 0,
            ..Self::default()
        };

        let active_lists = match slice_type {
            EWelsSliceType::B_SLICE => LIST_A,
            EWelsSliceType::P_SLICE | EWelsSliceType::SP_SLICE => 1,
            EWelsSliceType::I_SLICE | EWelsSliceType::SI_SLICE | EWelsSliceType::UNKNOWN_SLICE => 0,
        };

        let mut tag_counts = [0u8; LIST_A];
        let mut all_active_complete = active_lists > 0 && !bindings.list0_empty_on_inter;
        for list in 0..active_lists {
            let active_count = (hdr_ref_count[list].max(0) as usize)
                .max(ui_ref_count[list] as usize)
                .min(MAX_DPB_COUNT);
            tag_counts[list] = active_count as u8;
            if active_count == 0 {
                all_active_complete = false;
            }
            for i in 0..active_count {
                if let Some(entry) = &ref_lists[list][i] {
                    let fid = entry.frame_id;
                    bindings.ref_frame_ids[list][i] = fid;
                    let complete = fid != 0 && entry.is_complete;
                    bindings.ref_complete[list][i] = complete;
                    if !complete {
                        all_active_complete = false;
                    }
                    bindings.ref_list[list][i] = Some(entry.pic.to_job_reader());
                } else {
                    all_active_complete = false;
                }
            }
        }
        bindings.active_counts = tag_counts;
        bindings.all_active_complete = all_active_complete;
        bindings.ref_tag_lut =
            build_ref_tag_luts_with_map(tag_map, &bindings.ref_frame_ids, &tag_counts);
        bindings
    }

    #[inline(always)]
    pub fn has_ref(&self, list: usize, idx: usize) -> bool {
        list < LIST_A && idx < MAX_DPB_COUNT && self.ref_list[list][idx].is_some()
    }

    #[inline(always)]
    pub fn coloc_ref(&self) -> Option<&JobRefReader> {
        self.ref_list[LIST_1][0].as_ref()
    }

    /// Polls any not-yet-cached-complete active reference pictures via one
    /// non-blocking `Acquire` load and returns a per-list bitmask of entries
    /// that still have unpublished sample rows (or failed).
    #[inline]
    pub fn refresh_in_flight_mask(&self, is_p: bool, is_b: bool) -> [u32; LIST_A] {
        let active_lists = if is_b {
            LIST_A
        } else if is_p {
            1
        } else {
            0
        };
        let mut mask = [0u32; LIST_A];
        for list in 0..active_lists {
            let count = (self.active_counts[list] as usize).min(MAX_DPB_COUNT);
            for i in 0..count {
                if let Some(r) = &self.ref_list[list][i]
                    && r.has_planes()
                    && !r.is_cached_complete()
                {
                    let total = r.pic().mb_dims().mb_height();
                    match r.try_ensure_rows(total) {
                        Ok(true) => {}
                        Ok(false) | Err(_) => mask[list] |= 1u32 << i,
                    }
                }
            }
        }
        mask
    }

    /// Returns `true` if any active L0 reference used during slice parsing was
    /// missing or incomplete.
    #[inline(always)]
    pub fn used_l0_incomplete(&self) -> bool {
        self.used_l0_incomplete.get()
    }

    /// Returns `true` when per-MB reference usage tracking is required because at
    /// least one active reference binding is missing, incomplete, or an RPLR error
    /// occurred.
    #[inline(always)]
    pub fn needs_ref_tracking(&self) -> bool {
        !self.all_active_complete || self.rplr_error
    }

    /// Marks `list[idx]` used for this slice and returns `true` if that entry is
    /// missing or incomplete.
    #[inline(always)]
    pub fn note_ref_used(&self, list: usize, idx: i8) -> bool {
        if !self.needs_ref_tracking()
            && list < LIST_A
            && (idx as u8 as usize) < (self.active_counts[list] as usize)
        {
            return false;
        }
        self.note_ref_used_slow(list, idx)
    }

    #[cold]
    #[inline(never)]
    fn note_ref_used_slow(&self, list: usize, idx: i8) -> bool {
        let incomplete = if list < LIST_A && idx >= 0 && (idx as usize) < MAX_DPB_COUNT {
            !self.ref_complete[list][idx as usize]
        } else {
            true
        };
        if list == LIST_0 && incomplete {
            self.used_l0_incomplete.set(true);
        }
        incomplete
    }
}

/// One slice packaged with immutable `Arc` parameter sets and `Send` reference handles.
pub struct SliceJob {
    pub nal_header_ext: SNalUnitHeaderExt,
    pub slice_header_ext: SSliceHeaderExt,
    pub bits_read: BsReader,
    pub sps: Arc<SSps>,
    pub pps: Arc<SPps>,
    pub param_set_generation: u64,
    pub refs: SliceRefBindings,
    pub need_reconstruct: bool,
    pub layer_dq_id: u8,
    pub sps_ref: Option<SpsRef>,
}

/// Snapshot of error-concealment inputs captured when preparing a [`FrameJob`].
pub struct EcSnapshot {
    pub ec_mode: ERROR_CON_IDC,
    pub prev_pic: Option<(PicReader, i32)>,
    pub ec_ref_l0: [Option<(PicReader, i32)>; 16],
    pub frame_crop: Option<SPosOffset>,
    pub cur_frame_poc: i32,
    pub cur_idr_flag: bool,
    pub copy_installed: bool,
}

impl Default for EcSnapshot {
    fn default() -> Self {
        Self {
            ec_mode: ERROR_CON_IDC::ERROR_CON_DISABLE,
            prev_pic: None,
            ec_ref_l0: std::array::from_fn(|_| None),
            frame_crop: None,
            cur_frame_poc: 0,
            cur_idr_flag: false,
            copy_installed: false,
        }
    }
}

/// Self-contained `'static + Send` frame-decode job executed on a persistent
/// worker (`pipeline_threads` in `2..=8`).
pub struct FrameJob {
    pub frame_id: u64,
    pub pic_writer: PicWriter,
    pub raw_data: RawDataBuffer,
    pub slices: Vec<SliceJob>,
    pub is_ref_pic: bool,
    pub allow_progressive_publish: bool,
    pub ec: EcSnapshot,
    pub avc_based_flag: bool,
    pub cur_seq_interval_max_pic_width: i32,
    pub instant_dec_flag: bool,
    pub parse_only: bool,
    pub mb_width: usize,
    pub mb_height: usize,
}

/// Snapshot of speculative dispatch-time frontend state captured prior to
/// dispatching a frame so split-AU merging or a pre-submit retry can restore
/// `SWelsDecoderContext` before draining.
///
/// Intentionally excludes retirement-owned fields (freeze/dimension/EC counters,
/// retirement statistics), parameter-set tables
/// (`sSpsBuffer` / `sSubsetSpsBuffer` / `sPpsBuffer`), `reorder_queue`, and
/// `pPicBuff` pool allocations.
#[derive(Clone)]
pub struct FrontendCheckpoint {
    pub s_ref_pic: SRefPic,
    pub last_dec_pic_info: SWelsLastDecPicInfo,
    pub b_param_sets_lost_flag: bool,
    pub i_error_code: i32,
    pub p_stream_seq_num: i32,
    pub i_seq_num: i32,
    pub b_new_seq_begin: bool,
    pub b_next_new_seq_begin: bool,
    pub b_frame_pending: bool,
    pub b_frame_finish: bool,
    pub s_frame_crop: SPosOffset,
    pub active_sps: Option<SpsRef>,
    pub active_pps: Option<i32>,
    pub slice_hdr_nal: Option<usize>,
    pub active_layer_sps: [Option<SpsRef>; MAX_LAYER_NUM],
    pub b_avc_based_flag: bool,
    pub stat_active_sps_id: i32,
    pub stat_active_pps_id: i32,
    pub stat_profile: u32,
    pub stat_level: u32,
    pub stat_idr_lost_num: u32,
    pub s_cur_nal_head: SNalUnitHeader,
    pub e_slice_type: EWelsSliceType,
    pub b_used_as_ref: bool,
    pub ui_nal_ref_idc: u8,
    pub ui_target_dq_id: u8,
    pub b_only_one_layer_in_cur_au_flag: bool,
    pub i_total_num_mb_rec: i32,
    pub i_cur_seq_interval_target_depend_id: i32,
    pub i_cur_seq_interval_max_pic_width: i32,
    pub i_cur_seq_interval_max_pic_height: i32,
    pub i_feedback_vcl_nal_in_au: i32,
    pub i_feedback_tid_in_au: i32,
    pub i_feedback_nal_ref_idc: i32,
    pub i_frame_num: i32,
    pub ui_cur_idr_pic_id: u16,
    pub b_cur_au_contain_ltr_mark_se_flag: bool,
    pub i_frame_num_of_au_marked_ltr: i32,
    pub b_rplr_error: bool,
    pub ui_time_stamp: u64,
}

impl FrontendCheckpoint {
    /// Propagates retirement-time DPB incompleteness for `frame_id` into any
    /// later in-flight split-AU checkpoint so rollback preserves the mutation.
    pub fn mark_dpb_entry_incomplete(&mut self, frame_id: u64) {
        if frame_id == 0 {
            return;
        }
        for i in 0..(self.s_ref_pic.uiShortRefCount[LIST_0] as usize).min(MAX_DPB_COUNT) {
            if let Some(entry) = &mut self.s_ref_pic.pShortRefList[LIST_0][i]
                && entry.frame_id == frame_id
            {
                entry.is_complete = false;
            }
        }
        for i in 0..(self.s_ref_pic.uiLongRefCount[LIST_0] as usize).min(MAX_DPB_COUNT) {
            if let Some(entry) = &mut self.s_ref_pic.pLongRefList[LIST_0][i]
                && entry.frame_id == frame_id
            {
                entry.is_complete = false;
            }
        }
        if let Some(prev) = &mut self.last_dec_pic_info.pPreviousDecodedPictureInDpb
            && prev.frame_id == frame_id
        {
            prev.is_complete = false;
        }
    }
}

/// Open in-progress picture held across split `decode` / `decode_no_delay` /
/// `decode_parser` calls when `threads <= 1`.
pub struct InlinePartialPic {
    pub pic_writer: PicWriter,
    pub entry: DpbEntry,
    pub mb_w: usize,
    pub mb_h: usize,
    pub alloc_w_px: i32,
    pub alloc_h_px: i32,
    pub total_mb_rec: i32,
    pub mb_eced_num: i32,
    pub mb_eced_prop_num: i32,
    pub all_ref_complete: bool,
    pub slice_recon_damaged: bool,
    pub ec: EcSnapshot,
    pub last_ref_pic_marking: Option<SRefPicMarking>,
    pub last_nal_header_ext: SNalUnitHeaderExt,
    pub last_layer_dq_id: u8,
    pub last_sps_ref: Option<SpsRef>,
    pub used_l0_incomplete: bool,
    pub list0_empty_on_inter: bool,
    pub frame_ref_tags: FrameRefTagMap,
}

impl FrameJob {
    /// Returns whether mid-frame progressive row publication is safe for `slices`
    /// under `ec_mode`.
    ///
    /// Mid-frame publication is disabled when full-frame concealment
    /// (`ERROR_CON_FRAME_COPY*`) could overwrite row `0` at frame completion, or
    /// when multiple slices have overlapping/non-monotonic `first_mb_in_slice`
    /// positions.
    pub fn slices_allow_progressive_publish(slices: &[SliceJob], ec_mode: ERROR_CON_IDC) -> bool {
        if matches!(
            ec_mode,
            ERROR_CON_IDC::ERROR_CON_FRAME_COPY | ERROR_CON_IDC::ERROR_CON_FRAME_COPY_CROSS_IDR
        ) {
            return false;
        }
        if slices.len() > 1
            && slices.windows(2).any(|w| {
                w[1].slice_header_ext.sSliceHeader.iFirstMbInSlice
                    <= w[0].slice_header_ext.sSliceHeader.iFirstMbInSlice
            })
        {
            return false;
        }
        true
    }
}

/// Average luma QP summary and IDR flag computed on the worker so FIFO
/// retirement updates `SDecoderStatistics` identically to single-threaded mode
/// without needing `DqLayerState` on the frontend.
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameQpStats {
    pub frame_avg_qp: Option<i32>,
    pub idr_flag: bool,
}

/// Computes `FrameQpStats` across `dq`'s macroblocks according to `b_ec_disabled`.
#[inline]
pub fn compute_frame_qp_stats(b_ec_disabled: bool, dq: &DqLayerState) -> FrameQpStats {
    let ki_mb_num = ((dq.iMbWidth * dq.iMbHeight).max(0) as usize)
        .min(dq.grid.luma_qp.as_slice().len())
        .min(dq.grid.mb_correctly_decoded_flag.as_slice().len());
    let frame_avg_qp = if b_ec_disabled {
        let mut total_qp = 0i64;
        for i_mb in 0..ki_mb_num {
            total_qp += *dq.grid.luma_qp.get(i_mb) as i64;
        }
        Some(if ki_mb_num > 0 {
            (total_qp / ki_mb_num as i64) as i32
        } else {
            0
        })
    } else {
        let mut total_qp = 0i64;
        let mut correct_mb_num = 0i64;
        for i_mb in 0..ki_mb_num {
            let correct = i64::from(*dq.grid.mb_correctly_decoded_flag.get(i_mb));
            correct_mb_num += correct;
            total_qp += (*dq.grid.luma_qp.get(i_mb) as i64) * correct;
        }
        if correct_mb_num == 0 {
            None
        } else {
            Some((total_qp / correct_mb_num) as i32)
        }
    };
    FrameQpStats {
        frame_avg_qp,
        idr_flag: dq.sLayerInfo.sNalHeaderExt.bIdrFlag,
    }
}

/// Per-frame execution summary and recycled buffers returned to the frontend.
pub struct FrameResult {
    pub frame_id: u64,
    pub raw_data: RawDataBuffer,
    pub slice_jobs_recycle: Vec<SliceJob>,
    pub err_code: i32,
    pub ret: i32,
    pub total_mb_rec: i32,
    pub mb_eced_num: i32,
    pub mb_eced_prop_num: i32,
    pub slice_recon_damaged: bool,
    pub ec_ran: bool,
    pub qp_stats: FrameQpStats,
    pub list0_empty_on_inter: bool,
    pub rplr_error: bool,
    pub used_l0_incomplete: bool,
}

impl Default for FrameResult {
    fn default() -> Self {
        Self {
            frame_id: 0,
            raw_data: RawDataBuffer::default(),
            slice_jobs_recycle: Vec::new(),
            err_code: 0,
            ret: 0,
            total_mb_rec: 0,
            mb_eced_num: 0,
            mb_eced_prop_num: 0,
            slice_recon_damaged: false,
            ec_ran: false,
            qp_stats: FrameQpStats::default(),
            list0_empty_on_inter: false,
            rplr_error: false,
            used_l0_incomplete: false,
        }
    }
}

/// Thread-private worker scratchpads, entropy state, dequantization cache, and
/// SIMD/scalar dispatch tables owned either by `Decoder` inline or by one pool worker.
pub struct WorkerState {
    pub dq: Box<DqLayerState>,
    pub cabac_dec_engine: SWelsCabacDecEngine,
    pub cabac_ctx: Box<[SWelsCabacCtx; WELS_CONTEXT_COUNT]>,
    pub vlc_table: SVlcTable,
    pub dequant_coeff_buffer4x4: Box<[[[u32; 16]; 52]; 6]>,
    pub dequant_coeff_buffer8x8: Box<[[[u16; 64]; 6]; 6]>,
    pub use_scaling_list: bool,
    pub dequant_coeff4x4_init: bool,
    pub dequant_cache_key: Option<(u64, i32, Option<SpsRef>)>,
    pub recon_coeff_batch: Box<[[i16; 384]; RECON_COEFF_BATCH]>,
    pub i16x16_luma_pred_func: [PGetIntraPredFunc; 7],
    pub i4x4_luma_pred_func: [PGetIntraPredFunc; 14],
    pub ichroma_pred_func: [PGetIntraPredFunc; 7],
    pub i8x8_luma_pred_func: [PGetIntraPred8x8Func; 14],
    pub idct_res_add_pred_func: PIdctResAddPredFunc,
    pub idct_four_res_add_pred_func: PIdctFourResAddPredFunc,
    pub idct_res_add_pred_func8x8: PIdctResAddPred8x8Func,
    pub ec_mvs: [[i64; 2]; 16],
    pub ec_ref_idx_map: [Option<usize>; 16],
}

impl WorkerState {
    /// Allocates an uninitialized worker state for
    /// [`SWelsDecoderContext::default`](crate::decoder::decoder_context::SWelsDecoderContext::default)
    /// prior to [`WelsOpenDecoder`](crate::decoder::decoder_core::WelsOpenDecoder).
    pub fn new_empty_boxed() -> Box<Self> {
        Box::new(Self {
            dq: Box::new(DqLayerState::for_grid(MbDims::none())),
            cabac_dec_engine: SWelsCabacDecEngine::default(),
            cabac_ctx: boxed_array(SWelsCabacCtx::default()),
            vlc_table: SVlcTable::default(),
            dequant_coeff_buffer4x4: boxed_array([[0; 16]; 52]),
            dequant_coeff_buffer8x8: boxed_array([[0; 64]; 6]),
            use_scaling_list: false,
            dequant_coeff4x4_init: false,
            dequant_cache_key: None,
            recon_coeff_batch: boxed_array([0; 384]),
            i16x16_luma_pred_func: [None; 7],
            i4x4_luma_pred_func: [None; 14],
            ichroma_pred_func: [None; 7],
            i8x8_luma_pred_func: [None; 14],
            idct_res_add_pred_func: None,
            idct_four_res_add_pred_func: None,
            idct_res_add_pred_func8x8: None,
            ec_mvs: [[0; 2]; 16],
            ec_ref_idx_map: [None; 16],
        })
    }

    /// Allocates a standalone worker state with freshly initialized VLC and
    /// SIMD/scalar dispatch tables.
    pub fn new_boxed() -> Box<Self> {
        let mut ws = Self::new_empty_boxed();
        let cpu_flag = detect_cpu_features();
        init_worker_funcs(&mut ws, cpu_flag);
        InitVlcTable(&mut ws.vlc_table);
        ws
    }

    /// Prepares `self.dq` for a fresh frame of `mb_w x mb_h` macroblocks inside
    /// an allocated buffer geometry of `alloc_w_px x alloc_h_px`.
    pub(crate) fn prepare_frame_dq(
        &mut self,
        mb_w: usize,
        mb_h: usize,
        alloc_w_px: i32,
        alloc_h_px: i32,
    ) {
        let alloc_dims = MbDims::new(
            (((alloc_w_px + 15) >> 4).max(0) as usize).max(mb_w),
            (((alloc_h_px + 15) >> 4).max(0) as usize).max(mb_h),
        );
        self.ensure_dims(alloc_dims);
        let cache_num = alloc_dims.count();
        let slice_idc = self.dq.grid.slice_idc.as_mut_slice();
        let n = cache_num.min(slice_idc.len());
        slice_idc[..n].fill(-1);

        let mb_num = mb_w.saturating_mul(mb_h);
        let decoded = self.dq.grid.mb_correctly_decoded_flag.as_mut_slice();
        let nd = mb_num.min(decoded.len());
        decoded[..nd].fill(false);
        let concealed = self.dq.grid.mb_ref_concealed_flag.as_mut_slice();
        let nc = mb_num.min(concealed.len());
        concealed[..nc].fill(false);

        for list_idx in LIST_0..LIST_A {
            self.dq.ref_pic_dirty[list_idx] |= self.dq.ref_pic_written[list_idx];
            self.dq.ref_pic_written[list_idx] = false;
        }
        self.dq.iMbWidth = mb_w as i32;
        self.dq.iMbHeight = mb_h as i32;
        self.dq.row_state.reset();
    }

    /// Executes one or more slices belonging to a single layer of a frame into `pic_writer`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn execute_slices_into(
        &mut self,
        raw_data: &RawDataBuffer,
        pic_writer: &mut PicWriter,
        slices: &mut [SliceJob],
        avc_based_flag: bool,
        cur_seq_interval_max_pic_width: i32,
        ec_mode: ERROR_CON_IDC,
        parse_only: bool,
        instant_dec_flag: bool,
        allow_progressive_publish: bool,
        mb_w: usize,
        mb_h: usize,
        total_mb_rec: &mut i32,
        mb_eced_prop_num: &mut i32,
        slice_recon_damaged: &mut bool,
        err_code: &mut i32,
    ) -> i32 {
        let single_slice = slices.len() <= 1;
        let any_slice_deblocks = slices
            .iter()
            .any(|s| s.slice_header_ext.sSliceHeader.uiDisableDeblockingFilterIdc != 1);
        let b_ec_active = ec_mode != ERROR_CON_IDC::ERROR_CON_DISABLE;

        // Defer inline deblocking in ST `decode_no_delay` (`instant_dec_flag &&
        // !allow_progressive_publish`) so an overlapping/duplicate slice arriving
        // on a later call cannot cause rows to be deblocked twice.
        let inline_deblock_allowed = mb_w > 0 && !(instant_dec_flag && !allow_progressive_publish);
        let max_inline_rows: Vec<usize> = if inline_deblock_allowed && slices.len() > 1 {
            let mut rows = vec![mb_h; slices.len()];
            let mut min_future_row = mb_h;
            for i in (0..slices.len()).rev() {
                rows[i] = if i + 1 == slices.len() {
                    mb_h
                } else {
                    min_future_row.saturating_sub(1)
                };
                let start_row = (slices[i]
                    .slice_header_ext
                    .sSliceHeader
                    .iFirstMbInSlice
                    .max(0) as usize)
                    / mb_w;
                min_future_row = min_future_row.min(start_row);
            }
            rows
        } else {
            Vec::new()
        };

        for idx in 0..slices.len() {
            let max_inline_deblock_row = if !inline_deblock_allowed {
                0
            } else if slices.len() <= 1 {
                mb_h
            } else {
                max_inline_rows[idx]
            };

            let slice = &mut slices[idx];
            let hdr_ext = slice.nal_header_ext;
            let sh_ext = slice.slice_header_ext;
            let sh = sh_ext.sSliceHeader;

            self.dq.sLayerInfo.sNalHeaderExt = hdr_ext;
            self.dq.sLayerInfo.sSliceInLayer.sSliceHeaderExt = sh_ext;
            self.dq.sLayerInfo.sSliceInLayer.eSliceType = sh.eSliceType as u8;
            self.dq.sLayerInfo.sSliceInLayer.iLastMbQp = sh.iSliceQp;
            self.dq.iMbWidth = sh.iMbWidth;
            self.dq.iMbHeight = sh.iMbHeight;
            self.dq.uiLayerDqId = slice.layer_dq_id;
            self.dq.bUseWeightPredictionFlag = false;
            self.dq.bUseWeightedBiPredIdc = false;
            if hdr_ext.uiQualityId == BASE_QUALITY_ID {
                self.dq.bUseWeightPredictionFlag = slice.refs.use_weighted_pred;
                self.dq.bUseWeightedBiPredIdc = slice.refs.use_weighted_bipred;
                self.dq.sPredWeightTable = slice.refs.pred_weight_table;
            }
            self.dq.coloc_is_long_ref = slice.refs.coloc_is_long_ref;
            self.dq.col_to_l0_map = slice.refs.col_to_l0_map;
            self.dq.sLayerInfo.sSliceInLayer.iMvScale[LIST_0] = slice.refs.mv_scale_l0;

            self.ensure_dequant_tables(
                &slice.sps,
                &slice.pps,
                slice.sps_ref,
                slice.param_set_generation,
            );

            let mut mb_ref_concealed = false;
            let rbsp = raw_data.rbsp_window(&slice.bits_read);
            let is_ref_nal = hdr_ext.sNalUnitHeader.uiNalRefIdc > 0;
            let mut slice_ctx = SliceCtx {
                sRawData: raw_data,
                rbsp,
                sCabacDecEngine: &mut self.cabac_dec_engine,
                pCabacCtx: &mut self.cabac_ctx,
                bMbRefConcealed: &mut mb_ref_concealed,
                iErrorCode: err_code,
                iTotalNumMbRec: total_mb_rec,
                sps: &slice.sps,
                pps: &slice.pps,
                pVlcTable: &self.vlc_table,
                pDequant_coeff_buffer4x4: &self.dequant_coeff_buffer4x4,
                pDequant_coeff_buffer8x8: &self.dequant_coeff_buffer8x8,
                pGetI16x16LumaPredFunc: &self.i16x16_luma_pred_func,
                pGetI4x4LumaPredFunc: &self.i4x4_luma_pred_func,
                pGetIChromaPredFunc: &self.ichroma_pred_func,
                pGetI8x8LumaPredFunc: &self.i8x8_luma_pred_func,
                pIdctResAddPredFunc: self.idct_res_add_pred_func,
                pIdctFourResAddPredFunc: self.idct_four_res_add_pred_func,
                pIdctResAddPredFunc8x8: self.idct_res_add_pred_func8x8,
                eSliceType: sh.eSliceType,
                eIntraPredConstraint: IntraPredConstraint::from_flag(
                    slice.pps.bConstainedIntraPredFlag,
                ),
                bAvcBasedFlag: avc_based_flag,
                bUseScalingList: self.use_scaling_list,
                bDequantCoeff4x4Init: self.dequant_coeff4x4_init,
                bRPLRError: slice.refs.rplr_error,
                bParseOnly: parse_only,
                bEcActive: b_ec_active,
                iCurSeqIntervalMaxPicWidth: cur_seq_interval_max_pic_width,
                coloc_cache: ColocMetaCache::new(slice.refs.coloc_ref()),
            };

            let ret = decode_slice_worker(
                &mut slice_ctx,
                &mut self.dq,
                pic_writer,
                &slice.refs,
                &mut slice.bits_read,
                &mut self.recon_coeff_batch,
                slice.need_reconstruct,
                is_ref_nal,
                max_inline_deblock_row,
                allow_progressive_publish,
                slice_recon_damaged,
            );
            if ret != ERR_NONE {
                *slice_ctx.iErrorCode |= dsBitstreamError;
                if !b_ec_active {
                    return ret;
                }
            }
            if slice.need_reconstruct {
                let cret = construct_slice_worker(
                    &mut slice_ctx,
                    &mut self.dq,
                    pic_writer,
                    &slice.refs,
                    mb_eced_prop_num,
                    max_inline_deblock_row,
                    allow_progressive_publish,
                    is_ref_nal,
                    single_slice,
                    any_slice_deblocks,
                    instant_dec_flag,
                );
                if cret != ERR_NONE {
                    *err_code |= dsBitstreamError;
                    *slice_recon_damaged = true;
                    return cret;
                }
            }
        }
        ERR_NONE
    }

    /// Runs tail deblocking, optional error concealment, reference border padding,
    /// and permanently publishes the picture via [`PicWriter::finish`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn finalize_frame_into(
        &mut self,
        mut pic_writer: PicWriter,
        ec: &EcSnapshot,
        mb_w: usize,
        mb_h: usize,
        is_ref_pic: bool,
        parse_only: bool,
        total_mb_rec: &mut i32,
        mb_eced_num: &mut i32,
        err_code: &mut i32,
        ec_ran: &mut bool,
    ) {
        if !parse_only
            && self.dq.iMbWidth > 0
            && self.dq.iMbHeight > 0
            && pic_writer.pic().has_planes()
        {
            let (mut planes, meta) = pic_writer.tail_planes_and_all_mb_meta();
            finalize_frame_deblocking_bands(&mut self.dq, &mut planes, &meta);
        }

        if !parse_only
            && mb_w > 0
            && mb_h > 0
            && need_error_con(&self.dq, mb_w, mb_h)
            && ec.ec_mode != ERROR_CON_IDC::ERROR_CON_DISABLE
        {
            if implement_error_con_worker(
                &self.dq,
                &mut pic_writer,
                ec,
                &mut self.ec_mvs,
                &mut self.ec_ref_idx_map,
                mb_w,
                mb_h,
                mb_eced_num,
                err_code,
            ) {
                *ec_ran = true;
            }
            // Rows strictly below `published_rows()` were already finalized and remain
            // immutable; only tail rows need border expansion.
            self.dq.row_state.padded_rows = pic_writer.published_rows();
            *total_mb_rec = mb_w.saturating_mul(mb_h) as i32;
        }

        if !parse_only && is_ref_pic && pic_writer.pic().has_planes() {
            let dq_mb_w = self.dq.iMbWidth.max(0) as usize;
            let dq_mb_h = self.dq.iMbHeight.max(0) as usize;
            let pic_w = dq_mb_w << 4;
            let pic_h = dq_mb_h << 4;
            let (dim_w, dim_h) = pic_writer.pic().plane_dims(0);
            if dq_mb_w > 0 && dq_mb_h > 0 && dim_w >= pic_w && dim_h >= pic_h {
                let start = self
                    .dq
                    .row_state
                    .padded_rows
                    .max(pic_writer.published_rows())
                    .min(dq_mb_h);
                if start < dq_mb_h {
                    let mut planes = pic_writer.tail_planes_mut();
                    for mb_y in start..dq_mb_h {
                        expand_mb_row_planes(&mut planes, mb_y, dq_mb_h, pic_w, pic_h);
                    }
                    self.dq.row_state.padded_rows = dq_mb_h;
                }
            } else if pic_writer.published_rows() == 0 {
                pic_writer.expand_all_planes_as_reference();
            }
        }

        pic_writer.finish();
    }

    /// Executes a complete self-contained [`FrameJob`] on a pool worker.
    pub(crate) fn execute_frame_job(&mut self, mut job: FrameJob) -> FrameResult {
        let mut res = FrameResult {
            frame_id: job.frame_id,
            ..FrameResult::default()
        };
        let alloc_w_px = job.pic_writer.pic().width_px();
        let alloc_h_px = job.pic_writer.pic().height_px();
        self.prepare_frame_dq(job.mb_width, job.mb_height, alloc_w_px, alloc_h_px);

        let ret = self.execute_slices_into(
            &job.raw_data,
            &mut job.pic_writer,
            &mut job.slices,
            job.avc_based_flag,
            job.cur_seq_interval_max_pic_width,
            job.ec.ec_mode,
            job.parse_only,
            job.instant_dec_flag,
            job.allow_progressive_publish,
            job.mb_width,
            job.mb_height,
            &mut res.total_mb_rec,
            &mut res.mb_eced_prop_num,
            &mut res.slice_recon_damaged,
            &mut res.err_code,
        );
        res.ret = ret;

        for slice in &job.slices {
            res.used_l0_incomplete |= slice.refs.used_l0_incomplete();
            res.list0_empty_on_inter |= slice.refs.list0_empty_on_inter;
            res.rplr_error |= slice.refs.rplr_error;
        }

        let total_mbs = job.mb_width.saturating_mul(job.mb_height) as i32;
        let ec_disabled = job.ec.ec_mode == ERROR_CON_IDC::ERROR_CON_DISABLE;
        if ec_disabled
            && (ret != ERR_NONE || res.slice_recon_damaged || res.total_mb_rec != total_mbs)
        {
            job.pic_writer.abort();
        } else {
            self.finalize_frame_into(
                job.pic_writer,
                &job.ec,
                job.mb_width,
                job.mb_height,
                job.is_ref_pic,
                job.parse_only,
                &mut res.total_mb_rec,
                &mut res.mb_eced_num,
                &mut res.err_code,
                &mut res.ec_ran,
            );

            res.qp_stats = compute_frame_qp_stats(ec_disabled, &self.dq);
        }

        job.slices.clear();
        res.raw_data = job.raw_data;
        res.slice_jobs_recycle = job.slices;
        res
    }

    /// Resizes `self.dq` if macroblock grid dimensions grew/changed.
    #[inline]
    pub fn ensure_dims(&mut self, dims: MbDims) {
        if self.dq.grid.dims() != dims {
            *self.dq = DqLayerState::for_grid(dims);
        }
    }

    /// Rebuilds 4x4 and 8x8 dequantization tables whenever scaling lists are enabled
    /// and `(param_set_generation, pps_id, sps_ref)` changed.
    pub fn ensure_dequant_tables(
        &mut self,
        sps: &SSps,
        pps: &SPps,
        sps_ref: Option<SpsRef>,
        param_set_generation: u64,
    ) {
        let pic_scaling = pps.bPicScalingMatrixPresentFlag;
        let any_scaling = sps.bSeqScalingMatrixPresentFlag || pic_scaling;
        if any_scaling {
            self.use_scaling_list = true;
            let cache_key = (param_set_generation, pps.iPpsId, sps_ref);
            if !self.dequant_coeff4x4_init || self.dequant_cache_key != Some(cache_key) {
                let (list4x4, list8x8) = if pic_scaling {
                    (&pps.iScalingList4x4, &pps.iScalingList8x8)
                } else {
                    (&sps.iScalingList4x4, &sps.iScalingList8x8)
                };
                for i in 0..6 {
                    for q in 0..52 {
                        for x in 0..16 {
                            let scale4 = list4x4[i][x] as u32;
                            self.dequant_coeff_buffer4x4[i][q][x] =
                                scale4 * (g_kuiDequantCoeff[q][x & 0x07] as u32);
                        }
                    }
                    for q in 0..6 {
                        for y in 0..64 {
                            let scale8 = list8x8[i][y] as u32;
                            self.dequant_coeff_buffer8x8[i][q][y] =
                                (scale8 * (g_kuiMatrixV[q][y / 8][y % 8] as u32)) as u16;
                        }
                    }
                }
                self.dequant_coeff4x4_init = true;
                self.dequant_cache_key = Some(cache_key);
            }
        } else {
            self.use_scaling_list = false;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ref_tag_lut_deduplicates_across_lists_and_ignores_zero() {
        let mut ids = [[0u64; MAX_DPB_COUNT]; LIST_A];
        ids[LIST_0][0] = 100;
        ids[LIST_0][1] = 200;
        ids[LIST_0][2] = 0;
        ids[LIST_1][0] = 200;
        ids[LIST_1][1] = 300;
        let mut map = FrameRefTagMap::default();
        let tags = build_ref_tag_luts_with_map(&mut map, &ids, &[3, 2]);
        assert_eq!(tags[LIST_0][0], 1);
        assert_eq!(tags[LIST_0][1], 2);
        assert_eq!(tags[LIST_0][2], 0);
        assert_eq!(tags[LIST_1][0], tags[LIST_0][1]);
        assert_eq!(tags[LIST_1][1], 3);
        assert_ne!(tags[LIST_0][0], tags[LIST_1][1]);

        let mut rev_ids = [[0u64; MAX_DPB_COUNT]; LIST_A];
        rev_ids[LIST_0][0] = 200;
        rev_ids[LIST_1][0] = 100;
        let rev_tags = build_ref_tag_luts_with_map(&mut map, &rev_ids, &[1, 1]);
        assert_eq!(rev_tags[LIST_0][0], tags[LIST_0][1]);
        assert_eq!(rev_tags[LIST_1][0], tags[LIST_0][0]);
    }

    #[test]
    fn compute_frame_qp_stats_ec_disabled_averages_all_mbs() {
        let mut dq = Box::new(DqLayerState::for_grid(MbDims::new(2, 2)));
        dq.iMbWidth = 2;
        dq.iMbHeight = 2;
        dq.grid
            .luma_qp
            .as_mut_slice()
            .copy_from_slice(&[20, 24, 28, 32]);
        dq.grid
            .mb_correctly_decoded_flag
            .as_mut_slice()
            .copy_from_slice(&[true, true, false, false]);
        assert_eq!(compute_frame_qp_stats(true, &dq).frame_avg_qp, Some(26));
        assert_eq!(compute_frame_qp_stats(false, &dq).frame_avg_qp, Some(22));
    }
}
