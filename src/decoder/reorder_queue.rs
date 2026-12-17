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

//! Dynamic display reordering queue, DPB fullness snapshot, and finalized output
//! pin handle for single-threaded and frame-pipelined multi-threaded decoding.

use std::collections::VecDeque;

use crate::api::codec_api::SBufferInfo;
use crate::decoder::decoder_context::{IMinInt32, MAX_DPB_COUNT, SBufferedBufferInfo};
use crate::decoder::parameter_sets::SPosOffset;
use crate::decoder::progressive_pic::PicReader;

/// Per-frame DPB & sequence snapshot captured on the frontend right after
/// reference marking so Annex C.4.5.3 bumping at retirement time uses the
/// exact DPB state that existed when this frame completed in decode order.
#[derive(Clone, Copy, Debug)]
pub struct FrameDpbSnapshot {
    pub dpb_ref_frame_ids: [u64; 2 * MAX_DPB_COUNT],
    pub dpb_ref_count: usize,
    pub reorder_pictures: bool,
    pub dpb_size: i32,
    pub max_num_reorder_frames: i32,
    pub core_seq_num: i32,
    pub frame_poc: i32,
    pub has_mmco5: bool,
    pub no_output_of_prior_pics: bool,
    pub frame_crop: SPosOffset,
}

impl Default for FrameDpbSnapshot {
    fn default() -> Self {
        Self {
            dpb_ref_frame_ids: [0; 2 * MAX_DPB_COUNT],
            dpb_ref_count: 0,
            reorder_pictures: false,
            dpb_size: 0,
            max_num_reorder_frames: -1,
            core_seq_num: 0,
            frame_poc: 0,
            has_mmco5: false,
            no_output_of_prior_pics: false,
            frame_crop: SPosOffset::default(),
        }
    }
}

impl FrameDpbSnapshot {
    /// Adds a reference `frame_id` to `dpb_ref_frame_ids`, deduplicating
    /// pictures that appear in both short-term and long-term lists.
    #[inline]
    pub fn add_ref_frame_id(&mut self, frame_id: u64) {
        if frame_id == 0 {
            return;
        }
        let used = &self.dpb_ref_frame_ids[..self.dpb_ref_count];
        if !used.contains(&frame_id) && self.dpb_ref_count < self.dpb_ref_frame_ids.len() {
            self.dpb_ref_frame_ids[self.dpb_ref_count] = frame_id;
            self.dpb_ref_count += 1;
        }
    }
}

/// One finalized picture awaiting display emission inside [`ReorderQueue`].
#[derive(Clone, Debug)]
pub struct QueuedPicture {
    pub pic: PicReader,
    pub buffer_info: SBufferedBufferInfo,
    pub frame_crop: SPosOffset,
    pub poc: i32,
    pub seq_num: i32,
    pub frame_id: u64,
}

/// Safe `Arc`-backed output pin held in `Decoder::last_output` while the
/// caller inspects `ppDst` slices (`slice_yuv_planes`) before the next API call.
#[derive(Clone, Debug)]
pub struct OutputHandle {
    pub pic: PicReader,
    pub dst: [usize; 3],
    pub offsets: [usize; 3],
}

/// Populates caller output pointers `pp_dst` / `dst_info.pDst` from a finalized
/// [`PicReader`] with active cropping offsets, returning an [`OutputHandle`]
/// that keeps the underlying [`ProgressivePic`](crate::decoder::progressive_pic::ProgressivePic)
/// alive until superseded.
///
/// Callers must populate `dst_info.UsrData.sys().iWidth` and `iHeight` with the
/// positive cropped I420 output dimensions before calling this function; if they
/// are unset/non-positive or exceed the finalized plane extents, this clears
/// `pp_dst`/`dst_info.pDst`/`dst_info.iBufferStatus` and returns `None`.
pub fn stamp_dst_planes_reader(
    pic: &PicReader,
    crop: &SPosOffset,
    pp_dst: &mut [*const u8; 3],
    dst_info: &mut SBufferInfo,
) -> Option<OutputHandle> {
    let clear_out =
        |pp_dst: &mut [*const u8; 3], dst_info: &mut SBufferInfo| -> Option<OutputHandle> {
            *pp_dst = [std::ptr::null(); 3];
            dst_info.pDst = [std::ptr::null(); 3];
            dst_info.iBufferStatus = 0;
            None
        };

    let try_stamp = || -> Option<([*const u8; 3], [usize; 3])> {
        if !pic.has_planes() {
            return None;
        }
        let slices = pic.finalized_planes()?;
        if slices.iter().any(|s| s.is_empty()) {
            return None;
        }

        let sys = dst_info.UsrData.sys();
        let w = usize::try_from(sys.iWidth).ok()?;
        let h = usize::try_from(sys.iHeight).ok()?;
        let stride0 = usize::try_from(pic.linesize(0)).ok()?;
        let stride1 = usize::try_from(pic.linesize(1)).ok()?;
        let stride2 = usize::try_from(pic.linesize(2)).ok()?;
        let crop_l = usize::try_from(crop.iLeftOffset).ok()?;
        let crop_r = usize::try_from(crop.iRightOffset).ok()?;
        let crop_t = usize::try_from(crop.iTopOffset).ok()?;
        let crop_b = usize::try_from(crop.iBottomOffset).ok()?;
        let pic_w = usize::try_from(pic.width_px()).ok()?;
        let pic_h = usize::try_from(pic.height_px()).ok()?;

        let (uv_w, uv_h) = (w / 2, h / 2);
        if w == 0
            || h == 0
            || uv_w == 0
            || uv_h == 0
            || stride0 < w
            || stride1 < uv_w
            || stride2 != stride1
        {
            return None;
        }

        let end_x = crop_l.checked_add(crop_r)?.checked_mul(2)?.checked_add(w)?;
        let end_y = crop_t.checked_add(crop_b)?.checked_mul(2)?.checked_add(h)?;
        if end_x > pic_w || end_y > pic_h {
            return None;
        }

        let crop0 = crop_t
            .checked_mul(2)?
            .checked_mul(stride0)?
            .checked_add(crop_l.checked_mul(2)?)?;
        let crop1 = crop_t.checked_mul(stride1)?.checked_add(crop_l)?;

        let off0 = pic.origin(0).checked_add(crop0)?;
        let off1 = pic.origin(1).checked_add(crop1)?;
        let off2 = pic.origin(2).checked_add(crop1)?;

        let y_ext = (h - 1).checked_mul(stride0)?.checked_add(w)?;
        let uv_ext = (uv_h - 1).checked_mul(stride1)?.checked_add(uv_w)?;
        let ptrs = [
            slices[0].get(off0..off0.checked_add(y_ext)?)?.as_ptr(),
            slices[1].get(off1..off1.checked_add(uv_ext)?)?.as_ptr(),
            slices[2].get(off2..off2.checked_add(uv_ext)?)?.as_ptr(),
        ];
        Some((ptrs, [off0, off1, off2]))
    };

    let Some((ptrs, offsets)) = try_stamp() else {
        return clear_out(pp_dst, dst_info);
    };

    *pp_dst = ptrs;
    dst_info.pDst[..3].copy_from_slice(&ptrs);

    Some(OutputHandle {
        pic: pic.clone(),
        dst: ptrs.map(|p| p as usize),
        offsets,
    })
}

/// Dynamic display-reordering and FIFO pass-through output queue.
#[derive(Debug)]
pub struct ReorderQueue {
    reorder_buf: Vec<QueuedPicture>,
    fifo_buf: VecDeque<QueuedPicture>,
    output_seq_num: i32,
    prev_core_seq_num: i32,
}

impl Default for ReorderQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl ReorderQueue {
    pub fn new() -> Self {
        Self {
            reorder_buf: Vec::new(),
            fifo_buf: VecDeque::new(),
            output_seq_num: 0,
            prev_core_seq_num: IMinInt32,
        }
    }

    pub fn reset(&mut self) {
        self.reorder_buf.clear();
        self.fifo_buf.clear();
        self.output_seq_num = 0;
        self.prev_core_seq_num = IMinInt32;
    }

    pub fn discard_all(&mut self) {
        self.reorder_buf.clear();
        self.fifo_buf.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.fifo_buf.len() + self.reorder_buf.len()
    }

    #[inline]
    pub fn fifo_len(&self) -> usize {
        self.fifo_buf.len()
    }

    /// Evicts oldest ready frames from `fifo_buf` until its length is at most
    /// `max_len`, returning the number of evicted frames.
    ///
    /// Used on multi-AU calls to enforce the 1-AU-per-call output contract and
    /// keep pooled pictures recycled instead of growing `fifo_buf` unboundedly.
    #[inline]
    pub fn evict_oldest_fifo_above(&mut self, max_len: usize) -> usize {
        let mut evicted = 0;
        while self.fifo_buf.len() > max_len {
            let _ = self.fifo_buf.pop_front();
            evicted += 1;
        }
        evicted
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.fifo_buf.is_empty() && self.reorder_buf.is_empty()
    }

    /// Computes Annex C.4.1 DPB fullness `|R| + |W \ R|` using unique `frame_id`s
    /// from the retiring frame's `snap` and pictures waiting in `reorder_buf`.
    pub fn dpb_fullness(&self, snap: &FrameDpbSnapshot) -> i32 {
        let refs = &snap.dpb_ref_frame_ids[..snap.dpb_ref_count];
        let waiting_only = self
            .reorder_buf
            .iter()
            .filter(|q| !refs.contains(&q.frame_id))
            .count() as i32;
        snap.dpb_ref_count as i32 + waiting_only
    }

    #[inline]
    fn min_reorder_index(&self) -> Option<usize> {
        let mut best: Option<usize> = None;
        for (i, info) in self.reorder_buf.iter().enumerate() {
            let smaller = match best {
                None => true,
                Some(b) => {
                    let cur = &self.reorder_buf[b];
                    if info.seq_num == cur.seq_num {
                        info.poc < cur.poc
                    } else {
                        info.seq_num.wrapping_sub(cur.seq_num) < 0
                    }
                }
            };
            if smaller {
                best = Some(i);
            }
        }
        best
    }

    #[inline]
    fn pop_min_reorder(&mut self) -> Option<QueuedPicture> {
        let idx = self.min_reorder_index()?;
        Some(self.reorder_buf.remove(idx))
    }

    /// Evaluates whether the minimum picture in `reorder_buf` meets
    /// Annex C.4.5.3 bumping criteria against `snap`.
    #[inline]
    fn should_bump_one(&self, snap: &FrameDpbSnapshot) -> bool {
        let Some(idx) = self.min_reorder_index() else {
            return false;
        };
        let min = &self.reorder_buf[idx];
        let prior_seq = min.seq_num.wrapping_sub(self.output_seq_num) < 0;
        let dpb_full = self.dpb_fullness(snap) > snap.dpb_size;
        let exceed_max_reorder = snap.max_num_reorder_frames >= 0
            && (self.reorder_buf.len() as i32) > snap.max_num_reorder_frames;
        prior_seq || dpb_full || exceed_max_reorder
    }

    /// Pushes a retired frame into either FIFO pass-through or display-order
    /// buffering according to `snap.reorder_pictures`, running this frame's
    /// single-picture Annex C.4.5.3 bump into `fifo_buf` when ready.
    pub fn push_frame(
        &mut self,
        pic: PicReader,
        buffer_info: SBufferedBufferInfo,
        poc: i32,
        snap: &FrameDpbSnapshot,
    ) {
        let frame_id = pic.frame_id();
        let new_seq = self.prev_core_seq_num != snap.core_seq_num || snap.has_mmco5;
        if !snap.reorder_pictures {
            if snap.no_output_of_prior_pics {
                self.reorder_buf.clear();
            } else {
                while let Some(q) = self.pop_min_reorder() {
                    self.fifo_buf.push_back(q);
                }
            }
            if new_seq {
                self.output_seq_num = self.output_seq_num.wrapping_add(1);
                self.prev_core_seq_num = snap.core_seq_num;
            }
            self.fifo_buf.push_back(QueuedPicture {
                pic,
                buffer_info,
                frame_crop: snap.frame_crop,
                poc,
                seq_num: self.output_seq_num,
                frame_id,
            });
            return;
        }

        if new_seq {
            self.output_seq_num = self.output_seq_num.wrapping_add(1);
            self.prev_core_seq_num = snap.core_seq_num;
            if snap.no_output_of_prior_pics {
                self.reorder_buf.clear();
            }
        }
        self.reorder_buf.push(QueuedPicture {
            pic,
            buffer_info,
            frame_crop: snap.frame_crop,
            poc,
            seq_num: self.output_seq_num,
            frame_id,
        });
        if self.should_bump_one(snap)
            && let Some(q) = self.pop_min_reorder()
        {
            self.fifo_buf.push_back(q);
        }
    }

    /// Applies sequence-boundary and buffer-clearing signals from a frame that
    /// was marked on the frontend but dropped from display output (e.g. failed
    /// decode under `ERROR_CON_DISABLE` or worker panic), preventing subsequent
    /// post-MMCO5 or post-`no_output_of_prior_pics` frames from sorting ahead of
    /// earlier buffered pictures.
    pub fn apply_dropped_frame_signals(&mut self, snap: &FrameDpbSnapshot) {
        let new_seq = self.prev_core_seq_num != snap.core_seq_num || snap.has_mmco5;
        if new_seq {
            self.output_seq_num = self.output_seq_num.wrapping_add(1);
            self.prev_core_seq_num = snap.core_seq_num;
        }
        if snap.no_output_of_prior_pics {
            self.reorder_buf.clear();
        }
    }

    /// Pops the next ready picture in display order from `fifo_buf` (which
    /// holds already-bumped and non-reordering frames), or drains
    /// `reorder_buf` in POC/sequence order when `is_flush` is set.
    pub fn pop_ready(&mut self, is_flush: bool) -> Option<QueuedPicture> {
        if let Some(q) = self.fifo_buf.pop_front() {
            return Some(q);
        }
        if is_flush {
            return self.pop_min_reorder();
        }
        None
    }
}

#[cfg(test)]
fn make_finalized_reader(frame_id: u64, _poc: i32, fill: u8) -> PicReader {
    let mut pic = crate::decoder::progressive_pic::ProgressivePic::try_new(32, 32).expect("alloc");
    let (mut writer, reader) =
        crate::decoder::progressive_pic::ProgressivePic::open(&mut pic, frame_id, true)
            .expect("open");
    writer.fill_active_planes(fill);
    writer.finish();
    reader
}

#[cfg(test)]
mod miri_tests {
    use super::*;
    use crate::decoder::progressive_pic::ProgressivePic;

    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    #[test]
    fn send_sync_bounds() {
        assert_send::<FrameDpbSnapshot>();
        assert_sync::<FrameDpbSnapshot>();
        assert_send::<QueuedPicture>();
        assert_sync::<QueuedPicture>();
        assert_send::<OutputHandle>();
        assert_sync::<OutputHandle>();
        assert_send::<ReorderQueue>();
        assert_sync::<ReorderQueue>();
    }

    #[test]
    fn stamp_dst_planes_reader_crop_and_parse_only() {
        let reader = make_finalized_reader(1, 0, 0x3C);
        let crop = SPosOffset {
            iLeftOffset: 2,
            iTopOffset: 1,
            iRightOffset: 0,
            iBottomOffset: 0,
        };
        let mut pp_dst = [std::ptr::null(); 3];
        let mut info = SBufferInfo::default();
        info.iBufferStatus = 1;
        info.UsrData.sys_mut().iWidth = 28;
        info.UsrData.sys_mut().iHeight = 30;
        let handle =
            stamp_dst_planes_reader(&reader, &crop, &mut pp_dst, &mut info).expect("output handle");
        assert!(!pp_dst[0].is_null());
        assert_eq!(info.pDst, pp_dst);
        let planes = handle.pic.finalized_planes().expect("planes");
        assert_eq!(planes[0][handle.offsets[0]], 0x3C);
        assert_eq!(planes[1][handle.offsets[1]], 0x3C);
        assert_eq!(planes[2][handle.offsets[2]], 0x3C);

        let mut parse_pic =
            ProgressivePic::try_new_with_mode(32, 32, true).expect("alloc parse only");
        let (pw, pr) = ProgressivePic::open(&mut parse_pic, 0, true).expect("open");
        pw.finish();
        assert!(stamp_dst_planes_reader(&pr, &crop, &mut pp_dst, &mut info).is_none());
        assert_eq!(pp_dst, [std::ptr::null(); 3]);
        assert_eq!(info.pDst, [std::ptr::null(); 3]);
        assert_eq!(info.iBufferStatus, 0);

        let mut aborted_pic = ProgressivePic::try_new(32, 32).expect("alloc");
        let (pw, aborted) = ProgressivePic::open(&mut aborted_pic, 2, true).expect("open");
        pw.abort();
        for (r, c, w, h) in [
            (&aborted, SPosOffset::default(), 32, 32),
            (&reader, SPosOffset { iLeftOffset: -1, ..Default::default() }, 16, 16),
            (&reader, SPosOffset { iTopOffset: i32::MAX, ..Default::default() }, 16, 16),
            (&reader, SPosOffset::default(), 16, -16),
        ] {
            info.iBufferStatus = 1;
            info.UsrData.sys_mut().iWidth = w;
            info.UsrData.sys_mut().iHeight = h;
            assert!(stamp_dst_planes_reader(r, &c, &mut pp_dst, &mut info).is_none());
            assert_eq!(pp_dst, [std::ptr::null(); 3]);
            assert_eq!(info.pDst, [std::ptr::null(); 3]);
            assert_eq!(info.iBufferStatus, 0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reorder_bumping_dpb_fullness_by_frame_id_and_max_reorder() {
        let mut rq = ReorderQueue::new();

        // Frame 1 (id=1, POC=8) is still a reference, so |R| + |W \ R| stays 1 <= dpb_size=2.
        let r1 = make_finalized_reader(1, 8, 1);
        let mut snap1 = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 2,
            max_num_reorder_frames: -1,
            core_seq_num: 1,
            ..Default::default()
        };
        snap1.add_ref_frame_id(1);
        snap1.add_ref_frame_id(1); // deduplicated (short + long lists)
        assert_eq!(snap1.dpb_ref_count, 1);
        rq.push_frame(r1, SBufferedBufferInfo::default(), 8, &snap1);
        assert_eq!(rq.dpb_fullness(&snap1), 1);
        assert!(rq.pop_ready(false).is_none());

        // Frame 2 (id=2, POC=4) is also referenced, so fullness = 2 <= 2 -> still buffered.
        let r2 = make_finalized_reader(2, 4, 2);
        let mut snap2 = snap1;
        snap2.add_ref_frame_id(2);
        rq.push_frame(r2, SBufferedBufferInfo::default(), 4, &snap2);
        assert_eq!(rq.dpb_fullness(&snap2), 2);
        assert!(rq.pop_ready(false).is_none());

        // Frame 3 (id=3, POC=2) arrives while id=1,2 are still waiting (1 evicted from R, 3 added -> |R|=2, W={1,2,3} -> fullness 3 > 2).
        let r3 = make_finalized_reader(3, 2, 3);
        let mut snap3 = snap1;
        snap3.dpb_ref_count = 0;
        snap3.add_ref_frame_id(2);
        snap3.add_ref_frame_id(3);
        rq.push_frame(r3, SBufferedBufferInfo::default(), 2, &snap3);
        assert_eq!(rq.dpb_fullness(&snap3), 3);
        let out1 = rq.pop_ready(false).expect("emit POC 2");
        assert_eq!(out1.poc, 2);

        // `max_num_reorder_frames = 1` bumps POC 4 when pushing a 3rd frame (`reorder_buf` len 3 > 1).
        let r4 = make_finalized_reader(4, 10, 4);
        let mut snap_vui = snap3;
        snap_vui.dpb_size = 16;
        snap_vui.max_num_reorder_frames = 1;
        rq.push_frame(r4, SBufferedBufferInfo::default(), 10, &snap_vui);
        let out2 = rq.pop_ready(false).expect("emit POC 4");
        assert_eq!(out2.poc, 4);

        // Remaining frames stay buffered until EOS flush.
        assert!(rq.pop_ready(false).is_none());
        let out3 = rq.pop_ready(true).expect("flush POC 8");
        assert_eq!(out3.poc, 8);
        let out4 = rq.pop_ready(true).expect("flush POC 10");
        assert_eq!(out4.poc, 10);
        assert!(rq.pop_ready(true).is_none());
        assert!(rq.is_empty());
    }

    #[test]
    fn sequence_boundary_mmco5_and_no_output_of_prior_pics() {
        let mut rq = ReorderQueue::new();
        let snap_seq1 = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 8,
            max_num_reorder_frames: -1,
            core_seq_num: 1,
            ..Default::default()
        };
        rq.push_frame(
            make_finalized_reader(10, 6, 10),
            SBufferedBufferInfo::default(),
            6,
            &snap_seq1,
        );
        assert!(rq.pop_ready(false).is_none());

        // MMCO 5 ends the sequence cleanly without discarding the prior frame: POC 6 emits before new POC 0.
        let snap_mmco5 = FrameDpbSnapshot {
            has_mmco5: true,
            ..snap_seq1
        };
        rq.push_frame(
            make_finalized_reader(11, 0, 11),
            SBufferedBufferInfo::default(),
            0,
            &snap_mmco5,
        );
        let first = rq.pop_ready(false).expect("prior seq");
        assert_eq!(first.frame_id, 10);

        // New IDR with `no_output_of_prior_pics` drops frame 11 before emitting frame 12.
        let snap_clear = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 4,
            max_num_reorder_frames: 0,
            core_seq_num: 2,
            no_output_of_prior_pics: true,
            ..Default::default()
        };
        rq.push_frame(
            make_finalized_reader(12, 0, 12),
            SBufferedBufferInfo::default(),
            0,
            &snap_clear,
        );
        assert_eq!(rq.len(), 1);
        let out = rq.pop_ready(true).expect("only frame 12 remains");
        assert_eq!(out.frame_id, 12);
    }

    #[test]
    fn push_frame_bumps_ready_frames_before_no_output_of_prior_pics() {
        let mut rq = ReorderQueue::new();
        let snap_seq1 = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 16,
            max_num_reorder_frames: 2,
            core_seq_num: 1,
            ..Default::default()
        };
        // Push 5 reordering frames without calling `pop_ready` in between.
        // With `max_num_reorder_frames = 2`, frames 3, 4, and 5 each bump the lowest POC
        // (2, 4, 6) into `fifo_buf`, leaving 2 pictures (POC 8, 10) in `reorder_buf`.
        for (idx, poc) in [(1, 10), (2, 4), (3, 2), (4, 8), (5, 6)] {
            rq.push_frame(
                make_finalized_reader(idx, poc, idx as u8),
                SBufferedBufferInfo::default(),
                poc,
                &snap_seq1,
            );
        }

        // An IDR with `no_output_of_prior_pics` clears `reorder_buf` (POC 8, 10)
        // without dropping the 3 already-bumped pictures sitting in `fifo_buf`.
        let snap_clear = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 16,
            max_num_reorder_frames: 2,
            core_seq_num: 2,
            no_output_of_prior_pics: true,
            ..Default::default()
        };
        rq.push_frame(
            make_finalized_reader(6, 0, 6),
            SBufferedBufferInfo::default(),
            0,
            &snap_clear,
        );

        let ids: Vec<u64> = std::iter::from_fn(|| rq.pop_ready(true))
            .map(|q| q.frame_id)
            .collect();
        assert_eq!(ids, vec![3, 2, 5, 6]);
    }

    #[test]
    fn non_reordering_fifo_burst_and_mode_switch() {
        let mut rq = ReorderQueue::new();
        let snap_re = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 8,
            max_num_reorder_frames: -1,
            core_seq_num: 1,
            ..Default::default()
        };
        rq.push_frame(
            make_finalized_reader(1, 4, 1),
            SBufferedBufferInfo::default(),
            4,
            &snap_re,
        );
        rq.push_frame(
            make_finalized_reader(2, 2, 2),
            SBufferedBufferInfo::default(),
            2,
            &snap_re,
        );

        // Switch to non-reordering (`reorder_pictures = false`): queued frames drain into FIFO in POC order first.
        let snap_fifo = FrameDpbSnapshot {
            reorder_pictures: false,
            core_seq_num: 2,
            ..Default::default()
        };
        rq.push_frame(
            make_finalized_reader(3, 0, 3),
            SBufferedBufferInfo::default(),
            0,
            &snap_fifo,
        );
        rq.push_frame(
            make_finalized_reader(4, 2, 4),
            SBufferedBufferInfo::default(),
            2,
            &snap_fifo,
        );

        let ids: Vec<u64> = std::iter::from_fn(|| rq.pop_ready(false))
            .map(|q| q.frame_id)
            .collect();
        assert_eq!(ids, vec![2, 1, 3, 4]);
    }

    #[test]
    fn evict_oldest_fifo_above_keeps_newest_ready_frames() {
        let mut rq = ReorderQueue::new();
        let snap = FrameDpbSnapshot {
            reorder_pictures: false,
            core_seq_num: 1,
            ..Default::default()
        };
        for id in 1..=5u64 {
            rq.push_frame(
                make_finalized_reader(id, id as i32, id as u8),
                SBufferedBufferInfo::default(),
                id as i32,
                &snap,
            );
        }
        assert_eq!(rq.fifo_len(), 5);
        assert_eq!(rq.evict_oldest_fifo_above(2), 3);
        assert_eq!(rq.fifo_len(), 2);
        let ids: Vec<u64> = std::iter::from_fn(|| rq.pop_ready(false))
            .map(|q| q.frame_id)
            .collect();
        assert_eq!(ids, vec![4, 5]);
    }

    #[test]
    fn apply_dropped_frame_signals_prevents_mmco5_inversion_and_clears_prior_pics() {
        // 1) Dropped MMCO5 frame must still bump `output_seq_num` so subsequent
        //    post-MMCO5 pictures (POC 0) do not sort ahead of pre-MMCO5 POC 4.
        let mut rq = ReorderQueue::new();
        let snap_base = FrameDpbSnapshot {
            reorder_pictures: true,
            dpb_size: 8,
            max_num_reorder_frames: 4,
            core_seq_num: 1,
            ..Default::default()
        };
        rq.push_frame(
            make_finalized_reader(1, 4, 1),
            SBufferedBufferInfo::default(),
            4,
            &snap_base,
        );
        let snap_dropped_mmco5 = FrameDpbSnapshot {
            has_mmco5: true,
            ..snap_base
        };
        rq.apply_dropped_frame_signals(&snap_dropped_mmco5);
        rq.push_frame(
            make_finalized_reader(2, 0, 2),
            SBufferedBufferInfo::default(),
            0,
            &snap_base,
        );
        let ids: Vec<u64> = std::iter::from_fn(|| rq.pop_ready(true))
            .map(|q| q.frame_id)
            .collect();
        assert_eq!(ids, vec![1, 2]);

        // 2) Dropped IDR with `no_output_of_prior_pics = true` must clear
        //    buffered pre-IDR frames from `reorder_buf`.
        rq.push_frame(
            make_finalized_reader(3, 6, 3),
            SBufferedBufferInfo::default(),
            6,
            &snap_base,
        );
        let snap_dropped_idr = FrameDpbSnapshot {
            core_seq_num: 2,
            no_output_of_prior_pics: true,
            ..snap_base
        };
        rq.apply_dropped_frame_signals(&snap_dropped_idr);
        rq.push_frame(
            make_finalized_reader(4, 0, 4),
            SBufferedBufferInfo::default(),
            0,
            &FrameDpbSnapshot {
                core_seq_num: 2,
                ..snap_base
            },
        );
        let ids2: Vec<u64> = std::iter::from_fn(|| rq.pop_ready(true))
            .map(|q| q.frame_id)
            .collect();
        assert_eq!(ids2, vec![4]);
    }
}
