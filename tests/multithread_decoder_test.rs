// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! Integration tests for frame-pipelined multithreaded H.264 decoding (`threads ∈ 0..=8`).

#[path = "common/mod.rs"]
mod common;

use common::Sha1Hasher;
use openh264rs::api::codec_api::*;
use openh264rs::split_annexb_units;
use std::ffi::{CStr, c_char, c_void};
use std::sync::Mutex;
use std::thread::ThreadId;

#[derive(Clone, Copy)]
enum MtFeed {
    WholeAuDecode,
    PerNalDecode,
    WholeAuNoDelay,
    MultiAuChunks(usize),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct FrameOut {
    width: i32,
    height: i32,
    sha1: String,
    timestamp: u64,
}

fn pixels_only(frames: &[FrameOut]) -> Vec<(i32, i32, &str)> {
    frames
        .iter()
        .map(|f| (f.width, f.height, f.sha1.as_str()))
        .collect()
}

const ALLOWED_ERROR_BITS: i32 = DECODING_STATE::dsRefLost.0
    | DECODING_STATE::dsBitstreamError.0
    | DECODING_STATE::dsNoParamSets.0
    | DECODING_STATE::dsDataErrorConcealed.0;

fn make_mt_decoder(threads: i32, ec: ERROR_CON_IDC) -> Decoder {
    let mut dec = Decoder::new();
    assert_eq!(dec.set_num_of_threads(threads), CM_RESULT_SUCCESS);
    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.eEcActiveIdc = ec;
    param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
    assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);
    if threads >= 2 && std::thread::available_parallelism().map_or(1, |n| n.get()) >= 2 {
        assert!(
            dec.num_of_threads() >= 2,
            "expected MT threads >= 2 when requested {threads}, got {}",
            dec.num_of_threads()
        );
    }
    dec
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

/// Asserts that `sub` is a non-empty order-preserving subsequence of `expected`
/// (used for multi-AU-per-call tests where surplus ready frames are evicted
/// under the 1-AU-per-call output contract).
fn assert_ordered_pixel_subsequence(
    label: &str,
    sub: &[(i32, i32, &str)],
    expected: &[(i32, i32, &str)],
) {
    assert!(
        !sub.is_empty(),
        "{label}: expected at least one output frame"
    );
    let mut pos = 0usize;
    for frame in sub {
        let rel = expected[pos..].iter().position(|e| e == frame);
        assert!(
            rel.is_some(),
            "{label}: frame {:?} not found in display order at/after index {pos}",
            frame
        );
        pos += rel.unwrap() + 1;
    }
}

fn collect_frame(
    dec: &Decoder,
    ret: DECODING_STATE,
    info: &SBufferInfo,
    hash_concealed: bool,
    frames: &mut Vec<FrameOut>,
    call_log: &mut Vec<(i32, i32)>,
) {
    call_log.push((ret.0, info.iBufferStatus));
    if (hash_concealed || ret == DECODING_STATE::dsErrorFree) && info.iBufferStatus == 1 {
        let mut h = Sha1Hasher::new();
        common::update_hash_from_frame(&mut h, dec, info);
        let sys = info.UsrData.sys();
        frames.push(FrameOut {
            width: sys.iWidth,
            height: sys.iHeight,
            sha1: h.digest(),
            timestamp: info.uiOutYuvTimeStamp,
        });
    }
}

fn flush_eos(
    dec: &mut Decoder,
    no_delay: bool,
    hash_concealed: bool,
    call_decode_none: bool,
    frames: &mut Vec<FrameOut>,
    call_log: &mut Vec<(i32, i32)>,
) -> i32 {
    let mut state_union = 0i32;
    dec.set_end_of_stream(true);
    if call_decode_none {
        let mut info = SBufferInfo::default();
        let st = if no_delay {
            dec.decode_no_delay(None, &mut info)
        } else {
            dec.decode(None, &mut info)
        };
        state_union |= st.0;
        collect_frame(dec, st, &info, hash_concealed, frames, call_log);
    }
    for _ in 0..dec.frames_remaining().max(0) {
        let mut info = SBufferInfo::default();
        let st = dec.flush(&mut info);
        state_union |= st.0;
        collect_frame(dec, st, &info, hash_concealed, frames, call_log);
    }
    assert_eq!(dec.frames_remaining(), 0);
    state_union
}

fn decode_aus_and_flush(
    dec: &mut Decoder,
    aus: &[&[u8]],
    start_idx: usize,
    no_delay: bool,
    hash_concealed: bool,
) -> (Vec<FrameOut>, i32) {
    let mut frames = Vec::new();
    let mut unused = Vec::new();
    let mut state_union = 0i32;
    for (i, &au) in aus.iter().enumerate() {
        let mut info = SBufferInfo::default();
        info.uiInBsTimeStamp = ((start_idx + i) as u64 + 1) * 1000;
        let st = if no_delay {
            dec.decode_no_delay(Some(au), &mut info)
        } else {
            dec.decode(Some(au), &mut info)
        };
        state_union |= st.0;
        collect_frame(dec, st, &info, hash_concealed, &mut frames, &mut unused);
    }
    state_union |= flush_eos(
        dec,
        no_delay,
        hash_concealed,
        true,
        &mut frames,
        &mut unused,
    );
    (frames, state_union)
}

fn assert_damaged_mt_ok(
    label: &str,
    got_frames: &[FrameOut],
    got_state: i32,
    ec: ERROR_CON_IDC,
    ref_has_frames: bool,
) {
    assert_ne!(got_state, 0, "{label}: expected non-zero DECODING_STATE");
    assert_eq!(
        got_state & !ALLOWED_ERROR_BITS,
        0,
        "{label}: unexpected fatal DECODING_STATE bits: {got_state:#x}"
    );
    if ec != ERROR_CON_IDC::ERROR_CON_DISABLE && ref_has_frames {
        assert!(!got_frames.is_empty(), "{label}: expected output under EC");
        assert!(
            got_frames.iter().all(|f| f.width > 0 && f.height > 0),
            "{label}: invalid frame dimensions"
        );
    }
}

fn run_stream_with(
    data: &[u8],
    threads: i32,
    ec: ERROR_CON_IDC,
    feed: MtFeed,
    hash_concealed: bool,
    call_decode_none_at_eos: bool,
) -> (
    Vec<FrameOut>,
    Vec<(i32, i32)>,
    i32,
    Option<SDecoderStatistics>,
) {
    let mut dec = make_mt_decoder(threads, ec);
    let mut frames = Vec::new();
    let mut call_log = Vec::new();
    let mut state_union = 0i32;

    match feed {
        MtFeed::WholeAuDecode => {
            for (idx, au) in common::split_access_units(data).into_iter().enumerate() {
                let mut info = SBufferInfo::default();
                info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
                let st = dec.decode(Some(au), &mut info);
                state_union |= st.0;
                collect_frame(&dec, st, &info, hash_concealed, &mut frames, &mut call_log);
            }
        }
        MtFeed::PerNalDecode => {
            for (idx, unit) in split_annexb_units(data).enumerate() {
                let mut info = SBufferInfo::default();
                info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
                let st = dec.decode(Some(unit), &mut info);
                state_union |= st.0;
                collect_frame(&dec, st, &info, hash_concealed, &mut frames, &mut call_log);

                let mut info = SBufferInfo::default();
                let st = dec.decode(None, &mut info);
                state_union |= st.0;
                collect_frame(&dec, st, &info, hash_concealed, &mut frames, &mut call_log);
            }
        }
        MtFeed::WholeAuNoDelay => {
            for (idx, au) in common::split_access_units(data).into_iter().enumerate() {
                let mut info = SBufferInfo::default();
                info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
                let st = dec.decode_no_delay(Some(au), &mut info);
                state_union |= st.0;
                collect_frame(&dec, st, &info, hash_concealed, &mut frames, &mut call_log);
            }
        }
        MtFeed::MultiAuChunks(chunk_aus) => {
            let aus = common::split_access_units(data);
            let mut chunk_buf = Vec::new();
            for (idx, group) in aus.chunks(chunk_aus.max(1)).enumerate() {
                chunk_buf.clear();
                for au in group {
                    chunk_buf.extend_from_slice(au);
                }
                let mut info = SBufferInfo::default();
                info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
                let st = dec.decode(Some(&chunk_buf), &mut info);
                state_union |= st.0;
                collect_frame(&dec, st, &info, hash_concealed, &mut frames, &mut call_log);
            }
        }
    }

    state_union |= flush_eos(
        &mut dec,
        matches!(feed, MtFeed::WholeAuNoDelay),
        hash_concealed,
        call_decode_none_at_eos,
        &mut frames,
        &mut call_log,
    );
    let stats = dec.statistics();
    dec.uninitialize();
    (frames, call_log, state_union, stats)
}

fn encode_synthetic_stream(
    width: usize,
    height: usize,
    frame_count: usize,
    gop_size: u32,
    slice_num: u32,
    base_qp: i32,
    frame_offset: usize,
    high_contrast: bool,
) -> Vec<Vec<u8>> {
    let mut enc = Encoder::new();
    let mut param = SEncParamExt::default();
    if high_contrast {
        assert_eq!(enc.default_params(&mut param), CM_RESULT_SUCCESS);
    }
    param.iUsageType = EUsageType::CAMERA_VIDEO_REAL_TIME;
    param.iPicWidth = width as i32;
    param.iPicHeight = height as i32;
    param.fMaxFrameRate = 30.0;
    param.iRCMode = RC_MODES::RC_OFF_MODE;
    param.uiIntraPeriod = gop_size;
    param.iSpatialLayerNum = 1;
    param.sSpatialLayers[0].iVideoWidth = width as i32;
    param.sSpatialLayers[0].iVideoHeight = height as i32;
    param.sSpatialLayers[0].fFrameRate = 30.0;
    param.sSpatialLayers[0].iDLayerQp = base_qp;
    param.sSpatialLayers[0].iSpatialBitrate = 400_000;
    if slice_num > 1 {
        param.sSpatialLayers[0].sSliceArgument.uiSliceMode = SliceModeEnum::SM_FIXEDSLCNUM_SLICE;
        param.sSpatialLayers[0].sSliceArgument.uiSliceNum = slice_num;
    }
    assert_eq!(enc.initialize_ext(&param), CM_RESULT_SUCCESS);

    let mut aus = Vec::with_capacity(frame_count);
    let mut yuv = vec![128u8; width * height * 3 / 2];
    let uv_w = width / 2;
    let uv_h = height / 2;
    let u_off = width * height;
    let v_off = u_off + uv_w * uv_h;

    for f in 0..frame_count {
        let seed = f + frame_offset;
        for y in 0..height {
            for x in 0..width {
                yuv[y * width + x] = if high_contrast {
                    let v = (((x / 8) ^ (y / 8)) & 1) * 180 + 30;
                    (v + ((x * 3 + y * 5 + seed * 7) & 0x1f)) as u8
                } else {
                    ((x * 5 + y * 9 + seed * 29) & 0xFF) as u8
                };
            }
        }
        if !high_contrast {
            for y in 0..uv_h {
                for x in 0..uv_w {
                    yuv[u_off + y * uv_w + x] = (64 + ((x * 7 + seed * 17) & 0x7F)) as u8;
                    yuv[v_off + y * uv_w + x] = (96 + ((y * 11 + seed * 23) & 0x7F)) as u8;
                }
            }
        }
        let pic = SourcePicture::from_i420(&yuv, width as i32, height as i32)
            .with_timestamp((f as i64) * 33);
        let mut info = SFrameBSInfo::default();
        assert_eq!(enc.encode_frame(&pic, &mut info), 0);
        let bs: Vec<u8> = info
            .layers()
            .iter()
            .flat_map(|lay| lay.nals(&enc))
            .flatten()
            .copied()
            .collect();
        assert!(!bs.is_empty());
        aus.push(bs);
    }
    assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);
    aus
}

#[test]
pub(crate) fn test_thread_option_clamping_lifecycle_and_parse_only() {
    let cap = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 8) as i32)
        .unwrap_or(1);

    let mut dec = Decoder::new();
    assert_eq!(dec.num_of_threads(), 0);

    // Default `uiCpuLoad = 2` leaves thread count 0; `NUM_OF_THREADS` controls it.
    let mut init_param = SDecodingParam::default();
    init_param.uiTargetDqLayer = u8::MAX;
    init_param.uiCpuLoad = 2;
    assert_eq!(dec.initialize(&init_param), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), 0);
    assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS);

    assert_eq!(dec.set_num_of_threads(-5), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), 0);

    assert_eq!(dec.set_num_of_threads(0), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), 0);

    assert_eq!(dec.set_num_of_threads(1), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), 1);

    assert_eq!(dec.set_num_of_threads(4), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), 4.min(cap));

    assert_eq!(dec.set_num_of_threads(64), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), cap);

    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.uiCpuLoad = 1;
    assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), cap);

    // Reject post-initialize changes without mutating active count.
    assert_eq!(dec.set_num_of_threads(0), CM_INIT_PARA_ERROR);
    assert_eq!(dec.set_num_of_threads(2), CM_INIT_PARA_ERROR);
    assert_eq!(dec.num_of_threads(), cap);

    // Re-configuration works again after uninitialize().
    assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS);
    assert_eq!(dec.set_num_of_threads(4), CM_RESULT_SUCCESS);
    let expected = 4.min(cap);
    assert_eq!(dec.num_of_threads(), expected);

    // Parse-only initialization reports num_of_threads() == 0 while active.
    let mut parse_param = SDecodingParam::default();
    parse_param.uiTargetDqLayer = u8::MAX;
    parse_param.bParseOnly = true;
    assert_eq!(dec.initialize(&parse_param), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), 0);
    assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS);
    assert_eq!(dec.num_of_threads(), expected);
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_clean_streams_bit_exact_parity_across_thread_counts() {
    let assets: &[(&str, bool)] = &[
        ("BA_MW_D.264", true),
        ("BA1_Sony_D.jsv", false),
        ("Cisco_Men_whisper_640x320_CABAC_Bframe_9.264", false),
        ("Cisco_Men_whisper_640x320_CAVLC_Bframe_9.264", false),
        ("cqm8x8_cabac_inter_176x144.264", true),
        ("cqm8x8_intra_176x144.264", false),
        ("QCIF_2P_I_allIPCM.264", false),
        ("CABA2_SVA_B.264", false),
        ("CABA3_SVA_B.264", false),
        ("MIDR_MW_D.264", false),
        ("high_cabac_bpyramid_176x144.264", false),
        ("high_cabac_temporal_mmco_176x144.264", false),
        ("high_cavlc_cqm_bpyramid_176x144.264", false),
        ("high_weightp_weightb_fade_176x144.264", false),
        ("high_cavlc_slices4_partitions_176x144.264", true),
        ("high_crop_nodeblock_174x142.264", false),
        ("multislice_weighted_176x144.264", false),
        ("narrow_16x16.264", false),
        ("Zhling_1280x720.264", false),
        (
            "Cisco_Adobe_PDF_sample_a_1024x768_CAVLC_Bframe_9.264",
            false,
        ),
    ];

    for (asset_idx, &(asset, also_per_nal)) in assets.iter().enumerate() {
        let data = common::read_stream(asset);

        let (ref_frames, ref_log0, ref_state0, ref_stats0) = run_stream_with(
            &data,
            0,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            MtFeed::WholeAuDecode,
            false,
            true,
        );
        assert!(
            !ref_frames.is_empty(),
            "{asset}: expected decoded frames in baseline run"
        );
        assert_eq!(
            ref_state0, 0,
            "{asset}: clean stream must report dsErrorFree"
        );
        assert!(
            ref_frames.iter().all(|f| f.timestamp > 0),
            "{asset}: expected non-zero output timestamps"
        );
        let ref_stats0 = ref_stats0.expect("statistics available");

        if asset_idx == 0 {
            // threads=0 vs threads=1 must also have identical zero-latency call timing and timestamps.
            let (frames_1, log_1, state_1, stats_1) = run_stream_with(
                &data,
                1,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::WholeAuDecode,
                false,
                true,
            );
            assert_eq!(state_1, 0);
            assert_eq!(frames_1, ref_frames, "{asset}: threads=1 frame mismatch");
            assert_eq!(
                log_1, ref_log0,
                "{asset}: threads=0 vs 1 call timing mismatch"
            );
            assert_stats_parity(
                &format!("{asset} threads=1"),
                &stats_1.expect("statistics"),
                &ref_stats0,
            );

            let (ref_nodelay_0, ref_nd_log0, _, _) = run_stream_with(
                &data,
                0,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::WholeAuNoDelay,
                false,
                true,
            );
            let (ref_nodelay_1, ref_nd_log1, _, _) = run_stream_with(
                &data,
                1,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::WholeAuNoDelay,
                false,
                true,
            );
            assert_eq!(ref_nodelay_0, ref_frames);
            assert_eq!(ref_nodelay_1, ref_frames);
            assert_eq!(
                ref_nd_log1, ref_nd_log0,
                "{asset}: threads=0 vs 1 decode_no_delay timing mismatch"
            );
        }

        let ref_per_nal = also_per_nal.then(|| {
            let (frames, _, st, _) = run_stream_with(
                &data,
                0,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::PerNalDecode,
                false,
                true,
            );
            assert_eq!(st, 0);
            assert_eq!(pixels_only(&frames), pixels_only(&ref_frames));
            frames
        });

        for threads in [2, 3, 8] {
            let (got_whole, _, st_whole, stats_whole) = run_stream_with(
                &data,
                threads,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::WholeAuDecode,
                false,
                true,
            );
            assert_eq!(
                st_whole, 0,
                "{asset}: unexpected error state at threads={threads}"
            );
            assert_eq!(
                got_whole, ref_frames,
                "{asset}: frame/timestamp mismatch (WholeAuDecode, threads={threads})"
            );
            assert_stats_parity(
                &format!("{asset} threads={threads}"),
                &stats_whole.expect("statistics"),
                &ref_stats0,
            );

            let (got_nd, _, st_nd, _) = run_stream_with(
                &data,
                threads,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::WholeAuNoDelay,
                false,
                true,
            );
            assert_eq!(
                st_nd, 0,
                "{asset}: unexpected no-delay error state at threads={threads}"
            );
            assert_eq!(
                got_nd, ref_frames,
                "{asset}: frame/timestamp mismatch (WholeAuNoDelay, threads={threads})"
            );

            let (got_multi, _, st_multi, _) = run_stream_with(
                &data,
                threads,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                MtFeed::MultiAuChunks(3),
                false,
                true,
            );
            assert_eq!(
                st_multi, 0,
                "{asset}: unexpected multi-AU error state at threads={threads}"
            );
            assert_ordered_pixel_subsequence(
                &format!("{asset} (MultiAuChunks(3), threads={threads})"),
                &pixels_only(&got_multi),
                &pixels_only(&ref_frames),
            );

            if let Some(ref want_per_nal) = ref_per_nal {
                let (got, _, st, _) = run_stream_with(
                    &data,
                    threads,
                    ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
                    MtFeed::PerNalDecode,
                    false,
                    true,
                );
                assert_eq!(st, 0);
                assert_eq!(
                    got, *want_per_nal,
                    "{asset}: per-NAL frame/timestamp mismatch at threads={threads}"
                );
            }

            if threads != 8 && (also_per_nal || asset == "high_cabac_bpyramid_176x144.264") {
                let (got_fc, _, st_fc, _) = run_stream_with(
                    &data,
                    threads,
                    ERROR_CON_IDC::ERROR_CON_FRAME_COPY,
                    MtFeed::WholeAuDecode,
                    false,
                    true,
                );
                assert_eq!(
                    st_fc, 0,
                    "{asset}: unexpected ERROR_CON_FRAME_COPY state at threads={threads}"
                );
                assert_eq!(
                    got_fc, ref_frames,
                    "{asset}: ERROR_CON_FRAME_COPY frame/timestamp mismatch at threads={threads}"
                );
            }
        }
    }
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_non_reordering_eos_drain_and_multi_au_bounded_queue() {
    // Baseline streams (`bReorderPictures == false`) must flush queued MT outputs in FIFO
    // order directly after `set_end_of_stream(true)` without requiring an extra `None` call,
    // and multi-AU calls must keep the buffered output queue bounded under the 1-AU-per-call
    // contract (matching ST's bounded-queue semantics across both single-core and multi-core).
    let data = common::read_stream("BA_MW_D.264");
    let aus = common::split_access_units(&data);
    let (expected, _, st0, _) = run_stream_with(
        &data,
        0,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::WholeAuDecode,
        false,
        true,
    );
    assert_eq!(st0, 0);
    assert_eq!(expected.len(), aus.len());

    let expected_no_none = &expected[..expected.len() - 1];
    let expected_pixels = pixels_only(&expected);

    for threads in [2, 4, 8] {
        let (got_dec_no_none, _, st_dec_no_none, _) = run_stream_with(
            &data,
            threads,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            MtFeed::WholeAuDecode,
            false,
            false,
        );
        assert_eq!(st_dec_no_none, 0);
        assert_eq!(got_dec_no_none, expected_no_none);

        let (got_nd_no_none, _, st_nd_no_none, _) = run_stream_with(
            &data,
            threads,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            MtFeed::WholeAuNoDelay,
            false,
            false,
        );
        assert_eq!(st_nd_no_none, 0);
        assert_eq!(got_nd_no_none, expected);

        let (got_multi, _, st_multi, _) = run_stream_with(
            &data,
            threads,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            MtFeed::MultiAuChunks(6),
            false,
            true,
        );
        assert_eq!(st_multi, 0);
        assert_ordered_pixel_subsequence(
            &format!("BA_MW_D MultiAuChunks(6) threads={threads}"),
            &pixels_only(&got_multi),
            &expected_pixels,
        );

        // Long multi-AU stress: feed 100 AUs in 10-AU chunks and in one 100-AU
        // blob; `frames_remaining()` must stay bounded (never growing linearly
        // with the number of multi-AU calls or AUs per call).
        let max_expected_remaining = threads + 4;
        for chunk_size in [10usize, aus.len()] {
            let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
            let mut frames = Vec::new();
            let mut log = Vec::new();
            let mut st_union = 0i32;
            for (idx, chunk) in aus.chunks(chunk_size).enumerate() {
                let mut blob = Vec::new();
                for au in chunk {
                    blob.extend_from_slice(au);
                }
                let mut info = SBufferInfo::default();
                info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
                let ret = dec.decode(Some(&blob), &mut info);
                st_union |= ret.0;
                collect_frame(&dec, ret, &info, false, &mut frames, &mut log);
                let rem = dec.frames_remaining();
                assert!(
                    rem <= max_expected_remaining,
                    "chunk_size={chunk_size} threads={threads}: unbounded backlog frames_remaining={rem} > {max_expected_remaining}"
                );
            }
            st_union |= flush_eos(&mut dec, false, false, true, &mut frames, &mut log);
            dec.uninitialize();
            assert_eq!(st_union, 0);
            assert_ordered_pixel_subsequence(
                &format!("BA_MW_D long multi-AU chunk={chunk_size} threads={threads}"),
                &pixels_only(&frames),
                &expected_pixels,
            );
        }
    }
}

#[test]
pub(crate) fn test_multislice_one_nal_per_call_split_au_merge_no_delay() {
    let aus = encode_synthetic_stream(64, 64, 12, 6, 2, 24, 0, false);
    let stream: Vec<u8> = aus.iter().flat_map(|au| au.iter().copied()).collect();
    let nals: Vec<&[u8]> = split_annexb_units(&stream).collect();
    assert!(
        nals.len() > aus.len(),
        "expected multi-slice NAL units to test split-AU merge"
    );

    let decode_one_nal_nodelay = |threads: i32| -> Vec<FrameOut> {
        let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        let (out, err) = decode_aus_and_flush(&mut dec, &nals, 0, true, false);
        assert_eq!(err, 0, "1-NAL decode_no_delay failed threads={threads}");
        dec.uninitialize();
        out
    };

    let (expected_whole, _, st0, _) = run_stream_with(
        &stream,
        0,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::WholeAuDecode,
        false,
        true,
    );
    assert_eq!(st0, 0);
    assert_eq!(expected_whole.len(), 12);

    let ref_nd = decode_one_nal_nodelay(0);
    assert_eq!(pixels_only(&ref_nd), pixels_only(&expected_whole));
    let (ref_per_nal, _, st_pn0, _) = run_stream_with(
        &stream,
        0,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::PerNalDecode,
        false,
        true,
    );
    assert_eq!(st_pn0, 0);
    assert_eq!(pixels_only(&ref_per_nal), pixels_only(&expected_whole));

    for threads in [1, 2, 4] {
        let got_nd = decode_one_nal_nodelay(threads);
        assert_eq!(
            got_nd, ref_nd,
            "1-NAL-per-call decode_no_delay frame/timestamp mismatch at threads={threads}"
        );
        let (got_per_nal, _, st, _) = run_stream_with(
            &stream,
            threads,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            MtFeed::PerNalDecode,
            false,
            true,
        );
        assert_eq!(st, 0);
        assert_eq!(
            got_per_nal, ref_per_nal,
            "per-NAL decode(Some)+decode(None) frame/timestamp mismatch at threads={threads}"
        );
    }
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_damaged_streams_mt_resilience_and_ec_output() {
    let assets = [
        "BA_MW_D_IDR_LOST.264",
        "BA_MW_D_P_LOST.264",
        "Error_I_P.264",
    ];
    let all_ec_modes = [
        ERROR_CON_IDC::ERROR_CON_DISABLE,
        ERROR_CON_IDC::ERROR_CON_FRAME_COPY,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        ERROR_CON_IDC::ERROR_CON_FRAME_COPY_CROSS_IDR,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY_CROSS_IDR_FREEZE_RES_CHANGE,
        ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
        ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR_FREEZE_RES_CHANGE,
    ];

    for asset in assets {
        let data = common::read_stream(asset);
        for ec in all_ec_modes {
            let (ref_frames, _, ref_state, _) =
                run_stream_with(&data, 1, ec, MtFeed::WholeAuDecode, true, true);
            assert_ne!(ref_state, 0);

            for threads in [2, 4] {
                let (got_frames, _, got_state, _) =
                    run_stream_with(&data, threads, ec, MtFeed::WholeAuDecode, true, true);
                assert_damaged_mt_ok(
                    &format!("{asset} ({ec:?}, threads={threads})"),
                    &got_frames,
                    got_state,
                    ec,
                    !ref_frames.is_empty(),
                );
            }
        }
    }

    // Damaged B-frame stream (drop reference B-frame AU 4 mid-GOP) across WholeAuDecode and
    // WholeAuNoDelay so genuine reference loss triggers B-frame error concealment cleanly.
    let bpyramid = common::read_stream("high_cabac_bpyramid_176x144.264");
    let b_aus = common::split_access_units(&bpyramid);
    assert!(b_aus.len() > 6);
    let mut damaged_b = Vec::new();
    for (idx, au) in b_aus.iter().enumerate() {
        if idx != 4 {
            damaged_b.extend_from_slice(au);
        }
    }
    let b_ec_modes = [
        ERROR_CON_IDC::ERROR_CON_DISABLE,
        ERROR_CON_IDC::ERROR_CON_FRAME_COPY,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        ERROR_CON_IDC::ERROR_CON_SLICE_MV_COPY_CROSS_IDR,
    ];
    for ec in b_ec_modes {
        let (ref_dec_frames, _, ref_dec_state, _) =
            run_stream_with(&damaged_b, 1, ec, MtFeed::WholeAuDecode, true, true);
        assert_ne!(
            ref_dec_state, 0,
            "dropped B-pyramid AU must trigger error state (WholeAuDecode, {ec:?})"
        );
        let (ref_nd_frames, _, ref_nd_state, _) =
            run_stream_with(&damaged_b, 1, ec, MtFeed::WholeAuNoDelay, true, true);
        assert_ne!(
            ref_nd_state, 0,
            "dropped B-pyramid AU must trigger error state (WholeAuNoDelay, {ec:?})"
        );

        for threads in [2, 4] {
            for (feed_label, feed, ref_has_frames) in [
                (
                    "WholeAuDecode",
                    MtFeed::WholeAuDecode,
                    !ref_dec_frames.is_empty(),
                ),
                (
                    "WholeAuNoDelay",
                    MtFeed::WholeAuNoDelay,
                    !ref_nd_frames.is_empty(),
                ),
            ] {
                let (got_frames, _, got_state, _) =
                    run_stream_with(&damaged_b, threads, ec, feed, true, true);
                assert_damaged_mt_ok(
                    &format!("damaged B-pyramid ({feed_label}, {ec:?}, threads={threads})"),
                    &got_frames,
                    got_state,
                    ec,
                    ref_has_frames,
                );
            }
        }
    }
}

#[test]
pub(crate) fn test_mt_recovery_after_corrupted_slice_and_truncated_no_delay() {
    // Seq 1: 4 frames (IDR + 3 P) at QP 20; truncate frame 1's slice payload so under
    // ERROR_CON_DISABLE it aborts cleanly mid-slice, then follow with routine Seq 2 (4 frames at
    // QP 36, overwriting SPS/PPS id=0 at unchanged 96x64 geometry without draining).
    let mut seq1 = encode_synthetic_stream(96, 64, 4, 16, 1, 20, 0, false);
    let seq2 = encode_synthetic_stream(96, 64, 4, 16, 1, 36, 100, false);

    // Truncate frame 1 (non-IDR P slice) mid-payload so ParseSliceHeaderSyntaxs succeeds and
    // slice-data parsing fails in worker execution, followed by clean Seq 2 IDR recovery.
    let half = seq1[1].len() / 2;
    assert!(half >= 16);
    seq1[1].truncate(half);

    let mut combined = Vec::new();
    for au in seq1.iter().chain(seq2.iter()) {
        combined.extend_from_slice(au);
    }

    let (ref_frames, _, ref_state, _) = run_stream_with(
        &combined,
        1,
        ERROR_CON_IDC::ERROR_CON_DISABLE,
        MtFeed::WholeAuDecode,
        true,
        true,
    );
    assert_ne!(ref_state, 0);
    assert!(ref_frames.len() >= 5, "IDR1 + Seq2 must emit cleanly");

    for threads in [2, 4] {
        let (got_frames, _, got_state, _) = run_stream_with(
            &combined,
            threads,
            ERROR_CON_IDC::ERROR_CON_DISABLE,
            MtFeed::WholeAuDecode,
            true,
            true,
        );
        assert_damaged_mt_ok(
            &format!("threads={threads}"),
            &got_frames,
            got_state,
            ERROR_CON_IDC::ERROR_CON_DISABLE,
            false,
        );
        assert!(got_frames.len() >= 5, "threads={threads}: IDR1 + Seq2");
        assert_eq!(
            &got_frames[got_frames.len() - 4..],
            &ref_frames[ref_frames.len() - 4..],
            "threads={threads}: seq2 recovery frames must be bit-exact"
        );
    }

    // Truncated frame in `decode_no_delay` under both ERROR_CON_DISABLE and ERROR_CON_SLICE_COPY.
    let mut trunc_au = seq2[0].clone();
    trunc_au.truncate(trunc_au.len() / 2);
    let mut trunc_seq: Vec<&[u8]> = vec![&trunc_au];
    trunc_seq.extend(seq2[1..].iter().map(Vec::as_slice));
    for ec in [
        ERROR_CON_IDC::ERROR_CON_DISABLE,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
    ] {
        for threads in [2, 4] {
            let mut dec = make_mt_decoder(threads, ec);
            let (got_t, got_err) = decode_aus_and_flush(&mut dec, &trunc_seq, 0, true, true);
            dec.uninitialize();
            assert_damaged_mt_ok(
                &format!("truncated decode_no_delay ({ec:?}, threads={threads})"),
                &got_t,
                got_err,
                ec,
                true,
            );
        }
    }
}

#[test]
pub(crate) fn test_repeated_inter_resolution_switches_and_lost_ref_mt() {
    // 15 repeated mid-stream resolution switches with inter-frame P references in flight
    // (96x64 <-> 48x32, gop_size=3, 6 frames per segment) verifying pool reallocation without
    // stalls, stats drift, or timestamp mismatch.
    let seg_a = encode_synthetic_stream(96, 64, 6, 3, 1, 24, 0, false);
    let seg_b = encode_synthetic_stream(48, 32, 6, 3, 1, 28, 20, false);
    let mut switched = Vec::new();
    for round in 0..16 {
        let seg = if round % 2 == 0 { &seg_a } else { &seg_b };
        for au in seg {
            switched.extend_from_slice(au);
        }
    }

    let (expected_sw, _, st1, stats1) = run_stream_with(
        &switched,
        1,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::WholeAuDecode,
        false,
        true,
    );
    assert_eq!(st1, 0);
    assert_eq!(expected_sw.len(), 96);
    let stats1 = stats1.expect("statistics");
    // Initial transition (`0x0 -> 96x64`) counts as 1 plus 15 subsequent switches.
    assert_eq!(stats1.uiResolutionChangeTimes, 16);

    for run_idx in 0..4 {
        let (got, _, st, stats) = run_stream_with(
            &switched,
            4,
            ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            MtFeed::WholeAuDecode,
            false,
            true,
        );
        assert_eq!(st, 0);
        assert_eq!(got, expected_sw);
        assert_stats_parity(
            &format!("res-switch run {run_idx}"),
            &stats.expect("statistics"),
            &stats1,
        );
    }

    // P-frame referencing a missing IDR (after feeding only the first SPS/PPS + P slices)
    // and a truncated IDR must both return non-zero error state cleanly without hanging.
    let mut sps_pps_plus_p = Vec::new();
    for unit in split_annexb_units(&seg_a[0]) {
        let nal_type = unit
            .iter()
            .copied()
            .skip_while(|&b| b == 0)
            .nth(1)
            .map(|b| b & 0x1F);
        if matches!(nal_type, Some(7 | 8)) {
            sps_pps_plus_p.extend_from_slice(unit);
        }
    }
    sps_pps_plus_p.extend_from_slice(&seg_a[1]);
    sps_pps_plus_p.extend_from_slice(&seg_a[2]);
    let (_, _, st_missing_idr, _) = run_stream_with(
        &sps_pps_plus_p,
        4,
        ERROR_CON_IDC::ERROR_CON_DISABLE,
        MtFeed::WholeAuDecode,
        true,
        true,
    );
    assert_ne!(st_missing_idr, 0);

    let trunc_idr: Vec<u8> = seg_a[0].iter().take(seg_a[0].len() / 3).copied().collect();
    let (_, _, st_lost, _) = run_stream_with(
        &trunc_idr,
        4,
        ERROR_CON_IDC::ERROR_CON_DISABLE,
        MtFeed::WholeAuNoDelay,
        true,
        true,
    );
    assert_ne!(st_lost, 0);
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_numref_change_and_eos_reuse_multithreaded() {
    let data = common::read_stream("num_ref_change_320x192.264");
    let (expected, _, st1, _) = run_stream_with(
        &data,
        1,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::WholeAuDecode,
        false,
        true,
    );
    assert_eq!(st1, 0);
    assert_eq!(expected.len(), 48);

    // Repeat the num_ref_frames switching stream across multiple passes to verify
    // shrink/grow transitions and multi-sequence EOS reuse (crbug.com/586589228).
    let aus = common::split_access_units(&data);
    for threads in [2, 4] {
        let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        for pass in 0..3 {
            dec.set_end_of_stream(false);
            let (got, err) = decode_aus_and_flush(&mut dec, &aus, 0, false, false);
            assert_eq!(err, 0, "threads={threads}, pass={pass}");
            assert_eq!(got, expected, "threads={threads}, pass={pass}");
        }
        dec.uninitialize();
    }
}

#[test]
pub(crate) fn test_decoder_send_midstream_remaining_and_trace_thread_affinity() {
    let aus = encode_synthetic_stream(64, 64, 24, 8, 1, 24, 0, false);
    let stream: Vec<u8> = aus.iter().flat_map(|au| au.iter().copied()).collect();
    let (expected, _, st1, _) = run_stream_with(
        &stream,
        1,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::WholeAuDecode,
        false,
        true,
    );
    assert_eq!(st1, 0);
    assert_eq!(expected.len(), 24);

    // Move an initialized MT decoder with active workers + buffered frames across threads.
    let mut dec = make_mt_decoder(4, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
    let mut got = Vec::new();
    let mut unused = Vec::new();
    for (idx, au) in aus[..10].iter().enumerate() {
        let mut info = SBufferInfo::default();
        info.uiInBsTimeStamp = (idx as u64 + 1) * 1000;
        let st = dec.decode(Some(au), &mut info);
        assert_eq!(st, DECODING_STATE::dsErrorFree);
        collect_frame(&dec, st, &info, false, &mut got, &mut unused);
    }
    // Mid-stream frames_remaining() reflects buffered + in-flight frames non-blockingly when MT is active.
    if dec.num_of_threads() >= 2 {
        let mid_remaining = dec.frames_remaining();
        assert!(
            mid_remaining > 0,
            "expected non-zero in-flight + buffered count mid-stream, got {mid_remaining}"
        );
    }

    let tail: Vec<Vec<u8>> = aus[10..].to_vec();
    let moved_got = std::thread::spawn(move || {
        let tail_slices: Vec<&[u8]> = tail.iter().map(Vec::as_slice).collect();
        let (tail_frames, err) = decode_aus_and_flush(&mut dec, &tail_slices, 10, false, false);
        assert_eq!(err, 0);
        got.extend(tail_frames);
        dec.uninitialize();
        got
    })
    .join()
    .expect("worker thread join");
    assert_eq!(moved_got, expected);

    // Trace callback thread affinity: workers never invoke user callback from background threads.
    struct TraceLog {
        thread_ids: Mutex<Vec<ThreadId>>,
    }
    unsafe extern "C" fn record_tid(ctx: *mut c_void, _level: i32, msg: *const c_char) {
        unsafe {
            assert!(!ctx.is_null());
            let _ = CStr::from_ptr(msg);
            let log = &*ctx.cast::<TraceLog>();
            log.thread_ids
                .lock()
                .unwrap()
                .push(std::thread::current().id());
        }
    }

    let sink = Box::new(TraceLog {
        thread_ids: Mutex::new(Vec::new()),
    });
    let caller_tid = std::thread::current().id();
    let mut traced = Decoder::new();
    assert_eq!(traced.set_num_of_threads(4), CM_RESULT_SUCCESS);
    unsafe {
        traced.set_trace_callback(Some(record_tid));
        traced.set_trace_callback_context((&*sink as *const TraceLog).cast_mut().cast());
    }
    traced.set_trace_level(1 << 2); // WELS_LOG_INFO

    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
    assert_eq!(traced.initialize(&param), CM_RESULT_SUCCESS);
    let count_after_init = sink.thread_ids.lock().unwrap().len();

    let mut bad = encode_synthetic_stream(32, 32, 6, 16, 1, 24, 0, false);
    for idx in [1, 3] {
        let b = &mut bad[idx];
        let n = b.len();
        for byte in &mut b[n - 5..] {
            *byte ^= 0xFF;
        }
    }
    for au in &bad {
        let mut info = SBufferInfo::default();
        let _ = traced.decode(Some(au), &mut info);
    }
    traced.set_end_of_stream(true);
    let _ = traced.frames_remaining();
    let mut finfo = SBufferInfo::default();
    let _ = traced.flush(&mut finfo);
    traced.uninitialize();

    let tids = sink.thread_ids.lock().unwrap();
    assert!(
        tids.len() > count_after_init,
        "expected trace callbacks to fire during decode/flush (init={count_after_init}, total={})",
        tids.len()
    );
    assert!(
        tids.iter().all(|&tid| tid == caller_tid),
        "trace callback invoked off caller thread: {tids:?} (caller={caller_tid:?})"
    );
}

#[test]
pub(crate) fn test_midstream_teardown_and_drop_without_eos_drain() {
    let aus = encode_synthetic_stream(128, 96, 20, 10, 2, 24, 0, false);
    let stream: Vec<u8> = aus.iter().flat_map(|au| au.iter().copied()).collect();
    let (expected, _, st1, _) = run_stream_with(
        &stream,
        1,
        ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
        MtFeed::WholeAuDecode,
        false,
        true,
    );
    assert_eq!(st1, 0);
    assert_eq!(expected.len(), 20);

    // 1. Feed partial stream into 4T decoder and call uninitialize() mid-flight without draining EOS,
    //    then re-initialize and verify clean bit-exact decode.
    let mut dec = make_mt_decoder(4, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
    for au in &aus[..12] {
        let mut info = SBufferInfo::default();
        assert_eq!(dec.decode(Some(au), &mut info), DECODING_STATE::dsErrorFree);
    }
    assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS);

    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
    param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
    assert_eq!(dec.initialize(&param), CM_RESULT_SUCCESS);

    let all_aus: Vec<&[u8]> = aus.iter().map(Vec::as_slice).collect();
    let (got, err) = decode_aus_and_flush(&mut dec, &all_aus, 0, false, false);
    assert_eq!(err, 0);
    assert_eq!(got, expected);
    assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS);

    // 2. Feed partial stream into a fresh 4T decoder and drop it mid-flight without draining or uninit.
    let mut drop_dec = make_mt_decoder(4, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
    for au in &aus[..12] {
        let mut info = SBufferInfo::default();
        assert_eq!(
            drop_dec.decode(Some(au), &mut info),
            DECODING_STATE::dsErrorFree
        );
    }
    drop(drop_dec);
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_bframe_resolution_shrink_and_malformed_mt_resilience() {
    // 1. Inter-frame multi-ref B-frame (ref=5, bframes=3, 176x144) -> smaller 16x16 stream under MT.
    let mut combined = common::read_stream("high_partitions_all_176x144.264");
    combined.extend_from_slice(&common::read_stream("narrow_16x16.264"));

    for feed in [MtFeed::WholeAuDecode, MtFeed::PerNalDecode] {
        let (expected, _, st1, stats1) = run_stream_with(
            &combined,
            1,
            ERROR_CON_IDC::ERROR_CON_DISABLE,
            feed,
            false,
            true,
        );
        assert_eq!(st1, 0);
        assert!(expected.len() >= 16);
        let stats1 = stats1.expect("statistics");

        for threads in [2, 4] {
            let (got, _, st, stats) = run_stream_with(
                &combined,
                threads,
                ERROR_CON_IDC::ERROR_CON_DISABLE,
                feed,
                false,
                true,
            );
            assert_eq!(st, 0);
            assert_eq!(
                got, expected,
                "B-frame->16x16 shrink mismatch (threads={threads})"
            );
            assert_stats_parity(
                &format!("B-frame->16x16 shrink threads={threads}"),
                &stats.expect("statistics"),
                &stats1,
            );
        }
    }

    // 2. Deterministic malformed variants under 4T MT (truncated streams/AUs, corrupted NAL headers,
    //    dropped first IDR, dropped mid-stream ref AU) must finish cleanly with only recoverable errors.
    let assets = [
        "high_cabac_bpyramid_176x144.264",
        "Error_I_P.264",
        "Cisco_Men_whisper_640x320_CABAC_Bframe_9.264",
    ];
    for asset in assets {
        let raw = common::read_stream(asset);
        let aus = common::split_access_units(&raw);
        let mut variants: Vec<(&str, Vec<u8>)> = Vec::new();

        for (label, pct) in [("trunc25", 25), ("trunc50", 50), ("trunc75", 75)] {
            let cut = (raw.len() * pct) / 100;
            variants.push((label, raw[..cut].to_vec()));
        }

        if aus.len() > 3 {
            // Dropped first IDR.
            let mut no_idr = Vec::new();
            for au in &aus[1..] {
                no_idr.extend_from_slice(au);
            }
            variants.push(("drop_idr", no_idr));

            // Dropped mid-stream ref AU (AU 1 is a reference picture across all test assets).
            let mut drop_mid = Vec::new();
            for (idx, au) in aus.iter().enumerate() {
                if idx != 1 {
                    drop_mid.extend_from_slice(au);
                }
            }
            variants.push(("drop_mid", drop_mid));

            // Mid-AU slice truncation.
            let mut mid_trunc = Vec::new();
            for (idx, au) in aus.iter().enumerate() {
                if idx == 2 && au.len() > 8 {
                    mid_trunc.extend_from_slice(&au[..au.len() / 2]);
                } else {
                    mid_trunc.extend_from_slice(au);
                }
            }
            variants.push(("mid_au_trunc50", mid_trunc));
        }

        // Corrupted NAL header bytes on the first non-param VCL NAL.
        for (hdr_label, bad_hdr) in [("hdr_00", 0x00u8), ("hdr_1f", 0x1F), ("hdr_80", 0x80)] {
            let mut corrupted = Vec::with_capacity(raw.len());
            let mut patched = false;
            for unit in split_annexb_units(&raw) {
                let mut u = unit.to_vec();
                if !patched
                    && let Some(pos) = u.iter().position(|&b| b != 0).map(|z| z + 1)
                    && pos < u.len()
                    && (u[pos] & 0x1F) >= 1
                    && (u[pos] & 0x1F) <= 5
                {
                    u[pos] = bad_hdr;
                    patched = true;
                }
                corrupted.extend_from_slice(&u);
            }
            variants.push((hdr_label, corrupted));
        }

        for (vlabel, stream) in &variants {
            for ec in [
                ERROR_CON_IDC::ERROR_CON_DISABLE,
                ERROR_CON_IDC::ERROR_CON_SLICE_COPY,
            ] {
                for feed in [MtFeed::WholeAuDecode, MtFeed::WholeAuNoDelay] {
                    let (_, _, state_union, _) = run_stream_with(stream, 4, ec, feed, true, true);
                    assert_eq!(
                        state_union & !ALLOWED_ERROR_BITS,
                        0,
                        "{asset}/{vlabel} ({ec:?}): unexpected fatal DECODING_STATE bits: {state_union:#x}"
                    );
                }
            }
        }
    }
}

#[test]
pub(crate) fn test_mt_midstream_set_error_concealment_preserves_drain_errors() {
    let mut seq = encode_synthetic_stream(96, 64, 4, 16, 1, 22, 0, false);
    let half = seq[1].len() / 2;
    assert!(half >= 16);
    seq[1].truncate(half);

    let mut dec = make_mt_decoder(4, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
    let mut info0 = SBufferInfo::default();
    let mut state_union = dec.decode(Some(&seq[0]), &mut info0).0;
    let mut info1 = SBufferInfo::default();
    state_union |= dec.decode(Some(&seq[1]), &mut info1).0;

    // Drain while `seq[1]` is in flight and switch to ERROR_CON_DISABLE.
    assert_eq!(
        dec.set_error_concealment(ERROR_CON_IDC::ERROR_CON_DISABLE as i32),
        CM_RESULT_SUCCESS
    );
    assert_eq!(
        dec.error_concealment(),
        Some(ERROR_CON_IDC::ERROR_CON_DISABLE)
    );

    state_union |= flush_eos(
        &mut dec,
        false,
        false,
        true,
        &mut Vec::new(),
        &mut Vec::new(),
    );
    assert_ne!(
        state_union, 0,
        "midstream set_error_concealment drain must preserve drained frame errors"
    );
    assert_eq!(
        state_union & !ALLOWED_ERROR_BITS,
        0,
        "unexpected fatal bits: {state_union:#x}"
    );
    dec.uninitialize();
}

#[test]
pub(crate) fn test_st_nodelay_overlapping_slices_no_double_deblocking() {
    let encoded = encode_synthetic_stream(256, 192, 1, 6, 4, 28, 0, true)
        .into_iter()
        .next()
        .unwrap();
    let nals: Vec<&[u8]> = split_annexb_units(&encoded).collect();
    // Expect [SPS, PPS, slice0(row0), slice1(row1), slice2(row2), slice3(row3)].
    assert_eq!(nals.len(), 6, "expected 2 param sets + 4 slices");

    let concat_idxs =
        |idxs: &[usize]| -> Vec<u8> { idxs.iter().flat_map(|&i| nals[i]).copied().collect() };
    let clean = concat_idxs(&[0, 1, 2, 3, 4, 5]);
    let single_pass_overlap = concat_idxs(&[0, 1, 2, 3, 4, 3, 4, 5]);
    let part1 = concat_idxs(&[0, 1, 2, 3, 4]);
    let part2 = concat_idxs(&[3, 4, 5]);

    let decode_nodelay_chunks = |threads: i32, chunks: &[&[u8]]| -> Vec<String> {
        let mut dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
        let (frames, _) = decode_aus_and_flush(&mut dec, chunks, 0, true, true);
        dec.uninitialize();
        frames.into_iter().map(|f| f.sha1).collect()
    };

    let clean_ref = decode_nodelay_chunks(0, &[&clean]);
    assert_eq!(clean_ref.len(), 1);

    for threads in [0, 1, 2, 4] {
        assert_eq!(
            decode_nodelay_chunks(threads, &[&single_pass_overlap]),
            clean_ref,
            "threads={threads}: single-pass decode_no_delay with overlapping slices must not double-deblock"
        );
        assert_eq!(
            decode_nodelay_chunks(threads, &[&part1, &part2]),
            clean_ref,
            "threads={threads}: split decode_no_delay with overlapping slices must not double-deblock"
        );
    }
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn test_damaged_frame_copy_bframe_mt_recovery() {
    // Exercises ERROR_CON_FRAME_COPY actually executing on a damaged B-frame
    // stream in MT mode, verifying concealed output + bit-exact recovery on a
    // subsequent clean IDR sequence (no stale inter metadata leak into B-direct).
    let data = common::read_stream("high_cabac_bpyramid_176x144.264");
    let clean_aus = common::split_access_units(&data);
    assert!(clean_aus.len() >= 6);

    let mut damaged_aus: Vec<Vec<u8>> = clean_aus.iter().map(|au| au.to_vec()).collect();
    // Truncate an early non-IDR reference frame so ERROR_CON_FRAME_COPY fires
    // before B-frames and later frames consume it, then append a clean second
    // copy of the stream starting at a fresh IDR.
    let cut = damaged_aus[1].len() / 2;
    damaged_aus[1].truncate(cut.max(8));
    let damaged_len = damaged_aus.len();
    for au in &clean_aus {
        damaged_aus.push(au.to_vec());
    }
    let slices: Vec<&[u8]> = damaged_aus.iter().map(Vec::as_slice).collect();

    let mut st_dec = make_mt_decoder(1, ERROR_CON_IDC::ERROR_CON_FRAME_COPY);
    let (st_frames, st_state) = decode_aus_and_flush(&mut st_dec, &slices, 0, false, true);
    st_dec.uninitialize();
    assert_ne!(st_state, 0, "expected EC error on truncated frame");
    assert!(st_frames.len() >= clean_aus.len());

    let clean_tail_start = st_frames.len() - clean_aus.len();
    let st_recovery_tail = &st_frames[clean_tail_start..];
    assert_eq!(st_recovery_tail.len(), clean_aus.len());
    assert!(damaged_len > 0);

    for threads in [2, 4] {
        let mut mt_dec = make_mt_decoder(threads, ERROR_CON_IDC::ERROR_CON_FRAME_COPY);
        let (mt_frames, mt_state) = decode_aus_and_flush(&mut mt_dec, &slices, 0, false, true);
        mt_dec.uninitialize();
        assert_ne!(mt_state, 0, "threads={threads}: expected EC error");
        assert_eq!(
            mt_state & !ALLOWED_ERROR_BITS,
            0,
            "threads={threads}: unexpected fatal bits {mt_state:#x}"
        );
        assert!(mt_frames.len() >= clean_aus.len());
        let mt_recovery_tail = &mt_frames[mt_frames.len() - clean_aus.len()..];
        assert_eq!(
            mt_recovery_tail, st_recovery_tail,
            "threads={threads}: post-IDR recovery frames after damaged FRAME_COPY B-pyramid must match ST bit-for-bit"
        );
    }
}
