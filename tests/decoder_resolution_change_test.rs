// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! A mid-stream resolution change must reallocate the picture pool. The stream
//! decoded here runs 352x288 → 640x480 → 352x288.

use openh264rs::api::codec_api::*;
use openh264rs::split_annexb_units;

#[path = "common/mod.rs"]
mod common;
use common::Sha1Hasher;

/// Expected output per emitted frame: `(width, height, sha1-of-planes)`. The two
/// 640x480 frames are only reached once the pool is reallocated.
const CPP_FRAMES: &[(i32, i32, &str)] = &[
    (352, 288, "0f786183de107a429a903cdd838d08268ea34bbe"),
    (352, 288, "477e333c677615c2e3e369793358f327ca4fac61"),
    (640, 480, "5c1f742798b2c1061cb83ab2f2cddd7929b2fb4e"),
    (640, 480, "60270f979f8e2ccd662c05f58d0775271f90a4cd"),
    (352, 288, "b1e052919cf52ecff84fa100eeddaf8c762957c4"),
];

/// `DecodeFrame2` return code per call, in call order; the last call is the
/// end-of-stream drain. `0x20` is `dsDataErrorConcealed`.
const CPP_CODES: &[i32] = &[
    0x0, 0x0, 0x0, 0x20, 0x0, 0x0, 0x20, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x20, 0x20, 0x0, 0x20,
];

/// `iBufferStatus` per call.
const CPP_BUFS: &[i32] = &[0, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0, 0];

/// SHA-1 over the three planes at the strides `UsrData` reports.
fn hash_frame(dec: &Decoder, info: &SBufferInfo) -> (i32, i32, String) {
    let sys = info.UsrData.sys();
    let mut hasher = Sha1Hasher::new();
    common::update_hash_from_frame(&mut hasher, dec, info);
    (sys.iWidth, sys.iHeight, hasher.digest())
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn resolution_change_stream_matches_the_reference_and_does_not_abort() {
    let data = common::read_stream("Error_I_P.264");

    let mut codes = Vec::new();
    let mut bufs = Vec::new();
    let mut frames: Vec<(i32, i32, String)> = Vec::new();

    // Annex-B split, `ERROR_CON_SLICE_COPY`, one NAL per call, then the
    // end-of-stream drain.
    let mut decoder = Decoder::new();
    let mut param = SDecodingParam::default();
    param.uiTargetDqLayer = u8::MAX;
    param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
    param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
    assert_eq!(decoder.initialize(&param), CM_RESULT_SUCCESS);

    let mut feed = |decoder: &mut Decoder, unit: Option<&[u8]>| {
        let mut buf_info = SBufferInfo::default();
        let ret = decoder.decode(unit, &mut buf_info);
        codes.push(ret.0);
        bufs.push(buf_info.iBufferStatus);
        if buf_info.iBufferStatus == 1 {
            frames.push(hash_frame(decoder, &buf_info));
        }
    };
    for unit in split_annexb_units(&data) {
        feed(&mut decoder, Some(unit));
    }
    decoder.set_end_of_stream(true);
    feed(&mut decoder, None);

    decoder.uninitialize();

    assert_eq!(
        codes, CPP_CODES,
        "DecodeFrame2 return codes must match the C++ decoder's"
    );
    assert_eq!(
        bufs, CPP_BUFS,
        "iBufferStatus per call must match the C++ decoder's"
    );
    assert_eq!(frames.len(), CPP_FRAMES.len(), "emitted frame count");
    for (i, (got, want)) in frames.iter().zip(CPP_FRAMES).enumerate() {
        assert_eq!(
            (got.0, got.1, got.2.as_str()),
            (want.0, want.1, want.2),
            "frame {i}: dimensions and plane hash must match the C++ decoder's"
        );
    }
}

/// End-to-end regression test: transitioning from a multi-ref B-frame stream (`ref=5`,
/// `bframes=3`, 176x144) to a smaller resolution and smaller DPB (`narrow_16x16.264`,
/// 16x16) destroys and rebuilds the picture pool via `DestroyPicBuff` + `CreatePicBuff`.
/// Switching at the new SPS/IDR must not leave stale handles that panic in `PoolRest::get`
/// and must match a fresh decoder bit-for-bit. (Individual pool-resize and `SliceRefTable`
/// guards are unit-tested in `decoder::pic_queue` and `decoder::manage_dec_ref`.)
#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn bframe_to_smaller_resolution_decodes_cleanly_without_stale_refs() {
    let bframe_stream = common::read_stream("high_partitions_all_176x144.264");
    let small_res_stream = common::read_stream("narrow_16x16.264");

    let decode_stream = |chunks: &[&[u8]]| -> (i32, Vec<(i32, i32, String)>) {
        let mut decoder = Decoder::new();
        let mut param = SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_DISABLE;
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
        assert_eq!(decoder.initialize(&param), CM_RESULT_SUCCESS);

        let mut state_union = 0i32;
        let mut frames = Vec::new();
        for data in chunks {
            for unit in split_annexb_units(data) {
                let mut buf_info = SBufferInfo::default();
                let ret = decoder.decode(Some(unit), &mut buf_info);
                state_union |= ret.0;
                if buf_info.iBufferStatus == 1 {
                    frames.push(hash_frame(&decoder, &buf_info));
                }
            }
        }
        decoder.set_end_of_stream(true);
        let mut buf_info = SBufferInfo::default();
        let ret = decoder.decode(None, &mut buf_info);
        state_union |= ret.0;
        if buf_info.iBufferStatus == 1 {
            frames.push(hash_frame(&decoder, &buf_info));
        }
        while decoder.frames_remaining() > 0 {
            let mut flush_info = SBufferInfo::default();
            let ret = decoder.flush(&mut flush_info);
            state_union |= ret.0;
            if flush_info.iBufferStatus == 1 {
                frames.push(hash_frame(&decoder, &flush_info));
            }
        }
        decoder.uninitialize();
        (state_union, frames)
    };

    let (ref_state, ref_small_frames) = decode_stream(&[&small_res_stream]);
    assert_eq!(ref_state, 0, "standalone 16x16 stream must decode cleanly");
    assert!(!ref_small_frames.is_empty());

    let (state, combined_frames) = decode_stream(&[&bframe_stream, &small_res_stream]);
    assert_eq!(
        state, 0,
        "B-frame -> smaller-resolution rebuild must decode with dsErrorFree"
    );
    let post_switch: Vec<_> = combined_frames
        .into_iter()
        .filter(|(w, h, _)| *w == 16 && *h == 16)
        .collect();
    assert_eq!(
        post_switch, ref_small_frames,
        "16x16 frames after resolution switch must match decoding in a fresh decoder"
    );
}
