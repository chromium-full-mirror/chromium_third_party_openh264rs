// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

//! A mid-stream change of `num_ref_frames` at an unchanged resolution must resize the
//! picture pool in place.
//!
//! The stream is 24 frames at `iNumRefFrame = 1` followed by 24 at `iNumRefFrame = 4`,
//! 320x192 throughout: same picture size, different picture-queue size, which is
//! `WelsRequestMem`'s third arm (`decoder.cpp:493-509`) and drives `IncreasePicBuff`.
//! The shrinking direction, `DecreasePicBuff`, is covered by `safe/pool.rs`'s tests.

use openh264rs::api::codec_api::*;
use openh264rs::split_annexb_units;

#[path = "common/mod.rs"]
mod common;
use common::Sha1Hasher;

const CPP_W: i32 = 320;
const CPP_H: i32 = 192;

/// SHA-1 of each emitted frame's three planes, in emission order — 48 of them.
const CPP_FRAME_HASHES: &[&str] = &[
    "93e32076b63d9c2f4fe40b5004045a5d120533c6",
    "e761a335c239e83ff1ca7745ade7f8e9b93c05cb",
    "277f680ab1718ebde8317f449e70ab9b7b4689ea",
    "49412a4264e690a6e3855112478be0228ef12e2a",
    "db89fdf85a3f9403bfa0107d4b872bc6fc2e6123",
    "f105c33285bda17de3e337d0754c8272952fac2a",
    "d128fc8c80c873a100b02b5a60a19ff31d41a917",
    "6da5d18d91ec65d68709e0fe396fb70941ee9b6c",
    "be07274bd26e134223d30b0cbfef64f3b2d29b7d",
    "517ad7d960b3ac83b538cc9362643ed7f66fd396",
    "a3a6e0ad05a718fe13499a820f881c2266b2652f",
    "00b9c14b82bb2e2df9c53761bc55e7ac76d775ed",
    "96c3c31873f165d57c2e29fec92ec58d041ab9fe",
    "de2890174b90d0156461fe121b92c5d28ec925cd",
    "f26221d97802d5ba8744f515aa6c7e0b2d73f26b",
    "33134ec48acb101895e0c4c70b97c29ef8c19767",
    "98af22e7a8aaeb5209547ccd4ab0637724c19833",
    "6c2930a255d24879f98ea0e4826539eaab571e9a",
    "57f8befea43bcc8ebee1e05d66800249a54557c2",
    "7b1310264a6b825097cb8b5ca97806e826b92187",
    "2836b62c3b7b192b70f6138e4de53a28f77254b1",
    "38e5fabba814bdd7ba007eab95820c443b8cf9cc",
    "6c77128d42913a543d9f244cfb18c3d444947170",
    "38c4d7a22662f597dda46749e19a538e46d690f6",
    "00e9c9790ed58256fcd888233ba3918e0a3d1935",
    "132e117bb1d423ed7d7e7e72ae0c06abb67d2e40",
    "470ed3508d6caaddebb7c4d3180a2e47e2f7c7e2",
    "18a401253be4d8aa3abdf108fff2673dc28b890e",
    "d6ec0f9a9b35fdfc7c7172dfb86ea80ee5f59e6c",
    "969edae48b3349ca61fc365ff7451d02f6e86d6a",
    "f17a4a189d87389d3e76f3fa98ff140192231229",
    "d7d7e1e84ef9b5a3e9f2d9a898b68f717b1e372c",
    "897d6ff7568fac45e03377648cbba4daf8046f3b",
    "e180c328f561bf1857c7549e191b918064f6a678",
    "aa02fa503f1c1e4bcc18721f2af60523f69eb49c",
    "e4636d9ad298e526edddfab64ba0af936d3997fe",
    "ad301f6385e1882bc7db4358af691a4052e8344c",
    "96905bfd162bf04349e4d78418ace394c9d6d25e",
    "0647be93296d1ddbdbe924f0abe580140f86c6ac",
    "3211906e55e744a3b77f744b31c900b238be0f69",
    "1f0d9de64877ea6345eb4336dea4dc7d386a4d53",
    "58bbe0c6d52c740ed7590364fdc21b6002dfa4a3",
    "ed34af98bcc6cda85895d95f425eb9241244b64c",
    "5868fc9debf59d8d42961096dcc3d4d3dd95ea55",
    "afbe916f253cc7a2f3f2b7c420196efee9d7e1a1",
    "967f29d617ababdf9341134c6d5f3bcda0a8c1bf",
    "e1fe2f43a53e981f170c2f84d1308cd157ec84ea",
    "caf315ba45b78938956d81836b913972d2ac3d59",
];

/// `DecodeFrame2`'s return code per call (57 calls, the last the drain).
const CPP_CODES: &[i32] = &[
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
    0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0, 0x0,
];

/// …and its `iBufferStatus` per call.
const CPP_BUFS: &[i32] = &[
    0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
];

/// SHA-1 over the three planes at the strides `UsrData` reports.
fn hash_frame(dec: &Decoder, info: &SBufferInfo) -> (i32, i32, String) {
    let sys = info.UsrData.sys();
    let mut hasher = Sha1Hasher::new();
    common::update_hash_from_frame(&mut hasher, dec, info);
    (sys.iWidth, sys.iHeight, hasher.digest())
}

#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn num_ref_frame_change_resizes_the_pool_and_matches_the_reference() {
    let data = common::read_stream("num_ref_change_320x192.264");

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
        frames.len(),
        CPP_FRAME_HASHES.len(),
        "emitted frame count — the reference decodes every frame across the \
         num_ref_frames change"
    );
    assert_eq!(
        codes, CPP_CODES,
        "DecodeFrame2 return codes must match the C++ decoder's"
    );
    assert_eq!(
        bufs, CPP_BUFS,
        "iBufferStatus per call must match the C++ decoder's"
    );
    for (i, (got, want)) in frames.iter().zip(CPP_FRAME_HASHES).enumerate() {
        assert_eq!(
            (got.0, got.1, got.2.as_str()),
            (CPP_W, CPP_H, *want),
            "frame {i}: dimensions and plane hash must match the C++ decoder's"
        );
    }
}

/// Dropping a referenced P-slice in a `gaps_in_frame_num_value_allowed_flag = 1`
/// stream must still surface `dsRefLost` (and `dsDataErrorConcealed` with EC enabled,
/// or halt output under `ERROR_CON_DISABLE`) rather than letting synthetic non-existing
/// gap frames satisfy reference reordering as clean references.
#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn dropped_ref_in_gaps_allowed_stream_reports_ref_lost() {
    let data = common::read_stream("num_ref_change_320x192.264");
    let units: Vec<&[u8]> = split_annexb_units(&data).collect();

    let run_drop = |drop_idx: usize, ec: ERROR_CON_IDC| -> (i32, usize) {
        let mut decoder = Decoder::new();
        let mut param = SDecodingParam::default();
        param.uiTargetDqLayer = u8::MAX;
        param.eEcActiveIdc = ec;
        param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
        assert_eq!(decoder.initialize(&param), CM_RESULT_SUCCESS);

        let mut state_union = 0i32;
        let mut frame_count = 0usize;
        for (idx, unit) in units.iter().enumerate() {
            if idx == drop_idx {
                continue;
            }
            let mut buf_info = SBufferInfo::default();
            let ret = decoder.decode(Some(unit), &mut buf_info);
            state_union |= ret.0;
            if buf_info.iBufferStatus == 1 {
                frame_count += 1;
            }
        }
        decoder.set_end_of_stream(true);
        let mut buf_info = SBufferInfo::default();
        let ret = decoder.decode(None, &mut buf_info);
        state_union |= ret.0;
        if buf_info.iBufferStatus == 1 {
            frame_count += 1;
        }
        decoder.uninitialize();
        (state_union, frame_count)
    };

    let expected_ec = DECODING_STATE::dsRefLost.0 | DECODING_STATE::dsDataErrorConcealed.0;

    // NAL 51 is a referenced P slice in the 4-ref (`gaps_in_frame_num_allowed_flag = 1`) half.
    let (state_ec_51, frames_ec_51) = run_drop(51, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
    assert_eq!(state_ec_51, expected_ec);
    assert_eq!(frames_ec_51, 47);

    // Under ERROR_CON_DISABLE, decoding must report `dsRefLost` and stop emitting damaged frames.
    let (state_no_ec_51, frames_no_ec_51) = run_drop(51, ERROR_CON_IDC::ERROR_CON_DISABLE);
    assert_eq!(state_no_ec_51, DECODING_STATE::dsRefLost.0);
    assert_eq!(frames_no_ec_51, 43);

    // Dropping NAL 54 under EC must likewise report `dsRefLost | dsDataErrorConcealed`.
    let (state_ec_54, _) = run_drop(54, ERROR_CON_IDC::ERROR_CON_SLICE_COPY);
    assert_eq!(state_ec_54, expected_ec);
}

/// End-to-end regression test: transitioning from a multi-ref B-frame stream (`ref=5`,
/// `bframes=3`, 176x144) to a smaller-DPB stream at the same resolution shrinks the
/// picture pool in place via `DecreasePicBuff`. Switching at the new SPS/IDR must not
/// leave stale handles that panic in `PoolRest::get` and must match a fresh decoder
/// bit-for-bit. (Individual pool-resize and `SliceRefTable` guards are unit-tested in
/// `decoder::pic_queue` and `decoder::manage_dec_ref`.)
#[test]
#[cfg_attr(not(has_test_data), ignore = "test input files not found")]
pub(crate) fn bframe_dpb_shrink_decodes_cleanly_without_stale_refs() {
    let bframe_stream = common::read_stream("high_partitions_all_176x144.264");
    let small_dpb_stream = common::read_stream("cqm8x8_cabac_inter_176x144.264");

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

    let (ref_state, ref_small_frames) = decode_stream(&[&small_dpb_stream]);
    assert_eq!(ref_state, 0, "standalone second stream must decode cleanly");
    assert!(!ref_small_frames.is_empty());

    let (state, combined_frames) = decode_stream(&[&bframe_stream, &small_dpb_stream]);
    assert_eq!(
        state, 0,
        "B-frame -> same-resolution DPB shrink must decode with dsErrorFree"
    );
    assert!(
        combined_frames.len() > ref_small_frames.len(),
        "expected frames from both segments"
    );
    let tail = &combined_frames[combined_frames.len() - ref_small_frames.len()..];
    assert_eq!(
        tail,
        ref_small_frames.as_slice(),
        "post-shrink frames must match decoding the second stream in a fresh decoder"
    );
}
