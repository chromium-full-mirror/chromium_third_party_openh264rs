// Copyright 2026 The Chromium Authors
// Use of this source code is governed by a BSD-style license that can be
// found in the LICENSE_CHROMIUM file.

#![forbid(unsafe_code)]
//! OpenH264 Public API Architecture.
//!
//! Facade module re-exporting all items from:
//! - [`super::types`]: Shared codec constants, return codes, options, enums, and structs.
//! - [`super::encoder`]: Safe Rust `Encoder` core.
//! - [`super::decoder`]: Safe Rust `Decoder` core and display reordering buffer.

pub use super::decoder::*;
pub use super::encoder::*;
pub use super::types::*;

#[cfg(test)]
pub(crate) mod test_driver {
    use super::*;

    /// Decodes `stream` through [`Decoder`] and returns `(frames, last frame's
    /// dimensions, states)`, where `states` is the bitwise OR of every decode/flush
    /// return.
    ///
    /// `states` matters because a concealment path that does not run looks exactly
    /// like one that runs and changes nothing; `dsDataErrorConcealed` in the OR is
    /// the difference.
    pub(crate) fn drive_decoder_over(stream: &[u8]) -> (usize, Option<(i32, i32)>, i32) {
        let mut decoder = Decoder::new();
        let mut dec_param = SDecodingParam::default();
        dec_param.uiTargetDqLayer = u8::MAX;
        dec_param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
        dec_param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
        assert_eq!(decoder.initialize(&dec_param), CM_RESULT_SUCCESS);

        let mut frames = 0;
        let mut dims = None;
        let mut states = 0i32;
        for unit in crate::split_annexb_units(stream) {
            let mut buf_info = SBufferInfo::default();
            let ret = decoder.decode(Some(unit), &mut buf_info);
            states |= ret.0;
            if buf_info.iBufferStatus == 1 {
                frames += 1;
                let sys = *buf_info.UsrData.sys();
                dims = Some((sys.iWidth, sys.iHeight));
            }
        }

        // End of stream, then the empty-input call that flushes it. Without it a
        // stream whose only frame arrives there looks like one that decodes nothing.
        decoder.set_end_of_stream(true);
        let mut buf_info = SBufferInfo::default();
        let ret = decoder.decode(None, &mut buf_info);
        states |= ret.0;
        if buf_info.iBufferStatus == 1 {
            frames += 1;
            let sys = *buf_info.UsrData.sys();
            dims = Some((sys.iWidth, sys.iHeight));
        }

        // …and the drain the flush announces. Leaving it out costs a frame on
        // every stream whose last picture is still buffered at EOS.
        let remaining = decoder.frames_remaining();
        for _ in 0..remaining.clamp(0, 24) {
            let mut buf_info = SBufferInfo::default();
            let ret = decoder.flush(&mut buf_info);
            states |= ret.0;
            if buf_info.iBufferStatus == 1 {
                frames += 1;
                let sys = *buf_info.UsrData.sys();
                dims = Some((sys.iWidth, sys.iHeight));
            }
        }

        decoder.uninitialize();
        (frames, dims, states)
    }

    /// One encoded frame, as the probe sees it: what the encoder called the frame,
    /// how many bytes of NAL it produced, and how many NALs those bytes came in.
    ///
    /// A frame's slices are exactly the NALs of its `VIDEO_CODING_LAYER` layers
    /// (`uiLayerType`), so `vcl_nals` is the coded slice count — which a count over
    /// every layer would not be, since an IDR also carries its parameter sets in a
    /// `NON_VIDEO_CODING_LAYER`.
    pub(crate) struct EncodedFrame {
        pub(crate) kind: EVideoFrameType,
        pub(crate) bytes: usize,
        pub(crate) vcl_nals: usize,
        pub(crate) frame_size: i32,
        /// `first_mb_in_slice` of every VCL NAL of this frame, in emission order.
        ///
        /// Read straight off the slice header as `ue(v)`; the value cannot need
        /// two zero bytes of prefix at any picture size this crate's probes use,
        /// so emulation prevention never falls inside it.
        pub(crate) first_mbs: Vec<u32>,
    }

    /// Fills `buf` with frame `f` of a synthetic I420 sequence that moves.
    ///
    /// Two motions at different velocities. The whole picture translates by (2, 1)
    /// samples per frame, so every macroblock has a non-zero motion vector; a bright
    /// block crosses it at (3, 2), so the macroblocks it touches disagree with their
    /// neighbours and the predicted vector is wrong for them. One velocity everywhere
    /// would run the search and then code `mvd = 0` at every macroblock but the first.
    ///
    /// The texture is a xor/quotient pattern rather than a gradient because a
    /// translated gradient is a gradient plus a constant, so the search would answer
    /// (0, 0) with a DC residual and nothing about motion estimation is measured.
    fn moving_i420(width: i32, height: i32, f: usize, buf: &mut [u8]) {
        fn texture(u: i32, v: i32) -> u8 {
            let a = (u.wrapping_mul(3) ^ v.wrapping_mul(5)) as u32;
            let b = (u / 7)
                .wrapping_mul(37)
                .wrapping_add((v / 5).wrapping_mul(53)) as u32;
            (16 + ((a ^ b) & 0x7f)) as u8
        }
        let (w, h) = (width as usize, height as usize);
        let (dx, dy) = (2 * f as i32, f as i32);
        // The bright block's own track, wrapped so it stays inside the picture.
        let (bw, bh) = (20.min(w / 2) as i32, 12.min(h / 2) as i32);
        let bx = (3 * f as i32) % (width - bw).max(1);
        let by = (2 * f as i32) % (height - bh).max(1);

        for y in 0..h {
            for x in 0..w {
                let inside = (x as i32) >= bx
                    && (x as i32) < bx + bw
                    && (y as i32) >= by
                    && (y as i32) < by + bh;
                buf[y * w + x] = if inside {
                    235
                } else {
                    texture(x as i32 + dx, y as i32 + dy)
                };
            }
        }
        let luma = w * h;
        let (cw, ch) = (w / 2, h / 2);
        for y in 0..ch {
            for x in 0..cw {
                let t = texture(2 * x as i32 + dx, 2 * y as i32 + dy);
                buf[luma + y * cw + x] = 112u8.wrapping_add(t & 0x1f);
                buf[luma + cw * ch + y * cw + x] = 144u8.wrapping_sub(t & 0x1f);
            }
        }
    }

    /// The configuration knobs the encoder probes vary.
    ///
    /// Each of these selects a different body of code, not a different parameter
    /// value:
    ///
    /// * `cabac` picks the entropy writers — `svc_set_mb_syn_cabac.rs` or
    ///   `svc_set_mb_syn_cavlc.rs`.
    /// * `complexity` picks the mode-decision family: `LOW_COMPLEXITY` installs
    ///   `SetFastCodingFunc` (`bFastMode`) and anything else
    ///   runs the fine intra partition search (`WelsMdIntraFinePartition`,
    ///   `WelsMdI4x4`) and the `pMemPredBlk4` ping-pong.
    /// * `slice_mode`/`slice_constraint` pick the slicing machinery.
    ///   `SM_SIZELIMITED_SLICE` is the only encode path with a loop of
    ///   its own (`WelsMdInterMbLoopOverDynamicSlice`), the only caller of the
    ///   CAVLC/CABAC stash-and-rollback pair (`StashMBStatus`/`StashPopMBStatus`)
    ///   and of `pDynamicBsBuffer`, and the only reader of
    ///   `CalculateNewSliceNum` → `ReallocSliceBuffer` → `ExtendLayerBuffer` →
    ///   `ReOrderSliceInLayer`. `slice_constraint` is `uiSliceSizeConstraint` in
    ///   bytes and is ignored by every other mode; validation refuses anything
    ///   ≤ `MAX_MACROBLOCK_SIZE_IN_BYTE` (400), and a slice closes at
    ///   `constraint - AVER_MARGIN_BYTES` (100) bytes of payload.
    #[derive(Debug, Copy, Clone)]
    pub(crate) struct EncoderProbeOptions {
        pub cabac: bool,
        pub complexity: ECOMPLEXITY_MODE,
        pub slice_mode: SliceModeEnum,
        pub slice_constraint: u32,
        /// `iMultipleThreadIdc`. Above 1 the encode takes the fork/join path;
        /// `bUseLoadBalancing` is forced off below, so it stays byte-deterministic.
        pub threads: u16,
        /// `uiSliceNum` for `SM_FIXEDSLCNUM_SLICE`/`SM_RASTER_SLICE`.
        pub slice_num: u32,
        /// `bUseLoadBalancing`. Default `false`, and every byte-asserting probe must
        /// leave it there: with it on, and `iMultipleThreadIdc >= uiSliceNum`, frame
        /// N+1's slice boundaries are a function of frame N's measured encode times, so
        /// the bitstream stops being a function of the input. `default_params` sets it
        /// on, which is why the field is forced here rather than inherited.
        pub load_balancing: bool,
    }

    impl Default for EncoderProbeOptions {
        fn default() -> Self {
            Self {
                cabac: true,
                complexity: ECOMPLEXITY_MODE::LOW_COMPLEXITY,
                slice_mode: SliceModeEnum::SM_SINGLE_SLICE,
                slice_constraint: 0,
                threads: 1,
                slice_num: 1,
                load_balancing: false,
            }
        }
    }

    /// `first_mb_in_slice` of one Annex-B VCL NAL — the leading `ue(v)` of the
    /// slice header, and nothing else of it.
    ///
    /// Returns `None` for a NAL with no start code or no payload byte, which is
    /// what a caller should see rather than a panic: the counts beside it are
    /// still meaningful.
    fn first_mb_in_slice(nal: &[u8]) -> Option<u32> {
        // Skip the start code (3 or 4 bytes) and the one-byte NAL header.
        let body = if nal.starts_with(&[0, 0, 0, 1]) {
            &nal[4..]
        } else if nal.starts_with(&[0, 0, 1]) {
            &nal[3..]
        } else {
            nal
        };
        // Refuse rather than guess on the SVC extension types. `eNalUnitType` 14
        // (`NAL_UNIT_PREFIX`) and 20 (`NAL_UNIT_CODED_SLICE_EXT`) carry a three-byte
        // `SNalUnitHeaderExt` between the NAL header and the slice header, so skipping
        // one byte would read the extension as a `ue(v)` and return a plausible wrong
        // number.
        let nal_type = body.first()? & 0x1F;
        if nal_type == 14 || nal_type == 20 {
            return None;
        }
        let rbsp = body.get(1..)?;
        // `ue(v)`: count leading zero bits, then read that many more.
        let bit =
            |i: usize| -> Option<u32> { Some(((*rbsp.get(i / 8)? >> (7 - (i % 8))) & 1) as u32) };
        let mut lead = 0usize;
        while bit(lead)? == 0 {
            lead += 1;
            // 32 leading zeros is not a slice header; refuse rather than loop.
            if lead > 31 {
                return None;
            }
        }
        let mut v: u32 = 1;
        for k in 1..=lead {
            v = (v << 1) | bit(lead + k)?;
        }
        Some(v - 1)
    }

    /// Encodes `frames` frames of [`moving_i420`] at `width` x `height` through
    /// [`Encoder`], and returns what came out frame by frame together with the
    /// encoder's own report of the resolution it is configured for.
    ///
    /// Three settings are fixed for the determinism the probe's assertions rest on:
    /// scene-change detection off (a detected cut would make frame 1 an IDR and there
    /// would be no inter frame), frame skip off (a skipped frame emits no NAL), and
    /// `uiIntraPeriod = 0` (no periodic IDR). The profile is `PRO_HIGH`, because a
    /// baseline layer forces CAVLC and the probe has to be able to ask for either
    /// writer; entropy coding and complexity come from [`EncoderProbeOptions`] and
    /// default to CABAC over `LOW_COMPLEXITY`.
    pub(crate) fn drive_encoder_over(
        width: i32,
        height: i32,
        frames: usize,
        opts: EncoderProbeOptions,
    ) -> (Vec<EncodedFrame>, (i32, i32)) {
        assert!(
            width % 16 == 0 && height % 16 == 0 && width >= 16 && height >= 16,
            "the driver synthesises whole macroblocks: {width}x{height} is not one"
        );
        let mut encoder = Encoder::new();
        let mut param = SEncParamExt::default();
        assert_eq!(encoder.default_params(&mut param), CM_RESULT_SUCCESS);
        param.iUsageType = EUsageType::CAMERA_VIDEO_REAL_TIME;
        param.iPicWidth = width;
        param.iPicHeight = height;
        param.iTargetBitrate = 500_000;
        param.iMaxBitrate = UNSPECIFIED_BIT_RATE;
        param.iRCMode = RC_MODES::RC_QUALITY_MODE;
        param.fMaxFrameRate = 30.0;
        param.iTemporalLayerNum = 1;
        param.iSpatialLayerNum = 1;
        param.iComplexityMode = opts.complexity;
        param.uiIntraPeriod = 0;
        param.iNumRefFrame = AUTO_REF_PIC_COUNT;
        param.eSpsPpsIdStrategy = EParameterSetStrategy::CONSTANT_ID;
        param.iEntropyCodingModeFlag = if opts.cabac { 1 } else { 0 };
        param.bEnableFrameSkip = false;
        param.iMaxQp = 51;
        param.iMinQp = 0;
        param.iMultipleThreadIdc = opts.threads;
        // Off unless a probe asks for it. With it on and
        // `iMultipleThreadIdc >= uiSliceNum` the encoder takes `AdjustBaseLayer`
        // -> `DynamicAdjustSlicing`, whose slice boundaries for frame N+1 come
        // from frame N's measured encode times — so the bitstream stops being a
        // function of the input and any byte assertion stops meaning anything.
        // `default_params` turns it on, so this line is a force, not a default.
        param.bUseLoadBalancing = opts.load_balancing;
        param.bEnableDenoise = false;
        param.bEnableBackgroundDetection = false;
        param.bEnableAdaptiveQuant = false;
        param.bEnableSceneChangeDetect = false;
        param.bEnableLongTermReference = false;
        param.bEnableFrameCroppingFlag = true;
        param.iLoopFilterDisableIdc = 0;
        param.sSpatialLayers[0].uiProfileIdc = EProfileIdc::PRO_HIGH;
        param.sSpatialLayers[0].uiLevelIdc = ELevelIdc::LEVEL_UNKNOWN;
        param.sSpatialLayers[0].iVideoWidth = width;
        param.sSpatialLayers[0].iVideoHeight = height;
        param.sSpatialLayers[0].fFrameRate = 30.0;
        param.sSpatialLayers[0].iSpatialBitrate = 500_000;
        param.sSpatialLayers[0].iMaxSpatialBitrate = UNSPECIFIED_BIT_RATE;
        param.sSpatialLayers[0].sSliceArgument.uiSliceMode = opts.slice_mode;
        param.sSpatialLayers[0].sSliceArgument.uiSliceNum = opts.slice_num;
        param.sSpatialLayers[0].sSliceArgument.uiSliceSizeConstraint = opts.slice_constraint;
        assert_eq!(encoder.initialize_ext(&param), CM_RESULT_SUCCESS);

        // The encoder's own answer for the geometry it is configured for, rather
        // than the geometry we asked for: the grid assertion has to be the
        // encoder's report or it asserts the test's own argument.
        let effective = encoder
            .encode_param_ext()
            .expect("encode_param_ext should succeed after initialize_ext");

        let luma = (width * height) as usize;
        let mut buf = vec![0u8; luma * 3 / 2];
        let mut out = Vec::with_capacity(frames);
        for f in 0..frames {
            moving_i420(width, height, f, &mut buf);
            let pic = SourcePicture::from_i420(&buf, width, height)
                .with_timestamp((f as i64) * 1000 / 30);

            let mut info = SFrameBSInfo::default();
            assert_eq!(
                encoder.encode_frame(&pic, &mut info),
                CM_RESULT_SUCCESS,
                "encode_frame failed at frame {f}"
            );
            let mut bytes = 0usize;
            let mut vcl_nals = 0usize;
            let mut first_mbs: Vec<u32> = Vec::new();
            for lay in info.layers() {
                let nal_lens = lay.nal_lengths(&encoder);
                if nal_lens.is_empty() {
                    continue;
                }
                let is_vcl = lay.uiLayerType == LAYER_TYPE::VIDEO_CODING_LAYER as u8;
                if is_vcl {
                    vcl_nals += nal_lens.len();
                }
                for nal in lay.nals(&encoder) {
                    bytes += nal.len();
                    if is_vcl {
                        if let Some(v) = first_mb_in_slice(nal) {
                            first_mbs.push(v);
                        }
                    }
                }
            }
            out.push(EncodedFrame {
                kind: info.eFrameType,
                bytes,
                vcl_nals,
                frame_size: info.iFrameSizeInBytes,
                first_mbs,
            });
        }

        encoder.uninitialize();
        (out, (effective.iPicWidth, effective.iPicHeight))
    }
}

#[cfg(test)]
mod send_verdict {
    use super::*;

    /// `true` iff the named type is `Send`, decided at compile time and reported rather
    /// than enforced.
    macro_rules! is_send {
        ($t:ty) => {{
            struct Probe<T>(std::marker::PhantomData<T>);
            #[allow(dead_code)]
            trait NotSend {
                fn probe(&self) -> bool {
                    false
                }
            }
            impl<T> NotSend for Probe<T> {}
            impl<T: Send> Probe<T> {
                #[allow(dead_code)]
                fn probe(&self) -> bool {
                    true
                }
            }
            Probe::<$t>(std::marker::PhantomData).probe()
        }};
    }

    /// Both [`Decoder`] and [`Encoder`] are `Send`, so a caller can construct or
    /// initialize a codec on one thread and move it to a worker thread (e.g.
    /// `tokio::task::spawn_blocking` or a dedicated media pipeline thread).
    #[test]
    fn the_cores_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<Decoder>();
        assert_send::<Encoder>();

        assert!(is_send!(Decoder), "Decoder must be Send");
        assert!(is_send!(Encoder), "Encoder must be Send");
        assert!(is_send!(u32), "the Send probe reports false for u32");
        assert!(
            !is_send!(*mut u8),
            "the Send probe reports true for a raw pointer"
        );
    }

    #[test]
    fn encoder_and_decoder_move_across_threads() {
        let mut enc = Encoder::new();
        let mut enc_param = SEncParamExt::default();
        assert_eq!(enc.default_params(&mut enc_param), CM_RESULT_SUCCESS);
        enc_param.iUsageType = EUsageType::CAMERA_VIDEO_REAL_TIME;
        enc_param.iPicWidth = 64;
        enc_param.iPicHeight = 64;
        enc_param.iTargetBitrate = 100_000;
        enc_param.fMaxFrameRate = 30.0;
        enc_param.iSpatialLayerNum = 1;
        enc_param.sSpatialLayers[0].iVideoWidth = 64;
        enc_param.sSpatialLayers[0].iVideoHeight = 64;
        enc_param.sSpatialLayers[0].fFrameRate = 30.0;
        enc_param.sSpatialLayers[0].iSpatialBitrate = 100_000;
        assert_eq!(enc.initialize_ext(&enc_param), CM_RESULT_SUCCESS);

        let mut dec = Decoder::new();
        let mut dec_param = SDecodingParam::default();
        dec_param.uiTargetDqLayer = u8::MAX;
        dec_param.eEcActiveIdc = ERROR_CON_IDC::ERROR_CON_SLICE_COPY;
        dec_param.sVideoProperty.eVideoBsType = VIDEO_BITSTREAM_DEFAULT;
        assert_eq!(dec.initialize(&dec_param), CM_RESULT_SUCCESS);

        let bitstream = std::thread::spawn(move || {
            let y = [128u8; 64 * 64];
            let u = [128u8; 32 * 32];
            let v = [128u8; 32 * 32];
            let src = SourcePicture {
                iColorFormat: EVideoFormatType::videoFormatI420 as i32,
                iStride: [64, 32, 32, 0],
                pData: [Some(&y), Some(&u), Some(&v), None],
                iPicWidth: 64,
                iPicHeight: 64,
                uiTimeStamp: 0,
                bPsnrY: false,
                bPsnrU: false,
                bPsnrV: false,
            };
            let mut info = SFrameBSInfo::default();
            let rc = enc.encode_frame(&src, &mut info);
            assert_eq!(rc, CM_RESULT_SUCCESS);
            let mut out = Vec::new();
            for lay in info.layers() {
                out.extend_from_slice(lay.bs_buf(&enc));
            }
            assert_eq!(enc.uninitialize(), CM_RESULT_SUCCESS);
            out
        })
        .join()
        .expect("encoder thread panicked");

        let (w, h) = std::thread::spawn(move || {
            let mut dst_info = SBufferInfo::default();
            let state = dec.decode_no_delay(Some(&bitstream), &mut dst_info);
            assert_eq!(state, DECODING_STATE::dsErrorFree);
            assert_eq!(dst_info.iBufferStatus, 1);
            assert!(dst_info.yuv_planes(&dec).is_some());
            let sys = *dst_info.UsrData.sys();
            assert_eq!(dec.uninitialize(), CM_RESULT_SUCCESS);
            (sys.iWidth, sys.iHeight)
        })
        .join()
        .expect("decoder thread panicked");

        assert_eq!((w, h), (64, 64));
    }
}
